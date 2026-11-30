#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib import request, error


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

INSTANCE_FIELDS = ("instance_form", "comp3_form", "comp1_form")

SYSTEM_PROMPT = """Sa oled leksikograaf, kes töötab eestikeelsete lausete analüüsimisega.

OTSUSTA, kas küsitud sõna väljendab lauses teise küsitud sõna seisundit.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
"""


class UsageTotals:
    """Usage reported by OpenRouter for responses received in this run."""

    def __init__(self):
        self.responses = 0
        self.totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost": Decimal("0"),
        }
        self.missing = dict.fromkeys(self.totals, 0)

    def add(self, response_json):
        self.responses += 1
        usage = response_json.get("usage")
        usage = dict(usage) if isinstance(usage, dict) else {}
        if usage.get("total_tokens") is None:
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            if isinstance(prompt, int) and isinstance(completion, int):
                usage["total_tokens"] = prompt + completion

        for key in self.totals:
            value = usage.get(key)
            try:
                number = Decimal(str(value))
                if not number.is_finite() or number < 0:
                    raise ValueError("Invalid usage value")
                if key != "cost" and number != number.to_integral_value():
                    raise ValueError("Token count must be an integer")
            except (InvalidOperation, ValueError):
                self.missing[key] += 1
                continue
            self.totals[key] += number if key == "cost" else int(number)

    def print_summary(self):
        print("\nUsage summary (current run; excludes previously saved answers)")
        print(f"API responses received: {self.responses:,}")
        for key, label in (
            ("prompt_tokens", "Input tokens"),
            ("completion_tokens", "Output tokens"),
            ("total_tokens", "Total tokens"),
            ("cost", "Total cost (USD)"),
        ):
            missing = self.missing[key]
            if not self.responses or missing == self.responses:
                result = "N/A (not reported)"
            else:
                value = self.totals[key]
                result = f"${value:.8f}" if key == "cost" else f"{value:,}"
                if missing:
                    result += f" (partial; missing for {missing}/{self.responses} responses)"
            print(f"{label}: {result}")


def load_env_file(env_path):
    env_path = Path(env_path)

    if not env_path.exists():
        return

    with env_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


def read_instances(input_txt):
    input_path = Path(input_txt)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_txt}")

    instances = []
    seen = set()
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(INSTANCE_FIELDS):
            raise ValueError(f"Expected input columns: {','.join(INSTANCE_FIELDS)}")
        for row_idx, row in enumerate(reader, start=2):
            if None in row or any(row[field] is None for field in INSTANCE_FIELDS):
                raise ValueError(f"Invalid input row {row_idx}: expected three columns")
            instance = tuple(row[field] for field in INSTANCE_FIELDS)
            if instance not in seen:
                seen.add(instance)
                instances.append(instance)
    return instances


def read_existing_answers(output_csv):
    output_path = Path(output_csv)
    if not output_path.exists():
        return set()

    done = set()
    with output_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames != [*INSTANCE_FIELDS, "0/1"]:
            raise ValueError("Output CSV has incompatible columns; use a new output file or --overwrite")
        for row in reader:
            if None not in row and all(row[field] is not None for field in INSTANCE_FIELDS) and row.get("0/1", "").strip() in {"0", "1"}:
                done.add(tuple(row[field] for field in INSTANCE_FIELDS))
    return done


def init_output_file(output_csv, overwrite):
    output_path = Path(output_csv)
    if overwrite and output_path.exists():
        output_path.unlink()
    if not output_path.exists():
        with output_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow([*INSTANCE_FIELDS, "0/1"])


def normalize_answer(answer_text):
    if answer_text is None:
        raise ValueError("Model returned no answer")

    text = str(answer_text).strip()

    if text == "":
        raise ValueError("Model returned an empty answer")

    if text.lower() in {"none", "null", "nan"}:
        raise ValueError(f"Model returned an invalid answer: {answer_text!r}")

    if text in {"0", "1"}:
        return text

    if text.startswith("1"):
        return "1"

    if text.startswith("0"):
        return "0"

    upper_text = text.upper()

    if "JAH" in upper_text and "EI" not in upper_text:
        return "1"

    if "EI" in upper_text and "JAH" not in upper_text:
        return "0"

    digits = re.findall(r"(?<!\d)[01](?!\d)", text)

    if len(digits) == 1:
        return digits[0]

    raise ValueError(f"Could not normalize model answer: {answer_text!r}")

def extract_content(response_json):
    if "error" in response_json:
        raise RuntimeError(response_json["error"])

    choices = response_json.get("choices", [])

    if not choices:
        raise RuntimeError(f"No choices in response: {response_json}")

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message", {})
    content = message.get("content")

    if content is None:
        raise RuntimeError(
            f"Empty model content. finish_reason={finish_reason}, response={response_json}"
        )

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))

        return "".join(parts)

    return str(content)


def retry_delay(http_error, attempt):
    """Wait longer for rate limits and honor the provider's Retry-After header."""
    if http_error.code == 429:
        delay = min(30 * (2 ** min(attempt - 1, 4)), 300)
    else:
        delay = min(2 ** min(attempt, 5), 30)

    retry_after = http_error.headers.get("Retry-After") if http_error.headers else None
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                retry_date = parsedate_to_datetime(retry_after)
                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(tzinfo=timezone.utc)
                seconds = retry_date.timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                seconds = 0
        if math.isfinite(seconds) and seconds > 0:
            delay = max(delay, math.ceil(seconds))
    return delay


def call_openrouter(api_key, model_name, instance, timeout, max_retries, usage_totals=None):
    instance_form, comp3_form, comp1_form = instance
    user_prompt = f"""Kas lauses {instance_form} väljendab sõna {comp3_form} sõna {comp1_form} seisundit?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
"""

    payload = {
    "model": model_name,
    "messages": [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ],
    "temperature": 0,
}

    if "gemini" in model_name.lower():
        # Gemini reasoning can be mandatory; its token budget includes thinking.
        payload.update({
            "max_tokens": 4096,
            "reasoning": {
                "effort": "low",
                "exclude": True
            }
        })
    elif "gemma" in model_name.lower():
        payload.update({
            "max_completion_tokens": 2048,
            "reasoning": {
                "effort": "none"
            }
        })
    else:
        payload.update({
            "max_tokens": 16,
            "reasoning": {
                "effort": "none"
            },
            "stop": ["\n"]
        })

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Estonian state classifier"
    }

    data = json.dumps(payload).encode("utf-8")

    for attempt in range(1, max_retries + 1):
        req = request.Request(
            OPENROUTER_URL,
            data=data,
            headers=headers,
            method="POST"
        )

        try:
            with request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                response_json = json.loads(body)
                if usage_totals is not None:
                    usage_totals.add(response_json)
                return extract_content(response_json)

        except error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")

            if e.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                wait_seconds = retry_delay(e, attempt)
                print(
                    f"HTTP {e.code}. Retry {attempt}/{max_retries} after {wait_seconds}s...",
                    file=sys.stderr
                )
                time.sleep(wait_seconds)
                continue

            raise RuntimeError(f"OpenRouter HTTP error {e.code}: {body}")

        except error.URLError as e:
            if attempt < max_retries:
                wait_seconds = min(2 ** attempt, 30)
                print(
                    f"Network error: {e}. Retry {attempt}/{max_retries} after {wait_seconds}s...",
                    file=sys.stderr
                )
                time.sleep(wait_seconds)
                continue

            raise RuntimeError(f"Network error: {e}")

    raise RuntimeError("OpenRouter request failed after retries")


def classify_instance(api_key, model_name, instance, timeout, max_retries, usage_totals=None):
    answer_text = call_openrouter(
        api_key=api_key,
        model_name=model_name,
        instance=instance,
        timeout=timeout,
        max_retries=max_retries,
        usage_totals=usage_totals
    )

    return normalize_answer(answer_text)


def append_answer(output_csv, instance, answer):
    with open(output_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([*instance, answer])
        f.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Classify whether a word expresses another word's state in an Estonian instance via OpenRouter"
    )

    parser.add_argument(
        "model_name",
        help="OpenRouter model id, e.g. google/gemini-2.5-flash-lite"
    )

    parser.add_argument(
        "output_csv",
        nargs="?",
        default="mudel_vastused_instance_form.csv",
        help="Output CSV base filename; a filesystem-safe model name is added as a prefix (default: MODEL_mudel_vastused_instance_form.csv)"
    )

    parser.add_argument(
        "--input_txt", "--input_csv",
        dest="input_txt",
        default=str(Path(__file__).resolve().with_name("instance_form_unique.txt")),
        help="UTF-8 comma-separated file with columns instance_form,comp3_form,comp1_form (default: instance_form_unique.txt beside this script)"
    )

    parser.add_argument(
        "--env_file",
        default=".env",
        help="Path to .env file containing OPENROUTER_API_KEY"
    )

    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional sleep between API calls in seconds"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds"
    )

    parser.add_argument(
        "--max_retries",
        type=int,
        default=8,
        help="Maximum API attempts per instance, including the initial call (default: 8)"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV instead of resuming"
    )

    args = parser.parse_args()

    # Keep outputs and resume progress separate for each model.
    model_prefix = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", args.model_name).strip(" ._")
    if not model_prefix:
        raise ValueError("Model name must contain a valid filename character")

    output_path = Path(args.output_csv)
    if not output_path.name.startswith(f"{model_prefix}_"):
        output_path = output_path.with_name(f"{model_prefix}_{output_path.name}")
    args.output_csv = str(output_path)

    load_env_file(args.env_file)

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not found. Put it in .env as OPENROUTER_API_KEY=sk-or-..."
        )

    instances = read_instances(args.input_txt)

    if not instances:
        raise RuntimeError(f"No instances found in {args.input_txt}")

    init_output_file(args.output_csv, args.overwrite)
    done_instances = read_existing_answers(args.output_csv)

    todo_instances = [instance for instance in instances if instance not in done_instances]

    print(f"Input instances: {len(instances)}")
    print(f"Already done: {len(done_instances)}")
    print(f"Remaining: {len(todo_instances)}")
    print(f"Model: {args.model_name}")
    print(f"Output: {args.output_csv}")

    usage_totals = UsageTotals()
    try:
        for idx, instance in enumerate(todo_instances, start=1):
            try:
                answer = classify_instance(
                    api_key=api_key,
                    model_name=args.model_name,
                    instance=instance,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    usage_totals=usage_totals
                )

                append_answer(args.output_csv, instance, answer)

                print(f"[{idx}/{len(todo_instances)}] {instance} -> {answer}")

                if args.sleep > 0:
                    time.sleep(args.sleep)

            except Exception as e:
                print(f"FAILED on instance: {instance}", file=sys.stderr)
                print(str(e), file=sys.stderr)
                print(
                    "Progress so far has been saved. Re-run the same command to resume.",
                    file=sys.stderr
                )
                sys.exit(1)

        print("Done.")
    finally:
        usage_totals.print_summary()


if __name__ == "__main__":
    main()
