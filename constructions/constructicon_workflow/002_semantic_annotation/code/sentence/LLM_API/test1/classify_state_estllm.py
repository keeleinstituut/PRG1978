#!/usr/bin/env python3

import argparse
import csv
import json
import os
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib import request, error


FEATHERLESS_URL = "https://api.featherless.ai/v1/chat/completions"
DEFAULT_ESTLLM_MODEL = "tartuNLP/Llama-3.1-EstLLM-8B-Instruct-1125"

SYSTEM_PROMPT = """Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Ära lisa selgitust.
"""


class UsageTotals:
    """Usage reported by the API provider for responses received in this run."""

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


def read_words(input_txt):
    input_path = Path(input_txt)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_txt}")
    return [
        line.strip()
        for line in input_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def read_existing_answers(output_csv):
    output_path = Path(output_csv)

    if not output_path.exists():
        return set()

    done = set()

    with output_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=";")

        for row_idx, row in enumerate(reader):
            if row_idx == 0:
                continue

            if len(row) >= 2:
                word = row[0].strip()
                answer = row[1].strip()

                if word and answer in {"0", "1"}:
                    done.add(word)

    return done


def init_output_file(output_csv, overwrite):
    output_path = Path(output_csv)

    if overwrite and output_path.exists():
        output_path.unlink()

    if not output_path.exists():
        with output_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["sõna", "0/1"])


def normalize_answer(answer_text):
    if answer_text is None:
        raise ValueError("Model returned empty content")

    text = str(answer_text).strip()

    if text == "":
        raise ValueError("Model returned empty string")

    if text.lower() in {"none", "null", "nan"}:
        raise ValueError(f"Model returned invalid answer: {answer_text!r}")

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


def call_estllm(api_key, api_url, model_name, word, timeout, max_retries, usage_totals=None):
    user_prompt = f"""Kas sõna '{word}' on seisund?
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
        "max_tokens": 16,
        "stop": ["\n"]
    }

    headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
    "User-Agent": "estllm-state-classifier/1.0"
    }

    data = json.dumps(payload).encode("utf-8")

    for attempt in range(1, max_retries + 1):
        req = request.Request(
            api_url,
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

            if e.code in {408, 409, 429, 500, 502, 503, 504} and attempt < max_retries:
                wait_seconds = min(2 ** attempt, 30)
                print(
                    f"HTTP {e.code}. Retry {attempt}/{max_retries} after {wait_seconds}s...",
                    file=sys.stderr
                )
                time.sleep(wait_seconds)
                continue

            raise RuntimeError(f"Featherless HTTP error {e.code}: {body}")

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

        except json.JSONDecodeError as e:
            raise RuntimeError(f"Could not parse JSON response: {e}")

    raise RuntimeError("Featherless request failed after retries")


def classify_word(api_key, api_url, model_name, word, timeout, max_retries, usage_totals=None):
    answer_text = call_estllm(
        api_key=api_key,
        api_url=api_url,
        model_name=model_name,
        word=word,
        timeout=timeout,
        max_retries=max_retries,
        usage_totals=usage_totals
    )

    return normalize_answer(answer_text)


def append_answer(output_csv, word, answer):
    with open(output_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([word, answer])
        f.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Classify Estonian states via EstLLM on Featherless: 1=state, 0=not."
    )

    parser.add_argument(
        "model_name",
        nargs="?",
        default=DEFAULT_ESTLLM_MODEL,
        help=f"Model id. Default: {DEFAULT_ESTLLM_MODEL}"
    )

    parser.add_argument(
        "output_csv",
        nargs="?",
        default="mudel_vastused_state.csv",
        help="Output CSV base filename; adds a model prefix (default: MODEL_mudel_vastused_state.csv)"
    )

    parser.add_argument(
        "--input_txt", "--input_csv",
        dest="input_txt",
        default=str(Path(__file__).resolve().with_name("comp3_lemma_unique.txt")),
        help="UTF-8 text file with one lemma per line (default: comp3_lemma_unique.txt beside this script)"
    )

    parser.add_argument(
        "--env_file",
        default=".env",
        help="Path to .env file containing FEATHERLESS_API_KEY"
    )

    parser.add_argument(
        "--api_url",
        default=FEATHERLESS_URL,
        help=f"Featherless chat completions URL. Default: {FEATHERLESS_URL}"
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
        default=4,
        help="Maximum retry attempts for failed API calls"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV instead of resuming"
    )

    parser.add_argument(
        "--fallback_zero",
        action="store_true",
        help="If a word repeatedly fails, write 0 and continue instead of stopping"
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

    api_key = (
        os.getenv("FEATHERLESS_API_KEY")
        or os.getenv("API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "FEATHERLESS_API_KEY not found. Put it in .env as FEATHERLESS_API_KEY=..."
        )

    words = read_words(args.input_txt)

    if not words:
        raise RuntimeError(f"No words found in {args.input_txt}")

    init_output_file(args.output_csv, args.overwrite)
    done_words = read_existing_answers(args.output_csv)

    todo_words = [word for word in words if word not in done_words]

    print(f"Input words: {len(words)}")
    print(f"Already done: {len(done_words)}")
    print(f"Remaining: {len(todo_words)}")
    print(f"Model: {args.model_name}")
    print(f"API URL: {args.api_url}")
    print(f"Output: {args.output_csv}")

    usage_totals = UsageTotals()
    try:
        for idx, word in enumerate(todo_words, start=1):
            try:
                answer = classify_word(
                    api_key=api_key,
                    api_url=args.api_url,
                    model_name=args.model_name,
                    word=word,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    usage_totals=usage_totals
                )

                append_answer(args.output_csv, word, answer)

                print(f"[{idx}/{len(todo_words)}] {word} -> {answer}")

                if args.sleep > 0:
                    time.sleep(args.sleep)

            except Exception as e:
                print(f"FAILED on word: {word}", file=sys.stderr)
                print(str(e), file=sys.stderr)

                if args.fallback_zero:
                    append_answer(args.output_csv, word, "0")
                    print(f"Fallback written: {word} -> 0", file=sys.stderr)
                    continue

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