#!/usr/bin/env python3
"""Classify state-denoting lemmas through the Hugging Face Inference router."""

import argparse
import csv
import os
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

HF_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_ESTLLM_MODEL = "tartuNLP/Llama-3.1-EstLLM-8B-Instruct-1125:featherless-ai"


SYSTEM_PROMPT = """Sa oled leksikograaf, kes töötab eestikeelsete nimisõnade klassifitseerimisega.

OTSUSTA, kas sõna on SEISUND.

Vasta ainult ühe märgiga:
1 = JAH
0 = EI

Näited:
janu -> 1
album -> 0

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


def append_answer(output_csv, word, answer):
    with open(output_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([word, answer])
        f.flush()


def classify_word(client, model_name, word, max_tokens, usage_totals):
    user_prompt = f"""Kas sõna '{word}' on seisund?
JAH: 1
EI: 0

Vasta ainult ühe märgiga: 1 või 0.
"""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    response_json = response.model_dump(mode="json")
    # Record billable usage even if the answer is empty or invalid.
    usage_totals.add(response_json)
    return normalize_answer(extract_content(response_json))


def main():
    parser = argparse.ArgumentParser(
        description="Classify Estonian states via EstLLM on the Hugging Face router with two examples: 1=state, 0=not."
    )
    parser.add_argument("model_name", nargs="?", default=DEFAULT_ESTLLM_MODEL,
                        help=f"Model id with provider suffix (default: {DEFAULT_ESTLLM_MODEL})")
    parser.add_argument("output_csv", nargs="?", default="mudel_vastused_state_HF_few.csv",
                        help="Output CSV base filename; adds a filesystem-safe model prefix and _few suffix")
    parser.add_argument("--input_txt", "--input_csv", dest="input_txt",
                        default=str(Path(__file__).resolve().with_name("comp3_lemma_unique.txt")),
                        help="UTF-8 text file with one lemma per line")
    parser.add_argument("--env_file", default=".env", help="Path to .env containing HF_TOKEN")
    parser.add_argument("--base_url", default=HF_BASE_URL, help="Hugging Face OpenAI-compatible base URL")
    parser.add_argument("--max_tokens", type=int, default=100, help="Maximum output tokens per request")
    parser.add_argument("--max_retries", type=int, default=4, help="Maximum API attempts, including the initial call")
    parser.add_argument("--timeout", type=float, default=60, help="HTTP timeout in seconds")
    parser.add_argument("--sleep", type=float, default=0, help="Delay between classifications in seconds")
    parser.add_argument("--limit", type=int, help="Classify at most this many pending lemmas in this run")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output instead of resuming")
    parser.add_argument("--fallback_zero", action="store_true",
                        help="Write 0 for failed words and continue instead of stopping")
    args = parser.parse_args()

    for name in ("max_tokens", "max_retries", "timeout"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.sleep < 0:
        parser.error("--sleep cannot be negative")

    try:
        from openai import OpenAI
    except ImportError:
        parser.error("Install the OpenAI SDK in this environment: python -m pip install openai")

    model_prefix = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", args.model_name).strip(" ._")
    if not model_prefix:
        parser.error("Model name must contain a valid filename character")
    output_path = Path(args.output_csv)
    if not output_path.stem.endswith("_few"):
        output_path = output_path.with_name(f"{output_path.stem}_few{output_path.suffix}")
    if not output_path.name.startswith(f"{model_prefix}_"):
        output_path = output_path.with_name(f"{model_prefix}_{output_path.name}")
    args.output_csv = str(output_path)

    load_env_file(args.env_file)
    api_key = os.getenv("HF_TOKEN")
    if not api_key:
        raise RuntimeError("HF_TOKEN not found. Put it in your local .env as HF_TOKEN=hf_...")

    words = read_words(args.input_txt)
    if not words:
        raise RuntimeError(f"No words found in {args.input_txt}")
    init_output_file(args.output_csv, args.overwrite)
    done_words = read_existing_answers(args.output_csv)
    pending_words = [word for word in words if word not in done_words]
    todo_words = pending_words[:args.limit] if args.limit is not None else pending_words

    print(f"Input words: {len(words)}")
    print(f"Already done: {len(set(words) & done_words)}")
    print(f"Remaining: {len(pending_words)}")
    print(f"This run: {len(todo_words)}")
    print(f"Model: {args.model_name}")
    print(f"Base URL: {args.base_url}")
    print(f"Output: {args.output_csv}")

    usage_totals = UsageTotals()
    try:
        if not todo_words:
            print("Done. No pending lemmas.")
            return
        with OpenAI(base_url=args.base_url, api_key=api_key, timeout=args.timeout,
                    max_retries=args.max_retries - 1) as client:
            for idx, word in enumerate(todo_words, start=1):
                try:
                    answer = classify_word(client, args.model_name, word, args.max_tokens, usage_totals)
                    append_answer(args.output_csv, word, answer)
                    print(f"[{idx}/{len(todo_words)}] {word} -> {answer}")
                    if args.sleep > 0:
                        time.sleep(args.sleep)
                except Exception as exc:
                    print(f"FAILED on word: {word}", file=sys.stderr)
                    print(str(exc), file=sys.stderr)
                    if args.fallback_zero:
                        append_answer(args.output_csv, word, "0")
                        print(f"Fallback written: {word} -> 0", file=sys.stderr)
                        continue
                    print("Progress has been saved. Re-run the same command to resume.", file=sys.stderr)
                    sys.exit(1)
        remaining = len(pending_words) - len(todo_words)
        if remaining:
            print(f"Run complete. {remaining} lemmas remain; re-run to continue.")
        else:
            print("Done.")
    finally:
        usage_totals.print_summary()


if __name__ == "__main__":
    main()
