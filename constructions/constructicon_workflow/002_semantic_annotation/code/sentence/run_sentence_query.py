"""Run the same chat-completion prompt on every item in an input file."""

import argparse
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib import error, request


PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "featherless": ("https://api.featherless.ai/v1/chat/completions", "FEATHERLESS_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1/chat/completions", "HF_TOKEN"),
}
OUTPUT_HEADER = ["input", "answer", "run_id"]
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", required=True, type=Path, help="UTF-8 TXT, CSV, or TSV file")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt_text", "--prompt-text", help="Prompt template, optionally containing {input}")
    prompt.add_argument("--prompt-file", type=Path, help="Read the prompt template from a UTF-8 file")
    parser.add_argument("--model_name", "--model-name", required=True, help="Model ID as listed by the provider")
    parser.add_argument("--output-file", required=True, type=Path, help="Semicolon-delimited output CSV")
    parser.add_argument("--service-provider", required=True, type=str.lower, choices=PROVIDERS)
    parser.add_argument("--input-column", action="append", help="Named tabular input column, repeat to add context")
    parser.add_argument("--env-file", type=Path, help="Load the API key from this file if absent from the environment")
    parser.add_argument("--limit", type=int, help="Process up to this many input items in total")
    parser.add_argument("--resume", action="store_true", help="Continue an existing output for the same input and query")
    parser.add_argument("--timeout", type=float, default=60.0, help="Request timeout in seconds (default: 60)")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries after a transient failure (default: 3)")
    parser.add_argument("--temperature", type=float, help="Optional sampling temperature")
    parser.add_argument("--max-tokens", type=int, help="Optional model output token limit")

    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative")
    if args.temperature is not None and not (math.isfinite(args.temperature) and args.temperature >= 0):
        parser.error("--temperature must be finite and non-negative")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    args.model_name = args.model_name.strip()
    if not args.model_name:
        parser.error("--model_name cannot be blank")
    return args


def read_items(path, columns):
    suffix = path.suffix.lower()
    if suffix == ".txt" and not columns:
        return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if suffix not in {".txt", ".csv", ".tsv"}:
        raise ValueError("Input file must be TXT, CSV, or TSV.")

    with path.open(encoding="utf-8-sig", newline="") as source:
        delimiter = "\t" if suffix == ".tsv" else ","
        if suffix != ".tsv":
            header = source.readline()
            source.seek(0)
            try:
                delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
            except csv.Error:
                pass
        rows = csv.DictReader(source, delimiter=delimiter, strict=True)
        names = rows.fieldnames
        if not names or not all(names) or len(set(names)) != len(names):
            raise ValueError("Tabular input must have a header with unique, non-empty column names.")
        if not columns:
            if len(names) != 1:
                raise ValueError("Choose one or more input columns with --input-column. Available columns: " + ", ".join(names))
            columns = names
        missing = [column for column in columns if column not in names]
        if missing:
            raise ValueError("Unknown input columns: " + ", ".join(missing))
        items = []
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Input row ending at line {rows.line_num} does not match the header.")
            values = [row[column].strip() for column in columns]
            if len(values) == 1:
                item = values[0]
            else:
                item = "\n".join(f"{column}: {value}" for column, value in zip(columns, values) if value)
            if item:
                items.append(item)
        return items


def read_api_key(variable, env_file):
    key = os.environ.get(variable, "").strip()
    if key:
        return key
    if env_file is not None:
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, equals, value = line.strip().removeprefix("export ").partition("=")
            if equals and name.strip() == variable:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                if value:
                    return value
    raise ValueError(f"Set {variable} in the environment or provide it in --env-file.")


def response_text(payload):
    if not isinstance(payload, dict):
        raise ValueError("The provider returned an unexpected response.")
    provider_error = payload.get("error")
    if provider_error:
        code = provider_error.get("code") if isinstance(provider_error, dict) else None
        detail = f" (code {code})" if isinstance(code, int) else ""
        raise ValueError(f"The provider reported an API error{detail}.")
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("The provider response has no chat message.") from None
    if isinstance(content, list):
        content = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The provider response contains no answer text.")
    return content


def retry_delay(retry_after, attempt):
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                seconds = retry_at.timestamp() - datetime.now(timezone.utc).timestamp()
            except (TypeError, ValueError, OverflowError):
                seconds = 0
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return 2 ** min(attempt, 5)


def query(url, key, settings, message, timeout, max_retries):
    payload = {**settings, "messages": [{"role": "user", "content": message}]}
    http_request = request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(max_retries + 1):
        retry_after = None
        try:
            with request.urlopen(http_request, timeout=timeout) as response:
                result = response.read()
        except error.HTTPError as exc:
            status = exc.code
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            exc.close()
            failure = f"HTTP {status}"
            if status not in RETRYABLE_STATUS:
                raise RuntimeError(failure) from None
        except (error.URLError, TimeoutError, HTTPException) as exc:
            failure = f"Connection failed ({type(exc).__name__})"
        else:
            try:
                result = json.loads(result)
            except (ValueError, UnicodeError):
                raise RuntimeError("The provider returned invalid JSON.") from None
            return response_text(result)
        if attempt == max_retries:
            raise RuntimeError(failure)
        delay = retry_delay(retry_after, attempt)
        print(f"{failure}. Retrying in {delay:g} seconds.", file=sys.stderr)
        time.sleep(delay)


def lock_output(output):
    """Hold an exclusive lock until the output file closes."""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(output.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise ValueError("Could not lock the output file. Check whether another run is using it.") from None


def completed_items(output, items, run_id):
    # Ensure each prior record was fully flushed before appending.
    size = os.fstat(output.fileno()).st_size
    if size:
        output.buffer.seek(-1, os.SEEK_END)
        terminated = output.buffer.read(1) == b"\n"
        output.seek(0)
        if not terminated:
            raise ValueError("Output ends with an incomplete CSV record. Repair it before resuming.")
    reader = csv.reader(output, delimiter=";", strict=True)
    if next(reader, None) != OUTPUT_HEADER:
        raise ValueError("Output file has an unexpected header.")
    count = 0
    for count, row in enumerate(reader, start=1):
        if (
            count > len(items)
            or len(row) != len(OUTPUT_HEADER)
            or row[0] != items[count - 1]
            or not row[1].strip()
            or row[2] != run_id
        ):
            raise ValueError(f"Existing output row {count} does not match this input and query.")
    return count


def run(args):
    template = (
        args.prompt_file.read_text(encoding="utf-8-sig")
        if args.prompt_file is not None
        else args.prompt_text
    )
    if not template.strip():
        raise ValueError("Prompt text cannot be blank.")
    items = read_items(args.input_file, args.input_column)
    if not items:
        raise ValueError("The input file has no non-empty items.")
    url, variable = PROVIDERS[args.service_provider]
    key = read_api_key(variable, args.env_file)

    settings = {"model": args.model_name}
    if args.temperature is not None:
        settings["temperature"] = args.temperature
    if args.max_tokens is not None:
        settings["max_tokens"] = args.max_tokens
    identity = json.dumps([url, settings, template, items], ensure_ascii=False).encode("utf-8")
    run_id = sha256(identity).hexdigest()
    total = min(args.limit, len(items)) if args.limit is not None else len(items)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+" if args.resume else "x+"
    try:
        output = args.output_file.open(mode, encoding="utf-8", newline="")
    except FileExistsError:
        raise ValueError("Output file already exists. Pass --resume to continue it or use a new path.") from None
    with output:
        lock_output(output)
        writer = csv.writer(output, delimiter=";")
        start = completed_items(output, items, run_id) if args.resume else 0
        if args.resume:
            output.seek(0, os.SEEK_END)
        else:
            writer.writerow(OUTPUT_HEADER)
            output.flush()
        for index in range(start, total):
            item = items[index]
            if "{input}" in template:
                message = template.replace("{input}", item)
            else:
                message = f"{template.rstrip()}\n\n{item}"
            try:
                answer = query(url, key, settings, message, args.timeout, args.max_retries)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"{args.service_provider} failed on item {index + 1}: {exc}") from None
            writer.writerow([item, answer, run_id])
            output.flush()
    print(f"Saved {max(start, total)}/{len(items)} answers to {args.output_file}.")


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Use --resume to continue a saved output.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
