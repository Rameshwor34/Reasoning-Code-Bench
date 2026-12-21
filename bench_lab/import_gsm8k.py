"""Prepare a local OpenAI GSM8K JSONL file for generation."""
import argparse
import hashlib
import json
from pathlib import Path

from bench_lab.gsm8k import extract

def convert(data, split, limit=None):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be a positive integer")
    digest = hashlib.sha256(data).hexdigest()
    rows = []
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if limit is not None and len(rows) >= limit:
            break
        if not line.strip():
            raise ValueError(f"line {line_number}: blank line")
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number}: expected object")
        question, gold = item.get("question"), item.get("answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(gold, str):
            raise ValueError(f"line {line_number}: question and answer required")
        if extract(gold, gold=True) is None:
            raise ValueError(f"line {line_number}: unsupported gold answer")
        rows.append({"id": f"gsm8k:{split}:{digest}:{line_number}", "dataset": "gsm8k",
                     "split": split, "question": question, "gold": gold})
    if not rows:
        raise ValueError("empty input")
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="local upstream GSM8K JSONL")
    ap.add_argument("--out", required=True, help="new generation-input JSONL")
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--limit", type=int, help="first N rows for smoke testing")
    args = ap.parse_args()
    source, target = Path(args.input), Path(args.out)
    if source.resolve() == target.resolve():
        ap.error("input and output must differ")
    try:
        rows = convert(source.read_bytes(), args.split, args.limit)
    except (ValueError, UnicodeError) as exc:
        ap.error(str(exc))
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} rows")

if __name__ == "__main__":
    main()
