"""Prepare a local MATH-500 JSONL file for generation; no grading is performed."""
import argparse
import hashlib
import json
from pathlib import Path


def convert(data, split="test", limit=None):
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split required")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be positive")
    digest = hashlib.sha256(data).hexdigest()
    rows, ids = [], set()
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number}: expected object")
        question, gold, uid = item.get("problem"), item.get("answer"), item.get("unique_id")
        if any(not isinstance(x, str) or not x.strip() for x in (question, gold, uid)):
            raise ValueError(f"line {line_number}: problem, answer and unique_id required")
        if uid in ids:
            raise ValueError(f"line {line_number}: duplicate unique_id")
        ids.add(uid)
        rows.append({"id": f"math500:{split}:{digest}:{line_number}:{uid}", "dataset": "math500", "split": split, "question": question, "gold": gold})
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("empty input")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="local upstream JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    source, target = Path(args.input), Path(args.out)
    if source.resolve() == target.resolve() or target.exists():
        ap.error("output must be a new file distinct from input")
    rows = convert(source.read_bytes(), args.split, args.limit)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} rows")


if __name__ == "__main__":
    main()
