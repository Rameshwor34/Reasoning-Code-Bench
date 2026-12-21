"""Prepare local MBPP prompts without executing or grading code."""
import argparse
import hashlib
import json
from pathlib import Path

RANGES = {"prompt": (1, 10), "test": (11, 510), "validation": (511, 600), "train": (601, 974)}

def prepare(data, split):
    if split not in RANGES:
        raise ValueError("unknown split")
    digest = hashlib.sha256(data).hexdigest()
    low, high = RANGES[split]
    seen, output = set(), []
    for line_no, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"row {line_no} must be an object")
        task_id = row.get("task_id")
        if type(task_id) is not int or not 1 <= task_id <= 974 or task_id in seen:
            raise ValueError(f"invalid or duplicate task_id at row {line_no}")
        seen.add(task_id)
        if not low <= task_id <= high:
            continue
        description, tests = row.get("text"), row.get("test_list")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"invalid description at row {line_no}")
        if not isinstance(tests, list) or not tests or any(not isinstance(t, str) or not t.strip() for t in tests):
            raise ValueError(f"invalid tests at row {line_no}")
        prompt = ("You are an expert Python programmer. Write code for the task below.\n\n" + description + "\n\nYour code should pass these tests:\n" + "\n".join(tests) + "\n[BEGIN]\n")
        output.append({"task_id": f"MBPP/{task_id}", "prompt": prompt, "source_sha256": digest, "source_line_1based": line_no, "split": split, "prompt_protocol": "mbpp-zero-shot-tests-v1"})
    if not output:
        raise ValueError("no rows in selected split")
    return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Local upstream MBPP JSONL")
    parser.add_argument("--out", required=True, help="New prompt JSONL")
    parser.add_argument("--split", choices=tuple(RANGES), required=True)
    args = parser.parse_args()
    src, out = Path(args.input), Path(args.out)
    if src.resolve() == out.resolve() or out.exists() or not out.parent.is_dir():
        parser.error("output must be new, distinct, and in an existing directory")
    rows = prepare(src.read_bytes(), args.split)
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print("Prepared", len(rows), args.split, "prompts; source SHA-256", rows[0]["source_sha256"])

if __name__ == "__main__":
    main()
