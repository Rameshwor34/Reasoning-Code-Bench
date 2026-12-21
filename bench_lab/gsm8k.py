"""Convert GSM8K numeric completions to the analysis schema."""
import argparse
from decimal import Decimal
import json
import re
from pathlib import Path

NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
MARKER = re.compile(r"(?:####|final answer\s*:)\s*([^\n]+)", re.IGNORECASE)

def number(value):
    value = value.strip().rstrip(".")
    if not NUMBER.fullmatch(value):
        return None
    n = Decimal(value.replace(",", ""))
    if n == 0:
        return "0"
    result = format(n, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result

def extract(text, gold=False):
    matches = re.findall(r"####\s*([^\n]+)", text) if gold else MARKER.findall(text)
    return number(matches[-1] if matches else ("" if gold else text))

def convert(row):
    gold = extract(row["gold"], gold=True)
    if gold is None:
        raise ValueError("gold must contain a numeric #### marker")
    completions = row["completions"]
    if not isinstance(completions, list) or not completions or not all(isinstance(x, str) for x in completions):
        raise ValueError("completions must be nonempty strings")
    samples = []
    for completion in completions:
        value = extract(completion)
        error = "parse" if value is None else ("none" if value == gold else "numeric_mismatch")
        samples.append({"answer": value if value is not None else "__unparsed__", "correct": value == gold, "error": error})
    return {key: row[key] for key in ("id", "dataset", "split", "model", "variant")} | {"samples": samples}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, target = Path(args.input), Path(args.out)
    if source.resolve() == target.resolve() or target.exists():
        parser.error("output must be a new file distinct from input")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        parser.error("empty input")
    converted = [convert(row) for row in rows]
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in converted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
