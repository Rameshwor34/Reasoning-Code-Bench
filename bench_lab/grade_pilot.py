"""Judge local pilot files. Requires Docker, explicit opt-in and a preloaded image."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .analyze import load, summarize
from .math_exact import judge
from .prepare_mbpp import prepare

IMAGE = "python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b"


def check(program):
    command = ["docker", "run", "--pull=never", "--rm", "-i", "--network=none",
               "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--memory=128m", "--pids-limit=16", "--cpus=.5", "--user=65534:65534",
               IMAGE, "timeout", "-k", "1", "4", "python", "-I", "-B", "-"]
    try:
        compile(program, "<submission>", "exec")
    except (SyntaxError, ValueError):
        return "syntax"
    result = subprocess.run(command, input=program.encode(), timeout=30,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode in (125, 126, 127):
        raise RuntimeError("Docker failed to run the judge")
    return {0: "none", 124: "timeout", 137: "killed"}.get(result.returncode, "test_or_runtime")


def program_for(row, ref, answer):
    if row["dataset"] == "humaneval":
        if row["prompt"] != ref["prompt"]:
            raise ValueError("prompt mismatch")
        body = re.split(r"\n(?=def |class |if __name__|#|print\()", answer)[0]
        return ref["prompt"] + body + "\n" + ref["test"] + "\ncheck(" + ref["entry_point"] + ")\n"
    if row["prompt"] != ref["prompt"]:
        raise ValueError("MBPP prompt mismatch")
    body = answer.split("[END]")[0].strip()
    fence = chr(96)*3
    if body.startswith(fence):
        body = body.partition("\n")[2].split(fence)[0]
    return "\n".join([ref.get("test_setup_code", ""), body, *ref["test_list"]]) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--humaneval", type=Path)
    p.add_argument("--mbpp-data", type=Path)
    p.add_argument("--docker", required=True, action="store_true")
    p.add_argument("--workers", type=int, choices=(1,2,3), default=1)
    a = p.parse_args()
    refs = {}
    if a.humaneval:
        data = a.humaneval.read_bytes()
        if data.startswith(b"\x1f\x8b"):
            data = gzip.decompress(data)
        refs = {r["task_id"]: r for r in map(json.loads, data.splitlines())}
    if a.mbpp_data:
        data = a.mbpp_data.read_bytes()
        raw = {"MBPP/" + str(r["task_id"]): r for r in map(json.loads, data.splitlines())}
        for item in prepare(data, "test"):
            key = item["task_id"]
            refs[key] = dict(raw[key], prompt=item["prompt"])
    if check("assert 1") != "none" or check("assert 0") != "test_or_runtime":
        raise RuntimeError("judge preflight failed")
    out = a.directory / "graded"
    out.mkdir()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        grade_files(a.directory, out, refs, pool)


def grade_files(directory, out, refs, pool):
    for path in sorted(directory.glob("*.jsonl")):
        judged = out / path.name
        with judged.open("x", encoding="utf8", newline="\n") as f:
            for row in map(json.loads, path.read_bytes().splitlines()):
                if row["variant"] == "completion":
                    if row["task_id"] not in refs:
                        raise ValueError("missing code reference: " + row["task_id"])
                    samples = []
                    programs = [program_for(row, refs[row["task_id"]], text)
                                for text in row["completions"]]
                    for program, error in zip(programs, pool.map(check, programs)):
                        if error == "none" and any(x in program for x in ("sys.exit(", "os._exit(", "raise SystemExit")):
                            raise ValueError("inspect early termination before accepting a pass")
                        samples.append(dict(answer=hashlib.sha256(program.encode()).hexdigest(),
                                            correct=error == "none", error=error))
                else:
                    samples = [judge(answer, row, row["variant"]) for answer in row["completions"]]
                print(json.dumps(dict(id=row.get("id") or row["task_id"], dataset=row["dataset"],
                                      split="test", model=row["model"], variant=row["variant"],
                                      samples=samples)), file=f, flush=True)
        rows, cohort, digest = load(judged)
        report = dict(schema_version=1, cohort=cohort, input_sha256=digest,
                      prompt_input_sha256=row["source_sha256"],
                      generation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      summary=summarize(rows, 1), three=summarize(rows, 3))
        print(path.stem, report["summary"], flush=True)
        (out / (path.stem + ".json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
