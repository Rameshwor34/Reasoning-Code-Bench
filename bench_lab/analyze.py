"""Aggregate externally judged reasoning or code samples without executing them."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


COHORT = ("dataset", "split", "model", "variant")


def pass_at_k(n, c, k):
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (n,c,k)) or n<1 or not 0<=c<=n or not 1<=k<=n: raise ValueError("require 1 <= k <= n and 0 <= c <= n")
    if n-c<k: return 1.0
    failure=1.0
    for i in range(k): failure *= (n-c-i)/(n-i)
    return 1-failure


def load(path):
    raw=Path(path).read_bytes(); rows=[]; ids=set(); groups=set()
    for number,line in enumerate(raw.decode("utf-8").splitlines(),1):
        if not line.strip(): continue
        r=json.loads(line)
        if not isinstance(r,dict) or not isinstance(r.get("id"),str) or not r["id"].strip(): raise ValueError(f"line {number}: id required")
        if r["id"] in ids: raise ValueError("duplicate problem id")
        ids.add(r["id"])
        for key in COHORT:
            if not isinstance(r.get(key),str) or not r[key].strip(): raise ValueError(f"line {number}: missing {key}")
        groups.add(tuple(r[k] for k in COHORT))
        samples=r.get("samples")
        if not isinstance(samples,list) or not samples: raise ValueError("samples required")
        consistency={}
        for s in samples:
            if not isinstance(s,dict) or not isinstance(s.get("answer"),str) or not s["answer"].strip() or not isinstance(s.get("correct"),bool): raise ValueError("each sample requires normalized answer and boolean correctness")
            if not isinstance(s.get("error"),str) or not s["error"].strip(): raise ValueError("error taxonomy label required")
            if s["answer"] in consistency and consistency[s["answer"]] != s["correct"]: raise ValueError("inconsistent judgments for identical normalized answers")
            consistency[s["answer"]]=s["correct"]
        rows.append(r)
    if not rows or len(groups)!=1: raise ValueError("nonempty homogeneous cohort required")
    return rows, dict(zip(COHORT,next(iter(groups)))),hashlib.sha256(raw).hexdigest()


def summarize(rows,k):
    estimates=[]; votes=[]; errors=Counter(); counts=[]
    for r in  rows:
        samples=r["samples"]; n=len(samples); c=sum(s["correct"] for s in samples)
        estimates.append(pass_at_k(n,c,k)); counts.append(n)
        tally=Counter(s["answer"] for s in samples)
        winner=min(tally, key=lambda answer:(-tally[answer],answer))
        votes.append(next(s["correct"] for s in samples if s["answer"]==winner))
        errors.update(s["error"] for s in samples if not s["correct"])
    return dict(problems=len(rows),samples=sum(counts),min_samples=min(counts),k=k,mean_pass_at_k=sum(estimates)/len(rows),majority_vote_accuracy=sum(votes)/len(rows),error_counts=dict(sorted(errors.items())))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("input"); p.add_argument("--k",type=int,default=1); p.add_argument("--out",required=True); a=p.parse_args()
    if Path(a.input).resolve()==Path(a.out).resolve(): p.error("output must differ from input")
    rows,cohort,digest=load(a.input); report=dict(schema_version=1,cohort=cohort,input_sha256=digest,summary=summarize(rows,a.k))
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10),encoding="utf-8"); print(f"Analyzed {len(rows)} problems")


if __name__ == "__main__": main()
