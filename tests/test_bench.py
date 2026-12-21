import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from bench_lab.analyze import pass_at_k, load, summarize


def sample(answer,correct,error="none"):
    return dict(answer=answer,correct=correct,error=error)

def problem(id,samples):
    return dict(id=id,dataset="synthetic",split="test",model="fixture",variant="direct",samples=samples)


class BenchTests(unittest.TestCase):
    def test_estimator(self):
        self.assertEqual(pass_at_k(10,0,5),0)
        self.assertAlmostEqual(pass_at_k(10,1,2),.2)
        self.assertAlmostEqual(pass_at_k(10,3,5),1-math.comb(7,5)/math.comb(10,5))
        self.assertEqual(pass_at_k(3,2,2),1)
        for args in [(2,1,3),(2,3,1),(0,0,1),(2,1,0)]:
            with self.assertRaises(ValueError): pass_at_k(*args)

    def test_vote_and_taxonomy(self):
        rows=[problem("1",[sample("b",True),sample("b",True),sample("a",False,"reasoning")]),problem("2",[sample("a",False,"parse"),sample("b",True),sample("c",False,"parse")])]
        r=summarize(rows,1)
        self.assertAlmostEqual(r["mean_pass_at_k"],.5)
        self.assertEqual(r["majority_vote_accuracy"],.5)
        self.assertEqual(r["error_counts"],{"parse":2,"reasoning":1})
        with self.assertRaises(ValueError): summarize(rows,4)

    def test_cohort_and_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"input.jsonl"; one=problem("1",[sample("x",True),sample("x",False,"wrong")])
            p.write_text(json.dumps(one),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"inconsistent"): load(p)
            one=problem("1",[sample("x",True)]); two=problem("2",[sample("y",False,"wrong")]); two["variant"]="cot"
            p.write_text(json.dumps(one)+chr(10)+json.dumps(two),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"homogeneous"): load(p)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"input.jsonl"; out=Path(d)/"report.json"
            p.write_text(json.dumps(problem("id",[sample("1",True),sample("2",False,"arithmetic")])),encoding="utf-8")
            subprocess.run([sys.executable,"-m","bench_lab.analyze",str(p),"--k","2","--out",str(out)],check=True)
            result=json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["summary"]["mean_pass_at_k"],1)
            self.assertEqual(len(result["input_sha256"]),64)


if __name__ == "__main__": unittest.main()
