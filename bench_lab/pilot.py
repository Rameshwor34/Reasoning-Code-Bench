"""Batch a reproducible prefix pilot. Code is saved as text only."""
import argparse
import hashlib
import json
from pathlib import Path
from .generate import prompt
from .humaneval_generate import read_prompts


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p = argparse.ArgumentParser(description=__doc__)
    tasks = ("gsm8k", "math500", "humaneval", "mbpp")
    p.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
    p.add_argument("--batch", type=int, default=4)
    for task in tasks:
        p.add_argument("--" + task)
    for name in ("model", "revision", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out)
    if len(set(a.tasks)) != len(a.tasks) or any(not getattr(a, t) for t in a.tasks):
        p.error("provide one input per selected task")
    if a.count < 1 or a.batch < 1:
        p.error("positive prefix required")
    out.mkdir()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    torch.manual_seed(17)
    for task in a.tasks:
        data = Path(getattr(a, task)).read_bytes()
        if task == "humaneval":
            rows = read_prompts(data)
        else:
            rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        rows = rows[:a.count]
        variants = {"gsm8k": ["direct", "cot", "calculator"], "math500": ["direct", "cot"]}.get(task, ["completion"])
        for variant in variants:
            prompts = []
            for r in rows:
                if variant == "completion":
                    text = r["prompt"]
                elif variant == "calculator":
                    text = ("Write one Python arithmetic expression using integers, + - * / and parentheses only.\n"
                            "Question: Three bags of two apples each. How many apples?\nExpression: 3*2\n"
                            "Question: " + r["question"] + "\nExpression:")
                else:
                    text = prompt(r["question"], variant, "math" if task == "math500" else "numeric")
                prompts.append(text)
            print(task, variant, flush=True)
            with (out / (task + "-" + variant + ".jsonl")).open("x", encoding="utf8") as f:
                for i in range(0, len(rows), a.batch):
                    print(i, len(rows), flush=True)
                    inputs = tok(prompts[i:i+a.batch], padding=True, return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        ids = model.generate(**inputs, do_sample=True, temperature=0.7, top_p=0.95,
                                             max_new_tokens=192, num_return_sequences=3, pad_token_id=tok.pad_token_id)
                    answers = tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    for j, row in enumerate(rows[i:i+a.batch]):
                        result = dict(row, dataset=task, variant=variant, model=a.revision,
                                      source_sha256=hashlib.sha256(data).hexdigest(),
                                      completions=answers[j*3:j*3+3])
                        print(json.dumps(result), file=f, flush=True)


if __name__ == "__main__":
    main()
