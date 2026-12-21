"""Generate raw HumanEval completions; never execute model output."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

def read_prompts(data):
    """Read JSONL or gzip JSONL, retaining only task IDs and prompts."""
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    rows, seen = [], set()
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("each row must be an object")
        task_id, prompt = row.get("task_id"), row.get("prompt")
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("task_id and prompt must be nonempty strings")
        if task_id in seen:
            raise ValueError("duplicate task_id: " + task_id)
        seen.add(task_id)
        rows.append({"task_id": task_id, "prompt": prompt})
    if not rows:
        raise ValueError("empty input")
    return rows

def generate_rows(rows, backend, count, settings):
    if count < 1:
        raise ValueError("sample count must be positive")
    output = []
    for row in rows:
        prompt = row["prompt"]
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        for index in range(count):
            completion = backend(prompt)
            if not isinstance(completion, str):
                raise ValueError("backend must return text")
            output.append({"task_id": row["task_id"], "completion": completion, "sample_index": index, "prompt_sha256": prompt_hash, "generation": dict(settings)})
    return output

def main():
    import math
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Local HumanEval JSONL or gzip JSONL")
    ap.add_argument("--out", required=True, help="New JSONL output")
    ap.add_argument("--model", required=True, help="Local model directory")
    ap.add_argument("--model-label", required=True, help="Model identity and revision")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    args = ap.parse_args()
    if not args.model_label.strip() or args.samples < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        ap.error("model label, positive samples, limit and max-new-tokens required")
    if not math.isfinite(args.temperature) or args.temperature < 0 or (args.temperature == 0 and args.samples != 1):
        ap.error("temperature must be finite and nonnegative; greedy permits one sample")
    source, target, model_dir = Path(args.input), Path(args.out), Path(args.model)
    if not model_dir.is_dir() or target.exists() or source.resolve() == target.resolve() or not target.parent.is_dir():
        ap.error("model must be local and output a new file in an existing directory")
    data = source.read_bytes()
    rows = read_prompts(data)
    if args.limit is not None:
        rows = rows[:args.limit]
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=getattr(torch, args.dtype)).to(args.device).eval()
    if tok.eos_token_id is None:
        raise ValueError("tokenizer requires an EOS token")
    def backend(prompt):
        batch = tok(prompt, return_tensors="pt").to(args.device)
        width = batch["input_ids"].shape[1]
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit and width + args.max_new_tokens > limit:
            raise ValueError("prompt plus generation exceeds model context")
        options = {"do_sample": args.temperature > 0, "max_new_tokens": args.max_new_tokens, "pad_token_id": tok.eos_token_id}
        if args.temperature > 0:
            options.update(temperature=args.temperature, top_p=1.0)
        with torch.inference_mode():
            out = model.generate(**batch, **options)
        return tok.decode(out[0, width:], skip_special_tokens=True)
    settings = {"model_label": args.model_label, "seed": args.seed, "samples": args.samples, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "device": args.device, "dtype": args.dtype, "torch": str(torch.__version__), "transformers": transformers.__version__, "input_sha256": hashlib.sha256(data).hexdigest(), "prompt_protocol": "raw-prefix-v1"}
    output = generate_rows(rows, backend, args.samples, settings)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
