"""Local GSM8K-style generation. No generated code is executed."""
import argparse
import hashlib
import json
from pathlib import Path

def prepare(rows):
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be an object")
        for key in ("id", "dataset", "split", "question", "gold"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        if row["id"] in seen:
            raise ValueError("duplicate id: " + row["id"])
        seen.add(row["id"])
    if not seen:
        raise ValueError("empty input")
    return rows

def prompt(question, variant, answer_format="numeric"):
    if answer_format == "math":
        if variant == "direct":
            instruction = r"Give only the final answer in \boxed{...}."
        elif variant == "cot":
            instruction = r"Solve step by step, then end with the final answer in \boxed{...}."
        else:
            raise ValueError("unknown variant")
        return f"{instruction}\n\nQuestion: {question}\n\nAnswer:"
    if answer_format != "numeric":
        raise ValueError("unknown answer format")
    if variant == "direct":
        instruction = "Answer with only the final number following Final answer:."
    elif variant == "cot":
        instruction = "Solve step by step, then end with Final answer: followed by the number."
    else:
        raise ValueError("unknown variant")
    return f"{instruction}\n\nQuestion: {question}\n\nAnswer:"

def generate_rows(rows, backend, model_label, variant, count, settings):
    if not model_label or count < 1:
        raise ValueError("model label and positive sample count required")
    results = []
    for row in prepare(rows):
        p = prompt(row["question"], variant, settings.get("answer_format", "numeric"))
        samples = [backend(p) for _ in range(count)]
        if not all(isinstance(x, str) for x in samples):
            raise ValueError("backend must return strings")
        results.append({k: row[k] for k in ("id", "dataset", "split", "gold")} | {
            "model": model_label, "variant": variant, "completions": samples,
            "prompt_sha256": hashlib.sha256(p.encode("utf-8")).hexdigest(),
            "generation": settings})
    return results

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="JSONL with id, dataset, split, question and gold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="local Hugging Face model directory")
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--variant", choices=("direct", "cot"), default="direct")
    ap.add_argument("--answer-format", choices=("numeric", "math"), default="numeric")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = ap.parse_args()
    import math
    if args.samples < 1 or args.max_new_tokens < 1 or not math.isfinite(args.temperature) or args.temperature < 0:
        ap.error("invalid sampling parameters")
    if args.temperature == 0 and args.samples != 1:
        ap.error("greedy decoding permits one sample")
    source, target, model_dir = Path(args.input), Path(args.out), Path(args.model)
    if not model_dir.is_dir() or target.exists() or source.resolve() == target.resolve():
        ap.error("model must be a local directory and output a new file")
    data = source.read_bytes()
    rows = prepare([json.loads(x) for x in data.decode("utf-8-sig").splitlines() if x.strip()])
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=dtype).to(args.device).eval()
    if tok.eos_token_id is None:
        raise ValueError("tokenizer requires an EOS token")
    def backend(p):
        batch = tok(p, return_tensors="pt").to(args.device)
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
    settings = {"seed": args.seed, "samples": args.samples, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "device": args.device, "dtype": args.dtype, "torch": torch.__version__, "transformers": transformers.__version__, "input_sha256": hashlib.sha256(data).hexdigest(), "answer_format": args.answer_format, "prompt_protocol": "math-boxed-v1" if args.answer_format == "math" else "zero-shot-v1"}
    output = generate_rows(rows, backend, args.model_label, args.variant, args.samples, settings)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
