# Reasoning & Code Bench — analysis layer

[**Open website**](https://rameshwor34.github.io/Reasoning-Code-Bench/) · [Research & protocol](https://rameshwor34.github.io/Reasoning-Code-Bench/research.html)

A reproducible aggregation toolkit for externally judged samples from reasoning and code benchmarks. It computes the unbiased pass@k estimator, normalized-answer majority voting, and a sample-level error taxonomy. **No model or benchmark scores are claimed.** The included two-problem fixture is synthetic.

## Run

Python 3.10+; standard library only.

```sh
python -m unittest discover -s tests -v
python -m bench_lab.analyze examples/synthetic.jsonl --k 2 --out report.json
```

Input is UTF-8 JSONL, one row per unique problem ID with homogeneous `dataset`, `split`, `model`, `variant` and a nonempty `samples` list. Each sample has a nonempty normalized `answer`, boolean `correct` and an `error` taxonomy label. Identical normalized answers must have consistent judgments. Do not mix direct and CoT, datasets, models or splits. The exact input hash and cohort are stored in the report; private prompts and completions should not be published.

For each problem, pass@k is `1 - C(n-c,k)/C(n,k)` for n samples and c judged correct; every problem must have n >= k, otherwise the run fails rather than silently dropping it. The macro mean weights problems equally. This estimates the chance that at least one of k exchangeable samples succeeds, not the success of a selected answer. Samples should be independent draws from the same generation protocol. Majority voting counts normalized answer strings and uses lexicographic order for ties; correctness is the supplied judgment for the winning answer. This is a simple self-consistency proxy, not semantic equivalence or formal verification. Error counts are sample-level, not problem-level.

## Protocol for a full study

Use fixed revisions and published splits for GSM8K, MATH-500, HumanEval and MBPP. Record model/tokenizer revision, prompt templates, direct vs CoT, decoding temperature, seeds, sample count, stop rules, extraction and normalizer version. For math, audit equivalent answers and parsing failures. For code, apply official tests in an isolated, resource-limited sandbox with no network, secrets or host access; generated code is untrusted. Separate parse errors, wrong reasoning/arithmetic, timeout, runtime and test failures with a versioned rubric. Compare matched budgets and report sample counts, per-task breakdown, confidence intervals and contamination caveats. Tool use needs explicit rules, budgets and isolated execution.

This project does not download datasets, execute code, adjudicate arbitrary answers or run Python tools (a limited GSM8K numeric converter is provided below). Those adapters and a hardened isolated execution service remain future work. It is not a replacement for the reference harnesses. Do not run generated code on the host.

## References

* [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
* [OpenAI HumanEval](https://github.com/openai/human-eval)
* [Self-consistency](https://arxiv.org/abs/2203.11171)

## Static report desk

Open index.html locally or publish the repository root with GitHub Pages. Generate a JSON report with the CLI and select it in the desk; the file remains in the browser. The synthetic fixture is for testing only, not a benchmark result.

## Conservative GSM8K numeric conversion

For exported per-problem JSONL, provide `id`, `dataset`, `split`, `model`, `variant`, `gold` (the GSM8K solution with `####` numeric answer), and a nonempty `completions` list. Convert, then analyze:

```sh
python -m bench_lab.gsm8k examples/gsm8k-synthetic-raw.jsonl --out judged.jsonl
python -m bench_lab.analyze judged.jsonl --k 1 --out report.json
```

The fixture is synthetic, not a benchmark result. The converter accepts a bare numeric completion or the last `####`/`Final answer:` line and compares exact decimal values; unsupported formats are marked `parse`. It does not guess numbers from reasoning, handle units/fractions or guarantee equivalence to an official evaluator. Audit extraction and parse failures; repeated unparsed answers can dominate the majority-vote proxy. The converter neither downloads tasks nor generates outputs or executes code. Use pinned datasets and an independently validated evaluator for a research study.

## Local generation (experimental)

The optional generator reads local JSONL with id, dataset, split, question and gold. It loads only a local Hugging Face causal model directory with remote code disabled. Install compatible PyTorch and Transformers in your environment first. This zero-shot raw-prompt protocol is not the reference benchmark harness; it does not apply a chat template, fetch datasets, execute code, or implement tool use.

    python -m bench_lab.generate examples/generation-synthetic.jsonl --out raw.jsonl --model PATH_TO_LOCAL_MODEL --model-label qwen-local --variant direct --device cuda --dtype bf16
    python -m bench_lab.gsm8k raw.jsonl --out judged.jsonl
    python -m bench_lab.analyze judged.jsonl --k 1 --out report.json

For sampling, use a positive temperature and multiple samples. The output records seed, decoding settings, input and prompt hashes and library versions; independently record the exact model snapshot and dataset revision. Results depend on prompt, ordering, hardware and libraries. The toy input is synthetic, not a benchmark. Use the reference evaluator and audited extraction for research claims. Generated code is untrusted and must not be run on the host.

Validation: ten dependency-free tests passed. One synthetic input was generated with local Qwen2.5-0.5B on CUDA and passed through the converter and report CLI. This is a pipeline smoke, not a benchmark or evidence of accuracy. The base model continuation was not a clean final-answer line and was marked as a parse failure.
