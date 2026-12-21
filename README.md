# Reasoning & Code Bench — analysis layer

[**Open website**](https://rameshwor34.github.io/Reasoning-Code-Bench/) · [Research & protocol](https://rameshwor34.github.io/Reasoning-Code-Bench/research.html)

Generate, judge and aggregate reasoning and code completions. The [pilot reports](reports/) cover eight problems from each of four datasets. The separate two-problem example is synthetic.

## Matched 100-question math diagnostics

Each row uses the first 100 questions of the declared test input, with three draws per question from the same 0.5B model. These are diagnostic prefixes, not full-test estimates. MATH-500 uses strict boxed exact matching, which can reject equivalent forms. The calculator interprets a small arithmetic grammar; it does not execute generated Python programs.

| Run | Pass@1 | Pass@3 | Majority vote | Unparsed attempts |
| --- | ---: | ---: | ---: | ---: |
| gsm8k-calculator | 8.7% | 16.0% | 10.0% | 81/300 |
| gsm8k-cot | 1.7% | 4.0% | 2.0% | 277/300 |
| gsm8k-direct | 2.0% | 6.0% | 1.0% | 274/300 |
| math500-cot | 3.7% | 9.0% | 2.0% | 233/300 |
| math500-direct | 3.7% | 9.0% | 3.0% | 219/300 |

## All 500 MBPP test prompts

[Full MBPP report](reports/mbpp-full.json) and [1,500 judged records](reports/mbpp-full.jsonl). With Qwen2.5-0.5B and three completions per task, pass@1 was 9.4% and pass@3 was 20.4% (102 of 500 tasks had at least one passing completion). The pilot is kept separate. These are zero-shot completions with the visible tests in the prompt; this is not the upstream three-shot protocol or a hidden-test result.

## All 164 HumanEval prompts

[Local evaluation](reports/humaneval-full.json) � [492 judgments](reports/humaneval-full.jsonl)

Using the same checkpoint and decoding settings below in an independent run, 105 of 492 completions passed. At least one passed on 51 of 164 tasks. This gives pass@1 of 21.34% and pass@3 of 31.10%. The remaining draws comprise 16 syntax failures, 370 test or runtime failures and one timeout. The generator ran the code task alone with batch size 12. The test suite recomputes both scores from program digests and judgments. This custom local protocol differs from the reference evaluator.

~~~sh
python -m bench_lab.pilot --model MODEL_DIR --revision MODEL_ID_AT_REVISION --tasks humaneval --humaneval HumanEval.jsonl.gz --count 164 --batch 12 --out human
python -m bench_lab.grade_pilot human --docker --workers 3 --humaneval HumanEval.jsonl.gz --mbpp-data mbpp.jsonl
~~~

## Seven diagnostic cohorts

The first eight test items of each prepared input receive three draws per variant with seed 17, temperature 0.7, top-p 0.95, batch size four and at most 192 new tokens. Base Qwen2.5-0.5B revision 060db6499f32faf8b98477b0a26969ef7d8b9987 ran on CUDA FP16 with Transformers 4.57.6 and PyTorch 2.11.0+cu128. Prepare local files with the importers below. Use a new output directory.

~~~sh
python -m bench_lab.pilot --model MODEL_DIR --revision MODEL_ID_AT_REVISION --gsm8k gsm.jsonl --math500 math.jsonl --humaneval HumanEval.jsonl.gz --mbpp mbpp-prompts.jsonl --out pilot
python -m bench_lab.grade_pilot pilot --docker --humaneval HumanEval.jsonl.gz --mbpp-data mbpp.jsonl
~~~

The second command requires the preloaded Python slim image pinned in [the grader](bench_lab/grade_pilot.py). Only use inspected inputs on a disposable, isolated Docker setup. Containers run as an unprivileged user with no host mounts, network, capabilities or writable root, and have process, memory, CPU and time limits. A container does not guarantee safe execution or tamper-proof grading. Code and tests share an interpreter. HumanEval uses the supplied check function after trimming common continuation boundaries. MBPP uses visible test_list assertions and setup, excluding challenge tests. Errors combine failed tests and runtime exceptions. The reports give pass@1 and pass@3. Code voting compares program hashes and has no semantic interpretation.

Direct and step-by-step prompts share numeric or boxed extraction. Mathematical equivalence beyond exact trimmed boxed strings is untested. The GSM8K calculator evaluates only the first generated line with a restricted Python AST and rational arithmetic, allowing integer literals, parentheses, signs and four basic operations. Its prompt includes one example. Unparsed draws share a failure label and can win a vote. These prefixes measure protocol behavior and cannot estimate full benchmark performance.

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

The standard analysis command does not execute code. The optional Docker pilot has a separate entry point and is unsuitable for adversarial submissions. Do not run generated code on the host.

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

## Prepare an upstream GSM8K split

Obtain a JSONL split from [OpenAI's grade-school-math repository](https://github.com/openai/grade-school-math) and record its revision separately. The importer reads a local file; it does not download or authenticate the dataset. The split label is supplied by the user, not independently verified.

    python -m bench_lab.import_gsm8k path/to/test.jsonl --split test --out input.jsonl

Each ID includes the SHA-256 of the entire source file and its one-based line number. The importer checks selected rows for a question and a gold answer supported by the conservative numeric extractor, and refuses to overwrite the output. Use `--limit 5` only for a smoke: it validates the first five rows, not the rest of the file.

On 2026-12-21, the importer prepared all 1,319 rows of the OpenAI test split at revision `3101c7d5072418e2b9008a6636bde82a006892c`. This checks input and gold parse coverage, not equivalence to the official evaluator. A five-row direct-generation pipeline smoke with Qwen2.5-0.5B produced five parse failures; this tiny, nonrepresentative smoke is not a benchmark score.

## Prepare MATH-500 inputs (experimental)

Obtain a local JSONL file from [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and record the dataset revision and license separately. The importer does not fetch or authenticate it, and the split label is user-supplied. It checks selected rows for nonempty problem, answer and unique_id, rejects duplicate IDs, and creates a new output file. Each emitted ID includes the source file SHA-256, original line number and upstream unique_id.

```sh
python -m bench_lab.import_math500 path/to/test.jsonl --split test --out math-input.jsonl
python -m bench_lab.generate math-input.jsonl --out math-raw.jsonl --model path/to/local-model --model-label model-revision --variant direct --answer-format math
```

The math prompt requests a boxed answer; it does not guarantee one. Generation records its prompt protocol and hash. This is not a MATH evaluator: the numeric GSM8K converter must not be used to judge algebraic answers. Use an independently validated extraction and equivalence protocol and supply judgments to the analysis layer. The separate pilot uses literal boxed-string matching only.

On 2026-12-21 the importer prepared 500 rows from revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (source SHA-256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`). This checks input preparation, not evaluator equivalence. A two-row local Qwen2.5-0.5B generation smoke completed; it is not a benchmark estimate.

## Local generation (experimental)

The optional generator reads local JSONL with id, dataset, split, question and gold. It loads only a local Hugging Face causal model directory with remote code disabled. Install compatible PyTorch and Transformers in your environment first. This zero-shot raw-prompt protocol is not the reference benchmark harness; it does not apply a chat template, fetch datasets, execute code, or implement tool use.

    python -m bench_lab.generate examples/generation-synthetic.jsonl --out raw.jsonl --model PATH_TO_LOCAL_MODEL --model-label qwen-local --variant direct --device cuda --dtype bf16
    python -m bench_lab.gsm8k raw.jsonl --out judged.jsonl
    python -m bench_lab.analyze judged.jsonl --k 1 --out report.json

For sampling, use a positive temperature and multiple samples. The output records seed, decoding settings, input and prompt hashes and library versions; independently record the exact model snapshot and dataset revision. Results depend on prompt, ordering, hardware and libraries. The toy input is synthetic, not a benchmark. Use the reference evaluator and audited extraction for research claims. Generated code is untrusted and must not be run on the host.

Validation: ten dependency-free tests passed. One synthetic input was generated with local Qwen2.5-0.5B on CUDA and passed through the converter and report CLI. This is a pipeline smoke, not a benchmark or evidence of accuracy. The base model continuation was not a clean final-answer line and was marked as a parse failure.

## HumanEval raw generation (experimental)

`bench_lab.humaneval_generate` reads local HumanEval JSONL or gzip JSONL and feeds the exact prompt prefix to a local causal model. It retains only `task_id` and `prompt` from the input; canonical solutions and tests are not sent to the model. It writes raw `task_id`/`completion` rows plus sample index, prompt hash, input-file SHA-256 and generation settings. The supplied model label is user-attested, not a verified weight hash. No generated code is executed or graded by this command.

```bash
python -m bench_lab.humaneval_generate --input HumanEval.jsonl.gz --out completions.jsonl --model /path/to/local/model --model-label MODEL_AND_REVISION --samples 1 --device cuda --dtype bfloat16
```

Outputs are unjudged raw continuations and may be invalid or truncated. Compatibility with the official evaluator has not been validated here. Evaluating generated code requires appropriate isolation; do not execute untrusted outputs on the host. Tool use and a sandboxed code evaluator remain out of scope for this prototype.

Operational smoke: one greedy completion for HumanEval/0 was generated on CUDA with Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, max 32 new tokens. This is not a score. The source was [OpenAI HumanEval data at revision b9453e8](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf/data), gzip SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`.

## MBPP prompt preparation (experimental)

`python -m bench_lab.prepare_mbpp /path/to/mbpp.jsonl --out /path/to/mbpp-test-prompts.jsonl --split test` projects the documented test IDs 11–510 into zero-shot prompts from each description and supplied test list. It records the source SHA-256, line, split and protocol. It does not include the canonical solution or challenge tests, execute code, or grade outputs.

Generate raw continuations with `python -m bench_lab.humaneval_generate --input /path/to/mbpp-test-prompts.jsonl --out /path/to/completions.jsonl --model /path/to/local/model --model-label MODEL_AND_REVISION --samples 1 --device cuda --dtype bfloat16`. Retain the prepared file: the generation output records its input hash, not the upstream fields. Outputs may be truncated or invalid.

This zero-shot prompt is not the upstream three-shot protocol. The raw generator performs no evaluation; do not execute untrusted completions on the host. The source conversion check used [upstream MBPP](https://github.com/google-research/google-research/tree/49a903f099d140bc4793760b115ded6cc2845e2b/mbpp), JSONL SHA-256 `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f`: 500 test prompts were prepared. One greedy completion for MBPP/11 was generated on CUDA with Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, max 32 new tokens. This is an operational smoke, not a benchmark result.
