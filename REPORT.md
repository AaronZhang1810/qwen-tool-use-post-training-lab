# Reference Experiment Report

## Scope

This report records one smoke-scale development run of rank-8 LoRA supervised fine-tuning on `Qwen/Qwen2.5-0.5B-Instruct` using selected `Team-ACE/ToolACE` assistant targets. It tests whether the local pipeline can improve strict ToolACE-format generation under a fixed configuration. It is not an official ToolACE-model reproduction, a BFCL score, a production-agent evaluation, or an independent confirmatory experiment. The final checked rerun began on 2026-08-13 and saved its artifacts at `2026-08-13T14:02:39Z`.

## Configuration

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Dataset | `Team-ACE/ToolACE` |
| Dataset revision | `6bda777c88d21e5a204703c1ee45597a8fa4f734` |
| Dataset file SHA-256 | `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e` |
| Seed | `20260813` |
| Training targets | 64: 32 calls, 32 ordinary/clarification responses |
| Evaluation targets | 16: 8 calls, 8 ordinary/clarification responses |
| Distinct training conversations | 60 |
| Distinct evaluation conversations | 14 |
| Conversation overlap | 0 |
| Epochs | 1 |
| Batch / accumulation | 1 / 4 |
| Optimizer | AdamW, learning rate `2e-4`, weight decay `0.01`, epsilon `1e-6` |
| Sequence / generation limit | 1,024 / 256 tokens |
| LoRA | rank 8, alpha 16, dropout 0.05; Q/K/V/O attention projections |
| Trainable parameters | 1,081,344 / 495,114,112 (0.218%) |
| Reference runtime | Python 3.12.5, PyTorch 2.8.0, macOS arm64, Apple MPS |

The content-hash split is conversation-disjoint. Evaluation is deliberately balanced between calls and non-calls and is therefore not prevalence-calibrated. Sixteen targets came from fourteen conversations because two conversations contributed more than one eligible assistant target.

## Training outcome

The run completed 64 microbatches and 16 optimizer steps. Mean target-token training loss across the single epoch was `0.8966`. This is the observed training objective, not validation loss and not evidence of generalization by itself. Explicit checks found no non-finite saved adapter parameters.

## Held-out development results

| Metric | Base | LoRA SFT | Difference |
|---|---:|---:|---:|
| Call/no-call accuracy | 68.75% (11/16) | 87.50% (14/16) | +18.75 pp |
| Tool-call recall | 50.00% (4/8) | 100.00% (8/8) | +50.00 pp |
| Tool-call precision | 80.00% (4/5) | 80.00% (8/10) | 0.00 pp |
| Non-call accuracy | 87.50% (7/8) | 75.00% (6/8) | −12.50 pp |
| Exact tool names on call targets | 50.00% (4/8) | 87.50% (7/8) | +37.50 pp |
| Whitespace-normalized exact calls | 37.50% (3/8) | 62.50% (5/8) | +25.00 pp |
| Exact assistant text | 18.75% (3/16) | 31.25% (5/16) | +12.50 pp |
| Predictions reaching 256-token limit | 0 | 0 | 0 |
| Targets exceeding 256-token limit | 0 | 0 | 0 |

The base confusion counts were 4 true calls, 4 missed calls, 1 false call, and 7 correct non-calls. The adapted model produced 8 true calls, no missed calls, 2 false calls, and 6 correct non-calls.

## Interpretation

On this selected holdout, the adapter made Qwen substantially more willing to emit parser-valid ToolACE calls and improved exact tool-name and exact-call matching. That shift also produced one additional false call, reducing non-call accuracy. The result supports the narrow conclusion that the implementation can move the checkpoint toward the supervised serialization pattern; it does not establish robust tool-use improvement.

Each observation changes an overall 16-target rate by 6.25 percentage points and a call-only or non-call-only rate by 12.5 percentage points. No confidence interval, repeated-seed distribution, or model-refitting uncertainty is available. Differences should therefore be treated as descriptive smoke-test evidence rather than stable performance estimates.

## Reproduction command

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python run_tool_sft.py --self-test
python run_tool_sft.py --accept-downloads
```

The model and dataset are downloaded from pinned upstream revisions; the dataset file is independently checked against the SHA-256 shown above. The same seed controls content-hash split assignment, sample ordering, training ordering, and generation is greedy. Exact numerical or generated-text identity across CPU, MPS, CUDA, operating systems, and library kernels is not claimed.

## Artifact boundary

The reference run wrote a local timestamped directory containing `metrics.json`, row-level base and adapted prediction JSONL files, tokenizer metadata, and `adapter/adapter_model.safetensors`. Those files are intentionally excluded from Git. The adapter contains LoRA matrices only; users regenerate it from the pinned inputs or explicitly distribute it under the applicable upstream and project license terms.

## Limitations and next tests

- Increase training and evaluation size only after establishing an independent, deduplicated, preferably schema-disjoint benchmark.
- Repeat training across seeds and report paired, per-target changes with uncertainty.
- Replace exact-string-only argument assessment with parsed schema, type, required-field, and semantic-equivalence checks.
- Evaluate native tool-call serialization, safe execution success, tool-result handling, multi-step completion, and final-answer correctness.
- Audit the strict parser's excluded alternate ToolACE formats and quantify selection bias.
- Preserve a realistic call prevalence or report results over several prevalence scenarios.
- Keep tool execution outside the model process behind an explicit allowlist, argument validation, timeouts, least privilege, and audit logging.
