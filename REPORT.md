# Reference Experiment Report

## Scope

This report records one expanded smoke-scale run of rank-8 LoRA supervised fine-tuning on `Qwen/Qwen2.5-0.5B-Instruct` using selected `Team-ACE/ToolACE` assistant targets. It tests whether the local pipeline can improve strict ToolACE-format generation under a fixed configuration. It is not an official ToolACE-model reproduction, a BFCL score, a production-agent evaluation, or an independent confirmatory experiment. The checked rerun saved its local artifacts under the UTC timestamp `2026-08-18T09:11:26Z`.

## Configuration

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Dataset | `Team-ACE/ToolACE` |
| Dataset revision | `6bda777c88d21e5a204703c1ee45597a8fa4f734` |
| Dataset file SHA-256 | `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e` |
| Seed | `20260813` |
| Training targets | 256: 128 calls, 128 ordinary/clarification responses |
| Evaluation targets | 64: 32 calls, 32 ordinary/clarification responses |
| Distinct training conversations | 240 |
| Distinct evaluation conversations | 56 |
| Conversation overlap | 0 |
| Epochs | 1 |
| Batch / accumulation | 1 / 4 |
| Optimizer | AdamW, learning rate `2e-4`, weight decay `0.01`, epsilon `1e-6` |
| Sequence / generation limit | 1,024 / 256 tokens |
| LoRA | rank 8, alpha 16, dropout 0.05; Q/K/V/O attention projections |
| Trainable parameters | 1,081,344 / 495,114,112 (0.218%) |
| Reference runtime | Python 3.12.5, PyTorch 2.13.0, Transformers 5.15.0, PEFT 0.20.0, macOS arm64, Apple MPS |

The content-hash split is conversation-disjoint. Evaluation is deliberately balanced between calls and non-calls and is therefore not prevalence-calibrated. The 256 training targets came from 240 conversations, and the 64 evaluation targets came from 56 conversations because some conversations contributed more than one eligible assistant target. The selector examined 1,056 assistant turns, skipped 94 over the 1,024-token limit, and skipped one duplicate conversation before filling the quotas.

## Training outcome

The checked run completed 256 microbatches and 64 optimizer steps in 227.2 seconds of training. Mean target-token training loss across the single epoch was `0.7052`. This is the observed training objective, not validation loss and not evidence of generalization by itself. Explicit checks found no non-finite saved adapter parameters.

An immediately preceding run with the same configuration stopped before optimizer update 36 when the MPS backend produced a non-finite accumulated gradient. The finite-gradient guard raised before the optimizer could mutate the adapter, and no artifact was saved. The identical rerun completed. This demonstrates the intended fail-before-mutation behavior but also means this MPS workflow is not guaranteed to complete on its first attempt; repeated failure should be handled with `--device cpu`.

## Held-out development results

| Metric | Base | LoRA SFT | Difference |
|---|---:|---:|---:|
| Call/no-call accuracy | 62.50% (40/64) | 73.44% (47/64) | +10.94 pp |
| Tool-call recall | 43.75% (14/32) | 90.63% (29/32) | +46.88 pp |
| Tool-call precision | 70.00% (14/20) | 67.44% (29/43) | −2.56 pp |
| Non-call accuracy | 81.25% (26/32) | 56.25% (18/32) | −25.00 pp |
| Exact tool names on call targets | 31.25% (10/32) | 68.75% (22/32) | +37.50 pp |
| Whitespace-normalized exact calls | 25.00% (8/32) | 43.75% (14/32) | +18.75 pp |
| Exact assistant text | 12.50% (8/64) | 18.75% (12/64) | +6.25 pp |
| Predictions reaching 256-token limit | 8 | 0 | −8 |
| Targets exceeding 256-token limit | 0 | 0 | 0 |

The base confusion counts were 14 true calls, 18 missed calls, 6 false calls, and 26 correct non-calls. The adapted model produced 29 true calls, 3 missed calls, 14 false calls, and 18 correct non-calls.

## Interpretation

On this selected holdout, the adapter made Qwen substantially more willing to emit parser-valid ToolACE calls and improved exact tool-name and exact-call matching. It recovered 15 additional call targets but also created 8 additional false calls: predicted calls increased from 20 to 43, precision declined slightly, and non-call accuracy fell by 25 percentage points. The result supports the narrow conclusion that the implementation can move the checkpoint toward the supervised serialization pattern; it does not establish robust tool-use improvement.

Each observation changes an overall 64-target rate by 1.5625 percentage points and a call-only or non-call-only rate by 3.125 percentage points. This is less discrete than the earlier 16-target study, but no repeated-seed distribution, independent benchmark, or model-refitting uncertainty is available. Differences should therefore be treated as descriptive development evidence rather than stable performance estimates.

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

- Establish an independent, deduplicated, preferably schema-disjoint benchmark before interpreting further sample-size increases as evidence of external generalization.
- Repeat training across seeds and report paired, per-target changes with uncertainty.
- Replace exact-string-only argument assessment with parsed schema, type, required-field, and semantic-equivalence checks.
- Evaluate native tool-call serialization, safe execution success, tool-result handling, multi-step completion, and final-answer correctness.
- Audit the strict parser's excluded alternate ToolACE formats and quantify selection bias.
- Preserve a realistic call prevalence or report results over several prevalence scenarios.
- Keep tool execution outside the model process behind an explicit allowlist, argument validation, timeouts, least privilege, and audit logging.
