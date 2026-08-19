# Small-LLM Tool-Use Post-Training Lab

A compact, laptop-runnable experiment that adapts the Apache-2.0 [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) checkpoint to the Apache-2.0 [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE) function-calling format. One Python script downloads pinned upstream snapshots, constructs a conversation-disjoint development split, evaluates the base model, performs LoRA supervised fine-tuning, evaluates the adapted model on the same held-out targets, and saves a reusable adapter.

This is an expanded smoke-scale post-training study, not a production agent or an official BFCL result. It learns to emit ToolACE-style call text; it does not execute tools.

## Reference result

The checked [report](REPORT.md) records one 256-target training run and a balanced 64-target held-out development evaluation on Apple MPS.

| Metric | Base Qwen | LoRA SFT |
|---|---:|---:|
| Call/no-call accuracy | 62.5% | 73.4% |
| Tool-call recall | 43.8% | 90.6% |
| Tool-call precision | 70.0% | 67.4% |
| Exact tool names on call targets | 31.3% | 68.8% |
| Whitespace-normalized exact calls | 25.0% | 43.8% |
| Non-call accuracy | 81.3% | 56.3% |

These remain descriptive results from selected ToolACE targets. One target moves the overall 64-target rate by 1.5625 percentage points and a 32-target class-specific rate by 3.125 points. The evaluation distribution is deliberately balanced, and no repeated-seed interval or independent benchmark is reported. The increase in call recall came with substantially more false calls: predicted calls rose from 20 to 43, while precision fell from 70.0% to 67.4%.

## What the script does

1. Downloads one checksum-pinned ToolACE JSON file and a commit-pinned Qwen checkpoint after explicit license acknowledgement.
2. Validates every dataset record and treats all tool descriptions and outputs as inert text.
3. Hashes complete conversation content, removes encountered duplicates, and assigns whole conversations to training or evaluation before selecting assistant targets.
4. Balances selected targets between strict ToolACE calls and ordinary or clarification responses; ambiguous call-like renderings are excluded instead of mislabeled as non-calls.
5. Applies Qwen's chat template, appends the assistant target, and masks all prompt labels with `-100` so loss is calculated only on target tokens.
6. Adds rank-8 LoRA adapters to the query, key, value, and output attention projections while freezing the base checkpoint.
7. Compares greedy base and adapted generations on the same held-out targets, then saves metrics, row-level predictions, tokenizer metadata, and the LoRA adapter locally.

The exact loss construction and a complete prompt-to-token worked example are in [MATH.md](MATH.md).

## Repository contents

```text
run_tool_sft.py   complete download, split, SFT, evaluation, and save pipeline
requirements.txt exact resolved Python runtime dependencies
MATH.md           mathematical specification and concrete token-level example
REPORT.md         reference configuration, results, and limitations
LICENSE           license for this repository's original code and documentation
```

## Reproduce the reference run

The reference environment used Python 3.12.5 on Apple silicon. The script also supports CPU and CUDA, but accelerator kernels and floating-point reductions can produce small cross-platform differences.

```bash
git clone <repository-url>
cd tool-use-post-training-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python run_tool_sft.py --self-test
python run_tool_sft.py --accept-downloads
```

The final command downloads approximately one gigabyte of model files plus the roughly 37 MB dataset. `--accept-downloads` records the operator's acknowledgement; it does not replace the upstream license terms.

The default configuration is intentionally laptop-runnable:

```text
256 training targets       64 held-out targets
1 epoch                    batch size 1
gradient accumulation 4    learning rate 2e-4
maximum sequence 1024      generation budget 256
LoRA rank 8                LoRA alpha 16
seed 20260813
```

For a larger development run:

```bash
python run_tool_sft.py \
  --accept-downloads \
  --train-samples 1000 \
  --eval-samples 100 \
  --epochs 2 \
  --gradient-accumulation 8
```

Start with the default. A larger sample count is not automatically a better experiment: it still uses ToolACE for both fitting and evaluation and requires a separately designed independent benchmark.

## Local artifacts

Each completed run creates `artifacts/<UTC timestamp>/`:

```text
adapter/                       LoRA A/B tensors and tokenizer metadata
metrics.json                   configuration, environment, split audit, and metrics
base_predictions.jsonl         held-out base-model targets and generations
lora_sft_predictions.jsonl     held-out adapted-model targets and generations
```

The learned matrices are in `adapter/adapter_model.safetensors`; `adapter_config.json` records the base model, rank, alpha, and target modules. The base Qwen weights are not copied into the adapter. Loading the adapted model therefore requires both the pinned base checkpoint and the saved adapter.

Minimal inference after a successful run:

```python
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
run_dir = max(path for path in Path("artifacts").iterdir() if path.is_dir())
adapter_dir = run_dir / "adapter"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=False)
kwargs = {"revision": REVISION, "torch_dtype": torch.float32, "trust_remote_code": False}
if device.type == "mps":
    kwargs["attn_implementation"] = "eager"
base = AutoModelForCausalLM.from_pretrained(MODEL, **kwargs)
model = PeftModel.from_pretrained(base, adapter_dir).to(device).eval()

messages = [
    {"role": "system", "content": "Available tool: get_weather(city: string, date: string). Return a ToolACE-style call when appropriate."},
    {"role": "user", "content": "What will the weather be in Boston tomorrow?"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(device)
with torch.inference_mode():
    generated = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

A desired serialization is `[get_weather(city="Boston", date="tomorrow")]`. The snippet generates text only. A real agent must parse the call, validate it against an allowlisted schema, execute the registered implementation in an appropriate trust boundary, return the result to the model, and obtain a final user-facing response.

## Reproducibility and safety boundaries

- The model and dataset revisions are fixed to full upstream commit identifiers; the dataset file additionally has an exact SHA-256 check.
- The complete resolved Python runtime dependency set is exactly version-pinned. The Python interpreter, pip, and wheels are not hash-pinned, so this is version reproducibility rather than byte-for-byte supply-chain reproducibility.
- Conversation assignment, selection, training order, pair-free batching, and greedy evaluation use a fixed seed and deterministic ordering. NumPy/PyTorch kernels are not claimed to be bit-identical across operating systems or accelerators.
- On MPS, the script uses eager attention and explicit synchronization. It rejects non-finite forward losses and gradients before an optimizer update and verifies every trainable parameter after each update.
- `trust_remote_code=False` is used for model and tokenizer loading. ToolACE contents are parsed as JSON/text and are never evaluated or executed.
- Generated adapters, predictions, downloaded papers/data, virtual environments, credentials, and caches are excluded from Git.
- The lightweight GitHub Actions job runs syntax and offline self-tests only. It does not download upstream assets or reproduce the reference training run.

## Limitations

- The selected training set has 256 targets and the evaluation has 64. This reduces rate granularity relative to the earlier 64/16 run but remains too small for a stable generalization claim.
- Both splits come from ToolACE. Conversation overlap is prevented, but this is not schema-disjoint, source-independent, or confirmatory evaluation.
- The 50/50 call/non-call evaluation balance is diagnostic and does not estimate performance at a real deployment prevalence.
- ToolACE contains alternate call renderings that the strict Python-like parser excludes. This creates format-selection bias.
- Tool-call detection and syntax validity coincide under the strict parser. Exact-string scoring does not test semantic argument equivalence, schema conformance, execution success, or final-answer quality.
- Tool-result turns are represented as user text prefixed with `[TOOL RESULT]`, not Qwen-native tool-role messages.
- No tools are executed. There is no tool registry, sandbox, authorization layer, retry policy, multi-step planning loop, or production serving path.
- This experiment performs LoRA supervised fine-tuning only. It does not implement general instruction tuning from a base model, preference optimization, reinforcement learning, or online adaptation.

## Sources, attribution, and license

- Base checkpoint: [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), revision `7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0.
- Dataset: [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE), revision `6bda777c88d21e5a204703c1ee45597a8fa4f734`, Apache-2.0, file SHA-256 `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`.
- Paper: Weiwen Liu et al., [“ToolACE: Winning the Points of LLM Function Calling”](https://proceedings.iclr.cc/paper_files/paper/2025/hash/663865ea167425c6c562cb0b6bcf76c7-Abstract-Conference.html), ICLR 2025.

The original code and documentation in this repository are released under the [MIT License](LICENSE). The Qwen checkpoint, ToolACE dataset, generated adapter, and Python dependencies remain governed by their respective upstream licenses; they are not redistributed or relicensed by this repository.
