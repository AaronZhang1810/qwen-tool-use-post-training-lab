#!/usr/bin/env python3
"""Run a small, reproducible tool-use supervised fine-tuning experiment.

The script downloads a pinned Apache-2.0 instruction model and a pinned
Apache-2.0 ToolACE snapshot, creates a conversation-disjoint train/evaluation
split, evaluates the base model, trains a LoRA adapter, evaluates the adapted
model, and writes local artifacts. It never executes tools from the dataset.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
from typing import Any, Iterable, Sequence


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATASET_ID = "Team-ACE/ToolACE"
DATASET_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
DATASET_FILENAME = "data.json"
DATASET_SHA256 = "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"
DATASET_MAX_BYTES = 80 * 1024 * 1024
MODEL_LICENSE = "Apache-2.0"
DATASET_LICENSE = "Apache-2.0"
DEFAULT_TRAIN_SAMPLES = 256
DEFAULT_EVAL_SAMPLES = 64


@dataclass(frozen=True)
class EncodedSample:
    """One assistant target plus the tokenized prompt/target training sequence."""

    sample_id: str
    conversation_id: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    target_text: str
    expected_tool_names: tuple[str, ...] | None

    @property
    def expects_call(self) -> bool:
        return self.expected_tool_names is not None


@dataclass(frozen=True)
class RunConfig:
    model_id: str
    model_revision: str
    dataset_id: str
    dataset_revision: str
    seed: int
    train_samples: int
    eval_samples: int
    max_length: int
    max_new_tokens: int
    epochs: int
    learning_rate: float
    batch_size: int
    gradient_accumulation: int
    lora_rank: int
    lora_alpha: int
    device: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA tool-use SFT on Qwen2.5-0.5B-Instruct and ToolACE."
    )
    parser.add_argument(
        "--accept-downloads",
        action="store_true",
        help="Acknowledge the pinned model/dataset downloads and their Apache-2.0 licenses.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast standard-library tests without downloading or training.",
    )
    parser.add_argument("--train-samples", type=int, default=DEFAULT_TRAIN_SAMPLES)
    parser.add_argument("--eval-samples", type=int, default=DEFAULT_EVAL_SAMPLES)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Default auto order: CUDA, Apple MPS, CPU.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--seed", type=int, default=20260813)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    integer_minima = {
        "train_samples": (args.train_samples, 4),
        "eval_samples": (args.eval_samples, 2),
        "max_length": (args.max_length, 256),
        "max_new_tokens": (args.max_new_tokens, 8),
        "epochs": (args.epochs, 1),
        "batch_size": (args.batch_size, 1),
        "gradient_accumulation": (args.gradient_accumulation, 1),
        "lora_rank": (args.lora_rank, 1),
        "lora_alpha": (args.lora_alpha, 1),
    }
    for name, (value, minimum) in integer_minima.items():
        if value < minimum:
            raise ValueError(f"--{name.replace('_', '-')} must be at least {minimum}")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive and finite")


def require_dependencies() -> dict[str, Any]:
    try:
        import torch
        import transformers
        import peft
        import huggingface_hub
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Create the virtual environment and run "
            "`python -m pip install -r requirements.txt` first.\n"
            f"Original error: {exc}"
        ) from exc
    return {
        "torch": torch,
        "transformers": transformers,
        "peft": peft,
        "huggingface_hub": huggingface_hub,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(huggingface_hub: Any) -> Path:
    print(f"Downloading pinned dataset {DATASET_ID}@{DATASET_REVISION[:12]}...")
    downloaded = Path(
        huggingface_hub.hf_hub_download(
            repo_id=DATASET_ID,
            filename=DATASET_FILENAME,
            repo_type="dataset",
            revision=DATASET_REVISION,
        )
    )
    size = downloaded.stat().st_size
    if size > DATASET_MAX_BYTES:
        raise RuntimeError(f"Dataset file is unexpectedly large: {size:,} bytes")
    actual_sha = sha256_file(downloaded)
    if actual_sha != DATASET_SHA256:
        raise RuntimeError(
            "Pinned ToolACE checksum mismatch. Refusing to parse the file.\n"
            f"Expected: {DATASET_SHA256}\nActual:   {actual_sha}"
        )
    return downloaded


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not records:
        raise ValueError("ToolACE data.json must contain a nonempty JSON array")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Dataset record {index} is not an object")
        if not isinstance(record.get("system"), str) or not record["system"].strip():
            raise ValueError(f"Dataset record {index} lacks a system prompt")
        turns = record.get("conversations")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"Dataset record {index} lacks conversations")
        for turn in turns:
            if not isinstance(turn, dict) or turn.get("from") not in {
                "user",
                "assistant",
                "tool",
            }:
                raise ValueError(f"Dataset record {index} has an invalid turn")
            if not isinstance(turn.get("value"), str):
                raise ValueError(f"Dataset record {index} has a non-text turn")
    return records


def split_top_level(text: str) -> list[str] | None:
    """Split comma-separated expressions without splitting inside nested syntax."""

    pieces: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for index, character in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif character == "," and depth == 0:
            pieces.append(text[start:index].strip())
            start = index + 1
    if quote is not None or depth != 0:
        return None
    pieces.append(text[start:].strip())
    return pieces if all(pieces) else None


def parse_tool_names(text: str) -> tuple[str, ...] | None:
    """Parse ToolACE's strict ``[Function(key=value), ...]`` target syntax."""

    stripped = text.strip()
    if len(stripped) < 4 or not stripped.startswith("[") or not stripped.endswith("]"):
        return None
    calls = split_top_level(stripped[1:-1].strip())
    if not calls:
        return None
    names: list[str] = []
    for call in calls:
        opening = call.find("(")
        if opening <= 0 or not call.endswith(")"):
            return None
        name = call[:opening].strip()
        if not name or any(character in name for character in "[]{}()"):
            return None
        arguments = call[opening + 1 : -1]
        try:
            parsed = ast.parse(f"f({arguments})", mode="eval")
        except SyntaxError:
            return None
        if not isinstance(parsed.body, ast.Call):
            return None
        names.append(name)
    return tuple(names)


def target_category(text: str) -> str | None:
    """Classify a target conservatively as a strict call, text, or ambiguous.

    ToolACE contains a small number of alternate or malformed call renderings.
    They are useful for other research questions but must not be mislabeled as
    ordinary no-call responses in this strict-format experiment.
    """

    if parse_tool_names(text) is not None:
        return "call"
    stripped = text.lstrip()
    if not stripped or stripped[0] in "[({":
        return None
    return "text"


def normalize_call_whitespace(text: str) -> str:
    """Remove whitespace outside quoted strings for a formatting-tolerant match."""

    output: list[str] = []
    quote: str | None = None
    escaped = False
    for character in text.strip():
        if quote is not None:
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
        elif character in {"'", '"'}:
            quote = character
            output.append(character)
        elif not character.isspace():
            output.append(character)
    return "".join(output)


def conversation_id(record: dict[str, Any]) -> str:
    """Hash conversation content so duplicate rows cannot cross data splits."""

    payload = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def assigned_split(identifier: str, seed: int) -> str:
    value = hashlib.sha256(f"{seed}:{identifier}".encode("ascii")).digest()[0]
    return "evaluation" if value < 51 else "training"


def map_turn(role: str, value: str) -> dict[str, str]:
    if role == "tool":
        return {"role": "user", "content": "[TOOL RESULT]\n" + value}
    return {"role": role, "content": value}


def encode_target(
    tokenizer: Any,
    messages: list[dict[str, str]],
    target_text: str,
    max_length: int,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    # Transformers 4 returns token IDs directly; Transformers 5 returns a
    # BatchEncoding even when no tensor type was requested.
    if isinstance(prompt_ids, Mapping):
        prompt_ids = prompt_ids["input_ids"]
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
        target_ids.append(eos_id)
    if not prompt_ids or not target_ids or len(prompt_ids) + len(target_ids) > max_length:
        return None
    return tuple(int(value) for value in prompt_ids), tuple(int(value) for value in target_ids)


def choose_balanced(samples: dict[str, list[EncodedSample]], total: int) -> list[EncodedSample]:
    call_quota = total // 2
    text_quota = total - call_quota
    selected = samples["call"][:call_quota] + samples["text"][:text_quota]
    if len(selected) < total:
        used_call = min(call_quota, len(samples["call"]))
        used_text = min(text_quota, len(samples["text"]))
        leftovers = samples["call"][used_call:] + samples["text"][used_text:]
        selected.extend(leftovers[: total - len(selected)])
    return selected


def class_quotas(total: int) -> dict[str, int]:
    """Return the desired call/non-call counts for a balanced sample."""

    return {"call": total // 2, "text": total - (total // 2)}


def collect_samples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    train_count: int,
    eval_count: int,
    max_length: int,
    seed: int,
) -> tuple[list[EncodedSample], list[EncodedSample], dict[str, Any]]:
    pools = {
        "training": {"call": [], "text": []},
        "evaluation": {"call": [], "text": []},
    }
    row_indices = list(range(len(records)))
    random.Random(seed).shuffle(row_indices)
    skipped_too_long = 0
    examined_targets = 0
    duplicate_conversations_skipped = 0
    seen_conversations: set[str] = set()
    quotas = {
        "training": class_quotas(train_count),
        "evaluation": class_quotas(eval_count),
    }

    for row_index in row_indices:
        record = records[row_index]
        identifier = conversation_id(record)
        if identifier in seen_conversations:
            duplicate_conversations_skipped += 1
            continue
        seen_conversations.add(identifier)
        split = assigned_split(identifier, seed)
        context = [{"role": "system", "content": record["system"]}]
        assistant_index = 0
        for turn in record["conversations"]:
            role = turn["from"]
            value = turn["value"]
            if role != "assistant":
                context.append(map_turn(role, value))
                continue
            examined_targets += 1
            names = parse_tool_names(value)
            category = target_category(value)
            if category is None:
                context.append(map_turn("assistant", value))
                assistant_index += 1
                continue
            if len(pools[split][category]) < quotas[split][category]:
                encoded = encode_target(tokenizer, context, value, max_length)
                if encoded is None:
                    skipped_too_long += 1
                else:
                    prompt_ids, target_ids = encoded
                    pools[split][category].append(
                        EncodedSample(
                            sample_id=f"{identifier}:{assistant_index}",
                            conversation_id=identifier,
                            prompt_ids=prompt_ids,
                            target_ids=target_ids,
                            target_text=value,
                            expected_tool_names=names,
                        )
                    )
            context.append(map_turn("assistant", value))
            assistant_index += 1
        if all(
            len(pools[split_name][category]) >= quotas[split_name][category]
            for split_name in pools
            for category in ("call", "text")
        ):
            break

    training = choose_balanced(pools["training"], train_count)
    evaluation = choose_balanced(pools["evaluation"], eval_count)
    random.Random(seed + 1).shuffle(training)
    random.Random(seed + 2).shuffle(evaluation)
    if len(training) < train_count or len(evaluation) < eval_count:
        raise RuntimeError(
            "Could not collect enough within-length examples. Increase --max-length "
            "or reduce --train-samples/--eval-samples."
        )
    train_conversations = {sample.conversation_id for sample in training}
    eval_conversations = {sample.conversation_id for sample in evaluation}
    if train_conversations & eval_conversations:
        raise AssertionError("Conversation-level split leakage detected")
    audit = {
        "examined_assistant_targets": examined_targets,
        "skipped_too_long": skipped_too_long,
        "duplicate_conversations_skipped": duplicate_conversations_skipped,
        "training": {
            "samples": len(training),
            "tool_calls": sum(sample.expects_call for sample in training),
            "ordinary_or_clarification": sum(not sample.expects_call for sample in training),
            "conversations": len(train_conversations),
        },
        "evaluation": {
            "samples": len(evaluation),
            "tool_calls": sum(sample.expects_call for sample in evaluation),
            "ordinary_or_clarification": sum(not sample.expects_call for sample in evaluation),
            "conversations": len(eval_conversations),
        },
        "conversation_overlap": 0,
    }
    return training, evaluation, audit


def detect_device(torch: Any, requested: str) -> Any:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS was requested but is unavailable")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def synchronize_device(torch: Any, device: Any) -> None:
    """Surface asynchronous accelerator failures at the relevant operation."""

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def load_model_and_tokenizer(modules: dict[str, Any], device: Any) -> tuple[Any, Any]:
    torch = modules["torch"]
    transformers = modules["transformers"]
    print(f"Downloading/loading pinned model {MODEL_ID}@{MODEL_REVISION[:12]}...")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    model_kwargs = {
        "revision": MODEL_REVISION,
        "trust_remote_code": False,
        "use_safetensors": True,
        "dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if device.type == "mps":
        # The eager attention path avoids version-specific MPS SDPA instability
        # near long sequence boundaries. The experiment favors reliability over
        # maximum throughput on a laptop.
        model_kwargs["attn_implementation"] = "eager"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        **model_kwargs,
    )
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.to(device)
    return model, tokenizer


def collate(samples: Sequence[EncodedSample], tokenizer: Any, torch: Any) -> dict[str, Any]:
    sequences = [list(sample.prompt_ids + sample.target_ids) for sample in samples]
    labels = [([-100] * len(sample.prompt_ids)) + list(sample.target_ids) for sample in samples]
    maximum = max(len(sequence) for sequence in sequences)
    pad_id = int(tokenizer.pad_token_id)
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    for sequence, label in zip(sequences, labels):
        padding = maximum - len(sequence)
        input_rows.append(sequence + [pad_id] * padding)
        label_rows.append(label + [-100] * padding)
        mask_rows.append([1] * len(sequence) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
    }


def batches(
    samples: Sequence[EncodedSample], batch_size: int
) -> Iterable[Sequence[EncodedSample]]:
    for start in range(0, len(samples), batch_size):
        yield samples[start : start + batch_size]


def add_lora(model: Any, peft: Any, rank: int, alpha: int) -> Any:
    config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        revision=MODEL_REVISION,
    )
    adapted = peft.get_peft_model(model, config)
    trainable = sum(parameter.numel() for parameter in adapted.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in adapted.parameters())
    print(f"Trainable LoRA parameters: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")
    return adapted


def train_adapter(
    model: Any,
    samples: list[EncodedSample],
    tokenizer: Any,
    torch: Any,
    device: Any,
    *,
    epochs: int,
    batch_size: int,
    gradient_accumulation: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    model.train()
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    except (AttributeError, TypeError):
        print("Warning: gradient checkpointing could not be enabled; continuing.")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # Pin the scalar optimizer implementation to reduce backend-dependent
    # behavior. Its overhead is modest for this roughly one-million-parameter
    # adapter; explicit finite checks below remain the actual safety boundary.
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=0.01,
        eps=1e-6,
        foreach=False,
        fused=False,
    )
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, float | int]] = []
    optimizer_steps = 0
    micro_steps = 0
    accumulated_micro_batches = 0
    started = time.perf_counter()

    for epoch in range(epochs):
        order = list(samples)
        random.Random(seed + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_batches = 0
        batch_list = list(batches(order, batch_size))
        for batch_index, sample_batch in enumerate(batch_list):
            tensors = {
                name: value.to(device)
                for name, value in collate(sample_batch, tokenizer, torch).items()
            }
            loss = model(**tensors).loss
            synchronize_device(torch, device)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss before backward "
                    f"(epoch={epoch + 1}, sample={sample_batch[-1].sample_id}). "
                    "No adapter was saved. Rerun the command; if this recurs on "
                    "MPS, add `--device cpu`."
                )
            group_start = (batch_index // gradient_accumulation) * gradient_accumulation
            group_size = min(
                gradient_accumulation,
                len(batch_list) - group_start,
            )
            (loss / group_size).backward()
            epoch_loss += float(loss.detach().cpu())
            epoch_batches += 1
            micro_steps += 1
            accumulated_micro_batches += 1
            is_last = batch_index == len(batch_list) - 1
            if accumulated_micro_batches == gradient_accumulation or is_last:
                try:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        parameters,
                        max_norm=1.0,
                        error_if_nonfinite=True,
                        foreach=False,
                    )
                    synchronize_device(torch, device)
                except RuntimeError as exc:
                    raise RuntimeError(
                        "A non-finite LoRA gradient was detected before the optimizer "
                        f"step (epoch={epoch + 1}, sample={sample_batch[-1].sample_id}). "
                        "No corrupted adapter was saved. Rerun the command; if this "
                        "recurs on MPS, add `--device cpu`."
                    ) from exc
                optimizer.step()
                synchronize_device(torch, device)
                nonfinite_parameters = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad and not torch.isfinite(parameter).all()
                ]
                if nonfinite_parameters:
                    raise RuntimeError(
                        "The optimizer produced non-finite LoRA parameters after "
                        f"epoch {epoch + 1}, optimizer step {optimizer_steps + 1}: "
                        + ", ".join(nonfinite_parameters[:3])
                    )
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                accumulated_micro_batches = 0
                if optimizer_steps == 1 or optimizer_steps % 4 == 0:
                    mean_so_far = epoch_loss / epoch_batches
                    print(
                        f"epoch={epoch + 1}/{epochs} step={optimizer_steps} "
                        f"mean_loss={mean_so_far:.4f} "
                        f"grad_norm={float(gradient_norm.detach().cpu()):.4f}"
                    )
        history.append(
            {
                "epoch": epoch + 1,
                "mean_training_loss": epoch_loss / max(epoch_batches, 1),
            }
        )
    model.config.use_cache = True
    return {
        "epochs": history,
        "optimizer_steps": optimizer_steps,
        "micro_batches": micro_steps,
        "elapsed_seconds": time.perf_counter() - started,
    }


def generate_one(
    model: Any,
    sample: EncodedSample,
    tokenizer: Any,
    torch: Any,
    device: Any,
    max_new_tokens: int,
) -> str:
    input_ids = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    continuation = generated[0, input_ids.shape[1] :].detach().cpu().tolist()
    return tokenizer.decode(continuation, skip_special_tokens=True).strip()


def evaluate(
    label: str,
    model: Any,
    samples: list[EncodedSample],
    tokenizer: Any,
    torch: Any,
    device: Any,
    max_new_tokens: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"Evaluating {label} on {len(samples)} held-out targets...")
    model.eval()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, sample in enumerate(samples, start=1):
        prediction = generate_one(
            model,
            sample,
            tokenizer,
            torch,
            device,
            max_new_tokens,
        )
        predicted_names = parse_tool_names(prediction)
        expected_names = sample.expected_tool_names
        rows.append(
            {
                "sample_id": sample.sample_id,
                "expected_call": expected_names is not None,
                "predicted_call": predicted_names is not None,
                "expected_tool_names": list(expected_names) if expected_names else None,
                "predicted_tool_names": list(predicted_names) if predicted_names else None,
                "target": sample.target_text,
                "prediction": prediction,
                "prediction_tokens": len(
                    tokenizer.encode(prediction, add_special_tokens=False)
                ),
                "exact_text": prediction.strip() == sample.target_text.strip(),
                "normalized_call_exact": (
                    expected_names is not None
                    and normalize_call_whitespace(prediction)
                    == normalize_call_whitespace(sample.target_text)
                ),
                "tool_names_exact": (
                    expected_names is not None and predicted_names == expected_names
                ),
            }
        )
        print(f"  {label}: {index}/{len(samples)}", end="\r", flush=True)
    print(" " * 50, end="\r")
    expected_positive = sum(row["expected_call"] for row in rows)
    expected_negative = len(rows) - expected_positive
    predicted_positive = sum(row["predicted_call"] for row in rows)
    true_positive = sum(
        row["expected_call"] and row["predicted_call"] for row in rows
    )
    true_negative = sum(
        not row["expected_call"] and not row["predicted_call"] for row in rows
    )

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    metrics = {
        "label": label,
        "n": len(rows),
        "expected_tool_calls": expected_positive,
        "expected_non_calls": expected_negative,
        "predicted_tool_calls": predicted_positive,
        "call_decision_accuracy": ratio(true_positive + true_negative, len(rows)),
        "tool_call_precision": ratio(true_positive, predicted_positive),
        "tool_call_recall": ratio(true_positive, expected_positive),
        "non_call_accuracy": ratio(true_negative, expected_negative),
        "valid_call_syntax_rate_on_call_targets": ratio(true_positive, expected_positive),
        "tool_name_exact_accuracy_on_call_targets": ratio(
            sum(row["tool_names_exact"] for row in rows), expected_positive
        ),
        "normalized_exact_call_accuracy_on_call_targets": ratio(
            sum(row["normalized_call_exact"] for row in rows), expected_positive
        ),
        "exact_assistant_text_accuracy": ratio(
            sum(row["exact_text"] for row in rows), len(rows)
        ),
        "predictions_reaching_generation_budget": sum(
            row["prediction_tokens"] >= max_new_tokens for row in rows
        ),
        "targets_exceeding_generation_budget": sum(
            len(sample.target_ids) > max_new_tokens for sample in samples
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return metrics, rows


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_self_test() -> None:
    valid = '[Get Weather(city="Boston", date="2026-08-14"), Log(value=[1, 2])]'
    assert parse_tool_names(valid) == ("Get Weather", "Log")
    assert parse_tool_names("I would ask for the city first.") is None
    assert parse_tool_names("[broken(") is None
    assert target_category(valid) == "call"
    assert target_category("I would ask for the city first.") == "text"
    assert target_category("{alternate-call-format}") is None
    assert normalize_call_whitespace('[f(city = "New York")]') == '[f(city="New York")]'
    fake_record = {
        "system": "tools",
        "conversations": [{"from": "user", "value": "question"}],
    }
    identifier = conversation_id(fake_record)
    assert assigned_split(identifier, 7) in {"training", "evaluation"}
    assert identifier == conversation_id(dict(fake_record))

    class FakeTokenizer:
        eos_token_id = 99

        def apply_chat_template(self, *_: Any, **__: Any) -> dict[str, list[int]]:
            return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

        def encode(self, *_: Any, **__: Any) -> list[int]:
            return [4, 5]

    encoded = encode_target(FakeTokenizer(), [], "target", 16)
    assert encoded == ((1, 2, 3), (4, 5, 99))
    defaults = parse_args([])
    assert defaults.train_samples == DEFAULT_TRAIN_SAMPLES
    assert defaults.eval_samples == DEFAULT_EVAL_SAMPLES
    print("Self-test passed: call parser, normalization, and deterministic splitting.")


def run(args: argparse.Namespace) -> Path:
    validate_args(args)
    if not args.accept_downloads:
        raise SystemExit(
            "This run downloads pinned Apache-2.0 assets:\n"
            f"  model:   {MODEL_ID}@{MODEL_REVISION}\n"
            f"  dataset: {DATASET_ID}@{DATASET_REVISION}\n"
            "Review README.md, then rerun with --accept-downloads."
        )
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    modules = require_dependencies()
    torch = modules["torch"]
    seed_everything(torch, args.seed)
    device = detect_device(torch, args.device)
    print(f"Selected device: {device}")

    dataset_path = download_dataset(modules["huggingface_hub"])
    records = load_dataset(dataset_path)
    model, tokenizer = load_model_and_tokenizer(modules, device)
    training, evaluation, split_audit = collect_samples(
        records,
        tokenizer,
        train_count=args.train_samples,
        eval_count=args.eval_samples,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(json.dumps(split_audit, indent=2, sort_keys=True))

    base_metrics, base_rows = evaluate(
        "base",
        model,
        evaluation,
        tokenizer,
        torch,
        device,
        args.max_new_tokens,
    )
    model = add_lora(model, modules["peft"], args.lora_rank, args.lora_alpha)
    training_metrics = train_adapter(
        model,
        training,
        tokenizer,
        torch,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    tuned_metrics, tuned_rows = evaluate(
        "lora_sft",
        model,
        evaluation,
        tokenizer,
        torch,
        device,
        args.max_new_tokens,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_dir.resolve() / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    config = RunConfig(
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        dataset_id=DATASET_ID,
        dataset_revision=DATASET_REVISION,
        seed=args.seed,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        device=str(device),
    )
    metrics = {
        "scope": (
            "Smoke-scale, conversation-disjoint ToolACE holdout; not BFCL, not an "
            "independent confirmatory benchmark, and no tools were executed."
        ),
        "config": asdict(config),
        "sources": {
            "model_license": MODEL_LICENSE,
            "dataset_license": DATASET_LICENSE,
            "dataset_file_sha256": DATASET_SHA256,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": modules["torch"].__version__,
            "transformers": modules["transformers"].__version__,
            "peft": modules["peft"].__version__,
            "huggingface_hub": modules["huggingface_hub"].__version__,
        },
        "split_audit": split_audit,
        "training": training_metrics,
        "base": base_metrics,
        "lora_sft": tuned_metrics,
        "delta": {
            key: (
                tuned_metrics[key] - base_metrics[key]
                if isinstance(base_metrics.get(key), (int, float))
                and isinstance(tuned_metrics.get(key), (int, float))
                and not isinstance(base_metrics.get(key), bool)
                else None
            )
            for key in base_metrics
            if key.endswith("accuracy") or key.endswith("recall") or key.endswith("precision")
        },
    }
    write_json(run_dir / "metrics.json", metrics)
    write_jsonl(run_dir / "base_predictions.jsonl", base_rows)
    write_jsonl(run_dir / "lora_sft_predictions.jsonl", tuned_rows)
    print("\nBase metrics:")
    print(json.dumps(base_metrics, indent=2, sort_keys=True))
    print("\nLoRA-SFT metrics:")
    print(json.dumps(tuned_metrics, indent=2, sort_keys=True))
    print(f"\nSaved local artifacts to: {run_dir}")
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
