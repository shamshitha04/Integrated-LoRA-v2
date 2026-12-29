"""Single generic bf16 LoRA SFT trainer for Integrated LoRA (reused across M4-M7).

Enforces frozen base weights (Vision Encoder, tied embeddings/lm_head, RMSNorm,
and Conv1d excluded), completion-only loss masking (-100 on prompt tokens),
dynamic batch padding, gradient checkpointing, and peak GPU memory logging.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prep import tokenize_sft_example  # noqa: E402
from src.model import load_base_model_and_tokenizer  # noqa: E402


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 3)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PreTokenizedSFTDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def _make_collator(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _load_and_tokenize(
    path: Path, tokenizer: Any, max_seq_len: int, max_rows: int | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_rows is not None:
        rows = rows[:max_rows]
    samples: list[dict[str, Any]] = []
    truncated_count = 0
    dropped_zero_comp = 0
    for r in rows:
        tok_ex = tokenize_sft_example(tokenizer, r["messages"], max_seq_len=max_seq_len)
        if tok_ex["truncated"]:
            truncated_count += 1
        if tok_ex["completion_len"] <= 0:
            dropped_zero_comp += 1
            continue
        samples.append(
            {
                "input_ids": tok_ex["input_ids"],
                "attention_mask": tok_ex["attention_mask"],
                "labels": tok_ex["labels"],
            }
        )
    return samples, {
        "raw_rows": len(rows),
        "kept_rows": len(samples),
        "truncated_count": truncated_count,
        "dropped_zero_completion": dropped_zero_comp,
    }


def _compute_active_token_loss(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute exact next-token cross-entropy only on unmasked completion tokens (labels != -100).

    Avoids materializing the full [B, T, 248320] logit tensor over masked prompt tokens,
    yielding mathematically identical gradients with ~70x lower logit VRAM.
    """
    base_causal_lm = model.get_base_model()
    hidden = base_causal_lm.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state

    shift_hidden = hidden[:, :-1, :]
    shift_labels = batch["labels"][:, 1:]
    active_mask = shift_labels != -100
    active_hidden = shift_hidden[active_mask]
    active_labels = shift_labels[active_mask]

    active_logits = base_causal_lm.lm_head(active_hidden).float()
    return F.cross_entropy(active_logits, active_labels, reduction="mean")


@torch.no_grad()
def _evaluate_loss(model: torch.nn.Module, val_loader: DataLoader) -> float:
    model.eval()
    losses: list[float] = []
    for batch in val_loader:
        batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
        loss = _compute_active_token_loss(model, batch)
        loss_val = float(loss.detach().float().item())
        if math.isfinite(loss_val):
            losses.append(loss_val)
    model.train()
    return round(sum(losses) / max(1, len(losses)), 5)


def train_adapter(config_path: Path, smoke_steps: int | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    _set_seed(seed)

    task = cfg["task"]
    t_cfg = cfg["training"]
    l_cfg = cfg["lora"]
    d_cfg = cfg["data"]
    o_cfg = cfg["outputs"]

    is_smoke = smoke_steps is not None and smoke_steps > 0
    run_dir = ROOT / (o_cfg["smoke_run_dir"] if is_smoke else o_cfg["run_dir"])
    adapter_dir = ROOT / o_cfg["adapter_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen base model in bf16
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_model, tokenizer, load_info = load_base_model_and_tokenizer(
        model_id=cfg["base_model_id"],
        revision=cfg["base_revision"],
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base_model.config.use_cache = False
    if t_cfg.get("gradient_checkpointing", True):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    # 2. Attach LoRA adapter with approved cross-adapter policy
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["lora_alpha"]),
        lora_dropout=float(l_cfg["lora_dropout"]),
        bias=str(l_cfg.get("bias", "none")),
        target_modules=list(l_cfg["target_modules"]),
    )
    model = get_peft_model(base_model, lora_config, adapter_name=task)
    model.set_adapter(task)
    model.to("cuda")
    model.train()

    # Verify frozen base & excluded-layer invariants
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    non_lora = [n for n, _ in trainable_named if "lora_" not in n]
    forbidden = [
        n
        for n, _ in trainable_named
        if any(k in n.lower() for k in ("embed_tokens", "lm_head", "norm", "visual", "vision", "conv1d"))
    ]
    assert len(non_lora) == 0, f"Unexpected non-LoRA trainable parameters: {non_lora[:5]}"
    assert len(forbidden) == 0, f"Forbidden trainable parameters: {forbidden[:5]}"
    trainable_params = sum(p.numel() for _, p in trainable_named)
    total_params = sum(p.numel() for p in model.parameters())

    # 3. Tokenize train and val splits (smoke test uses enough rows for smoke_steps + small val check)
    micro_bs = int(t_cfg["micro_batch_size"])
    grad_accum = int(t_cfg["gradient_accumulation_steps"])
    eff_bs = micro_bs * grad_accum
    max_seq_len = int(d_cfg["max_seq_len"])

    train_samples, train_tok_stats = _load_and_tokenize(
        ROOT / d_cfg["train_path"],
        tokenizer,
        max_seq_len=max_seq_len,
        max_rows=(smoke_steps * eff_bs + eff_bs) if is_smoke else None,
    )
    val_samples, val_tok_stats = _load_and_tokenize(
        ROOT / d_cfg["val_path"],
        tokenizer,
        max_seq_len=max_seq_len,
        max_rows=32 if is_smoke else None,
    )

    collator = _make_collator(pad_id)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        PreTokenizedSFTDataset(train_samples),
        batch_size=micro_bs,
        shuffle=True,
        collate_fn=collator,
        generator=g,
        drop_last=False,
    )
    val_bs = int(t_cfg.get("val_batch_size", 1))
    val_loader = DataLoader(
        PreTokenizedSFTDataset(val_samples),
        batch_size=val_bs,
        shuffle=False,
        collate_fn=collator,
    )

    epochs = int(t_cfg["epochs"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = smoke_steps if is_smoke else (steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_opt_steps * float(t_cfg["warmup_ratio"])))

    optimizer = torch.optim.AdamW(
        [p for _, p in trainable_named],
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
        fused=torch.cuda.is_available(),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    # 4. Initial validation loss before training
    init_val_loss = _evaluate_loss(model, val_loader)

    # 5. Training loop
    loss_log_path = run_dir / "loss_curve.jsonl"
    loss_curve: list[dict[str, Any]] = []
    global_step = 0
    total_tokens_seen = 0
    best_val_loss = init_val_loss
    max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
    log_every = 1 if is_smoke else int(t_cfg.get("log_every_steps", 10))
    eval_every = int(t_cfg.get("eval_every_steps", 200))

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    accum_loss = 0.0
    micro_in_step = 0
    stop_early = False

    for epoch in range(1, (1 if is_smoke else epochs) + 1):
        for batch_idx, batch in enumerate(train_loader, start=1):
            batch_tokens = int(batch["attention_mask"].sum().item())
            total_tokens_seen += batch_tokens
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}

            raw_loss = _compute_active_token_loss(model, batch)
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite training loss at step {global_step}: {raw_loss.item()}")

            # Scale loss evenly across the actual microbatches in this accumulation window
            is_last_batch = batch_idx == len(train_loader)
            window_start = ((batch_idx - 1) // grad_accum) * grad_accum
            denom = min(grad_accum, len(train_loader) - window_start)
            (raw_loss / denom).backward()
            accum_loss += float(raw_loss.detach().float().item())
            micro_in_step += 1

            if micro_in_step == grad_accum or is_last_batch:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = round(accum_loss / micro_in_step, 5)
                accum_loss = 0.0
                micro_in_step = 0

                if global_step % log_every == 0 or global_step == total_opt_steps:
                    elapsed = time.perf_counter() - t_start
                    entry = {
                        "step": global_step,
                        "epoch": round(epoch - 1 + batch_idx / len(train_loader), 3),
                        "train_loss": step_loss,
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "elapsed_s": round(elapsed, 2),
                        "tokens_per_sec": round(total_tokens_seen / max(1e-6, elapsed), 1),
                        "peak_alloc_mb": _mb(torch.cuda.max_memory_allocated()),
                    }
                    loss_curve.append(entry)
                    print(json.dumps(entry), flush=True)

                if (not is_smoke) and (global_step % eval_every == 0):
                    val_loss = _evaluate_loss(model, val_loader)
                    val_entry = {"step": global_step, "val_loss": val_loss}
                    loss_curve.append(val_entry)
                    print(json.dumps(val_entry), flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        adapter_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(adapter_dir), selected_adapters=[task])

                if is_smoke and global_step >= smoke_steps:
                    stop_early = True
                    break
        if stop_early:
            break

    torch.cuda.synchronize()
    total_runtime_s = time.perf_counter() - t_start
    final_val_loss = _evaluate_loss(model, val_loader)

    # Save final adapter on full training only (never overwrite adapters/ during smoke test)
    saved_adapter_path: str | None = None
    if not is_smoke:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        if final_val_loss <= best_val_loss or not (adapter_dir / task / "adapter_config.json").exists():
            model.save_pretrained(str(adapter_dir), selected_adapters=[task])
            best_val_loss = min(best_val_loss, final_val_loss)
        saved_adapter_path = str(adapter_dir / task)

    with loss_log_path.open("w", encoding="utf-8") as f:
        for item in loss_curve:
            f.write(json.dumps(item) + "\n")

    # Estimate full-run wall-clock time from smoke step speed
    full_train_rows = sum(1 for line in (ROOT / d_cfg["train_path"]).read_text(encoding="utf-8").splitlines() if line.strip())
    est_full_steps = math.ceil(math.ceil(full_train_rows / micro_bs) / grad_accum) * epochs
    sec_per_step = total_runtime_s / max(1, global_step)
    est_full_minutes = round((est_full_steps * sec_per_step) / 60.0, 1)

    run_id = f"{task}_{'smoke' if is_smoke else 'train'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    summary = {
        "run_id": run_id,
        "task": task,
        "mode": "smoke_test" if is_smoke else "full_training",
        "config_path": str(config_path),
        "seed": seed,
        "packages": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "gpu_name": torch.cuda.get_device_name(0),
        "base_model": load_info,
        "lora_config": l_cfg,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 3),
        "train_tokenization": train_tok_stats,
        "val_tokenization": val_tok_stats,
        "steps_completed": global_step,
        "effective_batch_size": eff_bs,
        "init_val_loss": init_val_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": min(best_val_loss, final_val_loss),
        "first_step_train_loss": loss_curve[0]["train_loss"] if loss_curve else None,
        "last_step_train_loss": next((x["train_loss"] for x in reversed(loss_curve) if "train_loss" in x), None),
        "runtime_s": round(total_runtime_s, 2),
        "sec_per_optimizer_step": round(sec_per_step, 3),
        "total_tokens_seen": total_tokens_seen,
        "throughput_tokens_per_sec": round(total_tokens_seen / max(1e-6, total_runtime_s), 1),
        "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated()),
        "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved()),
        "estimated_full_steps": est_full_steps,
        "estimated_full_runtime_min": est_full_minutes,
        "saved_adapter_path": saved_adapter_path,
        "loss_curve_path": str(loss_log_path),
    }

    (run_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic bf16 LoRA trainer for Integrated LoRA.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke-steps", type=int, default=None)
    args = parser.parse_args()
    res = train_adapter(config_path=args.config, smoke_steps=args.smoke_steps)
    print("\n=== SUMMARY ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
