"""Milestone 1 feasibility, layer enumeration, and HF PEFT adapter-switching verification."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import accelerate
import huggingface_hub
import peft
import safetensors
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
    DEFAULT_BASE_LICENSE,
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_BASE_REVISION,
    enumerate_model_modules,
    format_chat_prompt,
    load_base_model_and_tokenizer,
)


def mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 3)


def gb(num_bytes: int) -> float:
    return round(num_bytes / (1024**3), 4)


def run_generation_smoke(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_label: str,
    messages: list[dict[str, str]],
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    formatted = format_chat_prompt(tokenizer, messages, enable_thinking=False)
    inputs = tokenizer(formatted, return_tensors="pt").to("cuda")
    prompt_tokens = int(inputs["input_ids"].shape[1])

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    new_ids = output_ids[0][prompt_tokens:]
    output_tokens = int(new_ids.shape[0])
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True)

    return {
        "label": prompt_label,
        "formatted_prompt_tail": formatted[-80:],
        "contains_empty_think_close": "<think>\n\n</think>" in formatted,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "latency_ms": round(elapsed_s * 1000.0, 2),
        "tokens_per_sec": round(output_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "peak_allocated_mb": mb(torch.cuda.max_memory_allocated()),
        "peak_reserved_mb": mb(torch.cuda.max_memory_reserved()),
        "output_text": decoded,
    }


def forward_last_logits(model: torch.nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    torch.cuda.synchronize()
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1, :].detach().float().cpu()
    torch.cuda.synchronize()
    return logits


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    delta = (a - b).abs()
    return {
        "max_abs_diff": float(delta.max().item()),
        "mean_abs_diff": float(delta.mean().item()),
        "l2_norm": float(torch.linalg.vector_norm(a - b).item()),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; M1 requires GPU execution.")

    props = torch.cuda.get_device_properties(0)
    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "safetensors": safetensors.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_gb": gb(props.total_memory),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }

    # 1. Load pinned Qwen/Qwen3.5-0.8B in bf16
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    base_model, tokenizer, load_info = load_base_model_and_tokenizer()
    torch.cuda.synchronize()
    load_time_s = round(time.perf_counter() - t_load0, 3)

    load_vram = {
        "load_time_s": load_time_s,
        "active_allocated_mb": mb(torch.cuda.memory_allocated()),
        "peak_allocated_mb": mb(torch.cuda.max_memory_allocated()),
        "peak_reserved_mb": mb(torch.cuda.max_memory_reserved()),
    }

    # 2. Programmatic layer enumeration
    layer_inventory = enumerate_model_modules(base_model)
    target_suffixes = layer_inventory["target_module_suffixes"]

    # 3. Baseline generation smoke tests (diagnostic throughput/latency, non-thinking mode)
    gen_english_cold = run_generation_smoke(
        base_model,
        tokenizer,
        prompt_label="english_diagnostic_cold",
        messages=[
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "State what LoRA stands for in one short sentence."},
        ],
        max_new_tokens=48,
    )
    gen_english_warm = run_generation_smoke(
        base_model,
        tokenizer,
        prompt_label="english_diagnostic_warm",
        messages=[
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "State what LoRA stands for in one short sentence."},
        ],
        max_new_tokens=48,
    )
    gen_multilingual = run_generation_smoke(
        base_model,
        tokenizer,
        prompt_label="multilingual_hi_te_diagnostic",
        messages=[
            {"role": "system", "content": "You are a concise multilingual assistant."},
            {
                "role": "user",
                "content": "Translate 'Thank you very much' into Hindi (Devanagari script) and Telugu (Telugu script).",
            },
        ],
        max_new_tokens=64,
    )

    # 4. Prove HF PEFT adapter hot-swapping & disable_adapter() Base-Model Fallback
    switch_prompt = format_chat_prompt(
        tokenizer,
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Remind me to submit the report tomorrow at 9 AM."},
        ],
        enable_thinking=False,
    )
    switch_inputs = tokenizer(switch_prompt, return_tensors="pt").to("cuda")
    logits_base_only = forward_last_logits(base_model, switch_inputs)

    # Strictly diagnostic M1 LoRA config (NOT an approved M4-M7 training hyperparameter)
    diag_lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=target_suffixes,
        init_lora_weights=False,  # Non-zero LoRA-B required to prove switching changes logits
    )

    torch.manual_seed(101)
    peft_model = get_peft_model(base_model, diag_lora_cfg, adapter_name="dummy_a")
    torch.manual_seed(202)
    peft_model.add_adapter("dummy_b", diag_lora_cfg)
    peft_model.to("cuda")
    peft_model.eval()

    # Verify frozen invariants: only lora_A / lora_B on language linear layers have requires_grad=True
    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    non_lora_trainable = [n for n in trainable_names if "lora_" not in n]
    forbidden_trainable = [
        n
        for n in trainable_names
        if any(k in n.lower() for k in ("embed_tokens", "lm_head", "norm", "visual", "vision"))
    ]
    adapter_a_params = sum(
        p.numel() for n, p in peft_model.named_parameters() if "lora_" in n and ".dummy_a." in n
    )

    peft_model.set_adapter("dummy_a")
    logits_a = forward_last_logits(peft_model, switch_inputs)

    peft_model.set_adapter("dummy_b")
    logits_b = forward_last_logits(peft_model, switch_inputs)

    with peft_model.disable_adapter():
        logits_disabled = forward_last_logits(peft_model, switch_inputs)

    switching_proof = {
        "diagnostic_lora_config_note": (
            "Diagnostic-only M1 config (r=8, alpha=16, init_lora_weights=False) "
            "to verify PEFT hot-swapping; NOT an approved M4-M7 training hyperparameter."
        ),
        "target_modules": target_suffixes,
        "single_adapter_params": adapter_a_params,
        "non_lora_trainable_count": len(non_lora_trainable),
        "forbidden_trainable_count": len(forbidden_trainable),
        "adapter_a_vs_base": diff_stats(logits_a, logits_base_only),
        "adapter_b_vs_base": diff_stats(logits_b, logits_base_only),
        "adapter_a_vs_adapter_b": diff_stats(logits_a, logits_b),
        "disable_adapter_vs_base": diff_stats(logits_disabled, logits_base_only),
    }

    assert switching_proof["non_lora_trainable_count"] == 0
    assert switching_proof["forbidden_trainable_count"] == 0
    assert switching_proof["adapter_a_vs_base"]["max_abs_diff"] > 0.0
    assert switching_proof["adapter_b_vs_base"]["max_abs_diff"] > 0.0
    assert switching_proof["adapter_a_vs_adapter_b"]["max_abs_diff"] > 0.0
    assert switching_proof["disable_adapter_vs_base"]["max_abs_diff"] == 0.0

    # 5. Four-adapter simultaneous load & hot-swap VRAM overhead
    torch.manual_seed(303)
    peft_model.add_adapter("dummy_c", diag_lora_cfg)
    torch.manual_seed(404)
    peft_model.add_adapter("dummy_d", diag_lora_cfg)
    peft_model.to("cuda")
    peft_model.eval()

    torch.cuda.synchronize()
    vram_after_4_adapters_mb = mb(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()

    adapter_names = ["dummy_a", "dummy_b", "dummy_c", "dummy_d"]
    switch_times_ms: list[float] = []
    for name in adapter_names:
        t_sw0 = time.perf_counter()
        peft_model.set_adapter(name)
        switch_times_ms.append(round((time.perf_counter() - t_sw0) * 1000.0, 4))
        with torch.no_grad():
            _ = peft_model.generate(
                **switch_inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

    t_dis0 = time.perf_counter()
    with peft_model.disable_adapter():
        disable_switch_ms = round((time.perf_counter() - t_dis0) * 1000.0, 4)
        with torch.no_grad():
            _ = peft_model.generate(
                **switch_inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

    torch.cuda.synchronize()
    four_adapter_stats = {
        "loaded_adapters": list(peft_model.peft_config.keys()),
        "active_allocated_after_4_adapters_mb": vram_after_4_adapters_mb,
        "incremental_vram_4_adapters_mb": round(
            vram_after_4_adapters_mb - load_vram["active_allocated_mb"], 3
        ),
        "peak_allocated_during_4_adapter_gen_mb": mb(torch.cuda.max_memory_allocated()),
        "peak_reserved_during_4_adapter_gen_mb": mb(torch.cuda.max_memory_reserved()),
        "set_adapter_latencies_ms": switch_times_ms,
        "disable_adapter_latency_ms": disable_switch_ms,
    }

    # 6. Write non-secret configs/base_model.json and git-ignored runs/m1_feasibility/m1_report.json
    configs_dir = ROOT / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    base_model_config = {
        "model_id": DEFAULT_BASE_MODEL_ID,
        "revision": DEFAULT_BASE_REVISION,
        "license": DEFAULT_BASE_LICENSE,
        "loader_class": load_info["model_class"],
        "tokenizer_class": load_info["tokenizer_class"],
        "dtype": "bfloat16",
        "enable_thinking": False,
        "total_unique_params": layer_inventory["total_unique_params"],
        "language_linear_layer_count": layer_inventory["language_linear_layer_count"],
        "language_linear_params": layer_inventory["language_linear_params"],
        "enumerated_target_module_suffixes": layer_inventory["target_module_suffixes"],
        "enumerated_target_module_suffix_counts": layer_inventory["target_module_suffix_counts"],
        "excluded_components": {
            "vision_encoder": (
                "Excluded at load time by Qwen3_5ForCausalLM "
                f"(unexpected checkpoint prefixes: {load_info['unexpected_key_prefixes']})"
            ),
            "embeddings_and_lm_head": layer_inventory["excluded_embeddings_and_lm_head"],
            "norm_layer_count": layer_inventory["excluded_norm_module_count"],
            "norm_classes": layer_inventory["excluded_norm_classes"],
            "other_parameterized_non_linear": layer_inventory[
                "excluded_other_parameterized_modules"
            ],
        },
    }
    (configs_dir / "base_model.json").write_text(
        json.dumps(base_model_config, indent=2) + "\n", encoding="utf-8"
    )

    runs_dir = ROOT / "runs" / "m1_feasibility"
    runs_dir.mkdir(parents=True, exist_ok=True)
    full_report = {
        "environment": env_info,
        "load_info": load_info,
        "load_vram": load_vram,
        "layer_inventory_summary": {
            k: v for k, v in layer_inventory.items() if k != "language_linear_modules"
        },
        "generation_smoke": [gen_english_cold, gen_english_warm, gen_multilingual],
        "switching_proof": switching_proof,
        "four_adapter_stats": four_adapter_stats,
    }
    report_path = runs_dir / "m1_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
