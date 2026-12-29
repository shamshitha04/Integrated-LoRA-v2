"""Base model loading, non-thinking chat formatting, and layer enumeration for Integrated LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEFAULT_BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DEFAULT_BASE_LICENSE = "apache-2.0"
DEFAULT_CACHE_DIR = str(Path(__file__).resolve().parent.parent / ".hf_cache")


def load_base_model_and_tokenizer(
    model_id: str = DEFAULT_BASE_MODEL_ID,
    revision: str = DEFAULT_BASE_REVISION,
    cache_dir: str = DEFAULT_CACHE_DIR,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    local_files_only: bool = True,
    use_kernels: bool = False,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load frozen Qwen3.5-0.8B language backbone in bf16 and its tokenizer at a pinned revision."""
    load_source = model_id
    load_revision: str | None = revision
    if local_files_only:
        load_source = snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=True,
        )
        load_revision = None

    tokenizer = AutoTokenizer.from_pretrained(
        load_source,
        revision=load_revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )

    model, loading_info = AutoModelForCausalLM.from_pretrained(
        load_source,
        revision=load_revision,
        cache_dir=cache_dir,
        dtype=dtype,
        local_files_only=local_files_only,
        use_kernels=use_kernels,
        output_loading_info=True,
    )

    missing_keys = sorted(loading_info.get("missing_keys", []))
    unexpected_keys = sorted(loading_info.get("unexpected_keys", []))
    mismatched_keys = sorted(str(x) for x in loading_info.get("mismatched_keys", []))
    if missing_keys:
        raise RuntimeError(f"Missing language-model keys during load: {missing_keys[:10]}")
    if mismatched_keys:
        raise RuntimeError(f"Mismatched keys during load: {mismatched_keys[:10]}")

    for param in model.parameters():
        param.requires_grad = False

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    model = model.to(device)
    model.eval()

    info = {
        "model_id": model_id,
        "revision": revision,
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "dtype": str(dtype),
        "device": str(next(model.parameters()).device),
        "missing_keys_count": len(missing_keys),
        "mismatched_keys_count": len(mismatched_keys),
        "unexpected_keys_count": len(unexpected_keys),
        "unexpected_key_prefixes": sorted(set(".".join(k.split(".")[:2]) for k in unexpected_keys)),
    }
    return model, tokenizer, info


def get_eos_token_ids(model: nn.Module, tokenizer: Any) -> list[int]:
    """Return both `<|im_end|>` (tokenizer.eos_token_id) and `<|endoftext|>` (config.eos_token_id)."""
    ids: list[int] = []
    for candidate in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
    ):
        if isinstance(candidate, int) and candidate >= 0 and candidate not in ids:
            ids.append(candidate)
        elif isinstance(candidate, (list, tuple)):
            for x in candidate:
                if isinstance(x, int) and x >= 0 and x not in ids:
                    ids.append(x)
    return ids


def format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Format chat messages strictly using the model's template (non-thinking mode by default)."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": enable_thinking,
    }
    if tools is not None:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def enumerate_model_modules(model: nn.Module) -> dict[str, Any]:
    """Programmatically separate language-path linear LoRA targets from excluded frozen components."""
    language_linear_modules: list[dict[str, Any]] = []
    suffix_counts: dict[str, int] = {}
    excluded_embeddings_lm_head: list[str] = []
    excluded_vision_modules: list[str] = []
    excluded_norm_modules: list[str] = []
    excluded_other_leaf_modules: list[dict[str, Any]] = []

    language_linear_params = 0
    excluded_params = 0

    for name, module in model.named_modules():
        if not name:
            continue
        is_leaf = len(list(module.children())) == 0
        if not is_leaf:
            continue

        own_params = sum(p.numel() for p in module.parameters(recurse=False))
        cls_name = type(module).__name__
        leaf_suffix = name.split(".")[-1]
        lower_name = name.lower()

        if "visual" in lower_name or "vision" in lower_name:
            excluded_vision_modules.append(name)
            excluded_params += own_params
        elif isinstance(module, nn.Embedding) or leaf_suffix in {"lm_head", "embed_tokens"}:
            excluded_embeddings_lm_head.append(f"{name} ({cls_name})")
            excluded_params += own_params
        elif "norm" in cls_name.lower() or "norm" in leaf_suffix.lower():
            excluded_norm_modules.append(f"{name} ({cls_name})")
            excluded_params += own_params
        elif isinstance(module, nn.Linear):
            language_linear_modules.append(
                {
                    "name": name,
                    "suffix": leaf_suffix,
                    "in_features": module.in_features,
                    "out_features": module.out_features,
                    "bias": module.bias is not None,
                    "params": own_params,
                }
            )
            suffix_counts[leaf_suffix] = suffix_counts.get(leaf_suffix, 0) + 1
            language_linear_params += own_params
        else:
            if own_params > 0:
                excluded_other_leaf_modules.append(
                    {"name": name, "class": cls_name, "params": own_params}
                )
                excluded_params += own_params

    unique_params = {id(p): p.numel() for p in model.parameters()}
    total_unique_params = sum(unique_params.values())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_unique_params": total_unique_params,
        "trainable_params": trainable_params,
        "language_linear_layer_count": len(language_linear_modules),
        "language_linear_params": language_linear_params,
        "target_module_suffixes": sorted(suffix_counts.keys()),
        "target_module_suffix_counts": dict(sorted(suffix_counts.items())),
        "excluded_embeddings_and_lm_head": excluded_embeddings_lm_head,
        "excluded_vision_module_count": len(excluded_vision_modules),
        "excluded_norm_module_count": len(excluded_norm_modules),
        "excluded_norm_classes": sorted(
            set(entry.split("(")[-1].rstrip(")") for entry in excluded_norm_modules)
        ),
        "excluded_other_parameterized_modules": excluded_other_leaf_modules,
        "language_linear_modules": language_linear_modules,
    }
