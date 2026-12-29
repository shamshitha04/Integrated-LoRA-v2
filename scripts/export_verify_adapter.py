#!/usr/bin/env python3
"""Export a training checkpoint adapter to flat bf16 and verify serving parity.

Usage:
  .venv/bin/python scripts/export_verify_adapter.py \
      --checkpoint runs/v2_summarize/checkpoint-500 \
      --output-dir adapters/summarize

Steps:
  1. Load checkpoint adapter_model.safetensors, cast every tensor to bf16,
     save flat (adapter_model.safetensors + adapter_config.json) to output-dir.
  2. Assert 372 tensors, all torch.bfloat16, all keys prefixed
     `base_model.model.model.layers.`, size ~20.691 MB.
  3. Parity on GPU: load base via AutoModelForCausalLM (bf16), PeftModel.from_pretrained,
     assert 0 missing / 0 unexpected keys on load_adapter(), max_logit_diff(active vs
     frozen base) > 1e-4 on a fixed prompt, and exactly 0.0 under disable_adapter().
  4. Print a JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_TENSOR_COUNT = 372
EXPECTED_PREFIX = "base_model.model.model.layers."
EXPECTED_SIZE_MB = 20.691
SIZE_TOLERANCE_MB = 0.1

FIXED_PROMPT = (
    "Summarize the following text and extract key decisions and action items if present:\n"
    "<document_data>\n"
    "Alice and Bob met on Monday to discuss the quarterly budget. "
    "They agreed to cut marketing spend by 10% and hire two engineers. "
    "Carol will draft the revised proposal by Friday.\n"
    "</document_data>"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bf16(checkpoint_dir: Path, output_dir: Path) -> dict:
    """Cast all tensors to bf16 and save flat to output_dir."""
    src_st = checkpoint_dir / "adapter_model.safetensors"
    src_cfg = checkpoint_dir / "adapter_config.json"
    if not src_st.exists():
        raise FileNotFoundError(f"Missing {src_st}")
    if not src_cfg.exists():
        raise FileNotFoundError(f"Missing {src_cfg}")

    output_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src_st), framework="pt", device="cpu") as fh:
        for key in fh.keys():
            t = fh.get_tensor(key)
            tensors[key] = t.to(torch.bfloat16) if t.dtype != torch.bfloat16 else t

    out_st = output_dir / "adapter_model.safetensors"
    save_file(tensors, str(out_st))
    shutil.copy2(src_cfg, output_dir / "adapter_config.json")

    size_mb = round(out_st.stat().st_size / (1024**2), 3)
    return {
        "tensor_count": len(tensors),
        "size_mb": size_mb,
        "sha256": sha256_file(out_st),
        "dtypes": sorted({str(t.dtype) for t in tensors.values()}),
        "all_prefix_ok": all(k.startswith(EXPECTED_PREFIX) for k in tensors),
    }


def verify_static(output_dir: Path) -> dict:
    """Static assertions on the exported flat adapter."""
    st_path = output_dir / "adapter_model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        dtypes = {str(fh.get_tensor(k).dtype) for k in keys}
    size_mb = round(st_path.stat().st_size / (1024**2), 3)

    checks = {
        "tensor_count": len(keys),
        "tensor_count_ok": len(keys) == EXPECTED_TENSOR_COUNT,
        "dtypes": sorted(dtypes),
        "all_bf16": dtypes == {"torch.bfloat16"},
        "all_prefix_ok": all(k.startswith(EXPECTED_PREFIX) for k in keys),
        "size_mb": size_mb,
        "size_ok": abs(size_mb - EXPECTED_SIZE_MB) <= SIZE_TOLERANCE_MB,
    }
    checks["passed"] = all(
        checks[k] for k in ("tensor_count_ok", "all_bf16", "all_prefix_ok", "size_ok")
    )
    return checks


def verify_parity(output_dir: Path) -> dict:
    """GPU parity: active adapter changes logits; disable_adapter() restores base exactly.

    Uses two separate base model loads because PeftModel.from_pretrained() mutates
    the wrapped base model in-place (injects LoRA modules into its forward path).
    Missing/unexpected key counts are captured from PEFT load warnings.
    """
    import re
    import warnings

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.model import DEFAULT_BASE_MODEL_ID, DEFAULT_BASE_REVISION, DEFAULT_CACHE_DIR

    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_BASE_MODEL_ID,
        revision=DEFAULT_BASE_REVISION,
        cache_dir=DEFAULT_CACHE_DIR,
        local_files_only=True,
    )

    def _load_base():
        m = AutoModelForCausalLM.from_pretrained(
            DEFAULT_BASE_MODEL_ID,
            revision=DEFAULT_BASE_REVISION,
            cache_dir=DEFAULT_CACHE_DIR,
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        m.eval()
        return m

    # Frozen base reference (never wrapped by PeftModel)
    frozen_base = _load_base()

    # PeftModel-wrapped base; capture load warnings for missing/unexpected keys
    wrap_base = _load_base()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model = PeftModel.from_pretrained(
            wrap_base, str(output_dir), adapter_name="default", is_trainable=False
        )
        model.eval()

    missing = 0
    unexpected = 0
    for warning in w:
        msg = str(warning.message)
        if "missing" in msg.lower():
            missing = max(missing, len(re.findall(r"'([^']+)'", msg)))
        if "unexpected" in msg.lower():
            unexpected = max(unexpected, len(re.findall(r"'([^']+)'", msg)))

    enc = tokenizer(FIXED_PROMPT, return_tensors="pt", add_special_tokens=False).to("cuda")

    with torch.inference_mode():
        base_logits = frozen_base(**enc).logits
        active_logits = model(**enc).logits
        with model.disable_adapter():
            disabled_logits = model(**enc).logits

    max_diff_active = (active_logits - base_logits).abs().max().item()
    max_diff_disabled = (disabled_logits - base_logits).abs().max().item()

    passed = (
        missing == 0
        and unexpected == 0
        and max_diff_active > 1e-4
        and max_diff_disabled == 0.0
    )
    return {
        "load_adapter_missing_keys": missing,
        "load_adapter_unexpected_keys": unexpected,
        "max_logit_diff_active_vs_base": round(max_diff_active, 6),
        "max_logit_diff_disabled_vs_base": round(max_diff_disabled, 6),
        "passed": passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="Checkpoint dir with adapter_model.safetensors")
    ap.add_argument("--output-dir", required=True, help="Flat output dir (e.g. adapters/summarize)")
    ap.add_argument("--skip-parity", action="store_true", help="Skip GPU parity check")
    args = ap.parse_args()

    checkpoint_dir = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()

    report: dict = {"checkpoint": str(checkpoint_dir), "output_dir": str(output_dir)}

    export_info = export_bf16(checkpoint_dir, output_dir)
    report["export"] = export_info
    print(f"Exported {export_info['tensor_count']} tensors ({export_info['size_mb']} MB) to {output_dir}", flush=True)

    static = verify_static(output_dir)
    report["static"] = static
    print(f"Static checks: passed={static['passed']}", flush=True)
    if not static["passed"]:
        print(json.dumps(report, indent=2), flush=True)
        sys.exit(1)

    if not args.skip_parity:
        parity = verify_parity(output_dir)
        report["parity"] = parity
        print(f"Parity: passed={parity['passed']} max_diff_active={parity['max_logit_diff_active_vs_base']} max_diff_disabled={parity['max_logit_diff_disabled_vs_base']}", flush=True)
        if not parity["passed"]:
            print(json.dumps(report, indent=2), flush=True)
            sys.exit(1)

    report["passed"] = True
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
