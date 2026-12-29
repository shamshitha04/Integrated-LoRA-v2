"""Score overnight BFCL predictions (Python, Java, JavaScript, Live) using pinned bfcl-eval AST checker."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bfcl_eval.eval_checker.ast_eval.ast_checker import MODEL_CONFIG_MAPPING, Language, ast_checker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_fncall_external import parse as parse_native_qwen_calls  # noqa: E402

MODEL_CONFIG_MAPPING["integrated-lora"] = SimpleNamespace(underscore_to_dot=False)

LANG_MAP = {
    "PYTHON": Language.PYTHON,
    "JAVA": Language.JAVA,
    "JAVASCRIPT": Language.JAVASCRIPT,
}


def score_bfcl_file(dataset_path: Path, pred_path: Path) -> dict[str, Any]:
    rows = {r["id"]: r for r in map(json.loads, dataset_path.open(encoding="utf-8"))}
    preds = [json.loads(x) for x in pred_path.open(encoding="utf-8")]

    scored = []
    for p in preds:
        row = rows[p["id"]]
        cat = row["category"]
        lang = LANG_MAP[row.get("language", "PYTHON")]
        final_text = p.get("final_text", "")
        thought_closed = p.get("thought_closed", True)
        hit_cap = bool(p.get("hit_token_cap", False))

        state, calls = parse_native_qwen_calls(final_text, row["tools"])
        capped_text = hit_cap and state == "text"
        if hit_cap or not thought_closed:
            state = "capped"

        names = [next(iter(c)) for c in calls]
        is_irrel = "irrelevance" in cat
        is_rel = cat == "live_relevance"

        if is_irrel:
            success = state == "text"
            success_lenient = state == "text" or capped_text
            err = None if success else state
        elif is_rel:
            # live_relevance: any valid call to an offered function passes
            offered = {f["name"] for f in row["function"]}
            success = state == "call" and len(names) >= 1 and all(n in offered for n in names)
            success_lenient = success
            err = None if success else state
        else:
            gold = row["ground_truth"]
            expected = [next(iter(c)) for c in gold]
            names_match = state == "call" and Counter(names) == Counter(expected)
            if state != "call":
                success = False
                err = state
            else:
                # BFCL ast_checker expects category names matching BFCL v4
                verdict = ast_checker(row["function"], calls, gold, lang, cat, "integrated-lora")
                success = bool(verdict["valid"])
                err = None if success else str(verdict.get("error_type") or "ast_fail")
            success_lenient = success

        scored.append(
            {
                "id": row["id"],
                "category": cat,
                "in_fncall_train_val": bool(row.get("in_fncall_train_val", False)),
                "state": state,
                "success": success,
                "success_lenient": success_lenient,
                "capped_text": capped_text,
                "thought_closed": thought_closed,
                "thinking_chars": int(p.get("thinking_chars", 0)),
                "error": err,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "hits": 0, "pct": 0.0}
        hits = sum(1 for r in subset if r["success"])
        hits_lenient = sum(1 for r in subset if r["success_lenient"])
        closed = sum(1 for r in subset if r["thought_closed"])
        th_chars = [r["thinking_chars"] for r in subset]
        return {
            "n": len(subset),
            "hits": hits,
            "pct": round(100.0 * hits / len(subset), 2),
            "pct_lenient": round(100.0 * hits_lenient / len(subset), 2),
            "thought_closed_pct": round(100.0 * closed / len(subset), 2),
            "mean_thinking_chars": round(sum(th_chars) / len(subset), 1),
            "states": dict(Counter(r["state"] for r in subset)),
            "top_errors": dict(Counter(r["error"] for r in subset if not r["success"]).most_common(6)),
        }

    by_cat: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in scored}):
        sub = [r for r in scored if r["category"] == cat]
        clean = [r for r in sub if not r["in_fncall_train_val"]]
        by_cat[cat] = {
            "all": _agg(sub),
            "zero_overlap": _agg(clean) if len(clean) != len(sub) else None,
        }

    return {
        "overall": _agg(scored),
        "zero_overlap_overall": _agg([r for r in scored if not r["in_fncall_train_val"]]),
        "by_category": by_cat,
    }


def main() -> None:
    pred_dir = ROOT / "runs/overnight_benchmarks_v1/predictions"
    ds_dir = ROOT / "runs/overnight_benchmarks_v1/datasets"
    out: dict[str, Any] = {}

    for pred_path in sorted(pred_dir.glob("bfcl_*.jsonl")):
        # Filename pattern: bfcl_<dataset_key>__<model_tag>__think_<0|1>.jsonl
        # or bfcl_multilingual_<lang>__<pipe>__think_0.jsonl
        stem = pred_path.stem
        parts = stem.split("__")
        ds_key = parts[0]
        if ds_key.startswith("bfcl_multilingual_"):
            ds_file = ds_dir / "bfcl_python_think_slice.jsonl"
        else:
            ds_file = ds_dir / f"{ds_key}.jsonl"
        if not ds_file.exists():
            continue
        out[stem] = score_bfcl_file(ds_file, pred_path)

    out_path = ROOT / "runs/overnight_benchmarks_v1/bfcl_scores.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote BFCL scores for {len(out)} runs to {out_path}")


if __name__ == "__main__":
    main()
