"""Batched zero-shot baselines for the v2 external benchmarks on frozen Qwen3.5-0.8B.

Loads the pinned base checkpoint once in bf16, runs deterministic (greedy, non-thinking)
generation over length-sorted batches with automatic OOM fallback, and writes
per-example predictions plus summary metrics for every benchmark.

Examples:
    .venv/bin/python scripts/eval_v2_baselines.py --benchmarks all
    .venv/bin/python scripts/eval_v2_baselines.py --benchmarks jfleg,asset --batch-size 8
    .venv/bin/python scripts/eval_v2_baselines.py --benchmarks jfleg --max-samples 5 \
        --output-dir runs/v2_baselines_smoke
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SACREBLEU", str(ROOT / ".hf_cache" / "sacrebleu"))

import sacrebleu  # noqa: E402
import torch  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

from scripts.evaluate import (  # noqa: E402
    _summarize_rewrite_slice,
    _token_edit_rate,
    compute_corpus_gleu,
    compute_sari_sentence,
)
from src.tools import validate_tool_call  # noqa: E402
from src.model import (  # noqa: E402
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_BASE_REVISION,
    format_chat_prompt,
    get_eos_token_ids,
    load_base_model_and_tokenizer,
)

DATA_V2 = ROOT / "data" / "v2"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "v2_baselines"


# =============================================================================
# Benchmark registry
# =============================================================================


@dataclass(frozen=True)
class BenchmarkSpec:
    """One external benchmark: where it lives, how to decode it, what to score."""

    name: str
    task: str  # rewrite | summarize | fncall | translate
    rel_path: str
    max_new_tokens: int
    corpus_metrics: tuple[str, ...] = ()


SPECS: dict[str, BenchmarkSpec] = {
    "jfleg": BenchmarkSpec("jfleg", "rewrite", "rewrite/test_jfleg.jsonl", 128, ("gleu", "sari")),
    "asset": BenchmarkSpec("asset", "rewrite", "rewrite/test_asset.jsonl", 128, ("sari", "bleu")),
    "cochrane": BenchmarkSpec("cochrane", "rewrite", "rewrite/test_cochrane.jsonl", 160, ("sari", "rouge_l")),
    "paradetox": BenchmarkSpec(
        "paradetox", "rewrite", "rewrite/test_paradetox.jsonl", 96, ("sari", "rouge_l", "chrf", "exact")
    ),
    "dialogsum": BenchmarkSpec("dialogsum", "summarize", "summarize/test_dialogsum.jsonl", 96),
    "when2call_mcq": BenchmarkSpec("when2call_mcq", "fncall", "fncall/test_when2call_mcq.jsonl", 32),
    "local_tools": BenchmarkSpec("local_tools", "fncall", "fncall/test_local_tools.jsonl", 256),
    "in22_gen": BenchmarkSpec("in22_gen", "translate", "translate/test_in22_gen.jsonl", 160),
    "in22_conv": BenchmarkSpec("in22_conv", "translate", "translate/test_in22_conv.jsonl", 160),
    "flores_plus": BenchmarkSpec("flores_plus", "translate", "translate/test_flores_plus.jsonl", 160),
}

ALL_BENCHMARKS: tuple[str, ...] = tuple(SPECS)

# Indic/other script blocks used for target-script purity on translation outputs.
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "HI": ((0x0900, 0x097F),),
    "MR": ((0x0900, 0x097F),),
    "NE": ((0x0900, 0x097F),),
    "SA": ((0x0900, 0x097F),),
    "BN": ((0x0980, 0x09FF),),
    "AS": ((0x0980, 0x09FF),),
    "PA": ((0x0A00, 0x0A7F),),
    "GU": ((0x0A80, 0x0AFF),),
    "OR": ((0x0B00, 0x0B7F),),
    "TA": ((0x0B80, 0x0BFF),),
    "TE": ((0x0C00, 0x0C7F),),
    "KN": ((0x0C80, 0x0CFF),),
    "ML": ((0x0D00, 0x0D7F),),
    "UR": ((0x0600, 0x06FF),),
    "AR": ((0x0600, 0x06FF),),
}


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 3)


def _norm_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# =============================================================================
# Prompt construction
# =============================================================================


def _prompt_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Return the chat messages to prompt with, dropping any trailing gold assistant turn.

    Falling back to a synthetic user turn keeps datasets that only ship `source_text` usable.
    """
    msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict) and m.get("content")]
    while msgs and msgs[-1].get("role") == "assistant":
        msgs = msgs[:-1]
    if msgs:
        return msgs
    user_text = row.get("prompt") or row.get("question") or row.get("source_text") or ""
    return [{"role": "user", "content": str(user_text)}]


def _build_prompts(rows: list[dict[str, Any]], tokenizer: Any) -> list[str]:
    prompts: list[str] = []
    for r in rows:
        msgs = _prompt_messages(r)
        tools = r.get("tools")
        if isinstance(tools, list) and tools:
            prompts.append(
                tokenizer.apply_chat_template(
                    msgs,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        else:
            prompts.append(
                format_chat_prompt(tokenizer, msgs, enable_thinking=False, add_generation_prompt=True)
            )
    return prompts


def _user_content(row: dict[str, Any]) -> str:
    for m in reversed(row.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "")
    return str(row.get("source_text") or row.get("question") or "")


def _row_references(row: dict[str, Any]) -> list[str]:
    refs = row.get("references")
    if isinstance(refs, list) and refs:
        cleaned = [str(r) for r in refs if isinstance(r, str) and r.strip()]
        if cleaned:
            return cleaned
    for key in ("reference", "target", "target_text", "summary", "answer_text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return [val]
    return [""]


# =============================================================================
# Batched generation
# =============================================================================


def _generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    eos_token_ids: list[int],
    label: str,
) -> dict[str, Any]:
    """Greedy batched generation over length-sorted prompts with automatic OOM fallback."""
    n = len(prompts)
    preds = [""] * n
    capped = [False] * n
    if n == 0:
        return {"predictions": preds, "hit_token_cap": capped, "runtime_s": 0.0, "total_generated_tokens": 0, "batch_size_used": batch_size}

    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    # Length-sorted batching minimizes padding waste; predictions are restored to input order.
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    total_gen_tokens = 0
    cursor = 0
    batch_count = 0
    active_bs = batch_size
    model.eval()
    start_time = time.perf_counter()

    while cursor < n:
        batch_idxs = order[cursor : cursor + active_bs]
        batch_prompts = [prompts[i] for i in batch_idxs]
        try:
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            in_len = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_token_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out_ids[:, in_len:]
            for idx, seq_list in zip(batch_idxs, gen_ids.tolist(), strict=True):
                n_tok = len(seq_list)
                for pos, tok_id in enumerate(seq_list):
                    if tok_id in eos_token_ids or tok_id == tokenizer.pad_token_id:
                        n_tok = pos + 1
                        break
                else:
                    capped[idx] = n_tok >= max_new_tokens
                total_gen_tokens += n_tok
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for idx_orig, dec in zip(batch_idxs, decoded):
                preds[idx_orig] = dec.strip()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if active_bs == 1:
                raise
            active_bs = max(1, active_bs // 2)
            print(f"[{label}] CUDA OOM: retrying remaining examples with batch_size={active_bs}", flush=True)
            continue

        cursor += len(batch_idxs)
        batch_count += 1
        if batch_count % 10 == 0 or cursor >= n:
            print(f"[{label}] {min(cursor, n)}/{n} elapsed={time.perf_counter() - start_time:.1f}s", flush=True)

    if on_cuda:
        torch.cuda.synchronize()
    runtime_s = time.perf_counter() - start_time
    return {
        "predictions": preds,
        "hit_token_cap": capped,
        "runtime_s": runtime_s,
        "total_generated_tokens": total_gen_tokens,
        "batch_size_used": active_bs,
    }


def _resource_stats(runtime_s: float, n: int, total_gen_tokens: int) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "runtime_s": round(runtime_s, 2),
        "avg_latency_ms_per_example": round((runtime_s / max(1, n)) * 1000.0, 2),
        "total_generated_tokens": total_gen_tokens,
        "throughput_tokens_per_sec": round(total_gen_tokens / runtime_s, 2) if runtime_s > 0 else 0.0,
        "examples_per_sec": round(n / runtime_s, 3) if runtime_s > 0 else 0.0,
    }
    if torch.cuda.is_available():
        stats["peak_allocated_mb"] = _mb(torch.cuda.max_memory_allocated())
        stats["peak_reserved_mb"] = _mb(torch.cuda.max_memory_reserved())
    return stats


# =============================================================================
# Rewrite-family scoring (jfleg / asset / cochrane / paradetox)
# =============================================================================


def _transpose_refs(per_row_refs: list[list[str]]) -> list[list[str]]:
    """Convert per-example reference lists into sacrebleu's per-reference-stream layout."""
    width = max((len(r) for r in per_row_refs), default=1)
    streams: list[list[str]] = []
    for slot in range(width):
        stream = []
        for refs in per_row_refs:
            if not refs:
                stream.append("")
            else:
                stream.append(refs[slot] if slot < len(refs) else refs[-1])
        streams.append(stream)
    return streams


def _score_rewrite(spec: BenchmarkSpec, rows: list[dict[str, Any]], preds: list[str]) -> tuple[list[dict], dict]:
    scored: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds, strict=True):
        source_text = row.get("source_text") or _user_content(row)
        refs = _row_references(row)
        sari, keep, add, delete = compute_sari_sentence(source_text, pred, refs)
        ref_len = max(1, len(refs[0].split()))
        scored.append(
            {
                "id": row.get("id"),
                "benchmark": spec.name,
                "domain": row.get("domain"),
                "source_text": source_text,
                "reference": refs[0],
                "references": refs,
                "prediction": pred,
                "sari": sari,
                "sari_keep": keep,
                "sari_add": add,
                "sari_delete": delete,
                "exact_copy": _norm_text(pred) == _norm_text(source_text) and bool(_norm_text(pred)),
                "exact_match": _norm_text(pred) == _norm_text(refs[0]) and bool(_norm_text(pred)),
                "word_edit_rate": _token_edit_rate(source_text, pred),
                "length_ratio": len(pred.split()) / float(ref_len),
            }
        )

    metrics: dict[str, Any] = _summarize_rewrite_slice(scored, include_gleu=False)

    hyps = [s["prediction"] for s in scored]
    per_row_refs = [s["references"] for s in scored]
    if "gleu" in spec.corpus_metrics:
        # JFLEG corpus GLEU: multi-reference, 500 sampled iterations as in the original `gleu.py`.
        metrics["gleu"] = compute_corpus_gleu(
            [s["source_text"] for s in scored],
            hyps,
            per_row_refs,
            num_iterations=500,
            seed=42,
        )
    if "bleu" in spec.corpus_metrics:
        # sacrebleu multi-reference BLEU; the stream count is recorded because ASSET-style corpora
        # ship ~10 references (several near-copies of the source) and inflate BLEU accordingly.
        ref_streams = _transpose_refs(per_row_refs)
        bleu = sacrebleu.corpus_bleu(hyps, ref_streams, tokenize="13a")
        metrics["bleu"] = round(float(bleu.score), 2)
        metrics["bleu_reference_streams"] = len(ref_streams)
    if "chrf" in spec.corpus_metrics:
        chrf = sacrebleu.corpus_chrf(hyps, _transpose_refs(per_row_refs), char_order=6, word_order=0)
        metrics["chrf"] = round(float(chrf.score), 2)
    if "rouge_l" in spec.corpus_metrics:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rl = [scorer.score(s["reference"], s["prediction"])["rougeL"].fmeasure for s in scored]
        metrics["rougeL_f1"] = round(100.0 * sum(rl) / max(1, len(rl)), 2)
    if "exact" in spec.corpus_metrics:
        n_exact = sum(1 for s in scored if s["exact_match"])
        metrics["exact_match_pct"] = round(100.0 * n_exact / max(1, len(scored)), 2)
    return scored, metrics


# =============================================================================
# Summarization scoring (dialogsum)
# =============================================================================


def _score_summarize(rows: list[dict[str, Any]], preds: list[str]) -> tuple[list[dict], dict]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scored: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds, strict=True):
        ref = _row_references(row)[0]
        sc = scorer.score(ref, pred)
        scored.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source_text": row.get("source_text") or _user_content(row),
                "reference": ref,
                "prediction": pred,
                "rouge1_f1": round(sc["rouge1"].fmeasure * 100.0, 2),
                "rouge2_f1": round(sc["rouge2"].fmeasure * 100.0, 2),
                "rougeL_f1": round(sc["rougeL"].fmeasure * 100.0, 2),
                "length_ratio": len(pred.split()) / float(max(1, len(ref.split()))),
            }
        )
    n = max(1, len(scored))
    metrics = {
        "n": len(scored),
        "rouge1_f1": round(sum(s["rouge1_f1"] for s in scored) / n, 2),
        "rouge2_f1": round(sum(s["rouge2_f1"] for s in scored) / n, 2),
        "rougeL_f1": round(sum(s["rougeL_f1"] for s in scored) / n, 2),
        "avg_length_ratio": round(sum(s["length_ratio"] for s in scored) / n, 3),
        "empty_prediction_pct": round(100.0 * sum(1 for s in scored if not s["prediction"]) / n, 2),
    }
    return scored, metrics


# =============================================================================
# Local tools (score only, never execute predictions)
# =============================================================================


def _parse_local_call(text: str) -> tuple[str, dict] | None:
    """Parse one Qwen XML call or its JSON equivalent. Reject ambiguous multi-calls."""
    text = text.strip()
    wrapped = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if wrapped:
        text = wrapped[1]
        if "<tool_call>" in text or "</tool_call>" in text:
            return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            function = obj.get("function", obj)
            if not isinstance(function, dict):
                return None
            name, args = function.get("name"), function.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(name, str) and name and isinstance(args, dict):
                return name, args
        except json.JSONDecodeError:
            pass
        return None

    call = re.fullmatch(r"<function=([\w.-]+)>\s*(.*?)\s*</function>", text, re.S)
    if not call or not wrapped:
        return None
    args = {}
    body = call[2]
    while body:
        param = re.match(r"<parameter=([\w.-]+)>(.*?)</parameter>\s*", body, re.S)
        if not param or param[1] in args or "<parameter=" in param[2]:
            return None
        key, value = param[1], param[2].strip()
        # Qwen emits strings verbatim and JSON-encodes non-string arguments.
        # Preserve numeric-looking strings such as a notes query of "2026".
        if key in {"limit", "to", "cc"} or value == "null":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass  # retain invalid values for the schema validator
        args[key] = value
        body = body[param.end() :]
    return call[1], args


def _score_local_tools(rows: list[dict], preds: list[str]) -> tuple[list[dict], dict]:
    scored = []
    for row, pred in zip(rows, preds, strict=True):
        call = _parse_local_call(pred)
        tool, args = call or (None, None)
        if call:
            action = "clarify" if tool == "ask_user" else "tool_call"
        elif not pred.strip() or "<tool_call" in pred or "<function=" in pred or pred.lstrip().startswith("{"):
            action = "invalid"
        else:
            action = "direct_answer"
        gold = row["expected_action"]
        expected_tool = row.get("expected_tool")
        tool_match = tool is not None and tool == expected_tool
        result = validate_tool_call(tool, args) if action == "tool_call" else None
        valid = bool(result and result.ok)
        exact = False
        if gold == "tool_call" and tool_match and valid:
            expected = validate_tool_call(expected_tool, row.get("expected_arguments"))
            exact = expected.ok and result.arguments == expected.arguments
        scored.append(
            {
                "id": row.get("id"),
                "prediction": pred,
                "expected_action": gold,
                "expected_tool": expected_tool,
                "expected_arguments": row.get("expected_arguments"),
                "predicted_action": action,
                "predicted_tool": tool,
                "predicted_arguments": args,
                "action_match": action == gold,
                "tool_match": tool_match,
                "schema_valid": valid if gold == "tool_call" else None,
                "validation_errors": result.errors if result and not valid else None,
                "exact_normalized_args": exact if gold == "tool_call" else None,
            }
        )

    named = [r for r in scored if r["expected_action"] in ("tool_call", "clarify")]
    calls = [r for r in named if r["expected_action"] == "tool_call"]
    clarifications = [r for r in named if r["expected_action"] == "clarify"]
    action_hits = sum(r["action_match"] for r in scored)
    tool_hits = sum(r["tool_match"] for r in named)
    schema_hits = sum(r["tool_match"] and r["schema_valid"] for r in calls)
    args_hits = sum(r["exact_normalized_args"] for r in calls)

    def pct(hits: int, group: list) -> float | None:
        return round(100 * hits / len(group), 2) if group else None

    return scored, {
        "n": len(scored),
        "action_hits": action_hits,
        "action_accuracy_pct": pct(action_hits, scored),
        "n_tool_or_clarify_rows": len(named),
        "tool_name_hits": tool_hits,
        "tool_name_accuracy_pct": pct(tool_hits, named),
        "n_tool_call_rows": len(calls),
        "n_clarify_rows": len(clarifications),
        "clarify_recall_pct": pct(sum(r["action_match"] for r in clarifications), clarifications),
        "calls_instead_of_clarification": sum(r["predicted_action"] == "tool_call" for r in clarifications),
        "correct_tool_valid_schema_hits": schema_hits,
        "correct_tool_valid_schema_pct": pct(schema_hits, calls),
        # Legacy keys refer to an exact tool NAME, never argument equality.
        "schema_valid_exact_hits": schema_hits,
        "schema_valid_any_hits": sum(r["schema_valid"] for r in calls),
        "schema_valid_exact_tool_call_pct": pct(schema_hits, calls),
        "exact_normalized_args_hits": args_hits,
        "exact_normalized_args_pct": pct(args_hits, calls),
    }


# =============================================================================
# Function-calling MCQ scoring (when2call_mcq)
# =============================================================================


def _choice_texts(row: dict[str, Any]) -> list[str] | None:
    """Normalize `choices`/`options`/`candidates` (strings or dicts) into plain texts."""
    raw = row.get("choices") or row.get("options") or row.get("candidates")
    if not isinstance(raw, list) or not raw:
        return None
    texts: list[str] = []
    for item in raw:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            for key in ("text", "content", "option", "value", "label"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    texts.append(val)
                    break
            else:
                texts.append(json.dumps(item, ensure_ascii=False))
        else:
            texts.append(str(item))
    return texts


def _answer_index(answer: Any, choices: list[str]) -> int | None:
    """Resolve `answer`/`correct_answer` (text, letter, or 0-based index) to a choice index."""
    if answer is None or isinstance(answer, bool):
        return None
    if isinstance(answer, int):
        return answer if 0 <= answer < len(choices) else None
    if isinstance(answer, dict):
        for key in ("index", "idx", "label", "text", "content", "value"):
            if key in answer:
                resolved = _answer_index(answer[key], choices)
                if resolved is not None:
                    return resolved
        return None
    if isinstance(answer, str):
        text = answer.strip()
        if not text:
            return None
        lowered = text.lower()
        for idx, choice in enumerate(choices):
            if choice.strip().lower() == lowered:
                return idx
        if len(text) == 1 and text.isalpha():
            pos = ord(lowered) - ord("a")
            if 0 <= pos < len(choices):
                return pos
        if text.isdigit():
            val = int(text)
            if 0 <= val < len(choices):
                return val
            if 1 <= val <= len(choices):
                return val - 1
        for idx, choice in enumerate(choices):
            if lowered in choice.strip().lower():
                return idx
    return None


def _render_mcq_full_text(
    row: dict[str, Any],
    prompt: str,
    choice: str,
    tokenizer: Any,
) -> str:
    """Render full `prompt + candidate_response` for MCQ scoring.

    When `row["answers"]` maps choice labels (e.g. `direct`, `tool_call`, `request_for_info`,
    `cannot_answer`) to actual assistant responses, render the response through the model's
    native chat template (including `<tool_call>` formatting for `tool_call` with `tools=`).
    """
    answers_map = row.get("answers")
    if isinstance(answers_map, dict) and choice in answers_map:
        ans = answers_map[choice]
        msgs = _prompt_messages(row)
        tools = row.get("tools")
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "enable_thinking": False,
        }
        if isinstance(tools, list) and tools:
            tpl_kwargs["tools"] = tools
        if choice == "tool_call":
            try:
                tc_obj = json.loads(ans) if isinstance(ans, str) else ans
                if isinstance(tc_obj, dict) and "name" in tc_obj:
                    asst_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": tc_obj["name"],
                                    "arguments": tc_obj.get("arguments", {}),
                                },
                            }
                        ],
                    }
                    return tokenizer.apply_chat_template(msgs + [asst_msg], **tpl_kwargs)
            except Exception:
                pass
        asst_msg = {"role": "assistant", "content": str(ans)}
        return tokenizer.apply_chat_template(msgs + [asst_msg], **tpl_kwargs)

    joiner = "" if prompt.endswith((" ", "\n")) else " "
    return prompt + joiner + choice


def _mean_logprob(lm_head: Any, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if not targets.numel():
        return hidden.new_tensor(float("-inf"), dtype=torch.float32)
    # Limit peak memory for long tool arguments with a large vocabulary.
    total = hidden.new_zeros((), dtype=torch.float32)
    for h, ids in zip(hidden.split(128), targets.split(128)):
        total -= torch.nn.functional.cross_entropy(lm_head(h).float(), ids, reduction="sum")
    return total / targets.numel()


def _prefix_length(prefix: list[int], full: list[int]) -> int:
    if full[: len(prefix)] == prefix:
        return len(prefix)
    return next((i for i, (a, b) in enumerate(zip(prefix, full)) if a != b), min(len(prefix), len(full)))


def _candidate_logprobs(
    model: Any,
    tokenizer: Any,
    full_texts: list[str],
    prompt_lens: list[int],
    batch_size: int,
) -> list[float]:
    """Mean token log-probability of each candidate continuation under the model.

    Length-sorts candidates to minimize padding overhead and automatically halves batch size on OOM.
    """
    n = len(full_texts)
    if n == 0:
        return []
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    order = sorted(range(n), key=lambda i: len(full_texts[i]))
    results: list[float] = [float("-inf")] * n
    cur_bs = max(1, batch_size)
    pos = 0
    scored_batches = 0
    try:
        while pos < n:
            idxs = order[pos : pos + cur_bs]
            texts = [full_texts[i] for i in idxs]
            sub_lens = [prompt_lens[i] for i in idxs]
            try:
                enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
                lengths = enc["attention_mask"].sum(dim=1).tolist()
                enc = enc.to(device)
                with torch.inference_mode():
                    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
                    hidden = causal_lm.model(**enc, use_cache=False).last_hidden_state
                    scores = []
                    for j, (start, end) in enumerate(zip(sub_lens, lengths)):
                        start = max(1, start)
                        scores.append(
                            _mean_logprob(
                                causal_lm.lm_head, hidden[j, start - 1 : end - 1], enc["input_ids"][j, start:end]
                            )
                        )
                    for orig_idx, score in zip(idxs, torch.stack(scores).tolist()):
                        results[orig_idx] = score
            except torch.cuda.OutOfMemoryError:
                if not on_cuda or cur_bs == 1:
                    raise
                torch.cuda.empty_cache()
                cur_bs = max(1, cur_bs // 2)
                print(f"[when2call_mcq] OOM -> reducing batch_size to {cur_bs}", flush=True)
                continue

            pos += len(idxs)
            scored_batches += 1
            if scored_batches % 50 == 0 or pos >= n:
                print(f"[when2call_mcq] scored {pos}/{n} candidates (bs={cur_bs})", flush=True)
    finally:
        tokenizer.padding_side = prev_side
    return results


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


ANSWER_KEYS = ("answer_index", "answer", "correct_answer", "label", "target", "gold")


def _repeat_cache(cache: Any, repeats: int) -> Any:
    """Expand a DynamicCache (both attention KV layers and Gated DeltaNet linear layers) along dim 0."""
    for layer in cache.layers:
        if hasattr(layer, "batch_repeat_interleave"):
            layer.batch_repeat_interleave(repeats)
        else:
            for attr, val in vars(layer).items():
                if isinstance(val, torch.Tensor) and val.ndim > 0:
                    setattr(layer, attr, val.repeat_interleave(repeats, dim=0).contiguous())
                elif isinstance(val, list) and val and any(isinstance(x, torch.Tensor) and x.ndim > 0 for x in val):
                    setattr(
                        layer,
                        attr,
                        [
                            x.repeat_interleave(repeats, dim=0).contiguous()
                            if (isinstance(x, torch.Tensor) and x.ndim > 0)
                            else x
                            for x in val
                        ],
                    )
                elif isinstance(val, dict) and val and any(isinstance(x, torch.Tensor) and x.ndim > 0 for x in val.values()):
                    setattr(
                        layer,
                        attr,
                        {
                            dk: (
                                dv.repeat_interleave(repeats, dim=0).contiguous()
                                if (isinstance(dv, torch.Tensor) and dv.ndim > 0)
                                else dv
                            )
                            for dk, dv in val.items()
                        },
                    )
    return cache


def _cached_row_logprobs(
    causal_lm: Any, prefix: list[int], candidates: list[list[int]], pad_id: int, cache_key: str
) -> list[float]:
    """Keep the cache local so even a failed forward releases it before retrying."""
    device = next(causal_lm.parameters()).device
    pref_out = causal_lm.model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
    k = len(candidates)
    width = max(map(len, candidates))
    ids = torch.tensor([c + [pad_id] * (width - len(c)) for c in candidates], device=device, dtype=torch.long)
    hidden = pref_out.last_hidden_state[:, -1:, :].expand(k, -1, -1)
    if width > 1:
        cache = getattr(pref_out, "cache", None)
        if cache is None:
            cache = pref_out.past_key_values
        # Each continuation is right padded. Causality keeps padding out of
        # the scored positions and the cache is discarded after this call.
        out = causal_lm.model(input_ids=ids[:, :-1], use_cache=False, **{cache_key: _repeat_cache(cache, k)})
        hidden = torch.cat((hidden, out.last_hidden_state), dim=1)
    scores = [_mean_logprob(causal_lm.lm_head, hidden[j, : len(c)], ids[j, : len(c)]) for j, c in enumerate(candidates)]
    return torch.stack(scores).tolist()


def _score_mcq_prefix_cached(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    prompts: list[str],
    choices_per_row: list[list[str] | None],
) -> dict[int, list[tuple[int, float]]]:
    """Prefill once per aligned row, falling back to serial full forwards when necessary."""
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(causal_lm.model.forward).parameters
    cache_key = "cache" if "cache" in params else "past_key_values"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    by_row: dict[int, list[tuple[int, float]]] = {}
    with torch.inference_mode():
        for row_idx, (row, prompt, choices) in enumerate(zip(rows, prompts, choices_per_row)):
            if not choices:
                continue
            prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            texts = [_render_mcq_full_text(row, prompt, choice, tokenizer) for choice in choices]
            full = tokenizer(texts, add_special_tokens=False)["input_ids"]
            lengths = [_prefix_length(prefix, ids) for ids in full]
            scores = None
            if prefix and all(n == len(prefix) for n in lengths):
                candidates = [ids[len(prefix) :] for ids in full]
                try:
                    scores = _cached_row_logprobs(causal_lm, prefix, candidates, pad_id, cache_key)
                except torch.cuda.OutOfMemoryError:
                    # Leave the exception scope before freeing the cached forward's tensors.
                    pass
                if scores is None:
                    torch.cuda.empty_cache()
            if scores is None:
                scores = _candidate_logprobs(model, tokenizer, texts, lengths, batch_size=1)
            by_row[row_idx] = list(enumerate(scores))
            if (row_idx + 1) % 250 == 0 or row_idx + 1 == len(rows):
                print(f"[when2call_mcq] scored {row_idx + 1}/{len(rows)} examples", flush=True)
    return by_row


def _score_mcq(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    eos_token_ids: list[int],
    use_prefix_cache: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Length-normalized log-likelihood MCQ scoring with shared-prefix caching and generation fallback."""
    choices_per_row = [_choice_texts(r) for r in rows]
    answers = [_answer_index(_first_present(r, ANSWER_KEYS), choices_per_row[i] or []) for i, r in enumerate(rows)]

    on_cuda = next(model.parameters()).device.type == "cuda"
    score_start = time.perf_counter()

    if use_prefix_cache:
        by_row = _score_mcq_prefix_cached(model, tokenizer, rows, prompts, choices_per_row)
    else:
        # Flatten (row, choice) pairs into one scoring batch list, remembering each pair's owner.
        flat_full_texts: list[str] = []
        flat_lens: list[int] = []
        owners: list[tuple[int, int]] = []
        for row_idx, (row, prompt, choices) in enumerate(zip(rows, prompts, choices_per_row)):
            if not choices:
                continue
            prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            for choice_idx, choice in enumerate(choices):
                full = _render_mcq_full_text(row, prompt, choice, tokenizer)
                flat_full_texts.append(full)
                flat_lens.append(_prefix_length(prefix, tokenizer(full, add_special_tokens=False)["input_ids"]))
                owners.append((row_idx, choice_idx))

        scores = _candidate_logprobs(model, tokenizer, flat_full_texts, flat_lens, batch_size)
        by_row = {}
        for (row_idx, choice_idx), score in zip(owners, scores):
            by_row.setdefault(row_idx, []).append((choice_idx, score))

    scored: list[dict[str, Any]] = []
    gen_needed: list[int] = []
    for row_idx, row in enumerate(rows):
        choices = choices_per_row[row_idx]
        entry: dict[str, Any] = {
            "id": row.get("id"),
            "benchmark": "when2call_mcq",
            "source_text": row.get("source_text") or _user_content(row),
            "choices": choices,
            "answer_index": answers[row_idx],
            "scoring": "generation" if not choices else "loglikelihood",
        }
        if choices:
            ranked = sorted(by_row.get(row_idx, []), key=lambda x: x[1], reverse=True)
            finite = [r for r in ranked if r[1] > float("-inf")]
            pred_idx = finite[0][0] if finite else None
            entry["choice_mean_logprobs"] = {str(idx): round(sc, 4) for idx, sc in sorted(by_row.get(row_idx, []))}
            entry["predicted_index"] = pred_idx
            entry["predicted_text"] = choices[pred_idx] if pred_idx is not None else None
            if len(finite) > 1:
                entry["top1_top2_margin"] = round(finite[0][1] - finite[1][1], 4)
            entry["correct"] = None if answers[row_idx] is None else pred_idx == answers[row_idx]
        else:
            gen_needed.append(row_idx)
        scored.append(entry)

    gen_tokens = 0
    gen_runtime = 0.0
    if gen_needed:
        gen_out = _generate(
            model,
            tokenizer,
            [prompts[i] for i in gen_needed],
            batch_size,
            max_new_tokens,
            eos_token_ids,
            "when2call_mcq/gen",
        )
        gen_tokens = gen_out["total_generated_tokens"]
        gen_runtime = gen_out["runtime_s"]
        for pos, row_idx in enumerate(gen_needed):
            raw = gen_out["predictions"][pos]
            gold = _first_present(rows[row_idx], ANSWER_KEYS)
            entry = scored[row_idx]
            entry["predicted_text"] = raw
            if isinstance(gold, str) and gold.strip():
                entry["correct"] = gold.strip().lower() in raw.strip().lower()
            elif isinstance(gold, int):
                entry["correct"] = None
            else:
                entry["correct"] = None

    metrics = _mcq_metrics(scored)
    if on_cuda:
        torch.cuda.synchronize()
    runtime_s = time.perf_counter() - score_start
    metrics["generation_fallback_runtime_s"] = round(gen_runtime, 2)
    return scored, {"metrics": metrics, "total_generated_tokens": gen_tokens, "runtime_s": runtime_s}


def _mcq_metrics(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate MCQ accuracy from per-example results produced by `_score_mcq`."""
    resolved = [s for s in scored if s.get("correct") is not None]
    n_correct = sum(1 for s in resolved if s.get("correct"))
    margins = [s["top1_top2_margin"] for s in scored if s.get("top1_top2_margin") is not None]
    n_mcq = sum(1 for s in scored if s.get("scoring") == "loglikelihood")
    by_answer = {}
    for row in resolved:
        if row.get("scoring") != "loglikelihood":
            continue
        label = row["choices"][row["answer_index"]]
        group = by_answer.setdefault(label, {"n": 0, "correct": 0})
        group["n"] += 1
        group["correct"] += int(row["correct"])
    for group in by_answer.values():
        group["recall_pct"] = round(100 * group["correct"] / group["n"], 2)
    return {
        "by_correct_answer": by_answer,
        "n": len(scored),
        "n_loglikelihood": n_mcq,
        "n_generation_fallback": len(scored) - n_mcq,
        "n_with_resolved_answer": len(resolved),
        "n_correct": n_correct,
        "accuracy_pct": round(100.0 * n_correct / max(1, len(resolved)), 2),
        "mean_top1_top2_margin": round(sum(margins) / len(margins), 4) if margins else None,
        "answer_indexing": "exact choice text > a-z letter > 0-based index",
    }


# =============================================================================
# Translation scoring (in22_gen / in22_conv / flores_plus)
# =============================================================================


def _script_purity(text: str, lang: str | None) -> float | None:
    """Fraction of alphabetic characters belonging to `lang`'s expected script."""
    if not lang:
        return None
    code = lang.strip().upper()
    ranges = _SCRIPT_RANGES.get(code)
    if ranges is None and code not in {"EN"}:
        return None
    alpha = 0
    matched = 0
    for ch in text or "":
        if not ch.isalpha():
            continue
        alpha += 1
        if ranges is None:
            if ch.isascii():
                matched += 1
            continue
        cp = ord(ch)
        if any(lo <= cp <= hi for lo, hi in ranges):
            matched += 1
    if alpha == 0:
        return 0.0
    return matched / float(alpha)


def _translate_meta(row: dict[str, Any], default_tgt: str | None = None) -> tuple[str, str, str]:
    """Return (direction, src_lang, tgt_lang) tolerating several corpus schemas."""
    src = row.get("src_lang") or row.get("source_lang") or row.get("src")
    tgt = row.get("tgt_lang") or row.get("target_lang") or row.get("tgt")
    direction = row.get("direction") or row.get("lang_pair") or row.get("pair")
    if isinstance(direction, str) and "->" in direction:
        left, right = direction.split("->", 1)
        src = src or left.strip()
        tgt = tgt or right.strip()
    src = str(src or "EN").strip().upper()
    tgt = str(tgt or default_tgt or "HI").strip().upper()
    direction = str(direction) if direction else f"{src}->{tgt}"
    return direction, src, tgt


def _score_translate(
    rows: list[dict[str, Any]], preds: list[str], default_tgt: str | None
) -> tuple[list[dict], dict]:
    scored: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds, strict=True):
        direction, src, tgt = _translate_meta(row, default_tgt)
        ref = _row_references(row)[0]
        purity = _script_purity(pred, tgt)
        scored.append(
            {
                "id": row.get("id"),
                "direction": direction,
                "src_lang": src,
                "tgt_lang": tgt,
                "source_text": row.get("source_text") or _user_content(row),
                "reference": ref,
                "prediction": pred,
                "script_purity": None if purity is None else round(purity, 4),
                "length_ratio": len(pred.split()) / float(max(1, len(ref.split()))),
                "empty_prediction": not pred.strip(),
            }
        )

    chrf_m = sacrebleu.metrics.CHRF(word_order=2)
    spbleu_m = sacrebleu.metrics.BLEU(tokenize="flores200")
    bleu13a_m = sacrebleu.metrics.BLEU(tokenize="13a")

    def group_metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {"n": 0}
        hyps = [g["prediction"] for g in group]
        refs = [[g["reference"] for g in group]]
        purities = [g["script_purity"] for g in group if g["script_purity"] is not None]
        return {
            "n": len(group),
            "chrf_pp": round(float(chrf_m.corpus_score(hyps, refs).score), 2),
            "spbleu_flores200": round(float(spbleu_m.corpus_score(hyps, refs).score), 2),
            "bleu_13a": round(float(bleu13a_m.corpus_score(hyps, refs).score), 2),
            "script_purity_mean": round(sum(purities) / len(purities), 4) if purities else None,
            "script_ok_pct": round(100.0 * sum(1 for p in purities if p >= 0.80) / len(purities), 2) if purities else None,
            "avg_length_ratio": round(sum(g["length_ratio"] for g in group) / len(group), 3),
            "empty_prediction_pct": round(100.0 * sum(1 for g in group if g["empty_prediction"]) / len(group), 2),
        }

    by_direction: dict[str, dict[str, Any]] = {}
    for direction in sorted({s["direction"] for s in scored}):
        by_direction[direction] = group_metrics([s for s in scored if s["direction"] == direction])

    metrics: dict[str, Any] = {
        "n": len(scored),
        "by_direction": by_direction,
        "overall": group_metrics(scored),
    }
    if by_direction:
        metrics["macro"] = {
            key: round(sum(d[key] for d in by_direction.values() if d.get(key) is not None) / len(by_direction), 2)
            for key in ("chrf_pp", "spbleu_flores200", "bleu_13a")
        }
    return scored, metrics


# =============================================================================
# Per-benchmark orchestration
# =============================================================================


def _metric_signatures() -> dict[str, Any]:
    chrf_m = sacrebleu.metrics.CHRF(word_order=2)
    spbleu_m = sacrebleu.metrics.BLEU(tokenize="flores200")
    bleu_m = sacrebleu.metrics.BLEU(tokenize="13a")
    for metric in (chrf_m, spbleu_m, bleu_m):
        metric.corpus_score(["a"], [["a"]])
    import rouge_score as rouge_score_pkg

    return {
        "sacrebleu_version": sacrebleu.__version__,
        "chrf_pp": str(chrf_m.get_signature()),
        "spbleu_flores200": str(spbleu_m.get_signature()),
        "bleu_13a": str(bleu_m.get_signature()),
        "rouge_score_version": getattr(rouge_score_pkg, "__version__", "0.1.2"),
        "rouge_stemmer": True,
        "gleu_implementation": "scripts.evaluate.compute_corpus_gleu (internal JFLEG scorer, 500 iters, seed 42)",
        "sari_implementation": "scripts.evaluate.compute_sari_sentence (sentence mean, regex tokenizer, keep/add F1, delete precision)",
    }


def run_benchmark(
    spec: BenchmarkSpec,
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    batch_size: int,
    max_samples: int | None,
    max_new_tokens: int | None,
    eos_token_ids: list[int],
    model_meta: dict[str, Any],
    use_prefix_cache: bool = True,
) -> dict[str, Any]:
    """Generate, score, and persist one benchmark. Returns its metrics dict."""
    data_path = DATA_V2 / spec.rel_path
    rows = _read_jsonl(data_path)
    if max_samples is not None:
        rows = rows[:max_samples]
    if not rows:
        raise RuntimeError(f"{spec.name}: no rows found in {data_path}")

    n_new = max_new_tokens or spec.max_new_tokens
    print(f"\n[{spec.name}] {len(rows)} examples from {data_path.relative_to(ROOT)}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prompts = _build_prompts(rows, tokenizer)
    gen: dict[str, Any]
    if spec.task == "rewrite":
        gen = _generate(model, tokenizer, prompts, batch_size, n_new, eos_token_ids, spec.name)
        scored, metrics = _score_rewrite(spec, rows, gen["predictions"])
    elif spec.task == "summarize":
        gen = _generate(model, tokenizer, prompts, batch_size, n_new, eos_token_ids, spec.name)
        scored, metrics = _score_summarize(rows, gen["predictions"])
    elif spec.name == "local_tools":
        gen = _generate(model, tokenizer, prompts, batch_size, n_new, eos_token_ids, spec.name)
        scored, metrics = _score_local_tools(rows, gen["predictions"])
    elif spec.name == "when2call_mcq":
        scored, gen = _score_mcq(
            model, tokenizer, rows, prompts, batch_size, n_new, eos_token_ids, use_prefix_cache=use_prefix_cache
        )
        gen.setdefault("batch_size_used", batch_size)
        metrics = gen["metrics"]
    elif spec.task == "translate":
        first = rows[0].get("tgt_lang") if isinstance(rows[0].get("tgt_lang"), str) else None
        gen = _generate(model, tokenizer, prompts, batch_size, n_new, eos_token_ids, spec.name)
        scored, metrics = _score_translate(rows, gen["predictions"], first)
    else:  # pragma: no cover - registry is closed
        raise ValueError(f"unknown task {spec.task!r}")

    for rec in scored:
        rec.setdefault("benchmark", spec.name)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{spec.name}_predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in scored:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_runtime = gen["runtime_s"]
    payload: dict[str, Any] = {
        "benchmark": spec.name,
        "task": spec.task,
        "mode": "lora_adapter" if model_meta.get("adapter_path") else "zero_shot_base",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model_id": model_meta.get("model_id", DEFAULT_BASE_MODEL_ID),
        "base_revision": model_meta.get("revision", DEFAULT_BASE_REVISION),
        "adapter_path": model_meta.get("adapter_path"),
        "model_class": model_meta.get("model_class"),
        "tokenizer_class": model_meta.get("tokenizer_class"),
        "dtype": model_meta.get("dtype"),
        "device": model_meta.get("device"),
        "decoding": {
            "do_sample": False,
            "use_kernels": model_meta.get("use_kernels", False),
            "prefix_cache": use_prefix_cache if spec.name == "when2call_mcq" else None,
            "enable_thinking": False,
            "max_new_tokens": n_new,
            "batch_size_requested": batch_size,
            "batch_size_used": gen.get("batch_size_used"),
            "padding_side": tokenizer.padding_side,
            "eos_token_ids": eos_token_ids,
        },
        "dataset": {
            "path": str(data_path.relative_to(ROOT)),
            "total_examples": len(scored),
            "max_samples": max_samples,
        },
        "metrics": metrics,
        "metric_signatures": _metric_signatures() if spec.task != "fncall" else {},
    }
    payload.update(_resource_stats(total_runtime, len(scored), gen["total_generated_tokens"]))
    _write_json(output_dir / f"{spec.name}_metrics.json", payload)
    _refresh_summary(output_dir)
    print(f"[{spec.name}] done: {json.dumps(metrics, ensure_ascii=False)[:300]}", flush=True)
    return payload


def _refresh_summary(output_dir: Path) -> dict[str, Any]:
    """Rebuild summary.json from every `<bench>_metrics.json` currently in output_dir."""
    entries: dict[str, Any] = {}
    for path in sorted(output_dir.glob("*_metrics.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        name = payload.get("benchmark") or path.stem.removesuffix("_metrics")
        resources = payload.get("resources", payload)
        entries[name] = {
            "base_model_id": payload.get("base_model_id") or payload.get("model_id"),
            "base_revision": payload.get("base_revision") or payload.get("revision"),
            "task": payload.get("task") or (SPECS[name].task if name in SPECS else None),
            "mode": payload.get("mode"),
            "timestamp": payload.get("timestamp"),
            "total_examples": payload.get("dataset", {}).get("total_examples", payload.get("metrics", {}).get("n")),
            "runtime_s": resources.get("runtime_s"),
            "avg_latency_ms_per_example": resources.get("avg_latency_ms_per_example"),
            "throughput_tokens_per_sec": resources.get("throughput_tokens_per_sec"),
            "metrics": payload.get("metrics"),
        }

    def shared(key: str) -> str | None:
        values = {entry[key] for entry in entries.values() if entry[key]}
        return values.pop() if len(values) == 1 else None

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model_id": shared("base_model_id"),
        "base_revision": shared("base_revision"),
        "output_dir": str(output_dir),
        "completed_benchmarks": sorted(entries),
        "missing_benchmarks": [b for b in ALL_BENCHMARKS if b not in entries],
        "benchmarks": entries,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


# =============================================================================
# CLI
# =============================================================================


def _parse_benchmarks(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_BENCHMARKS)
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [n for n in names if n not in SPECS]
    if unknown:
        raise SystemExit(f"Unknown benchmark(s): {', '.join(unknown)}\nSupported: {', '.join(ALL_BENCHMARKS)}")
    return names


def _resolve_benchmarks(requested: list[str], explicit: bool) -> tuple[list[str], list[str]]:
    """Split requested benchmarks into available ones and ones whose data is not prepared yet."""
    available: list[str] = []
    missing: list[str] = []
    for name in requested:
        if (DATA_V2 / SPECS[name].rel_path).exists():
            available.append(name)
        else:
            missing.append(name)
    if missing and explicit:
        detail = ", ".join(f"{n} -> data/v2/{SPECS[n].rel_path}" for n in missing)
        raise SystemExit(f"Missing benchmark data for: {detail}\nPrepare it first or use --benchmarks all.")
    return available, missing


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batched zero-shot baselines for data/v2 external benchmarks on frozen Qwen3.5-0.8B."
    )
    parser.add_argument(
        "--benchmarks",
        default="all",
        help=f"Comma-separated benchmark names or 'all' (includes local_tools when available). Supported: {', '.join(ALL_BENCHMARKS)}",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Generation/max-forward batch size (default: 16)")
    parser.add_argument(
        "--per-benchmark-batch-size",
        default="",
        help="Optional overrides, e.g. 'jfleg=8,flores_plus=4'",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Cap examples per benchmark (default: full benchmark)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override the per-benchmark generation budget")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Metrics/predictions directory")
    parser.add_argument(
        "--skip-existing", action="store_true", help="Skip a benchmark whose <bench>_metrics.json already exists"
    )
    parser.add_argument("--use-kernels", action="store_true", help="Enable optional HF kernels")
    parser.add_argument(
        "--prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse the shared prompt cache for When2Call candidates",
    )
    parser.add_argument("--device", default="cuda", help="Torch device for the model")
    parser.add_argument(
        "--model-id",
        default=DEFAULT_BASE_MODEL_ID,
        help=f"HF base model id (default: {DEFAULT_BASE_MODEL_ID})",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help=f"HF model revision (default: pinned {DEFAULT_BASE_REVISION} for 0.8B, else 'main')",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional path to a trained bf16 LoRA adapter dir to evaluate via PeftModel.from_pretrained",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading base model if not already cached in .hf_cache (for fresh cloud GPUs or alternate models)",
    )
    return parser


def _parse_overrides(raw: str) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise SystemExit(f"Invalid --per-benchmark-batch-size entry: {chunk!r} (expected name=int)")
        name, value = chunk.split("=", 1)
        name = name.strip()
        if name not in SPECS:
            raise SystemExit(f"Unknown benchmark in --per-benchmark-batch-size: {name!r}")
        overrides[name] = int(value)
    return overrides


def main() -> None:
    args = build_arg_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    requested = _parse_benchmarks(args.benchmarks)
    explicit = args.benchmarks.strip().lower() != "all"
    selected, missing = _resolve_benchmarks(requested, explicit)
    if missing:
        print(
            "WARNING: skipping benchmarks with missing data (prepare them first):\n  "
            + "\n  ".join(f"{n} -> data/v2/{SPECS[n].rel_path}" for n in missing),
            flush=True,
        )
    if args.skip_existing:
        skipped = [n for n in selected if (output_dir / f"{n}_metrics.json").exists()]
        if skipped:
            print(f"Skipping benchmarks with existing metrics: {', '.join(skipped)}", flush=True)
        selected = [n for n in selected if n not in skipped]
    if not selected:
        print("Nothing to evaluate.", flush=True)
        _refresh_summary(output_dir)
        return

    overrides = _parse_overrides(args.per_benchmark_batch_size)

    if args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "0"

    revision = args.revision or (DEFAULT_BASE_REVISION if args.model_id == DEFAULT_BASE_MODEL_ID else "main")
    print(f"Loading frozen base model ({args.model_id} @ {revision})...", flush=True)
    model, tokenizer, model_meta = load_base_model_and_tokenizer(
        model_id=args.model_id,
        revision=revision,
        device=args.device,
        dtype=torch.bfloat16,
        local_files_only=not args.allow_download,
        use_kernels=args.use_kernels,
    )
    model_meta["use_kernels"] = args.use_kernels
    if args.adapter_path:
        from peft import PeftModel

        adapter_dir = str(Path(args.adapter_path).expanduser().resolve())
        print(f"Loading LoRA adapter from {adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, adapter_dir, adapter_name="eval_adapter")
        model.set_adapter("eval_adapter")
        model.eval()
        model_meta["adapter_path"] = adapter_dir
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_token_ids = get_eos_token_ids(model, tokenizer)
    print(f"Ready: {model_meta['model_class']} | eos_token_ids={eos_token_ids}", flush=True)

    completed: list[str] = []
    failures: dict[str, str] = {}
    for name in selected:
        spec = SPECS[name]
        try:
            run_benchmark(
                spec=spec,
                model=model,
                tokenizer=tokenizer,
                output_dir=output_dir,
                batch_size=overrides.get(name, args.batch_size),
                max_samples=args.max_samples,
                max_new_tokens=args.max_new_tokens,
                eos_token_ids=eos_token_ids,
                model_meta=model_meta,
                use_prefix_cache=args.prefix_cache,
            )
            completed.append(name)
        except Exception as exc:  # keep other benchmarks running
            failures[name] = f"{type(exc).__name__}: {exc}"
            print(f"[{name}] FAILED: {failures[name]}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = _refresh_summary(output_dir)
    print(
        f"\nCompleted {len(completed)}/{len(selected)} benchmark(s): {', '.join(completed) or 'none'}\n"
        f"Summary: {output_dir / 'summary.json'}\n"
        f"Still missing overall: {', '.join(summary['missing_benchmarks']) or 'none'}",
        flush=True,
    )
    if failures:
        for name, err in failures.items():
            print(f"  FAILED {name}: {err}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
