"""Offline audit of promoted v2 runs. Run from the repo with python -m scripts.audit_adapter_scores.

Reads frozen data and saved predictions only. Does not execute tool calls or run models.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from statistics import mean

import numpy as np

from scripts import eval_v2_baselines as ev
from scripts import eval_summarize_val as summaries
from scripts import eval_translate_val as translations
from scripts.train_grpo_rewrite import rep_ngram_rate
from src.orchestrator import has_5gram_loop


def data(name):
    with (ev.DATA_V2 / f"{name}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def aligned(rows, run):
    """Reject missing, repeated, mismatched or extraneous predictions before pairing."""
    saved = ev._read_jsonl(ev.ROOT / "runs" / f"{run}_predictions.jsonl")
    indexed = {r["id"]: r for r in saved}
    if (
        not rows
        or len(rows) != len(saved)
        or len(indexed) != len(rows)
        or indexed.keys() != {r["id"] for r in rows}
    ):
        raise ValueError(f"{run}: prediction IDs do not match the split one-to-one")
    ordered = [indexed[r["id"]] for r in rows]
    for row, pred in zip(rows, ordered, strict=True):
        for field in (
            "source_text",
            "reference",
            "references",
            "direction",
            "choices",
            "answer_index",
            "expected_action",
            "expected_tool",
            "expected_arguments",
        ):
            if field in pred and field in row and pred[field] != row[field]:
                raise ValueError(f"{run}: {field} mismatch on {row['id']}")
    return ordered


def predictions(rows, run):
    return [p["prediction"] for p in aligned(rows, run)]


def norm(s):
    return " ".join(s.lower().split())


def sources(task):
    splits = ["train_v21"] if task == "summarize" else ["train_v21", "grpo_train"]
    return {norm(r["source_text"]) for split in splits for r in data(f"{task}/{split}")}


def overlap(rows, train):
    return sum(norm(r["source_text"]) in train for r in rows)


def tool_key(name, args):
    return name, json.dumps(args, sort_keys=True)


def function_calls():
    targets = set()
    prompts = set()
    for r in data("fncall/train"):
        prompts.update(norm(m["content"]) for m in r["messages"] if m["role"] == "user")
        if r["source"] == "local" and r["expected_action"] == "tool_call":
            call = r["messages"][-1]["tool_calls"][0]["function"]
            targets.add(tool_key(call["name"], call["arguments"]))
    local = list(data("fncall/test_local_tools"))
    mcq = list(data("fncall/test_when2call_mcq"))
    report = {
        "mcq_source_ids": len({r["source_id"] for r in mcq}),
        "mcq_train_user_matches": sum(norm(r["question"]) in prompts for r in mcq),
        "local_train_user_matches": sum(norm(ev._user_content(r)) in prompts for r in local),
    }
    for folder in ("v2_baselines", "v2_baselines_qwen35_2b", "v2_eval_fncall"):
        calls, metrics = ev._score_local_tools(local, predictions(local, f"{folder}/local_tools"))
        slices = Counter()
        for row in calls:
            if row["expected_action"] != "tool_call":
                continue
            key = tool_key(row["expected_tool"], row["expected_arguments"])
            group = "seen" if key in targets else "unseen"
            slices[group] += 1
            slices[group + "_exact"] += int(row["exact_normalized_args"])
        path = folder + "_when2call_fixed" if folder == "v2_baselines" else folder
        answers = aligned(mcq, f"{path}/when2call_mcq")
        for row, pred in zip(mcq, answers, strict=True):
            if pred["predicted_text"] != row["choices"][pred["predicted_index"]]:
                raise ValueError(f"Inconsistent candidate on {row['id']}")
            pred["correct"] = pred["predicted_text"] == row["correct_answer"]
        report[folder] = {"local": metrics, "targets": slices, "mcq": ev._mcq_metrics(answers)}
    return report


def year_flags(row, pred):
    """Return two flags, for years absent from the source and from both source and reference."""

    def years(text):
        return set(re.findall(r"\b(?:19|20)\d{2}\b", text))

    novel = years(pred) - years(row["source_text"])
    return bool(novel), bool(novel - years(row["reference"]))


def rewrite():
    train = sources("rewrite")
    report = {}
    for name in ("asset", "paradetox", "jfleg", "cochrane"):
        rows = list(data(f"rewrite/test_{name}"))
        result = {"train_source_matches": overlap(rows, train)}
        for folder in ("v2_baselines", "v2_baselines_qwen35_2b", "v21_eval_rewrite", "v22_eval_rewrite"):
            suffix = "_cochrane384" if name == "cochrane" else ""
            preds = predictions(rows, f"{folder}{suffix}/{name}")
            _, metrics = ev._score_rewrite(ev.SPECS[name], rows, preds)
            metrics["triple_5gram_count"] = sum(map(has_5gram_loop, preds))
            if name == "cochrane":
                metrics["dup5_gt_25pct_count"] = sum(rep_ngram_rate(p) > 0.25 for p in preds)
                flags = [year_flags(r, p) for r, p in zip(rows, preds, strict=True)]
                metrics["year_absent_source"] = sum(a for a, b in flags)
                metrics["year_absent_both"] = sum(b for a, b in flags)
            result[folder] = metrics
        report[name] = result
    return report


def translate():
    train = sources("translate")
    report = {}
    for name in ("in22_gen", "in22_conv", "flores_plus"):
        rows = list(data(f"translate/test_{name}"))[:600]
        result = {"train_source_matches": overlap(rows, train), "pair_ids": len({r["pair_id"] for r in rows})}
        for folder in ("v2_baselines", "v2_baselines_qwen35_2b", "v2_eval_translate"):
            preds = predictions(rows, f"{folder}/{name}")
            scored, metrics = ev._score_translate(rows, preds, None)
            numeric = [
                (translations._norm_digits(p["source_text"]), translations._norm_digits(p["prediction"]))
                for p in scored
            ]
            result[folder] = {
                **metrics["macro"],
                "script_ok_pct": metrics["overall"]["script_ok_pct"],
                "numeric_rows": sum(bool(a) for a, b in numeric),
                "numeric_matches": sum(bool(a) and a == b for a, b in numeric),
                "loop_count": sum(map(has_5gram_loop, preds)),
            }
        paired = [r for r in rows if r["direction"] in ("HI->TE", "TE->HI")]
        pivot = predictions(paired, f"v2_eval_translate_pivot/{name}/adapters_translate")
        result["pivot"] = translations.score_predictions(paired, pivot)[1]["macro"]
        report[name] = result
    rows = list(data("translate/val_v21"))
    report["validation"] = {}
    for run in (
        "v2_translate_val_sweep_base/base",
        "v2_translate_val_sweep_full/checkpoint-1400",
        "v22_grpo_translate_val_sweep_full/checkpoint-120",
    ):
        report["validation"][run] = translations.score_predictions(rows, predictions(rows, run))[1]["macro"]
    return report


def high_coverage(row):
    """Diagnostic only. Count reference word occurrences found anywhere in the full source."""
    source = set(re.findall("[a-z0-9]+", row["source_text"].lower()))
    ref = re.findall("[a-z0-9]+", row["reference"].lower())
    return bool(ref) and sum(word in source for word in ref) >= 0.9 * len(ref)


def summarize():
    train = sources("summarize")
    report = {}
    for name, short in (("dialogsum", "ds"), ("meetingbank", "mb"), ("ami_v21", "ami")):
        rows = list(data(f"summarize/test_{name}"))
        if short == "mb":
            rows = summaries._stratified_by_domain(rows, 200)
        result = {
            "train_source_matches": overlap(rows, train),
            "unique_sources": len({r["source_text"] for r in rows}),
        }
        runs = (
            ["v2_baselines/dialogsum", "v2_baselines_qwen35_2b/dialogsum", "v2_eval_summarize/dialogsum"]
            if short == "ds"
            else [f"v2_summarize_test_{short}/{base}" for base in ("base", "base_2b")]
        )
        for run in runs:
            _, result[run] = ev._score_summarize(rows, predictions(rows, run))
        scores = []
        for suffix in ("", "_rp108"):
            saved = aligned(rows, f"v2_eval_summarize_{short}{suffix}/adapters_summarize")
            scored, metrics = summaries.score_predictions(
                rows, [p["prediction"] for p in saved], [p["hit_token_cap"] for p in saved]
            )
            scores.append(scored)
            result["retry" if suffix else "greedy"] = metrics["macro"]
            if short == "mb":
                for high in (True, False):
                    subset = [
                        p["rougeL"] for p, r in zip(scored, rows, strict=True) if high_coverage(r) == high
                    ]
                    metrics["macro"]["high_coverage" if high else "lower_coverage"] = [
                        len(subset),
                        round(mean(subset), 2),
                    ]
        pairs = list(zip(*scores, strict=True))
        result["changed"] = sum(a["prediction"] != b["prediction"] for a, b in pairs)
        if short == "ami":
            delta = [b["rougeL"] - a["rougeL"] for a, b in pairs]
            draws = np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(axis=1)
            result["retry_rougeL_delta_ci95"] = np.percentile(draws, [2.5, 97.5]).round(2).tolist()
        report[name] = result
    rows = summaries._stratified_by_domain(list(data("summarize/val_v21")), 150)
    report["validation"] = {}
    for model in ("base", "base_2b", "checkpoint-500"):
        saved = aligned(rows, f"v2_summarize_val_sweep/{model}")
        _, metrics = summaries.score_predictions(
            rows, [p["prediction"] for p in saved], [p["hit_token_cap"] for p in saved]
        )
        report["validation"][model] = metrics["macro"]
    return report


if __name__ == "__main__":
    print(json.dumps({f.__name__: f() for f in (function_calls, summarize, translate, rewrite)}, indent=2))
