"""Score saved Qwen3.5 responses with the pinned BFCL Python checker. No tool execution."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from scripts.eval_fncall_external import (
    BFCL,
    CATEGORIES,
    DATA,
    OUTPUT,
    SHA256,
    VERSION,
    W2C,
    held_out_check,
    load_cases,
    normalize,
    prompt_row,
)

CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>\s*(.*?)</function>\s*</tool_call>\s*", re.S)
PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>\s*", re.S)
MARKER = re.compile(r"</?(?:tool_call|function|parameter)|^\s*(?:[\[{]|```|[\w.]+\s*\()", re.I)
MODELS = ("base", "base_2b", "lora")


def parse(text, tools):
    """Require complete native calls. Plain text, malformed calls and valid calls stay distinct."""
    text = text.strip()
    if not text:
        return "invalid", []
    if not MARKER.search(text):
        return "text", []
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls = []
    # The native template explicitly permits an explanation before the first call.
    pos = text.find("<tool_call>")
    if pos < 0 or MARKER.search(text[:pos]):
        return "invalid", []
    while pos < len(text):
        match = CALL.match(text, pos)
        if not match:
            return "invalid", []
        name, body = match.groups()
        args = {}
        offset = 0
        while offset < len(body):
            param = PARAM.match(body, offset)
            if not param or param[1] in args or re.search(r"</?(?:parameter|function|tool_call)", param[2]):
                return "invalid", []
            key, value = param[1], param[2].strip()
            kind = schemas.get(name, {}).get(key, {}).get("type")
            # Qwen renders Python scalars via Jinja's string filter and containers via tojson.
            if kind == "boolean" and value in ("True", "False"):
                value = value == "True"
            elif kind in ("integer", "number", "boolean", "object", "array"):
                try:
                    value = json.loads(value)
                except (ValueError, RecursionError):
                    pass  # Leave strings intact for the checker's type and variable handling.
            args[key] = value
            offset = param.end()
        calls.append({name: args})
        pos = match.end()
    return "call", calls


def score_row(row, output, category, check):
    state, calls = parse(output["prediction"], prompt_row(row)["tools"])
    capped_text = output["hit_token_cap"] and state == "text"
    if output["hit_token_cap"]:
        state = "capped"
    names = [next(iter(call)) for call in calls]
    result = dict(id=row["id"], state=state, names=names, capped_text=capped_text)
    if category == W2C:
        label = row["correct_answer"]
        target = json.loads(row["answers"]["tool_call"])["name"]
        success = state == "call" and names == [target] if label == "tool_call" else state == "text"
        return dict(result, source_id=row["source_id"], label=label, success=success)
    if category == "irrelevance":
        return dict(result, success=state == "text")
    gold = row["ground_truth"]
    expected = [next(iter(call)) for call in gold]
    result["names_match"] = state == "call" and Counter(names) == Counter(expected)
    if state != "call":
        return dict(result, success=False, error=state)
    verdict = check(row["function"], calls, gold, category)
    return dict(result, success=verdict["valid"], error=None if verdict["valid"] else verdict["error_type"])


def summarize(scored, category):
    def counts(rows):
        hits = sum(r["success"] for r in rows)
        return dict(
            n=len(rows),
            hits=hits,
            pct=round(100 * hits / len(rows), 2),
            states=dict(Counter(r["state"] for r in rows)),
            capped_text=sum(r["capped_text"] for r in rows),
        )

    if category == W2C:
        groups = defaultdict(list)
        triplets = defaultdict(list)
        for r in scored:
            groups[r["label"]].append(r)
            triplets[r["source_id"]].append(r["success"])
        return dict(
            by_label={key: counts(group) for key, group in groups.items()},
            n_sources=len(triplets),
            all_three=sum(all(v) for v in triplets.values()),
        )
    metrics = counts(scored)
    if category != "irrelevance":
        metrics["names_match"] = sum(r["names_match"] for r in scored)
        metrics["errors"] = dict(Counter(r["error"] for r in scored if not r["success"]))
    return metrics


def official_checker():
    if version("bfcl-eval") != VERSION:
        raise ValueError(f"Use bfcl-eval=={VERSION}")
    from bfcl_eval.eval_checker.ast_eval.ast_checker import MODEL_CONFIG_MAPPING, Language, ast_checker

    # The BFCL Python checker consults this flag for names containing dots.
    MODEL_CONFIG_MAPPING["integrated-lora"] = SimpleNamespace(underscore_to_dot=False)

    def check(functions, calls, answers, category):
        return ast_checker(functions, calls, answers, Language.PYTHON, category, "integrated-lora")

    return check


def name_key(name):
    # Dots are often changed to underscores in the SFT corpus.
    return re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")


def training_calls():
    calls = defaultdict(list)
    with (DATA / "train.jsonl").open() as stream:
        for row in map(json.loads, stream):
            for message in row["messages"]:
                for tool in message.get("tool_calls", []):
                    fn = tool["function"]
                    calls[name_key(fn["name"])].append(fn["arguments"])
    return calls


def repeated_calls(rows, calls, check):
    """Flag any constituent call that a training target already solves, even within parallel tasks."""
    repeated = []
    for row in rows:
        for answer in row.get("ground_truth", []):
            (name,) = answer
            fn = next(f for f in row["function"] if f["name"] == name)
            if any(
                check([fn], [{name: args}], [answer], "simple_python")["valid"]
                for args in calls.get(name_key(name), [])
            ):
                repeated.append(row["id"])
                break
    return repeated


def local_fields(folder):
    """Compare explicit fields separate from free-form text and schema defaults."""
    with (DATA / "test_local_tools.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    with (folder / "local_tools_predictions.jsonl").open() as stream:
        preds = list(map(json.loads, stream))
    fields = {}
    for row, pred in zip(rows, preds, strict=True):
        if row["id"] != pred["id"]:
            raise ValueError("Local Tools prediction IDs do not match")
        if row["expected_action"] != "tool_call":
            continue
        for key, value in row["expected_arguments"].items():
            field = fields.setdefault(f"{row['expected_tool']}.{key}", {"n": 0, "hits": 0})
            field["n"] += 1
            args = pred["predicted_arguments"] or {}
            if (
                pred["predicted_tool"] == row["expected_tool"]
                and key in args
                and type(args[key]) is type(value)
                and args[key] == value
            ):
                field["hits"] += 1
    return fields


def paired_intervals(paired, draws=10000):
    """Paired percentile bootstrap in percentage points, by prompt within each BFCL category."""
    import numpy as np

    rng = np.random.default_rng(42)
    comparisons = {}
    for category, groups in paired.items():
        # Each cluster contains the row count and the two summed differences for that prompt.
        clusters = np.asarray(list(groups.values()), dtype=np.int32)
        sample = rng.integers(len(clusters), size=(draws, len(clusters)))
        totals = clusters[sample].sum(axis=1)
        comparisons[category] = 100 * totals[:, 1:] / totals[:, :1]
    comparisons["macro"] = np.mean(list(comparisons.values()), axis=0)
    return {
        category: dict(
            zip(("vs_base", "vs_base_2b"), np.percentile(deltas, [2.5, 97.5], axis=0).T.round(2).tolist())
        )
        for category, deltas in comparisons.items()
    }


def group_deltas(rows, hits):
    groups = defaultdict(lambda: [0, 0, 0])
    for i, row in enumerate(rows):
        group = groups[normalize(row["question"][0][0]["content"])]
        group[0] += 1
        group[1] += hits["lora"][i] - hits["base"][i]
        group[2] += hits["lora"][i] - hits["base_2b"][i]
    return groups


def score(folder, categories, models):
    check = official_checker()
    calls = training_calls()
    report = {"overlap": held_out_check(), "bfcl_version": VERSION, "results": {}}
    report["local_explicit_fields"] = {
        model: local_fields(folder / model)
        for model in models
        if (folder / model / "local_tools_predictions.jsonl").exists()
    }
    paired = {}
    no_call = {}
    for category in categories:
        rows = load_cases(category)
        repeated = repeated_calls(rows, calls, check)
        if category in BFCL:
            report["overlap"][category]["repeated_call_ids"] = repeated
        hashes = set()
        budgets = set()
        metrics = {}
        hits = {}
        for model in models:
            path = folder / model / f"{category}.json"
            run = json.loads(path.read_text())
            config = run["config"]
            hashes.add(config["prompts_sha256"])
            budgets.add(config["max_new_tokens"])
            if (
                len(budgets) != 1
                or config["enable_thinking"]
                or config["do_sample"]
                or config["model_id"] != ("Qwen/Qwen3.5-2B" if model == "base_2b" else "Qwen/Qwen3.5-0.8B")
                or ("adapter_sha256" in config) != (model == "lora")
            ):
                raise ValueError(f"Unexpected decoding or model configuration in {path}")
            if config["bfcl_sha256"] != SHA256 or config["category"] != category or len(hashes) != 1:
                raise ValueError(f"Incompatible inputs in {path}")
            if [r["id"] for r in rows] != [p["id"] for p in run["outputs"]]:
                raise ValueError(f"Missing, repeated or reordered IDs in {path}")
            scored = [score_row(r, p, category, check) for r, p in zip(rows, run["outputs"], strict=True)]
            hits[model] = [int(r["success"]) for r in scored]
            if category == "irrelevance":
                no_call[model] = [int(r["success"] or r["capped_text"]) for r in scored]
            path.with_suffix(".scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
            metrics[model] = summarize(scored, category)
            if repeated:
                metrics[model]["without_repeated_calls"] = summarize(
                    [r for r in scored if r["id"] not in repeated], category
                )
        report["results"][category] = metrics
        if category in BFCL and set(models) == set(MODELS):
            paired[category] = group_deltas(rows, hits)
            if category == "irrelevance":
                no_call_groups = group_deltas(rows, no_call)
        print(category, json.dumps(metrics), flush=True)
    if set(paired) == set(BFCL):
        report["bfcl_lora_delta_ci95_pp"] = paired_intervals(paired)
        report["including_capped_text_delta_ci95_pp"] = paired_intervals(
            dict(paired, irrelevance=no_call_groups)
        )["macro"]
    if set(BFCL) <= set(categories):
        report["including_capped_text_macro_pct"] = {
            model: round(
                100
                * sum(
                    (sum(no_call[model]) if c == "irrelevance" else report["results"][c][model]["hits"])
                    / BFCL[c]
                    for c in BFCL
                )
                / len(BFCL),
                2,
            )
            for model in models
        }
        report["bfcl_macro_pct"] = {
            model: round(
                100 * sum(report["results"][c][model]["hits"] / BFCL[c] for c in BFCL) / len(BFCL), 2
            )
            for model in models
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    report = score(args.output_dir, args.categories, args.models)
    if tuple(args.categories) == CATEGORIES and tuple(args.models) == MODELS:
        (args.output_dir / "external_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
