"""Read-only checks on the saved transfer run. Run with the project .venv."""

import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts import overnight_score as score  # noqa: E402

RUN = ROOT / "runs/overnight_benchmarks_v1"
FINAL = re.compile(r"####[ \t]*\$?[ \t]*(-?\d[\d,]*(?:\.\d+)?)\s*\Z")
XML = re.compile(r"</?(?:tool_call|function|parameter)\b", re.I)


def keyed(path):
    rows = score.load_jsonl(path)
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def dataset(key):
    return keyed(RUN / "datasets" / (key + ".jsonl"))


def predictions(rows, key, model, thinking=0):
    data = keyed(RUN / "predictions" / f"{key}__{model}__think_{thinking}.jsonl")
    assert rows.keys() == data.keys()
    return [data[i] for i in rows]


def training():
    out = {}
    for split in ("train", "val"):
        rows = keyed(ROOT / f"data/v2/fncall/{split}.jsonl")
        counts = Counter()
        for row in rows.values():
            msg = row["messages"]
            assert msg[-1]["role"] == "assistant"
            history = (
                "immediately_after_tool"
                if msg[-2]["role"] == "tool"
                else "earlier_tool"
                if any(m["role"] == "tool" for m in msg)
                else "no_tool_history"
            )
            target = "call" if msg[-1].get("tool_calls") else "text"
            counts[f"{history}_to_{target}"] += 1
        out[split] = dict(
            n=len(rows),
            targets=counts,
            actions=Counter(r["expected_action"] for r in rows.values()),
            domains=Counter(r["domain"] for r in rows.values()),
        )
    with (ROOT / "data/v2/summarize/train_v21.jsonl").open() as file:
        summary = Counter()
        for row in map(json.loads, file):
            summary[row["domain"]] += 1
            if (
                row["messages"][-1]["content"]
                .strip()
                .upper()
                .startswith("AN ORDINANCE")
            ):
                summary[row["domain"] + "_ordinance"] += 1
        out["summary_train"] = summary
    return out


def math_row(p, gold):
    text = p["final_text"].strip()
    trace = p.get("trace") or [p]
    capped = bool(trace[-1]["hit_token_cap"])
    xml = bool(XML.search(text))
    legacy = score.numbers_equal(score.extract_math_number(text), gold)
    marker = FINAL.fullmatch(text.split("\n")[-1].strip()) if text else None
    explicit = bool(marker) and not xml and not capped
    results = [
        (t, json.loads(result))
        for t, turn in enumerate(trace)
        for result in turn.get("tool_results", [])
    ]
    good = [t for t, r in results if score.numbers_equal(r.get("result"), gold)]
    exprs = [
        c["arguments"].get("expression")
        for turn in trace
        for c in turn.get("calls", [])
    ]
    return dict(
        legacy=legacy,
        capped_final=capped,
        any_cap=any(t["hit_token_cap"] for t in trace),
        final_xml=xml,
        legacy_xml_hit=legacy and xml,
        ends_with_call=text.endswith("</tool_call>"),
        legacy_ends_with_call=legacy and text.endswith("</tool_call>"),
        clean_legacy_hit=legacy and not xml and not capped,
        explicit=explicit,
        strict_hit=explicit and score.numbers_equal(marker[1], gold),
        forced_fifth=len(trace) == 5,
        any_result_matches=bool(good),
        first_turn_matches=0 in good,
        legacy_miss_result_matches=not legacy and bool(good),
        legacy_miss_match_then_more_calls=not legacy
        and bool(good)
        and any(t > min(good) for t, _ in results),
        any_error=any("error" in r for _, r in results),
        repeated_expr=len(exprs) > len(set(exprs)),
    )


def math_audit():
    out = {}
    baseline = json.loads((RUN / "all_scores.json").read_text())["other"]
    for key, models in [
        (
            "gsm8k_300",
            [
                "base_08b_notool",
                "base_08b_tool",
                "fncall_tool",
                "base_2b_notool",
                "base_2b_tool",
            ],
        ),
        (
            "mgsm_te_250",
            [
                "base_08b_direct",
                "pipe_trans_base08b",
                "pipe_trans_fncall_tool",
                "base_2b_direct",
            ],
        ),
    ]:
        rows = dataset(key)
        for model in models:
            preds = predictions(rows, key, model)
            measures = [
                math_row(p, r["gold_number"])
                for p, r in zip(preds, rows.values(), strict=True)
            ]
            counts = {k: sum(x[k] for x in measures) for k in measures[0]}
            assert counts["legacy"] == baseline[f"{key}__{model}__think_0"]["hits"]
            out[f"{key}__{model}"] = dict(n=len(rows), **counts)
            if model == "pipe_trans_base08b":
                flags = {}
                discrepancies = Counter()
                translations = predictions(rows, key, "step1_translate_en")
                for r, p, m in zip(rows.values(), translations, measures, strict=True):
                    src = Counter(score.extract_numbers(r["question"]))
                    dst = Counter(score.extract_numbers(p["final_text"]))
                    mismatch = src != dst
                    discrepancies[
                        f"missing={bool(src - dst)},extra={bool(dst - src)}"
                    ] += 1
                    group = f"digit_mismatch={mismatch},cap={m['capped_final']}"
                    flags.setdefault(group, Counter()).update(
                        n=1, hits=m["legacy"], strict=m["strict_hit"]
                    )
                out["mgsm_groups"] = flags
                out["mgsm_digit_differences"] = discrepancies
    return out


def dispatch():
    out = {}
    for key in ["when2call_gen_300", "bfcl_live_multiple"]:
        rows = dataset(key)
        counts = Counter()
        comparison = (
            [("fncall", 0), ("fncall", 1)]
            if key.startswith("when")
            else [("fncall", 0), ("base_08b", 0)]
        )
        paired = [
            dict(zip(rows, predictions(rows, key, model, mode), strict=True))
            for model, mode in comparison
        ]
        for i, r in rows.items():
            if key.startswith("when") and r["correct_answer"] != "request_for_info":
                continue
            states = []
            for preds in paired:
                p = preds[i]
                state, calls = score.parse_native_qwen_calls(
                    p["final_text"], r["tools"]
                )
                if p["hit_token_cap"] or not p["thought_closed"]:
                    state = "capped"
                if key.startswith("bfcl") and state == "call":
                    expected = Counter(next(iter(c)) for c in r["ground_truth"])
                    state = (
                        "names_ok"
                        if expected == Counter(next(iter(c)) for c in calls)
                        else "names_wrong"
                    )
                states.append(state)
            counts[" -> ".join(states)] += 1
        out[key] = counts
    return out


def difference(a, b):
    return dict(
        delta=round(float(np.mean(a) - np.mean(b)), 3),
        ci95=score.paired_bootstrap_ci(a, b),
    )


def text_audit():
    out = {}
    for key, prefix, models in [
        ("billsum_200", "", ["summarize", "base_08b"]),
        ("cochrane_200", "lay_", ["pipe_sum_rew", "rewrite_only", "base_08b_direct"]),
    ]:
        rows = dataset(key)
        results = {}
        scores = []
        for model in models:
            preds = predictions(rows, prefix + key, model)
            values = [
                score.ROUGE.score(r["reference"], p["final_text"])["rougeL"].fmeasure
                * 100
                for r, p in zip(rows.values(), preds, strict=True)
            ]
            scores.append(values)
            results[model] = dict(
                rougeL=round(float(np.mean(values)), 2),
                ordinance=sum(
                    p["final_text"].strip().upper().startswith("AN ORDINANCE")
                    for p in preds
                ),
                capped=sum(p["hit_token_cap"] for p in preds),
                loops=sum(score.has_5gram_loop(p["final_text"]) for p in preds),
            )
        results["first_minus_second"] = difference(*scores[:2])
        out[key] = results
    for key in [
        "crosssum_en_hi_250",
        "crosssum_en_te_212",
        "wmt24pp_en_hi_400",
        "wmt24pp_en_te_400",
    ]:
        rows = dataset(key)
        cross = key.startswith("cross")
        results = {}
        models = (
            ["pipe_sum_trans", "base_2b_direct"] if cross else ["translate", "base_2b"]
        )
        outputs = [
            [p["final_text"] for p in predictions(rows, key, model)] for model in models
        ]
        if cross:
            results["english_step_caps"] = sum(
                p["hit_token_cap"] for p in predictions(rows, key, "step1_summarize_en")
            )
        for group in [
            "all",
            *sorted({r["domain"] for r in rows.values() if "domain" in r}),
        ]:
            idx = [
                i
                for i, r in enumerate(rows.values())
                if group == "all" or r["domain"] == group
            ]
            refs = [r["reference"] for r in rows.values()]
            stats = [
                np.asarray(
                    score._CHRF._extract_corpus_statistics(
                        [h[i] for i in idx], [[refs[i] for i in idx]]
                    )
                )
                for h in outputs
            ]

            def corpus(stat):
                return score._CHRF._compute_score_from_stats(stat.tolist()).score

            values = [corpus(a.sum(axis=0)) for a in stats]
            for x, h in zip(values, outputs, strict=True):
                direct = score._CHRF.corpus_score(
                    [h[i] for i in idx], [[refs[i] for i in idx]]
                ).score
                assert abs(x - direct) < 1e-8
            rng = np.random.default_rng(42)
            ds = [
                corpus(stats[0][s].sum(axis=0)) - corpus(stats[1][s].sum(axis=0))
                for s in rng.integers(len(idx), size=(5000, len(idx)))
            ]
            results[group] = dict(
                n=len(idx),
                **dict(zip(models, np.round(values, 2))),
                delta=round(values[0] - values[1], 2),
                ci95=np.round(np.percentile(ds, [2.5, 97.5]), 4).tolist(),
            )
        out[key] = results
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                training=training(),
                math=math_audit(),
                dispatch=dispatch(),
                text=text_audit(),
            ),
            indent=2,
        )
    )
