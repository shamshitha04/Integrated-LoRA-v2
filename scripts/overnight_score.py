"""Score all overnight vLLM benchmark predictions and compute paired 95% bootstrap CIs."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import compute_corpus_gleu, compute_sari_sentence  # noqa: E402
from scripts.score_fncall_external import parse as parse_native_qwen_calls  # noqa: E402

BASE_DIR = ROOT / "runs/overnight_benchmarks_v1"
DS_DIR = BASE_DIR / "datasets"
PRED_DIR = BASE_DIR / "predictions"

ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_CHRF = sacrebleu.metrics.CHRF(word_order=2)
_SPBLEU = sacrebleu.metrics.BLEU(tokenize="flores200")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def has_5gram_loop(text: str, min_repeats: int = 3) -> bool:
    toks = text.lower().split()
    if len(toks) < 5:
        return False
    counts = Counter(tuple(toks[i : i + 5]) for i in range(len(toks) - 4))
    return any(v >= min_repeats for v in counts.values())


def script_ok(text: str, target_lang: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    t = target_lang.upper()
    if t == "HI":
        good = sum(1 for ch in letters if "\u0900" <= ch <= "\u097F")
    elif t == "TE":
        good = sum(1 for ch in letters if "\u0C00" <= ch <= "\u0C7F")
    elif t == "EN":
        good = sum(1 for ch in letters if ("a" <= ch.lower() <= "z"))
    else:
        return True
    return (good / len(letters)) >= 0.80


_DIGIT_MAP = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")


def extract_numbers(text: str) -> list[str]:
    norm = str(text).translate(_DIGIT_MAP)
    return re.findall(r"\d+(?:\.\d+)?", norm)


def digit_fidelity(sources: list[str], preds: list[str]) -> float | None:
    checked = 0
    matched = 0
    for s, p in zip(sources, preds, strict=True):
        sn = extract_numbers(s)
        if not sn:
            continue
        checked += 1
        if Counter(sn) == Counter(extract_numbers(p)):
            matched += 1
    if checked == 0:
        return None
    return round(100.0 * matched / checked, 2)


def fk_grade(text: str) -> float:
    """Approximate Flesch-Kincaid Grade Level for English text."""
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return 0.0
    syl = 0
    for w in words:
        w = w.lower()
        groups = re.findall(r"[aeiouy]+", w)
        c = max(1, len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0))
        syl += c
    return round(0.39 * (len(words) / len(sents)) + 11.8 * (syl / len(words)) - 15.59, 2)


def extract_math_number(text: str) -> str | None:
    """Extract final numeric answer from GSM8K/MGSM prediction."""
    if not text:
        return None
    norm = text.translate(_DIGIT_MAP)
    # 1. Explicit #### <num>
    m_hash = re.findall(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", norm)
    if m_hash:
        return m_hash[-1].replace(",", "")
    # 2. \boxed{...}
    m_box = re.findall(r"\\boxed\{\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}", norm)
    if m_box:
        return m_box[-1].replace(",", "")
    # 3. 'final answer is ...' or 'Answer: ...'
    m_ans = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", norm, re.I)
    if m_ans:
        return m_ans[-1].replace(",", "")
    # 4. Last number in text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", norm)
    if nums:
        return nums[-1].replace(",", "")
    return None


def numbers_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred.replace(",", "")) - float(gold.replace(",", ""))) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def extract_mcq_choice(text: str, valid_labels: list[str]) -> str | None:
    if not text:
        return None
    upper = text.strip()
    m = re.findall(r"(?:Answer|Final Answer|Option)\s*[:\-]\s*\(?([A-E1-5])\)?", upper, re.I)
    if m and m[-1].upper() in valid_labels:
        return m[-1].upper()
    # Last line standalone letter
    lines = [ln.strip() for ln in upper.splitlines() if ln.strip()]
    if lines:
        m2 = re.match(r"^\(?([A-E1-5])\)?(?:[\.\)\s:]|$)", lines[-1], re.I)
        if m2 and m2.group(1).upper() in valid_labels:
            return m2.group(1).upper()
    # First standalone valid letter in short response
    m3 = re.findall(r"\b([A-E1-5])\b", upper)
    for tok in reversed(m3):
        if tok.upper() in valid_labels:
            return tok.upper()
    return None


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) != len(arr_b) or len(arr_a) == 0:
        return [0.0, 0.0]
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def common_stats(preds: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(preds)
    if n == 0:
        return {"n": 0}
    texts = [p.get("final_text", "") for p in preds]
    closed = sum(1 for p in preds if p.get("thought_closed", p.get("thought_closed_all", True)))
    caps = sum(1 for p in preds if p.get("hit_token_cap", False))
    loops = sum(1 for t in texts if has_5gram_loop(t))
    empty = sum(1 for t in texts if not t.strip())
    th_chars = [int(p.get("thinking_chars", p.get("total_thinking_chars", 0))) for p in preds]
    comp_toks = [int(p.get("completion_tokens", p.get("total_completion_tokens", 0))) for p in preds]
    return {
        "n": n,
        "thought_closed_pct": round(100.0 * closed / n, 2),
        "hit_cap_pct": round(100.0 * caps / n, 2),
        "dup5_pct": round(100.0 * loops / n, 2),
        "empty_pct": round(100.0 * empty / n, 2),
        "mean_thinking_chars": round(sum(th_chars) / n, 1),
        "mean_completion_tokens": round(sum(comp_toks) / n, 1),
    }


def score_math(ds_path: Path, pred_path: Path) -> tuple[dict[str, Any], list[float]]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    hits: list[float] = []
    tool_used = 0
    total_calls = 0
    valid_calls = 0
    for p in preds:
        gold = rows[p["id"]]["gold_number"]
        got = extract_math_number(p.get("final_text", ""))
        hits.append(100.0 if numbers_equal(got, gold) else 0.0)
        tc = int(p.get("total_tool_calls", 0))
        if tc > 0:
            tool_used += 1
        total_calls += tc
        valid_calls += int(p.get("valid_tool_calls", 0))
    res = common_stats(preds)
    res["em_pct"] = round(sum(hits) / max(len(hits), 1), 2)
    res["hits"] = int(sum(1 for h in hits if h > 0))
    if total_calls > 0 or "tool" in pred_path.stem:
        res["tool_used_pct"] = round(100.0 * tool_used / max(len(preds), 1), 2)
        res["total_tool_calls"] = total_calls
        res["valid_tool_call_pct"] = round(100.0 * valid_calls / max(total_calls, 1), 2) if total_calls else 0.0
    return res, hits


def score_mcq(ds_path: Path, pred_path: Path) -> tuple[dict[str, Any], list[float]]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    hits: list[float] = []
    unparsed = 0
    for p in preds:
        r = rows[p["id"]]
        got = extract_mcq_choice(p.get("final_text", ""), r["choices_labels"])
        if got is None:
            unparsed += 1
        hits.append(100.0 if got == r["answer_key"] else 0.0)
    res = common_stats(preds)
    res["acc_pct"] = round(sum(hits) / max(len(hits), 1), 2)
    res["hits"] = int(sum(1 for h in hits if h > 0))
    res["unparsed_pct"] = round(100.0 * unparsed / max(len(preds), 1), 2)
    return res, hits


def score_summarize(ds_path: Path, pred_path: Path) -> tuple[dict[str, Any], list[float]]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    r1, r2, rl, fks, lens, src_lens = [], [], [], [], [], []
    halluc_years = 0
    for p in preds:
        r = rows[p["id"]]
        txt = p.get("final_text", "")
        ref = r["reference"]
        sc = ROUGE.score(ref, txt)
        r1.append(sc["rouge1"].fmeasure * 100.0)
        r2.append(sc["rouge2"].fmeasure * 100.0)
        rl.append(sc["rougeL"].fmeasure * 100.0)
        fks.append(fk_grade(txt))
        lens.append(len(txt.split()))
        src_lens.append(max(1, len(r["source"].split())))
        src_yrs = set(re.findall(r"\b(?:19|20)\d{2}\b", r["source"]))
        pred_yrs = set(re.findall(r"\b(?:19|20)\d{2}\b", txt))
        if pred_yrs - src_yrs:
            halluc_years += 1
    res = common_stats(preds)
    res.update(
        {
            "rouge1": round(float(np.mean(r1)), 2),
            "rouge2": round(float(np.mean(r2)), 2),
            "rougeL": round(float(np.mean(rl)), 2),
            "fk_grade": round(float(np.mean(fks)), 2),
            "mean_words": round(float(np.mean(lens)), 1),
            "compression_ratio": round(float(np.mean([l / s for l, s in zip(lens, src_lens)])), 3),
            "halluc_year_pct": round(100.0 * halluc_years / max(len(preds), 1), 2),
        }
    )
    # Also compute SARI if Cochrane (source + single ref)
    if "cochrane" in ds_path.stem:
        saris = [compute_sari_sentence(rows[p["id"]]["source"], p.get("final_text", ""), [rows[p["id"]]["reference"]]) for p in preds]
        res["sari"] = round(float(np.mean(saris)), 2)
    return res, rl


def score_rewrite(ds_path: Path, pred_path: Path) -> tuple[dict[str, Any], list[float]]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    saris, rls, copies, fks = [], [], [], []
    sources, hyps, refs_list = [], [], []
    for p in preds:
        r = rows[p["id"]]
        src = r["source"]
        txt = p.get("final_text", "")
        refs = r["references"]
        sources.append(src)
        hyps.append(txt)
        refs_list.append(refs)
        saris.append(compute_sari_sentence(src, txt, refs))
        best_rl = max(ROUGE.score(ref, txt)["rougeL"].fmeasure * 100.0 for ref in refs)
        rls.append(best_rl)
        copies.append(1.0 if txt.strip().lower() == src.strip().lower() else 0.0)
        fks.append(fk_grade(txt))
    res = common_stats(preds)
    res.update(
        {
            "sari": round(float(np.mean(saris)), 2),
            "rougeL_best": round(float(np.mean(rls)), 2),
            "exact_copy_pct": round(100.0 * float(np.mean(copies)), 2),
            "fk_grade": round(float(np.mean(fks)), 2),
        }
    )
    if "jfleg" in ds_path.stem:
        res["gleu"] = round(float(compute_corpus_gleu(sources, hyps, refs_list)), 2)
    return res, saris


def score_translate(ds_path: Path, pred_path: Path, tgt_lang: str | None = None) -> tuple[dict[str, Any], list[float]]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    hyps = [p.get("final_text", "") for p in preds]
    refs = [rows[p["id"]]["reference"] for p in preds]
    srcs = [rows[p["id"]]["source"] for p in preds]

    sent_chrf = [_CHRF.sentence_score(h, [r]).score for h, r in zip(hyps, refs, strict=True)]
    corpus_chrf = _CHRF.corpus_score(hyps, [refs]).score
    corpus_spbleu = _SPBLEU.corpus_score(hyps, [refs]).score

    res = common_stats(preds)
    res.update(
        {
            "chrf_pp": round(float(corpus_chrf), 2),
            "spbleu": round(float(corpus_spbleu), 2),
            "digit_fidelity_pct": digit_fidelity(srcs, hyps),
            "copy_pct": round(100.0 * sum(1 for s, h in zip(srcs, hyps) if s.strip() == h.strip()) / max(len(preds), 1), 2),
        }
    )
    if tgt_lang:
        res["script_ok_pct"] = round(100.0 * sum(1 for h in hyps if script_ok(h, tgt_lang)) / max(len(preds), 1), 2)
    else:
        # Per-direction breakdown (FLORES+ 6-dir)
        by_dir: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(preds):
            d = rows[p["id"]].get("direction", "all")
            by_dir[d].append(i)
        per_dir = {}
        ok_all = 0
        for d, idxs in sorted(by_dir.items()):
            tl = rows[preds[idxs[0]]["id"]]["tgt_lang"]
            dh = [hyps[i] for i in idxs]
            dr = [refs[i] for i in idxs]
            ds = [srcs[i] for i in idxs]
            ok_d = sum(1 for h in dh if script_ok(h, tl))
            ok_all += ok_d
            per_dir[d] = {
                "n": len(idxs),
                "chrf_pp": round(float(_CHRF.corpus_score(dh, [dr]).score), 2),
                "spbleu": round(float(_SPBLEU.corpus_score(dh, [dr]).score), 2),
                "script_ok_pct": round(100.0 * ok_d / len(idxs), 2),
                "digit_fidelity_pct": digit_fidelity(ds, dh),
            }
        res["macro_chrf_pp"] = round(float(np.mean([v["chrf_pp"] for v in per_dir.values()])), 2)
        res["macro_spbleu"] = round(float(np.mean([v["spbleu"] for v in per_dir.values()])), 2)
        res["script_ok_pct"] = round(100.0 * ok_all / max(len(preds), 1), 2)
        res["by_direction"] = per_dir

    # Per-domain breakdown if WMT24++
    if any("domain" in rows[p["id"]] for p in preds):
        by_dom: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(preds):
            by_dom[rows[p["id"]].get("domain", "unknown")].append(i)
        res["by_domain"] = {
            dom: round(float(_CHRF.corpus_score([hyps[i] for i in idxs], [[refs[i] for i in idxs]]).score), 2)
            for dom, idxs in sorted(by_dom.items())
        }
    return res, sent_chrf


def score_when2call_gen(ds_path: Path, pred_path: Path) -> dict[str, Any]:
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    by_label: dict[str, list[bool]] = defaultdict(list)
    by_src: dict[str, list[bool]] = defaultdict(list)
    for p in preds:
        r = rows[p["id"]]
        state, calls = parse_native_qwen_calls(p.get("final_text", ""), r["tools"])
        if p.get("hit_token_cap") or not p.get("thought_closed", True):
            state = "capped"
        names = [next(iter(c)) for c in calls]
        lb = r["correct_answer"]
        target = json.loads(r["answers"]["tool_call"])["name"]
        ok = (state == "call" and names == [target]) if lb == "tool_call" else (state == "text")
        by_label[lb].append(ok)
        by_src[r["source_id"]].append(ok)
    res = common_stats(preds)
    res["by_label"] = {
        lb: {"n": len(v), "hits": sum(v), "pct": round(100.0 * sum(v) / len(v), 2)}
        for lb, v in sorted(by_label.items())
    }
    res["all_three_pct"] = round(100.0 * sum(1 for v in by_src.values() if all(v)) / max(len(by_src), 1), 2)
    res["all_three_hits"] = sum(1 for v in by_src.values() if all(v))
    return res


def score_noisy_bt(ds_path: Path, pred_path: Path) -> dict[str, Any]:
    """Score back-translated JFLEG (HI/TE -> EN) against the 4 human-corrected clean JFLEG references."""
    rows = {r["id"]: r for r in load_jsonl(ds_path)}
    preds = load_jsonl(pred_path)
    hyps = [p.get("final_text", "") for p in preds]
    sources = [rows[p["id"]]["source"] for p in preds]
    refs_list = [rows[p["id"]]["references"] for p in preds]
    # Multi-ref chrF++
    ref_cols = [[refs[i] if i < len(refs) else refs[0] for refs in refs_list] for i in range(4)]
    chrf = _CHRF.corpus_score(hyps, ref_cols).score
    gleu = compute_corpus_gleu(sources, hyps, refs_list)
    res = common_stats(preds)
    res.update({"bt_chrf_pp": round(float(chrf), 2), "bt_gleu": round(float(gleu), 2)})
    return res


def main() -> None:
    # 1. Invoke BFCL checker in isolated CPU bfcl-env
    bfcl_py = ROOT / ".hf_cache/bfcl-env/bin/python"
    subprocess.run([str(bfcl_py), str(ROOT / "scripts/overnight_score_bfcl.py")], check=True)
    bfcl_scores = json.loads((BASE_DIR / "bfcl_scores.json").read_text(encoding="utf-8"))

    summary: dict[str, Any] = {"bfcl": bfcl_scores, "other": {}, "paired_cis": {}}
    per_item: dict[str, list[float]] = {}

    for pred_path in sorted(PRED_DIR.glob("*.jsonl")):
        stem = pred_path.stem
        if stem.startswith("bfcl_") or stem.startswith("prep_") or "__step" in stem:
            continue

        if stem.startswith("when2call_gen_300__"):
            summary["other"][stem] = score_when2call_gen(DS_DIR / "when2call_gen_300.jsonl", pred_path)
        elif stem.startswith("gsm8k_300"):
            res, arr = score_math(DS_DIR / "gsm8k_300.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("mgsm_te_250"):
            res, arr = score_math(DS_DIR / "mgsm_te_250.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("arc_challenge_300"):
            res, arr = score_mcq(DS_DIR / "arc_challenge_300.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("mmlu_300"):
            res, arr = score_mcq(DS_DIR / "mmlu_300.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif any(stem.startswith(p) for p in ("samsum_300", "xsum_300", "cnndm_300", "billsum_200")):
            ds_key = stem.split("__")[0].replace("_150", "")
            res, arr = score_summarize(DS_DIR / f"{ds_key}.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("lay_"):
            ds_key = stem.split("__")[0].replace("lay_", "")
            res, arr = score_summarize(DS_DIR / f"{ds_key}.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif any(stem.startswith(p) for p in ("turkcorpus_359", "asset_359", "jfleg_300")):
            ds_key = stem.split("__")[0].replace("_200", "").replace("_150", "")
            res, arr = score_rewrite(DS_DIR / f"{ds_key}.jsonl", pred_path)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("wmt24pp_en_hi_400"):
            res, arr = score_translate(DS_DIR / "wmt24pp_en_hi_400.jsonl", pred_path, tgt_lang="HI")
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("wmt24pp_en_te_400"):
            res, arr = score_translate(DS_DIR / "wmt24pp_en_te_400.jsonl", pred_path, tgt_lang="TE")
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("flores_6dir_180"):
            res, arr = score_translate(DS_DIR / "flores_6dir_180.jsonl", pred_path, tgt_lang=None)
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("crosssum_en_hi_250"):
            res, arr = score_translate(DS_DIR / "crosssum_en_hi_250.jsonl", pred_path, tgt_lang="HI")
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("crosssum_en_te_212"):
            res, arr = score_translate(DS_DIR / "crosssum_en_te_212.jsonl", pred_path, tgt_lang="TE")
            summary["other"][stem] = res
            per_item[stem] = arr
        elif stem.startswith("noisy_jfleg_250__bt_"):
            summary["other"][stem] = score_noisy_bt(DS_DIR / "jfleg_300.jsonl", pred_path)
        elif stem.startswith("noisy_jfleg_250__") and ("_HI__" in stem or "_TE__" in stem):
            # Score direct/pipe HI/TE translation against oracle clean translation + script/digit checks
            tgt = "HI" if "_HI__" in stem else "TE"
            oracle_path = PRED_DIR / f"noisy_jfleg_250__oracle_clean_trans_{tgt}__think_0.jsonl"
            if oracle_path.exists() and "oracle" not in stem:
                preds = load_jsonl(pred_path)
                orac = {x["id"]: x["final_text"] for x in load_jsonl(oracle_path)}
                hyps = [p["final_text"] for p in preds]
                refs = [orac[p["id"]] for p in preds]
                res = common_stats(preds)
                res["chrf_vs_oracle_clean"] = round(float(_CHRF.corpus_score(hyps, [refs]).score), 2)
                res["script_ok_pct"] = round(100.0 * sum(1 for h in hyps if script_ok(h, tgt)) / max(len(preds), 1), 2)
                summary["other"][stem] = res

    # Key paired bootstrap 95% CIs
    ci_pairs = [
        ("gsm8k_fncall_tool_vs_base08b_notool_t0", "gsm8k_300__fncall_tool__think_0", "gsm8k_300__base_08b_notool__think_0"),
        ("gsm8k_fncall_tool_vs_base08b_tool_t0", "gsm8k_300__fncall_tool__think_0", "gsm8k_300__base_08b_tool__think_0"),
        ("gsm8k_fncall_tool_vs_base08b_tool_t1", "gsm8k_300__fncall_tool__think_1", "gsm8k_300__base_08b_tool__think_1"),
        ("mgsm_te_pipe_trans_fncall_vs_base08b_t0", "mgsm_te_250__pipe_trans_fncall_tool__think_0", "mgsm_te_250__base_08b_direct__think_0"),
        ("mgsm_te_pipe_trans_fncall_vs_base08b_t1", "mgsm_te_250__pipe_trans_fncall_tool__think_1", "mgsm_te_250__base_08b_direct__think_1"),
        ("mgsm_te_pipe_trans_fncall_vs_base2b_t0", "mgsm_te_250__pipe_trans_fncall_tool__think_0", "mgsm_te_250__base_2b_direct__think_0"),
        ("crosssum_hi_pipe_vs_base08b", "crosssum_en_hi_250__pipe_sum_trans__think_0", "crosssum_en_hi_250__base_08b_direct__think_0"),
        ("crosssum_hi_pipe_vs_base2b", "crosssum_en_hi_250__pipe_sum_trans__think_0", "crosssum_en_hi_250__base_2b_direct__think_0"),
        ("crosssum_te_pipe_vs_base08b", "crosssum_en_te_212__pipe_sum_trans__think_0", "crosssum_en_te_212__base_08b_direct__think_0"),
        ("crosssum_te_pipe_vs_base2b", "crosssum_en_te_212__pipe_sum_trans__think_0", "crosssum_en_te_212__base_2b_direct__think_0"),
        ("samsum_summarize_vs_base08b", "samsum_300__summarize__think_0", "samsum_300__base_08b__think_0"),
        ("samsum_summarize_vs_base2b", "samsum_300__summarize__think_0", "samsum_300__base_2b__think_0"),
        ("turk_rewrite_vs_base08b", "turkcorpus_359__rewrite__think_0", "turkcorpus_359__base_08b__think_0"),
        ("turk_rewrite_vs_base2b", "turkcorpus_359__rewrite__think_0", "turkcorpus_359__base_2b__think_0"),
        ("wmt24_hi_translate_vs_base08b", "wmt24pp_en_hi_400__translate__think_0", "wmt24pp_en_hi_400__base_08b__think_0"),
        ("wmt24_te_translate_vs_base08b", "wmt24pp_en_te_400__translate__think_0", "wmt24pp_en_te_400__base_08b__think_0"),
        ("wmt24_te_translate_vs_base2b", "wmt24pp_en_te_400__translate__think_0", "wmt24pp_en_te_400__base_2b__think_0"),
    ]
    for label, ka, kb in ci_pairs:
        if ka in per_item and kb in per_item and len(per_item[ka]) == len(per_item[kb]):
            delta = round(float(np.mean(per_item[ka]) - np.mean(per_item[kb])), 3)
            summary["paired_cis"][label] = {
                "a": ka,
                "b": kb,
                "delta": delta,
                "ci95": paired_bootstrap_ci(per_item[ka], per_item[kb]),
            }

    out_path = BASE_DIR / "all_scores.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote complete scores to {out_path} ({len(summary['bfcl'])} BFCL runs, {len(summary['other'])} other runs)")


if __name__ == "__main__":
    main()
