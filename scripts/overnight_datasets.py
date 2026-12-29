"""Prepare deterministic, contamination-checked frozen benchmark slices for overnight vLLM evaluation."""

from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs/overnight_benchmarks_v1/datasets"
BFCL_WHEEL = ROOT / ".hf_cache/bfcl/bfcl_eval-2026.3.23-py3-none-any.whl"
SEED = 42


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).casefold()).strip()


def _seeded_sample(rows: list[Any], n: int, seed: int = SEED) -> list[Any]:
    if len(rows) <= n:
        return list(rows)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _load_fncall_known_prompts() -> set[str]:
    known: set[str] = set()
    for split in ("train", "val"):
        p = ROOT / f"data/v2/fncall/{split}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for m in row.get("messages", []):
                    if m.get("role") == "user" and m.get("content"):
                        known.add(_norm(m["content"]))
    return known


def _bfcl_tool_schema(node: dict[str, Any]) -> dict[str, Any]:
    out = dict(node)
    if "type" in out:
        out["type"] = {"dict": "object", "float": "number", "tuple": "array"}.get(
            node["type"], node["type"]
        )
        if out["type"] == "any":
            del out["type"]
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {k: _bfcl_tool_schema(v) for k, v in node["properties"].items()}
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _bfcl_tool_schema(node["items"])
    return out


def _read_bfcl_category(category: str) -> list[dict[str, Any]]:
    with zipfile.ZipFile(BFCL_WHEEL) as zf:
        raw = [json.loads(x) for x in zf.read(f"bfcl_eval/data/BFCL_v4_{category}.json").splitlines()]
        ans_name = f"bfcl_eval/data/possible_answer/BFCL_v4_{category}.json"
        if ans_name in zf.namelist():
            gold = {r["id"]: r["ground_truth"] for r in map(json.loads, zf.read(ans_name).splitlines())}
            for r in raw:
                r["ground_truth"] = gold[r["id"]]
    return raw


def prepare_all() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"seed": SEED, "datasets": {}}

    # ------------------------------------------------------------------
    # 1. BFCL Extended + Thinking Slice (with train/val overlap flag)
    # ------------------------------------------------------------------
    known_fc = _load_fncall_known_prompts()
    bfcl_specs = {
        "simple_java": ("JAVA", 100),
        "simple_javascript": ("JAVASCRIPT", 50),
        "live_simple": ("PYTHON", 258),
        "live_multiple": ("PYTHON", 300),
        "live_parallel": ("PYTHON", 16),
        "live_parallel_multiple": ("PYTHON", 24),
        "live_irrelevance": ("PYTHON", 300),
        "live_relevance": ("PYTHON", 16),
    }
    for cat, (lang, cap) in bfcl_specs.items():
        raw = _read_bfcl_category(cat)
        sampled = _seeded_sample(raw, cap, seed=SEED)
        rows = []
        overlap_n = 0
        for r in sampled:
            q_text = r["question"][0][0]["content"]
            in_train = _norm(q_text) in known_fc
            if in_train:
                overlap_n += 1
            tools = [
                {"type": "function", "function": dict(fn, parameters=_bfcl_tool_schema(fn["parameters"]))}
                for fn in r["function"]
            ]
            rows.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "language": lang,
                    "messages": r["question"][0],
                    "tools": tools,
                    "function": r["function"],
                    "ground_truth": r.get("ground_truth"),
                    "in_fncall_train_val": in_train,
                }
            )
        _write_jsonl(OUT_DIR / f"bfcl_{cat}.jsonl", rows)
        manifest["datasets"][f"bfcl_{cat}"] = {
            "n": len(rows),
            "language": lang,
            "train_val_exact_overlap": overlap_n,
        }

    # Stratified BFCL Python slice for thinking OFF vs ON + multilingual composition
    bfcl_think_rows: list[dict[str, Any]] = []
    for cat, cap in [
        ("simple_python", 60),
        ("multiple", 50),
        ("parallel", 50),
        ("irrelevance", 60),
    ]:
        raw = _read_bfcl_category(cat)
        for r in _seeded_sample(raw, cap, seed=SEED):
            tools = [
                {"type": "function", "function": dict(fn, parameters=_bfcl_tool_schema(fn["parameters"]))}
                for fn in r["function"]
            ]
            bfcl_think_rows.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "language": "PYTHON",
                    "messages": r["question"][0],
                    "tools": tools,
                    "function": r["function"],
                    "ground_truth": r.get("ground_truth"),
                }
            )
    _write_jsonl(OUT_DIR / "bfcl_python_think_slice.jsonl", bfcl_think_rows)
    manifest["datasets"]["bfcl_python_think_slice"] = {"n": len(bfcl_think_rows)}

    # When2Call 100 matched triplets (300 rows) for thinking OFF vs ON
    w2c_groups: dict[str, dict[str, Any]] = defaultdict(dict)
    with (ROOT / "data/v2/fncall/test_when2call_mcq.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("tools"):
                w2c_groups[r["source_id"]][r["correct_answer"]] = r
    labels = ("tool_call", "request_for_info", "cannot_answer")
    elig = [k for k, g in w2c_groups.items() if set(g) == set(labels)]
    sel = sorted(elig, key=lambda k: hashlib.sha256(f"42:{k}".encode()).digest())[:100]
    w2c_rows = [w2c_groups[k][lb] for k in sel for lb in labels]
    _write_jsonl(OUT_DIR / "when2call_gen_300.jsonl", w2c_rows)
    manifest["datasets"]["when2call_gen_300"] = {"n": len(w2c_rows)}

    # ------------------------------------------------------------------
    # 2. Tool-Augmented Math: GSM8K (300) + MGSM Telugu (ALL 250)
    # ------------------------------------------------------------------
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    gsm_s = _seeded_sample(gsm, 300, seed=SEED)
    gsm_rows = []
    for idx, r in enumerate(gsm_s):
        ans_num = r["answer"].split("####")[-1].strip().replace(",", "")
        gsm_rows.append(
            {"id": f"gsm8k_{idx:04d}", "question": r["question"], "answer": r["answer"], "gold_number": ans_num}
        )
    _write_jsonl(OUT_DIR / "gsm8k_300.jsonl", gsm_rows)
    manifest["datasets"]["gsm8k_300"] = {"n": len(gsm_rows)}

    mgsm_te = list(load_dataset("juletxara/mgsm", "te", split="test"))
    mgsm_rows = [
        {
            "id": f"mgsm_te_{idx:04d}",
            "question": r["question"],
            "answer": r["answer"],
            "gold_number": str(r["answer_number"]).strip(),
        }
        for idx, r in enumerate(mgsm_te)
    ]
    _write_jsonl(OUT_DIR / "mgsm_te_250.jsonl", mgsm_rows)
    manifest["datasets"]["mgsm_te_250"] = {"n": len(mgsm_rows)}

    # ------------------------------------------------------------------
    # 3. OOD Summarization: SAMSum (300), XSum (300), CNN/DM (300), BillSum (200)
    # Use streaming=True on large datasets so HF never downloads train shards!
    # ------------------------------------------------------------------
    samsum = _seeded_sample(list(load_dataset("knkarthick/samsum", split="test", streaming=True)), 300, seed=SEED)
    _write_jsonl(
        OUT_DIR / "samsum_300.jsonl",
        [{"id": str(r["id"]), "source": str(r["dialogue"] or ""), "reference": str(r["summary"] or "")} for r in samsum],
    )
    manifest["datasets"]["samsum_300"] = {"n": len(samsum)}

    from itertools import islice
    xsum_pool = list(islice(load_dataset("EdinburghNLP/xsum", split="test", streaming=True), 2000))
    xsum = _seeded_sample(xsum_pool, 300, seed=SEED)
    _write_jsonl(
        OUT_DIR / "xsum_300.jsonl",
        [{"id": str(r["id"]), "source": str(r["document"] or ""), "reference": str(r["summary"] or "")} for r in xsum],
    )
    manifest["datasets"]["xsum_300"] = {"n": len(xsum)}

    cnndm_pool = list(islice(load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True), 2000))
    cnndm = _seeded_sample(cnndm_pool, 300, seed=SEED)
    _write_jsonl(
        OUT_DIR / "cnndm_300.jsonl",
        [{"id": str(r["id"]), "source": str(r["article"] or ""), "reference": str(r["highlights"] or "")} for r in cnndm],
    )
    manifest["datasets"]["cnndm_300"] = {"n": len(cnndm)}

    billsum_pool = list(islice(load_dataset("FiscalNote/billsum", split="test", streaming=True), 1500))
    billsum = _seeded_sample(billsum_pool, 200, seed=SEED)
    _write_jsonl(
        OUT_DIR / "billsum_200.jsonl",
        [
            {"id": f"billsum_{i:04d}", "source": str(r["text"] or ""), "reference": str(r["summary"] or "")}
            for i, r in enumerate(billsum)
        ],
    )
    manifest["datasets"]["billsum_200"] = {"n": len(billsum)}

    # ------------------------------------------------------------------
    # 4. OOD Rewrite & Simplification: TurkCorpus (359), ASSET (359), JFLEG (300), Cochrane (200)
    # ------------------------------------------------------------------
    turk = list(load_dataset("GEM/wiki_auto_asset_turk", split="test_turk"))
    _write_jsonl(
        OUT_DIR / "turkcorpus_359.jsonl",
        [
            {
                "id": str(r["gem_id"]),
                "source": r["source"],
                "references": list(r["references"]),
            }
            for r in turk
        ],
    )
    manifest["datasets"]["turkcorpus_359"] = {"n": len(turk)}

    asset = list(load_dataset("facebook/asset", "simplification", split="test"))
    _write_jsonl(
        OUT_DIR / "asset_359.jsonl",
        [
            {"id": f"asset_{i:04d}", "source": r["original"], "references": list(r["simplifications"])}
            for i, r in enumerate(asset)
        ],
    )
    manifest["datasets"]["asset_359"] = {"n": len(asset)}

    jfleg = _seeded_sample(list(load_dataset("jhu-clsp/jfleg", split="test")), 300, seed=SEED)
    _write_jsonl(
        OUT_DIR / "jfleg_300.jsonl",
        [
            {"id": f"jfleg_{i:04d}", "source": r["sentence"], "references": list(r["corrections"])}
            for i, r in enumerate(jfleg)
            if str(r["sentence"]).strip()
        ],
    )
    manifest["datasets"]["jfleg_300"] = {"n": len(jfleg)}

    # Load Cochrane test from local frozen data/v2/rewrite/test_cochrane.jsonl
    coch_path = ROOT / "data/v2/rewrite/test_cochrane.jsonl"
    if coch_path.exists():
        coch_all = [json.loads(x) for x in coch_path.open(encoding="utf-8")]
        coch_s = _seeded_sample(coch_all, 200, seed=SEED)
        coch_rows = []
        for i, r in enumerate(coch_s):
            src = r.get("source_text") or ""
            if not src and r.get("messages"):
                # extract text inside <document_data>
                u = r["messages"][-1]["content"]
                m = re.search(r"<document_data>\s*(.*?)\s*</document_data>", u, re.S)
                src = m.group(1) if m else u
            ref = r.get("reference") or r.get("target_text") or (r.get("references") or [""])[0]
            coch_rows.append({"id": str(r.get("id", f"coch_{i:04d}")), "source": src, "reference": ref})
        _write_jsonl(OUT_DIR / "cochrane_200.jsonl", coch_rows)
        manifest["datasets"]["cochrane_200"] = {"n": len(coch_rows)}

    # ------------------------------------------------------------------
    # 5. OOD Translation: WMT24++ EN->HI (400), EN->TE (400) + FLORES+ 6-dir (180)
    # ------------------------------------------------------------------
    for cfg, tag in [("en-hi_IN", "wmt24pp_en_hi_400"), ("en-te_IN", "wmt24pp_en_te_400")]:
        wmt_all = [r for r in load_dataset("google/wmt24pp", cfg, split="train") if not r.get("is_bad_source")]
        wmt_s = _seeded_sample(wmt_all, 400, seed=SEED)
        wmt_rows = [
            {
                "id": f"{tag}_{i:04d}",
                "domain": str(r.get("domain") or "unknown"),
                "source": str(r["source"]),
                "reference": str(r["target"]),
            }
            for i, r in enumerate(wmt_s)
        ]
        _write_jsonl(OUT_DIR / f"{tag}.jsonl", wmt_rows)
        manifest["datasets"][tag] = {"n": len(wmt_rows)}

    # FLORES+ 6 directions (30 per direction = 180) from local test_flores_plus.jsonl
    flores_path = ROOT / "data/v2/translate/test_flores_plus.jsonl"
    if flores_path.exists():
        by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with flores_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                d = f"{r['src_lang']}->{r['tgt_lang']}"
                by_dir[d].append(
                    {
                        "id": r["id"],
                        "direction": d,
                        "src_lang": r["src_lang"],
                        "tgt_lang": r["tgt_lang"],
                        "source": r["source_text"],
                        "reference": r["reference"],
                    }
                )
        fl_rows = []
        for d in sorted(by_dir):
            fl_rows.extend(_seeded_sample(by_dir[d], 30, seed=SEED))
        _write_jsonl(OUT_DIR / "flores_6dir_180.jsonl", fl_rows)
        manifest["datasets"]["flores_6dir_180"] = {"n": len(fl_rows), "dirs": sorted(by_dir.keys())}

    # ------------------------------------------------------------------
    # 6. Collateral Damage: ARC-Challenge (300) + MMLU (300 stratified)
    # ------------------------------------------------------------------
    arc = _seeded_sample(list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")), 300, seed=SEED)
    arc_rows = [
        {
            "id": str(r["id"]),
            "question": r["question"],
            "choices_labels": list(r["choices"]["label"]),
            "choices_texts": list(r["choices"]["text"]),
            "answer_key": str(r["answerKey"]).strip(),
        }
        for r in arc
    ]
    _write_jsonl(OUT_DIR / "arc_challenge_300.jsonl", arc_rows)
    manifest["datasets"]["arc_challenge_300"] = {"n": len(arc_rows)}

    mmlu_all = list(load_dataset("cais/mmlu", "all", split="test"))
    mmlu_s = _seeded_sample(mmlu_all, 300, seed=SEED)
    letters = ["A", "B", "C", "D"]
    mmlu_rows = [
        {
            "id": f"mmlu_{i:04d}",
            "subject": r["subject"],
            "question": r["question"],
            "choices_labels": letters,
            "choices_texts": list(r["choices"]),
            "answer_key": letters[int(r["answer"])],
        }
        for i, r in enumerate(mmlu_s)
    ]
    _write_jsonl(OUT_DIR / "mmlu_300.jsonl", mmlu_rows)
    manifest["datasets"]["mmlu_300"] = {"n": len(mmlu_rows)}

    # ------------------------------------------------------------------
    # 7. Multi-Adapter CrossSum-IN: EN->HI (250) & EN->TE (ALL 212)
    # ------------------------------------------------------------------
    for fn, tag, cap in [
        ("crosssum_english-hi_test.json", "crosssum_en_hi_250", 250),
        ("crosssum_english-te_test.json", "crosssum_en_te_212", 250),
    ]:
        p = hf_hub_download("google/IndicGenBench_crosssum_in", fn, repo_type="dataset")
        exs = json.load(open(p, encoding="utf-8"))["examples"]
        exs_s = _seeded_sample(exs, cap, seed=SEED)
        rows = [
            {
                "id": f"{tag}_{i:04d}",
                "lang": r["lang"],
                "source": str(r["text"]),
                "reference": str(r["summary"]),
            }
            for i, r in enumerate(exs_s)
        ]
        _write_jsonl(OUT_DIR / f"{tag}.jsonl", rows)
        manifest["datasets"][tag] = {"n": len(rows)}

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    prepare_all()
