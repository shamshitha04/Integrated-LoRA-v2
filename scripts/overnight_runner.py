"""Resumable high-throughput vLLM overnight benchmark runner (0.8B base + 4 LoRAs, and 2B base)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.overnight_vllm_client import (  # noqa: E402
    SYS_REWRITE,
    SYS_SUMMARIZE,
    SYS_TRANSLATE,
    AsyncVLLMClient,
    split_thinking_output,
    truncate_head_tail,
    wrap_doc,
)

BASE_DIR = ROOT / "runs/overnight_benchmarks_v1"
DS_DIR = BASE_DIR / "datasets"
PRED_DIR = BASE_DIR / "predictions"
PROGRESS_LOG = BASE_DIR / "progress.log"

LANG_LABELS = {
    "en": "English (EN)",
    "hi": "Hindi (HI)",
    "te": "Telugu (TE)",
    "EN": "English (EN)",
    "HI": "Hindi (HI)",
    "TE": "Telugu (TE)",
}


def log_progress(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


async def run_simple_batch(
    client: AsyncVLLMClient,
    *,
    out_name: str,
    model_id: str,
    rows: list[dict[str, Any]],
    prompts: list[str],
    enable_thinking: bool,
    max_tokens: int,
    repetition_penalty: float = 1.0,
    extra_fields: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    out_path = PRED_DIR / f"{out_name}.jsonl"
    if out_path.exists():
        existing = load_jsonl(out_path)
        if len(existing) == len(rows):
            log_progress(f"SKIP {out_name} (already complete: {len(existing)} rows)")
            return existing

    t0 = time.perf_counter()
    log_progress(f"START {out_name} | model={model_id} think={enable_thinking} n={len(prompts)} max_tok={max_tokens}")
    results = await client.complete_batch(
        model=model_id,
        prompts=prompts,
        max_tokens=max_tokens,
        temperature=0.0,
        repetition_penalty=repetition_penalty,
    )
    elapsed = time.perf_counter() - t0
    tot_tok = sum(r.completion_tokens for r in results)
    tps = tot_tok / max(elapsed, 1e-6)

    records: list[dict[str, Any]] = []
    for idx, (row, res) in enumerate(zip(rows, results, strict=True)):
        parsed = split_thinking_output(res.text, enable_thinking=enable_thinking)
        rec: dict[str, Any] = {
            "id": row["id"],
            "model": model_id,
            "enable_thinking": enable_thinking,
            "final_text": parsed["final_text"],
            "thinking": parsed["thinking"],
            "thought_closed": parsed["thought_closed"],
            "thinking_chars": parsed["thinking_chars"],
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "finish_reason": res.finish_reason,
            "hit_token_cap": res.hit_token_cap,
            "latency_ms": res.latency_ms,
        }
        if extra_fields is not None:
            rec.update(extra_fields[idx])
        records.append(rec)

    save_jsonl_atomic(out_path, records)
    closed_pct = 100.0 * sum(1 for r in records if r["thought_closed"]) / max(len(records), 1)
    cap_pct = 100.0 * sum(1 for r in records if r["hit_token_cap"]) / max(len(records), 1)
    log_progress(
        f"DONE  {out_name} | {elapsed:.1f}s | {tot_tok} tok ({tps:.1f} tok/s) | "
        f"closed={closed_pct:.1f}% cap={cap_pct:.1f}%"
    )
    return records


def _mcq_prompt(client: AsyncVLLMClient, row: dict[str, Any], enable_thinking: bool) -> str:
    opts = "\n".join(f"{lb}. {txt}" for lb, txt in zip(row["choices_labels"], row["choices_texts"], strict=True))
    sys_msg = (
        "You are a knowledgeable assistant. Answer the multiple-choice question by selecting the single "
        "best option letter. Put your final answer on the last line as `Answer: <LETTER>`."
    )
    user_msg = f"Question: {row['question']}\n\nOptions:\n{opts}\n\nProvide the correct option letter."
    return client.render_prompt(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        enable_thinking=enable_thinking,
    )


def _math_notool_prompt(client: AsyncVLLMClient, question: str, enable_thinking: bool) -> str:
    sys_msg = (
        "You are a helpful math problem solver. Solve the problem step by step and write "
        "the final numeric answer on the last line as `#### <number>`."
    )
    return client.render_prompt(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": question}],
        enable_thinking=enable_thinking,
    )


def _summarize_prompt(
    client: AsyncVLLMClient, source: str, instruction: str, enable_thinking: bool, max_input_tokens: int = 1650
) -> str:
    trimmed = truncate_head_tail(client.tokenizer, source, max_tokens=max_input_tokens)
    return client.render_prompt(
        [
            {"role": "system", "content": SYS_SUMMARIZE},
            {"role": "user", "content": f"{instruction}\n{wrap_doc(trimmed)}"},
        ],
        enable_thinking=enable_thinking,
    )


def _rewrite_prompt(client: AsyncVLLMClient, source: str, instruction: str, enable_thinking: bool) -> str:
    return client.render_prompt(
        [
            {"role": "system", "content": SYS_REWRITE},
            {"role": "user", "content": f"{instruction}\n{wrap_doc(source)}"},
        ],
        enable_thinking=enable_thinking,
    )


def _translate_prompt(client: AsyncVLLMClient, source: str, src_lang: str, tgt_lang: str, enable_thinking: bool) -> str:
    s_lb = LANG_LABELS.get(src_lang, src_lang)
    t_lb = LANG_LABELS.get(tgt_lang, tgt_lang)
    return client.render_prompt(
        [
            {"role": "system", "content": SYS_TRANSLATE},
            {"role": "user", "content": f"Translate from {s_lb} to {t_lb}:\n{wrap_doc(source)}"},
        ],
        enable_thinking=enable_thinking,
    )


async def run_phase(phase: str, base_url: str, concurrency: int) -> None:
    if phase == "08b":
        tok_path = str(ROOT / ".hf_cache/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17")
        base_model = "Qwen/Qwen3.5-0.8B"
        base_tag = "base_08b"
    elif phase == "2b":
        tok_path = str(ROOT / ".hf_cache/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc")
        base_model = "Qwen/Qwen3.5-2B"
        base_tag = "base_2b"
    else:
        raise ValueError(f"Unknown phase: {phase}")

    client = AsyncVLLMClient(base_url=base_url, tokenizer_path=tok_path, concurrency=concurrency)
    log_progress(f"========== PHASE START: {phase} ({base_model}) @ {base_url} ==========")

    # ==================================================================
    # TRACK 1A: BFCL v4 EXTENDED (Java, JS, Live*) + THINKING SLICE + W2C
    # ==================================================================
    fc_models = [(base_tag, base_model)]
    if phase == "08b":
        fc_models.append(("fncall", "fncall"))

    bfcl_ext_cats = [
        "bfcl_simple_java",
        "bfcl_simple_javascript",
        "bfcl_live_simple",
        "bfcl_live_multiple",
        "bfcl_live_parallel",
        "bfcl_live_parallel_multiple",
        "bfcl_live_irrelevance",
        "bfcl_live_relevance",
    ]
    for ds_key in bfcl_ext_cats:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        max_tok = 512 if "parallel" in ds_key else 256
        for tag, mid in fc_models:
            prompts = [client.render_prompt(r["messages"], tools=r["tools"], enable_thinking=False) for r in rows]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__{tag}__think_0",
                model_id=mid,
                rows=rows,
                prompts=prompts,
                enable_thinking=False,
                max_tokens=max_tok,
            )

    # Thinking OFF vs ON on BFCL Python slice + Java + JS
    for ds_key in ["bfcl_python_think_slice", "bfcl_simple_java", "bfcl_simple_javascript"]:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        for tag, mid in fc_models:
            for th in (False, True):
                if not th and ds_key in ("bfcl_simple_java", "bfcl_simple_javascript"):
                    continue  # already run above
                prompts = [client.render_prompt(r["messages"], tools=r["tools"], enable_thinking=th) for r in rows]
                await run_simple_batch(
                    client,
                    out_name=f"{ds_key}__{tag}__think_{int(th)}",
                    model_id=mid,
                    rows=rows,
                    prompts=prompts,
                    enable_thinking=th,
                    max_tokens=1280 if th else 512,
                )

    # When2Call 300 generation thinking OFF vs ON
    w2c_rows = load_jsonl(DS_DIR / "when2call_gen_300.jsonl")
    for tag, mid in fc_models:
        for th in (False, True):
            prompts = [
                client.render_prompt([{"role": "user", "content": r["question"]}], tools=r["tools"], enable_thinking=th)
                for r in w2c_rows
            ]
            await run_simple_batch(
                client,
                out_name=f"when2call_gen_300__{tag}__think_{int(th)}",
                model_id=mid,
                rows=w2c_rows,
                prompts=prompts,
                enable_thinking=th,
                max_tokens=1024 if th else 256,
            )

    # ==================================================================
    # TRACK 1B: TOOL-AUGMENTED GSM8K (No-Tool vs Calculator Tool, Think OFF/ON)
    # ==================================================================
    gsm_rows = load_jsonl(DS_DIR / "gsm8k_300.jsonl")
    for th in (False, True):
        # Base without tool
        prompts = [_math_notool_prompt(client, r["question"], th) for r in gsm_rows]
        await run_simple_batch(
            client,
            out_name=f"gsm8k_300__{base_tag}_notool__think_{int(th)}",
            model_id=base_model,
            rows=gsm_rows,
            prompts=prompts,
            enable_thinking=th,
            max_tokens=1536 if th else 512,
        )
        # With calculator tool (base + fncall)
        for tag, mid in fc_models:
            out_name = f"gsm8k_300__{tag}_tool__think_{int(th)}"
            out_path = PRED_DIR / f"{out_name}.jsonl"
            if out_path.exists() and len(load_jsonl(out_path)) == len(gsm_rows):
                log_progress(f"SKIP {out_name} (already complete)")
                continue
            t0 = time.perf_counter()
            log_progress(f"START {out_name} | model={mid} think={th} n={len(gsm_rows)} (multi-turn calculator)")
            tool_res = await client.run_tool_math_batch(
                model=mid,
                questions=[r["question"] for r in gsm_rows],
                enable_thinking=th,
                max_tokens_per_turn=1280 if th else 384,
                max_turns=4,
            )
            recs = [dict(id=r["id"], model=mid, enable_thinking=th, **tr) for r, tr in zip(gsm_rows, tool_res, strict=True)]
            save_jsonl_atomic(out_path, recs)
            elapsed = time.perf_counter() - t0
            used = sum(1 for x in recs if x["total_tool_calls"] > 0)
            log_progress(f"DONE  {out_name} | {elapsed:.1f}s | used_tool={used}/{len(recs)}")

    # ==================================================================
    # TRACK 1C: OOD SUMMARIZATION (SAMSum, XSum, CNN/DM, BillSum) + THINKING
    # ==================================================================
    sum_models = [(base_tag, base_model)] + ([("summarize", "summarize")] if phase == "08b" else [])
    sum_specs = [
        ("samsum_300", "Summarize the following dialogue:", 160, True),
        ("xsum_300", "Write a concise one-sentence summary of the following news article:", 128, True),
        ("cnndm_300", "Summarize the following news article:", 220, False),
        ("billsum_200", "Summarize the following legislative bill:", 256, False),
    ]
    for ds_key, instr, max_tok, do_think in sum_specs:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        for tag, mid in sum_models:
            prompts = [_summarize_prompt(client, r["source"], instr, False) for r in rows]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__{tag}__think_0",
                model_id=mid,
                rows=rows,
                prompts=prompts,
                enable_thinking=False,
                max_tokens=max_tok,
            )
            if do_think:
                sub = rows[:150]
                prompts_t = [_summarize_prompt(client, r["source"], instr, True) for r in sub]
                await run_simple_batch(
                    client,
                    out_name=f"{ds_key}_150__{tag}__think_1",
                    model_id=mid,
                    rows=sub,
                    prompts=prompts_t,
                    enable_thinking=True,
                    max_tokens=1024,
                )

    # ==================================================================
    # TRACK 1D: OOD REWRITE (TurkCorpus, ASSET, JFLEG) + THINKING
    # ==================================================================
    rew_models = [(base_tag, base_model)] + ([("rewrite", "rewrite")] if phase == "08b" else [])
    rew_specs = [
        ("turkcorpus_359", "Simplify this text:", 160),
        ("asset_359", "Simplify this text:", 160),
        ("jfleg_300", "Correct grammar, spelling, and fluency errors in this text:", 160),
    ]
    for ds_key, instr, max_tok in rew_specs:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        for tag, mid in rew_models:
            for th in (False, True):
                sub = rows if not th else rows[:200]
                suffix = f"{ds_key}" if not th else f"{ds_key}_200"
                prompts = [_rewrite_prompt(client, r["source"], instr, th) for r in sub]
                await run_simple_batch(
                    client,
                    out_name=f"{suffix}__{tag}__think_{int(th)}",
                    model_id=mid,
                    rows=sub,
                    prompts=prompts,
                    enable_thinking=th,
                    max_tokens=1024 if th else max_tok,
                )

    # ==================================================================
    # TRACK 1E: OOD TRANSLATION (WMT24++ EN->HI/TE + FLORES+ 6-dir) + THINKING
    # ==================================================================
    tr_models = [(base_tag, base_model)] + ([("translate", "translate")] if phase == "08b" else [])
    for ds_key, tgt in [("wmt24pp_en_hi_400", "HI"), ("wmt24pp_en_te_400", "TE")]:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        for tag, mid in tr_models:
            prompts = [_translate_prompt(client, r["source"], "EN", tgt, False) for r in rows]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__{tag}__think_0",
                model_id=mid,
                rows=rows,
                prompts=prompts,
                enable_thinking=False,
                max_tokens=256,
            )
            sub = rows[:150]
            prompts_t = [_translate_prompt(client, r["source"], "EN", tgt, True) for r in sub]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}_150__{tag}__think_1",
                model_id=mid,
                rows=sub,
                prompts=prompts_t,
                enable_thinking=True,
                max_tokens=1024,
            )

    flores_file = DS_DIR / "flores_6dir_180.jsonl"
    if flores_file.exists():
        fl_rows = load_jsonl(flores_file)
        for tag, mid in tr_models:
            for th in (False, True):
                prompts = [
                    _translate_prompt(client, r["source"], r["src_lang"], r["tgt_lang"], th)
                    for r in fl_rows
                ]
                await run_simple_batch(
                    client,
                    out_name=f"flores_6dir_180__{tag}__think_{int(th)}",
                    model_id=mid,
                    rows=fl_rows,
                    prompts=prompts,
                    enable_thinking=th,
                    max_tokens=1024 if th else 256,
                )

    # ==================================================================
    # TRACK 1F: COLLATERAL DAMAGE / NEGATIVE TRANSFER (ARC-C + MMLU, ALL ADAPTERS)
    # ==================================================================
    col_models = [(base_tag, base_model)]
    if phase == "08b":
        col_models.extend(
            [("fncall", "fncall"), ("summarize", "summarize"), ("rewrite", "rewrite"), ("translate", "translate")]
        )
    for ds_key in ("arc_challenge_300", "mmlu_300"):
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        for tag, mid in col_models:
            for th in (False, True):
                sub = rows if not th else rows[:150]
                suffix = ds_key if not th else f"{ds_key}_150"
                prompts = [_mcq_prompt(client, r, th) for r in sub]
                await run_simple_batch(
                    client,
                    out_name=f"{suffix}__{tag}__think_{int(th)}",
                    model_id=mid,
                    rows=sub,
                    prompts=prompts,
                    enable_thinking=th,
                    max_tokens=1024 if th else 128,
                )

    # ==================================================================
    # TRACK 3: MULTI-ADAPTER COMPOSITIONAL BENCHMARKS
    # ==================================================================
    # 3.1 CrossSum-IN (EN article -> HI / TE summary): summarize + translate (+ rewrite)
    for ds_key, tgt_code, tgt_name in [
        ("crosssum_en_hi_250", "HI", "Hindi (Devanagari script)"),
        ("crosssum_en_te_212", "TE", "Telugu (Telugu script)"),
    ]:
        rows = load_jsonl(DS_DIR / f"{ds_key}.jsonl")
        # Direct 1-pass prompt
        direct_sys = (
            f"You are a concise cross-lingual summarization assistant. Summarize the English article "
            f"inside <document_data>...</document_data> directly in {tgt_name}. Output ONLY the summary in {tgt_name}."
        )
        direct_prompts = [
            client.render_prompt(
                [
                    {"role": "system", "content": direct_sys},
                    {
                        "role": "user",
                        "content": f"Write a concise summary in {tgt_name}:\n{wrap_doc(truncate_head_tail(client.tokenizer, r['source'], 1650))}",
                    },
                ],
                enable_thinking=False,
            )
            for r in rows
        ]
        await run_simple_batch(
            client,
            out_name=f"{ds_key}__{base_tag}_direct__think_0",
            model_id=base_model,
            rows=rows,
            prompts=direct_prompts,
            enable_thinking=False,
            max_tokens=256,
        )
        if phase == "08b":
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__summarize_direct__think_0",
                model_id="summarize",
                rows=rows,
                prompts=direct_prompts,
                enable_thinking=False,
                max_tokens=256,
            )
            # Step 1: EN summary via summarize adapter
            en_sum_prompts = [
                _summarize_prompt(client, r["source"], "Summarize the following news article in 1-2 concise sentences:", False)
                for r in rows
            ]
            en_sums = await run_simple_batch(
                client,
                out_name=f"{ds_key}__step1_summarize_en__think_0",
                model_id="summarize",
                rows=rows,
                prompts=en_sum_prompts,
                enable_thinking=False,
                max_tokens=160,
            )
            # 2-adapter pipeline: summarize -> translate
            tr_prompts = [
                _translate_prompt(client, s["final_text"], "EN", tgt_code, False) for s in en_sums
            ]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__pipe_sum_trans__think_0",
                model_id="translate",
                rows=rows,
                prompts=tr_prompts,
                enable_thinking=False,
                max_tokens=256,
            )
            # 3-adapter pipeline: summarize -> rewrite (simplify) -> translate
            rew_prompts = [_rewrite_prompt(client, s["final_text"], "Simplify this text:", False) for s in en_sums]
            en_simp = await run_simple_batch(
                client,
                out_name=f"{ds_key}__step2_rewrite_en__think_0",
                model_id="rewrite",
                rows=rows,
                prompts=rew_prompts,
                enable_thinking=False,
                max_tokens=160,
            )
            tr3_prompts = [
                _translate_prompt(client, s["final_text"], "EN", tgt_code, False) for s in en_simp
            ]
            await run_simple_batch(
                client,
                out_name=f"{ds_key}__pipe_sum_rew_trans__think_0",
                model_id="translate",
                rows=rows,
                prompts=tr3_prompts,
                enable_thinking=False,
                max_tokens=256,
            )

    # 3.2 MGSM Telugu (ALL 250 real human Telugu math): translate + fncall (calculator tool) + thinking!
    mgsm_rows = load_jsonl(DS_DIR / "mgsm_te_250.jsonl")
    for th in (False, True):
        # Direct on Telugu (no tool)
        p_direct = [_math_notool_prompt(client, r["question"], th) for r in mgsm_rows]
        await run_simple_batch(
            client,
            out_name=f"mgsm_te_250__{base_tag}_direct__think_{int(th)}",
            model_id=base_model,
            rows=mgsm_rows,
            prompts=p_direct,
            enable_thinking=th,
            max_tokens=1536 if th else 512,
        )
        # Direct on Telugu with calculator tool
        for tag, mid in fc_models:
            out_name = f"mgsm_te_250__{tag}_direct_tool__think_{int(th)}"
            out_path = PRED_DIR / f"{out_name}.jsonl"
            if not (out_path.exists() and len(load_jsonl(out_path)) == len(mgsm_rows)):
                log_progress(f"START {out_name} | model={mid} think={th} n={len(mgsm_rows)}")
                res = await client.run_tool_math_batch(
                    model=mid,
                    questions=[r["question"] for r in mgsm_rows],
                    enable_thinking=th,
                    max_tokens_per_turn=1280 if th else 384,
                    max_turns=4,
                )
                save_jsonl_atomic(
                    out_path,
                    [dict(id=r["id"], model=mid, enable_thinking=th, **tr) for r, tr in zip(mgsm_rows, res, strict=True)],
                )
                log_progress(f"DONE  {out_name}")

    if phase == "08b":
        # Step 1: Translate Telugu math questions -> English using translate adapter
        te_en_prompts = [_translate_prompt(client, r["question"], "TE", "EN", False) for r in mgsm_rows]
        en_qs = await run_simple_batch(
            client,
            out_name="mgsm_te_250__step1_translate_en__think_0",
            model_id="translate",
            rows=mgsm_rows,
            prompts=te_en_prompts,
            enable_thinking=False,
            max_tokens=256,
        )
        for th in (False, True):
            # Pipe A: translate (TE->EN) -> base_08b (no tool)
            p_en = [_math_notool_prompt(client, q["final_text"], th) for q in en_qs]
            await run_simple_batch(
                client,
                out_name=f"mgsm_te_250__pipe_trans_base08b__think_{int(th)}",
                model_id=base_model,
                rows=mgsm_rows,
                prompts=p_en,
                enable_thinking=th,
                max_tokens=1536 if th else 512,
            )
            # Pipe B (2-adapter!): translate (TE->EN) -> fncall (calculator tool)
            out_name = f"mgsm_te_250__pipe_trans_fncall_tool__think_{int(th)}"
            out_path = PRED_DIR / f"{out_name}.jsonl"
            if not (out_path.exists() and len(load_jsonl(out_path)) == len(mgsm_rows)):
                log_progress(f"START {out_name} | translate->fncall(tool) think={th} n={len(mgsm_rows)}")
                res = await client.run_tool_math_batch(
                    model="fncall",
                    questions=[q["final_text"] for q in en_qs],
                    enable_thinking=th,
                    max_tokens_per_turn=1280 if th else 384,
                    max_turns=4,
                )
                save_jsonl_atomic(
                    out_path,
                    [dict(id=r["id"], model="translate+fncall", enable_thinking=th, **tr) for r, tr in zip(mgsm_rows, res, strict=True)],
                )
                log_progress(f"DONE  {out_name}")

    # 3.3 Lay / Plain-Language Summarization (summarize + rewrite) on Cochrane (200) & BillSum (200)
    for ds_key, base_instr, max_tok in [
        ("cochrane_200", "Write a plain-language, easy-to-understand summary of this medical abstract:", 320),
        ("billsum_200", "Write a plain-language, easy-to-understand summary of this legislative bill:", 256),
    ]:
        ds_file = DS_DIR / f"{ds_key}.jsonl"
        if not ds_file.exists():
            continue
        rows = load_jsonl(ds_file)
        # Base direct lay-summary
        p_lay = [_summarize_prompt(client, r["source"], base_instr, False) for r in rows]
        await run_simple_batch(
            client,
            out_name=f"lay_{ds_key}__{base_tag}_direct__think_0",
            model_id=base_model,
            rows=rows,
            prompts=p_lay,
            enable_thinking=False,
            max_tokens=max_tok,
        )
        if phase == "08b":
            # Single-adapter: rewrite directly
            p_rew_only = [
                _rewrite_prompt(client, truncate_head_tail(client.tokenizer, r["source"], 1650), "Simplify this text into plain language:", False)
                for r in rows
            ]
            await run_simple_batch(
                client,
                out_name=f"lay_{ds_key}__rewrite_only__think_0",
                model_id="rewrite",
                rows=rows,
                prompts=p_rew_only,
                enable_thinking=False,
                max_tokens=max_tok,
            )
            # Single-adapter: summarize directly
            p_sum_only = [_summarize_prompt(client, r["source"], "Summarize the following document:", False) for r in rows]
            sum_out = await run_simple_batch(
                client,
                out_name=f"lay_{ds_key}__summarize_only__think_0",
                model_id="summarize",
                rows=rows,
                prompts=p_sum_only,
                enable_thinking=False,
                max_tokens=max_tok,
            )
            # 2-adapter pipeline: summarize -> rewrite (simplify)
            p_pipe = [_rewrite_prompt(client, s["final_text"], "Simplify this text into plain language:", False) for s in sum_out]
            await run_simple_batch(
                client,
                out_name=f"lay_{ds_key}__pipe_sum_rew__think_0",
                model_id="rewrite",
                rows=rows,
                prompts=p_pipe,
                enable_thinking=False,
                max_tokens=max_tok,
            )

    # 3.4 Noisy-English Translation (rewrite + translate) on JFLEG (250) -> HI & TE + back-translation
    jf_rows = load_jsonl(DS_DIR / "jfleg_300.jsonl")[:250]
    if phase == "08b":
        # Clean via rewrite adapter
        p_gec = [_rewrite_prompt(client, r["source"], "Correct grammar, spelling, and fluency errors in this text:", False) for r in jf_rows]
        gec_out = await run_simple_batch(
            client,
            out_name="noisy_jfleg_250__step1_rewrite__think_0",
            model_id="rewrite",
            rows=jf_rows,
            prompts=p_gec,
            enable_thinking=False,
            max_tokens=160,
        )
        for tgt in ("HI", "TE"):
            # Direct noisy -> translate
            p_noisy = [_translate_prompt(client, r["source"], "EN", tgt, False) for r in jf_rows]
            tr_noisy = await run_simple_batch(
                client,
                out_name=f"noisy_jfleg_250__translate_only_{tgt}__think_0",
                model_id="translate",
                rows=jf_rows,
                prompts=p_noisy,
                enable_thinking=False,
                max_tokens=200,
            )
            # 2-adapter: rewrite -> translate
            p_pipe = [_translate_prompt(client, g["final_text"], "EN", tgt, False) for g in gec_out]
            tr_pipe = await run_simple_batch(
                client,
                out_name=f"noisy_jfleg_250__pipe_rew_trans_{tgt}__think_0",
                model_id="translate",
                rows=jf_rows,
                prompts=p_pipe,
                enable_thinking=False,
                max_tokens=200,
            )
            # Oracle upper bound: human-corrected ref[0] -> translate
            p_oracle = [_translate_prompt(client, r["references"][0], "EN", tgt, False) for r in jf_rows]
            await run_simple_batch(
                client,
                out_name=f"noisy_jfleg_250__oracle_clean_trans_{tgt}__think_0",
                model_id="translate",
                rows=jf_rows,
                prompts=p_oracle,
                enable_thinking=False,
                max_tokens=200,
            )
            # Round-trip back-translation (HI/TE -> EN) to score semantic fidelity against clean JFLEG refs!
            for tag_bt, tr_list in [("translate_only", tr_noisy), ("pipe_rew_trans", tr_pipe)]:
                p_bt = [_translate_prompt(client, x["final_text"], tgt, "EN", False) for x in tr_list]
                await run_simple_batch(
                    client,
                    out_name=f"noisy_jfleg_250__bt_{tag_bt}_{tgt}__think_0",
                    model_id="translate",
                    rows=jf_rows,
                    prompts=p_bt,
                    enable_thinking=False,
                    max_tokens=200,
                )

    # 3.5 Multilingual Function Calling (translate + fncall) on HI & TE BFCL prompts
    bfcl_slice = load_jsonl(DS_DIR / "bfcl_python_think_slice.jsonl")
    if phase == "08b":
        # Generate HI & TE versions of user query once (cached on disk so 2B evaluates the exact same prompts!)
        for tgt in ("HI", "TE"):
            tr_q_path = DS_DIR / f"bfcl_slice_translated_{tgt}.jsonl"
            if not tr_q_path.exists():
                p_q = [_translate_prompt(client, r["messages"][0]["content"], "EN", tgt, False) for r in bfcl_slice]
                tr_qs = await run_simple_batch(
                    client,
                    out_name=f"prep_bfcl_slice_to_{tgt}__translate__think_0",
                    model_id="translate",
                    rows=bfcl_slice,
                    prompts=p_q,
                    enable_thinking=False,
                    max_tokens=256,
                )
                out_rows = []
                for r, tq in zip(bfcl_slice, tr_qs, strict=True):
                    nr = dict(r)
                    nr["translated_question"] = tq["final_text"]
                    out_rows.append(nr)
                save_jsonl_atomic(tr_q_path, out_rows)

            ml_rows = load_jsonl(tr_q_path)
            # 1) base_08b direct on HI/TE
            p_base = [
                client.render_prompt([{"role": "user", "content": r["translated_question"]}], tools=r["tools"], enable_thinking=False)
                for r in ml_rows
            ]
            await run_simple_batch(
                client,
                out_name=f"bfcl_multilingual_{tgt}__base_08b_direct__think_0",
                model_id=base_model,
                rows=ml_rows,
                prompts=p_base,
                enable_thinking=False,
                max_tokens=512,
            )
            # 2) fncall direct on HI/TE
            await run_simple_batch(
                client,
                out_name=f"bfcl_multilingual_{tgt}__fncall_direct__think_0",
                model_id="fncall",
                rows=ml_rows,
                prompts=p_base,
                enable_thinking=False,
                max_tokens=512,
            )
            # 3) 2-adapter pipeline: translate (HI/TE -> EN) -> fncall
            p_back = [_translate_prompt(client, r["translated_question"], tgt, "EN", False) for r in ml_rows]
            en_back = await run_simple_batch(
                client,
                out_name=f"bfcl_multilingual_{tgt}__step1_translate_en__think_0",
                model_id="translate",
                rows=ml_rows,
                prompts=p_back,
                enable_thinking=False,
                max_tokens=256,
            )
            p_pipe = [
                client.render_prompt([{"role": "user", "content": eb["final_text"]}], tools=r["tools"], enable_thinking=False)
                for r, eb in zip(ml_rows, en_back, strict=True)
            ]
            await run_simple_batch(
                client,
                out_name=f"bfcl_multilingual_{tgt}__pipe_trans_fncall__think_0",
                model_id="fncall",
                rows=ml_rows,
                prompts=p_pipe,
                enable_thinking=False,
                max_tokens=512,
            )
    else:
        # Phase 2B also evaluates the exact same HI/TE BFCL prompts directly!
        for tgt in ("HI", "TE"):
            tr_q_path = DS_DIR / f"bfcl_slice_translated_{tgt}.jsonl"
            if tr_q_path.exists():
                ml_rows = load_jsonl(tr_q_path)
                p_2b = [
                    client.render_prompt([{"role": "user", "content": r["translated_question"]}], tools=r["tools"], enable_thinking=False)
                    for r in ml_rows
                ]
                await run_simple_batch(
                    client,
                    out_name=f"bfcl_multilingual_{tgt}__base_2b_direct__think_0",
                    model_id=base_model,
                    rows=ml_rows,
                    prompts=p_2b,
                    enable_thinking=False,
                    max_tokens=512,
                )

    log_progress(f"========== PHASE COMPLETE: {phase} ==========")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["08b", "2b"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    asyncio.run(run_phase(args.phase, args.base_url, args.concurrency))


if __name__ == "__main__":
    main()
