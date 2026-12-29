"""Targeted Qwen3.5 recommended thinking-mode sampling ablation (temp=0.6, top_p=0.95, presence_penalty=1.5).

Tests whether Qwen3.5's official thinking-mode decoding parameters rescue `enable_thinking=True`
from greedy repetition collapse on 0.8B base, 0.8B LoRA adapters, 2B base, and multi-adapter pipelines.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.overnight_runner import (  # noqa: E402
    DS_DIR,
    PRED_DIR,
    _math_notool_prompt,
    _mcq_prompt,
    _rewrite_prompt,
    _summarize_prompt,
    _translate_prompt,
    load_jsonl,
    log_progress,
    save_jsonl_atomic,
)
from scripts.overnight_vllm_client import (  # noqa: E402
    EOS_TOKEN_IDS,
    AsyncVLLMClient,
    split_thinking_output,
)


async def complete_sampled_batch(
    client: AsyncVLLMClient,
    *,
    model: str,
    prompts: list[str],
    max_tokens: int = 1536,
    temperature: float = 0.6,
    top_p: float = 0.95,
    presence_penalty: float = 1.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    limits = httpx.Limits(max_connections=client.concurrency + 8, max_keepalive_connections=client.concurrency)

    async def _one(hc: httpx.AsyncClient, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "stop_token_ids": EOS_TOKEN_IDS,
        }
        async with client.sem:
            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    resp = await hc.post(f"{client.base_url}/v1/completions", json=payload, timeout=240.0)
                    if resp.status_code == 400 and "maximum context length" in resp.text:
                        import re
                        m_ctx = re.search(r"maximum context length is (\d+)", resp.text)
                        ctx_limit = int(m_ctx.group(1)) if m_ctx else 4096
                        ids = client.tokenizer.encode(payload["prompt"], add_special_tokens=False)
                        avail = ctx_limit - len(ids) - 16
                        if avail >= 256:
                            payload["max_tokens"] = avail
                        else:
                            keep = max(256, ctx_limit - 768)
                            payload["prompt"] = client.tokenizer.decode(ids[-keep:], skip_special_tokens=False)
                            payload["max_tokens"] = min(max_tokens, ctx_limit - keep - 16)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    ch = data["choices"][0]
                    usage = data.get("usage") or {}
                    finish = str(ch.get("finish_reason") or "stop")
                    parsed = split_thinking_output(str(ch.get("text") or ""), enable_thinking=True)
                    return {
                        "final_text": parsed["final_text"],
                        "thinking": parsed["thinking"],
                        "thought_closed": parsed["thought_closed"],
                        "thinking_chars": parsed["thinking_chars"],
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "finish_reason": finish,
                        "hit_token_cap": (finish == "length"),
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"vLLM sampled thinking failed: {exc}") from exc
                    await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    async with httpx.AsyncClient(limits=limits) as hc:
        return await asyncio.gather(*[_one(hc, p) for p in prompts])


async def run_one(
    client: AsyncVLLMClient,
    out_name: str,
    model_id: str,
    rows: list[dict[str, Any]],
    prompts: list[str],
    max_tokens: int = 1536,
) -> None:
    out_path = PRED_DIR / f"{out_name}.jsonl"
    if out_path.exists() and len(load_jsonl(out_path)) == len(rows):
        log_progress(f"SKIP {out_name}")
        return
    t0 = time.perf_counter()
    log_progress(f"START {out_name} | model={model_id} think=True(sampled t=0.6,pp=1.5) n={len(prompts)}")
    res = await complete_sampled_batch(client, model=model_id, prompts=prompts, max_tokens=max_tokens)
    recs = [dict(id=r["id"], model=model_id, enable_thinking=True, sampled_thinking=True, **x) for r, x in zip(rows, res, strict=True)]
    save_jsonl_atomic(out_path, recs)
    el = time.perf_counter() - t0
    tot = sum(x["completion_tokens"] for x in recs)
    closed = 100.0 * sum(1 for x in recs if x["thought_closed"]) / max(len(recs), 1)
    cap = 100.0 * sum(1 for x in recs if x["hit_token_cap"]) / max(len(recs), 1)
    log_progress(f"DONE  {out_name} | {el:.1f}s | {tot} tok ({tot/max(el,1e-6):.1f} tok/s) | closed={closed:.1f}% cap={cap:.1f}%")


async def run_phase(phase: str, base_url: str, concurrency: int) -> None:
    if phase == "08b":
        tok_path = str(ROOT / ".hf_cache/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17")
        base_model, base_tag = "Qwen/Qwen3.5-0.8B", "base_08b"
    else:
        tok_path = str(ROOT / ".hf_cache/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc")
        base_model, base_tag = "Qwen/Qwen3.5-2B", "base_2b"

    client = AsyncVLLMClient(base_url=base_url, tokenizer_path=tok_path, concurrency=concurrency)
    log_progress(f"========== THINKING-SAMPLED PHASE START: {phase} ==========")

    # 1. BFCL Python slice (220)
    bfcl_rows = load_jsonl(DS_DIR / "bfcl_python_think_slice.jsonl")
    for tag, mid in ([(base_tag, base_model), ("fncall", "fncall")] if phase == "08b" else [(base_tag, base_model)]):
        prompts = [client.render_prompt(r["messages"], tools=r["tools"], enable_thinking=True) for r in bfcl_rows]
        await run_one(client, f"bfcl_python_think_slice__{tag}__think_1_sampled", mid, bfcl_rows, prompts, 1536)

    # 2. When2Call generation (300)
    w2c_rows = load_jsonl(DS_DIR / "when2call_gen_300.jsonl")
    for tag, mid in ([(base_tag, base_model), ("fncall", "fncall")] if phase == "08b" else [(base_tag, base_model)]):
        prompts = [client.render_prompt([{"role": "user", "content": r["question"]}], tools=r["tools"], enable_thinking=True) for r in w2c_rows]
        await run_one(client, f"when2call_gen_300__{tag}__think_1_sampled", mid, w2c_rows, prompts, 1280)

    # 3. GSM8K (150) no-tool
    gsm_rows = load_jsonl(DS_DIR / "gsm8k_300.jsonl")[:150]
    prompts = [_math_notool_prompt(client, r["question"], True) for r in gsm_rows]
    await run_one(client, f"gsm8k_300_150__{base_tag}_notool__think_1_sampled", base_model, gsm_rows, prompts, 1536)

    # 4. MGSM Telugu (250) direct + (for 0.8B) translate(TE->EN) -> base_08b thinking-sampled!
    mgsm_rows = load_jsonl(DS_DIR / "mgsm_te_250.jsonl")
    prompts_m = [_math_notool_prompt(client, r["question"], True) for r in mgsm_rows]
    await run_one(client, f"mgsm_te_250__{base_tag}_direct__think_1_sampled", base_model, mgsm_rows, prompts_m, 1536)
    if phase == "08b":
        en_qs = load_jsonl(PRED_DIR / "mgsm_te_250__step1_translate_en__think_0.jsonl")
        prompts_pipe = [_math_notool_prompt(client, q["final_text"], True) for q in en_qs]
        await run_one(client, "mgsm_te_250__pipe_trans_base08b__think_1_sampled", base_model, mgsm_rows, prompts_pipe, 1536)

    # 5. ARC-Challenge (150) base + all adapters
    arc_rows = load_jsonl(DS_DIR / "arc_challenge_300.jsonl")[:150]
    arc_models = [(base_tag, base_model)] + (
        [("fncall", "fncall"), ("summarize", "summarize"), ("rewrite", "rewrite"), ("translate", "translate")]
        if phase == "08b"
        else []
    )
    for tag, mid in arc_models:
        prompts_a = [_mcq_prompt(client, r, True) for r in arc_rows]
        await run_one(client, f"arc_challenge_300_150__{tag}__think_1_sampled", mid, arc_rows, prompts_a, 1280)

    # 6. Generation tasks: SAMSum (150), ASSET (150), FLORES 6-dir (180)
    sam_rows = load_jsonl(DS_DIR / "samsum_300.jsonl")[:150]
    for tag, mid in ([(base_tag, base_model), ("summarize", "summarize")] if phase == "08b" else [(base_tag, base_model)]):
        prompts_s = [_summarize_prompt(client, r["source"], "Summarize the following dialogue:", True) for r in sam_rows]
        await run_one(client, f"samsum_300_150__{tag}__think_1_sampled", mid, sam_rows, prompts_s, 1280)

    ass_rows = load_jsonl(DS_DIR / "asset_359.jsonl")[:150]
    for tag, mid in ([(base_tag, base_model), ("rewrite", "rewrite")] if phase == "08b" else [(base_tag, base_model)]):
        prompts_r = [_rewrite_prompt(client, r["source"], "Simplify this text:", True) for r in ass_rows]
        await run_one(client, f"asset_359_150__{tag}__think_1_sampled", mid, ass_rows, prompts_r, 1280)

    fl_rows = load_jsonl(DS_DIR / "flores_6dir_180.jsonl")
    for tag, mid in ([(base_tag, base_model), ("translate", "translate")] if phase == "08b" else [(base_tag, base_model)]):
        prompts_f = [_translate_prompt(client, r["source"], r["src_lang"], r["tgt_lang"], True) for r in fl_rows]
        await run_one(client, f"flores_6dir_180__{tag}__think_1_sampled", mid, fl_rows, prompts_f, 1280)

    log_progress(f"========== THINKING-SAMPLED PHASE COMPLETE: {phase} ==========")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["08b", "2b"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()
    asyncio.run(run_phase(args.phase, args.base_url, args.concurrency))


if __name__ == "__main__":
    main()
