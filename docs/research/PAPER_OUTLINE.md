# Paper Outline — Integrated LoRA

**Working Title:** *One Frozen Backbone, Four LoRAs, Zero-VRAM Routing: An Empirical Study of Multi-Task Specialization on Consumer 8 GB GPUs*  
**Status:** Evidence-backed manuscript outline aligned with `docs/PRD.md` (v4.2). Every quantitative claim traces directly to logged artifacts in [RESULTS.md](RESULTS.md) and [FNCALL.md](FNCALL.md), and every cited work is verified in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md). No unverified citations or unperformed human evaluations are claimed.

---

## Abstract (~180 words)
- **Problem:** Running private, multi-task, multilingual AI assistants on 8 GB consumer laptops is constrained by VRAM when hosting separate LLMs or scaling to larger untuned models, while unconstrained tool-calling agents pose prompt-injection and unauthorized-action risks.
- **System:** We study **Integrated LoRA**, a reproducible local architecture combining one frozen `Qwen/Qwen3.5-0.8B` (`bf16`, hybrid 18 Gated DeltaNet + 6 full-attention layers) backbone, four identically parameterized `bf16` LoRA adapters (`r=16`, 12 linear suffixes, `20.691 MB` disk each) for function calling (`fncall`), summarization (`summarize`), rewriting (`rewrite`), and 6-direction English/Hindi/Telugu translation (`translate`), a strictly CPU-only `intfloat/multilingual-e5-small` + logistic-regression router (`0` bytes GPU VRAM), and a deterministic safety-hardened orchestrator.
- **Key Findings:** Across frozen external benchmarks (`RQ1`–`RQ5`), loading all four adapters simultaneously consumes `1.63–1.77 GB` allocated GPU VRAM (`2.19×` less than untuned `Qwen/Qwen3.5-2B` at `3.62 GB`) with `8.19 ms` median hot-swap latency. Task-specialized `0.8B` adapters consistently outperform untuned `0.8B` and match or beat untuned `Qwen/Qwen3.5-2B` on BFCL v4 positive calls (`84.30%` vs. `73.90%`), ASSET/ParaDetox/JFLEG rewriting (`+3.13` to `+21.26` SARI over `2B`), DialogSum/MeetingBank/AMI summarization (`+3.94` to `+44.77` ROUGE-L over `2B`), and `IN22-Gen`/`IN22-Conv`/`FLORES+` macro `chrF++` (`+3.72` to `+7.07` over `2B`). Direct `HI↔TE` translation beats 2-hop English pivoting by `+3.33`–`+4.19` macro `chrF++` at `1.60×` lower latency. The CPU router achieves `0.8389` macro-F1 across English, Hinglish, Hindi, and Telugu (`0` GPU VRAM), and the orchestrator achieves `0` unauthorized tool executions across 29 automated safety tests and 12 live GPU scenarios. We also report failure modes honestly—including `fncall` over-calling on irrelevant tools (`40.42%` completed no-call vs. `55.00%` for `2B`), `summarize` looping on long AMI meetings, Cochrane year hallucinations (`12.8%`), and weak `summarize` recall (`0.6309`) in the CPU router.

---

## 1. Introduction
- **Motivation:** Privacy-preserving local assistants on 8 GB consumer GPUs face a sharp tension between task breadth (tool use, summarization, rewriting, Indic translation) and parameter count.
- **Research Questions (`RQ1`–`RQ5`):**
  - **RQ1 (Memory):** GPU/CPU memory footprint of shared frozen `0.8B` + 4 `bf16` LoRAs + CPU router vs. untuned `2B`.
  - **RQ2 (Specialization vs. Scale):** Head-to-head comparison of `0.8B + LoRA` vs. untuned `0.8B` and untuned same-family `Qwen3.5-2B` on identical frozen test splits.
  - **RQ3 (Multilingual Indic Translation):** 6-direction `EN↔HI`, `EN↔TE`, `HI↔TE` quality and direct `HI↔TE` vs. 2-hop `HI→EN→TE` / `TE→EN→HI` pivoting.
  - **RQ4 (Routing & Safety Reliability):** Zero-VRAM CPU routing across English, Hinglish, Hindi, and Telugu, plus deterministic orchestration with `Unauthorized executions = 0`.
  - **RQ5 (System Trade-offs):** Measured latency, hot-swap cost, throughput, and paired bootstrap uncertainty on consumer Blackwell (`sm_120`) laptop hardware.
- **Framing:** Positioned transparently as a reproducible **empirical and systems study** integrating established building blocks (no premature novelty claims).

---

## 2. Related Work (All Verified in `docs/research/LITERATURE_REVIEW.md`)
- **Low-Rank Adaptation & Multi-Adapter Serving:** LoRA (Hu et al., 2021), QLoRA (Dettmers et al., 2023), Punica (Chen et al., 2023), S-LoRA (Sheng et al., 2023) — motivating a unified shared rank and target-module policy across adapters.
- **Hybrid Linear-Attention Backbones:** Gated Delta Networks (Yang et al., 2024) and Qwen3 Technical Report (Qwen Team, 2025) — explaining `Qwen3.5-0.8B`'s 18 Gated DeltaNet + 6 full-attention layers and non-thinking (`enable_thinking=False`) control.
- **Indic Machine Translation & Metrics:** Samanantar (Ramesh et al., 2021), IndicTrans2 / IN22 (Gala et al., 2023), NLLB / FLORES-200 (Costa-jussà et al., 2022), LaBSE (Feng et al., 2020), SacreBLEU (Post, 2018).
- **Lightweight Routing & Task Benchmarks:** Multilingual E5 (Wang et al., 2024), RouteLLM (Ong et al., 2024), DialogSum (Chen et al., 2021), BERTScore (Zhang et al., 2019), CoEdIT (Raheja et al., 2023), JFLEG (Napoles et al., 2017).
- **Prompt-Injection Defenses:** Spotlighting (Hines et al., 2024) and StruQ (Chen et al., 2024) — motivating two-layer defense (`<document_data>` delimiting + hard architectural privilege separation).

---

## 3. Methodology & System Design
- **Frozen Hybrid Backbone & Unified LoRA Policy:** `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForCausalLM`, `bf16`, `enable_thinking=False`); `r=16`, `lora_alpha=32`, `lora_dropout=0.05` across all 12 language-path linear suffixes (including Gated DeltaNet `in_proj_qkv/z/a/b`, `out_proj`), `1.418%` trainable params, completion-only loss masking, flat `bf16` parity verification (`372` tensors, `0.0` disabled logit diff).
- **Data Hygiene, Leakage Audits & Two-Stage Training:**
  - `fncall`: Native Qwen3.5 `<tool_call>` template (`21,942` rows, Glaive capped at `9.66%`).
  - `rewrite`: `v2.1` SFT (`45,921` rows, 8-gram decontaminated; JFLEG dev-supervision disclosed) + `v2.2` `dr_grpo` RLVR (`120` steps, `beta=0.02`).
  - `translate`: Quarantining noisy web corpora (`Samanantar`, `OPUS_WikiMatrix`, `BPCC/daily/massive/wiki`) in favor of 100% audited human `BPCC` (`48,000` rows, symmetric E5 + full-pool reciprocal top-1 + both-leg `HI↔TE` checks) + `v2.2` `dr_grpo` (`120` steps, `beta=0.03`).
  - `summarize`: Fixing AMI Faker-name clone leakage via 5-gram meeting clustering (`138` clusters, `0.0` train/test overlap) + source-aware head+tail truncation + conditional `rp=1.08` loop retry (`prompt_ignore_length`).
- **Zero-VRAM CPU Router & Deterministic Planner:** `multilingual-e5-small` + multi-output `LogisticRegression(alpha=0.05)` tuned strictly on template-group-disjoint validation; fixed 4-step priority order (`fncall → summarize → rewrite → translate`) + `disable_adapter()` base fallback.
- **Safety-Hardened Orchestrator & Single-GPU FIFO SSE Backend:** Strict allowlist + Pydantic v2 schemas, bounded retries (`<= 2`), `<document_data>` isolation with closing-tag neutralization, single-use confirmation tokens for write tools (`create_reminder`, `draft_email`), and serialized GPU worker thread.

---

## 4. Experimental Setup
- **Hardware:** Training on Colab L4 (22 GB) & A100-SXM4 (40 GB); all serving & evaluation locally on NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, Blackwell `sm_120`, `torch==2.11.0+cu128`).
- **Controlled Comparators:** Untuned `Qwen/Qwen3.5-0.8B` (`2fc06364...`) and untuned `Qwen/Qwen3.5-2B` (`15852e8c...`), identical `bf16` precision, `enable_thinking=False`, deterministic greedy decoding.
- **Frozen Benchmarks & Metric Signatures:** BFCL v4 single-turn subset (`1,240` rows) + When2Call MCQ (`3,652`) + Local Tools (`87`); ASSET (`359`), ParaDetox (`800`), JFLEG test (`747`), Cochrane@384 (`477`); IN22-Gen/Conv & FLORES+ (`600` balanced rows each across 6 directions); DialogSum (`1,500` rows / `499` dialogues), MeetingBank (`200`), leak-free AMI (`20`); CPU router test (`490` human-reviewed rows across EN/Hinglish/HI/TE). Exact `sacrebleu 2.6.0` and `rouge-score 0.1.2` signatures + source/pair-clustered paired bootstrap 95% CIs (`1,000` resamples, seed `42`).

---

## 5. Results (Strictly Grounded in `docs/research/RESULTS.md` & `docs/research/FNCALL.md`)
- **5.1 Memory & Integrity (`RQ1`):** `1,633.2 MB` loaded / `1,766.3 MB` peak allocated (`< 24.6%` of 7.71 GiB VRAM) vs. `3,620.8 MB` for untuned `2B` (`2.19×` savings); CPU router uses `0` bytes GPU VRAM and `+374.6 MB` CPU RSS; all 4 adapters pass `372`-tensor bit-exact disabled parity.
- **5.2 Specialization vs. Scale (`RQ2`):**
  - `fncall`: BFCL positive AST `84.30%` vs. `63.70%` (`0.8B`) / `73.90%` (`2B`); When2Call MCQ `60.46%` vs. `36.53%` / `36.99%`; Local Tools `100%` valid schema & `79.01%` exact normalized args. *Negative finding:* `40.42%` completed no-call on BFCL irrelevance (`142/240` false calls) vs. `55.00%` for `2B`, and `1/3` local clarification recall.
  - `rewrite`: `v2.2` GRPO beats `2B` on ASSET (`45.25` vs. `42.12`, CI `[+1.78, +4.44]`, exact-copy cut from `62.7%` → `4.5%`), ParaDetox (`67.04` vs. `45.78`, CI `[+19.34, +23.04]`), JFLEG (`58.92` vs. `57.18`; official `gleu.py` `60.73` vs. `59.21`), and Cochrane@384 ROUGE-L (`25.68` vs. `23.20`, CI `[+1.85, +3.12]`), while `2B` holds `+0.34` SARI on Cochrane@384.
  - `summarize`: Beats `2B` across DialogSum (`37.86` vs. `20.88` greedy, CI `[+15.87, +17.92]`), MeetingBank (`65.67` offline retry vs. `20.90`, CI `[+41.15, +48.17]`), and leak-free AMI (`23.32` offline retry vs. `19.38`, CI `[+2.00, +5.94]`).
- **5.3 Multilingual Translation & Direct vs. Pivot (`RQ3`):** Macro `chrF++` beats `2B` across IN22-Gen (`33.16` vs. `29.44`, CI `[+3.23, +4.93]`), IN22-Conv (`34.51` vs. `28.99`, CI `[+3.46, +6.04]`), and FLORES+ (`38.61` vs. `31.54`, CI `[+5.64, +7.61]`), with `99.8–100%` script compliance (driven strongly by `HI→TE`, where `2B` collapses to `3.28–4.77` `chrF++`, though `2B` still leads `EN→HI`). Direct `HI↔TE` beats 2-hop EN-pivot across every direction of every suite (`+3.19` to `+5.20` `chrF++`; CIs all positive) at `1.60×` lower single-request latency (`1,133.7 ms` vs. `1,816.2 ms`).
- **5.4 CPU Routing & Safety (`RQ4`):** `0.8389` macro-F1 / `71.02%` plan EM on `490` frozen prompts (`0.8146` Hinglish, `0.8640` Telugu script, `0.8752` Hindi; `97.09%` `general_chat` fallback recall; `20.70 ms` p50 latency). Automated safety suite `29/29` passed and live GPU E2E `12/12` passed with **`Unauthorized executions = 0`**.
- **5.5 System Latency & Trade-offs (`RQ5`):** `8.19 ms` p50 adapter hot-swap, `35.1–41.7 tok/s` (`bs=1` LoRA) vs. `60.4 tok/s` (`base` fallback), `0.89–1.98 s` live SSE end-to-end latency, `3.94 s` 3-adapter chained workflow.

---

## 6. Discussion, Limitations & Ethics
- **Data Quality > Corpus Size:** Quarantining noisy web bitext (`Samanantar`/`WikiMatrix`) and fixing AMI Faker-name leakage proved more impactful than scaling raw row counts.
- **RLVR (`dr_grpo`) on 0.8B Models:** Brief `120`-step GRPO polish broke exact-copy collapse on ASSET (`36.5% → 4.5%`) and boosted Indic translation without degrading base parity.
- **Honest Limitations:**
  1. `fncall` over-triggers on irrelevant tools (`40.42%` completed no-call) and needs hard negative / clarification-heavy fine-tuning.
  2. `rewrite` Cochrane@384 exhibits `9.0%` 5-gram repetition and `12.8%` source-absent years (`11.5%` absent from both source & reference) — **not suitable for clinical use**.
  3. `summarize` offline retry (`rp=1.08`) differs slightly in token budgets and acceptance rules from serving, AMI has only `20` held-out meetings with `15%` residual loops, and `MeetingBank` high ROUGE-L partially reflects extractive overlap (`81.40` on high-coverage vs. `54.41` on lower-coverage rows).
  4. CPU router `summarize` recall (`0.6309`) and 2-step multi-task EM (`48.28%`) leave room for improved multi-label calibration.
  5. Local `bs=1` decode uses PyTorch's reference `causal_conv1d` fallback; optional `vLLM --enable-lora` and 1-mixed-task LoRA ablation are explicitly deferred to **Future Work**.
  6. No formal blinded human evaluation was conducted; all scores are automatic metrics plus programmatic/spot-check audits.
- **Licensing & Academic Scope:** Several corpora (`DialogSum`, `JFLEG`, `BPCC`/`ILCI`) carry `CC BY-NC-SA` or research-only terms; trained adapters are strictly for non-commercial academic research.

---

## 7. Conclusion & Future Work
- Summary of empirical findings across `RQ1`–`RQ5` showing that four modular `20.69 MB` `bf16` LoRA adapters + a zero-VRAM CPU router deliver strong multi-task, multilingual performance inside `< 1.9 GB` VRAM on a consumer 8 GB laptop GPU with verified zero unauthorized tool executions.
- **Future Work:** (1) Matched 1-mixed-task LoRA vs. 4-separate-LoRAs interference ablation, (2) `vLLM --enable-lora` Blackwell `sm_120` serving benchmark, (3) hard-negative `fncall` abstention/clarification tuning and blinded bilingual/factual human evaluations, and (4) improved multi-label calibration for `summarize` routing.

---

## 8. References
All references are verified via arXiv API in [docs/research/LITERATURE_REVIEW.md](LITERATURE_REVIEW.md):
1. Hu et al. (2021) — *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv:2106.09685v2)
2. Dettmers et al. (2023) — *QLoRA: Efficient Finetuning of Quantized LLMs* (arXiv:2305.14314v1)
3. Chen et al. (2023) — *Punica: Multi-Tenant LoRA Serving* (arXiv:2310.18547v1)
4. Sheng et al. (2023) — *S-LoRA: Serving Thousands of Concurrent LoRA Adapters* (arXiv:2311.03285v3)
5. Yang et al. (2024) — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (arXiv:2412.06464v3)
6. Qwen Team (2025) — *Qwen3 Technical Report* (arXiv:2505.09388v1)
7. Ramesh et al. (2021) — *Samanantar* (arXiv:2104.05596v4)
8. Gala et al. (2023) — *IndicTrans2 / IN22* (arXiv:2305.16307v3)
9. NLLB Team / Costa-jussà et al. (2022) — *No Language Left Behind / FLORES-200* (arXiv:2207.04672v3)
10. Feng et al. (2020) — *LaBSE* (arXiv:2007.01852v2)
11. Post (2018) — *A Call for Clarity in Reporting BLEU Scores (SacreBLEU)* (arXiv:1804.08771v2)
12. Wang et al. (2024) — *Multilingual E5 Text Embeddings* (arXiv:2402.05672v1)
13. Ong et al. (2024) — *RouteLLM* (arXiv:2406.18665v4)
14. Chen et al. (2021) — *DialogSum* (arXiv:2105.06762v4)
15. Zhang et al. (2019) — *BERTScore* (arXiv:1904.09675v3)
16. Raheja et al. (2023) — *CoEdIT* (arXiv:2305.09857v2)
17. Napoles et al. (2017) — *JFLEG* (arXiv:1702.04066v1)
18. Hines et al. (2024) — *Defending Against Indirect Prompt Injection Attacks With Spotlighting* (arXiv:2403.14720v1)
19. Chen et al. (2024) — *StruQ: Defending Against Prompt Injection with Structured Queries* (arXiv:2402.06363v2)
