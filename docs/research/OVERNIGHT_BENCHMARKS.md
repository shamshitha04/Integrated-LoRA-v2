# Overnight vLLM Transfer, Reasoning-Mode & Multi-Adapter Benchmarks

**Run Date:** 2026-12-27 (`~00:05–05:30 IST`, `~4.5 h` unattended local GPU runtime)  
**Serving Engine:** `vLLM 0.35.0` (`.venv_vllm`, `torch 2.14.0+cu130`, Blackwell `sm_120a` CuTe-DSL + Punica SGMV LoRA kernels) on local **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)**  
**Throughput Observed:** `0.8B + 4 LoRAs` averaged **`1,107 tok/s`** (`273–1,939 tok/s`, `4.2–4.9 GB` VRAM, `~70°C`); `Qwen3.5-2B` averaged **`373–599 tok/s`** (`6.2 GB` VRAM, `~70°C`)  
**Total Completed Runs:** **208 benchmark runs** (`49` BFCL official AST runs + `159` non-BFCL runs) across **27 frozen, seeded (`seed=42`) datasets**  
**Artifacts:** Raw predictions in `runs/overnight_benchmarks_v1/predictions/`, dataset manifest in `runs/overnight_benchmarks_v1/datasets/manifest.json`, complete scores & paired bootstrap 95% CIs in `runs/overnight_benchmarks_v1/all_scores.json`, `runs/overnight_benchmarks_v1/bfcl_scores.json`, and full trace-audit digest in `runs/overnight_benchmarks_v1/audit_digest.md`.

---

## Executive Summary — Answering Your Four Questions

1. **Do adapter gains transfer to unseen OOD benchmarks?** **Yes — strongly for domain-aligned tasks, with sharp boundary conditions:**
   - **`fncall` → Cross-Language & Live BFCL (8 new categories):** Transfers strongly to **Java (`41.0%` vs `23.0%` 0.8B / `24.0%` 2B)**, **JavaScript (`36.0%` vs `14.0%` 0.8B / `20.0%` 2B)**, and **BFCL `live_irrelevance` (`86.0%` vs `69.3%` 0.8B / `62.7%` 2B)**, lifting the 8-category macro from `50.61% → 55.38%` (matching `2B` base at `55.68%`).
   - **`fncall` → Tool-Augmented GSM8K (Negative Transfer!):** Offering a real Python calculator tool causes `fncall` to invoke it on **`99.0%`** of math problems (`90.9%` valid expressions), **yet drops GSM8K accuracy from `56.67%` (`0.8B` base CoT) to `20.33%` (`-36.3 pp`, 95% CI `[-43.0, -30.0]`)**. Single-turn tool SFT makes the adapter fire premature tool calls (including algebraic strings with variables like `2 * Brooke + 28 = 28`) instead of decomposing multi-step word problems first.
   - **`summarize` → OOD Summarization:** Transfers strongly to chat dialogues (**SAMSum `34.59` ROUGE-L vs `26.15` 0.8B / `26.49` 2B**, `+8.44`, 95% CI `[+6.85, +10.12]`) and moderately to news highlights (**CNN/DailyMail `22.44` vs `18.79` 0.8B / `19.18` 2B**), but **underperforms on long legislative bills (BillSum `22.85` vs `29.77` 0.8B)** due to over-compression (`69.5` words vs `170.3`) and `18%` 5-gram loops.
   - **`rewrite` → OOD Simplification:** Transfers cleanly to zero-overlap **TurkCorpus (`42.06` SARI vs `34.95` 0.8B**, exact-copy rate slashed `44.6% → 5.3%`; near `2B` base `43.06`), while reproducing its strong wins over `2B` on **ASSET (`45.01` vs `41.94`)** and **JFLEG (`60.25` GLEU vs `59.16`)**.
   - **`translate` → OOD 2024 News/Social/Literary/Speech (`WMT24++`):** Strong transfer on **`EN→HI` (`25.48` vs `18.66` 0.8B, `+6.10` sent-chrF++, CI `[+5.08, +7.19]`)** and massive transfer on **`EN→TE` (`24.71` vs `5.66` 0.8B, `+17.87`, CI `[+16.28, +19.32]`, beating `2B` base `23.25` with `98.25%` vs `89.0%` script accuracy)** across all four domains.

2. **What happens when turning reasoning (`enable_thinking=True`) ON?** **A striking divergence between tool/MCQ prompts vs. open-ended text generation:**
   - **Open-ended generation (`SAMSum`, `ASSET`, `FLORES+`, no-tool `GSM8K`/`MGSM-TE`) collapses under `1,024–1,536` token budgets** — for **both** `0.8B` base (`0%` `</think>` closure) and `2B` base (`0–5.6%` closure) — **even with Qwen3.5's recommended sampling (`temp=0.6, top_p=0.95, presence_penalty=1.5`)** and **even after removing `<document_data>` system prompts** (`0.0%` closure on 30-row plain diagnostic). Trace inspection shows endless multi-draft self-revision (`Draft 1... Draft 2... Draft 3... Wait...`) hitting `finish_reason="length"`.
   - **Structured tool-calling & MCQ prompts DO close `</think>` (`70–100%`):**
     - On **`Qwen3.5-2B`**, `enable_thinking=True` is a **massive win**: BFCL Python jumps **`74.09% → 85.91% (+11.82 pp)`**, When2Call triplet accuracy jumps **`7.0% → 39.0% (+32.0 pp)`**, Tool-GSM8K jumps **`65.0% → 74.67% (+9.67 pp, CI [+3.33, +16.0])`**, and Tool-MGSM-TE jumps **`23.6% → 39.6% (+16.0 pp)`**.
     - On **`0.8B + fncall`**, `enable_thinking=True` **helps ARC-Challenge (`44.67% → 64.0%` greedy / `66.67%` sampled, `96.7%` closed, beating `2B` `50.0%`!)** and **MMLU (`17.0% → 36.0%`)**, because its concise SFT prior regularizes `<think>` length — **but HURTS tool calling** (`BFCL Python 72.7% → 62.7%`, `Java 41% → 26%`, `When2Call 43% → 6%`), because thinking overrides its SFT-calibrated abstention behavior.
     - **Recommendation:** Keep **`enable_thinking=False` for all 4 `0.8B` LoRA adapters** in production; only enable thinking selectively for `2B` (or a future reasoning-distilled adapter) on tool-augmented math / complex tool selection.

3. **Do 2+ adapter compositions beat single adapters and `Qwen3.5-2B`?** **YES on 3 cross-lingual benchmarks; NO on 2 same-language/noisy chains:**
   - **WIN #1 — `CrossSum-IN` (`summarize → translate`, 2 adapters):** On BBC English→Hindi (`n=250`) and English→Telugu (`n=212`), `summarize → translate` achieves **`17.34` chrF++ HI** (`+7.91` vs `0.8B` direct, CI `[+6.95, +8.88]`; statistically tied with `2B` `17.49`) and **`17.33` chrF++ TE** (`+16.28` vs `0.8B` direct `0.99`, CI `[+15.66, +16.87]`, **significantly beating `Qwen3.5-2B` `16.44`**, CI `[+0.42, +1.98]`, with `100%` script accuracy and `10–22%` cap vs `72–93%` cap on `2B`). Adding a 3rd adapter (`summarize → rewrite → translate`) **significantly hurts** (`-0.83` HI, `-0.92` TE).
   - **WIN #2 — `MGSM-TE` (`translate → base_08b` CoT, 1 adapter + `disable_adapter()`):** On 250 real human Telugu math problems, translating TE→EN with `translate` LoRA and switching to frozen `0.8B` base CoT **more than doubles `0.8B` direct (`10.0% → 22.0%` EM, `+12.0 pp`, CI `[+6.4, +18.0]`)** and edges past `Qwen3.5-2B` direct (`20.0%`). Chaining `translate → fncall (tool)` fails (`10.8%`) due to `fncall`'s math negative transfer.
   - **WIN #3 — `Multilingual BFCL` (`translate → fncall`, 2 adapters, synthetic HI/TE queries):** Beats single-adapter and `2B` direct on Hindi (**`44.55%`** vs `35.45%` `fncall` direct / `25.91%` `0.8B` / `35.91%` `2B`) and matches/beats on Telugu (**`35.00%`** vs `34.55%` `fncall` / `17.27%` `0.8B` / `26.82%` `2B`), restoring irrelevance abstention (`13.3% → 46.7%` HI).
   - **NEGATIVE #1 — Lay Summarization (`summarize → rewrite`):** Significantly **hurts ROUGE-L** on Cochrane (`-2.89`, CI `[-3.75, -2.08]`) and BillSum (`-1.71`, CI `[-2.29, -1.17]`) via double compression (`87` / `65` words).
   - **NEGATIVE #2 — Noisy-JFLEG Translation (`rewrite → translate`):** No meaningful gain over `translate` alone (`bt_chrf` `45.96` vs `45.69` HI; `35.62` vs `35.88` TE); `translate` is already resilient to mild grammar noise.

4. **Contamination & Data Integrity:** All new datasets were audited against `data/v2/*/train*.jsonl` and `val*.jsonl`: **0 exact overlaps** on `simple_java`, `simple_javascript`, `live_simple`, `live_multiple`, `live_parallel`, `live_parallel_multiple`, `live_relevance`, `turkcorpus_359`, `samsum`, `xsum`, `cnndm`, `billsum`, `wmt24pp`, `crosssum_in`, `mgsm_te`, `gsm8k`, `arc_challenge`, and `mmlu`, and **1/300 overlap** on `bfcl_live_irrelevance` (reported both full and zero-overlap).

---

## Track 1 — Cross-Benchmark Transfer (`enable_thinking=False`)

### 1.1 `fncall` → BFCL v4 Extended Categories (8 New Categories, Official AST Checker)

All categories scored in `.hf_cache/bfcl-env` (`bfcl-eval==2026.3.23`) with `Language.PYTHON`, `Language.JAVA`, and `Language.JAVASCRIPT`.

| BFCL v4 Category | Lang | N | Overlap | `0.8B` Base | **`0.8B` `fncall`** | `2B` Base | `fncall − 0.8B` | `fncall − 2B` |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `simple_java` | Java | 100 | 0 | `23.00%` | **`41.00%`** | `24.00%` | **`+18.00 pp`** | **`+17.00 pp`** |
| `simple_javascript` | JS | 50 | 0 | `14.00%` | **`36.00%`** | `20.00%` | **`+22.00 pp`** | **`+16.00 pp`** |
| `live_simple` | Py | 258 | 0 | `56.59%` | `60.85%` | **`72.09%`** | `+4.26 pp` | `-11.24 pp` |
| `live_multiple` | Py | 300 | 0 | `60.67%` | `56.67%` | **`75.00%`** | `-4.00 pp` | `-18.33 pp` |
| `live_parallel` | Py | 16 | 0 | `62.50%` | `62.50%` | `62.50%` | `0.00 pp` | `0.00 pp` |
| `live_parallel_multiple` | Py | 24 | 0 | **`50.00%`** | **`50.00%`** | `41.67%` | `0.00 pp` | `+8.33 pp` |
| `live_irrelevance` *(strict / lenient)* | Py | 300 | 1* | `69.33%` / `77.00%` | **`86.00%` / `86.00%`** | `62.67%` / `68.33%` | **`+16.67 pp`** | **`+23.33 pp`** |
| `live_relevance` | Py | 16 | 0 | `68.75%` | `50.00%` | **`87.50%`** | `-18.75 pp` | `-37.50 pp` |
| **8-Category Macro (Strict / Lenient)** | — | **1,064** | **1** | `50.61%` / `51.56%` | **`55.38%` / `55.38%`** | **`55.68%` / `56.39%`** | **`+4.77 pp`** | `-0.30 pp` |

*\*Zero-overlap `live_irrelevance` (`n=299`): `0.8B` `69.23%`, `fncall` **`85.95%`**, `2B` `62.54%`.*

**Key Insight:** Despite being trained primarily on Python-style tool schemas, `fncall` generalizes strongly to **Java (`+18 pp`)** and **JavaScript (`+22 pp`)** and sharply outperforms both `0.8B` and `2B` on **`live_irrelevance` (`86.0%`)** (unlike non-live BFCL `irrelevance`, where `fncall` over-called). On multi-function real-world user queries (`live_multiple`, `live_simple`), `2B`'s larger backbone retains a `+11`–`+18 pp` edge.

---

### 1.2 `fncall` → Tool-Augmented GSM8K (`openai/gsm8k` test, `n = 300`, Multi-Turn Live Calculator)

Models were given a sandboxed Python `calculate(expression)` tool (up to 4 tool turns).

| Configuration | `think=False` EM | `think=False` Tool Used | Valid Calls | `think=True` EM | Paired 95% CI vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `0.8B` Base (no tool) | `56.67%` | `0.0%` | — | `1.33%`* | Reference (`0.8B` CoT) |
| `0.8B` Base + Calculator | `51.67%` | `0.0%` | — | `46.00%` | Offering tool never triggered at `t=0` |
| **`0.8B` `fncall` + Calculator** | **`20.33%`** | **`99.0%`** (`1,124` calls) | `90.93%` | `0.33%` | **`-36.33 pp` `[-43.0, -30.0]` vs `0.8B` no-tool** |
| `2B` Base (no tool) | `72.00%` | `0.0%` | — | `20.00%`* | Reference (`2B` CoT) |
| **`2B` Base + Calculator** | `65.00%` | `2.3%` (`9` calls) | `100.0%` | **`74.67%`** | **`+9.67 pp` `[+3.33, +16.0]` (`t=1` vs `t=0`)** |

*\*`base_08b_notool` (`98.7%` cap) and `base_2b_notool` (`79.3%` cap) exhausted the 1,536-token budget before closing `</think>`.*

**Why `fncall` failed on Tool-GSM8K (Negative Transfer Finding):**
- `fncall` eagerly invokes the tool (`99%` of questions, avg `3.75` calls/question), proving tool-calling skill transfers cleanly to an unseen math schema.
- However, because `fncall` was trained on single-turn API dispatch rather than interleaved CoT+tool reasoning, it skips word-problem setup, passes unparsed equations (`2 * Brooke + 28 = 28`, ~`9%` syntax errors), and struggles to synthesize tool outputs across multi-step arithmetic.
- Conversely, **`Qwen3.5-2B` + Calculator + `think=True`** achieves the **highest GSM8K score overall (`74.67%`, `281/300` tool calls)** — showing that tool-use helps math **only when paired with multi-step reasoning**.

---

### 1.3 `summarize` → Out-of-Domain Summarization (4 Unseen Benchmarks)

| Benchmark (`N`) | Domain | Model | ROUGE-1 | ROUGE-2 | **ROUGE-L** | `dup5%` ↓ | `hit_cap%` ↓ | Mean Words |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`SAMSum`** (`300`) | Messenger chat | `0.8B` Base | `34.79` | `12.03` | `26.15` | `0.0%` | `1.0%` | `52.7` |
| | | **`0.8B` `summarize`** | **`42.40`** | **`16.67`** | **`34.59`** | `0.0%` | `0.0%` | `17.3` |
| | | `2B` Base | `35.65` | `13.15` | `26.49` | `0.0%` | `1.0%` | `53.6` |
| **`CNN/DM`** (`300`) | News highlights | `0.8B` Base | `29.20` | `11.48` | `18.79` | `0.7%` | `24.7%` | `131.0` |
| | | **`0.8B` `summarize`** | **`33.02`** | **`12.78`** | **`22.44`** | `5.0%` | `6.0%` | `59.7` |
| | | `2B` Base | `30.18` | `11.39` | `19.18` | `0.3%` | `25.3%` | `123.2` |
| **`XSum`** (`300`) | 1-sent news | `0.8B` Base | `23.52` | `4.48` | `16.07` | `0.0%` | `0.0%` | `36.8` |
| | | `0.8B` `summarize` | `21.33` | `3.57` | `15.37` | `0.7%` | `0.3%` | `25.6` |
| | | **`2B` Base** | **`24.85`** | **`5.30`** | **`17.52`** | `0.0%` | `0.3%` | `39.2` |
| **`BillSum`** (`200`) | Legislative bills | `0.8B` Base | `47.49` | `22.42` | `29.77` | `8.5%` | `63.0%` | `170.3` |
| | | `0.8B` `summarize` | `31.96` | `15.68` | `22.85` | `18.0%` | `14.0%` | `69.5` |
| | | **`2B` Base** | **`47.70`** | **`22.92`** | **`30.28`** | `1.5%` | `84.0%` | `174.4` |

- **Paired 95% CIs (`SAMSum` ROUGE-L):** `summarize` beats `0.8B` by **`+8.44` `[+6.85, +10.12]`** and beats `2B` by **`+8.10` `[+6.36, +9.87]`** — huge transfer to OOD dialogue summarization.
- **Boundary condition:** On long legislative bills (`BillSum`), `summarize` over-compresses (`69.5` words vs `170`+ reference length) and repeats 5-grams (`18%`), losing `-6.9` ROUGE-L to `0.8B` base.

---

### 1.4 `rewrite` → OOD Simplification (`TurkCorpus`, 0 Train Overlap) + `ASSET` / `JFLEG`

| Benchmark (`N`) | Model | **SARI** ↑ | GLEU ↑ | ROUGE-L | Exact Copy ↓ | FK Grade ↓ | `dup5%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TurkCorpus`** (`359`, 8 refs, **OOD**) | `0.8B` Base | `34.95` | — | `80.80` | `44.57%` | `10.38` | `0.0%` |
| | **`0.8B` `rewrite`** | **`42.06`** | — | `74.89` | **`5.29%`** | **`8.80`** | `0.0%` |
| | **`2B` Base** | **`43.06`** | — | `76.43` | `10.86%` | `10.16` | `0.0%` |
| **`ASSET`** (`359`, 10 refs) | `0.8B` Base | `29.97` | — | `90.53` | `63.51%` | `11.57` | `0.0%` |
| | **`0.8B` `rewrite`** | **`45.01`** | — | `85.45` | **`4.46%`** | **`9.60`** | `0.0%` |
| | `2B` Base | `41.94` | — | `84.03` | `13.37%` | `11.01` | `0.0%` |
| **`JFLEG`** (`300`, 4 refs) | `0.8B` Base | `55.99` | `55.00` | `94.32` | `0.0%` | `8.15` | `0.0%` |
| | **`0.8B` `rewrite`** | **`61.82`** | **`60.25`** | **`95.38`** | `0.0%` | `8.11` | `0.0%` |
| | `2B` Base | `60.52` | `59.16` | `93.81` | `0.0%` | `8.29` | `0.0%` |

- `rewrite` transfers strongly to zero-overlap `TurkCorpus` (`+7.11` SARI over `0.8B`, cutting exact copying from `44.6% → 5.3%` and lowering Flesch-Kincaid reading grade by `1.58` grade levels; statistically indistinguishable from `2B` base at `-1.00`, 95% CI `[-3.42, +2.77]`).

---

### 1.5 `translate` → OOD 2024 Translation (`WMT24++`) & 6-Direction `FLORES+`

| Benchmark (`N`) | Model | **chrF++** | spBLEU | Script OK | Digit Fid. | `dup5%` ↓ | Literary / News / Social / Speech (`chrF++`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WMT24++ EN→HI`** (`400`) | `0.8B` Base | `18.66` | `4.08` | `84.5%` | `61.2%` | `13.8%` | `18.2 / 16.1 / 18.7 / 22.2` |
| | **`0.8B` `translate`** | **`25.48`** | `7.14` | **`97.3%`** | **`87.4%`** | `6.8%` | `21.9 / 25.3 / 24.8 / 30.3` |
| | **`2B` Base** | **`28.40`** | **`9.84`** | `92.5%` | `82.5%` | `4.0%` | `26.8 / 27.5 / 26.4 / 33.2` |
| **`WMT24++ EN→TE`** (`400`) | `0.8B` Base | `5.66` | `1.28` | `35.8%` | `57.3%` | `40.3%` | `4.3 / 5.7 / 8.6 / 4.3` |
| | **`0.8B` `translate`** | **`24.71`** | **`6.46`** | **`98.3%`** | **`81.6%`** | **`11.8%`** | `22.4 / 25.2 / 25.8 / 25.7` |
| | `2B` Base | `23.25` | `6.33` | `89.0%` | `65.1%` | `15.0%` | `20.8 / 20.8 / 25.9 / 26.4` |
| **`FLORES+ 6-Dir`** (`180`) | `0.8B` Base | `18.15` *(macro)* | `6.70` | `55.6%` | `83.3%` | `10.0%` | `HI→TE: 0.57`, `TE→HI: 0.94` |
| | **`0.8B` `translate`** | **`36.21`** *(macro)* | **`14.27`** | **`100.0%`** | **`95.8%`** | **`3.9%`** | **`HI→TE: 28.69`**, **`TE→HI: 29.07`** |
| | `2B` Base | `30.95` *(macro)* | `13.22` | `82.8%` | `87.5%` | `5.0%` | `HI→TE: 6.25`, `TE→HI: 26.83` |

- **Paired 95% CIs (`WMT24++` sent-chrF++):** `translate` beats `0.8B` by **`+6.10` `[+5.08, +7.19]`** on `EN→HI` and **`+17.87` `[+16.28, +19.32]`** on `EN→TE` (and leads `2B` by `+1.30`, CI `[-0.22, +2.64]`, with `+9.25 pp` higher script accuracy and `+16.5 pp` higher digit fidelity!).

---

### 1.6 Collateral Damage / General Knowledge Check (`ARC-Challenge` & `MMLU`)

| Model | `ARC-C` `think=0` (`n=300`) | `ARC-C` `unparsed%` | `ARC-C` `think=1` (`n=150`) | `ARC-C` `think=1s` (`n=150`) | `MMLU` `think=0` (`n=300`) | `MMLU` `think=1` (`n=150`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.8B` Base | `24.33%` | `33.67%`* | `25.33%` *(28% closed)* | `18.00%` *(21% closed)* | `16.33%` | `6.67%` *(8% closed)* |
| `0.8B` `fncall` | `44.67%` | `31.33%` | `64.00%` *(83% closed)* | **`66.67%`** *(97% closed)* | `17.00%` | **`36.00%`** *(64% closed)* |
| `0.8B` `summarize` | `45.00%` | `2.33%` | `52.00%` *(61% closed)* | `41.33%` *(57% closed)* | `29.33%` | **`36.00%`** *(43% closed)* |
| `0.8B` `rewrite` | **`62.67%`** | **`0.00%`** | `28.67%` *(36% closed)* | `20.67%` *(26% closed)* | `42.33%` | `19.33%` *(28% closed)* |
| `0.8B` `translate` | `59.33%` | `0.33%` | `27.33%` *(32% closed)* | `51.33%` *(61% closed)* | **`46.67%`** | `12.67%` *(17% closed)* |
| `2B` Base | `24.67%` | `27.00%`* | `48.67%` *(56% closed)* | `50.00%` *(56% closed)* | `14.67%` | `21.33%` *(33% closed)* |

*\*Important methodological caveat caught during trace auditing:* At `think=0` (`max_tokens=128`), untuned `0.8B` and `2B` wrote verbose step-by-step explanations and hit the 128-token cap before emitting `Answer: <LETTER>` (`27–34%` unparsed, and fallback letter extraction on truncated prose penalized them further). In contrast, `rewrite` and `translate` inherited strong zero-preamble conciseness (`0.0–0.3%` unparsed), cleanly revealing the underlying `0.8B` knowledge (~`60–63%` ARC-C, `42–47%` MMLU) with **no catastrophic forgetting**. Even more strikingly, **`fncall` + sampled thinking (`96.7%` closed) reached `66.67%` on ARC-C**, though trace inspection caught occasional `When2Call`-style refusals on physics items (*"Apologies, I'm unable to perform calculations..."*) — reinforcing why `disable_adapter()` routing remains the cleanest policy for general chat.

---

## Track 2 — Reasoning Mode (`enable_thinking=False` vs. Greedy `think=1` vs. Sampled `think=1s`)

Sampled thinking used Qwen3.5's recommended decoding parameters: `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.5`, `seed=42`, `max_tokens=1280–1536`.

### 2.1 Tool Calling & Reasoning Benchmarks (Where `</think>` Closures Succeed)

| Benchmark | Model | `think=0` | `think=1` (Greedy) | `think=1s` (Sampled) | `think=1` / `1s` Closed % | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`BFCL Python`** (`220`) | `0.8B` Base | `65.00%` | `69.55%` | `69.55%` | `96.4%` / `99.1%` | **+4.55 pp** |
| | `0.8B` `fncall` | **`72.73%`** | `62.73%` | `61.36%` | `88.6%` / `83.2%` | **−10.0 pp (hurts)** |
| | `2B` Base | `74.09%` | **`85.91%`** | `82.27%` | `100%` / `100%` | **+11.82 pp (big win)** |
| **`BFCL Java`** (`100`) | `0.8B` Base | `23.00%` | `29.00%` | — | `99.0%` | +6.0 pp |
| | `0.8B` `fncall` | **`41.00%`** | `26.00%` | — | `74.0%` | **−15.0 pp (hurts)** |
| | `2B` Base | `24.00%` | `35.00%` | — | `100%` | +11.0 pp |
| **`BFCL JavaScript`** (`50`) | `0.8B` Base | `14.00%` | `24.00%` | — | `98.0%` | +10.0 pp |
| | `0.8B` `fncall` | **`36.00%`** | `24.00%` | — | `70.0%` | **−12.0 pp (hurts)** |
| | `2B` Base | `20.00%` | `28.00%` | — | `100%` | +8.0 pp |
| **`When2Call`** (`300`, All-3) | `0.8B` Base | `14.0%` | `10.0%` | `7.0%` | `95.0%` / `99.7%` | Slight drop |
| | `0.8B` `fncall` | **`43.0%`** | `6.0%` | `7.0%` | `98.3%` / `93.3%` | **−37.0 pp (breaks abstention)** |
| | `2B` Base | `7.0%` | **`39.0%`** | `31.0%` | `100%` / `100%` | **+32.0 pp (huge win)** |

### 2.2 Open-Ended Generation Benchmarks (Where `</think>` Exhausts the Token Budget)

| Benchmark | Model | `think=0` | `think=1` (Greedy) | `think=1s` (Sampled) | `think=1` / `1s` Closed % |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`SAMSum`** (`150` RL) | `0.8B` Base / `2B` Base | `26.15` / `26.49` | `0.00` / `0.00` | `0.25` / `0.55` | `0–1.3%` / `0–2.0%` |
| | `0.8B` `summarize` | **`34.59`** | `24.36` | `22.94` | `72.7%` / `69.3%` |
| **`ASSET`** (`150` SARI) | `0.8B` Base / `2B` Base | `29.97` / `41.94` | `17.53` / `17.62` | `17.41` / `17.41` | `0–0.5%` / `0–0.5%` |
| | `0.8B` `rewrite` | **`45.01`** | `17.61` | `17.80` | `0.5%` / `2.0%` |
| **`FLORES+ 6-Dir`** (`180`) | `0.8B` Base / `2B` Base | `17.90` / `31.00` | `0.00` / `0.00` | `0.00` / `0.00` | `0%` / `0%` |
| | `0.8B` `translate` | **`36.22`** | `10.56` *(−27.96 CI)* | `12.81` *(−25.70 CI)* | `17.8%` / `22.8%` |

### 2.3 Root-Cause Trace Audit of `</think>` Non-Termination

1. **Not just a greedy-decoding bug and not caused by `<document_data>`:** Even with Qwen3.5's recommended sampling (`temp=0.6, top_p=0.95, presence_penalty=1.5`) AND even on our 30-row plain-prompt diagnostic (`"Simplify this sentence so it is easier to read:"` without `<document_data>`), `0.8B` base still hit **`0.0%` closure / `100%` token cap at `1,536` tokens** (`rewrite` closed `26.7%`).
2. **Exact mechanism observed in raw traces:** On open-ended text editing/summarization/translation, both `0.8B` and `2B` base enter verbose multi-draft self-revision blocks (`"Draft 1... Draft 2... Draft 3... Draft 4... Wait, 'which' vs 'where'..."`, `~5,300` chars) and exhaust `1,280–1,536` tokens before emitting `</think>`.
3. **Why tool prompts act as a termination anchor:** When `tools=` schemas are present (`BFCL`, `When2Call`, `Tool-GSM8K`, `Tool-MGSM`), the model has a concrete next action (`<tool_call>`), producing short `80–300` char thoughts and `95–100%` closure! Similarly, `fncall` and `summarize` adapters' concise SFT length priors helped them close `</think>` on `61–97%` of `ARC-C` and `SAMSum` prompts where the frozen base failed (`0–28%`).

---

## Track 3 — Multi-Adapter Compositional Benchmarks (2+ Adapters Chained)

### 3.1 `CrossSum-IN` Cross-Lingual Summarization (`summarize` + `translate` [+ `rewrite`])

Real BBC English news articles → human Hindi (`n=250`) and Telugu (`n=212`) summaries (`google/IndicGenBench_crosssum_in`, 100% OOD).

| Pipeline | Adapters | `EN→HI` chrF++ | `EN→HI` Script OK / Cap / `dup5` | `EN→TE` chrF++ | `EN→TE` Script OK / Cap / `dup5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.8B` Base Direct | `0` | `9.51` | `70.4%` / `74.4%` / `56.4%` | `0.99` | `6.6%` / `66.5%` / `48.6%` |
| `0.8B` `summarize` Direct | `1` | `0.54` *(outputs EN)* | `0.0%` / `28.4%` / `3.6%` | `0.79` *(outputs EN)* | `0.0%` / `25.5%` / `4.7%` |
| **`summarize → translate`** | **`2`** | **`17.34`** | **`100.0%` / `10.4%` / `10.8%`** | **`17.33`** | **`100.0%` / `21.7%` / `13.2%`** |
| `summarize → rewrite → translate` | `3` | `16.44` | `99.6%` / `8.0%` / `8.8%` | `16.42` | `100.0%` / `15.6%` / `9.0%` |
| `2B` Base Direct | `0 (2B)` | `17.49` | `96.8%` / `72.0%` / `19.6%` | `16.44` | `97.2%` / `93.4%` / `33.5%` |

- **Paired 95% CIs (`summarize → translate`):**
  - `EN→HI`: **`+7.91` `[+6.95, +8.88]` vs `0.8B` direct**; statistically tied with `2B` (`+0.30` `[-0.47, +1.07]`) while slashing token-cap truncation `72.0% → 10.4%`.
  - `EN→TE`: **`+16.28` `[+15.66, +16.87]` vs `0.8B` direct** and **statistically beats `Qwen3.5-2B` (`+1.19` `[+0.42, +1.98]`)** while slashing token-cap truncation `93.4% → 21.7%` and 5-gram loops `33.5% → 13.2%`.
  - **3-adapter penalty:** Adding `rewrite` (`sum → rew → trans`) significantly hurts both HI (`-0.83` `[-1.30, -0.36]`) and TE (`-0.92` `[-1.47, -0.38]`) via over-compression.
  - **Honest trace-audit caveat:** Manual inspection of 5 `EN→HI` outputs shows fluent script compliance (`100%`) and strong topic capture, but noticeable entity transliteration errors and awkward idioms (consistent with `17.3` chrF++ on abstractive BBC news).

---

### 3.2 `MGSM-TE` Multilingual Math (`juletxara/mgsm`, ALL `250` Human Telugu Problems)

| Pipeline | Adapters | `think=0` EM | `think=1` EM | `think=1s` EM | Paired 95% CI |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `0.8B` Base Direct (Telugu) | `0` | `10.00%` | `0.00%`* | `0.00%`* | Baseline |
| `0.8B` Base Direct + Calculator | `0` | `7.20%` | `8.80%` | — | — |
| `0.8B` `fncall` Direct + Calculator | `1` | `9.60%` | `9.20%` | — | — |
| **`translate (TE→EN) → 0.8B Base CoT`** | **`1 + base`** | **`22.00%`** | `0.00%`* | `0.40%`* | **`+12.0 pp` `[+6.4, +18.0]` vs `0.8B` direct** |
| `translate (TE→EN) → fncall` + Calc | `2` | `10.80%` | `0.00%` | — | `+0.8 pp` `[-4.4, +6.0]` (hurt by `fncall` math bias) |
| `2B` Base Direct (Telugu) | `0 (2B)` | `20.00%` | `0.80%`* | `2.40%`* | — |
| **`2B` Base Direct + Calculator** | `0 (2B)` | `23.60%` | **`39.60%`** | — | **`+38.8 pp` `[+32.8, +44.8]` vs `2B` no-tool `t=1`** |

*\*Unclosed `</think>` (`0–5.6%` closure) caused near-zero scores without tools.*

**Key Insight:** On `0.8B`, our architecture's **hot-swap + `disable_adapter()` fallback** (`translate` TE→EN → frozen `0.8B` base CoT) **more than doubles accuracy (`10% → 22%`) and beats `Qwen3.5-2B` direct (`20%`)** on genuine human Telugu math!

---

### 3.3 Multilingual Function Calling (`translate` + `fncall` on HI & TE BFCL, `n = 220`)

*Caveat:* User prompts were machine-translated from the 220-row BFCL Python slice (`simple_python` 60, `multiple` 50, `parallel` 50, `irrelevance` 60) via `translate` LoRA (synthetic stress test; Telugu round-trip translations had higher lexical noise).

| Pipeline | Adapters | `HI` Strict (Lenient) | `HI` Irrel / Simple / Mult / Par | `TE` Strict (Lenient) | `TE` Irrel / Simple / Mult / Par |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.8B` Base Direct | `0` | `25.91%` (`35.45%`) | `58.3 / 10.0 / 30.0 / 2.0` | `17.27%` (`30.91%`) | `48.3 / 8.3 / 8.0 / 0.0` |
| `0.8B` `fncall` Direct | `1` | `35.45%` (`35.45%`) | `13.3 / 38.3 / 54.0 / 40.0` | `34.55%` (`34.55%`) | `31.7 / 40.0 / 42.0 / 24.0` |
| **`translate → fncall`** | **`2`** | **`44.55%`** (`44.55%`) | **`46.7 / 43.3 / 48.0 / 40.0`** | **`35.00%`** (`35.00%`) | **`48.3 / 35.0 / 36.0 / 18.0`** |
| `2B` Base Direct | `0 (2B)` | `35.91%` (`42.27%`) | `48.3 / 35.0 / 48.0 / 10.0` | `26.82%` (`38.64%`) | `40.0 / 23.3 / 36.0 / 6.0` |

**Key Insight:** On Hindi queries, chaining `translate → fncall` lifts strict BFCL accuracy by **`+18.64 pp` over `0.8B` base**, **`+9.10 pp` over `fncall` alone**, and **`+8.64 pp` over `Qwen3.5-2B` direct**, largely by restoring `irrelevance` abstention (`13.3% → 46.7%`) and keeping tool arguments in clean English.

---

### 3.4 Negative Compositional Results (Where Chaining Adapters Did NOT Help)

1. **Lay / Plain-Language Summarization (`summarize → rewrite`, `Cochrane` `n=200` & `BillSum` `n=200`):**

| Benchmark | Config | ROUGE-L | SARI | FK Grade ↓ | Words | `dup5%` | `halluc_year%` |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| **`Cochrane`** (`200`) | `0.8B` Base Direct | `22.01` | **`40.89`** | `13.66` | `178.0` | `7.0%` | `0.0%` |
| | `summarize` Only | `21.83` | `38.04` | `13.98` | `128.1` | `12.0%` | `0.0%` |
| | **`rewrite` Only** | **`24.47`** | `39.89` | **`13.17`** | `162.8` | `20.5%` | `11.0%` |
| | `summarize → rewrite` [2] | `18.94` *(−2.89 CI)* | `37.06` | `13.84` | `87.3` | `11.0%` | `5.0%` |
| | `2B` Base Direct | `21.52` | `40.42` | `14.86` | `163.0` | `3.5%` | `0.0%` |
| **`BillSum`** (`200`) | **`0.8B` Base Direct** | **`28.46`** | — | `14.51` | `177.5` | `4.0%` | `0.0%` |
| | `summarize` Only | `23.33` | — | `27.26` | `74.2` | `18.0%` | `2.5%` |
| | `rewrite` Only | `23.86` | — | **`12.02`** | `149.1` | `16.0%` | `0.0%` |
| | `summarize → rewrite` [2] | `21.63` *(−1.71 CI)* | — | `25.61` | `65.3` | `13.0%` | `2.5%` |

   - Chaining `summarize → rewrite` over-compressed both datasets (`87` and `65` words), losing significantly on ROUGE-L (`-2.89` Cochrane, `-1.71` BillSum vs `summarize` only). On Cochrane, `rewrite` alone already performs lay simplification better than the 2-step chain.

2. **Noisy-English Translation (`rewrite → translate` on `JFLEG` test `n=250`):**
   - `HI`: `chrF_vs_oracle_clean` `61.70` (`rewrite → translate`) vs `59.81` (`translate` only), back-translation chrF++ `45.96` vs `45.69`.
   - `TE`: `chrF_vs_oracle_clean` `55.57` vs `55.44`, back-translation chrF++ `35.62` vs `35.88`.
   - Conclusion: `translate` LoRA is already robust to mild grammatical noise; adding a `rewrite` pre-pass adds latency without measurable translation benefit.

---

## Failure-Mode Trace Taxonomy (Why Specific Runs Failed)

Detailed verbatim traces are saved in `runs/overnight_benchmarks_v1/failure_trace_audit.md`. Below are the exact mechanistic causes across all 6 failure hotspots:

1. **Tool-GSM8K (`fncall` `20.33%` vs. `56.67%` `0.8B` Base — `221` failed rows audited):**
   - **Root cause: missing multi-turn `tool_response → final_answer` synthesis.** `fncall` was SFT'd predominantly on single-turn `user → <tool_call>` dispatch, so after receiving a valid calculator result it keeps firing more calls (`3.7` calls/row avg) instead of concluding.
   - Breakdown of failures: **34.8%** (`77`) wrong-formula multi-turn loop; **24.4%** (`54`) progressive loop re-applying arithmetic to its own prior tool output (e.g., `gsm8k_0011` computes the exact gold answer `7 + 7*3 + 12 = 40` on turn 0, then keeps re-adding `7*3+12` → `40 → 73 → 106 → 139`!); **16.3%** (`36`) gold answer appeared inside a tool result but was never emitted as the final answer; **10.9%** (`24`) calculator syntax errors; **10.9%** (`24`) wrong formula stopped early; **1.8%** (`4`) exact duplicate call loop.
   - *Fix / serving implication:* Use `fncall` strictly for the tool-call emission turn, then switch to `disable_adapter()` (frozen base) for multi-step synthesis — or add multi-turn `tool_response → answer` traces in v3 SFT.

2. **`When2Call` & `BFCL` Thinking Regression on `fncall` (`think=1`):**
   - **`When2Call` `request_for_info` (`80% → 10%`, `74` regressions):** Inside `<think>`, `fncall` actually reasons correctly (*"I need to know the location. Could you please provide me with that?"*), then **fabricates placeholder arguments** (`"New York, NY"`, `"dontcare"`) and emits `<tool_call>` instead of asking the user. Generating a `<think>` block breaks the adapter's first-token abstention circuit learned under `enable_thinking=False`.
   - **`BFCL` `think=1` drops (`Python -10 pp`, `Java -15 pp`, `JS -12 pp`):** Driven heavily by unclosed `</think>` hitting the token cap (`25` rows Python, `26` Java, `15` JS = `11–26%` empty/capped outputs).

3. **BFCL Extended `fncall` Residual Errors (`think=0`):**
   - **`simple_java` (`59%` fail) & `simple_javascript` (`64%` fail):** Dominated by **Python-to-Java/JS literal & container type mismatches** (`type_error:java = 22`, `type_error:js = 26`): Python `True` instead of Java/JS `true`, bare `mapController` instead of `["mapController"]`, or double-nested `[["a","b"]]` — showing function selection transferred while literal formatting stayed Python-biased.
   - **`live_multiple` (`43%` fail):** Split between **over-abstention (`text = 65`)** (asking for parameters already stated in the user message — carryover from `When2Call` SFT) and **string value formatting mismatches (`value_error:string = 44`)**.

4. **`BillSum` (`summarize` `22.85` vs. `29.77` Base) & Lay Summarization (`summarize → rewrite`):**
   - **`BillSum`:** Trained on MeetingBank city-council ordinances, `summarize` outputs **MeetingBank-style 1-sentence ordinance titles** (*"AN ORDINANCE relating to the Federal Forage Fee; establishing..."*, `69.5` words) instead of multi-sentence legislative summaries (`170` words).
   - **`Lay Cochrane` (`summarize → rewrite` `18.94` vs. `24.47` `rewrite_only`):** Double compression strips key quantitative clinical statistics (`RR 0.73`, `CI 0.65–0.81`, `N=3008`).

5. **`MGSM-TE` (`translate → base_08b` `22.0%` EM — `78%` fail):**
   - Compounding failures across both steps: **`24.4%` digit/number corruption in Step 1 (`TE→EN`)** (dropping `$2`, mutating `15 → 25`, mistranslating nouns like Telugu `గుడ్లు` "eggs" → "gourd"), plus **`30.4%` hitting the `512`-token cap** during Step 2 `0.8B` English CoT math reasoning.

6. **`CrossSum-IN` & `WMT24++ EN→HI` (`translate` `25.48` vs. `2B` `28.40`):**
   - **`CrossSum-IN` (`pipe_sum_trans`):** Step 1 (`summarize`) occasionally hallucinates details on narrative BBC human-interest stories (e.g., inventing *"martial arts school"* in an online-dating story), and Step 2 (`translate`) introduces entity/compound errors (*"क्लाइमेट स्मूथ"* for "climate summit", adding *"अभिषेक"* before *"ग्रेटा"*).
   - **`WMT24++ EN→HI`:** Largest gap vs. `2B` is in the **literary domain (`21.85` vs. `26.80`, `-4.95`)**, where `translate` produces overly literal calques (*"गैरलेखी प्रदर्शन"*, *"पानीकोर"* for watercolor) and leaves some English titles untranslated, reflecting its formal `BPCC` training distribution.

---

## Summary of Actionable Takeaways for Integrated LoRA

1. **Where 2-Adapter Composition Wins Big:** **Cross-lingual pipelines** (`summarize → translate` on `CrossSum-IN`, `translate → base` on `MGSM-TE`, `translate → fncall` on Hindi/Telugu tool calls) deliver `+8` to `+19` point gains and match or beat untuned `Qwen3.5-2B` at `<25%` of 8 GB VRAM.
2. **Where NOT to Chain Adapters:** Avoid chaining `summarize → rewrite` (double compression) or adding `rewrite` into `summarize → translate` (significant `-0.8` to `-0.9` chrF++ loss), and avoid routing multi-step math word problems to `fncall` (`-36 pp` GSM8K negative transfer).
3. **Keep `enable_thinking=False` for `0.8B` Adapters:** Turning thinking ON collapses open-ended generation (`0–2%` closure under `1.5k` budgets) and breaks `fncall` abstention (`When2Call 43% → 6%`). If thinking mode is ever added to `0.8B`, it requires dedicated reasoning-with-tools SFT/RL data rather than toggling `enable_thinking=True` at inference time.
4. **Keep `disable_adapter()` Base Fallback Active:** Essential for multi-step math (`MGSM-TE` `translate → base` beats `translate → fncall` by `+11.2 pp`), long legislative summaries (`BillSum`), and avoiding `fncall` refusals on general physics/QA prompts.
