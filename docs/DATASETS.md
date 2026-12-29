# Dataset Provenance, Decontamination & Sampling Log

**Last Updated:** 2026-12-20  
**Authoritative Spec:** `docs/PRD.md` (v4.2)  
**Tokenizer Used for Length Measurements:** `Qwen/Qwen3.5-0.8B` @ pinned commit `2fc06364715b967f1860aea9cf38778875588b17` (`enable_thinking=False`)  
**Status:** **All 4 v2 adapter datasets (`fncall`, `rewrite` v2.1/v2.2, `translate` v2.1/v2.2, `summarize` v2.1) finalized, decontaminated, and used for training.** Reproducible split manifests are committed under `configs/splits/`; archived v1 manifests are preserved under `configs/splits_archive/v1_prev_owner/`.

---

## 1. Final v2 / v2.1 / v2.2 Training & Evaluation Datasets

### 1.1 Adapter #1 — `fncall` (`configs/splits/fncall_v2_splits.json`)

- **Builder:** `scripts/data/prep_fncall.py` (seed `42`, `max_seq_len=2048`)
- **Format:** Native `Qwen/Qwen3.5-0.8B` tool calling via `tokenizer.apply_chat_template(messages, tools=tools, enable_thinking=False)` rendering `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`. Verified `500/500` native render check; `100%` of rows end on assistant turn and fit within `max_seq_len=2048` (`0` dropped).
- **Train (`21,942` rows) / Val (`1,499` rows):**
  - `Team-ACE/ToolACE` (`6bda777c...`): `8,000` train (`7,463` single-turn, `537` multi-turn)
  - `nvidia/When2Call` (`0582f774...`): `6,843` train (`3,716` SFT, `3,127` pref)
  - `argilla/apigen-function-calling` (`170a8a7e...`): `4,500` train
  - `glaiveai/glaive-function-calling-v2` (`e7f4b645...`, `apache-2.0`): `2,120` train (`9.66%` — capped `<= 15%`)
  - Local project-owned tools (`src/tools.py` + `ask_user`): `479` train (`443` tool calls, `18` clarify, `18` direct answer)
  - Action mix (train): `tool_call: 16,098`, `direct_answer: 2,961`, `clarify: 2,883`.
- **Frozen Evaluation Splits:**
  - `data/v2/fncall/test_when2call_mcq.jsonl` (`3,652` rows)
  - `data/v2/fncall/test_local_tools.jsonl` (`87` prompt-disjoint rows: `81` tool calls, `3` clarify, `3` no-tool)
- **Leakage Verification:** `0` prompt overlap and `0` ID overlap across `train`, `val`, `test_local_tools`, and `test_when2call_mcq`. The local test repeats training tool and argument combinations on 73 of 81 calls. See the [score audit](research/RESULTS.md#score-audit).

**External evaluation only.** The [BFCL v4 package](https://pypi.org/project/bfcl-eval/2026.3.23/) provides all 400 simple Python, 200 multiple, 200 parallel, 200 parallel-multiple and 240 irrelevance examples. The [When2Call](https://huggingface.co/datasets/nvidia/When2Call) generation diagnostic reuses 100 matched source IDs (300 existing test rows). These data are never added to training. See [function-calling results and reproduction](research/FNCALL.md).

### 1.2 Adapter #2 — `rewrite` (`configs/splits/rewrite_v21_splits.json`, `configs/splits/rewrite_grpo_v22_manifest.json`)

- **Builders:** `scripts/data/prep_rewrite_v21.py` (SFT `v2.1`) and `scripts/data/prep_grpo_rewrite.py` (GRPO `v2.2`), seed `42`, `max_seq_len=2048`.
- **SFT `v2.1` Train (`45,921` rows, `sha256: fa88558dd54d...`) / Val (`4,898` rows, `sha256: 1b8d4c0ef7a4...`):**
  - `grammarly/coedit` (`apache-2.0`): `15,000` train (`gec: 8,000`, `simplification: 4,000`, `paraphrase: 1,000`, `coherence: 1,000`, `neutralize: 500`, `clarity: 500`) / `1,711` val
  - `ParaDetox`: `10,233` train / `799` val
  - `WI+LOCNESS` (GEC): `7,500` train
  - `WikiAuto` (simplification): `6,571` train
  - `Cochrane` (medical simplification): `4,690` train / `293` val
  - `jhu-clsp/jfleg` validation split (`cc-by-nc-sa-4.0`): `1,927` train / `100` val (**Disclosure:** JFLEG is dev-supervised; the official `test` split is strictly untouched.)
  - `ASSET` validation split: `1,995` val
- **GRPO `v2.2` Prompt Pool (`1,600` prompts, `sha256: 132e36d01341...`):** `400` blocks of `4` (`simplify: 720`, `cochrane: 400`, `paradetox: 240`, `gec: 240`; `cochrane_max_prompt_tokens=1150`; layout: every 4 blocks = 3 pure-short blocks + 1 pure-Cochrane block).
- **Frozen Evaluation Splits:** `test_asset.jsonl` (`359`, 10 refs), `test_paradetox.jsonl` (`800`), `test_jfleg.jsonl` (`747`, 4 refs), `test_cochrane.jsonl` (`477`).
- **Decontamination:** 8-gram shingle decontamination removed `2` `wi_locness` vs. `test_jfleg`, `18` `wiki_auto` vs. `val`, and `5` `wiki_auto` vs. `test_asset` rows (`0` exact and `0` 8-gram overlap remaining).
- **Known Data Caveat:** Cochrane training targets occasionally contain review-date boilerplate not present in the source abstract, and 61/477 `Cochrane@384` predictions contain years absent from the source. Of those, 55 include years also absent from the reference.

### 1.3 Adapter #3 — `translate` (`configs/splits/translate_v21_splits.json`, `configs/splits/translate_grpo_v22_manifest.json`)

- **Builders:** `scripts/data/prep_translate.py` (`v2.1` SFT) and `scripts/data/prep_grpo_translate.py` (`v2.2` GRPO), seed `42`, `max_seq_len=1024`.
- **Source Corpus (100% Audited Human Parallel Data):**
  - `ai4bharat/BPCC` @ commit `5bde309374f21c39e7c3d505f28ae11f58f2a220` (`75% bpcc-seed-latest` + `25% ilci`, including 3-way human-aligned `EN–HI–TE` triples).
- **Quarantined Sources (Explicitly Excluded in `v2.1` After Noise Audit):**
  - `wecover/OPUS_WikiMatrix` — severe semantic and named-entity hallucinations passing E5 `> 0.90`.
  - `ai4bharat/samanantar` & `en-pivot` — noisy web alignments and broken fragments.
  - `ai4bharat/BPCC/daily` & `massive` — cultural proper-noun localization swaps (e.g., name/city substitutions).
  - `ai4bharat/BPCC/wiki` — superseded by `bpcc-seed-latest` and contained non-Hindi Maithili rows.
- **Stage 1 + Stage 2 Quality Gates (`v2.1`):**
  - Word bounds `[2, 100]`, script purity `EN >= 0.90`, `HI >= 0.85`, `TE >= 0.85`, non-Hindi Devanagari guard, Latin/acronym entity guard, normalized digit-multiset preservation, pair-specific length ratios (`EN↔HI [0.45, 2.25]`, `EN↔TE` & `HI↔TE [0.35, 2.85]`).
  - Symmetric `query:` `intfloat/multilingual-e5-small` (`614241f6...`) cosine similarity + margin + **full-pool reciprocal top-1** filtering + **both-leg `EN↔HI` & `EN↔TE` verification** on 3-way `HI↔TE` pairs.
  - Strict **split-before-reverse** (`0` `pair_id` overlap, `0` normalized-text overlap, `0` exact and `0` 8-gram overlap across `10,592` registered benchmark sentences / `114,309` 8-gram shingles).
- **SFT `v2.1` Splits:**
  - `train_v21.jsonl` (`sha256: 76eee8aef9b4...`): **`48,000`** directional rows (`24,000` pairs = exact `8,000`/dir × 6 dirs: `36,000` `bpcc-seed-latest` + `12,000` `ilci`).
  - `val_v21.jsonl` (`sha256: 0f5ae1ff0412...`): **`1,800`** directional rows (`900` pairs = exact `300`/dir × 6 dirs: `1,350` `bpcc-seed-latest` + `450` `ilci`).
- **GRPO `v2.2` Prompt Pool (`grpo_train.jsonl`, `sha256: 3996d6b5ac82...`):** `1,920` prompts (`320`/dir × 6 dirs: `1,327` `bpcc-seed-latest`, `593` `ilci`; `480` short `<= 8` words, `571` digit-bearing).
- **Frozen External Evaluation Suites (Never Filtered or Tuned):**
  - `ai4bharat/IN22-Gen` (`cc-by-4.0`, `6,144` directional rows; `600`-row balanced 100/dir eval)
  - `ai4bharat/IN22-Conv` (`cc-by-4.0`, `9,018` directional rows; `600`-row balanced 100/dir eval)
  - `openlanguagedata/flores_plus` (`cc-by-sa-4.0`, `6,072` directional rows; `600`-row balanced 100/dir eval)

### 1.4 Adapter #4 — `summarize` (`configs/splits/summarize_v21_splits.json`)

- **Builder:** `scripts/data/prep_summarize_v21.py` (seed `42`, `max_seq_len=2048` with source-aware head+tail truncation to `max_input_tokens=1728`, 100% `<document_data>` isolation).
- **Critical Leakage Fix (`v2.0 → v2.1`):** Audit of `v2.0` (`kaizan/amisum_v1`) revealed that `v2.0` validation and test AMI rows were Faker-name clones of training meetings. `prep_summarize_v21.py` clusters all AMI transcripts at `5`-gram overlap `>= 0.50` into **`138` unique meeting clusters** and splits strictly by cluster (`98` train × 2 variants = `196` rows, `20` val, `20` frozen test), achieving **`0.0` train-vs-test and `0.0` val-vs-test 5-gram overlap** (`0.0098` max train-vs-val).
- **Additional Decontamination Drops (`v2.1`):**
  - `DialogSum` (`knkarthick/dialogsum`, `cc-by-nc-sa-4.0`, 8-gram threshold `0.15`): dropped `642` train internal duplicate sources, `26` train-vs-test, `135` train-vs-val, `2` val internal duplicates, and `7` val-vs-test rows.
  - `MeetingBank` (8-gram threshold `0.40`): dropped `29` train exact-ref vs. test, `11` train exact-ref vs. val, `7` train shingle vs. test, `2` train shingle vs. val, `4` val exact-ref vs. test, and `1` val shingle vs. test rows.
- **Final `v2.1` Splits:**
  - `train_v21.jsonl` (`sha256: 2748c7988511...`): **`16,923`** rows (`dialogsum: 11,623`, `meetingbank: 5,104`, `ami: 196`).
  - `val_v21.jsonl` (`sha256: 16d6246bd483...`): **`1,355`** rows (`dialogsum: 485`, `meetingbank: 850`, `ami: 20`).
  - Frozen Test Splits: `test_dialogsum.jsonl` (`1,500` reference rows, `499` unique source strings), `test_meetingbank.jsonl` (`859` untouched; `200`-row eval subset), `test_ami_v21.jsonl` (`20` leak-free clusters, `sha256: 1ad2c0193340...`).

---

## 2. Licensing & Research Scope Summary

| Component | Key External Corpora | License(s) | Notes |
| :--- | :--- | :--- | :--- |
| **`fncall`** | `ToolACE`, `When2Call`, `APIGen`, `Glaive-v2` | Apache-2.0 / NVIDIA / CC-BY-NC (check per repo) | Academic/research distribution; custom local-tool rows are project-owned. |
| **`rewrite`** | `CoEdIT`, `ParaDetox`, `WikiAuto`, `Cochrane`, `WI+LOCNESS`, `JFLEG`, `ASSET` | Apache-2.0 / CC BY-NC-SA 4.0 / Research | `JFLEG` carries `CC BY-NC-SA 4.0`; `JFLEG` dev split used in training (disclosed). |
| **`translate`** | `ai4bharat/BPCC` (`bpcc-seed-latest`, `ilci`), `IN22-Gen`, `IN22-Conv`, `FLORES+` | CC-BY-4.0 / CC-BY-SA-4.0 / ILCI Research | `Samanantar` & `OPUS_WikiMatrix` quarantined and not used in promoted `v2.2` weights. |
| **`summarize`** | `DialogSum`, `MeetingBank`, `AMI` (`amisum_v1`) | CC BY-NC-SA 4.0 / Research | Non-commercial academic research scope applies to trained weights. |
| **CPU Router** | Project-owned multilingual prompts (`configs/splits/router_splits.json`, `3,332` train / `721` template-group-disjoint val / `490` human-reviewed test) | Project-owned (`multilingual-e5-small`: MIT) | Trained & evaluated (`0` GPU VRAM, `0.8389` macro-F1; `adapters/router/classifier.joblib`). |

---

## 3. Auxiliary & Comparator Models Cached (`.hf_cache/`)

| Model ID | Role | License | Pinned Commit SHA |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | Frozen shared base model (`bf16`) | `apache-2.0` | `2fc06364715b967f1860aea9cf38778875588b17` |
| `Qwen/Qwen3.5-2B` | Eval-only same-family comparator (`bf16`) | `apache-2.0` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| `intfloat/multilingual-e5-small` | Stage 2 `BPCC` semantic filtering + CPU router embeddings (`0 VRAM`) | `mit` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |

---

## 4. Historical v1 Archive Note

The original v1 dataset audit (`2026-12-11`, covering `Glaive`, `DialogSum` + `FinePersonas`, `CoEdIT` + 5-tone synthetic, and `Samanantar` + `LTRC`) and its split manifests are archived under `configs/splits_archive/v1_prev_owner/`. All promoted adapters currently in `adapters/{fncall,rewrite,translate,summarize}/` were trained exclusively on the audited v2/v2.1/v2.2 datasets documented in Section 1 above.
