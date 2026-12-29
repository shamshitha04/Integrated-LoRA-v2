# Long documents and cross-language transfer

All comparisons use thinking off. [Recount](audit_transfer.py) joins unique IDs and uses 5,000 paired row resamples with seed 42. [Results](transfer.json) include each domain. Intervals are descriptive. The sampled segments may share documents, and domain comparisons are exploratory. Preserve document IDs next time and bootstrap by document.

## Single-pass and chained text generation

- BillSum, 200 bills. Summarize scores 22.85 ROUGE-L against 29.77 for frozen 0.8B, a paired difference of −6.92 [−8.71, −5.10]. **147/200** adapter outputs start with “AN ORDINANCE”, compared with zero base outputs. This opening appears in 851/5,104 MeetingBank training targets. That association supports a style hypothesis. It does not isolate the effect of training versus the 1,650-token head/tail input or the output cap. The base hits 256 tokens on 126/200 and the adapter on 28/200. Test explicit length and section coverage at matched budgets. The [BillSum catalog](https://www.tensorflow.org/datasets/catalog/billsum) separates title, bill and summary. Use only training bills with the summary field, and label later test results as in-domain.
- Cochrane, 200 abstracts. Summarize then rewrite scores 18.94 versus 24.47 for rewrite alone, a paired −5.53 [−6.84, −4.25]. Direct rewrite has 41/200 repeated 5-gram flags, 71 cap hits and 22 source-absent year flags. The direct base has 14 loops and higher SARI, 40.89 versus 39.89. The year test is a string check. A lay summary may legitimately omit statistics. Review outcome direction, population, magnitude when material, and uncertainty against the visible source. Avoid incentives for copying every digit. [Faithfulness research](https://aclanthology.org/2022.emnlp-main.325/) motivates separate factual checks alongside overlap.
- CrossSum-IN. In the cited dating example the first source explicitly places the meeting at a martial arts school. That detail is supported. Verify disputed claims against model-visible text. Hold the English summary fixed while comparing translations, then translate a human-written English summary of the same source to isolate stage one. Score grounded claims at each stage. Keep [IndicGenBench](https://huggingface.co/datasets/google/IndicGenBench_crosssum_in) evaluation-only.

## Translation

| Corpus chrF++ versus direct 2B | Rows | Difference | Paired 95% interval |
|---|---:|---:|---:|
| CrossSum-IN, summarize then translate to Hindi | 250 | −0.15 | −1.00 to +0.67 |
| CrossSum-IN, summarize then translate to Telugu | 212 | +0.89 | −0.0014 to +1.82 |
| WMT24++ English to Hindi | 400 | −2.92 | −3.85 to −1.96 |
| Hindi literary subset | 94 | −4.95 | −6.85 to −2.93 |
| WMT24++ English to Telugu | 400 | +1.47 | +0.22 to +2.73 |

The overnight intervals use means of sentence scores. The table recomputes **corpus** chrF++ on each resample using SacreBLEU 2.6.0. The Telugu CrossSum lower bound is effectively zero. The positive sentence-level finding is metric-sensitive. Avoid a firm superiority claim. [WMT24++](https://huggingface.co/datasets/google/wmt24pp) is evaluation data here despite the loader split name. For possible new material, [Samanantar](https://indicnlp.ai4bharat.org/samanantar/) offers source-wise parallel pools. Screen provenance, permissions, benchmark overlap, fluency and alignment before inclusion. Commission or curate reviewed narrative pairs when source quality is insufficient.

## Telugu math

On MGSM-TE the original numeric extractor gives 55/250 after translation into English, 25/250 direct and 27/250 after translation plus fncall. Requiring an uncapped explicit final line gives 52, 21 and zero respectively. The translated fncall route has 193 final responses containing tool markup.

| TE→EN digit multiset vs input | English solve capped | Rows | Original matches |
|---|---|---:|---:|
| Same | No | 128 | 48 |
| Different | No | 46 | 4 |
| Same | Yes | 47 | 3 |
| Different | Yes | 29 | 0 |

Using normalized numeric strings and multiplicity on all 250 pairs gives 75 discrepancies, including 41 missing-only, 23 extra-only and 11 with both. Spelled-out numbers, punctuation and units need separate checking. The old 24.4% cannot be interpreted as confirmed semantic corruption. The 76 caps overlap the discrepancies on 29 rows. Even 80 of the 128 with neither warning miss under the original scorer. Test paired original English, human Telugu and translated English at 512 and 1,024 tokens, with identical prompts and scoring. Keep [MGSM-Rev2](https://github.com/google-research-datasets/MGSM-Rev2) separate as a sensitivity check for ambiguity and translation quality.
