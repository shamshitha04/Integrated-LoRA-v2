# Calculator and supervision audit

Recounted from the frozen predictions and the selected training parents. See [transfer.json](transfer.json) and [sources.json](sources.json). All rows below use thinking off.

| GSM8K, n = 300 | Original numeric matches | Excluding tool markup and final cutoffs | Explicit final line correct | Any turn capped |
|---|---:|---:|---:|---:|
| 0.8B, no tool | 170 | 165 | 163 | 51 |
| 0.8B, calculator offered | 155 | 150 | 150 | 44 |
| fncall, calculator offered | 61 | 21 | 0 | 4 |
| 2B, no tool | 216 | 212 | 212 | 63 |
| 2B, calculator offered | 195 | 182 | 171 | 86 |

## What the run measured

[The numeric extractor](../../../scripts/overnight_score.py#L100) falls back to the last number anywhere. A correct operand at the end of a call can earn credit. Of 61 credited responses, 40 end in a closing tool-call tag. The remaining 21 use prose. The middle column retains the old numeric extraction rule after rejecting XML and final truncation. It can still credit an incidental number. The explicit column additionally requires a standalone final line matching the requested `#### <number>`. Treat this as format compliance plus accuracy. A correct prose answer still has value. Report both.

The original 61 hits leave **239 misses**, not 221. Of those 239, 33 have a numerically matching calculator result somewhere and 30 of those continue calling. Across all 300, 59 have a first-turn match and 87 have any match. Even an oracle selecting from these saved tool results could only cover 29% of questions. A match can be coincidental. This bounds result selection on these traces only. A model that changes the expression or solves independently has a different ceiling.

[The loop](../../../scripts/overnight_vllm_client.py#L343) permits up to four tool-enabled turns with up to three executions each. In 232 cases it took a fifth turn without a schema. That turn still used the same model, history and system instruction to calculate. The client stores its calls as an empty list regardless of emitted markup. Inspect the actual text. Across all rows, 230 final responses contain tool markup, 136 traces repeat an expression, 31 contain execution errors and four hit a per-turn token limit. These sets overlap. The overnight aggregate only inspected top-level cap flags. Base with the tool offered made zero calls, so the 155 matches do not demonstrate successful calculator use.

## Why the training set matters

| Target context | Final assistant call | Final assistant text |
|---|---:|---:|
| No prior result | 14,790 | 5,826 |
| Earlier result, intervening turn | 1,063 | 0 |
| Immediately after result | 263 | 0 |

Counts use the serialized target, so a registered `ask_user` is a call. Semantic action labels differ. Validation has 9 immediate post-result targets, all calls. The [ToolACE](../../../scripts/data/prep_fncall.py#L1224) and [Glaive](../../../scripts/data/prep_fncall.py#L1340) readers slice at the last call. The [trainer](../../../scripts/train_trl.py#L130) puts only the final assistant turn in the completion. Earlier assistant prose can be visible but receives no direct loss.

Among the existing training IDs, the cached [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) and [Glaive](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) records yield 388 and 1,199 structural candidates respectively. The raw last two turns must be a nonempty tool response and a nonempty assistant turn that the existing reader does not parse as a call. Nineteen responses exceed the existing 800-character limit. These are candidates before grounding, alignment, permission, leakage and token checks. A raw record may contain later user turns absent from its v2 prefix. Reconstruct the full parent before splitting, never append an unmatched answer.

The [ToRA study](https://arxiv.org/abs/2309.17452) motivates testing interactive tool-use trajectories. [APIGen](https://arxiv.org/abs/2406.18518) motivates checking format, execution and semantic correctness independently. Neither establishes an expected gain for this 0.8B model.
