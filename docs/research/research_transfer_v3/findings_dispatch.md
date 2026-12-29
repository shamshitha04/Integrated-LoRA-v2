# Tool choice, clarification and serialization audit

## Same outputs, different scorer input

[Berkeley's evaluation description](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) specifies string input for Java and JavaScript values. The pinned checker converts these itself. The project [parser](../../../scripts/score_fncall_external.py#L35) first decodes some values to Python objects, which the checker rejects before conversion. [Replay](audit_bfcl.py) uses the original schemas for prompting and the checker, suppressing type coercion only during XML extraction. It does no repairs. Original hit counts reproduce on all 12 comparisons in [bfcl.json](bfcl.json).

| Thinking off | Java original → raw, n = 100 | JavaScript original → raw, n = 50 |
|---|---:|---:|
| Base 0.8B | 23 → 31 | 7 → 16 |
| fncall | 41 → 50 | 18 → 34 |
| Base 2B | 24 → 32 | 10 → 20 |

The fncall replay still has 30 Java simple-type failures and 13 string-value failures. Only two JS simple-type failures remain. Berkeley's allowed-answer list around a scalar is not a requested array. For example, the first Java controller parameter is declared `any`. Do not train the model to wrap that identifier in brackets. Some original Java types disappear during [schema normalization](../../../scripts/overnight_datasets.py#L110). Check that the required literal format is inferable from the actual prompt before counting a data deficit. Keep Python coercion intact and test booleans, integers, strings, variable names, arrays and nested containers separately. These are local results, not leaderboard submissions.

## Choosing whether to call

- The [generation score](../../../scripts/overnight_score.py#L365) checks the tool name on complete requests and accepts any completed text on either negative variant. It cannot distinguish a useful clarification from a refusal or a fabricated answer. Its 43/100 versus 6/100 complete triplets are a proxy. Do not compare them directly with 60.46% candidate-likelihood accuracy.
- On the 100 missing-information variants, 74 responses move from text to call with thinking enabled, four switch the other way, six stay text and 16 stay calls. This measures behavior. A specific internal mechanism is unproven.
- On live_multiple, 65/300 fncall outputs are text. The frozen 0.8B returns the expected tool names on 54 of these. Conversely, fncall returns matching names on eight where base produces text. Names alone do not establish argument correctness or whether a user really supplied the information. Review those disagreements by required slot on development analogues.
- The [earlier independent local evaluation](../FNCALL.md) found 843/1,000 positive AST passes and 97/240 completed no-call responses on non-live irrelevance. Live irrelevance is much stronger at 258/300, or 257/299 after removing one overlap. Report each separately. Only 18 local training rows are labelled local_clarify, and three test cases are too few for model selection.

Use [When2Call training variants](https://github.com/NVIDIA/When2Call) and independently generated scenario families. Keep related tool catalogs and paraphrases together. The [paper](https://arxiv.org/abs/2504.18851) supports a later preference comparison if supervised training leaves a decision gap. Use full candidate responses and the exact tools for the multiple-choice evaluation. Grade generated calls by valid arguments, clarification by which required slots are requested, and unavailability by honest abstention. Include a blinded manual check of semantic labels.
