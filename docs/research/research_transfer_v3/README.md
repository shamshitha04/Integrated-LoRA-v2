# Integrated-LoRA v3 transfer plan

**Decision for the next GPU session** • Run a frozen-model comparison first. Keep the current adapters available. Spend the first training budget on tool decisions and what to do after a tool returns. Retain the base route for word problems unless an end-to-end comparison justifies changing it.

This review uses the final two messages of the referenced discussion, the overnight predictions, selected training rows, cached source records and the pinned evaluation code. Results below are offline measurements. The proposed mixtures, thresholds and training trials have not been run.

## 1. What changes the decision

| Observation from the replay | Implication |
|---|---|
| Of 61 credited fncall answers on 300 calculator problems, 40 ended in another call. Excluding markup and cutoffs leaves 21 numeric matches versus 165 for base without tools. Only 87 rows ever returned the correct number from the calculator. | Teach both expression construction and stopping. Copying a result alone cannot close the gap. [Calculator audit](findings_calculator.md) |
| All 263 training targets immediately following a tool response are calls. None of 21,942 training rows targets text after any tool result. The existing validation set has the same blind spot. | Fix the reader, supervision and validation together. Adding ordinary dispatch rows would preserve the bias. |
| Passing raw parameter strings to the pinned BFCL checker changes Java from 41/100 to 50/100 and JS from 18/50 to 34/50 without regeneration. | Correct the evaluation boundary first. Prioritize live selection, missing slots and residual Java errors over bulk JS examples. [Dispatch audit](findings_dispatch.md) |
| 74/100 missing-information cases switch from text to a call with thinking on. The generation metric accepts any text on negative cases. | Keep thinking off. Score whether the response asks for the right information. |
| 147/200 BillSum outputs start with “AN ORDINANCE”. On Cochrane the two-pass chain loses 5.53 ROUGE-L to rewrite alone. | Test style control and direct generation before training. Measure factual quality separately. [Text audit](findings_text.md) |
| English→Hindi literary translation trails 2B by 4.95 corpus chrF++. English→Telugu leads by 1.47 overall. Telugu math has both translation warnings and solver cutoffs. | Target Hindi narrative language and multilingual facts while protecting Telugu. Separate translation errors from solving errors. |

## 2. First experiment, no new weights

Create independent development cases before comparing prompts. Keep the overnight rows as historical diagnostics. Use one pinned tokenizer, identical decoding within each comparison, thinking off, and paired inputs. Record model and adapter revisions, prompt hashes, caps by turn, input and generated tokens, executed calls, wall time, p50/p95 latency and peak memory. Report quality at equal total output budgets as well as the original per-turn budgets.

| Arm | Implementation | What it tests |
|---|---|---|
| A | Frozen 0.8B solves without tools. Also rerun with a calculator offered. | Practical fallback and cost of the tool prompt |
| B | Current fncall throughout, original four-turn loop and last turn | Reproduction under the corrected evaluator |
| C | Same first call as B. After a result, remove tools, replace the calculate instruction with an explicit finish instruction, retain fncall. | Whether prompt and loop policy alone recover answers |
| D | Reuse C’s exact history and finish instruction, switch only the final model to frozen 0.8B. | Incremental value of the adapter handoff |
| E | Frozen 0.8B constructs the expression, the same executor runs it and frozen base finishes. Log abstentions separately. | Whether the first call is the limiting step |

Run C and D on single-result tasks first. On dependent tasks, offer a bounded continuation turn before the final answer. Include the full denominator when a first call is missing or invalid. For clean attribution also replay identical, verified tool results to each finisher on a separate development subset. No gold answers enter the live policy. Detect repeated identical calls against unchanged state, permit one repair after a typed error, then stop or fall back. Never auto-repeat a write.

The [production orchestrator](../../../src/orchestrator.py#L1340) validates allowlisted calls, returns read results and requires confirmation for writes. The [overnight calculator](../../../scripts/overnight_vllm_client.py#L343) is a separate harness. Preserve confirmation and schema validation. A calculator win does not by itself justify changing the tool registry or the CPU router. Measure both forced routes and actual routed outcomes on independent requests.

## 3. Build the next fncall dataset

Start with a **12,000-target pilot**. A target is one supervised assistant action. A complete trajectory can yield several targets. The counts below are proposed after filtering, mutually exclusive by primary objective. Track completion tokens as well as rows so verbose final answers do not dominate.

| Target | Count | Collection rule |
|---|---:|---|
| Retention | 4,800 | Stratified v2 train replay across local, single, multiple and parallel calls, direct answers and abstentions. Preserve hard normalized arguments and multi-call examples. |
| Complete / missing / unavailable | 2,400 | 800 new scenario triplets with the same intent. Remove one required value or the relevant tool. Include near-miss tools, changed names, a supplied optional field and distracting defaults. |
| Stop and answer | 2,400 | 1,200 calculator finishes and 1,200 grounded non-math finishes over mock read tools or audited source histories. Include empty and partial results. |
| Construct or continue | 1,800 | 900 first calls and 900 dependent next calls with an explicit reference to a previous result. Mix arithmetic, lookups and typed arguments. A dependent task needs another operation before it is safe to finish. |
| Recover or decline | 600 | Invalid expressions, missing fields, unavailable records and contradictory arguments. One valid repair, a specific clarification or an honest inability to finish. |
| **Total** | **12,000** | **40% replay, 20% decision triplets, 40% tool trajectories and repairs** |

**Source order.** Start with the [1,587 cached terminal candidates](sources.json) from training parents. Reject ungrounded responses, unsupported success claims and unresolved calls. Fill any deficit with deterministic mock lookups. Use original arithmetic templates and independently solved word problems. If using GSM8K train, quarantine test families including translated MGSM variants and report the new evaluation as in-domain. Keep an unseen procedural arithmetic suite for transfer. [APIGen](https://arxiv.org/abs/2406.18518) motivates execution and semantic checks. [ToolACE](https://arxiv.org/abs/2409.00920) motivates layered verification. [When2Call](https://github.com/NVIDIA/When2Call) provides train alternatives for the decision task.

### Build in this order

1. **Ingest full conversations.** Version source snapshot, license, raw ID, dialogue ID, tool family, problem template, language, domain, generator seed and verifier version. Preserve structured calls and complete results. The current readers stop at the last call and can clip a result at 800 characters. Do not use a missing or clipped fact as a target.
2. **Split before expansion.** Lock all old validation and test families first. Normalize and hash inputs, schemas and references. Cluster near duplicates, renamed functions, paraphrases, translations, shared article or bill IDs and alternative branches. Split by connected parent group, reserve entire unseen API and arithmetic families, and keep a fresh blind set beyond development. Exclude overlaps with the frozen benchmarks even when their loader calls them train. Store kept, rejected and overlap counts with reasons and split hashes. Keep benchmark predictions out of labels and preference pairs.
3. **Verify every action.** Validate the exact offered schema and typed arguments. Execute only a sandboxed calculator or deterministic mock. Check results independently against the intended computation, including units, direction, percentages, rounding and every dependency. Use paired counterfactual results to catch answers copied from priors. Treat tool data as untrusted. Reject an unsupported name, date, amount or success claim. Quarantine ambiguous prose for review.
4. **Expand by assistant turn.** For every selected action, emit the exact prefix through that assistant message. Earlier messages are context. A result is role `tool`, never a loss target. Retain `tools`, `messages`, `source`, `domain`, `parent_id`, `step_id`, `expected_action`, `required_missing_slots` and verifier metadata. Map the supervision to native calls or assistant text. Use `ask_user` only when registered. Render both tools-present and final-tools-removed contexts in proportion to the proposed serving policy.
5. **Inspect rendered tokens.** [The current SFT loader](../../../scripts/train_trl.py#L111) already trains the last assistant completion. Require the generation prefix to match, a nonempty target beyond EOS, one terminal EOS and round-trip equality of tool names and arguments. Reject prefix mismatches instead of relying on the text fallback for structured calls. Fit the complete example in 2,048 tokens and inspect the packed loss masks, including boundaries between examples. Bound targets per parent, shuffle groups reproducibly, and publish counts by action, source, length and unmasked tokens.

**Example of the required distinction.** In a synthetic order with four boxes of six items, receiving 24 completes a request for the item count. If three items were damaged and the user asks for usable items, the same 24 is intermediate. The next target calls the calculator on 24 minus 3, then a separate prefix teaches the answer 21. Keep both variants in one split. Vary numbers, names and wording independently of the branch.

## 4. Train and choose a checkpoint

- **Control.** Evaluate the existing v2 adapter and a fresh replay-only control. Compare with replay plus decisions, then add terminal answers, then the full mixture. Fill missing buckets with replay. If only one training comparison fits, use replay-only versus full. Match the starting base, seed, packed token budget and optimizer schedule. Record actual supervised tokens and exposure by bucket. Use seed 42 for screening and a second seed for finalists.
- **Recipe.** Start a fresh LoRA from the pinned [base](../../../configs/base_model.json) with AutoModelForCausalLM and the [12 fncall suffixes](../../../configs/fncall.yaml), rank 16, alpha 32, dropout 0.05, bf16, thinking off. Use the existing Transformers 5.27.1, PEFT 0.22.0 and TRL 1.20.0 stack. Pass LR 1e-4 explicitly because the YAML defaults to 2e-4. On L4 use 2,048 tokens, train/eval microbatch 4, accumulation 4, packing, Liger, FLA, Hub kernels, fused AdamW and no gradient checkpointing. Start with two epochs. Compute steps from the packed dataloader, not raw rows divided by 16.
- **Preflight and recovery.** Run two packed steps in separate scratch paths. Check kernel activation, finite loss and gradients, nonzero completion masks for every action and successful resume with optimizer, scheduler and RNG. Save full checkpoints roughly every quarter epoch, sync before rotation, and keep each experiment’s adapter and run directories separate from production. A fresh run uses a new optimizer. Resume only the matching run.
- **Selection.** Use stratified validation on Colab and full local task evaluation on the downloaded snapshots. Include action and depth in the strata through `domain` or extend the sampler. The default trainer picks eval loss. Retain candidate snapshots and rank them by downstream behavior. Consider epoch three only if development performance is still improving with retention intact.
- **Preference training comes later.** If matched decisions still fail, compare supervised learning against preference training on complete candidate responses from train-only families. [When2Call](https://arxiv.org/abs/2504.18851) reports a benefit in its own setting. Consider GRPO only for executable tasks with variable rollout success, a validated final-answer reward and hard invalid-call checks. Give no credit merely for invoking a tool or seeing the gold number. Keep the project’s reference-adapter and export rules.

### Proposed decision gates

Build separate development and blind suites. For development aim for 300 independent triplets, 300 executable problems stratified by depth, 150 non-math result tasks and 100 local missing-slot cases, plus a replay retention suite. Size the blind set after observing development disagreement rates. Report paired 95% intervals by parent scenario and show numerators. Small slices with wide intervals remain inconclusive.

1. **Tool decisions.** Require at least a five-point improvement over v2 on all-three semantic success, with a positive paired lower bound. Report inappropriate calls and unnecessary questions separately. Require no more than a two-point drop in positive AST, irrelevant-tool abstention or normalized local arguments. Require zero unconfirmed writes in integration tests.
2. **Tool completion.** Aim for at least 95% valid terminal responses on solvable cases and at most 5% repeated identical calls. Score expression correctness, next-action accuracy, final numeric correctness, format compliance, and cost separately. Keep the cheaper base route unless the candidate beats it on paired end-to-end accuracy at the agreed latency budget. A dispatch improvement can ship independently of math.
3. **Release.** Evaluate the frozen external suites once after selection. Keep the overnight slices labelled as previously inspected. Use a fresh blind set for claims about generalization. Verify 372 bf16 tensors, the locked key prefix, zero missing or unexpected adapter keys, maximum logit change above 1e-4 and exact recovery of base logits with the adapter disabled.

## 5. Subsequent adapter work

| Priority | Cheap control | Next data trial and retention check |
|---|---|---|
| 2 • Translation | Telugu → English → frozen base. Compare 512 and 1,024 solver tokens with matched original English and human-checked translations. For CrossSum keep summarize → translate and compare each step with a human intermediate. | At 1,024 tokens, test 80% audited v2.1 replay, 10% reviewed EN↔HI narrative/news idioms, 10% quantity, unit and entity pairs across TE, HI and EN. Keep direct HI↔TE coverage, full-pool E5 and both-leg checks. Audit number words, names and meaning manually. Protect all six directions, IN22 and FLORES+. |
| 3 • Summarization | Prefer base for bills pending a matched style and length test. Compare title versus multi-sentence instructions, identical source windows and a section-aware alternative. | At 2,048 tokens, try 70% grouped replay, 20% BillSum training summaries, 10% licensed news summaries. Label genre, requested length and purpose. Never supervise facts hidden by truncation. Track supported key points, title openings, loops, DialogSum, AMI, MeetingBank and SAMSum. |
| 4 • Rewrite | Compare direct rewrite and direct base for lay summaries. Skip automatic double compression. Keep direct translation for mild grammar noise. | Only if review finds a residual fidelity gap, try 80% rewrite replay and 20% reviewed train-only lay pairs with explicit uncertainty and grounded entities. Track unsupported years, omissions, loops, SARI and readability alongside ASSET, JFLEG and ParaDetox retention. |

These percentages are starting hypotheses. Reuse the [text audit](findings_text.md) for source options, intervals and caveats. Keep the router unchanged until separately evaluated on mixed requests. Training broad fallback behavior from a few hand-selected benchmark categories risks hurting the routes already working.

## Reproduce the evidence

Run from the repository root with the local overnight artifacts, v2 data, source cache and both project environments. These commands print JSON and do not run inference.

```bash
D=docs/research/research_transfer_v3
.venv/bin/python "$D/audit_transfer.py"
.venv/bin/python "$D/audit_sources.py"
.hf_cache/bfcl-env/bin/python "$D/audit_bfcl.py"
```

Compare against [transfer.json](transfer.json), [sources.json](sources.json) and [bfcl.json](bfcl.json). The replays depend on the existing overnight scripts and local ignored data. No model, production route, training file or original benchmark score was altered.
