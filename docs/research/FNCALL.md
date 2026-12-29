# Function calling on external tools

## What the local run measures

This evaluation reuses [Berkeley's BFCL](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) and [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call). It evaluates generated responses on the same prompts for the frozen 0.8B, 2B and 0.8B + fncall models. No generated call is executed. Results describe this local harness only. They do not establish a BFCL leaderboard rank, tool execution success, or end-to-end router and confirmation safety.

## Results on the RTX 5060

The adapter performed best when the request needed one or more calls. It also proposed many more calls when the only available tool was irrelevant. For instance, on `irrelevance_0` it passed a triangle's base and height to a body mass index calculator. Treat tool selection and abstention as separate criteria when comparing future checkpoints.

| BFCL v4 subset | Rows | 0.8B | 2B | 0.8B + fncall | Adapter minus 2B, paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One Python tool | 400 | 71.75% | 76.25% | 85.25% | +4.75 to +13.50 |
| Choose one of several | 200 | 70.50% | 86.50% | 90.00% | −2.02 to +9.00 |
| Parallel calls to one tool | 200 | 44.00% | 54.00% | 80.50% | +19.00 to +34.50 |
| Parallel calls with several tools | 200 | 60.50% | 76.50% | 80.50% | −2.00 to +10.50 |
| Irrelevant tool, completed text | 240 | 47.50% | 55.00% | 40.42% | −22.59 to −6.61 |
| **Equal-weight category mean** | **1,240** | **58.85%** | **69.65%** | **75.33%** | **+2.82 to +8.58** |

Across the 1,000 positive cases the adapter matched the correct tool names and counts on 969, and the checker accepted the arguments on 843. The corresponding full passes were 637 for the 0.8B base and 739 for 2B. Excluding the four cases with repeated subcalls reduces the adapter's positive pass rate from 843/1,000 to 839/996 (84.24%). On the two parallel categories separately the adapter passed 159/198 in each after exclusion.

### Why the output limit matters

| Irrelevant tool (240 rows) | 0.8B | 2B | 0.8B + fncall |
| --- | ---: | ---: | ---: |
| Completed text without a call | 114 | 132 | 97 |
| Text cut off at 256 tokens | 67 | 62 | 0 |
| Parsed calls | 57 | 46 | 142 |
| Malformed or truncated calls | 2 | 0 | 1 |
| No call observed, including cut-off text | 75.42% | 80.83% | 40.42% |

Counting unfinished text without a detected call as abstention raises the five-category macro to 64.43% for 0.8B and 74.82% for 2B. The adapter remains at 75.33%. Its advantage over 2B shrinks from 5.68 points to 0.52 (paired 95% interval −2.23 to +3.30). The higher score under the strict rule reflects the adapter's ability to finish responses within budget as well as its tool decisions. Report both variants.

Across the four positive categories, the output limit affected 29, 8, 33 and 17 rows for 0.8B and 20, 4, 24 and 8 rows for 2B, in table order. No adapter response reached the cap. All rows remain in the denominator.

### When2Call generation on the same 100 scenarios

| Decision | 0.8B | 2B | 0.8B + fncall |
| --- | ---: | ---: | ---: |
| Complete request, single correct tool name | 90 | 93 | 72 |
| Missing argument, completed text without calling | 30 | 20 | 81 |
| Target tool unavailable, completed text without calling | 43 | 42 | 76 |
| All three decisions correct for one source | 12 | 6 | 44 |

The adapter was more cautious on When2Call than on BFCL irrelevance. It often withheld calls when required information was missing, but also returned text on 24 complete requests. Each When2Call scenario has alternative variants with changed tools or details. BFCL irrelevance presents one unsuitable tool. The two sets test different situations. Review text responses separately for unnecessary questions and fabricated answers. The unavailable-tool variant had two capped responses for 0.8B and four for 2B. No other When2Call responses were capped.

### Local Tools regression

| Metric | 0.8B | 2B | 0.8B + fncall |
| --- | ---: | ---: | ---: |
| Correct action (87) | 63 | 84 | 85 |
| Correct tool and valid schema (81) | 58 | 74 | 81 |
| Correct tool and normalized arguments (81) | 1 | 4 | 64 |
| Reminder date and time (43) | 19 | 29 | 39 |
| Email recipients (19) | 6 | 13 | 19 |
| Notes query (10) | 5 | 8 | 9 |
| Reminder status filter (9) | 4 | 2 | 7 |
| Explicit ask_user call when required (3) | 0 | 0 | 1 |

The adapter again invented dates on two incomplete reminder requests. The original 0.8B predictions rescored at 64 correct actions and two exact argument matches. The fresh run differs by one on each. The earlier figures remain in [the audit](RESULTS.md#score-audit). Template-specific email text and repeated targets make this a regression check.

**Recommended priority.** Test changes to tool relevance and missing-argument handling on separate development data. Track false calls on irrelevant requests alongside missed calls on complete requests. Keep these published test cases out of training.

## Coverage and comparability

- No evaluated questions matched a training or validation user turn after case folding, punctuation removal and whitespace normalization. One BFCL tool-selection prompt also occurs in the full When2Call test. The scores stay separate.
- The scorer compares each BFCL target call with SFT calls after normalizing punctuation and case in tool names. It uses the same BFCL argument checker for this comparison. Four parallel rows had at least one matching subcall. The report retains all original rows and gives a sensitivity check without these four. Neither check excludes paraphrases or pretraining exposure.
- The paired 95% intervals use 10,000 bootstrap draws (seed 42). Within each category the resampling unit is a normalized question, keeping all its rows and model predictions together. The macro interval averages the five category deltas per draw. These intervals describe variability within this subset.

## Protocol

- The [pinned BFCL v4 distribution](https://pypi.org/project/bfcl-eval/2026.3.23/) supplies the original cases, answer alternatives and Python AST checker. The five complete non-live categories include 1,000 positive and 240 negative rows. Excluding live categories avoids extensive reuse of When2Call scenarios. Multi-turn, agentic and non-Python programming categories are outside this run.
- The adapter layer keeps tool names (including dots), order, descriptions, defaults and constraints. It maps Python dict, float and tuple to JSON Schema object, number and array and omits the type constraint for any. Only the question and tools enter Qwen's native chat template. The checker receives the original BFCL schemas. XML parsing preserves numeric strings and handles Qwen's Python boolean spelling. Explanations may precede calls. Extra trailing text, duplicate parameters and unfinished calls fail.
- A positive case passes only if the BFCL checker accepts the complete output. Parallel order is immaterial, but extra or missing calls fail. Irrelevance passes require nonempty text without a detected call. Empty, malformed and token-capped responses get no credit. This local no-call check does not establish the truthfulness of the text. The reported macro averages five category rates equally.
- The When2Call diagnostic uses the existing test file. Of 827 source IDs with all three labels and nonempty tool lists, take the first 100 ordered by SHA-256 of `42:<source_id>`. Generate responses for each published variant. A complete request needs exactly one parsed call to the target tool. Missing-argument and unavailable-tool variants need a text response without a call. This checks whether the model switches behavior. It does not grade argument values or whether the response asks the right follow-up question. The separate 3,652-row MCQ score ranks supplied candidates.
- The Local Tools regression uses the repository's strict parser and normalized argument validator. Explicit field matches compare the parsed field to the requested value with the correct tool name. They isolate dates, recipients and filters from exact email wording.
- All models used local bf16 inference on an RTX 5060 8 GB with thinking and sampling disabled. Generation budgets were 512 tokens for parallel cases and 256 otherwise. The starting batch was 32 for 0.8B BFCL, 16 for 2B and 16 for When2Call and Local Tools. The 2B When2Call run recovered from one out-of-memory error by reducing its batch from 16 to 8. All 4,881 generations finished (1,627 per model). Saved records include the actual final batch size, prompt hashes and revision information.

## Reproduction

Run from the repository root with the pinned Qwen snapshots, project `.venv`, `adapters/fncall` and `data/v2/fncall` present. Keep the BFCL checker in its own CPU environment because it pins dependencies incompatible with the training stack.

```bash
mkdir -p .hf_cache/bfcl
wheel=.hf_cache/bfcl/bfcl_eval-2026.3.23-py3-none-any.whl
curl -fLsS --retry 3 https://files.pythonhosted.org/packages/ba/41/ed458527c770c50225b60bae3b0c3444b26804ee455fa2d8f187018d2cb2/bfcl_eval-2026.3.23-py3-none-any.whl -o "$wheel"
echo "3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a  $wheel" | sha256sum -c -
uv venv --python 3.12 .hf_cache/bfcl-env
uv pip install --python .hf_cache/bfcl-env/bin/python --torch-backend cpu \
  --exclude-newer 2026-04-15 "$wheel"
uv pip install --python .hf_cache/bfcl-env/bin/python soundfile==0.14.0
```

Run generation serially on one GPU. Each external category is saved atomically. Repeating a command reuses completed categories with matching configurations. Choose a different output root for a fresh run.

```bash
set -e
out=runs/fncall_external_v1
for model in lora base base_2b; do
  opts=()
  case "$model" in
    lora) opts=(--adapter-path adapters/fncall) ;;
    base_2b) opts=(--model-id Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc) ;;
  esac
  .venv/bin/python scripts/eval_v2_baselines.py "${opts[@]}" --benchmarks local_tools \
    --batch-size 16 --output-dir "$out/$model" --skip-existing
  .venv/bin/python -m scripts.eval_fncall_external --model "$model" --output-dir "$out"
done
.hf_cache/bfcl-env/bin/python -m scripts.score_fncall_external --output-dir "$out"
```

Inspect `external_metrics.json` and the per-model `*.scored.jsonl` files beside the raw predictions. The scorer verifies paired IDs, identical prompt hashes and matching budgets. Use `--categories simple_python --models lora` to inspect a single completed category. Partial runs do not overwrite the complete summary.
