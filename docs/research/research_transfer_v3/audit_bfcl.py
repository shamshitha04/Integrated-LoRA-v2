"""Replay the pinned checker with native values vs untouched XML parameter text."""

from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.overnight_score_bfcl import LANG_MAP, ast_checker, parse_native_qwen_calls  # noqa: E402

RUN = ROOT / "runs/overnight_benchmarks_v1"


def read(path):
    with path.open() as file:
        rows = [json.loads(line) for line in file if line.strip()]
    by_id = {row["id"]: row for row in rows}
    assert len(by_id) == len(rows)
    return by_id


def check(row, pred, raw):
    if pred["hit_token_cap"] or not pred["thought_closed"]:
        return "capped"
    # Removing type hints only at parse time prevents Python coercion. The checker
    # still receives the full original schema. No output repairs or gold substitutions.
    state, calls = parse_native_qwen_calls(
        pred["final_text"], [] if raw else row["tools"]
    )
    if state != "call":
        return state
    verdict = ast_checker(
        row["function"],
        calls,
        row["ground_truth"],
        LANG_MAP[row["language"]],
        row["category"],
        "integrated-lora",
    )
    return "pass" if verdict["valid"] else verdict["error_type"]


def audit():
    prior = json.loads((RUN / "bfcl_scores.json").read_text())
    out = {"bfcl_eval": version("bfcl-eval")}
    for lang in ("java", "javascript"):
        key = f"bfcl_simple_{lang}"
        rows = read(RUN / "datasets" / f"{key}.jsonl")
        for model in ("base_08b", "fncall", "base_2b"):
            for mode in (0, 1):
                name = f"{key}__{model}__think_{mode}"
                predictions = read(RUN / "predictions" / f"{name}.jsonl")
                assert predictions.keys() == rows.keys()
                pairs = [
                    (check(r, predictions[i], False), check(r, predictions[i], True))
                    for i, r in rows.items()
                ]
                old, new = (Counter(x) for x in zip(*pairs))
                assert old["pass"] == prior[name]["overall"]["hits"]
                out[name] = dict(
                    n=len(rows),
                    original=old,
                    raw=new,
                    gains=sum(a != "pass" and b == "pass" for a, b in pairs),
                    losses=sum(a == "pass" and b != "pass" for a, b in pairs),
                )
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
