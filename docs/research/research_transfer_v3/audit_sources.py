"""Count raw terminal-turn candidates among already selected v2 train parents."""

import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.data import prep_fncall as prep  # noqa: E402

SOURCES = {
    "toolace": "Team-ACE--ToolACE/snapshots/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json",
    "glaive": "glaiveai--glaive-function-calling-v2/snapshots/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac/glaive-function-calling-v2.json",
}


def candidate(name, raw):
    if name == "toolace":
        turns = raw["conversations"]
        if [m["from"] for m in turns[-2:]] != ["tool", "assistant"]:
            return None
        value = turns[-1]["value"]
        if prep._parse_pythonic_calls(value):
            return None
        return turns[-2]["value"], value
    chat = raw["chat"]
    spans = list(prep._GLAIVE_TURN_RE.finditer(chat))
    if [m["role"] for m in spans[-2:]] != ["FUNCTION RESPONSE", "ASSISTANT"]:
        return None
    value = chat[spans[-1].end() :].replace("<|endoftext|>", "")
    if prep._parse_functioncall_blocks(value):
        return None
    return chat[spans[-2].end() : spans[-1].start()], value


def count(name, path, ids):
    with (ROOT / ".hf_cache" / ("datasets--" + path)).open() as file:
        data = json.load(file)
    counts = Counter()
    for key in ids:
        if not key.startswith(name + "_"):
            continue
        counts["v2_train_parents"] += 1
        pair = candidate(name, data[int(key.split("_")[-1])])
        if not pair or not all(v.strip() for v in pair):
            continue
        counts["raw_terminal_text_candidates"] += 1
        if len(prep._clean_text(pair[0])) > prep.TOOL_RESPONSE_MAX_CHARS:
            counts["response_over_existing_char_limit"] += 1
    return counts


if __name__ == "__main__":
    with (ROOT / "data/v2/fncall/train.jsonl").open() as file:
        ids = [json.loads(line)["id"] for line in file]
    print(json.dumps({k: count(k, v, ids) for k, v in SOURCES.items()}, indent=2))
