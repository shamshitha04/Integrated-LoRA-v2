"""Generate local, non-executing BFCL and When2Call predictions. See docs/research/FNCALL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v2/fncall"
OUTPUT = ROOT / "runs/fncall_external_v1"
VERSION = "2026.3.23"
WHEEL = ROOT / f".hf_cache/bfcl/bfcl_eval-{VERSION}-py3-none-any.whl"
SHA256 = "3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"
BFCL = {"simple_python": 400, "multiple": 200, "parallel": 200, "parallel_multiple": 200, "irrelevance": 240}
W2C = "when2call_generation"
CATEGORIES = (*BFCL, W2C)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(category):
    if category == W2C:
        # Matched triplets test whether the model changes its action as evidence changes.
        groups = defaultdict(dict)
        with (DATA / "test_when2call_mcq.jsonl").open() as stream:
            for row in map(json.loads, stream):
                if row["tools"]:
                    groups[row["source_id"]][row["correct_answer"]] = row
        labels = ("tool_call", "request_for_info", "cannot_answer")
        eligible = [key for key, group in groups.items() if set(group) == set(labels)]
        selected = sorted(eligible, key=lambda key: hashlib.sha256(f"42:{key}".encode()).digest())[:100]
        if len(selected) != 100:
            raise ValueError("Expected at least 100 complete When2Call triplets")
        return [groups[key][label] for key in selected for label in labels]

    if digest(WHEEL) != SHA256:
        raise ValueError("Incorrect bfcl-eval wheel checksum")
    with zipfile.ZipFile(WHEEL) as archive:

        def read(prefix=""):
            name = f"bfcl_eval/data/{prefix}BFCL_v4_{category}.json"
            return list(map(json.loads, archive.read(name).splitlines()))

        rows = read()
        ids = {r["id"] for r in rows}
        if len(rows) != BFCL[category] or len(ids) != len(rows):
            raise ValueError(f"Unexpected IDs in {category}")
        if category != "irrelevance":
            gold = read("possible_answer/")
            answers = {r["id"]: r["ground_truth"] for r in gold}
            if len(gold) != len(rows) or answers.keys() != ids:
                raise ValueError("Mismatched BFCL answers")
            for row in rows:
                row["ground_truth"] = answers[row["id"]]
        return rows


def normalize(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def held_out_check():
    known = set()
    for split in ("train", "val"):
        with (DATA / f"{split}.jsonl").open() as stream:
            for row in map(json.loads, stream):
                known.update(normalize(m["content"]) for m in row["messages"] if m["role"] == "user")
    with (DATA / "test_when2call_mcq.jsonl").open() as stream:
        existing = {normalize(r["question"]) for r in map(json.loads, stream)}
    report = {}
    for category in CATEGORIES:
        rows = load_cases(category)
        prompts = [
            normalize(r["question"] if category == W2C else r["question"][0][0]["content"]) for r in rows
        ]
        report[category] = dict(
            n=len(rows),
            unique=len(set(prompts)),
            train_val=sum(q in known for q in prompts),
            when2call=sum(q in existing for q in prompts),
        )
    return report


def tool_schema(node):
    # Keep parameter names, defaults and descriptions. Only translate Python type names.
    out = dict(node)
    if "type" in out:
        out["type"] = {"dict": "object", "float": "number", "tuple": "array"}.get(node["type"], node["type"])
        if out["type"] == "any":
            del out["type"]
    if "properties" in out:
        out["properties"] = {k: tool_schema(v) for k, v in node["properties"].items()}
    if "items" in out:
        out["items"] = tool_schema(node["items"])
    return out


def prompt_row(row):
    if "tools" in row:
        return {"question": row["question"], "tools": row["tools"]}
    (turn,) = row["question"]
    tools = [
        {"type": "function", "function": dict(f, parameters=tool_schema(f["parameters"]))}
        for f in row["function"]
    ]
    return {"messages": turn, "tools": tools}


def generate(args):
    from scripts import eval_v2_baselines as ev
    from peft import PeftModel

    folder = args.output_dir / args.model
    folder.mkdir(parents=True, exist_ok=True)
    options = {}
    if args.model == "base_2b":
        options = dict(model_id="Qwen/Qwen3.5-2B", revision="15852e8c16360a2fea060d615a32b45270f8a8fc")
    model, tokenizer, info = ev.load_base_model_and_tokenizer(**options)
    if args.model == "lora":
        adapter = ROOT / "adapters/fncall"
        info["adapter_sha256"] = digest(adapter / "adapter_model.safetensors")
        model = PeftModel.from_pretrained(model, str(adapter), adapter_name="eval_adapter")
        model.set_adapter("eval_adapter")
    tokenizer.padding_side = "left"
    eos = ev.get_eos_token_ids(model, tokenizer)
    for name in args.categories:
        path = folder / f"{name}.json"
        rows = load_cases(name)
        prompts = ev._build_prompts([prompt_row(row) for row in rows], tokenizer)
        limit = 512 if "parallel" in name else 256
        batch = args.batch_size or (16 if args.model == "base_2b" or name == W2C else 32)
        config = dict(
            **info,
            category=name,
            bfcl_sha256=SHA256,
            max_new_tokens=limit,
            batch_size=batch,
            enable_thinking=False,
            do_sample=False,
            prompts_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        )
        if path.exists():
            if json.loads(path.read_text())["config"] != config:
                raise ValueError(f"Existing run differs, choose a new output directory: {path}")
            continue
        ev.torch.cuda.empty_cache()
        ev.torch.cuda.reset_peak_memory_stats()
        gen = ev._generate(model, tokenizer, prompts, batch, limit, eos, f"{args.model}/{name}")
        outputs = [
            dict(id=r["id"], prediction=p, hit_token_cap=c)
            for r, p, c in zip(rows, gen.pop("predictions"), gen.pop("hit_token_cap"), strict=True)
        ]
        gen["peak_allocated_mb"] = round(ev.torch.cuda.max_memory_allocated() / 2**20, 1)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(config=config, resources=gen, outputs=outputs), ensure_ascii=False))
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["base", "base_2b", "lora"], required=True)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    report = held_out_check()
    print(report, flush=True)
    if any(r["train_val"] for r in report.values()):
        raise ValueError("Prompt overlap with training or validation")
    generate(args)
