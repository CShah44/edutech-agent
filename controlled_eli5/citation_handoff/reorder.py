"""Repeat the shifted handoff after physically reordering the five passages."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate import ORIGINAL, gateway_chat, prompt, read_calls, read_json, request_gateway, rewrite_notes


REORDER_ARMS = ("stale", "translated")


def reordered_prompt(item, arm, notes):
    positions = sorted(range(len(ORIGINAL)), key=item["labels"].__getitem__)
    rotated = {**item, "docs": [item["docs"][index] for index in positions]}
    if arm == "translated":
        notes = rewrite_notes(notes, item["labels"])
    return prompt(rotated, "aligned", notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("canonical_generation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    items = read_json(args.snapshot)["items"]
    fixed = read_calls(args.canonical_generation)
    saved = read_calls(args.output)
    config = read_json(args.canonical_generation.with_suffix(".manifest.json"))
    model = config["model"]
    if config["backend"] != "gateway" or model not in {
        row["id"] for row in request_gateway("models")["data"]
    }:
        raise ValueError(f"Original gateway model is unavailable: {model}")
    tasks = []
    for item in items:
        order = list(REORDER_ARMS)
        random.Random(item["id"] + ":reordered").shuffle(order)
        for arm in order:
            if (item["id"], arm) not in saved:
                tasks.append((item, arm))

    def generate(task):
        item, arm = task
        text = reordered_prompt(item, arm, fixed[item["id"], "notes"]["text"])
        return {
            "id": item["id"], "stage": arm, "model": model,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            **gateway_chat(model, text, config["options"]["max_tokens"],
                           config["options"]["reasoning_effort"]),
        }

    with args.output.open("a") as file, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, result in enumerate(pool.map(generate, tasks), len(saved) + 1):
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            if count % 20 == 0:
                print(f"Reordered calls: {count}/{len(items) * len(REORDER_ARMS)}", flush=True)


if __name__ == "__main__":
    main()
