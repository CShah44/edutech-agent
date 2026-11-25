"""Test one added citation instruction on questions outside the main experiment."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import MODELS, chat, follow_up, prompts


CUE = (
    "For each factual sentence based on a point in the notes, check its source in "
    "the original passages and carry the supporting passage number into the final "
    "sentence. Put that number before the final punctuation."
)


def generate(item):
    model = MODELS[0]
    _, final_prompt, plan_prompt = prompts(item)
    notes = chat(model, plan_prompt)
    base = follow_up(final_prompt, "plan", notes["text"])
    prompts_by_method = {"plan": base, "plan_cue": base + "\n\n" + CUE}
    order = list(prompts_by_method)
    random.Random(item["id"]).shuffle(order)
    calls = {method: chat(model, prompts_by_method[method]) for method in order}
    calls["notes"] = notes
    return {"id": item["id"], "model": model, "calls": calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    items = json.loads(args.snapshot.read_text())["items"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.read_text().splitlines()}
    remaining = [item for item in items if item["id"] not in done]
    with args.output.open("a") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, row in enumerate(pool.map(generate, remaining), len(done) + 1):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if count % 5 == 0 or count == len(items):
                print(f"Citation cue: {count}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
