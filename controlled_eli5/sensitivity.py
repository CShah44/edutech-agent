"""Extend only capped first passes in a matched-budget sensitivity analysis."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import OPTIONS, chat, follow_up, prompts


SENSITIVITY_N = 30


def extend(row, item, cap):
    _, final_prompt, plan_prompt = prompts(item)
    calls = row["calls"]
    model = row["model"]
    for method, intermediate, first_prompt in (
        ("revision", "rag", final_prompt),
        ("plan", "notes", plan_prompt),
    ):
        if calls[intermediate]["termination"] == "length":
            original = calls[intermediate]["text"]
            calls[intermediate] = chat(model, first_prompt, token_cap=cap)
            new = calls[intermediate]["text"]
            if new != original:
                calls[method] = chat(model, follow_up(final_prompt, method, new))
    return row


def run(args):
    if args.cap <= OPTIONS["num_predict"]:
        raise ValueError("The sensitivity cap must exceed the original cap")
    sample = json.loads(args.snapshot.read_text())["items"][:SENSITIVITY_N]
    items = {item["id"]: item for item in sample}
    args.output.mkdir(parents=True, exist_ok=True)
    for source in args.generations:
        rows = [row for line in source.read_text().splitlines()
                if (row := json.loads(line))["id"] in items]
        if len(rows) != len(items) or {row["id"] for row in rows} != items.keys():
            raise ValueError(f"{source}: generation is incomplete")
        destination = args.output / source.name
        done = set()
        if destination.exists():
            done = {json.loads(line)["id"] for line in destination.read_text().splitlines()}
        pending = [row for row in rows if row["id"] not in done]
        with destination.open("a") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
            for count, row in enumerate(
                pool.map(lambda row: extend(row, items[row["id"]], args.cap), pending),
                start=len(done) + 1,
            ):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                if count % 10 == 0 or count == len(rows):
                    print(f"{source.stem}: {count}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("generations", nargs="+", type=Path)
    parser.add_argument("--cap", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
