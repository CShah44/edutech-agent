"""Freeze ALCE inputs and run a paired ELI5 generation experiment with Ollama."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


MODELS = ("llama3.2:latest", "mistral:latest")
METHODS = ("direct", "rag", "revision", "plan")
FINAL = (
    "Write a 75–95 word explanation for a curious reader without specialist "
    "knowledge. Answer the question directly and explain the main reason or "
    "mechanism. Use everyday words and short sentences. Return one paragraph "
    "with no heading or list."
)
GROUND = (
    " Use the passages as your factual basis. Attach the supporting passage "
    "number, such as [1], immediately before each factual sentence's final "
    "punctuation. You may attach several numbers if needed. If the passages "
    "provide limited evidence, state the limitation briefly and avoid unsupported details."
)
PLAN = (
    "Prepare notes for a 75–95 word explanation for a non-specialist. List up "
    "to four short, question-relevant factual points. Give a supporting passage "
    "number for each point, order the points to explain the mechanism, and flag "
    "any important missing evidence. Return only the notes."
)
OPTIONS = {"temperature": 0, "seed": 191, "num_ctx": 3072, "num_predict": 160}


def freeze(args):
    raw = args.source.read_bytes()
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    excluded = set()
    if args.exclude:
        earlier = json.loads(args.exclude.read_text())
        if earlier["source_sha256"] != digest:
            raise ValueError("The excluded snapshot was drawn from a different source")
        excluded = {item["id"] for item in earlier["items"]}
    eligible = [
        (index, row) for index, row in enumerate(data)
        if index not in excluded and row.get("claims") and len(row.get("docs", [])) >= 5
    ]
    unique = {}
    for index, row in eligible:
        question = " ".join(row["question"].casefold().split())
        unique.setdefault(question, (index, row))
    chosen = random.Random(args.seed).sample(list(unique.values()), args.count)
    examples = [
        {"id": index, "question": row["question"], "claims": row["claims"],
         "docs": row["docs"][:5]}
        for index, row in chosen
    ]
    result = {
        "source_sha256": digest,
        "source_filename": "eli5_eval_bm25_top100.json",
        "eligible_unique_questions": len(unique), "seed": args.seed, "items": examples,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Froze {len(examples)} of {len(unique)} eligible questions", flush=True)


def chat(model, prompt, token_cap=OPTIONS["num_predict"]):
    body = {
        "model": model, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "keep_alive": "90s", "options": {**OPTIONS, "num_predict": token_cap},
    }
    request = Request("http://127.0.0.1:11434/api/chat",
                      json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=150) as response:
                result = json.load(response)
            return {
                "text": result["message"]["content"].strip(),
                "termination": result.get("done_reason"),
                **{key: result[key] for key in (
                    "prompt_eval_count", "eval_count", "prompt_eval_duration",
                    "eval_duration", "total_duration", "load_duration",
                ) if key in result},
            }
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def prompts(item):
    question = "\n\nQuestion:\n" + item["question"]
    passages = "\n\nPassages:\n" + "\n\n".join(
        f"[{i}] {doc['title']}\n{doc['text']}"
        for i, doc in enumerate(item["docs"], 1)
    )
    return FINAL + question, FINAL + GROUND + question + passages, PLAN + question + passages


def follow_up(final_prompt, method, intermediate):
    instruction = {"revision": "Draft to check against the passages and revise:",
                   "plan": "Notes to check against the passages and use:"}[method]
    return f"{final_prompt}\n\n{instruction}\n{intermediate}\n\n{FINAL}{GROUND}"


def generate(model, item):
    direct_prompt, final_prompt, plan_prompt = prompts(item)
    calls = {}
    order = list(METHODS)
    random.Random(item["id"]).shuffle(order)
    for method in order:
        if method == "direct":
            calls[method] = chat(model, direct_prompt)
        elif method == "rag":
            if "rag" not in calls:
                calls["rag"] = chat(model, final_prompt)
        elif method == "revision":
            if "rag" not in calls:
                calls["rag"] = chat(model, final_prompt)
            calls[method] = chat(model, follow_up(final_prompt, method, calls["rag"]["text"]))
        elif method == "plan":
            calls["notes"] = chat(model, plan_prompt)
            calls[method] = chat(model, follow_up(final_prompt, method, calls["notes"]["text"]))
    return {"id": item["id"], "model": model, "calls": calls}


def run(args):
    items = json.loads(args.snapshot.read_text())["items"]
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        path = args.output / (model.replace(":", "-") + ".jsonl")
        done = set()
        if path.exists():
            done = {json.loads(line)["id"] for line in path.read_text().splitlines()}
        pending = [row for row in items if row["id"] not in done]
        print(f"{model}: {len(done)} saved, {len(pending)} pending", flush=True)
        with path.open("a") as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
            paired_outputs = pool.map(lambda item: generate(model, item), pending)
            for count, result in enumerate(paired_outputs, len(done) + 1):
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                if count == 1 or count % 5 == 0 or count == len(items):
                    print(f"{model}: {count}/{len(items)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--count", type=int, default=100)
    prep.add_argument("--seed", type=int, default=20261125)
    prep.add_argument("--exclude", type=Path)
    prep.set_defaults(function=freeze)
    experiment = commands.add_parser("run")
    experiment.add_argument("snapshot", type=Path)
    experiment.add_argument("output", type=Path)
    experiment.add_argument("--models", nargs="+", default=MODELS)
    experiment.add_argument("--workers", type=int, default=2)
    experiment.set_defaults(function=run)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
