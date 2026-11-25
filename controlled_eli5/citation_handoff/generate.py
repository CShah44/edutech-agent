"""Freeze ALCE inputs and run the citation handoff intervention."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import FINAL, GROUND, OPTIONS, PLAN, chat as ollama_chat


ARMS = ("aligned", "stale", "translated", "stripped")
STAGES = ("notes", *ARMS)
ORIGINAL = (1, 2, 3, 4, 5)
MARKER = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")
ASQA_FINAL = (
    "Write a 75–95 word answer in one paragraph with no heading or list. "
    "If the question has multiple interpretations, distinguish them and answer "
    "each interpretation the passages cover. Use clear language and short sentences."
)
ASQA_PLAN = (
    "Prepare notes for a 75–95 word answer. List up to four short factual points. "
    "Distinguish the interpretations of the question where relevant. Give a "
    "supporting passage number for each point and flag any important missing evidence. "
    "Return only the notes."
)


def read_json(path):
    return json.loads(path.read_text())


def normalize(text):
    return " ".join(text.casefold().split())


def freeze(args):
    rng = random.Random(args.seed)
    excluded = {
        normalize(item["question"])
        for path in args.exclude
        for item in read_json(path)["items"]
    }
    items = []
    sources = {}
    for dataset, path, count in (
        ("eli5", args.eli5, args.eli5_count), ("asqa", args.asqa, args.asqa_count)
    ):
        if count <= 0 or count % 4:
            raise ValueError("Each dataset count must be a positive multiple of four")
        raw = path.read_bytes()
        candidates = {}
        for row_id, row in enumerate(json.loads(raw)):
            question = row["question"]
            key = normalize(question)
            if not key or key in excluded or key in candidates:
                continue
            docs = [
                {"title": doc["title"], "text": doc["text"]}
                for doc in row.get("docs", [])[:5]
            ]
            if len(docs) != 5 or any(not normalize(doc["text"]) for doc in docs):
                continue
            if len({normalize(doc["text"]) for doc in docs}) != 5:
                continue
            references = row.get("claims", []) if dataset == "eli5" else [
                group["short_answers"] for group in row.get("qa_pairs", [])
                if any(normalize(answer) for answer in group.get("short_answers", []))
            ]
            if references:
                candidates[key] = {
                    "id": f"{dataset}:{row_id}", "dataset": dataset,
                    "question": question, "docs": docs, "references": references,
                }
        chosen = rng.sample(list(candidates.values()), count)
        shifts = [1, 2, 3, 4] * (count // 4)
        rng.shuffle(shifts)
        for item, shift in zip(chosen, shifts):
            item["labels"] = [1 + (label - 1 + shift) % 5 for label in ORIGINAL]
        sources[dataset] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "eligible_unique_questions": len(candidates),
        }
        items.extend(chosen)
    rng.shuffle(items)
    snapshot = {"seed": args.seed, "sources": sources, "items": items}
    with args.output.open("x") as file:
        json.dump(snapshot, file, ensure_ascii=False, indent=2)
        file.write("\n")


def rewrite_notes(notes, labels=None):
    if labels is None:
        return re.sub(r"[ \t]*" + MARKER.pattern, "", notes).strip()
    mapping = dict(zip(ORIGINAL, labels))
    return MARKER.sub(
        lambda marker: re.sub(
            r"\d+", lambda number: str(mapping.get(int(number[0]), number[0])), marker[0]
        ),
        notes,
    )


def prompt(item, stage, notes=""):
    labels = ORIGINAL if stage in ("notes", "aligned") else item["labels"]
    passages = "\n\n".join(
        f"[{label}] {doc['title']}\n{doc['text']}"
        for label, doc in zip(labels, item["docs"])
    )
    context = f"\n\nQuestion:\n{item['question']}\n\nPassages:\n{passages}"
    final = (FINAL if item["dataset"] == "eli5" else ASQA_FINAL) + GROUND
    if stage == "notes":
        return (PLAN if item["dataset"] == "eli5" else ASQA_PLAN) + context
    if stage == "translated":
        notes = rewrite_notes(notes, labels)
    elif stage == "stripped":
        notes = rewrite_notes(notes)
    return f"{final}{context}\n\nNotes to check against the passages and use:\n{notes}\n\n{final}"


def request_gateway(path, body=None):
    key = os.environ["GATEWAY_KEY"]
    request = Request(
        f"http://127.0.0.1:4000/v1/{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(2):
        try:
            with urlopen(request, timeout=135) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code < 500 or attempt:
                raise
        except (TimeoutError, URLError):
            if attempt:
                raise
        time.sleep(2)


def gateway_chat(model, text, cap, reasoning_effort=None):
    body = {
        "model": model, "messages": [{"role": "user", "content": text}],
        "max_tokens": cap, "temperature": 0,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    reply = request_gateway("chat/completions", body)
    choice = reply["choices"][0]
    usage = reply.get("usage") or {}
    return {
        "text": (choice["message"].get("content") or "").strip(),
        "termination": choice.get("finish_reason"),
        "reported_model": reply.get("model"), "usage": usage,
        "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens"),
    }


def read_calls(path):
    calls = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row["id"], row["stage"])
            if key in calls:
                raise ValueError(f"Duplicate generation record {key} in {path}")
            calls[key] = row
    return calls


def generate(args):
    if args.backend == "gateway":
        catalog = {model["id"] for model in request_gateway("models")["data"]}
        if args.model not in catalog:
            raise ValueError(f"Requested model is absent from the live catalog: {args.model}")
    items = read_json(args.snapshot)["items"]
    calls = read_calls(args.output)
    provenance = {
        "model": args.model, "backend": args.backend,
        "options": OPTIONS if args.backend == "ollama" else {
            "temperature": 0, "max_tokens": args.gateway_cap,
            "reasoning_effort": args.gateway_reasoning_effort,
        },
        "snapshot_sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_runner_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "run.py").read_bytes()
        ).hexdigest(),
    }
    manifest = args.output.with_suffix(".manifest.json")
    if manifest.exists() and read_json(manifest) != provenance:
        raise ValueError(f"Existing manifest differs: {manifest}")
    if not manifest.exists():
        with manifest.open("x") as file:
            json.dump(provenance, file, indent=2)
            file.write("\n")
    pending = [
        item for item in items if any((item["id"], stage) not in calls for stage in STAGES)
    ]
    print(f"{args.model}: {len(items) - len(pending)} saved, {len(pending)} pending", flush=True)
    lock = threading.Lock()
    with args.output.open("a") as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def work(item):
            def call(stage, notes=""):
                key = (item["id"], stage)
                if key in calls:
                    return calls[key]["text"]
                text = prompt(item, stage, notes)
                if args.backend == "ollama":
                    result = ollama_chat(args.model, text)
                else:
                    result = gateway_chat(
                        args.model, text, args.gateway_cap, args.gateway_reasoning_effort,
                    )
                record = {
                    "id": item["id"], "stage": stage, "model": args.model,
                    "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), **result,
                }
                with lock:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                return record["text"]

            notes = call("notes")
            arms = list(ARMS)
            random.Random(item["id"]).shuffle(arms)
            for arm in arms:
                call(arm, notes)

        futures = {pool.submit(work, item): item["id"] for item in pending}
        for count, future in enumerate(as_completed(futures), len(items) - len(pending) + 1):
            try:
                future.result()
            except Exception:
                print(f"Generation failed for {futures[future]}", file=sys.stderr, flush=True)
                for task in futures:
                    task.cancel()
                raise
            if count == 1 or count % 10 == 0 or count == len(items):
                print(f"{args.model}: {count}/{len(items)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("freeze")
    prepare.add_argument("eli5", type=Path)
    prepare.add_argument("asqa", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--exclude", type=Path, nargs="+", required=True)
    prepare.add_argument("--seed", type=int, default=20261126)
    prepare.add_argument("--eli5-count", type=int, default=80)
    prepare.add_argument("--asqa-count", type=int, default=40)
    prepare.set_defaults(function=freeze)
    run = commands.add_parser("run")
    run.add_argument("snapshot", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("model")
    run.add_argument("--backend", choices=("ollama", "gateway"), required=True)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--gateway-cap", type=int, default=256)
    run.add_argument("--gateway-reasoning-effort")
    run.set_defaults(function=generate)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
