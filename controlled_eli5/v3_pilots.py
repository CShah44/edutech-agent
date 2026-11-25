"""Run and score fixed-evidence ELI5 and reranked citation handoff pilots."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from citation_handoff.generate import ASQA_FINAL, MARKER, ORIGINAL, normalize
from run import FINAL, GROUND, chat


MODEL = "llama3.2:latest"
SEED = 6271
CAP = 192
LAY = (
    "Answer the question directly for a non-specialist in 400–600 characters "
    "excluding citation numbers. Explain the main mechanism in everyday words. "
    "Use one paragraph with no heading or list."
)
ARMS = {"eli5": ("direct", "rag", "roles"),
        "handoff": ("stale", "translated", "stable")}


def load(path):
    return json.loads(path.read_text())


def freeze(args):
    source = args.alce.read_bytes()
    excluded = {
        normalize(row["question"])
        for path in args.exclude for row in load(path)["items"]
    }
    eligible = {}
    for index, row in enumerate(json.loads(source)):
        question = normalize(row["question"])
        docs = row.get("docs", [])[:5]
        if question and question not in excluded and row.get("claims") and len(docs) == 5:
            if len({normalize(doc["text"]) for doc in docs} - {""}) == 5:
                eligible.setdefault(question, {
                    "id": f"eli5:{index}", "dataset": "eli5", "question": row["question"],
                    "docs": [{"title": doc["title"], "text": doc["text"]} for doc in docs],
                    "references": row["claims"],
                })
    rng = random.Random(SEED)
    handoff_source = load(args.handoff)["items"]
    handoff = rng.sample([r for r in handoff_source if r["dataset"] == "eli5"], 20)
    handoff += rng.sample([r for r in handoff_source if r["dataset"] == "asqa"], 12)
    plan = {
        "seed": SEED, "eli5_source_sha256": hashlib.sha256(source).hexdigest(),
        "eli5": rng.sample(list(eligible.values()), 32), "handoff": handoff,
    }
    with args.output.open("x") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def context(question, docs, labels):
    passages = "\n\n".join(
        f"[{label}] {doc['title']}\n{doc['text']}" for label, doc in zip(labels, docs)
    )
    return f"\n\nQuestion:\n{question}\n\nPassages:\n{passages}"


def run_eli5(item):
    question = item["question"]
    query = f"\n\nQuestion:\n{question}"
    evidence = context(question, item["docs"], ORIGINAL)
    answers = {}
    for arm in shuffled(ARMS["eli5"], item["id"]):
        if arm == "direct":
            calls = [chat(MODEL, LAY + query, CAP)]
        elif arm == "rag":
            calls = [chat(MODEL, LAY + GROUND + evidence, CAP)]
        else:
            breakdown = chat(MODEL, "List up to three aspects of the question to "
                             "explain. Focus on definitions and causal relationships." + query, CAP)
            reasoning = chat(MODEL, "Outline the main causal mechanism in short bullets. "
                             "Flag uncertainty." + query + "\nAspects:\n" + breakdown["text"], CAP)
            extraction = chat(MODEL, "Extract up to four relevant facts from the passages. "
                               "Attach the passage number to each fact. Flag evidence gaps." + evidence, CAP)
            synthesis = chat(MODEL, "Select and order up to four points that answer the "
                              "question and explain its mechanism. Prefer evidence-backed points "
                              "and retain their citation numbers." + query + "\nReasoning:\n" +
                              reasoning["text"] + "\nExtracted facts:\n" + extraction["text"], CAP)
            writer = chat(MODEL, LAY + GROUND + evidence + "\n\nSelected points:\n" +
                          synthesis["text"], CAP)
            calls = [breakdown, reasoning, extraction, synthesis, writer]
        answers[arm] = {"calls": calls, "docs": list(ORIGINAL)}
    return answers


def rerank(item):
    """Rerank the fixed candidates by query BM25, keeping four passages."""
    terms = set(re.findall(r"\w+", item["question"].casefold()))
    counts = [Counter(re.findall(r"\w+", (doc["title"] + " " + doc["text"]).casefold()))
              for doc in item["docs"]]
    lengths = [sum(doc.values()) for doc in counts]
    avg_length = sum(lengths) / len(counts)
    weights = {}
    for term in sorted(terms):
        df = sum(term in doc for doc in counts)
        weights[term] = math.log1p((len(counts) - df + 0.5) / (df + 0.5))
    scores = [
        sum(weight * (doc[term] * 2.2) /
            (doc[term] + 1.2 * (0.25 + 0.75 * length / avg_length))
            for term, weight in weights.items())
        for doc, length in zip(counts, lengths)
    ]
    return sorted(ORIGINAL, key=lambda label: (-scores[label - 1], label))[:4]


def rewrite(notes, mapping):
    def substitute(match):
        ids = (int(label) for label in re.findall(r"\d+", match[0]))
        kept = [str(mapping.get(label, label)) for label in ids if mapping.get(label, label) is not None]
        return "[" + ", ".join(kept) + "]" if kept else ""
    return MARKER.sub(substitute, notes)


def shuffled(arms, question_id):
    order = list(arms)
    random.Random(f"{SEED}:{question_id}").shuffle(order)
    return order


def run_handoff(item, notes):
    order = rerank(item)
    docs = [item["docs"][label - 1] for label in order]
    local_labels = dict.fromkeys(ORIGINAL) | dict(zip(order, range(1, len(order) + 1)))
    stable_labels = dict.fromkeys(ORIGINAL) | {label: label for label in order}
    final = (FINAL if item["dataset"] == "eli5" else ASQA_FINAL) + GROUND
    answers = {}
    for arm in shuffled(ARMS["handoff"], item["id"]):
        labels = order if arm == "stable" else list(range(1, len(order) + 1))
        writer_notes = notes if arm == "stale" else rewrite(
            notes, stable_labels if arm == "stable" else local_labels)
        writer_context = context(item["question"], docs, labels)
        result = chat(MODEL, final + writer_context +
                      "\n\nNotes to check against the passages and use:\n" +
                      writer_notes + "\n\n" + final, CAP)
        answers[arm] = {"calls": [result], "docs": order, "labels": labels}
    return answers


def run(args):
    items = load(args.snapshot)[args.study]
    plans = {}
    if args.study == "handoff":
        plans = {row["id"]: row["text"] for row in read_rows(args.plans)
                 if row["stage"] == "notes" and row["model"] == MODEL}
        if not {item["id"] for item in items} <= plans.keys():
            raise ValueError("Missing archived plans for the handoff pilot")
    finished = {row["id"] for row in read_rows(args.output)} if args.output.exists() else set()
    pending = [item for item in items if item["id"] not in finished]

    def work(item):
        results = run_eli5(item) if args.study == "eli5" else run_handoff(item, plans[item["id"]])
        return {"id": item["id"], "model": MODEL, "answers": results,
                **({"notes": plans[item["id"]]} if args.study == "handoff" else {})}

    with args.output.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(work, pending), len(finished) + 1):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{args.study}: {index}/{len(items)}", flush=True)


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def score(args):
    import torch
    from score import Entailment, WORD, clean, split_sentences

    items = {item["id"]: item for item in load(args.snapshot)[args.study]}
    rows = read_rows(args.generations)
    if len(rows) != len(items) or {row["id"] for row in rows} != items.keys():
        raise ValueError("Expected one complete generation record per question")
    precision = {"float32": torch.float32, "float16": torch.float16}
    evaluator = Entailment(args.checkpoint, args.batch_size, dtype=precision[args.precision])
    with args.output.open("w") as stream:
        for term in rows:
            item = items[term["id"]]
            if term["answers"].keys() != set(ARMS[args.study]):
                raise ValueError(f"Incomplete writer arms for {term['id']}")
            for arm, run in term["answers"].items():
                text = run["calls"][-1]["text"]
                clean_text = clean(text)
                docs = [item["docs"][number - 1] for number in run["docs"]]
                labels = run.get("labels", list(ORIGINAL))
                sentences = split_sentences(text)
                observed = [[(doc["title"] + "\n" + doc["text"], sentence)
                             for doc in docs] for sentence, _ in sentences]
                claims = ([(clean_text, ref) for ref in item["references"]]
                          if item["dataset"] == "eli5" and clean_text else [])
                predictions = evaluator.predict([pair for group in observed for pair in group] + claims)
                if not all(math.isfinite(value) for value in predictions.values()):
                    raise ValueError(f"Non-finite entailment score for {term['id']}/{arm}")
                values = {
                    "id": term["id"], "dataset": item["dataset"], "arm": arm,
                    "claims": [predictions[pair] for pair in claims],
                    "reference_count": len(item["references"]),
                    "chars": len(clean_text), "words": len(WORD.findall(clean_text)),
                    "capped_stages": sum(call["termination"] == "length" for call in run["calls"]),
                    "tokens": sum(call["prompt_eval_count"] + call["eval_count"] for call in run["calls"]),
                    "sentences": [
                        {"markers": indices, "scores": dict(zip(labels, (predictions[p] for p in pairs)))}
                        for (_, indices), pairs in zip(sentences, observed)
                    ],
                }
                stream.write(json.dumps(values, allow_nan=False) + "\n")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    freeze_parser = commands.add_parser("freeze")
    for name in ("alce", "handoff", "output"):
        freeze_parser.add_argument(name, type=Path)
    freeze_parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    freeze_parser.set_defaults(function=freeze)
    for function in (run, score):
        command = commands.add_parser(function.__name__)
        command.add_argument("study", choices=ARMS)
        command.add_argument("snapshot", type=Path)
        command.add_argument("output", type=Path)
        if function is run:
            command.add_argument("--plans", type=Path)
            command.add_argument("--workers", type=int, default=2)
        else:
            command.add_argument("generations", type=Path)
            command.add_argument("checkpoint")
            command.add_argument("--batch-size", type=int, default=16)
            command.add_argument("--precision", choices=("float32", "float16"), default="float32")
        command.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
