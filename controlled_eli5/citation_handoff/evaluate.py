"""Evaluate support under the writer's labels and under the original labels."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from generate import ARMS, ORIGINAL, STAGES, prompt, read_calls, read_json
from reorder import REORDER_ARMS, reordered_prompt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import Entailment, WORD, clean, split_sentences


def alias_text(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " " + " ".join(re.findall(r"[^\W_]+", text)) + " "


def asqa_coverage(answer, groups):
    normalized = alias_text(answer)
    return [
        any(alias.strip() and alias in normalized for alias in map(alias_text, group))
        for group in groups
    ]


def prepare(item, calls, arms):
    notes = calls["notes"]["text"]
    note_markers = set(
        marker for _, indices in split_sentences(notes) for marker in indices if marker in ORIGINAL
    )
    passages = [f"{doc['title']}\n{doc['text']}" for doc in item["docs"]]
    rows = []
    pairs = set()
    for arm in arms:
        text = calls[arm]["text"]
        answer = clean(text)
        sentences = [
            (sentence, marks, [(passage, sentence) for passage in passages])
            for sentence, marks in split_sentences(text)
        ]
        coverage_pairs = [(answer, claim) for claim in item["references"]] if (
            item["dataset"] == "eli5" and answer
        ) else []
        pairs.update(pair for _, _, comparisons in sentences for pair in comparisons)
        pairs.update(coverage_pairs)
        rows.append({
            "id": item["id"], "dataset": item["dataset"], "model": calls[arm]["model"],
            "arm": arm, "words": len(WORD.findall(answer)),
            "capped": calls[arm]["termination"] in ("length", "MAX_TOKENS"),
            "notes_capped": calls["notes"]["termination"] in ("length", "MAX_TOKENS"),
            "notes_valid_markers": sorted(note_markers),
            "notes_empty": not bool(notes),
            "prompt_tokens": calls[arm].get("prompt_eval_count"),
            "output_tokens": calls[arm].get("eval_count"),
            "notes_prompt_tokens": calls["notes"].get("prompt_eval_count"),
            "notes_output_tokens": calls["notes"].get("eval_count"),
            "labels": list(ORIGINAL) if arm == "aligned" else item["labels"],
            "sentences": sentences, "coverage_pairs": coverage_pairs,
            "alias_hits": asqa_coverage(answer, item["references"])
            if item["dataset"] == "asqa" else None,
            "reference_count": len(item["references"]),
        })
    return rows, pairs


def finish(row, probabilities):
    labels = row["labels"]
    note_markers = set(row["notes_valid_markers"])
    row["sentences"] = [
        {
            "text": text, "markers": markers, "valid": valid, "doc_scores": scores,
            "current": max((scores[labels.index(mark)] for mark in markers), default=0.0)
            if valid else 0.0,
            "original": max((scores[mark - 1] for mark in markers), default=0.0)
            if valid else 0.0,
            "original_in_notes": max(
                (scores[mark - 1] for mark in markers if mark in note_markers), default=0.0,
            ) if valid else 0.0,
        }
        for text, markers, pairs in row["sentences"]
        for valid in [bool(markers) and set(markers).issubset(ORIGINAL)]
        for scores in [[probabilities[pair] for pair in pairs]]
    ]
    references = row.pop("coverage_pairs")
    row["reference_scores"] = (
        [probabilities[pair] for pair in references] or [0.0] * row["reference_count"]
    ) if row["dataset"] == "eli5" else None
    return row


def verified_panel(items, generations):
    expected = {(item["id"], stage) for item in items for stage in STAGES}
    panels = [read_calls(path) for path in generations]
    names = set()
    for path, panel in zip(generations, panels):
        if panel.keys() != expected:
            raise ValueError(f"{path}: {len(expected - panel.keys())} missing, "
                             f"{len(panel.keys() - expected)} unexpected calls")
        models = {row["model"] for row in panel.values()}
        if len(models) != 1 or names & models:
            raise ValueError(f"Unexpected model composition in {path}: {models}")
        names.update(models)
        for item in items:
            notes = panel[item["id"], "notes"]["text"]
            for stage in STAGES:
                actual = hashlib.sha256(prompt(item, stage, notes).encode()).hexdigest()
                if panel[item["id"], stage]["prompt_sha256"] != actual:
                    raise ValueError(f"Prompt digest mismatch for {item['id']} and {stage}")
    return panels


def reordered_panel(items, fixed, path):
    reorders = read_calls(path)
    if set(reorders) != {(item["id"], arm) for item in items for arm in REORDER_ARMS}:
        raise ValueError("Incomplete reordered generation panel")
    for item in items:
        notes = fixed[item["id"], "notes"]
        reorders[item["id"], "notes"] = notes
        for arm in REORDER_ARMS:
            row = reorders[item["id"], arm]
            expected = reordered_prompt(item, arm, notes["text"]).encode()
            if row["model"] != notes["model"] or row["prompt_sha256"] != hashlib.sha256(expected).hexdigest():
                raise ValueError(f"Reordered prompt mismatch: {item['id']}, {arm}")
    return reorders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("generations", nargs="+", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reordered", type=Path)
    args = parser.parse_args()
    items = read_json(args.snapshot)["items"]
    panels = verified_panel(items, args.generations)
    arms = ARMS
    if args.reordered:
        if len(panels) != 1:
            parser.error("Specify the single original model panel for the reorder check")
        panels = [reordered_panel(items, panels[0], args.reordered)]
        arms = REORDER_ARMS
    if args.output.exists():
        raise FileExistsError(args.output)
    print(f"Verified {len(items)} questions across {len(panels)} panels. "
          f"Loading {args.checkpoint}", flush=True)
    scorer = Entailment(args.checkpoint, args.batch_size)
    working = args.output.with_suffix(".partial.jsonl")
    with working.open("w") as output:
        for start in range(0, len(items), 8):
            pending = []
            pairs = set()
            for item in items[start:start + 8]:
                for panel in panels:
                    calls = {stage: panel[item["id"], stage] for stage in ("notes", *arms)}
                    rows, batch_pairs = prepare(item, calls, arms)
                    pending.extend(rows)
                    pairs.update(batch_pairs)
            values = scorer.predict(pairs)
            for row in pending:
                row["evaluator"] = args.checkpoint
                output.write(json.dumps(finish(row, values), ensure_ascii=False) + "\n")
            output.flush()
            print(f"{args.checkpoint}: {min(start + 8, len(items))}/{len(items)} questions", flush=True)
    working.replace(args.output)


if __name__ == "__main__":
    main()
