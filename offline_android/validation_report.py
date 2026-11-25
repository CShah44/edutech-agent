"""Prepare blind ratings and verify the paired Android validation."""

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from benchmark_report import CITATION, load_rows, ordinal

MODES = ("quick", "evidence")


def blind(rows):
    shown = set()
    for row in sorted(rows, key=lambda r: (r["id"], ordinal(r))):
        key = ordinal(row)
        if key not in shown:
            print(row["id"], key, row["question"])
            print("Expected:", row["expected"] or "Abstain")
            print("Passages:", row["sources"])
            print("Answer:", " ".join(row["answer"].split()), end="\n\n")
            shown.add(key)


def verify_extraction(row, corpus):
    selected = row["selected"]
    candidates = row["candidates"]
    ids = list(dict.fromkeys(item["passage"] for item in selected))
    if any(item["text"] not in corpus.get(item["passage"], "") for item in candidates):
        raise ValueError(f"Candidate text did not match the frozen source for {row['id']}")
    if (any(item not in candidates for item in selected) or len(selected) > 4
            or ids != row["sources"] or (selected and len(row["calls"]) != 1)):
        raise ValueError(f"Invalid selected evidence for {row['id']}")
    expected = (" ".join(f'{item["text"]} [{item["passage"]}]' for item in selected)
                if selected else "The science passages on this phone do not cover that question well enough.")
    if row["answer"] != expected:
        raise ValueError(f"Answer did not reproduce the selected source text for {row['id']}")


def summarize(status, rows, rating_path, corpus_path):
    if status != "complete":
        raise ValueError(f"Validation status is {status!r}")
    by_mode = {mode: {r["id"]: r for r in rows if r["mode"] == mode} for mode in MODES}
    if not rows or set(by_mode["quick"]) != set(by_mode["evidence"]) or sum(map(len, by_mode.values())) != len(rows):
        raise ValueError("Expected exactly one row per question and mode")
    corpus = {item["id"]: item["text"] for item in json.loads(corpus_path.read_text())}
    with rating_path.open(newline="") as stream:
        ratings = {row["blind_id"]: row["grade"] for row in csv.DictReader(stream)}
    for row in rows:
        pattern = r"[AG]" if row["expected"] is None else r"[012][01][01]"
        if not re.fullmatch(pattern, ratings.get(ordinal(row), "")):
            raise ValueError(f"Missing or invalid rating for {row['id']} ({ordinal(row)})")
        if row["mode"] == "evidence":
            verify_extraction(row, corpus)
    modes = {}
    for mode, items in by_mode.items():
        covered = [row for row in items.values() if row["expected"] is not None]
        uncovered = [row for row in items.values() if row["expected"] is None]
        counts = Counter(ratings[ordinal(row)][0] for row in covered)
        latencies = [row["milliseconds"] for row in covered if row["calls"]]
        modes[mode] = {
            "answerable": len(covered),
            "fully_correct": counts["2"],
            "partly_correct": counts["1"],
            "answerable_passed_without_answer": sum(row["answer"].startswith("The science passages")
                                                      for row in covered),
            "unanswerable": len(uncovered),
            "appropriately_abstained": sum(ratings[ordinal(row)] == "A" for row in uncovered),
            "unanswerable_with_legacy_passage_matches": sum(bool(by_mode["quick"][r["id"]]["sources"])
                                                              for r in uncovered),
            "abstained_with_legacy_passage_matches": sum(
                bool(by_mode["quick"][r["id"]]["sources"]) and ratings[ordinal(r)] == "A"
                for r in uncovered
            ),
            "fully_grounded": sum(ratings[ordinal(row)][1] == "1" for row in covered),
            "any_citation": sum(bool(CITATION.search(row["answer"])) for row in covered),
            "median_answerable_ms": statistics.median(row["milliseconds"] for row in covered),
            "median_answerable_with_model_call_ms": statistics.median(latencies) if latencies else None,
            "model_calls_all_questions": sum(len(row["calls"]) for row in items.values()),
        }
    return {
        "questions": len(by_mode["quick"]),
        "runs": len(rows),
        "evidence_answers_verified_as_exact_source_sentences": sum(
            bool(row["selected"]) for row in by_mode["evidence"].values()
        ),
        "modes": modes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    status, rows = load_rows(args.results)
    if args.ratings:
        if args.corpus is None:
            parser.error("Use --corpus with --ratings")
        print(json.dumps(summarize(status, rows, args.ratings, args.corpus), indent=2))
    else:
        blind(rows)


if __name__ == "__main__":
    main()
