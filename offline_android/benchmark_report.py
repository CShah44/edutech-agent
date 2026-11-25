"""Prepare blinded ratings and summarize an EduTech emulator benchmark."""

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

MODES = ("quick", "adaptive", "full", "revision")
CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


def load_rows(path):
    raw = json.loads(path.read_text())
    return raw["status"], raw["results"]


def ordinal(row):
    text = row["id"] + "\x00" + " ".join(row["answer"].split())
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def blind(rows, only):
    items = {}
    for row in rows:
        if only and row["id"] not in only:
            continue
        items.setdefault(row["id"], {})[ordinal(row)] = row
    for question_id, answers in sorted(items.items()):
        sample = next(iter(answers.values()))
        print(question_id, sample["question"], "sources:", sample["sources"])
        for key, row in sorted(answers.items()):
            print(key, " ".join(row["answer"].split()))
        print()


def measures(rows, ratings):
    covered = [row for row in rows if row["id"][0] != "U"]
    uncovered = [row for row in rows if row["id"][0] == "U"]
    times = [row["milliseconds"] for row in covered]
    grades = [ratings[ordinal(row)] for row in covered]
    return {
        "answerable_n": len(covered),
        "fully_correct": sum(grade[0] == "2" for grade in grades),
        "partly_correct": sum(grade[0] == "1" for grade in grades),
        "grounded": sum(grade[1] == "1" for grade in grades),
        "clear": sum(grade[2] == "1" for grade in grades),
        "citations_present": sum(any(
            int(n) in row["sources"]
            for group in CITATION.findall(row["answer"]) for n in re.findall(r"\d+", group)
        ) for row in covered),
        "median_ms": statistics.median(times) if times else None,
        "latency_range_ms": [min(times), max(times)] if times else None,
        "median_total_tokens": statistics.median(
            sum(call["input"] + call["output"] for call in row["calls"])
            for row in covered
        ) if covered else None,
        "model_calls": dict(sorted(Counter(len(row["calls"]) for row in covered).items())),
        "final_capped": sum(bool(row["calls"]) and row["calls"][-1]["stop"] == "length"
                            for row in covered),
        "intermediate_capped": sum(call["stop"] == "length" for row in covered
                                   for call in row["calls"][:-1]),
        "unanswerable_n": len(uncovered),
        "abstained": sum(ratings[ordinal(row)] == "A" for row in uncovered),
    }


def analyze(status, rows, rating_path):
    if status != "complete":
        raise ValueError(f"Benchmark status is {status!r}")
    if len({(r["id"], r["mode"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate question/mode pairs")
    with rating_path.open(newline="") as stream:
        ratings = {row["blind_id"]: row["grade"] for row in csv.DictReader(stream)}
    for row in rows:
        key = ordinal(row)
        grade = ratings.get(key, "")
        oracle = r"[AG]" if row["id"].startswith("U") else r"[012][01][01]"
        if not re.fullmatch(oracle, grade):
            raise ValueError(f"Missing or invalid rating for {row['id']} ({key})")
    paired_ids = {row["id"] for row in rows if row["mode"] == "revision"
                  and len(row["calls"]) == 2 and not row["id"].startswith("U")}
    modes = {m: [row for row in rows if row["mode"] == m] for m in MODES}
    paired = {m: {r["id"]: r for r in modes[m] if r["id"] in paired_ids} for m in MODES}
    single = {m: {r["id"]: r for r in modes[m] if r["id"].startswith("S")}
              for m in ("quick", "adaptive")}
    comparisons = {}
    for baseline in ("quick", "full", "revision"):
        differences = [
            int(ratings[ordinal(paired["adaptive"][key])][0])
            - int(ratings[ordinal(paired[baseline][key])][0])
            for key in paired_ids
        ]
        comparisons[baseline] = {
            "adaptive_better": sum(d > 0 for d in differences),
            "tied": differences.count(0),
            "adaptive_worse": sum(d < 0 for d in differences),
        }
    return {
        "questions": len({r["id"] for r in rows}),
        "rows": len(rows),
        "gold_passages_retrieved": sum(
            set(row["expectedSources"]) <= set(row["sources"])
            for row in modes["quick"] if row["expectedSources"]
        ),
        "all": {m: measures(modes[m], ratings) for m in MODES},
        "single_part_questions_with_different_quick_and_adaptive_outputs": sorted(
            key for key, row in single["quick"].items()
            if ordinal(row) != ordinal(single["adaptive"][key])
        ),
        "paired_two_call_questions": sorted(paired_ids),
        "paired_two_call_comparison": {m: measures(list(paired[m].values()), ratings) for m in MODES},
        "paired_factual_grade_comparisons": comparisons,
        "out_of_scope_by_retrieval": {
            m: {
                name: {
                    "questions": sum(r["id"][0] == "U" and bool(r["sources"]) == matched for r in modes[m]),
                    "abstained": sum(r["id"][0] == "U" and bool(r["sources"]) == matched
                                     and ratings[ordinal(r)] == "A" for r in modes[m]),
                }
                for name, matched in (("no_passage", False), ("with_passage", True))
            }
            for m in MODES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--blind", nargs="*", metavar="QUESTION_ID")
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    status, rows = load_rows(args.results)
    if args.blind is not None:
        blind(rows, args.blind)
    elif args.ratings:
        print(json.dumps(analyze(status, rows, args.ratings), indent=2))
    else:
        parser.error("Use --blind or --ratings")


if __name__ == "__main__":
    main()
