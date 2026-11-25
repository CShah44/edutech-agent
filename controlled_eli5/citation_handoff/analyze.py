"""Summarize complete paired panels with a stratified question bootstrap."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

from generate import ARMS, read_json


CONTRASTS = (
    ("translated", "stale"),
    ("stale", "aligned"),
    ("translated", "aligned"),
    ("stripped", "stale"),
    ("translated", "stripped"),
)


def fraction(values):
    return mean(values) if values else 0.0


def metrics(row, threshold):
    sentences = row["sentences"]
    positions = {marker: index for index, marker in enumerate(row["labels"])}
    link_scores = [
        sentence["doc_scores"][positions[marker]]
        for sentence in sentences if sentence["valid"]
        for marker in sentence["markers"]
    ]
    return {
        "support": fraction([sentence["current"] >= threshold for sentence in sentences]),
        "original_only": fraction([
            sentence["current"] < threshold <= sentence["original"] for sentence in sentences
        ]),
        "original_only_in_notes": fraction([
            sentence["current"] < threshold <= sentence["original_in_notes"]
            for sentence in sentences
        ]),
        "any_passage_support": fraction([
            max(sentence["doc_scores"]) >= threshold for sentence in sentences
        ]),
        "citation_incidence": fraction([sentence["valid"] for sentence in sentences]),
        "valid_citations_per_sentence": len(link_scores) / len(sentences) if sentences else 0,
        "individual_link_support": fraction([score >= threshold for score in link_scores]),
        "coverage": fraction(
            row["alias_hits"] if row["dataset"] == "asqa"
            else [score >= 0.5 for score in row["reference_scores"]]
        ),
        "sentence_count": len(sentences),
        "words": row["words"],
        "no_sentences": float(not sentences),
        "capped": float(row["capped"]),
        "notes_capped": float(row["notes_capped"]),
        "notes_with_markers": float(bool(row["notes_valid_markers"])),
        "notes_empty": float(row["notes_empty"]),
    }


def bootstrap_indices(items, replicates):
    strata = defaultdict(list)
    for index, item in enumerate(items):
        strata[item["dataset"]].append(index)
    rng = random.Random(20261127)
    return [
        [index for stratum in strata.values() for index in rng.choices(stratum, k=len(stratum))]
        for _ in range(replicates)
    ]


def interval(values, indices):
    count = len(values)
    stats = [sum(values[index] for index in sample) / count for sample in indices]
    ordered = quantiles(stats, n=40, method="inclusive")
    return {"effect": mean(values), "ci95": [ordered[0], ordered[-1]]}


def summarize(items, models, values, replicates, endpoints=True):
    metric_names = tuple(next(iter(values.values())))
    if len({item["dataset"] for item in items}) > 1:
        metric_names = tuple(metric for metric in metric_names if metric != "coverage")
    question_means = {
        arm: {
            metric: [
                mean(values[item["id"], model, arm][metric] for model in models)
                for item in items
            ]
            for metric in metric_names
        }
        for arm in ARMS
    }
    indices = bootstrap_indices(items, replicates)
    selected = ["support"]
    if endpoints:
        selected.extend(["original_only", "original_only_in_notes", "any_passage_support"])
        if "coverage" in metric_names:
            selected.append("coverage")
    result = {
        "questions": len(items), "models": list(models),
        "means": {
            arm: {metric: mean(measures) for metric, measures in table.items()}
            for arm, table in question_means.items()
        },
        "contrasts": {},
    }
    for left, right in CONTRASTS:
        result["contrasts"][f"{left}_minus_{right}"] = {
            metric: interval([
                x - y for x, y in zip(question_means[left][metric], question_means[right][metric])
            ], indices)
            for metric in selected
        }
    return result


def exact_sentence_matches(items, models, rows):
    results = {}
    for model in models:
        counts = dict(
            matching_question_pairs=0, stale_sentences=0, translated_sentences=0,
            matching_sentences=0, supported_stale=0, supported_translated=0,
            matched_restorations_compatible_with_old_notes=0,
        )
        for item in items:
            stale, translated = (
                {sentence["text"]: sentence for sentence in rows[item["id"], model, arm]["sentences"]}
                for arm in ("stale", "translated")
            )
            shared = stale.keys() & translated.keys()
            counts["matching_question_pairs"] += bool(shared)
            counts["stale_sentences"] += len(stale)
            counts["translated_sentences"] += len(translated)
            counts["matching_sentences"] += len(shared)
            for text in shared:
                old, new = stale[text], translated[text]
                counts["supported_stale"] += old["current"] >= 0.5
                counts["supported_translated"] += new["current"] >= 0.5
                counts["matched_restorations_compatible_with_old_notes"] += (
                    old["current"] < 0.5 <= min(old["original_in_notes"], new["current"])
                )
        results[model] = counts
    return results


def analyze(items, path, replicates):
    expected_items = {item["id"]: item for item in items}
    data = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"], row["model"], row["arm"]
        if key in data or expected_items[row["id"]]["dataset"] != row["dataset"]:
            raise ValueError(f"Duplicate or misidentified score record: {key}")
        data[key] = row
    models = sorted({model for _, model, _ in data})
    evaluators = {row["evaluator"] for row in data.values()}
    if len(evaluators) != 1 or set(data) != {
        (item_id, model, arm) for item_id in expected_items for model in models for arm in ARMS
    }:
        raise ValueError(f"Incomplete or mixed evaluator panel: {path}")
    values = {key: metrics(row, 0.5) for key, row in data.items()}
    result = {
        "evaluator": evaluators.pop(),
        "pooled": summarize(items, models, values, replicates),
        "by_model": {
            model: summarize(items, [model], values, replicates) for model in models
        },
        "by_dataset": {},
        "by_dataset_model": {},
        "by_threshold": {},
        "exact_sentence_matches": exact_sentence_matches(items, models, data),
    }
    for dataset in sorted({item["dataset"] for item in items}):
        subset = [item for item in items if item["dataset"] == dataset]
        result["by_dataset"][dataset] = summarize(subset, models, values, replicates)
        result["by_dataset_model"][dataset] = {
            model: summarize(subset, [model], values, replicates) for model in models
        }
    for threshold in (0.3, 0.7):
        scores = {key: metrics(row, threshold) for key, row in data.items()}
        result["by_threshold"][str(threshold)] = summarize(
            items, models, scores, replicates, endpoints=False,
        )
    rows = [
        {"id": item_id, "dataset": expected_items[item_id]["dataset"],
         "model": model, "arm": arm, **row}
        for (item_id, model, arm), row in sorted(values.items())
    ]
    return result, rows


def analyze_reordered(items, path, fixed, replicates):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    evaluators = {row["evaluator"] for row in rows}
    models = {row["model"] for row in rows}
    arms = ("stale", "translated")
    if len(evaluators) != 1 or len(models) != 1:
        raise ValueError("Reorder scores must use one evaluator and one generator")
    model = models.pop()
    evaluator = evaluators.pop()
    values = {(row["id"], row["arm"]): metrics(row, 0.5) for row in rows}
    if len(rows) != len(values) or values.keys() != {
        (item["id"], arm) for item in items for arm in arms
    }:
        raise ValueError("Incomplete or duplicate reorder score records")
    fixed_values = {
        (row["id"], row["arm"]): row for row in fixed if row["model"] == model and row["arm"] in arms
    }
    if fixed_values.keys() != values.keys():
        raise ValueError("Reordered and fixed-order panels differ")

    def compare(subset):
        indices = bootstrap_indices(subset, replicates)
        result = {"questions": len(subset), "metrics": {}}
        for metric in ("support", "original_only", "any_passage_support", "coverage"):
            if metric == "coverage" and len({item["dataset"] for item in subset}) > 1:
                continue
            rotated = [values[item["id"], arms[1]][metric] - values[item["id"], arms[0]][metric]
                       for item in subset]
            original = [fixed_values[item["id"], arms[1]][metric] - fixed_values[item["id"], arms[0]][metric]
                        for item in subset]
            result["metrics"][metric] = {
                "reordered": interval(rotated, indices),
                "fixed_order": interval(original, indices),
                "reordered_minus_fixed": interval([x - y for x, y in zip(rotated, original)], indices),
                "reordered_means": {
                    arm: mean(values[item["id"], arm][metric] for item in subset) for arm in arms
                },
            }
        return result

    return {
        "model": model, "evaluator": evaluator, "pooled": compare(items),
        "by_dataset": {
            dataset: compare([item for item in items if item["dataset"] == dataset])
            for dataset in sorted({item["dataset"] for item in items})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--reordered", nargs="+", type=Path, default=[])
    parser.add_argument("--replicates", type=int, default=10000)
    args = parser.parse_args()
    items = read_json(args.snapshot)["items"]
    results = []
    fixed = {}
    for path in args.scores:
        result, rows = analyze(items, path, args.replicates)
        results.append(result)
        fixed[result["evaluator"]] = rows
        metrics_path = args.output.parent / f"{path.stem}-metrics.csv"
        with metrics_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if len({tuple(result["pooled"]["models"]) for result in results}) != 1:
        raise ValueError("Evaluator panels contain different models")
    reordered = []
    for path in args.reordered:
        with path.open() as file:
            evaluator = json.loads(next(file))["evaluator"]
        reordered.append(analyze_reordered(items, path, fixed[evaluator], args.replicates))
    args.output.write_text(json.dumps({
        "bootstrap_replicates": args.replicates, "bootstrap_seed": 20261127,
        "results": results, "reordered": reordered,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
