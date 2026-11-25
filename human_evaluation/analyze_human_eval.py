"""Analyze archived human ratings using the blinded A/B scoring key.

Usage: python human_evaluation/analyze_human_eval.py
"""

import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import StatisticsError, correlation, mean

INPUT_DIR = Path(__file__).parent
SCORING_KEY_PATH = INPUT_DIR / "scoring_key.csv"
EVALUATION_SHEET_PATH = INPUT_DIR / "evaluation_sheet.csv"
OUTPUT_PATH = INPUT_DIR / "analysis_report.txt"

EVALUATOR_FILES = {
    "evaluator_2": INPUT_DIR / "evaluator_2.csv",
    "evaluator_4": INPUT_DIR / "evaluator_4.csv",
}
METRICS = ("accuracy", "simplicity", "completeness", "clarity")
SCORE_COLS = [f"score_{position}_{metric}" for position in ("A", "B") for metric in METRICS]
DISPLAY_COLS = ("model", "question", "answer_A", "answer_B", "reference")


def read_samples(path):
    """Read a CSV keyed by its unique blinded sample IDs."""
    samples = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id = row["sample_id"].strip()
            if not sample_id or sample_id in samples:
                raise ValueError(f"{path.name} contains a missing or duplicate sample ID: {sample_id!r}")
            samples[sample_id] = row
    return samples


def load_data():
    """Verify evaluator rows against the scoring key and original blind sheet."""
    evaluators = {name: read_samples(path) for name, path in EVALUATOR_FILES.items()}
    scoring_key = read_samples(SCORING_KEY_PATH)
    evaluation_sheet = read_samples(EVALUATION_SHEET_PATH)
    for sample_id, row in scoring_key.items():
        sources = {row["answer_A_source"], row["answer_B_source"]}
        if sources != {"baseline", "multi-agent"}:
            raise ValueError(f"Sample {sample_id} needs one answer from each condition")
        if not row["model"].strip() or not row["question_id"].strip():
            raise ValueError(f"Sample {sample_id} needs a model and question ID")
    for name, rows in evaluators.items():
        for sample_id, row in rows.items():
            if sample_id not in scoring_key or row["model"] != scoring_key[sample_id]["model"]:
                raise ValueError(f"{name} has no matching scoring key entry for sample {sample_id}")
            displayed = evaluation_sheet.get(sample_id)
            if displayed is None or any(row[col] != displayed[col] for col in DISPLAY_COLS):
                raise ValueError(f"{name} does not match the displayed text for sample {sample_id}")
    return evaluators, scoring_key, evaluation_sheet


def quadratic_weighted_kappa(ratings):
    """Compute squared-disagreement kappa on aligned, complete pairs."""
    if not ratings:
        return None

    left, right = map(Counter, zip(*ratings))
    observed = mean((a - b) ** 2 for a, b in ratings)
    expected = sum(
        (a - b) ** 2 * count_a * count_b
        for a, count_a in left.items()
        for b, count_b in right.items()
    ) / len(ratings) ** 2
    return 1 - observed / expected if expected else None


def calculate_pairwise_agreement(evaluators):
    """Return position-by-metric kappas for each pair of evaluators."""
    results = {}
    for (name_a, rows_a), (name_b, rows_b) in combinations(evaluators.items(), 2):
        shared = rows_a.keys() & rows_b.keys()
        kappas = {}
        for column in SCORE_COLS:
            ratings = [
                (float(rows_a[sample_id][column]), float(rows_b[sample_id][column]))
                for sample_id in shared
                if rows_a[sample_id][column].strip() and rows_b[sample_id][column].strip()
            ]
            kappas[column] = quadratic_weighted_kappa(ratings)
        results[f"{name_a} vs {name_b}"] = kappas
    return results


def compare_baseline_vs_agent(evaluators, scoring_key):
    """Decode both answers and retain complete pairs for each outcome."""
    results = {}
    for name, rows in evaluators.items():
        comparison = {metric: {} for metric in METRICS}
        for sample_id, row in rows.items():
            key = scoring_key[sample_id]
            baseline, agent = ("A", "B") if key["answer_A_source"] == "baseline" else ("B", "A")
            for metric in METRICS:
                baseline_score = row[f"score_{baseline}_{metric}"].strip()
                agent_score = row[f"score_{agent}_{metric}"].strip()
                if baseline_score and agent_score:
                    comparison[metric][sample_id] = (float(baseline_score), float(agent_score))
        results[name] = comparison
    return results


def compare_with_llm_judge(comparison, scoring_key):
    """Compare mean human accuracy changes with judge correctness changes."""
    ratings_by_sample = defaultdict(list)
    for metrics in comparison.values():
        for sample_id, (baseline, agent) in metrics["accuracy"].items():
            ratings_by_sample[sample_id].append(agent - baseline)

    changes_by_pair = defaultdict(list)
    for sample_id, ratings in ratings_by_sample.items():
        key = scoring_key[sample_id]
        baseline = key["baseline_correctness"].strip()
        agent = key["agent_correctness"].strip()
        if baseline and agent:
            pair = (key["model"], key["question_id"])
            changes_by_pair[pair].append((mean(ratings), float(agent) - float(baseline)))

    # Give each checkpoint–question pair one observation, regardless of how
    # many times it was presented or how many evaluators rated it.
    pair_changes = [tuple(map(mean, zip(*changes))) for changes in changes_by_pair.values()]
    try:
        coefficient = correlation(*zip(*pair_changes)) if len(pair_changes) >= 2 else None
    except StatisticsError:
        coefficient = None
    question_count = len({question_id for _, question_id in changes_by_pair})
    return coefficient, len(pair_changes), question_count


def format_kappa(value):
    return f"{value:.3f}" if value is not None else "n/a"


def generate_report(evaluators, scoring_key, evaluation_sheet, pairwise_agreement, comparison, llm_comparison):
    rated_ids = set().union(*(rows.keys() for rows in evaluators.values()))
    rated_keys = [scoring_key[sample_id] for sample_id in rated_ids]
    displayed = [evaluation_sheet[sample_id] for sample_id in rated_ids]
    answer_lengths = Counter(len(row[col]) for row in displayed for col in ("answer_A", "answer_B"))
    question_caps = sum(len(row["question"]) == 120 for row in displayed)
    references = sum(bool(row["reference"].strip()) for row in displayed)
    lengths = ", ".join(f"{count} at {length}" for length, count in sorted(answer_lengths.items()))
    report = [
        "=" * 70,
        "HUMAN EVALUATION ANALYSIS REPORT",
        "=" * 70,
        "",
        "SCOPE OF ARCHIVED RATINGS",
        "-" * 50,
        f"   Displayed answer lengths in characters: {lengths}",
        f"   Questions at 120 characters: {question_caps}/{len(displayed)}",
        f"   Nonblank references: {references}/{len(displayed)}",
        "   The archived judge export capped question and answer text at 120",
        "   characters before it was copied into the rating sheet. Human ratings",
        "   describe displayed text, including answer excerpts and fallbacks.",
        "   Full-answer quality and reference-grounded accuracy require new ratings.",
        "",
        "1. INTER-ANNOTATOR AGREEMENT (QUADRATIC-WEIGHTED COHEN'S KAPPA)",
        "-" * 50,
        f"   Evaluators: {', '.join(evaluators)}",
        "   Kappa is computed per answer position and outcome on matching sample IDs.",
    ]
    for pair, kappas in pairwise_agreement.items():
        defined = [value for value in kappas.values() if value is not None]
        pair_mean = mean(defined) if defined else None
        report.append(f"\n   {pair} average: {format_kappa(pair_mean)}")
        for column, value in kappas.items():
            report.append(f"     {column:30s} {format_kappa(value)}")

    report.extend(("", "2. BASELINE VS MULTI-AGENT DISPLAYED-TEXT RATINGS", "-" * 50))
    for name, metrics in comparison.items():
        report.append(f"\n   {name.upper()}")
        for metric, paired_scores in metrics.items():
            if not paired_scores:
                report.append(f"    {metric:15s} No complete pairs")
                continue
            baseline, agent = map(mean, zip(*paired_scores.values()))
            change = agent - baseline
            relative = f" ({change / baseline:+.1%})" if baseline else ""
            report.append(
                f"    {metric:15s} n={len(paired_scores)}, baseline={baseline:.3f}, "
                f"agent={agent:.3f}, difference={change:+.3f}{relative}"
            )

    coefficient, pair_count, question_count = llm_comparison
    coefficient_text = f"{coefficient:.3f}" if coefficient is not None else "n/a"
    report.extend((
        "",
        "3. HUMAN VS LLM JUDGE COMPARISON",
        "-" * 50,
        f"   Descriptive Pearson correlation of within-pair differences: {coefficient_text}",
        f"   Checkpoint–question pairs: {pair_count} across {question_count} distinct question IDs",
        "   Human accuracy differences are averaged across available raters and repeated",
        "   presentations. The LLM judge used longer answer text and references.",
        "   Question IDs recur across checkpoints.",
        "",
        "4. SUMMARY",
        "-" * 50,
        f"   Rated presentations: {len(rated_ids)}",
        f"   Distinct checkpoint–question pairs: {len({(r['model'], r['question_id']) for r in rated_keys})}",
        f"   Distinct question IDs: {len({r['question_id'] for r in rated_keys})}",
        f"   Number of evaluators: {len(evaluators)}",
        f"   Models covered: {len({r['model'] for r in rated_keys})}",
        "",
        "=" * 70,
        "",
    ))
    return "\n".join(report)


def main():
    evaluators, scoring_key, evaluation_sheet = load_data()
    agreement = calculate_pairwise_agreement(evaluators)
    comparison = compare_baseline_vs_agent(evaluators, scoring_key)
    llm_comparison = compare_with_llm_judge(comparison, scoring_key)
    report = generate_report(evaluators, scoring_key, evaluation_sheet, agreement, comparison, llm_comparison)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Report saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
