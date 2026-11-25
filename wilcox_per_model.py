"""Audit archived baseline and multi-agent judge scores on matched questions.

Run with Python 3.10 or later. The script uses only the standard library.
"""

import csv
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path
from random import Random
from statistics import mean, quantiles


ROOT = Path(__file__).resolve().parent
JUDGES = (
    ("GPT-4.1", "llm-metrics-50-samples-gpt4.1", "ragas_llm", "answer_accuracy"),
    ("Llama-3.3-70B", "llm_metrics_llama3.3", "ragas_llm_gptoss_judge", "overall"),
)
CHECKPOINT_ALIASES = {"gemma_7b": "gemma-7b-it", "llama3.2_3b": "llama3b"}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261124


def read_scores(path, metric):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = {"question_id", "question", metric} - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"{path.name}: missing columns {sorted(missing_fields)}")
        for row in reader:
            question_id = (row["question_id"] or "").strip()
            question = " ".join((row["question"] or "").split()).casefold()
            if not question_id or not question or question_id in scores:
                raise ValueError(f"{path.name}: empty question/ID or duplicate ID {question_id!r}")
            raw_score = (row[metric] or "").strip()
            try:
                score = Decimal(raw_score) if raw_score else None
            except InvalidOperation as error:
                raise ValueError(f"{path.name}: invalid {metric} for ID {question_id}") from error
            if score is not None and not score.is_finite():
                raise ValueError(f"{path.name}: non-finite {metric} for ID {question_id}")
            scores[question_id] = (question, score)
    return scores


def paired_scores(baseline, multi_agent):
    shared_ids = sorted(baseline.keys() & multi_agent.keys())
    pairs = []
    for question_id in shared_ids:
        baseline_question, baseline_score = baseline[question_id]
        agent_question, agent_score = multi_agent[question_id]
        if baseline_question != agent_question:
            raise ValueError(f"Question text differs for shared ID {question_id!r}")
        if baseline_score is not None and agent_score is not None:
            pairs.append((baseline_score, agent_score))
    return len(shared_ids), pairs


def signed_rank_test(differences):
    """Return the two-sided Wilcoxon statistic and exact sign-permutation p-value."""
    nonzero = sorted((difference for difference in differences if difference), key=abs)
    double_ranks = []
    positive_sum = 0
    for _, tied in groupby(nonzero, key=abs):
        group = list(tied)
        # Average ranks within ties and double them to keep the sums integral.
        double_rank = 2 * len(double_ranks) + len(group) + 1
        double_ranks.extend([double_rank] * len(group))
        positive_sum += double_rank * sum(difference > 0 for difference in group)

    rank_total = sum(double_ranks)
    observed = min(positive_sum, rank_total - positive_sum)

    # Count all possible positive-rank sums under independent sign flips.
    counts = Counter({0: 1})
    for rank in double_ranks:
        counts.update({subtotal + rank: count for subtotal, count in counts.items()})
    extreme_count = sum(
        count
        for subtotal, count in counts.items()
        if min(subtotal, rank_total - subtotal) <= observed
    )
    return observed / 2, extreme_count / (2 ** len(double_ranks))


def bootstrap_interval(differences):
    values = [float(value) for value in differences]
    rng = Random(BOOTSTRAP_SEED)
    size = len(values)
    draws = [sum(rng.choices(values, k=size)) / size for _ in range(BOOTSTRAP_DRAWS)]
    cutoffs = quantiles(draws, n=40, method="inclusive")
    return cutoffs[0], cutoffs[-1]


def compare(checkpoint, baseline, multi_agent):
    shared, pairs = paired_scores(baseline, multi_agent)
    pair_count = len(pairs)
    sizes = (
        f"baseline_rows={len(baseline)} agent_rows={len(multi_agent)} "
        f"shared_ids={shared} scored_pairs={pair_count}"
    )
    if not pairs:
        return f"  {checkpoint}: {sizes}, paired estimates unavailable", None

    baseline_scores, agent_scores = zip(*pairs)
    differences = [agent - base for base, agent in pairs]
    estimates = (
        f"baseline_mean={mean(baseline_scores):.3f} "
        f"agent_mean={mean(agent_scores):.3f} mean_change={mean(differences):+.3f}"
    )
    if pair_count == 1:
        return f"  {checkpoint}: {sizes}, {estimates}, inference unavailable", None

    lower, upper = bootstrap_interval(differences)
    statistic, p_value = signed_rank_test(differences)
    wins = sum(change > 0 for change in differences)
    losses = sum(change < 0 for change in differences)
    win_loss_fraction = (wins - losses) / pair_count
    return (
        f"  {checkpoint}: {sizes}, {estimates} CI=[{lower:+.3f}, {upper:+.3f}], "
        f"W={statistic:.1f} p={p_value:.5g} "
        f"win_minus_loss_fraction={win_loss_fraction:+.2f}",
        p_value,
    )


def holm_adjusted(results):
    tests = sorted((p, index) for index, (_, p) in enumerate(results) if p is not None)
    adjusted = {}
    running_max = 0.0
    for rank, (p_value, index) in enumerate(tests):
        running_max = max(running_max, (len(tests) - rank) * p_value)
        adjusted[index] = min(1.0, running_max)
    return adjusted


def main():
    results = []
    for judge, directory, suffix, metric in JUDGES:
        groups = {}
        for path in sorted((ROOT / directory).glob(f"*_0_30000_{suffix}.csv")):
            match = re.fullmatch(rf"(baseline|arch_?1)_(.+)_0_30000_{suffix}\.csv", path.name)
            if match is None:
                raise ValueError(f"Unrecognized judge score filename: {path.name}")
            prefix, checkpoint = match.groups()
            condition = "baseline" if prefix == "baseline" else "multi-agent"
            checkpoint = CHECKPOINT_ALIASES.get(checkpoint, checkpoint)
            conditions = groups.setdefault(checkpoint, {})
            if condition in conditions:
                raise ValueError(f"{judge}/{checkpoint}: duplicate {condition} score files")
            conditions[condition] = read_scores(path, metric)

        if not groups:
            raise ValueError(f"No {judge} files found in {directory}")
        results.append((f"\n=== {judge} ({metric}) ===", None))
        for checkpoint, conditions in sorted(groups.items()):
            if set(conditions) != {"baseline", "multi-agent"}:
                raise ValueError(f"{judge}/{checkpoint}: both score files are required")
            results.append(compare(checkpoint, conditions["baseline"], conditions["multi-agent"]))

    adjusted = holm_adjusted(results)
    print("Paired judge audit from archived CSVs")
    print("Pairs share a question ID and identical normalized question text.")
    print("Means and changes use scored pairs only (multi-agent minus baseline).")
    print(f"Intervals are nominal 95% paired percentile bootstrap CIs ({BOOTSTRAP_DRAWS:,} draws).")
    print(f"Two-sided signed-rank p-values use exact sign permutations and Holm over {len(adjusted)} tests.")
    print("Win-minus-loss fraction divides wins minus losses by all pairs, including ties.")
    print("Results for reduced-overlap samples apply only to the archived matched subset.")
    for index, (line, _) in enumerate(results):
        adjustment = f" Holm_p={adjusted[index]:.5g}" if index in adjusted else ""
        print(f"{line}{adjustment}")


if __name__ == "__main__":
    main()
