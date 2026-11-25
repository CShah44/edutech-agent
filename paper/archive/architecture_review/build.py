"""Build the architecture review PDF from the archived ELI5 evaluations."""

import argparse
import csv
import json
import random
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ROOT = HERE.parents[4]
MODELS = (
    ("Llama 3.2 1B", "llama1b", "arch1_llama1b"),
    ("Gemma 2 2B-IT", "gemma-2-2b-it", "arch_1_gemma-2-2b-it"),
    ("Qwen2.5 3B", "qwen2.5_3b", "arch1_qwen2.5_3b"),
    ("Llama 3.2 3B", "llama3b", "arch_1_llama3.2_3b"),
    ("Gemma 7B-IT", "gemma-7b-it", "arch1_gemma_7b"),
    ("Mistral 7B", "mistral7b", "arch_1_mistral7b"),
    ("Qwen2.5 7B", "qwen2.5_7b", "arch1_qwen2.5_7b"),
)
JUDGES = (
    ("llm-metrics-50-samples-gpt4.1", "ragas_llm", "answer_accuracy"),
    ("llm_metrics_llama3.3", "ragas_llm_gptoss_judge", "overall"),
)
BOOTSTRAPS = 10_000


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_judge(folder, suffix, name):
    rows = read_csv(PROJECT / folder / f"{name}_0_30000_{suffix}.csv")
    indexed = {row["question_id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate question ID in {folder}/{name}")
    return indexed


def question_key(row):
    return " ".join(row["question"].casefold().split())


def percentile(samples, fraction):
    index = fraction * (len(samples) - 1)
    low = int(index)
    return samples[low] + (index - low) * (samples[low + 1] - samples[low])


def signed_rank_p(deltas):
    # Twice the average ranks are integers, including when ranks are tied.
    ordered = sorted((abs(delta), delta > 0) for delta in deltas if delta)
    ranks = []
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        ranks.extend((start + 1 + end, positive) for _, positive in ordered[start:end])
        start = end
    total = sum(rank for rank, _ in ranks)
    observed = sum(rank for rank, positive in ranks if positive)
    tail = min(observed, total - observed)
    counts = [1] + [0] * total
    for rank, _ in ranks:
        for score in range(total, rank - 1, -1):
            counts[score] += counts[score - rank]
    return min(1, 2 * sum(counts[:tail + 1]) / 2 ** len(ranks))


def paired_result(baseline, agent, metric):
    ids = [key for key in sorted(baseline.keys() & agent.keys(), key=int)
           if question_key(baseline[key]) == question_key(agent[key])
           and baseline[key][metric] and agent[key][metric]]
    if not ids:
        return None
    scores = [(float(baseline[key][metric]), float(agent[key][metric])) for key in ids]
    differences = [round(after - before, 10) for before, after in scores]
    rng = random.Random(191)
    resamples = sorted(statistics.mean(rng.choices(differences, k=len(ids)))
                       for _ in range(BOOTSTRAPS))
    return {
        "n": len(ids),
        "before": statistics.mean(score[0] for score in scores),
        "after": statistics.mean(score[1] for score in scores),
        "change": statistics.mean(differences),
        "low": percentile(resamples, 0.025),
        "high": percentile(resamples, 0.975),
        "p": signed_rank_p(differences),
    }


def write_rows(path):
    statements = []

    def macro(key, value):
        statements.append(f"\\newcommand{{\\{key}}}{{{value}}}")

    def rows(key, lines):
        macro(key, "%\n" + "\n".join(lines) + "\n")

    def row(*columns):
        return " & ".join(str(column) for column in columns) + r" \\"

    length = {(r["model"], r["type"]): r for r in read_csv(PROJECT / "output_length_analysis.csv")}
    metric_rows, word_points, counts, length_counts, overlap, words = [], [], [], [], [], []
    score_points = [[], []]
    table = []
    pair_counts = [set(), set()]
    for index, (model, key, agent_name) in enumerate(MODELS):
        names = (f"baseline_{key}", agent_name)
        metrics = [json.loads((PROJECT / "non_llm_metrics_output" /
                              f"{name}_0_30000_ragas_summary.json").read_text()) for name in names]
        counts.extend(metric[k]["count"] for metric in metrics for k in ("rouge1", "bert_f1"))
        length_key = agent_name.removeprefix("arch1_").removeprefix("arch_1_")
        lengths = [length[key, "baseline"], length[length_key, "multi-agent"]]
        length_counts.extend(int(item["count"]) for item in lengths)
        values = [m[metric]["mean"] for metric in ("rouge1", "bert_f1") for m in metrics]
        word_values = [float(item["word_count_mean"]) for item in lengths]
        overlap.append(values)
        words.append(word_values)
        metric_rows.append(row(model, *(f"{val:.3f}" for val in values)))
        y = len(MODELS) - index
        word_points.append(fr"\wordpair{{{model}}}{{{y}}}{{{word_values[0]:.1f}}}{{{word_values[1]:.1f}}}")
        pair = []
        for judge, (folder, suffix, metric) in enumerate(JUDGES):
            samples = [read_judge(folder, suffix, name) for name in names]
            pair_counts[judge].update(len(sample) for sample in samples)
            result = paired_result(*samples, metric)
            pair.append(result)
            if result is not None:
                numbers = [result[k] for k in ("low", "high", "change")]
                args = "".join(f"{{{val:.4f}}}" for val in numbers)
                score_points[judge].append(fr"\effectpoint{{{y}}}{args}")
            else:
                score_points[judge].append(fr"\node[gray,anchor=west] at (.02,{y}) {{No pairs}};")
        table.append((model, pair))

    all_results = sorted((r for _, pair in table for r in pair if r), key=lambda r: r["p"])
    corrected = 0
    for index, result in enumerate(all_results):
        corrected = max(corrected, (len(all_results) - index) * result["p"])
        result["adjusted"] = min(1, corrected)

    judge_rows = []
    for model, pair in table:
        fields = []
        for judge, result in enumerate(pair):
            if result is None:
                fields.extend(("0", "---", "---"))
                continue
            precision = 3 if judge == 0 else 2
            before, after = (f"{result[k]:.{precision}f}" for k in ("before", "after"))
            change = f"{result['change']:+.{precision}f}"
            if result["adjusted"] < 0.05:
                change += r"^{*}"
            fields.extend((result["n"], fr"${before}\!\to\!{after}$", f"${change}$"))
        judge_rows.append(row(model, *fields))

    report = (PROJECT / "human_evaluation" / "analysis_report.txt").read_text()
    fallback, cut, = map(int, re.search(
        r"Displayed answer lengths in characters: (\d+) at 42, (\d+) at 120", report
    ).groups())
    refs, presentations = map(int, re.search(r"Nonblank references: (\d+)/(\d+)", report).groups())
    qcount = re.search(r"Distinct question IDs: (\d+)", report)[1]
    kappa = re.search(r"average: ([0-9.]+)", report)[1]
    assert pair_counts[0] == pair_counts[1] == {50}
    assert len(set(length_counts)) == 1
    mean_overlap = [statistics.mean(column) for column in zip(*overlap)]
    mean_words = [statistics.mean(column) for column in zip(*words)]
    for key, value in {
        "CheckpointCount": len(MODELS), "ConfigCount": 2 * len(MODELS),
        "MinAutoCount": f"{min(counts):,}", "MaxAutoCount": f"{max(counts):,}",
        "SampledScores": pair_counts[0].pop(), "BootstrapCount": f"{BOOTSTRAPS:,}",
        "TestCount": len(all_results), "LengthCount": length_counts[0],
        "BaseRouge": f"{mean_overlap[0]:.3f}", "AgentRouge": f"{mean_overlap[1]:.3f}",
        "BaseBert": f"{mean_overlap[2]:.3f}", "AgentBert": f"{mean_overlap[3]:.3f}",
        "BaseWords": f"{mean_words[0]:.1f}", "AgentWords": f"{mean_words[1]:.1f}",
        "ShorterPercent": f"{100 * (1 - mean_words[1] / mean_words[0]):.1f}",
        "ShorterCount": sum(after < before for before, after in words),
        "ImprovedOverlapCount": sum(b < a and d < c for b, a, d, c in overlap),
        "RaterPresentations": presentations, "RaterQuestions": qcount,
        "RaterCut": cut, "RaterFallback": fallback, "RaterRefs": refs, "RaterKappa": kappa,
    }.items():
        macro(key, value)
    rows("MetricRows", metric_rows + [row("Macro mean", *(f"{v:.3f}" for v in mean_overlap))])
    rows("JudgeRows", judge_rows)
    rows("AccuracyPoints", score_points[0])
    rows("OverallPoints", score_points[1])
    rows("WordPoints", word_points)
    path.write_text("\n".join(statements) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=ROOT / "output" / "archive" / "pdf" / "eli5-multi-agent-architecture-review.pdf")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="eli5-architecture-") as directory:
        folder = Path(directory)
        for file in (HERE / "main.tex", HERE / "figures.tex", HERE / "references.bib",
                     HERE.parent / "controlled_revision" / "llncs.cls",
                     HERE.parent / "controlled_revision" / "splncs04.bst"):
            shutil.copy2(file, folder)
        write_rows(folder / "results-data.tex")
        latex = ("pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex")
        for command in (latex, ("bibtex", "main"), latex, latex):
            result = subprocess.run(command, cwd=folder, capture_output=True,
                                    encoding="utf-8", errors="replace", check=False)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
        log = (folder / "main.log").read_text(errors="replace")
        issue = re.search(r"Overfull \\[hv]box|undefined references|Citation .* undefined", log)
        if issue:
            raise RuntimeError(log[issue.start():issue.start() + 400])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(folder / "main.pdf", args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
