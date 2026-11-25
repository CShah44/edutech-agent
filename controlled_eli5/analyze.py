"""Validate the paired design and render data-driven tables for the manuscript."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from run import METHODS, MODELS
from sensitivity import SENSITIVITY_N

NAMES = {"direct": "Direct", "rag": "Single-pass RAG",
         "revision": "Draft and revise", "plan": "Evidence plan"}
CONTRASTS = (("plan", "revision"), ("plan", "rag"), ("revision", "rag"), ("rag", "direct"))
THRESHOLD = 0.5
PASSAGE_MARKER = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


def metric_rows(path):
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        scores = row["sentence_scores"]
        claims = row["claim_scores"]
        row["claims"] = mean(score >= THRESHOLD for score in claims) if claims else 0.0
        row["support"] = mean(point["score"] >= THRESHOLD for point in scores) if scores else 0.0
        row["marked"] = mean(point["valid"] for point in scores) if scores else 0.0
        row["evidence"] = mean(score >= THRESHOLD for score in row["evidence_scores"])
        row["within_target"] = 75 <= row["words"] <= 95
        rows.append(row)
    return rows


def bootstrap(values, draws=10000):
    rng = random.Random(1901)
    count = len(values)
    samples = sorted(sum(rng.choices(values, k=count)) / count for _ in range(draws))
    return mean(values), samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]


def aggregate(rows, ids):
    table = {(row["id"], row["model"], row["method"]): row for row in rows}
    expected = {(number, model, method) for number in ids for model in MODELS for method in METHODS}
    if set(table) != expected or len(rows) != len(expected):
        raise ValueError("Scores must contain exactly one row for every frozen question, model, and method")

    metrics = ("claims", "support", "marked", "words", "within_target", "prompt_tokens",
               "output_tokens", "server_seconds", "empty", "capped")
    means = {}
    for model in (*MODELS, "pooled"):
        selected = [row for row in rows if model in (row["model"], "pooled")]
        means[model] = {}
        for method in METHODS:
            answers = [row for row in selected if row["method"] == method]
            means[model][method] = {metric: mean(row[metric] for row in answers) for metric in metrics}
            if method in ("revision", "plan"):
                means[model][method]["step_capped"] = mean(row["step_capped"] for row in answers)

    evidence_by_id = {row["id"]: row["evidence"] for row in rows}
    groups = {
        "no_detected_claim": [number for number in ids if evidence_by_id[number] == 0],
        "one_or_more_detected_claims": [number for number in ids if evidence_by_id[number] > 0],
    }
    contrasts = {}
    for model in (*MODELS, "pooled"):
        models = MODELS if model == "pooled" else (model,)
        contrasts[model] = {}
        for treatment, comparator in CONTRASTS:
            contrast = f"{treatment}-{comparator}"
            contrasts[model][contrast] = {}
            for metric in ("claims", "support", "marked"):
                if metric in ("support", "marked") and comparator == "direct":
                    continue
                differences = {
                    number: mean(table[number, m, treatment][metric]
                                 - table[number, m, comparator][metric] for m in models)
                    for number in ids
                }
                contrasts[model][contrast][metric] = {
                    "all": bootstrap(list(differences.values())),
                    **{group: bootstrap([differences[number] for number in members])
                       for group, members in groups.items() if members},
                }

    return {
        "question_count": len(ids), "output_count": len(rows),
        "evidence_claim_rate": mean(evidence_by_id.values()),
        "evidence_group_counts": {group: len(members) for group, members in groups.items()},
        "means": means, "contrasts": contrasts,
    }


def cue_effect(rows, ids):
    table = {(row["id"], row["method"]): row for row in rows}
    methods = ("plan", "plan_cue")
    expected = {(number, method) for number in ids for method in methods}
    if set(table) != expected or len(rows) != len(expected) or {row["model"] for row in rows} != {MODELS[0]}:
        raise ValueError("The cue experiment requires exactly two Llama outputs for each frozen question")
    differences = {
        metric: bootstrap([table[number, "plan_cue"][metric] - table[number, "plan"][metric]
                           for number in ids])
        for metric in ("claims", "support", "marked", "words", "prompt_tokens", "output_tokens")
    }
    return {
        "question_count": len(ids), "differences": differences,
        "means": {
            method: {metric: mean(table[number, method][metric] for number in ids)
                     for metric in ("claims", "support", "marked", "words", "prompt_tokens",
                                    "output_tokens", "capped", "step_capped")}
            for method in methods
        },
    }


def cue_retention(path, ids):
    def passage_ids(answer):
        return {int(number) for match in PASSAGE_MARKER.findall(answer)
                for number in re.findall(r"\d+", match) if 1 <= int(number) <= 5}

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if {row["id"] for row in rows} != set(ids) or len(rows) != len(ids):
        raise ValueError("Cue generations must match the frozen cue sample")
    differences = []
    for row in rows:
        calls = row["calls"]
        notes = passage_ids(calls["notes"]["text"])
        if notes:
            before = len(notes & passage_ids(calls["plan"]["text"]))
            after = len(notes & passage_ids(calls["plan_cue"]["text"]))
            differences.append((after - before) / len(notes))
    return {"eligible_questions": len(differences), "difference": bootstrap(differences)}


def percent(value):
    return f"{100 * value:.1f}"


def interval(values):
    estimate, low, high = (f"{round(100 * value, 1) + 0.0:+.1f}" for value in values)
    return rf"${estimate}\;[{low},\ {high}]$"


def render(primary, check, original_subset, expanded, expanded_check, cue, cue_check, historical, output):
    def write_row(*cells):
        return " & ".join(map(str, cells)) + " \\\\" + "\n"

    def plot_interval(values, y, style):
        coords = "".join(f"{{{100 * value:.3f}}}" for value in values)
        return rf"\EffectMark{{{y}}}{coords}{{{style}}}" + "\n"

    primary_comparisons = primary["contrasts"]["pooled"]
    check_comparisons = check["contrasts"]["pooled"]
    expanded_comparisons = expanded["contrasts"]["pooled"]
    expanded_check_comparisons = expanded_check["contrasts"]["pooled"]
    lines = []
    values = {
        "QuestionCount": str(primary["question_count"]),
        "ExpandedQuestionCount": str(expanded["question_count"]),
        "OutputCount": str(primary["output_count"]),
        "EvidenceAvailability": percent(primary["evidence_claim_rate"]),
        "SparseCount": str(primary["evidence_group_counts"]["no_detected_claim"]),
        "PlanVsRevisionSupport": interval(primary_comparisons["plan-revision"]["support"]["all"]),
        "PlanVsRagSupport": interval(primary_comparisons["plan-rag"]["support"]["all"]),
        "RagVsDirectClaims": interval(primary_comparisons["rag-direct"]["claims"]["all"]),
        "LlamaPlanMarking": interval(primary["contrasts"][MODELS[0]]["plan-revision"]["marked"]["all"]),
        "MistralRagCap": percent(primary["means"][MODELS[1]]["rag"]["capped"]),
        "MistralRevisionCap": percent(primary["means"][MODELS[1]]["revision"]["capped"]),
        "MistralPlanCap": percent(primary["means"][MODELS[1]]["plan"]["capped"]),
        "CheckPlanVsRevisionSupport": interval(check_comparisons["plan-revision"]["support"]["all"]),
        "CheckPlanVsRagSupport": interval(check_comparisons["plan-rag"]["support"]["all"]),
        "CheckRagVsDirectClaims": interval(check_comparisons["rag-direct"]["claims"]["all"]),
        "MistralPlanSupport": interval(primary["contrasts"][MODELS[1]]["plan-revision"]["support"]["all"]),
        "MistralPlanClaims": interval(primary["contrasts"][MODELS[1]]["plan-revision"]["claims"]["all"]),
        "SparsePlanSupport": interval(primary_comparisons["plan-revision"]["support"]["no_detected_claim"]),
        "AvailablePlanSupport": interval(primary_comparisons["plan-revision"]["support"]["one_or_more_detected_claims"]),
        "ExpandedPlanVsRevisionSupport": interval(
            expanded_comparisons["plan-revision"]["support"]["all"]
        ),
        "OriginalBudgetSubsetSupport": interval(
            original_subset["contrasts"]["pooled"]["plan-revision"]["support"]["all"]
        ),
        "OriginalNotesCapRate": percent(original_subset["means"]["pooled"]["plan"]["step_capped"]),
        "ExpandedNotesCapRate": percent(expanded["means"]["pooled"]["plan"]["step_capped"]),
        "OriginalDraftCapRate": percent(original_subset["means"]["pooled"]["revision"]["step_capped"]),
        "ExpandedDraftCapRate": percent(expanded["means"]["pooled"]["revision"]["step_capped"]),
        "ExpandedCheckPlanVsRevisionSupport": interval(
            expanded_check_comparisons["plan-revision"]["support"]["all"]
        ),
        "CueQuestionCount": str(cue["question_count"]),
        "CueMarking": interval(cue["differences"]["marked"]),
        "CueSupport": interval(cue["differences"]["support"]),
        "CueCheckSupport": interval(cue_check["differences"]["support"]),
        "CueWordChange": f"{cue['differences']['words'][0]:+.1f}",
        "CueRetainedIds": interval(cue["retention"]["difference"]),
        "CueRetainedEligible": str(cue["retention"]["eligible_questions"]),
    }
    for key, value in values.items():
        lines.append(f"\\newcommand{{\\{key}}}{{{value}}}\n")
    lines.append("\\newcommand{\\MainRows}{%\n")
    for method in METHODS:
        stats = primary["means"]["pooled"][method]
        support = percent(stats["support"]) if method != "direct" else "--"
        marked = percent(stats["marked"]) if method != "direct" else "--"
        lines.append(write_row(
            NAMES[method], percent(stats["claims"]), marked, support,
            f"{stats['words']:.1f}", percent(stats["capped"]),
            f"{stats['prompt_tokens']:.0f}", f"{stats['output_tokens']:.0f}",
        ))
    lines.append("}\n")

    for metric, label in (("support", "PlanSupportMarks"), ("claims", "PlanCoverageMarks")):
        lines.append(f"\\newcommand{{\\{label}}}{{%\n")
        for y, model in zip((3, 2, 1), (*MODELS, "pooled")):
            for summary, offset, style in ((primary, 0.16, "bart"), (check, -0.16, "roberta")):
                values = summary["contrasts"][model]["plan-revision"][metric]["all"]
                lines.append(plot_interval(values, y + offset, style))
        lines.append("}\n")

    lines.append("\\newcommand{\\CueEffectMarks}{%\n")
    for y, metric in ((2, "support"), (1, "claims")):
        for summary, offset, style in ((cue, 0.16, "bart"), (cue_check, -0.16, "roberta")):
            lines.append(plot_interval(summary["differences"][metric], y + offset, style))
    lines.append("}\n")

    lines.append("\\newcommand{\\ArchiveRows}{%\n")
    lines.extend(historical)
    lines.append("}\n")
    output.write_text("".join(lines))


def archive_rows(path):
    groups = defaultdict(dict)
    judge = None
    for line in path.read_text().splitlines():
        if line.startswith("==="):
            judge = line.split()[1]
        if not line.startswith("  "):
            continue
        model, _, report = line.strip().partition(": ")
        entries = {field.split("=", 1)[0]: field.split("=", 1)[1]
                   for field in report.replace(",", " ").split() if "=" in field}
        if "scored_pairs" in entries:
            pairs = entries["scored_pairs"]
            change = entries.get("mean_change", "--")
            adjusted = entries.get("Holm_p", "--")
            groups[model][judge] = (pairs, change, adjusted)
    names = {
        "gemma-2-2b-it": "Gemma 2 2B", "gemma-7b-it": "Gemma 7B (archive label)",
        "llama1b": "Llama 3.2 1B", "llama3b": "Llama 3.2 3B", "mistral7b": "Mistral 7B",
        "qwen2.5_3b": "Qwen2.5 3B", "qwen2.5_7b": "Qwen2.5 7B",
    }
    judges = ("GPT-4.1", "Llama-3.3-70B")
    if set(groups) != set(names) or any(set(group) != set(judges) for group in groups.values()):
        raise ValueError("Unexpected checkpoint or judge in archived paired audit")
    return [
        " & ".join([names[model], *groups[model][judges[0]], *groups[model][judges[1]]])
        + " \\\\" + "\n"
        for model in names
    ]


def save_metrics(path, rows):
    columns = ("id", "model", "method", "claims", "support", "marked", "evidence", "words",
               "within_target", "prompt_tokens", "output_tokens", "server_seconds",
               "empty", "capped", "step_capped")
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bart_scores", type=Path)
    parser.add_argument("roberta_scores", type=Path)
    parser.add_argument("archive_audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("latex_output", type=Path)
    parser.add_argument("--bart-expanded", type=Path, required=True)
    parser.add_argument("--roberta-expanded", type=Path, required=True)
    parser.add_argument("--cue-snapshot", type=Path, required=True)
    parser.add_argument("--cue-bart", type=Path, required=True)
    parser.add_argument("--cue-roberta", type=Path, required=True)
    parser.add_argument("--cue-generations", type=Path, required=True)
    args = parser.parse_args()
    ids = [item["id"] for item in json.loads(args.snapshot.read_text())["items"]]
    cue_ids = [item["id"] for item in json.loads(args.cue_snapshot.read_text())["items"]]
    if set(ids) & set(cue_ids):
        raise ValueError("Main and cue experiment questions must be disjoint")
    bart, roberta = metric_rows(args.bart_scores), metric_rows(args.roberta_scores)
    primary, check = aggregate(bart, ids), aggregate(roberta, ids)
    expanded_ids = ids[:SENSITIVITY_N]
    original_subset = aggregate([row for row in bart if row["id"] in expanded_ids], expanded_ids)
    expanded_bart = aggregate(metric_rows(args.bart_expanded), expanded_ids)
    expanded_roberta = aggregate(metric_rows(args.roberta_expanded), expanded_ids)
    cue_bart, cue_roberta = metric_rows(args.cue_bart), metric_rows(args.cue_roberta)
    cue, cue_check = cue_effect(cue_bart, cue_ids), cue_effect(cue_roberta, cue_ids)
    cue["retention"] = cue_retention(args.cue_generations, cue_ids)
    args.output.mkdir(parents=True, exist_ok=True)
    save_metrics(args.output / "bart-metrics.csv", bart)
    save_metrics(args.output / "roberta-metrics.csv", roberta)
    save_metrics(args.output / "cue-bart-metrics.csv", cue_bart)
    save_metrics(args.output / "cue-roberta-metrics.csv", cue_roberta)
    summary = {"bart": primary, "roberta": check,
               "original_budget_subset_bart": original_subset,
               "expanded_bart": expanded_bart, "expanded_roberta": expanded_roberta,
               "cue_bart": cue, "cue_roberta": cue_check}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(primary, check, original_subset, expanded_bart, expanded_roberta, cue, cue_check,
           archive_rows(args.archive_audit), args.latex_output)


if __name__ == "__main__":
    main()
