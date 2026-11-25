"""Regenerate manuscript results from the archived emulator run."""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ARTIFACTS = PROJECT.parents[1] / "output" / "offline-android"
BENCHMARK = ARTIFACTS / "benchmark"
VALIDATION = ARTIFACTS / "validation"
sys.path.insert(0, str(PROJECT / "offline_android"))

from benchmark_report import analyze, load_rows
from validation_report import summarize

MODES = {
    "quick": "Single pass",
    "adaptive": "Adaptive plan",
    "full": "Five roles",
    "revision": "Draft and revise",
}


def seconds(milliseconds):
    return f"{milliseconds / 1000:.2f}"


def tex_rows(rows):
    return "%\n" + "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)


def table(panel):
    for mode, label in MODES.items():
        row = panel[mode]
        low, high = row["latency_range_ms"]
        yield (label, row["answerable_n"], row["fully_correct"], row["partly_correct"],
               row["grounded"], row["clear"], seconds(row["median_ms"]),
               f"{seconds(low)}--{seconds(high)}", f'{row["median_total_tokens"]:g}')


def extraction_results():
    status, runs = load_rows(VALIDATION / "results.json")
    report = summarize(status, runs, VALIDATION / "ratings.csv", VALIDATION / "corpus.json")
    rows = []
    for mode, label in (("quick", "Single pass"), ("evidence", "Extractive selection")):
        row = report["modes"][mode]
        rows.append((label, row["fully_correct"], row["fully_grounded"],
                     row["answerable_passed_without_answer"], row["appropriately_abstained"],
                     row["model_calls_all_questions"], seconds(row["median_answerable_ms"]),
                     seconds(row["median_answerable_with_model_call_ms"])))
    return {
        "ExtractionCount": report["questions"],
        "ExtractionAnswerable": report["modes"]["quick"]["answerable"],
        "ExtractionUnsupported": report["modes"]["quick"]["unanswerable"],
        "VerifiedExtracts": report["evidence_answers_verified_as_exact_source_sentences"],
        "ExtractionRows": tex_rows(rows),
    }


def main():
    status, runs = load_rows(BENCHMARK / "results.json")
    report = analyze(status, runs, BENCHMARK / "ratings.csv")
    environment = (BENCHMARK / "environment.txt").read_text()

    def memory(field):
        return f"{int(re.search(field + r':\s*(\d+)', environment)[1]) / 1024:.1f}"

    answerable = report["all"]["quick"]["answerable_n"]
    paired = report["paired_two_call_comparison"]
    out_of_scope = report["out_of_scope_by_retrieval"]
    abstentions = []
    for mode, label in MODES.items():
        groups = out_of_scope[mode]
        fractions = [
            f"{group['abstained']}/{group['questions']}" if group["questions"] else "--"
            for group in groups.values()
        ]
        abstentions.append((label, *fractions))
    commands = {
        "QuestionCount": report["questions"],
        "RunCount": report["rows"],
        "AnswerableCount": answerable,
        "PairedCount": len(report["paired_two_call_questions"]),
        "SinglePartCount": len({run["id"] for run in runs if run["id"].startswith("S")}),
        "RevisionUnsupportedCount": report["all"]["revision"]["unanswerable_n"],
        "FullMatchedAbstentions": out_of_scope["full"]["with_passage"]["abstained"],
        "UnanswerableCount": report["all"]["quick"]["unanswerable_n"],
        "GoldRetrieved": report["gold_passages_retrieved"],
        "FullRows": tex_rows(table(report["all"])),
        "PairedRows": tex_rows(table(paired)),
        "PairwiseRows": tex_rows(
            (MODES[mode], counts["adaptive_better"], counts["tied"], counts["adaptive_worse"])
            for mode, counts in report["paired_factual_grade_comparisons"].items()
        ),
        "AbstentionRows": tex_rows(abstentions),
        "RuntimePeak": memory("VmHWM"),
        "RuntimeResident": memory("VmRSS"),
        "AppPss": memory("TOTAL PSS"),
        "DifferentSingleAnswers": len(report["single_part_questions_with_different_quick_and_adaptive_outputs"]),
        "AdaptiveIntermediateStops": paired["adaptive"]["intermediate_capped"],
        "RevisionIntermediateStops": paired["revision"]["intermediate_capped"],
        "FullIntermediateStops": report["all"]["full"]["intermediate_capped"],
        "FullIntermediateCalls": sum(len(run["calls"][:-1]) for run in runs
                                     if run["mode"] == "full" and not run["id"].startswith("U")),
        "CitationCounts": ", ".join(str(report["all"][mode]["citations_present"]) for mode in list(MODES)[:3]),
    }
    for mode, prefix in (("quick", "Quick"), ("adaptive", "Adaptive"), ("full", "Full")):
        commands[f"{prefix}Correct"] = report["all"][mode]["fully_correct"]
        commands[f"{prefix}Latency"] = seconds(report["all"][mode]["median_ms"])
    for mode, prefix in (("adaptive", "Adaptive"), ("revision", "Revision")):
        commands[f"{prefix}PairedCorrect"] = paired[mode]["fully_correct"]
        commands[f"{prefix}PairedLatency"] = seconds(paired[mode]["median_ms"])

    commands.update(extraction_results())
    source = "% Generated by generate_results.py from the frozen Android runs.\n"
    source += "".join(rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in commands.items())
    (HERE / "results-data.tex").write_text(source)


if __name__ == "__main__":
    main()
