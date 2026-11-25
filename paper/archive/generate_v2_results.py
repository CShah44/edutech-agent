"""Generate the numeric tables and figure coordinates for both V2 papers."""

import json
import runpy
from pathlib import Path
from statistics import mean

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]


def add_macros(path, macros):
    with path.open("a") as stream:
        for name, value in macros.items():
            stream.write(fr"\newcommand{{\{name}}}{{{value}}}" + "\n")


def tex_rows(rows):
    return "%\n" + "\n".join(rows) + "\n"


def architecture():
    archive = runpy.run_path(PAPER / "architecture_review" / "build.py")
    results = PAPER / "architecture_v2" / "results-data.tex"
    archive["write_rows"](results)
    overlap_rows = [[], []]
    dimension_rows = []
    judge, suffix, outcome = archive["JUDGES"][1]
    fields = ("correctness", "completeness", "eli5_quality")
    example_scores = {}
    for index, (model, baseline, agent) in enumerate(archive["MODELS"]):
        systems = ("baseline_" + baseline, agent)
        y = len(archive["MODELS"]) - index
        metrics = [
            json.loads((PROJECT / "non_llm_metrics_output" /
                        f"{system}_0_30000_ragas_summary.json").read_text())
            for system in systems
        ]
        for row, key, start in zip(overlap_rows, ("rouge1", "bert_f1"), (.13, .38)):
            before, after = (metric[key]["mean"] - start for metric in metrics)
            row.append(fr"\overlapdot{{{y}}}{{{before:.5f}}}{{{after:.5f}}}")

        before, after = [archive["read_judge"](judge, suffix, system) for system in systems]
        question_key = archive["question_key"]
        matched = sorted(key for key in before.keys() & after.keys()
                         if question_key(before[key]) == question_key(after[key])
                         and before[key][outcome] and after[key][outcome]
                         and all(before[key][field] and after[key][field] for field in fields))
        values = [mean(float(after[key][field]) - float(before[key][field])
                       for key in matched) for field in fields]
        dimension_rows.append(" & ".join((model, str(len(matched)),
                                          *(f"{value:+.2f}" for value in values))) + r" \\")
        if baseline in ("qwen2.5_3b", "qwen2.5_7b"):
            folder, csv_suffix, field = archive["JUDGES"][0]
            entries = [archive["read_judge"](folder, csv_suffix, system)["29928"]
                       for system in systems]
            key = "ExampleThreeB" if baseline.endswith("_3b") else "ExampleSevenB"
            start, end = [float(entry[field]) for entry in entries]
            example_scores[key] = fr"\({start:.2f}\to{end:.2f}\)"

    add_macros(results, {"RougeDots": tex_rows(overlap_rows[0]),
                         "BertDots": tex_rows(overlap_rows[1]),
                         "DimensionRows": tex_rows(dimension_rows), **example_scores})


def handoff():
    archive = runpy.run_path(PAPER / "citation_handoff_review" / "build.py")
    results = PAPER / "citation_handoff_v2" / "results-data.tex"
    archive["write_results"](results)
    summary = archive["load"](archive["RESULTS"] / "summary.json")
    bart, roberta = summary["results"]
    percent = archive["percentage"]
    metric = "translated_minus_stale"
    cutoffs = []
    for cutoff in ("0.3", "0.5", "0.7"):
        cells = []
        for evaluator in (bart, roberta):
            group = evaluator["pooled"] if cutoff == "0.5" else evaluator["by_threshold"][cutoff]
            cells.append(archive["interval"](group["contrasts"][metric]["support"]))
        cutoffs.append(archive["row"](cutoff, *cells))
    means = bart["pooled"]["means"]
    diagnostic = []
    endpoints = (("citation_incidence", "Valid markers"),
                 ("any_passage_support", "Any passage supports"),
                 ("support", "Cited passage supports"),
                 ("original_only", r"Support only under\\planner labels"))
    for y, (name, label) in zip((3.35, 2.45, 1.55, .65), endpoints):
        stale, translated = (percent(means[arm][name]) for arm in ("stale", "translated"))
        diagnostic.append(fr"\diagnosticrow{{{y}}}{{{label}}}{{{stale}}}{{{translated}}}")
    with (archive["RESULTS"] / "bart-scores.jsonl").open() as stream:
        examples = (json.loads(line) for line in stream)
        tennis = next(row for row in examples if row["id"] == "asqa:202"
                      and row["arm"] == "stale" and row["model"] == "mistral:latest")
    sentence = next(row for row in tennis["sentences"] if "defeating Andy Murray" in row["text"])
    assert sentence["markers"] == [1] and sentence["current"] < .5 <= sentence["original"]
    add_macros(results, {
        "PlanMarkerPercent": percent(means["stale"]["notes_with_markers"]),
        "ThresholdRows": tex_rows(cutoffs),
        "StaleOldMap": percent(means["stale"]["original_only"]),
        "TranslatedOldMap": percent(means["translated"]["original_only"]),
        "DiagnosticRows": tex_rows(diagnostic),
        "TennisWriterScore": f"{sentence['current']:.3f}",
        "TennisPlannerScore": f"{sentence['original']:.3f}",
    })


if __name__ == "__main__":
    architecture()
    handoff()
