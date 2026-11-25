"""Build the review PDF with tables generated from the archived evaluations."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RESULTS = ROOT / "output" / "citation-handoff"


def load(path):
    return json.loads(path.read_text())


def percentage(value):
    return f"{100 * value:.1f}"


def interval(result):
    values = [round(100 * val, 1) or 0.0 for val in (result["effect"], *result["ci95"])]
    return r"\(" + f"{values[0]:+.1f}\\;[{values[1]:+.1f}, {values[2]:+.1f}]" + r"\)"


def row(*values):
    return " & ".join(values) + r" \\"


def write_results(path):
    summary = load(RESULTS / "summary.json")
    audit = load(RESULTS / "audit-summary.json")
    snapshot = load(RESULTS / "snapshot.json")
    items = snapshot["items"]
    bart, roberta = summary["results"]
    assert bart["evaluator"] == "facebook/bart-large-mnli"
    assert roberta["evaluator"] == "roberta-large-mnli"
    primary = "translated_minus_stale"
    arms = ("aligned", "stale", "translated", "stripped")
    models = {
        "llama3.2:latest": "Llama 3.2 3B",
        "mistral:latest": "Mistral 7B",
        "nim/nvidia/nemotron-3.5-bolt-e4b": "Nemotron 3.5 Bolt E4B",
    }
    questions = len(items)
    assert bart["pooled"]["questions"] == roberta["pooled"]["questions"] == questions
    arm_tables = (bart["pooled"]["means"], roberta["pooled"]["means"])
    contrasts = tuple(result["pooled"]["contrasts"] for result in (bart, roberta))
    order = {entry["evaluator"]: entry["pooled"]["metrics"]["support"]
             for entry in summary["reordered"]}
    captured = bart["by_model"]["mistral:latest"]["means"]
    macros = {
        "QuestionCount": questions,
        "QuestionSeed": snapshot["seed"],
        "EliCount": sum(item["dataset"] == "eli5" for item in items),
        "AsqaCount": sum(item["dataset"] == "asqa" for item in items),
        "AnswerCount": f"{questions * len(models) * len(arms):,}",
        "ReorderCount": 2 * summary["reordered"][0]["pooled"]["questions"],
        "BootstrapCount": f'{summary["bootstrap_replicates"]:,}',
        "AuditQuestions": audit["question_count"],
        "AuditAnswers": audit["answer_count"],
        "AuditedSentences": audit["valid_citation_sentences"],
        "AuditAgreement": percentage(audit["agreement_on_valid_citation_sentences"]),
        "AuditEffect": interval(audit["judge_translated_minus_stale"]),
        "AuditBartEffect": interval(audit["bart_translated_minus_stale"]),
        "MistralPlansCapped": round(questions * captured["aligned"]["notes_capped"]),
        "MistralAnswersCapped": round(questions * sum(captured[arm]["capped"] for arm in arms)),
        "MistralAnswers": questions * len(arms),
        "PrimaryEffect": interval(contrasts[0][primary]["support"]),
        "RobertaEffect": interval(contrasts[1][primary]["support"]),
        "OldMapEffect": interval(contrasts[0][primary]["original_only"]),
        "AnyPassageBart": interval(contrasts[0][primary]["any_passage_support"]),
        "AnyPassageRoberta": interval(contrasts[1][primary]["any_passage_support"]),
        "EliCoverageBart": interval(bart["by_dataset"]["eli5"]["contrasts"][primary]["coverage"]),
        "AsqaCoverageBart": interval(bart["by_dataset"]["asqa"]["contrasts"][primary]["coverage"]),
        "ReorderBart": interval(order[bart["evaluator"]]["reordered"]),
        "ReorderRoberta": interval(order[roberta["evaluator"]]["reordered"]),
        "ReorderInteraction": interval(order[bart["evaluator"]]["reordered_minus_fixed"]),
        "AlignedSupport": percentage(arm_tables[0]["aligned"]["support"]),
        "StaleSupport": percentage(arm_tables[0]["stale"]["support"]),
        "TranslatedSupport": percentage(arm_tables[0]["translated"]["support"]),
        "StrippedSupport": percentage(arm_tables[0]["stripped"]["support"]),
        "MatchedCount": sum(model["matching_sentences"] for model in bart["exact_sentence_matches"].values()),
        "MatchedRestored": sum(model["matched_restorations_compatible_with_old_notes"]
                               for model in bart["exact_sentence_matches"].values()),
    }
    keys = (
        ("stale_minus_aligned", "Stale $-$ aligned"),
        (primary, "Translated $-$ stale"),
        ("stripped_minus_stale", "Stripped $-$ stale"),
        ("translated_minus_stripped", "Translated $-$ stripped"),
        ("translated_minus_aligned", "Translated $-$ aligned"),
    )
    groups = [("Pooled", bart["pooled"], roberta["pooled"])]
    for metric, names in (("by_model", models), ("by_dataset", {"eli5": "ELI5", "asqa": "ASQA"})):
        groups.extend((label, bart[metric][key], roberta[metric][key]) for key, label in names.items())
    points = []
    for y, (label, primary_panel, secondary_panel) in enumerate(reversed(groups), start=1):
        points.append(fr"\node[anchor=east] at (-0.45,{y}) {{{label}}};")
        for evaluator, offset, panel in (("bart", 0.14, primary_panel),
                                          ("roberta", -0.14, secondary_panel)):
            effect = panel["contrasts"][primary]["support"]
            coordinates = (y + offset, 100 * effect["effect"], *(100 * x for x in effect["ci95"]))
            args = "".join(f"{{{value:.5f}}}" for value in coordinates)
            points.append(fr"\supportpoint{{{evaluator}}}{args}")
    tables = {
        "MeanRows": [row(arm.capitalize(), *(percentage(table[arm]["support"]) for table in arm_tables),
                         percentage(arm_tables[0][arm]["citation_incidence"]),
                         percentage(arm_tables[0][arm]["any_passage_support"])) for arm in arms],
        "ContrastRows": [row(label, *(interval(table[key]["support"]) for table in contrasts))
                         for key, label in keys],
        "SupportPointRows": points,
    }
    lines = [f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in macros.items()]
    lines.extend(f"\\newcommand{{\\{key}}}{{%\n" + "\n".join(values) + "\n}"
                 for key, values in tables.items())
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=ROOT / "output" / "archive" / "pdf" / "citation-handoff-review.pdf")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="citation-review-") as directory:
        folder = Path(directory)
        for file in (HERE / "main.tex", HERE / "figures.tex", HERE / "references.bib",
                     HERE.parent / "controlled_revision" / "llncs.cls",
                     HERE.parent / "controlled_revision" / "splncs04.bst"):
            shutil.copy2(file, folder)
        write_results(folder / "results-data.tex")
        latex = ("pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex")
        for command in (latex, ("bibtex", "main"), latex, latex):
            result = subprocess.run(command, cwd=folder, capture_output=True,
                                    encoding="utf-8", errors="replace")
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
