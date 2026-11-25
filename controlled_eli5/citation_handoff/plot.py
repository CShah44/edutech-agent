"""Plot paired citation-support effects from the generated analysis summary."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from generate import read_json


MODEL_LABELS = {
    "llama3.2:latest": "Llama 3.2 3B",
    "mistral:latest": "Mistral 7B",
    "nim/nvidia/nemotron-3.5-bolt-e4b": "Nemotron 3.5 Bolt E4B",
}
CONTRAST_LABELS = {
    "stale_minus_aligned": "Stale − aligned",
    "translated_minus_stale": "Translated − stale",
    "stripped_minus_stale": "Stripped − stale",
    "translated_minus_stripped": "Translated − stripped",
    "translated_minus_aligned": "Translated − aligned",
}


def errorbar(axis, y, estimate, offset, color, marker):
    effect, (low, high) = estimate["effect"], estimate["ci95"]
    axis.errorbar(
        100 * effect, y + offset, xerr=[[100 * (effect - low)], [100 * (high - effect)]],
        fmt=marker, color=color, capsize=3, markersize=5, linewidth=1.3,
    )


def plot(summary, output):
    results = summary["results"]
    style = [(-0.13, "#15556e", "o", "BART-large-MNLI"),
             (0.13, "#a3451b", "s", "RoBERTa-large-MNLI")]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), layout="constrained", sharex=True)
    models = results[0]["pooled"]["models"]
    subgroups = ["Pooled", *(MODEL_LABELS.get(model, model) for model in models), "ELI5", "ASQA"]
    for result, (offset, color, marker, _) in zip(results, style):
        for index, contrast in enumerate(CONTRAST_LABELS):
            errorbar(axes[0], index, result["pooled"]["contrasts"][contrast]["support"],
                     offset, color, marker)
        panels = [result["pooled"], *(result["by_model"][model] for model in models),
                  result["by_dataset"]["eli5"], result["by_dataset"]["asqa"]]
        for index, panel in enumerate(panels):
            errorbar(axes[1], index,
                     panel["contrasts"]["translated_minus_stale"]["support"],
                     offset, color, marker)
    for axis, labels in zip(axes, (CONTRAST_LABELS.values(), subgroups)):
        axis.set_yticks(list(range(len(labels))), labels)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        axis.axvline(0, color="#737b83", linewidth=0.9)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e4e8eb", linewidth=0.8)
        axis.tick_params(axis="y", length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.set_xlabel("Citation support difference (percentage points)")
    axes[0].set_title("All conditions", loc="left")
    axes[1].set_title("Translated versus stale", loc="left")
    legend = [
        Line2D([], [], color=color, marker=marker, label=label, linestyle="None")
        for _, color, marker, label in style
    ]
    fig.legend(handles=legend, loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output, dpi=240, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read_json(args.summary), args.output)


if __name__ == "__main__":
    main()
