"""Post-evaluation figure correction: plot MSE ratios with accurate labels.

Reads sealed numerical evaluation JSON without changing the experiment or seal.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONDITIONS = [
    ("iid_seen_long", "IID\nseen"),
    ("iid_unseen_long", "IID\nunseen"),
    ("topology_seen_long", "Held-out graph\nseen"),
    ("topology_unseen_long", "Held-out graph\nunseen"),
]


def ratio(summary, key):
    entry = summary["ratios"][key]
    return entry["ratio"], entry["ci95"]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    for ax, (scope, title) in zip(axes, [
        ("all", "All response effects"),
        ("remote_distant", "Distant-body effects"),
    ]):
        xs = np.arange(len(CONDITIONS))
        latent = []
        low = []
        high = []
        direct = []
        for stem, _ in CONDITIONS:
            summary = json.loads((RESULTS / f"evaluation_{stem}.json").read_text())
            value, ci = ratio(summary, f"correct_vs_no_edit_effect_{scope}")
            latent.append(value)
            low.append(value - ci[0])
            high.append(ci[1] - value)
            metrics = summary["metrics"]
            numerator = metrics[f"single_direct_conditioned_effect_{scope}_mse"]["mse"]
            denominator = metrics[f"single_no_edit_effect_{scope}_mse"]["mse"]
            direct.append(numerator / denominator)
        ax.errorbar(xs - .10, latent, yerr=[low, high], fmt="o", capsize=3,
                    label="Latent edit, paired 95% CI", color="#2463A5")
        ax.scatter(xs + .10, direct, marker="s", label="Direct predictor, point estimate",
                   color="#168873")
        ax.axhline(1, ls="--", lw=1, color="#666")
        ax.set_xticks(xs, [label for _, label in CONDITIONS])
        ax.set_title(title)
        ax.set_ylabel("Effect MSE / no-edit effect MSE")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Predicting the physical effect of an edited connection", fontsize=14)
    fig.text(.01, .01, "Ratios below 1 improve on no edit. Intervals resample worlds and are conditional on three fitted seeds.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(HERE / "effect_ratios_corrected.png", dpi=180)
    fig.savefig(HERE / "effect_ratios_corrected.svg")


if __name__ == "__main__":
    main()
