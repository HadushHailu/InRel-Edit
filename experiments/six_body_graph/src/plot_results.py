"""Scientific figures from saved graph-benchmark logs and evaluation summaries.

No simulator data or checkpoint is loaded, altered, or selected here. Missing
evaluations are labeled as unavailable; available training logs may be plotted
while fitting continues. Direct/no-edit ratios are descriptive points because
the saved summary contains paired intervals only for correct/control ratios.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from data import TOPOLOGY_EDGES

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"latent": "#2463A6", "direct": "#19897A", "short": "#A85B24",
          "no_edit": "#8A9098", "product": "#B58216", "reverse": "#8354A0"}
SEED_COLORS = ("#2463A6", "#C77924", "#19897A", "#8354A0")
CONDITIONS = (("iid", "seen"), ("iid", "unseen"),
              ("topology", "seen"), ("topology", "unseen"))
CONDITION_LABELS = ("IID\nSeen strengths", "IID\nUnseen strengths",
                    "Held-out topology\nSeen strengths", "Held-out topology\nUnseen strengths")
HORIZONS = np.array([.2, .4, .7, 1., 1.4, 2.])
SCAFFOLD_NOTE = "State-observed synthetic scaffold; response units = 20 × physical displacement."
CI_NOTE = "95% intervals resample whole worlds, conditional on the three fitted seeds and training data."


def configure_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .2,
        "grid.linewidth": .6, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none"})


def read_json(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as error:
        # A training process may be replacing its log during a preview run.
        print(f"Skipping unreadable current file {path}: {error}", file=sys.stderr)
        return None


def saved_entry(summary, kind, key):
    entry = (summary or {}).get(kind, {}).get(key)
    scalar = "ratio" if kind == "ratios" else "rmse"
    if not entry or entry.get(scalar) is None or not np.isfinite(entry[scalar]):
        return None
    return entry


def add_point(ax, x, entry, *, color, marker="o", label=None, ratio=True, size=6):
    if entry is None:
        return False
    value = entry["ratio" if ratio else "rmse"]
    ci = entry.get("ci95")
    # Draw the actual interval, even if a percentile interval happens not to
    # contain the point estimate; never clip or alter CI endpoints.
    if ci is not None and np.isfinite(ci).all():
        ax.vlines(x, ci[0], ci[1], color=color, linewidth=1.5, zorder=3)
        ax.plot([x, x], ci, marker="_", color=color, markersize=7,
                linestyle="none", zorder=3)
    ax.plot(x, value, marker=marker, markersize=size, color=color,
            linestyle="none", label=label, zorder=4)
    return True


def direct_noedit_ratio(summary, scope, horizon=None):
    suffix = f"effect_{scope}" + (f"_h{horizon}" if horizon is not None else "") + "_mse"
    numerator = saved_entry(summary, "metrics", f"single_direct_conditioned_{suffix}")
    denominator = saved_entry(summary, "metrics", f"single_no_edit_{suffix}")
    if numerator and denominator and denominator["rmse"] > 0:
        return {"ratio": numerator["rmse"] / denominator["rmse"], "ci95": None}
    return None


def finish(fig, output, name, footer, bottom=.16):
    fig.text(.02, .025, footer, ha="left", va="bottom", fontsize=8.3, color="#49515B")
    fig.tight_layout(rect=(0, bottom, 1, .92))
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(fig)
    return str(output / f"{name}.png")


def benchmark_graphs(output):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.7))
    names = ("Path", "T tree", "Star", "Triangle + tail", "4-cycle + leaf")
    positions = (
        np.array([[-.9,.2],[-.45,.2],[0,.2],[.45,.2],[.9,.2],[.7,-.65]]),
        np.array([[-.8,.3],[-.2,.3],[.4,.3],[.95,.3],[-.2,-.35],[.8,-.65]]),
        np.array([[0,.15],[-.7,.65],[.7,.65],[-.7,-.3],[.7,-.3],[.9,-.85]]),
        np.array([[-.9,.5],[-.9,-.15],[-.35,.2],[.3,.2],[.9,.2],[.7,-.65]]),
        np.array([[-.5,.55],[.1,.55],[.1,-.05],[-.5,-.05],[-1.,.85],[.85,-.65]]),
    )
    palette = ("#3E79B6", "#42A59D", "#D29B34", "#9A70B6", "#D57B65", "#929AA3")
    for index, (ax, coords, edges, title) in enumerate(zip(axes, positions, TOPOLOGY_EDGES, names)):
        for first, second in edges:
            ax.plot(coords[[first, second], 0], coords[[first, second], 1],
                    color="#4D5967", lw=2.5, zorder=1)
        ax.scatter(coords[:, 0], coords[:, 1], s=450, c=palette,
                   edgecolors="white", linewidths=1.6, zorder=2)
        for node, (x, y) in enumerate(coords):
            ax.text(x, y, str(node+1) if node<5 else "I", color="white",
                    ha="center", va="center", fontsize=10, fontweight="bold")
        ax.set_title(title + ("\nHeld out" if index==4 else "\nTraining family"),
                     color="#A85B24" if index==4 else "#2C3C50")
        ax.set_xlim(-1.2, 1.15); ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Variable graph benchmark: five connected bodies and one isolated body", fontsize=15, x=.02, ha="left")
    footer = ("Topology diagrams are schematic; identities and six-body positions are randomized. Graph edges are hidden from the learner.\n"
              "Triangle + tail and 4-cycle + leaf share their degree sequence and edge count. I = isolated body. " + SCAFFOLD_NOTE)
    return finish(fig, output, "benchmark_graphs", footer, bottom=.13)


def training_curves(root, output):
    directories = sorted((root / "results").glob("seed_*"))
    rows = []
    for directory in directories:
        try:
            seed = int(directory.name.split("_")[-1])
        except ValueError:
            continue
        logs = {kind: read_json(directory / f"{kind}_log.json") for kind in
                ("factual", "editor_long", "editor_short", "direct_long")}
        if any(logs.values()):
            rows.append((seed, logs))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    styles = {"editor_long": "-", "editor_short": ":", "direct_long": "--"}
    factual_any, edit_any, available_kinds = False, False, set()
    for seed, logs in rows:
        color = SEED_COLORS[seed % len(SEED_COLORS)]
        for kind, log in logs.items():
            key = "validation_mse" if kind=="factual" else "validation_effect_mse"
            valid = [r for r in (log or []) if key in r and r[key] >= 0 and np.isfinite(r[key])]
            if not valid:
                continue
            steps = np.array([r["step"] for r in valid])
            rmse = np.sqrt([r[key] for r in valid])
            if kind=="factual":
                axes[0].plot(steps, rmse, color=color, lw=1.8, label=f"Seed {seed}")
                factual_any = True
            else:
                axes[1].plot(steps, rmse, color=color, linestyle=styles[kind], lw=1.7)
                available_kinds.add(kind); edit_any = True
    axes[0].set_title("Factual encoder + decoder: validation response RMSE")
    axes[1].set_title("Edit training: validation effect RMSE")
    for ax in axes:
        ax.set_xlabel("Optimization step"); ax.set_ylabel("RMSE (response units)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k"))
        ax.set_ylim(bottom=0)
    for step, label in ((10000, "Short budget: 10k"), (40000, "Long budget: 40k")):
        axes[0].axvline(step, color="#737B86", linestyle=":", linewidth=1)
        axes[0].text(step, .98, label, transform=axes[0].get_xaxis_transform(),
                     ha="right", va="top", rotation=90, fontsize=8, color="#515862")
    axes[0].set_xlim(0, 42000)
    for step in (3000, 12000):
        axes[1].axvline(step, color="#737B86", linestyle=":", linewidth=1)
    axes[1].set_xlim(0, 12600)
    if factual_any:
        axes[0].legend(frameon=False, loc="lower right")
    if edit_any:
        labels = {"editor_long": "Latent, long (12k)", "editor_short": "Latent, short (3k)",
                  "direct_long": "Direct effect, long (12k)"}
        handles = [Line2D([0], [0], color="#3D4650", ls=styles[kind], label=labels[kind])
                   for kind in styles if kind in available_kinds]
        axes[1].legend(handles=handles, frameon=False, loc="upper right", fontsize=9)
    else:
        axes[1].text(.5, .5, "Editor logs not yet available", transform=axes[1].transAxes,
                     ha="center", va="center", color="#5D6671")
    fig.suptitle("Training curves from all available log records", fontsize=15, x=.02, ha="left")
    return finish(fig, output, "training_curves",
                  SCAFFOLD_NOTE + "\nColors identify model seeds; curves show validation values, not confidence intervals. Short/long factual budgets: 10k/40k; edit budgets: 3k/12k.", bottom=.13)


def load_summaries(root):
    return {(split, strengths, budget): read_json(root / "results" /
            f"evaluation_{split}_{strengths}_{budget}.json")
            for split, strengths in CONDITIONS for budget in ("long", "short")}


def edit_results(summaries, output):
    if not any(summaries.values()):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
    for ax, scope, title in zip(axes, ("all", "remote_distant"),
                                ("All responses", "Remote bodies at distance ≥2 from the actuator")):
        for x, condition in enumerate(CONDITIONS):
            summary = summaries.get((*condition, "long"))
            correct = saved_entry(summary, "ratios", f"correct_vs_no_edit_effect_{scope}")
            plotted = add_point(ax, x-.15, correct, color=COLORS["latent"])
            add_point(ax, x+.13, direct_noedit_ratio(summary, scope), color=COLORS["direct"], marker="s")
            short = summaries.get((*condition, "short"))
            short_value = saved_entry(short, "ratios", f"correct_vs_no_edit_effect_{scope}")
            add_point(ax, x, short_value, color=COLORS["short"], marker="D", size=5)
            if not plotted:
                ax.text(x, .04, "Unavailable", transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=8, color="#737B86")
        ax.axhline(1, color="#545E6C", ls="--", lw=1)
        ax.set_xticks(range(4), CONDITION_LABELS, fontsize=9)
        ax.set_xlim(-.5, 3.5); ax.set_ylim(bottom=0)
        ax.set_ylabel("Effect RMSE / no-edit effect RMSE")
        ax.set_title(title)
    handles = [Line2D([0], [0], marker=marker, color=color, lw=0, label=label) for marker,color,label in
               (("o",COLORS["latent"],"Latent edit, long + paired 95% CI"),
                ("s",COLORS["direct"],"Direct effect / no edit (descriptive point)"),
                ("D",COLORS["short"],"Latent edit, short + paired 95% CI"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .10), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Edit effect accuracy across topology, strengths, and training budgets", fontsize=15, x=.02, ha="left")
    return finish(fig, output, "edit_results", SCAFFOLD_NOTE + "\n" + CI_NOTE + " Ratios below 1 improve on no edit; all four long conditions are shown.", bottom=.23)


def trajectory_results(summaries, output):
    if not any(summaries.get((split, "seen", "long")) for split in ("iid", "topology")):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5))
    for ax, split, title in zip(axes, ("iid", "topology"), ("IID topology", "Held-out topology")):
        summary = summaries.get((split, "seen", "long"))
        latent_points, direct_points = [], []
        positive = True
        for index, time in enumerate(HORIZONS):
            latent = saved_entry(summary, "ratios", f"correct_vs_no_edit_effect_remote_distant_h{index}")
            direct = direct_noedit_ratio(summary, "remote_distant", index)
            for metric, collected in ((latent, latent_points), (direct, direct_points)):
                if metric:
                    collected.append((time, metric["ratio"]))
                    positive &= metric["ratio"] > 0 and (metric.get("ci95") is None or metric["ci95"][0] > 0)
            add_point(ax, time, latent, color=COLORS["latent"])
            add_point(ax, time, direct, color=COLORS["direct"], marker="s", size=5)
        for points, color, style in ((latent_points, COLORS["latent"], "-"),
                                     (direct_points, COLORS["direct"], "--")):
            if points:
                xx, yy = np.asarray(points).T
                ax.plot(xx, yy, color=color, ls=style, lw=1.3, zorder=2)
        if not latent_points:
            ax.text(.5, .5, "Evaluation unavailable", transform=ax.transAxes, ha="center")
        ax.axhline(1, color="#545E6C", ls=":", lw=1)
        ax.set_yscale("log" if positive else "symlog", **({} if positive else {"linthresh": .05}))
        ax.set_xticks(HORIZONS); ax.set_xlabel("Time after force onset (seconds)")
        ax.set_ylabel("Remote-distant effect RMSE / no-edit RMSE")
        ax.set_title(title + " · seen strengths · long budget")
    handles = [Line2D([0], [0], color=COLORS["latent"], marker="o", label="Latent edit + paired 95% CI"),
               Line2D([0], [0], color=COLORS["direct"], marker="s", ls="--", label="Direct effect (descriptive points)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .105), ncol=2, frameon=False)
    fig.suptitle("Remote response accuracy at every evaluation horizon", fontsize=15, x=.02, ha="left")
    return finish(fig, output, "trajectory_results", SCAFFOLD_NOTE + "\n" + CI_NOTE + " Logarithmic ratio axis; dashed reference = no-edit error. No horizon or response threshold selection.", bottom=.23)


def composition_results(summaries, output):
    selected = {split: summaries.get((split, "seen", "long")) for split in ("iid", "topology")}
    if not any(summary and any(k.startswith("repeat_") for k in summary.get("metrics", {})) for summary in selected.values()):
        return None
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.3), sharey="row")
    columns = (("075", "Same edge: 0.75 × 0.75 = 0.5625"),
               ("050", "Same edge: 0.5 × 0.5 = 0.25"),
               ("distinct", "Two different edges: each ×0.5"))
    for row, (split, summary) in enumerate(selected.items()):
        for column, (factor, title) in enumerate(columns):
            ax = axes[row, column]
            if factor=="distinct":
                items = [("Forward", "distinct_forward_effect_all_mse", COLORS["latent"]),
                         ("Reverse", "distinct_reverse_effect_all_mse", COLORS["reverse"]),
                         ("No edit", "distinct_no_edit_effect_all_mse", COLORS["no_edit"])]
            else:
                items = [("Sequential", f"repeat_{factor}_sequential_effect_all_mse", COLORS["latent"]),
                         ("One product\nfactor", f"repeat_{factor}_product_effect_all_mse", COLORS["product"]),
                         ("Direct product\nfactor", f"repeat_{factor}_direct_product_effect_all_mse", COLORS["direct"]),
                         ("No edit", f"repeat_{factor}_no_edit_effect_all_mse", COLORS["no_edit"])]
            for x, (label, key, color) in enumerate(items):
                entry = saved_entry(summary, "metrics", key)
                if entry:
                    ax.bar(x, entry["rmse"], color=color, alpha=.82, width=.66, zorder=2)
                    add_point(ax, x, entry, color="#253343", ratio=False, marker="_", size=7)
                else:
                    ax.text(x, .04, "N/A", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
            ax.set_xticks(range(len(items)), [item[0] for item in items], fontsize=8.5)
            ax.set_ylim(bottom=0); ax.set_title(title, fontsize=11)
            ax.set_ylabel(("IID" if split=="iid" else "Held-out topology") + "\nEffect RMSE (response units)")
    fig.suptitle("Composition against the actual cumulative physical change", fontsize=15, x=.02, ha="left")
    footer = (SCAFFOLD_NOTE + " All responses, all held-out queries; long-budget fits.\n"
              + CI_NOTE + " Bars have RMSE intervals; overlap is not a paired significance test.\n"
              "0.5625 interpolates within the factor interval; 0.25 additionally extrapolates below trained strengths. A direct predictor has no sequential memory operation.")
    return finish(fig, output, "composition_results", footer, bottom=.14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Experiment directory containing results/")
    parser.add_argument("--output", type=Path, help="Figure directory; defaults to ROOT/results/figures")
    args = parser.parse_args()
    output = args.output or args.root / "results/figures"
    configure_style()
    created = [benchmark_graphs(output), training_curves(args.root, output)]
    summaries = load_summaries(args.root)
    created.extend([edit_results(summaries, output), trajectory_results(summaries, output),
                    composition_results(summaries, output)])
    for path in filter(None, created):
        print(path)
    if not any(summaries.values()):
        print("Evaluation summaries are not available yet; evaluation figures were not fabricated.")


if __name__ == "__main__":
    main()
