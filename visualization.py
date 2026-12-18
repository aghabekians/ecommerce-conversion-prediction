"""Generate evaluation and model-selection figures."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from metrics import ranking_curves


BLUE = "#2878B5"
GREEN = "#16867A"
ORANGE = "#DB8A26"
PURPLE = "#9064B4"
INK = "#172B4D"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": "#344054",
        "axes.edgecolor": "#D0D5DD",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_ranking(y, scores, ranking, output_dir):
    fpr, tpr, precision = ranking_curves(y, scores)
    prevalence = float(np.mean(y))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    axes[0].plot(fpr, tpr, color=BLUE, linewidth=2.4,
                 label=f"ROC AUC = {ranking['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#8B95A5", label="Random ranking")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(loc="lower right", frameon=False)

    axes[1].step(tpr, precision, where="pre", color=GREEN, linewidth=2.0,
                 label=f"Average precision = {ranking['average_precision']:.3f}")
    axes[1].axhline(prevalence, linestyle="--", color="#8B95A5",
                    label=f"Positive prevalence = {prevalence:.3f}")
    axes[1].set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend(loc="upper right", frameon=True, facecolor="white",
                   edgecolor="#E4E7EC", framealpha=0.95)

    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.04))
        ax.grid(alpha=0.20)
    fig.suptitle("Held-out test ranking performance", fontweight="bold", fontsize=15)
    fig.savefig(output_dir / "ranking_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_confusion(default, tuned, threshold, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), layout="constrained")
    vmax = max(default[k] for k in ("tn", "fp", "fn", "tp"))
    vmax = max(vmax, *(tuned[k] for k in ("tn", "fp", "fn", "tp")))
    for ax, metrics, name in zip(axes, (default, tuned), ("Threshold 0.50", f"OOF-selected threshold {threshold:.2f}")):
        matrix = np.array([[metrics["tn"], metrics["fp"]],
                           [metrics["fn"], metrics["tp"]]])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                color = "white" if matrix[i, j] > 0.60 * vmax else INK
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        fontsize=20, fontweight="bold", color=color)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"],
               yticklabels=["No", "Yes"], xlabel="Predicted conversion",
               ylabel="Actual conversion")
        ax.set_title(name, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Held-out test confusion matrices", fontweight="bold", fontsize=15)
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_selection(alpha_summary, thresholds, best_alpha, threshold, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ax = axes[0]
    ax.errorbar(alpha_summary["alpha"], alpha_summary["mean_roc_auc"],
                yerr=alpha_summary["std_roc_auc"], fmt="o-", color=BLUE,
                capsize=4, linewidth=2)
    ax.axvline(best_alpha, linestyle="--", color=ORANGE, label=f"Selected α={best_alpha:g}")
    ax.set(xscale="log", xticks=alpha_summary["alpha"], xlabel="Laplace smoothing α",
           ylabel="Mean validation ROC AUC", title="5-fold alpha selection")
    ax.set_xticklabels([f"{x:g}" for x in alpha_summary["alpha"]])
    ax.legend(frameon=False)

    ax = axes[1]
    for feature, color, label in [("precision", BLUE, "Precision"),
                                  ("recall", ORANGE, "Recall"), ("f1", GREEN, "F1")]:
        ax.plot(thresholds["threshold"], thresholds[feature], color=color, linewidth=2, label=label)
    ax.axvline(threshold, linestyle="--", color=PURPLE, label=f"Chosen t={threshold:.2f}")
    ax.set(xlim=(0.05, 0.95), ylim=(0, 1.04), xlabel="Decision threshold",
           ylabel="Metric", title="Out-of-fold threshold selection")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axes:
        ax.grid(axis="y", color="#E4E7EC")
    fig.suptitle("Training-only model selection", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "model_selection.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_features(feature_table, output_dir):
    table = feature_table.sort_values("likelihood_ratio")
    names = [name.replace("_", " ").capitalize() for name in table["feature"]]
    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(8.6, 5.9), layout="constrained")
    ax.barh(positions - 0.18, table["p_feature_1_given_no_conversion"],
            height=0.33, color="#8BA4BC", label="No conversion (y=0)")
    ax.barh(positions + 0.18, table["p_feature_1_given_conversion"],
            height=0.33, color=GREEN, label="Conversion (y=1)")
    ax.set(yticks=positions, yticklabels=names, xlim=(0, 1),
           xlabel="Conditional probability of feature = 1",
           title="Learned feature probabilities by class")
    ax.grid(axis="x", color="#E4E7EC")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(output_dir / "feature_probabilities.png", dpi=180, facecolor="white")
    plt.close(fig)


def save_figures(y, scores, ranking, default, tuned, threshold,
                 alpha_summary, threshold_results, best_alpha,
                 feature_table, output_dir):
    setup_style()
    plot_ranking(y, scores, ranking, output_dir)
    plot_confusion(default, tuned, threshold, output_dir)
    plot_selection(alpha_summary, threshold_results, best_alpha, threshold, output_dir)
    plot_features(feature_table, output_dir)
