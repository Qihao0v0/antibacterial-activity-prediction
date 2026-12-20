"""Create presentation figures after running evaluate.py."""
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

from evaluate import RESULTS, read

NAMES = {
    "rf": "RF",
    "mlp": "MLP",
    "stokes2020": "Stokes 2020",
    "liu2023": "Liu 2023",
    "wong2024": "Wong 2024",
}
COLORS = {
    "rf": "#64748b",
    "mlp": "#257e91",
    "stokes2020": "#6558a6",
    "liu2023": "#167453",
    "wong2024": "#b45326",
}
CONFIG = tomllib.loads((RESULTS.parent / "experiment.toml").read_text())
FOLDS = CONFIG["folds"]
summary = read("metrics.csv")
folder = RESULTS / "figures"
folder.mkdir(exist_ok=True)
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "svg.fonttype": "none",
})


def save(fig, name):
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def out_of_fold():
    result = {}
    for row in summary:
        name = row["model"]
        chunks = []
        for fold in range(1, FOLDS + 1):
            chunks.extend(read(f"{name}_{fold}_pred.csv"))
        ids = np.asarray([int(point["row_id"]) for point in chunks])
        labels = np.asarray([int(point["label"]) for point in chunks])
        probabilities = np.asarray([float(point["probability"]) for point in chunks])
        if len(ids) == 0 or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Duplicate or empty predictions for {name}")
        size = int(ids.max()) + 1
        y = np.full(size, -1, dtype=int)
        probability = np.full(size, np.nan)
        y[ids] = labels
        probability[ids] = probabilities
        if (y < 0).any() or not np.isfinite(probability).all():
            raise ValueError(f"Incomplete out-of-fold predictions for {name}")
        result[name] = (y, probability)
    if len({tuple(labels) for labels, _ in result.values()}) != 1:
        raise ValueError("Models were evaluated on different labels")
    return result


oof = out_of_fold()
first_y = next(iter(oof.values()))[0]
prevalence = first_y.mean()

fig, ax = plt.subplots(figsize=(9, 4.8))
positions = np.arange(len(summary))
means = np.asarray([float(row["auprc_mean"]) for row in summary])
standard_deviations = np.asarray([float(row["auprc_sd"]) for row in summary])
bars = ax.bar(
    positions,
    means,
    yerr=standard_deviations,
    capsize=5,
    width=0.62,
    color=[COLORS[row["model"]] for row in summary],
    alpha=0.88,
    label="Mean ± SD",
    zorder=2,
)
for index, row in enumerate(summary):
    values = [
        float(read(f"{row['model']}_{fold}_metrics.csv")[0]["auprc"])
        for fold in range(1, FOLDS + 1)
    ]
    offsets = np.linspace(-0.15, 0.15, FOLDS)
    ax.scatter(
        np.full(FOLDS, index) + offsets,
        values,
        s=24,
        color="white",
        edgecolor="#1e293b",
        linewidth=0.8,
        zorder=3,
        label="Fold" if index == 0 else None,
    )
ax.axhline(prevalence, color="#475569", linestyle="--", linewidth=1.2,
           label=f"Positive prevalence ({prevalence:.1%})")
ax.bar_label(bars, fmt="%.3f", padding=6)
ax.set_xticks(positions, [NAMES[row["model"]] for row in summary])
ax.set_ylabel("AUPRC")
ax.set_ylim(0, max(means + standard_deviations) * 1.22)
ax.set_title("Stokes 2020 E. coli • Five-fold AUPRC (mean ± SD)")
ax.legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "auprc")

fig, ax = plt.subplots(figsize=(7.4, 5.4))
for row in summary:
    name = row["model"]
    y, probability = oof[name]
    precision, recall, _ = precision_recall_curve(y, probability)
    average_precision = average_precision_score(y, probability)
    ax.plot(
        recall,
        precision,
        color=COLORS[name],
        linewidth=2,
        label=f"{NAMES[name]} (AP = {average_precision:.3f})",
    )
ax.axhline(prevalence, color="#475569", linestyle="--", linewidth=1.2,
           label=f"Prevalence ({prevalence:.1%})")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Stokes 2020 E. coli • Out-of-fold precision-recall curves")
ax.legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "pr_curves")

neural = [row for row in summary if row["model"] != "rf"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for row in neural:
    name = row["model"]
    curves = [read(f"{name}_{fold}_curve.csv") for fold in range(1, FOLDS + 1)]
    epochs = np.arange(1, len(curves[0]) + 1)
    for key, axis, label in (
        ("valid_auprc", axes[0], "Validation AUPRC"),
        ("train_loss", axes[1], "Training BCE loss"),
    ):
        values = np.asarray([[float(point[key]) for point in curve] for curve in curves])
        mean = values.mean(axis=0)
        standard_deviation = values.std(axis=0, ddof=1)
        axis.plot(epochs, mean, color=COLORS[name], linewidth=2, label=NAMES[name])
        axis.fill_between(
            epochs,
            mean - standard_deviation,
            mean + standard_deviation,
            color=COLORS[name],
            alpha=0.14,
            linewidth=0,
        )
axes[0].axhline(prevalence, color="#475569", linestyle="--", linewidth=1.2,
                label="Prevalence")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("AUPRC")
axes[0].set_title("Validation AUPRC")
axes[0].legend(frameon=False, fontsize=9)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("BCE loss")
axes[1].set_title("Training loss")
fig.suptitle("Neural model training across five folds", y=1.02)
save(fig, "training")
