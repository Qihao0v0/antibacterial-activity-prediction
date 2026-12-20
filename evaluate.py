"""Verify fold predictions and summarize fold and out-of-fold classification scores."""
import csv
import tomllib

import numpy as np

from data import ROOT, load_stokes, splits
from metrics import METRIC_NAMES, score

RESULTS = ROOT / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def main():
    config = tomllib.loads((ROOT / "experiment.toml").read_text())
    rows = load_stokes()
    y = np.asarray([row["label"] for row in rows], dtype=int)
    folds = list(splits(rows, config))
    summary = []

    for name in ["rf", "mlp", *config["dmpnn"]]:
        oof = np.full(len(rows), np.nan)
        fold_scores = []
        seconds = peak = 0.0
        for fold, roles in folds:
            prefix = f"{name}_{fold}"
            predictions = read(f"{prefix}_pred.csv")
            ids = np.asarray([int(row["row_id"]) for row in predictions])
            np.testing.assert_array_equal(ids, np.flatnonzero(roles == "test"))
            np.testing.assert_array_equal(
                y[ids], [int(row["label"]) for row in predictions]
            )
            probability = np.asarray([float(row["probability"]) for row in predictions])
            if not np.isfinite(probability).all():
                raise ValueError(f"Non-finite prediction in {prefix}")
            oof[ids] = probability

            record, = read(f"{prefix}_metrics.csv")
            values = score(y[ids], probability, config["top_fraction"])
            np.testing.assert_allclose(
                [values[key] for key in METRIC_NAMES],
                [float(record[key]) for key in METRIC_NAMES],
                rtol=1e-10,
                atol=1e-12,
            )
            fold_scores.append([values[key] for key in METRIC_NAMES])
            seconds += float(record["seconds"])
            peak = max(peak, float(record["peak_mib"]))
            if name != "rf":
                curve = read(f"{prefix}_curve.csv")
                if len(curve) != config["epochs"]:
                    raise ValueError(f"Incomplete training: {prefix}")
                np.asarray_chkfinite(
                    [[row["train_loss"], row["valid_auprc"]] for row in curve],
                    float,
                )

        if not np.isfinite(oof).all():
            raise ValueError(f"Missing out-of-fold predictions for {name}")
        result = {
            "model": name,
            "params": record["params"],
            "seconds": seconds,
            "peak_mib": peak,
        }
        oof_scores = score(y, oof, config["top_fraction"])
        for key in METRIC_NAMES:
            values = [row[METRIC_NAMES.index(key)] for row in fold_scores]
            result[f"{key}_mean"] = float(np.mean(values))
            result[f"{key}_sd"] = float(np.std(values, ddof=1))
            result[f"{key}_oof"] = oof_scores[key]
        summary.append(result)
        print(
            name,
            f"AUPRC={result['auprc_mean']:.4f}±{result['auprc_sd']:.4f}",
            f"AUROC={result['auroc_mean']:.4f}±{result['auroc_sd']:.4f}",
            flush=True,
        )

    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
