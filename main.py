import argparse
import csv
import json
import platform
from importlib.metadata import version
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from chemprop import featurizers as feat
from rdkit import Chem
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from data import ROOT, load_stokes, splits
from metrics import score
from models import MolecularClassifier

CFG = tomllib.loads((ROOT / "experiment.toml").read_text())
MODELS = ["rf", "mlp", *CFG["dmpnn"]]


def impute_descriptors(raw, train):
    """Fill non-finite descriptor values with training-fold medians."""
    train_values = raw[train]
    medians = np.empty(raw.shape[1], dtype=float)
    for column in range(raw.shape[1]):
        finite = train_values[:, column][np.isfinite(train_values[:, column])]
        medians[column] = np.median(finite) if finite.size else 0.0
    return np.where(np.isfinite(raw), raw, medians), medians


def train_neural(name, x, y, graphs, graph_shape, train, valid, test, device, smoke, prefix, seed, metadata):
    model = MolecularClassifier(name, graph_shape, CFG).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    features = torch.tensor(x, dtype=torch.float32, device=device)
    targets = torch.tensor(y, dtype=torch.float32, device=device)
    loss_function = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)

    def batches(ids):
        for start in range(0, len(ids), CFG["batch_size"]):
            ix = ids[start:start + CFG["batch_size"]]
            yield ix, model(features[ix], graphs, ix)

    @torch.no_grad()
    def probabilities(ids):
        model.eval()
        outputs = []
        for start in range(0, len(ids), CFG["batch_size"]):
            ix = ids[start:start + CFG["batch_size"]]
            outputs.append(torch.sigmoid(model(features[ix], graphs, ix)).cpu().numpy())
        return np.concatenate(outputs)

    best_auprc = -np.inf
    best_state = None
    history = []
    for epoch in range(1, 2 if smoke else CFG["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for ix, logits in batches(rng.permutation(train)):
            optimizer.zero_grad()
            loss = loss_function(logits, targets[ix])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
        valid_auprc = average_precision_score(y[valid], probabilities(valid))
        history.append((epoch, total_loss / len(train), valid_auprc))
        if valid_auprc > best_auprc:
            metadata["best_epoch"] = epoch
            best_auprc = valid_auprc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No checkpoint was saved")
    torch.save(dict(state_dict=best_state, **metadata), prefix.with_suffix(".pt"))
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location=device)["state_dict"])
    return probabilities(test), sum(p.numel() for p in model.parameters()), history


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    needs_cuda = args.device == "cuda" and any(name != "rf" for name in args.model)
    if needs_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; rerun with --device cpu")
    if needs_cuda:
        print(torch.cuda.get_device_name(0))

    out = ROOT / ("smoke" if args.smoke else "results")
    out.mkdir(exist_ok=True)
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if needs_cuda else "cpu",
        "packages": {p: version(p) for p in ("numpy", "rdkit", "chemprop", "scikit-learn", "descriptastorus")},
    }
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf8")
    rows = load_stokes()
    y = np.asarray([row["label"] for row in rows], dtype=np.int64)
    mols = [Chem.MolFromSmiles(row["smiles"]) for row in rows]
    if any(mol is None for mol in mols):
        raise ValueError("Invalid canonical SMILES")

    descriptor = feat.V1RDKit2DNormalizedFeaturizer()
    graph = feat.SimpleMoleculeMolGraphFeaturizer(atom_featurizer=feat.MultiHotAtomFeaturizer.v1())
    print("Computing descriptors...", flush=True)
    raw = np.asarray([descriptor(mol) for mol in mols], dtype=float)
    if raw.shape != (len(rows), 200):
        raise ValueError("Invalid RDKit descriptor shape")
    non_finite = int((~np.isfinite(raw)).sum())
    if non_finite:
        print(f"Imputing {non_finite} non-finite descriptor cells from training medians.", flush=True)
    graphs = [graph(mol) for mol in mols]

    for fold, roles in splits(rows, CFG):
        train, valid, test = [
            np.flatnonzero(roles == role) for role in ("train", "valid", "test")
        ]
        print(
            f"fold {fold}: train={len(train)}/{y[train].sum()} active, "
            f"valid={len(valid)}/{y[valid].sum()} active, "
            f"test={len(test)}/{y[test].sum()} active",
            flush=True,
        )
        descriptors, medians = impute_descriptors(raw, train)
        scaler = StandardScaler().fit(descriptors[train])
        scaled = scaler.transform(descriptors)

        for name in args.model:
            seed = CFG["seed"] + fold
            np.random.seed(seed)
            torch.manual_seed(seed)
            if needs_cuda:
                torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            prefix = out / f"{name}_{fold}"
            metadata = dict(model=name, fold=fold, seed=seed, config=CFG,
                            medians=medians.tolist(), mean=scaler.mean_.tolist(),
                            scale=scaler.scale_.tolist())
            if name == "rf":
                model = RandomForestClassifier(**CFG["rf"], random_state=seed)
                model.fit(descriptors[train], y[train])
                probability = model.predict_proba(descriptors[test])[:, 1]
                params = None
                history = []
            else:
                probability, params, history = train_neural(
                    name, scaled, y, graphs, graph.shape, train, valid, test,
                    args.device, args.smoke, prefix, seed, metadata,
                )
                write_csv(f"{prefix}_curve.csv", "epoch train_loss valid_auprc", history)
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**20 if needs_cuda and name != "rf" else 0
            values = score(y[test], probability, CFG["top_fraction"])
            print(name, fold, {key: round(value, 4) for key, value in values.items()}, flush=True)
            write_csv(
                f"{prefix}_metrics.csv",
                "auprc auroc f1 precision_at10 recall_at10 params seconds peak_mib best_epoch",
                [[
                    values["auprc"], values["auroc"], values["f1"],
                    values["precision_at10"], values["recall_at10"],
                    params, seconds, peak, metadata.get("best_epoch"),
                ]],
            )
            write_csv(
                f"{prefix}_pred.csv",
                "row_id label probability",
                zip(test, y[test], probability),
            )
        if args.smoke:
            break


if __name__ == "__main__":
    main()
