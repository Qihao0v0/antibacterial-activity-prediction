"""Download, validate, and split the Stokes 2020 E. coli dataset."""
import csv
import gzip
import hashlib
import tomllib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STOKES = DATA / "stokes2020"
BASE_URL = "https://huggingface.co/datasets/scbirlab/stokes-2020-ai/resolve/main/"
FILES = {
    "train": ("stokes20-eco0-train.csv.gz", "e7e192838f8a30c188b6dcf8a3fc5d54c4d2ca1816d7afc5fd03752eeb8a59fe"),
    "validation": ("stokes20-eco0-validation.csv.gz", "bab5b6562780dd75dfe02a740927d64c74682e39855a84feea96b207183bc9bc"),
    "test": ("stokes20-eco0-test.csv.gz", "fc098d25aa67aa1681b7c13e3a1ea918842ad9278d7389d39bc77ad47d410e7d"),
}
EXPECTED_ROWS = 2334
EXPECTED_ACTIVE = 120


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_smiles(smiles):
    RDLogger.DisableLog("rdApp.error")
    try:
        return Chem.MolFromSmiles(smiles.strip())
    finally:
        RDLogger.EnableLog("rdApp.error")


def _ensure_file(split):
    name, digest = FILES[split]
    path = STOKES / name
    if not path.is_file():
        STOKES.mkdir(parents=True, exist_ok=True)
        try:
            request = Request(BASE_URL + name, headers={"User-Agent": "antibacterial-activity-prediction/1.0"})
            with urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError(
                f"Missing {path}. Download {BASE_URL + name} and place it there."
            ) from exc
    if _sha256(path) != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def load_stokes():
    """Return validated molecules with binary activity labels and Murcko groups."""
    rows = []
    skipped = 0
    for split in ("train", "validation", "test"):
        path = _ensure_file(split)
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
            for record in csv.DictReader(handle):
                mol = _parse_smiles(record["SMILES_original"])
                if mol is None:
                    skipped += 1
                    continue
                label = 1 if record["Activity"] == "Active" else 0
                if (float(record["normalized_growth"]) < 0.2) != bool(label):
                    raise ValueError("Activity label disagrees with normalized growth")
                smiles = Chem.MolToSmiles(mol)
                scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold = (
                    Chem.MolToSmiles(scaffold_mol)
                    if scaffold_mol.GetNumAtoms()
                    else f"ACYCLIC:{smiles}"
                )
                rows.append({
                    "smiles": smiles,
                    "label": label,
                    "scaffold": scaffold,
                    "inchikey": record["inchikey"],
                    "name": record["Name"],
                })

    rows.sort(key=lambda row: (row["inchikey"], row["smiles"]))
    if skipped != 1:
        raise ValueError(f"Expected one invalid SMILES, got {skipped}")
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} valid records, got {len(rows)}")
    if len({row["smiles"] for row in rows}) != len(rows):
        raise ValueError("Duplicate canonical SMILES found")
    if sum(row["label"] for row in rows) != EXPECTED_ACTIVE:
        raise ValueError("Unexpected number of active compounds")
    return rows


def splits(rows, config):
    """Yield five outer test folds, each with a scaffold-disjoint validation split."""
    labels = np.asarray([row["label"] for row in rows])
    groups = np.asarray([row["scaffold"] for row in rows])
    outer = StratifiedGroupKFold(
        n_splits=config["folds"],
        shuffle=True,
        random_state=config["seed"],
    )
    for fold, (train_valid, test) in enumerate(
        outer.split(np.zeros(len(rows)), labels, groups), 1
    ):
        inner = StratifiedGroupKFold(
            n_splits=config["validation_folds"],
            shuffle=True,
            random_state=config["seed"] + fold,
        )
        train_local, valid_local = next(
            inner.split(
                np.zeros(len(train_valid)),
                labels[train_valid],
                groups[train_valid],
            )
        )
        train = train_valid[train_local]
        valid = train_valid[valid_local]

        for left, right in ((train, valid), (train, test), (valid, test)):
            if set(groups[left]) & set(groups[right]):
                raise ValueError("Scaffold overlap between splits")
        for name, ids in (("train", train), ("valid", valid), ("test", test)):
            if not labels[ids].any():
                raise ValueError(f"Fold {fold} has no positives in {name}")

        roles = np.full(len(rows), "train", dtype=object)
        roles[valid] = "valid"
        roles[test] = "test"
        yield fold, roles


def write_processed(rows):
    path = DATA / "stokes2020.csv"
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", "smiles", "label", "scaffold", "inchikey", "name"])
        for row_id, row in enumerate(rows):
            writer.writerow([
                row_id,
                row["smiles"],
                row["label"],
                row["scaffold"],
                row["inchikey"],
                row["name"],
            ])


def main():
    config = tomllib.loads((ROOT / "experiment.toml").read_text())
    rows = load_stokes()
    write_processed(rows)
    folds = list(splits(rows, config))
    test_counts = np.sum([roles == "test" for _, roles in folds], axis=0)
    if not np.all(test_counts == 1):
        raise ValueError("Every molecule must be tested exactly once")

    labels = np.asarray([row["label"] for row in rows])
    print(f"{len(rows)} molecules, {labels.sum()} active")
    with (DATA / "splits.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "row_id", "split"])
        for fold, roles in folds:
            counts = {
                role: (int(np.sum(roles == role)), int(labels[roles == role].sum()))
                for role in ("train", "valid", "test")
            }
            print(f"fold {fold}: " + ", ".join(
                f"{role}={n}/{active} active" for role, (n, active) in counts.items()
            ))
            writer.writerows((fold, i, role) for i, role in enumerate(roles))


if __name__ == "__main__":
    main()
