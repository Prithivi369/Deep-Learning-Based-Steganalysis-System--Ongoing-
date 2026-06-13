#!/usr/bin/env python3
"""
scripts/run_experiments.py

Runs all 7 planned experiments sequentially using EfficientNet only.

Experiments
-----------
  E1  Binary: Clean vs DCT       (same-distribution)
  E2  Binary: Clean vs FFT       (same-distribution)
  E3  Binary: Clean vs LSB       (same-distribution)
  E4  Binary: Clean vs PVD       (same-distribution)
  E5  Multi-class: Clean + all methods
  E6  Cross-tool: train Kaggle LSB,  test Custom LSB  (Landscape)
  E7  Cross-tool: train Kaggle PVD,  test Custom PVD  (Landscape)

E6 and E7 are skipped gracefully if Phase 1.3 custom stego has not been generated.

Usage
-----
  # Run all experiments:
  python3 scripts/run_experiments.py

  # Validate E1 only with a small subset (fast pipeline check):
  python3 scripts/run_experiments.py --validate-e1

  # Run a single experiment by ID:
  python3 scripts/run_experiments.py --only E3
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Make model/ importable from scripts/
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
sys.path.insert(0, str(MODEL_DIR))

import torch
from config import TrainingConfig, DatasetTypes
from dataset import get_datasets, Data
from model import ModelTypes, get_model
from main import train_model
from test import save_results

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA      = REPO_ROOT / "data"
RESULTS   = REPO_ROOT / "results"
CHECKPTS  = REPO_ROOT / "checkpoints"

# ── Experiment definitions ────────────────────────────────────────────────────

BASE_CONFIG = dict(
    model_type       = ModelTypes.EfficientNet,
    transfer_learning= True,
    extract_lsb      = False,
    epochs           = 10,
    learning_rate    = 1e-3,
    batch_size       = 32,
    step_size        = 30,
    gamma            = 0.1,
    down_sample_size_train = None,
    down_sample_size_test  = None,
)

EXPERIMENTS = {
    "E1": dict(dataset_types=("CLEAN", "DCT")),
    "E2": dict(dataset_types=("CLEAN", "FFT")),
    "E3": dict(dataset_types=("CLEAN", "LSB")),
    "E4": dict(dataset_types=("CLEAN", "PVD")),
    "E5": dict(dataset_types=("CLEAN", "DCT", "FFT", "LSB", "PVD", "SSB4", "SSBN")),
    "E6": dict(dataset_types=("CLEAN", "LSB"), cross_tool="LSB"),
    "E7": dict(dataset_types=("CLEAN", "PVD"), cross_tool="PVD"),
}

VALIDATE_CONFIG = dict(
    epochs                 = 2,
    batch_size             = 32,
    down_sample_size_train = 200,
    down_sample_size_test  = 100,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def custom_test_loader(method: str, batch_size: int, device: str):
    """
    Build a test DataLoader for cross-tool experiments (E6, E7).
    Loads from data/test/Custom{method}Test/ which is created in Phase 1.3.
    Returns None if the directory does not exist yet.
    """
    from torch.utils.data import DataLoader
    from config import enum_names_to_values
    from custom_dataset import CustomData

    test_dir = DATA / "test" / f"Custom{method}Test"
    clean_dir = DATA / "test" / "cleanTest"

    if not test_dir.exists():
        return None, None

    dataset = CustomData(
        extract_lsb=False,
        clean_path=str(clean_dir),
        stego_path=str(test_dir),
        mode="test",
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader, dataset.class_labels


def run_experiment(exp_id: str, exp_cfg: dict, overrides: dict) -> dict:
    """
    Train and evaluate one experiment. Returns a result dict for summary.json.
    """
    print(f"\n{'='*64}")
    print(f"  {exp_id}: {exp_cfg['dataset_types']}")
    print(f"{'='*64}\n")

    is_cross_tool = "cross_tool" in exp_cfg
    method = exp_cfg.get("cross_tool", "")

    # For cross-tool: check that custom test data exists
    if is_cross_tool:
        custom_dir = DATA / "test" / f"Custom{method}Test"
        if not custom_dir.exists():
            print(f"  SKIP {exp_id}: {custom_dir} not found. Run Phase 1.3 first.\n")
            return {"experiment": exp_id, "status": "skipped",
                    "reason": "custom stego not generated"}

    cfg_kwargs = {**BASE_CONFIG, **overrides}
    cfg_kwargs["dataset_types"] = exp_cfg["dataset_types"]
    cfg_kwargs["device"] = get_device()

    config = TrainingConfig(**cfg_kwargs)

    train_dataset, test_dataset = get_datasets(config)

    test_statistics, class_labels = train_model(
        config, train_dataset, test_dataset,
        experiment_id=exp_id,
    )

    accuracy   = test_statistics[0]
    f1_per_cls = test_statistics[1]
    y_true     = test_statistics[2]
    y_pred     = test_statistics[3]

    # For cross-tool: override test set with custom stego, evaluate once
    if is_cross_tool:
        print(f"\n  Running cross-tool evaluation on Custom{method}Test …")
        from torch.utils.data import DataLoader

        # Reload best checkpoint for cross-tool test
        ckpt = CHECKPTS / f"{exp_id}_best.pt"
        if ckpt.exists():
            num_classes = len(config.dataset_types)
            best_model = get_model(config.model_type, num_classes).to(config.device)
            best_model.load_state_dict(torch.load(ckpt, map_location=config.device))
            from test import test_one_epoch
            cross_loader, cross_labels = custom_test_loader(method, config.batch_size, config.device)
            if cross_loader:
                cross_stats = test_one_epoch(best_model, cross_loader, config.device, cross_labels)
                accuracy   = cross_stats[0]
                f1_per_cls = cross_stats[1]
                y_true     = cross_stats[2]
                y_pred     = cross_stats[3]
                class_labels = cross_labels

    # Save confusion matrix + CSV
    save_results(
        experiment_id=exp_id,
        y_true=y_true,
        y_pred=y_pred,
        class_labels=class_labels,
        results_dir=str(RESULTS),
    )

    result = {
        "experiment"   : exp_id,
        "status"       : "complete",
        "dataset_types": list(exp_cfg["dataset_types"]),
        "accuracy"     : float(accuracy),
        "f1_per_class" : {cls: round(float(f), 4)
                          for cls, f in zip(class_labels, f1_per_cls)},
        "macro_f1"     : round(float(np.mean(f1_per_cls)), 4),
        "cross_tool"   : is_cross_tool,
    }
    print(f"\n  {exp_id} done — acc={accuracy:.2f}%  macro_F1={result['macro_f1']:.4f}")
    return result


def write_summary(results: list) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "summary.json"
    # Merge with existing results so --only runs accumulate rather than overwrite
    existing = []
    if path.exists():
        try:
            with open(path) as f:
                existing = json.load(f)
        except (json.JSONDecodeError, ValueError):
            existing = []
    existing_ids = {r["experiment"] for r in existing}
    merged = [r for r in existing if r["experiment"] not in {r2["experiment"] for r2 in results}]
    merged.extend(results)
    merged.sort(key=lambda r: r["experiment"])
    with open(path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\n  Summary written → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validate-e1", action="store_true",
                        help="Run E1 with a small 200-image subset to validate the pipeline")
    parser.add_argument("--only", metavar="ID",
                        help="Run a single experiment by ID (e.g. E3)")
    args = parser.parse_args()

    import numpy as np  # local import so it's available in run_experiment closure

    overrides = {}
    if args.validate_e1:
        overrides = VALIDATE_CONFIG
        to_run = ["E1"]
        print("\n  MODE: pipeline validation (E1, 200 images/class, 2 epochs)\n")
    elif args.only:
        eid = args.only.upper()
        if eid not in EXPERIMENTS:
            print(f"Unknown experiment ID: {eid}. Choose from {list(EXPERIMENTS)}")
            sys.exit(1)
        to_run = [eid]
    else:
        to_run = list(EXPERIMENTS.keys())

    all_results = []
    for exp_id in to_run:
        result = run_experiment(exp_id, EXPERIMENTS[exp_id], overrides)
        all_results.append(result)

    write_summary(all_results)
    print("\nAll done.\n")


if __name__ == "__main__":
    import numpy as np
    main()
