"""Seeds, metrics and the results table that every run appends to.

Every run of 04_baseline.py and 06_evaluate.py adds one row to outputs/results.csv.
08_results_table.py turns that file into the Results section of the README.
"""
import json
import os
import random
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from .config import OUTPUTS, ROOT

RESULTS_CSV = OUTPUTS / "results.csv"


def set_seed(seed):
    """Fix every random number generator the pipeline uses."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def planet_metrics(y, p, threshold):
    """Metrics for the planet class. Accuracy is deliberately left out: most TCEs are
    not planets, so a model that never says 'planet' already looks accurate."""
    y, pred = np.asarray(y), np.asarray(p) >= threshold
    return {"auc": roc_auc_score(y, p),
            "avg_precision": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "threshold": threshold}


def majority_class_note(y):
    """What 'always predict not planet' scores, to show why accuracy misleads."""
    acc = 1 - np.mean(y)
    return (f"Predicting 'not planet' for every TCE would score {acc:.1%} accuracy "
            f"while finding 0 of {int(np.sum(y))} planets (recall 0). That's why we report AUC, "
            f"average precision, precision and recall instead.")


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def log_run(model, metrics, seed, params=None, n_test=None, n_test_planets=None):
    """Append one run to outputs/results.csv."""
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
           "model": model, "seed": seed,
           **{k: round(float(v), 4) for k, v in metrics.items()},
           "n_test": n_test, "n_test_planets": n_test_planets,
           "params": json.dumps(params or {}, sort_keys=True),
           "git_commit": _git_commit()}
    df = pd.DataFrame([row])
    df.to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)
    print(f"logged {model} run (seed {seed}) -> {RESULTS_CSV}")
