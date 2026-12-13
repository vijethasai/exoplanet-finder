"""Step 4: baseline that only knows period, duration and depth (not the dip's shape).
The CNN has to beat this. Each run is logged to outputs/results.csv."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from exofinder.config import OUTPUTS, SEED
from exofinder.dataset import load_dataset
from exofinder.results import log_run, majority_class_note, planet_metrics, set_seed

FEATS = ["tce_period", "tce_duration", "depth"]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=SEED)
args = ap.parse_args()
set_seed(args.seed)

df, _, _ = load_dataset()
train = df[df.split.isin(["train", "val"])]          # no early stopping here, so use val too
test = df[df.split == "test"]

base = HistGradientBoostingClassifier(random_state=args.seed).fit(train[FEATS], train.planet)
p = base.predict_proba(test[FEATS])[:, 1]
m = planet_metrics(test.planet, p, threshold=0.5)

print(f"train {len(train):,} TCEs, test {len(test):,} TCEs ({test.planet.sum()} planets)")
print(majority_class_note(test.planet))
print("baseline: " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))

pd.DataFrame({"tce_id": test.tce_id, "planet": test.planet, "p_baseline": p}).to_csv(
    OUTPUTS / "baseline_test_preds.csv", index=False)
log_run("baseline (period, duration, depth)", m, args.seed, params={"features": FEATS},
        n_test=len(test), n_test_planets=int(test.planet.sum()))
