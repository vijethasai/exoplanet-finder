"""Step 1: keep labelled TCEs and split them by star into train / val / test (80 / 10 / 10)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from exofinder.config import LABELS, LABELS_CSV, SEED, TCE_CSV

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=str(TCE_CSV), help="TCE table exported from the Exoplanet Archive")
ap.add_argument("--test-frac", type=float, default=0.1)
ap.add_argument("--val-frac", type=float, default=0.1)
args = ap.parse_args()

tce = pd.read_csv(args.csv, comment="#")
if "av_training_set" not in tce.columns:
    sys.exit(
        "ERROR: this CSV has no 'av_training_set' column, so it has no labels.\n"
        "Re-export the DR24 TCE table with that column included (see README, Step 1), "
        "or download it with:\n"
        "  curl -o data/q1_q17_dr24_tce.csv \"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
        "query=select+*+from+q1_q17_dr24_tce&format=csv\"")

print(f"{len(tce):,} TCEs in table")
print(tce.av_training_set.value_counts(dropna=False).to_string())

tce = tce[tce.av_training_set.isin(LABELS)].copy()      # drops UNK and empty labels
tce["planet"] = (tce.av_training_set == "PC").astype(int)
tce["tce_id"] = tce.kepid.astype(str) + "_" + tce.tce_plnt_num.astype(str)
# Never use av_pred_class or av_pp_*: they are another model's predictions (label leakage).
tce = tce.drop(columns=[c for c in tce.columns if c.startswith("av_pp") or c == "av_pred_class"])

# Split by star: TCEs on the same star share a light curve and its noise.
gss = GroupShuffleSplit(n_splits=1, test_size=args.test_frac, random_state=SEED)
rest_idx, test_idx = next(gss.split(tce, groups=tce.kepid))
rest = tce.iloc[rest_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=args.val_frac / (1 - args.test_frac), random_state=SEED)
tr_idx, va_idx = next(gss2.split(rest, groups=rest.kepid))

tce["split"] = "train"
tce.loc[rest.index[va_idx], "split"] = "val"
tce.loc[tce.index[test_idx], "split"] = "test"

tce.loc[tce.kepid == 11442793, "split"] = "test"   # hold out Kepler-90 (showcase star)
assert not set(tce[tce.split == "test"].kepid) & set(tce[tce.split != "test"].kepid)
tce.to_csv(LABELS_CSV, index=False)

print(f"\n{len(tce):,} labelled TCEs on {tce.kepid.nunique():,} stars -> {LABELS_CSV}")
print(tce.groupby("split").agg(tces=("tce_id", "size"), stars=("kepid", "nunique"),
                               planets=("planet", "sum")).to_string())
