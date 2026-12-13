"""Step 6: AUC, precision and recall on the held-out test stars, CNN vs baseline,
plus a gallery of the CNN's worst false positives."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from exofinder.config import MODEL_PT, OUTPUTS
from exofinder.dataset import load_dataset
from exofinder.model import load_model, predict
from exofinder.results import log_run, majority_class_note, planet_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--threshold", type=float, default=None,
                help="default: the threshold that maximises F1 on the validation stars")
args = ap.parse_args()

df, G, L = load_dataset()
model = load_model(MODEL_PT)
if args.threshold is None:                            # tune on val, never on test
    va = (df.split == "val").values
    pr, rc, th = precision_recall_curve(df.planet.values[va], predict(model, G[va], L[va]))
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    args.threshold = float(th[np.argmax(f1)])
print(f"decision threshold: {args.threshold:.3f}")
te = (df.split == "test").values
test = df[te].copy()
test["p_cnn"] = predict(model, G[te], L[te])
base_csv = OUTPUTS / "baseline_test_preds.csv"
if base_csv.exists():
    test = test.merge(pd.read_csv(base_csv)[["tce_id", "p_baseline"]], on="tce_id", how="left")
test.drop(columns=["row"]).to_csv(OUTPUTS / "test_predictions.csv", index=False)

y = test.planet.values
rows = {}
for name in ["p_cnn", "p_baseline"]:
    if name not in test or test[name].isna().any():
        continue
    thr = args.threshold if name == "p_cnn" else 0.5  # baseline: gradient boosting's own 0.5
    rows[name[2:]] = planet_metrics(y, test[name].values, thr)
metrics = pd.DataFrame(rows).T.round(3)
print(f"test set: {len(test):,} TCEs on {test.kepid.nunique():,} stars never seen in training, "
      f"{y.sum()} planets\n")
print(metrics.to_string())
print("\n" + majority_class_note(y))
metrics.to_csv(OUTPUTS / "metrics.csv")

run_json = MODEL_PT.with_suffix(".json")
run = json.loads(run_json.read_text()) if run_json.exists() else {}
log_run("CNN (global + local view)", rows["cnn"], run.pop("seed", None), params=run,
        n_test=len(test), n_test_planets=int(y.sum()))

# precision-recall and ROC curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for name, color in [("p_cnn", "#2563eb"), ("p_baseline", "#9ca3af")]:
    if name in test and not test[name].isna().any():
        pr, rc, _ = precision_recall_curve(y, test[name])
        fpr, tpr, _ = roc_curve(y, test[name])
        ax[0].plot(rc, pr, color=color, label=f"{name[2:]} (AP {average_precision_score(y, test[name]):.3f})")
        ax[1].plot(fpr, tpr, color=color, label=f"{name[2:]} (AUC {roc_auc_score(y, test[name]):.3f})")
ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall, planet class")
ax[1].plot([0, 1], [0, 1], ":", color="#d1d5db")
ax[1].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
for a in ax:
    a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUTS / "pr_roc_curves.png", dpi=150)

# the CNN's most confident mistakes: non-planets it scored highest
fp = test[(test.planet == 0)].sort_values("p_cnn", ascending=False).head(8)
gi = np.flatnonzero(te)
fig, ax = plt.subplots(len(fp), 2, figsize=(12, 1.8 * len(fp)), squeeze=False)
for k, (_, r) in enumerate(fp.iterrows()):
    j = gi[test.index.get_loc(r.name)]
    ax[k, 0].plot(G[j], ".", ms=1, color="#374151")
    ax[k, 1].plot(L[j], ".-", ms=2, lw=0.5, color="#dc2626")
    ax[k, 0].set_ylabel(f"KIC {r.kepid}\n{r.av_training_set}  p={r.p_cnn:.2f}", fontsize=8)
ax[0, 0].set_title("global view (look for a secondary eclipse at the edges)")
ax[0, 1].set_title("local view (V shape = eclipsing binary?)")
fig.tight_layout()
fig.savefig(OUTPUTS / "false_positives.png", dpi=120)
print(f"\nplots saved to {OUTPUTS}")
