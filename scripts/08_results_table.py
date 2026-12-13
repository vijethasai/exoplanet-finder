"""Step 8: turn outputs/results.csv (one row per run) into the README's Results table
and a resume line. Re-runs of the same model, seed and settings count once (latest wins).
Numbers are mean ± std over seeds."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from exofinder.config import ROOT
from exofinder.results import RESULTS_CSV

ap = argparse.ArgumentParser()
ap.add_argument("--no-readme", action="store_true", help="print only, don't edit README.md")
args = ap.parse_args()

if not RESULTS_CSV.exists():
    sys.exit("no runs yet: run scripts/04_baseline.py and scripts/06_evaluate.py first")

runs = pd.read_csv(RESULTS_CSV)
runs = runs.drop_duplicates(subset=["model", "seed", "params"], keep="last")
METRICS = ["auc", "avg_precision", "precision", "recall", "f1"]


def fmt(s):
    return f"{s.mean():.3f}" if len(s) == 1 else f"{s.mean():.3f} ± {s.std():.3f}"


order = {"baseline": 0}
table = []
for model, g in sorted(runs.groupby("model"), key=lambda kv: order.get(kv[0].split()[0], 1)):
    table.append({"model": model, "seeds": g.seed.nunique(), **{m: fmt(g[m]) for m in METRICS}})
table = pd.DataFrame(table)

n_test, n_pl = int(runs.n_test.iloc[-1]), int(runs.n_test_planets.iloc[-1])
header = "| model | seeds | AUC | avg precision | precision | recall | F1 |\n|---|---|---|---|---|---|---|\n"
body = "".join(f"| {r.model} | {r.seeds} | {r.auc} | {r.avg_precision} | {r.precision} | "
               f"{r.recall} | {r.f1} |\n" for r in table.itertuples())
note = (f"\nTest set: {n_test:,} TCEs ({n_pl} planets) on stars never seen in training. "
        f"Planet class, mean ± std over seeds. Accuracy is not reported: predicting "
        f"\"not planet\" for everything would already score {1 - n_pl / n_test:.0%}.\n")
md = header + body + note
print(md)

cnn = runs[runs.model.str.startswith("CNN")]
base = runs[runs.model.str.startswith("baseline")]
if len(cnn) and len(base):
    print("Resume line:\n"
          f"  Built a two-branch 1D CNN in PyTorch that classifies NASA Kepler transit signals, "
          f"reaching {cnn.auc.mean():.2f} AUC and {cnn.recall.mean():.0%} recall at "
          f"{cnn.precision.mean():.0%} precision on held-out stars, vs {base.auc.mean():.2f} AUC "
          f"for a gradient-boosting baseline on period, duration and depth.")

if not args.no_readme:
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = re.sub(r"(<!-- RESULTS:START -->\n).*?(<!-- RESULTS:END -->)",
                 lambda m: m.group(1) + md + m.group(2), text, flags=re.S)
    if new != text:
        readme.write_text(new)
        print(f"\nupdated the Results section of {readme.name}")
