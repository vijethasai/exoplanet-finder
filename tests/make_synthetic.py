"""Build a small fake dataset (TCE table + cached light curves) to test the whole
pipeline without downloading anything. Usage:
    EXOFINDER_DATA=/tmp/exo/data EXOFINDER_OUTPUTS=/tmp/exo/out python tests/make_synthetic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from exofinder.config import LC_DIR, TCE_CSV
from exofinder.lightcurves import cache_path

rng = np.random.default_rng(0)
t = np.arange(131.5, 1591.0, 29.4 / 60 / 24)
t = t[rng.random(len(t)) > 0.05]                      # random gaps


def transit(t, period, t0, dur, depth, shape):
    ph = np.abs((t - t0 + period / 2) % period - period / 2) / (dur / 2)
    if shape == "u":                                   # flat-bottomed planet transit
        return np.where(ph < 1, -depth * np.sqrt(np.clip(1 - ph ** 4, 0, 1)), 0)
    return np.where(ph < 1, -depth * (1 - ph), 0)      # V-shaped eclipse


rows = []
n_stars = int(sys.argv[1]) if len(sys.argv) > 1 else 300
kepids = list(rng.choice(np.arange(1_000_000, 13_000_000), n_stars, replace=False)) + [11442793]
for kepid in kepids:
    f = 1 + 0.002 * np.sin(2 * np.pi * t / rng.uniform(5, 30)) + rng.normal(0, 3e-4, len(t))
    for n in range(1, rng.integers(1, 3) + 1):
        label = rng.choice(["PC", "AFP", "NTP"], p=[0.25, 0.55, 0.20])
        P, t0 = rng.uniform(1, 60), rng.uniform(132, 160)
        dur_d = rng.uniform(1.5, 8) / 24
        depth = rng.uniform(3e-4, 5e-3)
        if label == "PC":
            f += transit(t, P, t0, dur_d, depth, "u")
        elif label == "AFP":
            f += transit(t, P, t0, dur_d, depth, "v")
            f += transit(t, P, t0 + P / 2, dur_d, depth * rng.uniform(0.2, 0.6), "v")
        else:                                          # noise: a few random single glitches
            for g in rng.choice(t, 3):
                f -= depth * np.exp(-((t - g) / dur_d) ** 2)
        rows.append(dict(kepid=kepid, tce_plnt_num=n, tce_period=P, tce_time0bk=t0,
                         tce_duration=dur_d * 24, tce_depth=depth * 1e6, av_training_set=label))
    np.savez_compressed(cache_path(kepid), time=t, flux=f.astype(np.float32))

pd.DataFrame(rows).to_csv(TCE_CSV, index=False)
print(f"wrote {len(rows)} fake TCEs on {len(kepids)} stars to {TCE_CSV.parent}")
