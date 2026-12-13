"""Step 7: a real planet next to an eclipsing binary, and the model run on Kepler-90.

Kepler-90i was found by Shallue & Vanderburg (2018) with its own search, so it is not a
DR24 TCE. We fold Kepler-90 on its published ephemeris (period 14.44912 d,
t0 = 2.2 BKJD, duration 0.11267 d = 2.704 h, from the AstroNet README) next to the
system's TCEs from the table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exofinder.config import MODEL_PT, OUTPUTS, TCE_CSV
from exofinder.dataset import load_dataset
from exofinder.lightcurves import cache_path, download_star, load_star
from exofinder.model import load_model, predict
from exofinder.views import flatten_star, make_views

model = load_model(MODEL_PT)


def style(a):
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=7)


# 1) a confidently-correct planet next to a likely eclipsing binary, from the test stars
df, G, L = load_dataset()
te = np.flatnonzero((df.split == "test").values)
p = predict(model, G[te], L[te])
t = df.iloc[te].assign(p=p, j=te)
planet = t[t.planet == 1].sort_values("p", ascending=False).iloc[0]
afp = t[t.av_training_set == "AFP"]
eb = afp.loc[(afp.tce_period > 1)].sort_values("p").iloc[0] if (afp.tce_period > 1).any() else afp.iloc[0]

fig, ax = plt.subplots(2, 2, figsize=(12, 5.5))
for col, (r, name, c) in enumerate([(planet, "Planet candidate", "#2563eb"),
                                     (eb, "Eclipsing binary (AFP)", "#dc2626")]):
    ax[0, col].plot(np.linspace(-0.5, 0.5, len(G[r.j])), G[r.j], ".", ms=1.5, color=c)
    ax[0, col].set_title(f"{name}: KIC {r.kepid}, P = {r.tce_period:.2f} d\n"
                         f"model P(planet) = {r.p:.3f}", fontsize=10)
    ax[0, col].set_xlabel("phase (orbits)", fontsize=8)
    ax[1, col].plot(np.linspace(-4, 4, len(L[r.j])), L[r.j], ".-", ms=3, lw=0.6, color=c)
    ax[1, col].set_xlabel("time from transit (durations)", fontsize=8)
for a in ax.flat:
    style(a)
ax[0, 0].set_ylabel("global view", fontsize=8)
ax[1, 0].set_ylabel("local view", fontsize=8)
fig.tight_layout()
fig.savefig(OUTPUTS / "planet_vs_binary.png", dpi=150)
print(f"planet KIC {planet.kepid}: p={planet.p:.3f}   binary KIC {eb.kepid}: p={eb.p:.3f}")

# 2) Kepler-90
KIC = 11442793
if not cache_path(KIC).exists():
    print("downloading Kepler-90 ...")
    download_star(KIC)
lc = load_star(KIC)
tce = pd.read_csv(TCE_CSV, comment="#")
sys_tces = tce[tce.kepid == KIC][["tce_plnt_num", "tce_period", "tce_time0bk", "tce_duration"]].copy()
sys_tces["name"] = ["TCE " + str(n) for n in sys_tces.tce_plnt_num]
k90i = pd.DataFrame([{"tce_plnt_num": 0, "tce_period": 14.44912, "tce_time0bk": 2.2,
                      "tce_duration": 0.11267 * 24, "name": "Kepler-90i"}])
cands = pd.concat([sys_tces, k90i], ignore_index=True).sort_values("tce_period")

tt, ff = flatten_star(lc, cands)
views = [make_views(tt, ff, r.tce_period, r.tce_time0bk, r.tce_duration) for _, r in cands.iterrows()]
cands["p_planet"] = predict(model, np.stack([v[0] for v in views]), np.stack([v[1] for v in views]))
print("\nKepler-90 (KIC 11442793):")
print(cands[["name", "tce_period", "tce_duration", "p_planet"]].round(3).to_string(index=False))

fig, ax = plt.subplots(1, len(cands), figsize=(2.3 * len(cands), 2.6), squeeze=False)
for a, (_, r), v in zip(ax[0], cands.iterrows(), views):
    a.plot(np.linspace(-4, 4, len(v[1])), v[1], ".-", ms=2, lw=0.5,
           color="#16a34a" if r["name"] == "Kepler-90i" else "#374151")
    a.set_title(f"{r['name']}\nP={r.tce_period:.2f} d  p={r.p_planet:.2f}", fontsize=8)
    style(a)
fig.suptitle("Kepler-90: local views and model probability", fontsize=10)
fig.tight_layout()
fig.savefig(OUTPUTS / "kepler90.png", dpi=150)
print(f"\nplots saved to {OUTPUTS}")
