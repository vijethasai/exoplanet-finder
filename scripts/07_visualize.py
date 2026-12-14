"""Step 7: a real planet next to an eclipsing binary, and the model run on all eight
planets of Kepler-90.

DR24 has a TCE only for Kepler-90h, so planets b-h are folded on their ephemerides from
the Exoplanet Archive's cumulative KOI table (downloaded once to data/kepler90_kois.csv).
Kepler-90i was found by Shallue & Vanderburg (2018) with its own search, so it is not a
KOI: it uses the AstroNet README's ephemeris (period 14.44912 d, t0 = 2.2 BKJD,
duration 0.11267 d). Planets g and h have strong transit-timing variations, so folding
on a fixed period smears their transits a little."""
import sys
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exofinder.config import DATA, MODEL_PT, OUTPUTS, TCE_CSV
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
# pick clear, high signal-to-noise examples that the model gets right
snr = "tce_model_snr" if "tce_model_snr" in t else "p"
fits = t.tce_duration / 24 * 8 < t.tce_period             # local view fits inside one orbit
pl = t[(t.planet == 1) & (t.p > 0.9) & fits]
planet = (pl if len(pl) else t[t.planet == 1]).sort_values(snr, ascending=False).iloc[0]
eb = t[(t.av_training_set == "AFP") & (t.p < 0.1) & fits & t.tce_period.between(1, 50)]
eb = (eb if len(eb) else t[t.av_training_set == "AFP"]).sort_values(snr, ascending=False).iloc[0]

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

# 2) Kepler-90: all eight planets
KIC = 11442793
K90I = {"name": "Kepler-90 i", "tce_period": 14.44912, "tce_time0bk": 2.2,
        "tce_duration": 0.11267 * 24}


def kepler90_planets():
    """b-h from the cumulative KOI table (cached), plus Kepler-90i. Falls back to the
    DR24 TCE table if the archive can't be reached."""
    koi_csv = DATA / "kepler90_kois.csv"
    try:
        if not koi_csv.exists():
            q = ("select kepoi_name,kepler_name,koi_period,koi_time0bk,koi_duration "
                 f"from cumulative where kepid={KIC}")
            url = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
                   + urlencode({"query": q, "format": "csv"}))
            pd.read_csv(url).to_csv(koi_csv, index=False)
        k = pd.read_csv(koi_csv)
        k = k[(k.koi_period - K90I["tce_period"]).abs() > 0.1]       # avoid listing 90i twice
        planets = pd.DataFrame({"name": k.kepler_name.fillna(k.kepoi_name).values,
                                "tce_period": k.koi_period.values,
                                "tce_time0bk": k.koi_time0bk.values,
                                "tce_duration": k.koi_duration.values})   # hours
    except Exception as e:
        print(f"couldn't get the KOI table ({type(e).__name__}); using DR24 TCEs only")
        t = pd.read_csv(TCE_CSV, comment="#")
        t = t[t.kepid == KIC]
        planets = pd.DataFrame({"name": "TCE " + t.tce_plnt_num.astype(str),
                                "tce_period": t.tce_period, "tce_time0bk": t.tce_time0bk,
                                "tce_duration": t.tce_duration})
    return pd.concat([planets, pd.DataFrame([K90I])], ignore_index=True).sort_values("tce_period")


if not cache_path(KIC).exists():
    print("downloading Kepler-90 ...")
    download_star(KIC)
cands = kepler90_planets().reset_index(drop=True)
tt, ff = flatten_star(load_star(KIC), cands)            # masks every planet's transits
views = [make_views(tt, ff, r.tce_period, r.tce_time0bk, r.tce_duration) for _, r in cands.iterrows()]
cands["p_planet"] = predict(model, np.stack([v[0] for v in views]), np.stack([v[1] for v in views]))
print("\nKepler-90 (KIC 11442793):")
print(cands[["name", "tce_period", "tce_duration", "p_planet"]].round(3).to_string(index=False))

cols = min(4, len(cands))
rows = int(np.ceil(len(cands) / cols))
fig, ax = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
for a in ax.flat[len(cands):]:
    a.axis("off")
for a, (_, r), v in zip(ax.flat, cands.iterrows(), views):
    a.plot(np.linspace(-4, 4, len(v[1])), v[1], ".-", ms=2, lw=0.5,
           color="#16a34a" if r["name"].endswith(" i") else "#374151")
    a.set_title(f"{r['name']}\nP = {r.tce_period:.2f} d   p(planet) = {r.p_planet:.2f}", fontsize=8)
    style(a)
fig.suptitle("Kepler-90: local view of each planet and the model's probability "
             "(green = Kepler-90i)", fontsize=10)
fig.tight_layout()
fig.savefig(OUTPUTS / "kepler90.png", dpi=150)
print(f"\nplots saved to {OUTPUTS}")
