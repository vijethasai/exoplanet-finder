"""Step 3: flatten each cached star once, then fold every TCE on it into a
global view (2001 bins) and a local view (201 bins). Saves data/views.npz."""
import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from exofinder.config import LABELS_CSV, VIEWS_NPZ
from exofinder.lightcurves import cache_path, load_star
from exofinder.views import flatten_star, make_views


def process_star(args):
    kepid, rows = args
    warnings.filterwarnings("ignore")
    try:
        t, f = flatten_star(load_star(kepid), rows)
        return [(r.tce_id, *make_views(t, f, r.tce_period, r.tce_time0bk, r.tce_duration))
                for _, r in rows.iterrows()]
    except Exception as e:
        print(f"skip KIC {kepid}: {type(e).__name__}: {e}", file=sys.stderr)
        return []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    labels = pd.read_csv(LABELS_CSV)
    have = labels[[cache_path(k).exists() for k in labels.kepid]]
    print(f"{len(have):,} of {len(labels):,} TCEs have a cached light curve")
    jobs = list(have.groupby("kepid"))

    out = []
    with Pool(args.workers) as pool:
        for res in tqdm(pool.imap_unordered(process_star, jobs), total=len(jobs)):
            out.extend(res)

    ids, glob, loc, depth = zip(*out)
    np.savez_compressed(VIEWS_NPZ, tce_id=np.array(ids), global_view=np.stack(glob),
                        local_view=np.stack(loc), depth=np.array(depth, dtype=np.float32))
    print(f"saved {len(ids):,} TCE views -> {VIEWS_NPZ}")
