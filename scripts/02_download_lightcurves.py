"""Step 2: download and cache every star's Kepler light curve. Safe to stop and re-run:
stars already cached are skipped, failures are logged to data/failed_stars.txt."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from exofinder.config import DATA, LABELS_CSV
from exofinder.lightcurves import cache_path, download_star

ap = argparse.ArgumentParser()
ap.add_argument("--max-stars", type=int, default=None, help="only the first N stars (quick start)")
ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
ap.add_argument("--kepid", type=int, nargs="*", help="download these stars only")
args = ap.parse_args()

if args.kepid:
    stars = args.kepid
else:
    labels = pd.read_csv(LABELS_CSV)
    # shuffle stars (fixed seed) so a partial download still covers all three splits
    stars = labels.kepid.drop_duplicates().sample(frac=1, random_state=0).tolist()
    if args.max_stars:
        stars = stars[: args.max_stars]

todo = [k for k in stars if not cache_path(k).exists()]
print(f"{len(stars):,} stars, {len(stars) - len(todo):,} already cached, {len(todo):,} to download")

failed = []
with ThreadPoolExecutor(args.workers) as pool:
    futs = {pool.submit(download_star, k): k for k in todo}
    for f in tqdm(as_completed(futs), total=len(futs)):
        try:
            f.result()
        except Exception as e:                       # network hiccups, missing data, ...
            failed.append(f"{futs[f]}\t{type(e).__name__}: {e}")

if failed:
    (DATA / "failed_stars.txt").write_text("\n".join(failed))
    print(f"{len(failed)} stars failed (see data/failed_stars.txt); re-run to retry")
