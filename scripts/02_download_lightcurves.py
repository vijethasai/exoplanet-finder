"""Step 2: download and cache every star's Kepler light curve. Safe to stop and re-run:
stars already cached are skipped, failures are logged to data/failed_stars.txt.

- Downloads run in separate processes, not threads (lightkurve swaps sys.stdout while
  downloading, and threads sharing it can leave it closed).
- Each star gets a hard time limit (--timeout), so a stalled connection can't block a
  worker forever; it's logged as failed and retried on the next run."""
import argparse
import signal
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from exofinder.config import DATA, LABELS_CSV
from exofinder.lightcurves import cache_path, download_star, setup_mast


def _too_slow(signum, frame):
    raise TimeoutError("star took longer than --timeout seconds")


def fetch(kepid, timeout, cloud):
    import warnings
    warnings.filterwarnings("ignore")
    if sys.stdout is None or sys.stdout.closed:
        sys.stdout = sys.__stdout__
    setup_mast(timeout=min(timeout, 120), cloud=cloud)
    signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(timeout)                            # hard limit for the whole star
    try:
        download_star(kepid)
    finally:
        signal.alarm(0)
    return kepid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stars", type=int, default=None, help="only the first N stars (quick start)")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--timeout", type=int, default=300, help="seconds allowed per star")
    ap.add_argument("--cloud", action="store_true",
                    help="download from NASA's copy on Amazon S3 (needs: pip install boto3)")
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
    print(f"{len(stars):,} stars, {len(stars) - len(todo):,} already cached, "
          f"{len(todo):,} to download", file=sys.stderr)

    failed = []
    job = partial(fetch, timeout=args.timeout, cloud=args.cloud)
    with ProcessPoolExecutor(args.workers) as pool:
        futs = {pool.submit(job, k): k for k in todo}
        for f in tqdm(as_completed(futs), total=len(futs), file=sys.stderr):
            try:
                f.result()
            except Exception as e:                       # timeouts, network hiccups, missing data
                failed.append(f"{futs[f]}\t{type(e).__name__}: {str(e)[:200]}")

    log = DATA / "failed_stars.txt"
    if failed:
        log.write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} stars failed (see data/failed_stars.txt); re-run to retry",
              file=sys.stderr)
    elif log.exists():
        log.unlink()                                     # all good now: clear the old list
    print(f"done: {sum(cache_path(k).exists() for k in stars):,} of {len(stars):,} stars cached",
          file=sys.stderr)
