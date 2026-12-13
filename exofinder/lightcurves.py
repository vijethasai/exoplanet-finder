"""Download Kepler light curves once and cache each star as a small .npz file."""
import shutil
import tempfile

import numpy as np

from .config import LC_DIR


def cache_path(kepid):
    return LC_DIR / f"{int(kepid):09d}.npz"


def download_star(kepid, keep_fits=False):
    """Download every long-cadence quarter for one star, stitch, drop NaNs, cache.

    Returns the cache path. Raw FITS files are deleted afterwards (they add up to
    roughly 8 MB per star) unless keep_fits=True; the cache keeps only time and flux.
    """
    import lightkurve as lk

    out = cache_path(kepid)
    if out.exists():
        return out
    tmp = tempfile.mkdtemp(prefix=f"kic{kepid}_")
    try:
        search = lk.search_lightcurve(f"KIC {int(kepid)}", mission="Kepler",
                                      cadence="long", author="Kepler")
        if len(search) == 0:
            raise RuntimeError("no Kepler long-cadence data found")
        lcs = search.download_all(download_dir=None if keep_fits else tmp)
        lc = lcs.stitch().remove_nans()           # stitch normalises each quarter to median 1
        np.savez_compressed(out,
                            time=lc.time.value.astype(np.float64),   # BKJD, same as tce_time0bk
                            flux=np.asarray(lc.flux.value, dtype=np.float32))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_star(kepid):
    """Load a cached star as a lightkurve.LightCurve (time in BKJD)."""
    import lightkurve as lk
    from astropy.time import Time

    d = np.load(cache_path(kepid))
    return lk.LightCurve(time=Time(d["time"], format="bkjd", scale="tdb"), flux=d["flux"])
