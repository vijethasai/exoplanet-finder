"""Flatten a light curve and fold it into a global view and a local view."""
import numpy as np

from .config import FLATTEN_WINDOW, GLOBAL_BINS, LOCAL_BINS, LOCAL_HALF_WIDTH


def binned_median(x, y, lo, hi, n):
    """Median of y in n equal bins of x between lo and hi. Empty bins get the overall median."""
    keep = (x >= lo) & (x < hi)
    x, y = x[keep], y[keep]
    out = np.full(n, np.nan)
    if len(x):
        idx = np.minimum(((x - lo) / (hi - lo) * n).astype(int), n - 1)
        order = np.argsort(idx, kind="stable")
        idx, y = idx[order], y[order]
        starts = np.flatnonzero(np.r_[True, np.diff(idx) > 0])
        for s, e in zip(starts, np.r_[starts[1:], len(idx)]):
            out[idx[s]] = np.median(y[s:e])
    fill = np.nanmedian(out) if np.isfinite(out).any() else 1.0
    out[np.isnan(out)] = fill
    return out


def normalize(v):
    """Median -> 0, deepest point -> -1."""
    v = v - np.median(v)
    m = abs(v.min())
    return v / m if m > 0 else v


def phase_fold(t, period, t0):
    """Phase in days, with the transit at 0 and range [-period/2, period/2)."""
    return (t - t0 + period / 2) % period - period / 2


def flatten_star(lc, tces):
    """Remove slow stellar variability, masking the transits of *every* TCE on the star
    so the trend fit doesn't eat the dips. tces: rows with tce_period, tce_time0bk, tce_duration (hours)."""
    mask = np.zeros(len(lc.time), dtype=bool)
    for _, r in tces.iterrows():
        mask |= lc.create_transit_mask(period=r.tce_period, transit_time=r.tce_time0bk,
                                       duration=2 * r.tce_duration / 24)
    flat = lc.flatten(window_length=FLATTEN_WINDOW, mask=mask)
    t, f = flat.time.value, np.asarray(flat.flux.value, dtype=float)
    ok = np.isfinite(f)
    return t[ok], f[ok]


def make_views(t, f, period, t0, duration_hr):
    """Return (global_view, local_view, depth) for one TCE on a flattened light curve."""
    dur = duration_hr / 24
    phase = phase_fold(t, period, t0)
    glob = binned_median(phase, f, -period / 2, period / 2, GLOBAL_BINS)
    half = min(LOCAL_HALF_WIDTH * dur, period / 2)
    loc = binned_median(phase, f, -half, half, LOCAL_BINS)
    in_tr = np.abs(phase) < dur / 2
    depth = 1 - np.median(f[in_tr]) if in_tr.any() else 0.0   # fractional depth for the baseline
    return normalize(glob).astype(np.float32), normalize(loc).astype(np.float32), float(depth)
