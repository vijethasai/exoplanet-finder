"""Paths and constants shared by every step of the pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# override with EXOFINDER_DATA / EXOFINDER_OUTPUTS (the synthetic test uses this)
DATA = Path(os.environ.get("EXOFINDER_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("EXOFINDER_OUTPUTS", ROOT / "outputs"))

TCE_CSV = DATA / "q1_q17_dr24_tce.csv"     # the TCE table exported from the NASA Exoplanet Archive
LABELS_CSV = DATA / "labels_split.csv"      # labelled TCEs + train/val/test split (step 1)
LC_DIR = DATA / "lightcurves"               # one cached .npz per star (step 2)
VIEWS_NPZ = DATA / "views.npz"              # global + local views for every TCE (step 3)
MODEL_PT = OUTPUTS / "cnn.pt"               # trained CNN weights (step 5)

LABELS = ["PC", "AFP", "NTP"]               # PC = planet, AFP + NTP = not planet
GLOBAL_BINS = 2001
LOCAL_BINS = 201
LOCAL_HALF_WIDTH = 4                        # local view spans +/- 4 transit durations
FLATTEN_WINDOW = 401                        # cadences (about 8 days at 29.4 min)
SEED = 42

for p in (DATA, OUTPUTS, LC_DIR):
    p.mkdir(parents=True, exist_ok=True)
