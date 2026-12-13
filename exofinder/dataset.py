"""Join the labels/split table with the saved views."""
import numpy as np
import pandas as pd

from .config import LABELS_CSV, VIEWS_NPZ


def load_dataset():
    """Returns (table, global_views, local_views); rows aligned, only TCEs that have views."""
    labels = pd.read_csv(LABELS_CSV)
    v = np.load(VIEWS_NPZ)
    views = pd.DataFrame({"tce_id": v["tce_id"], "depth": v["depth"], "row": np.arange(len(v["tce_id"]))})
    df = labels.merge(views, on="tce_id", how="inner").reset_index(drop=True)
    return df, v["global_view"][df.row.values], v["local_view"][df.row.values]
