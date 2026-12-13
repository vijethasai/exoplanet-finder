"""Step 5: train the two-branch CNN with binary cross-entropy. Keeps the epoch with the
best validation AUC and stops early when it hasn't improved for --patience epochs."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from exofinder.config import MODEL_PT, SEED
from exofinder.dataset import load_dataset
from exofinder.model import ExoCNN, predict
from exofinder.results import set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--seed", type=int, default=SEED, help="training seed (the train/val/test split stays fixed)")
args = ap.parse_args()

set_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

df, G, L = load_dataset()
tr, va = (df.split == "train").values, (df.split == "val").values
Gtr, Ltr, ytr = torch.tensor(G[tr]), torch.tensor(L[tr]), torch.tensor(df.planet.values[tr], dtype=torch.float32)
print(f"train {tr.sum():,} TCEs ({int(ytr.sum())} planets), val {va.sum():,} TCEs")

model = ExoCNN().to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = torch.nn.BCEWithLogitsLoss()

best, best_epoch, bad = -1.0, 0, 0
for epoch in range(1, args.epochs + 1):
    model.train()
    t0, total = time.time(), 0.0
    perm = torch.randperm(len(ytr))
    for i in range(0, len(perm), args.batch):
        b = perm[i:i + args.batch]
        g, l, y = Gtr[b], Ltr[b], ytr[b]
        flip = torch.rand(len(b)) < 0.5                  # augmentation: reverse time
        g = torch.where(flip[:, None], g.flip(1), g)
        l = torch.where(flip[:, None], l.flip(1), l)
        loss = loss_fn(model(g.to(device), l.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)

    model.eval()
    p = predict(model, G[va], L[va], device=device)
    auc = roc_auc_score(df.planet.values[va], p)
    print(f"epoch {epoch:3d}  loss {total / len(ytr):.4f}  val AUC {auc:.4f}  ({time.time() - t0:.0f}s)")
    if auc > best:
        best, best_epoch, bad = auc, epoch, 0
        torch.save(model.state_dict(), MODEL_PT)
    else:
        bad += 1
        if bad >= args.patience:
            print("early stop")
            break

# record how this model was trained; 06_evaluate.py logs it with the test metrics
run = {"seed": args.seed, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
       "patience": args.patience, "best_epoch": best_epoch, "best_val_auc": round(best, 4)}
MODEL_PT.with_suffix(".json").write_text(json.dumps(run, indent=2))
print(f"best val AUC {best:.4f} at epoch {best_epoch}; weights saved to {MODEL_PT}")
