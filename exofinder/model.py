"""Two-branch 1D CNN (in the spirit of Shallue & Vanderburg 2018, the Kepler-90i paper)."""
import torch
from torch import nn


def conv_branch(channels, kernel, pool, pool_stride):
    layers, c_in = [], 1
    for c in channels:
        layers += [nn.Conv1d(c_in, c, kernel, padding=kernel // 2), nn.ReLU(),
                   nn.Conv1d(c, c, kernel, padding=kernel // 2), nn.ReLU(),
                   nn.MaxPool1d(pool, pool_stride)]
        c_in = c
    return nn.Sequential(*layers, nn.Flatten())


class ExoCNN(nn.Module):
    def __init__(self, global_len=2001, local_len=201, dropout=0.3):
        super().__init__()
        self.glob = conv_branch([16, 32, 64, 128, 256], kernel=5, pool=5, pool_stride=2)
        self.loc = conv_branch([16, 32], kernel=5, pool=7, pool_stride=2)
        with torch.no_grad():
            n = (self.glob(torch.zeros(1, 1, global_len)).shape[1]
                 + self.loc(torch.zeros(1, 1, local_len)).shape[1])
        self.head = nn.Sequential(
            nn.Linear(n, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 1))

    def forward(self, g, l):
        """g: (B, 2001), l: (B, 201). Returns logits (B,). Apply sigmoid for probability."""
        z = torch.cat([self.glob(g.unsqueeze(1)), self.loc(l.unsqueeze(1))], dim=1)
        return self.head(z).squeeze(1)


def load_model(path, device="cpu"):
    m = ExoCNN()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def predict(model, glob, loc, batch=512, device="cpu"):
    import numpy as np
    out = []
    for i in range(0, len(glob), batch):
        g = torch.as_tensor(glob[i:i + batch], device=device)
        l = torch.as_tensor(loc[i:i + batch], device=device)
        out.append(torch.sigmoid(model(g, l)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])
