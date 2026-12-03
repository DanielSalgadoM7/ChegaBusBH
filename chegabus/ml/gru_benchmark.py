from __future__ import annotations

import numpy as np
import pandas as pd


def gru_should_replace(mae_lgbm: float, mae_gru: float, cov_lgbm: float, cov_gru: float,
                       regional_lgbm: dict, regional_gru: dict, cycle_s: float,
                       min_gain: float = 0.05, max_cycle_s: float = 5.0, tol_regional: float = 0.0) -> dict:
    reasons = []
    if mae_gru > mae_lgbm * (1 - min_gain):
        reasons.append("ganho de MAE < 5%")
    if cov_gru < cov_lgbm - 0.005 and abs(cov_gru - 0.8) > abs(cov_lgbm - 0.8):
        reasons.append("cobertura do intervalo pior")
    worse = [r for r in regional_lgbm if r in regional_gru and regional_gru[r] > regional_lgbm[r] * (1 + tol_regional)]
    if worse:
        reasons.append(f"regional(is) piorada(s): {worse}")
    if cycle_s >= max_cycle_s:
        reasons.append("ciclo de inferência >= 5 s")
    return {"replace": not reasons, "reasons": reasons}


def make_sequences(seg_obs: pd.DataFrame, window: int = 4):
    X, y, meta = [], [], []
    for (_, _), g in seg_obs.sort_values("t_start").groupby(["route", "direction"]):
        v = g.seconds.values
        for i in range(window, len(v)):
            X.append(v[i - window:i])
            y.append(v[i])
            meta.append((g.seg.iat[i], g.band.iat[i], g.daytype.iat[i]))
    return np.array(X, np.float32), np.array(y, np.float32), np.array(meta, np.float32)


def train_gru(seg_obs: pd.DataFrame, epochs: int = 15, window: int = 4, seed: int = 42):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    X, y, meta = make_sequences(seg_obs, window)
    if len(X) < 100:
        raise ValueError("dados insuficientes para a GRU")
    scale = float(X.mean())
    xt = torch.tensor(X / scale).unsqueeze(-1)
    mt = torch.tensor(meta / np.array([20.0, 4.0, 3.0], np.float32))
    yt = torch.tensor(y / scale)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, 32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32 + 3, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x, m):
            _, h = self.gru(x)
            return self.head(torch.cat([h[-1], m], 1)).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        for i in range(0, len(xt), 256):
            opt.zero_grad()
            loss = nn.functional.l1_loss(net(xt[i:i + 256], mt[i:i + 256]), yt[i:i + 256])
            loss.backward()
            opt.step()
    with torch.no_grad():
        mae = float((net(xt, mt) - yt).abs().mean() * scale)
    return net, mae
