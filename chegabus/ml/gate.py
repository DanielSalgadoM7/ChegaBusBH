# gate de promoção: candidato só substitui produção se não piorar globalmente nem por regional
from __future__ import annotations

import pandas as pd


def promotion_gate(cand: pd.DataFrame, prod: pd.DataFrame | None, max_regional_worse: float = 0.10,
                   max_eta_min: float = 120.0) -> dict:
    reasons = []
    if not ((cand.p50 >= 0) & (cand.p50 <= max_eta_min)).all():
        reasons.append("previsões fora de [0,120] min")
    if prod is not None:
        mc, mp = (cand.p50 - cand.y).abs().mean(), (prod.p50 - prod.y).abs().mean()
        if mc > mp:
            reasons.append(f"MAE global pior ({mc:.3f} > {mp:.3f})")
        rc = (cand.p50 - cand.y).abs().groupby(cand.regional).mean()
        rp = (prod.p50 - prod.y).abs().groupby(prod.regional).mean()
        for reg in rc.index.intersection(rp.index):
            if rc[reg] > rp[reg] * (1 + max_regional_worse):
                reasons.append(f"regional {reg} piorou >{max_regional_worse:.0%}")
    return {"ok": not reasons, "reasons": reasons}
