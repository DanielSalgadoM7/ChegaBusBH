# servidor simulado da PBH: reproduz quadros de CSV de tempo real e injeta falhas
# Uso em teste: ReplayServer(frames).fetch_text 
from __future__ import annotations

import pandas as pd

from ..ingestion.pbh_client import PBHError

COLS = "EV;HR;LT;LG;NV;VL;NL;DG;SV;DT"


def frame_to_csv(df: pd.DataFrame, line_code_col="line_code") -> str:
    lines = [COLS]
    for r in df.itertuples():
        hr = pd.Timestamp(r.ts).strftime("%Y%m%d%H%M%S")
        lines.append(f"105;{hr};{r.lat:.6f};{r.lon:.6f};{r.vehicle_id};{r.speed:.0f};{getattr(r, line_code_col)};0;{int(r.direction) + 1};0")
    return "\n".join(lines) + "\n"


class ReplayServer:
    def __init__(self, frames: list[str]):
        self.frames, self.i, self.mode = frames, 0, "ok"

    def fetch_text(self) -> str:
        if self.mode == "timeout":
            raise PBHError("timeout simulado")
        if self.mode == "503":
            raise PBHError("HTTP 503 simulado")
        if self.mode == "invalid":
            return "<html>erro</html>{não é csv"
        if self.mode == "empty":
            return ""
        frame = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return frame


def create_sim_app(frames_path: str = "frames.txt"):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import PlainTextResponse
    text = open(frames_path, encoding="utf-8").read().split("\n#FRAME\n")
    srv = ReplayServer(text)
    app = FastAPI()

    @app.get("/tempo-real.csv", response_class=PlainTextResponse)
    def tempo_real():
        try:
            return srv.fetch_text()
        except PBHError as e:
            raise HTTPException(503, str(e))

    @app.post("/admin/fault/{mode}")
    def fault(mode: str):
        srv.mode = mode
        return {"mode": mode}
    return app
