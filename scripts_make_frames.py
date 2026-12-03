# vai gerar frames.txt para o servidor simulado da PBH no modelo dia AAAA-MM-DD
import sys
from datetime import datetime
from chegabus.simulator.pbh_server import frame_to_csv
from chegabus.simulator.synthetic import simulate_positions
import pandas as pd

day = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime(2026, 11, 25)
pos = simulate_positions(day, 1, trips_per_day=8, seed=99)
pos["b"] = ((pos.ts - pd.Timestamp(day)) / pd.Timedelta(seconds=20)).astype(int)
frames = [frame_to_csv(g) for _, g in pos.groupby("b")]
open("frames.txt", "w", encoding="utf-8").write("\n#FRAME\n".join(frames))
print(len(frames), "quadros em frames.txt")
