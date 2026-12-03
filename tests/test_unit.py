# testes unitários: geometria, calendário, validação, GTFS, baseline, cache, registro
import numpy as np
import pandas as pd
import pytest

from chegabus.calendar_utils import band_and_daytype, day_type_arr, time_band_arr
from chegabus.geo import Polyline, haversine
from chegabus.gtfs import GTFSError, parse_gtfs
from chegabus.ingestion.pbh_client import PBHError, parse_realtime_csv
from chegabus.ingestion.validation import validate_batch
from chegabus.ml.models import ConformalCalibrator, MedianBaseline
from chegabus.monitor import ks_stat, psi


def test_haversine_100m():
    d = haversine(-19.9, -43.9, -19.9, -43.9 + 100 / (111_320 * np.cos(np.radians(19.9))))
    assert abs(d - 100) < 1


def test_polyline_projection_and_point_at():
    p = Polyline([-19.9, -19.9, -19.89], [-43.95, -43.94, -43.94])
    s, off = p.project(*p.point_at(np.array([500.0, 1500.0])))
    assert np.allclose(s, [500, 1500], atol=0.5) and (off < 0.5).all()
    s2, off2 = p.project(np.array([-19.9 + 0.002]), np.array([-43.945]))
    assert off2[0] > 100


def test_bands_and_daytypes():
    idx = pd.DatetimeIndex(["2026-11-25 07:00", "2026-11-25 12:00", "2026-11-25 17:00", "2026-11-25 22:00",
                            "2026-11-25 03:00"])
    assert list(time_band_arr(idx)) == [1, 2, 3, 4, 0]
    d = pd.DatetimeIndex(["2026-11-25", "2026-11-28", "2026-11-29", "2026-12-08"])
    assert list(day_type_arr(d)) == [0, 1, 2, 3]
    assert band_and_daytype(pd.Timestamp("2026-11-25 07:30").value / 1e9) == (1, 0)


def test_parse_realtime_csv_and_errors():
    csv = "EV;HR;LT;LG;NV;VL;NL;DG;SV;DT\n105;20261125073000;-19,91;-43,93;1234;25;5101;0;1;0\n"
    df = parse_realtime_csv(csv)
    assert df.lat.iat[0] == pytest.approx(-19.91) and df.direction.iat[0] == 1
    for bad in ("", "<html>x", "A;B\n1;2"):
        with pytest.raises(PBHError):
            parse_realtime_csv(bad)


def test_validate_batch_reasons():
    now = pd.Timestamp("2026-11-25 08:00:00")
    df = pd.DataFrame({"ts": [now, now, now, now - pd.Timedelta(seconds=20), now],
                       "vehicle_id": ["A", "A", "B", "C", "D"], "lat": [-19.9, -19.9, -10.0, -19.9, -19.9],
                       "lon": [-43.9, -43.9, -43.9, -43.9, -43.9], "speed": 10.0})
    prev = {"C": {"ts": (now - pd.Timedelta(seconds=40)).value / 1e9, "lat": -19.9, "lon": -43.9},
            "D": {"ts": (now - pd.Timedelta(seconds=20)).value / 1e9, "lat": -19.85, "lon": -43.9}}
    ok, bad = validate_batch(df, prev, (-20.1, -19.7, -44.15, -43.8), now=now)
    assert dict(zip(bad.vehicle_id, bad.reason)) == {"A": "duplicado", "B": "fora_de_bh", "D": "salto_impossivel"}
    assert sorted(ok.vehicle_id) == ["A", "C"]


def test_gtfs_validation_rejects_bad_input(tmp_path):
    (tmp_path / "stops.txt").write_text("stop_id,stop_name\n1,x\n")
    with pytest.raises(GTFSError):
        parse_gtfs(str(tmp_path))
    with pytest.raises(GTFSError):
        parse_gtfs(b"isto nao e um zip")


def test_baseline_hierarchical_shrinkage_cold_start():
    obs = pd.DataFrame({"route": ["1"] * 200, "direction": 0, "seg": 0, "seg_len": 400.0,
                        "seconds": np.r_[np.full(190, 60.0), np.full(10, 200.0)], "band": 2, "daytype": 0})
    b = MedianBaseline().fit(obs)
    known = pd.DataFrame({"route": ["1"], "direction": 0, "seg": 0, "seg_len": 400.0, "band": 2, "daytype": 0})
    p, n = b.predict(known)
    assert p[0] == pytest.approx(60, abs=3) and n[0] == 200
    cold = pd.DataFrame({"route": ["9"], "direction": 0, "seg": 3, "seg_len": 400.0, "band": 2, "daytype": 0})
    p2, n2 = b.predict(cold)      # linha sem histórico: cai na velocidade global, n_obs = 0
    assert n2[0] == 0 and p2[0] == pytest.approx(400 / b.global_speed)


def test_conformal_calibrator_hits_target_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 3, 5000)
    lo, hi = np.full(5000, 9.0), np.full(5000, 11.0) 
    cal = ConformalCalibrator(0.8).fit(lo, hi, y, np.array(["G"] * 5000))
    l2, h2 = cal.apply(lo, hi, np.array(["G"] * 5000))
    assert 0.77 < ((y >= l2) & (y <= h2)).mean() < 0.83


def test_psi_and_ks_detect_shift():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 3000), rng.normal(0, 1, 3000)
    assert psi(a, b) < 0.1 and ks_stat(a, b) < 0.1
    assert psi(a, b + 1.5) > 0.25 and ks_stat(a, b + 1.5) > 0.4
