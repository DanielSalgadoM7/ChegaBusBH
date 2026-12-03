# testes do modelo de IA
import pandas as pd
import pytest

from chegabus.ml.gate import promotion_gate
from chegabus.ml.models import LOAD_LABELS
from chegabus.ml.train import temporal_split


def test_temporal_split_has_no_leakage(world):
    tr, va, te, _ = temporal_split(world["data"].seg_obs, 3, 3)
    assert tr.t_start.max() < va.t_start.min() <= va.t_start.max() < te.t_start.min()
    assert len(tr) > len(va) > 0 and len(te) > 0


def test_eta_model_beats_baselines_and_reports_criteria(world):
    r = world["res"].report
    m = r["eta"]
    best_baseline = min(m[k]["mae"] for k in ("b1_gtfs", "b2_dist_vel", "b3_mediana"))
    assert m["model"]["mae"] < best_baseline                       
    assert m["model"]["mae"] < m["b1_gtfs"]["mae"] * 0.5            
    assert m["model"]["mae_0_10"] <= 2.5                           
    print("melhora sobre o melhor baseline:", round(r["improvement_vs_best_baseline"], 3),
          "(critério do plano: >= 0.20 ->", r["accept_eta"], ")")


def test_interval_calibration_near_80pct(world):
    assert 0.70 <= world["res"].report["interval"]["coverage80"] <= 0.90


def test_output_sanity(world):
    s = world["res"].report["sanity"]
    assert s["range_ok"] and s["monotonic_ok"]


def test_robustness_to_gps_noise(world):
    r = world["res"].report
    assert r["robustness"]["noise30"] <= r["eta"]["model"]["mae"] * 1.30   


def test_no_slice_far_above_average(world):
    flagged = world["res"].report["slices_flagged"]
    assert all(f["dim"] != "regional" for f in flagged)             


def test_load_classifier_beats_baseline_and_no_high_as_low(world):
    ld = world["res"].report["load"]
    assert ld["model"]["f1_macro"] > ld["baseline"]["f1_macro"]
    assert ld["model"]["alta_como_baixa"] <= 0.10


def test_load_predictions_only_valid_classes(world):
    b = world["res"].bundle
    out = b.predict_load(["5101", "9250", "3032"], [0, 1, 0], [1, 2, 3], [0, 1, 2])
    assert len(out) == 3 and set(out) <= set(LOAD_LABELS)


def test_gate_logic():
    base = pd.DataFrame({"y": [5.0] * 100, "p50": [4.0] * 100, "regional": ["A"] * 50 + ["B"] * 50})
    better = base.assign(p50=4.5)
    worse = base.assign(p50=3.0)
    assert promotion_gate(better, base)["ok"]
    g = promotion_gate(worse, base)
    assert not g["ok"] and any("global" in r for r in g["reasons"])
    mixed = base.copy()
    mixed.loc[mixed.regional == "B", "p50"] = 2.0     
    mixed.loc[mixed.regional == "A", "p50"] = 5.0
    assert any("regional B" in r for r in promotion_gate(mixed, base)["reasons"])
