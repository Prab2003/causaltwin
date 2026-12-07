"""Checks against the simulator's ground truth. Only possible with simulated data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plant import Plant, PlantRun, true_edges

WHATIF_TESTS = {
    "Reduce line load 10%": {"load": 0.90},
    "Increase coolant flow 15%": {"coolant_flow": 1.15},
    "Cool the cabinet 20%": {"cabinet_temp": 0.80},
    "Damp vibration 30%": {"vibration": 0.70},
}


def graph_scores(found: set, truth: set) -> dict:
    hits = found & truth
    precision = len(hits) / len(found) if found else 0.0
    recall = len(hits) / len(truth) if truth else 0.0
    return {"correct links": len(hits), "missed links": len(truth - found), "false links": len(found - truth),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def graph_check(snap, run: PlantRun) -> tuple[dict, set]:
    truth = true_edges(run.degraded_at(snap.fit_end - 1))
    return graph_scores(snap.graph.edge_set(), truth), truth


def whatif_benchmark(snap, run: PlantRun, minutes, tests=WHATIF_TESTS, n_paths=400) -> pd.DataFrame:
    """Predicted vs real change in risk for each intervention, at each test moment."""
    plant = Plant(run.config)
    frame_vars = snap.twin.variables
    rows = []
    for m in minutes:
        state = run.truth.iloc[m][frame_vars].to_dict()
        twin0 = snap.twin.forecast(state, 60, n_paths, None, 0).risk
        ml0 = snap.baseline.risk(state)
        true0 = plant.true_risk(run, m)
        for name, do in tests.items():
            rows.append({
                "moment": run.truth.index[m], "intervention": name,
                "real change": plant.true_risk(run, m, do=do) - true0,
                "CausalTwin change": snap.twin.forecast(state, 60, n_paths, do, 0).risk - twin0,
                "correlation model change": snap.baseline.risk(state, do) - ml0,
            })
    return pd.DataFrame(rows)


def benchmark_summary(bench: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, grp in bench.groupby("intervention", sort=False):
        out.append({
            "intervention": name,
            "real change (avg)": grp["real change"].mean(),
            "CausalTwin (avg)": grp["CausalTwin change"].mean(),
            "correlation model (avg)": grp["correlation model change"].mean(),
            "CausalTwin error": (grp["CausalTwin change"] - grp["real change"]).abs().mean(),
            "correlation model error": (grp["correlation model change"] - grp["real change"]).abs().mean(),
        })
    return pd.DataFrame(out)


def high_risk_moments(snap, frame, k=6, every=15, lookback_hours=24, min_gap=60):
    """Moments in the recent past where the twin itself would have raised an alert."""
    scored = []
    for m in range(max(snap.now - lookback_hours * 60, 1), snap.now + 1, every):
        state = frame.iloc[m][snap.twin.variables].to_dict()
        scored.append((snap.twin.forecast(state, 60, 150, None, 0).risk, m))
    chosen = []
    for risk, m in sorted(scored, reverse=True):
        if all(abs(m - c) >= min_gap for c in chosen):
            chosen.append(m)
        if len(chosen) == k:
            break
    return sorted(chosen)
