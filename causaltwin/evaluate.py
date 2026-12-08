"""Checks against the simulator's ground truth. Only possible with simulated data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .discovery import CausalGraph
from .plant import OUTCOME, VARIABLES, Plant, PlantRun, true_edges
from .rootcause import NO_ROLE, Attribution, abnormal_readings, attribute, explain_risk, normal_levels, root_causes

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


def true_attribution(run: PlantRun, minute: int, twin_attr: Attribution, n_paths=1500, seed=11) -> Attribution:
    """The simulator's answer to the twin's root-cause question.

    Same causes, same normal levels and the same do-multipliers as the twin's attribution, with the
    risk of each scenario from Plant.true_risk (same seed for every scenario). Paths and roles come
    from the true graph.
    """
    plant = Plant(run.config)
    truth = CausalGraph(VARIABLES, dict.fromkeys(true_edges(run.degraded_at(minute))), set())

    def risk_of(subset):
        do = {c: twin_attr.multipliers[c] for c in subset}
        return plant.true_risk(run, minute, do=do or None, n_paths=n_paths, seed=seed)

    return explain_risk(risk_of, twin_attr.current, twin_attr.normal, twin_attr.multipliers, truth, OUTCOME)


def rootcause_benchmark(snap, run: PlantRun, frame, minutes, n_paths=600, true_paths=1500) -> pd.DataFrame:
    """Twin vs true root-cause attribution at each test moment, and where the usual
    'most abnormal reading' view would have pointed instead. A cause's points are NaN at
    moments when it was already at its normal level (it gets no share)."""
    roots = root_causes(snap.graph)
    normal = normal_levels(frame, snap.fit_start, snap.fit_end, roots)
    rows = []
    for m in minutes:
        state = run.truth.iloc[m][snap.twin.variables].to_dict()
        twin = attribute(snap.twin, state, roots, normal, n_paths=n_paths)
        true = true_attribution(run, m, twin, n_paths=true_paths)
        worst = abnormal_readings(frame, snap.fit_start, snap.fit_end, state, snap.twin.variables).iloc[0]
        errors = [abs(twin.points[c] - true.points[c]) for c in twin.causes]
        row = {"moment": run.truth.index[m], "twin risk": twin.risk_now, "true risk": true.risk_now}
        for c in roots:
            row[f"{c} twin (pts)"] = twin.points.get(c, np.nan)
            row[f"{c} true (pts)"] = true.points.get(c, np.nan)
        row.update({"causes compared": len(errors),
                    "mean abs error (pts)": float(np.mean(errors)) if errors else 0.0,
                    "top cause (twin)": twin.top(), "top cause (true)": true.top(),
                    "top cause matches": twin.top() == true.top(),
                    "most abnormal reading": worst["variable"], "its z-score": float(worst["z"]),
                    "its role": true.roles.get(worst["variable"], NO_ROLE),
                    "most abnormal is top cause": worst["variable"] == true.top()})
        rows.append(row)
    return pd.DataFrame(rows)


def rootcause_summary(bench: pd.DataFrame) -> dict:
    """Pooled error of the twin's shares, top-cause agreement, and what the usual alarm view flagged."""
    pairs = int(bench["causes compared"].sum())
    errors = (bench["mean abs error (pts)"] * bench["causes compared"]).sum()
    return {"moments": len(bench),
            "mean abs error (pts)": float(errors / pairs) if pairs else float("nan"),
            "top cause matches": int(bench["top cause matches"].sum()),
            "most abnormal reading, by role": bench["its role"].value_counts().to_dict(),
            "most abnormal reading": bench["most abnormal reading"].value_counts().to_dict(),
            "most abnormal is top cause": int(bench["most abnormal is top cause"].sum())}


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
