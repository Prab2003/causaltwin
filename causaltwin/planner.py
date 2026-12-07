"""Find the smallest intervention that brings failure risk under a target."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .twin import CausalTwin, TwinEnsemble

LABELS = {
    "ambient_temp": "outside air temperature", "load": "line load", "coolant_flow": "coolant flow",
    "motor_temp": "motor temperature", "vibration": "vibration", "cabinet_temp": "cabinet temperature",
    "line_voltage": "line voltage", "pump_fault": "pump fault", "failure": "trip",
}
UNITS = {"ambient_temp": "°C", "load": "%", "coolant_flow": "L/min", "motor_temp": "°C",
         "vibration": "mm/s", "cabinet_temp": "°C", "line_voltage": "V"}


@dataclass(frozen=True)
class Lever:
    variable: str
    action: str             # wording for the operator
    direction: int          # +1 = increase, -1 = decrease
    max_pct: float
    cost_per_pct: float     # relative cost of one percent of change


DEFAULT_LEVERS = (
    Lever("load", "Reduce line load", -1, 30, 1.0),
    Lever("coolant_flow", "Increase coolant flow", +1, 30, 0.5),
    Lever("cabinet_temp", "Cool the electrical cabinet", -1, 30, 0.3),
    Lever("vibration", "Add vibration damping", -1, 40, 0.4),
)


@dataclass
class Plan:
    changes: dict                    # variable -> percent change (signed)
    risk: float
    cost: float
    risk_interval: tuple = (np.nan, np.nan)
    chance_target_met: float = np.nan
    downstream: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)   # lever -> list of causal paths (lists of nodes)

    def multipliers(self):
        return {v: 1 + pct / 100 for v, pct in self.changes.items()}

    def describe(self, levers):
        by_var = {lv.variable: lv for lv in levers}
        parts = [f"{by_var[v].action.lower()} by {abs(p):.1f}%" for v, p in self.changes.items()]
        text = " and ".join(parts)
        return text[0].upper() + text[1:]


@dataclass
class Recommendation:
    base_risk: float
    target: float
    plans: list
    negligible: dict                 # variable -> best achievable risk reduction (points)
    lever_effects: dict              # variable -> risk at the lever's maximum


class InterventionPlanner:
    """Searches lever settings with the twin.

    robust=None plans on the twin's best estimate. robust=0.8 instead plans
    on the 80th percentile across the bootstrap twins, so the chosen change
    meets the target in at least 80% of the plausible versions of the plant.
    """

    def __init__(self, twin: CausalTwin, ensemble: TwinEnsemble | None = None,
                 levers=DEFAULT_LEVERS, horizon=60, n_paths=300, seed=0, robust=None):
        self.twin, self.ensemble = twin, ensemble
        self.levers = tuple(levers)
        self.horizon, self.n_paths, self.seed = horizon, n_paths, seed
        self.robust = robust if ensemble is not None else None

    def risk(self, state, changes):
        do = {v: 1 + p / 100 for v, p in changes.items() if p}
        if self.robust:
            draws = self.ensemble.risks(state, do, horizon=self.horizon, n_paths=80, seed=self.seed)
            return float(np.quantile(draws, self.robust))
        return self.twin.forecast(state, self.horizon, self.n_paths, do, self.seed).risk

    def point_risk(self, state, changes):
        do = {v: 1 + p / 100 for v, p in changes.items() if p}
        return self.twin.forecast(state, self.horizon, self.n_paths, do, self.seed).risk

    def _smallest(self, state, lever, fixed, target, tol=0.5):
        """Bisection for the smallest change of `lever` that meets the target."""
        def ok(pct):
            return self.risk(state, {**fixed, lever.variable: lever.direction * pct}) <= target
        if not ok(lever.max_pct):
            return None
        lo, hi = 0.0, lever.max_pct
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        return hi

    def recommend(self, state, target=0.3, max_plans=3) -> Recommendation:
        base = self.point_risk(state, {})
        at_max = {lv.variable: self.point_risk(state, {lv.variable: lv.direction * lv.max_pct})
                  for lv in self.levers}
        effective = [lv for lv in self.levers if base - at_max[lv.variable] >= 0.01]
        negligible = {lv.variable: base - at_max[lv.variable] for lv in self.levers if lv not in effective}

        plans = []
        if self.risk(state, {}) > target:
            for lv in effective:
                pct = self._smallest(state, lv, {}, target)
                if pct is not None:
                    plans.append(self._plan(state, {lv.variable: lv.direction * pct}))
            for a, b in combinations(effective, 2):
                best = None
                for pa in np.linspace(a.max_pct / 8, a.max_pct, 8):
                    fixed = {a.variable: a.direction * float(pa)}
                    pb = self._smallest(state, b, fixed, target)
                    if pb is None:
                        continue
                    cand = {**fixed, b.variable: b.direction * pb}
                    cost = self._cost(cand)
                    if best is None or cost < best[0]:
                        best = (cost, cand)
                if best:
                    plans.append(self._plan(state, best[1]))
            plans.sort(key=lambda p: p.cost)
            plans = plans[:max_plans]
            base_forecast = self.twin.forecast(state, self.horizon, self.n_paths, None, self.seed)
            for p in plans:
                self._enrich(state, p, target, base_forecast)
        return Recommendation(base, target, plans, negligible, at_max)

    def _cost(self, changes):
        by_var = {lv.variable: lv for lv in self.levers}
        return sum(abs(p) * by_var[v].cost_per_pct for v, p in changes.items())

    def _plan(self, state, changes):
        return Plan(changes=changes, risk=self.point_risk(state, changes), cost=self._cost(changes))

    def _enrich(self, state, plan, target, base_forecast):
        after = self.twin.forecast(state, self.horizon, self.n_paths, plan.multipliers(), self.seed)
        delta = (after.trajectory - base_forecast.trajectory).iloc[-1]
        plan.downstream = {v: float(delta[v]) for v in UNITS
                           if v not in plan.changes and abs(delta[v]) > 1e-3}
        plan.paths = {v: self.twin.graph.paths(v, self.twin.outcome) for v in plan.changes}
        if self.ensemble is not None:
            lo, hi, draws = self.ensemble.interval(state, plan.multipliers(), horizon=self.horizon)
            plan.risk_interval = (lo, hi)
            plan.chance_target_met = float(np.mean(draws <= target))


def explain(plan: Plan, rec: Recommendation, levers=DEFAULT_LEVERS, confidence=None) -> str:
    """Plain-language explanation of why the plan works and how sure we are."""
    lines = [f"{plan.describe(levers)}: predicted trip risk over the next hour falls from "
             f"{rec.base_risk:.0%} to {plan.risk:.0%}."]
    if not np.isnan(plan.risk_interval[0]):
        lines.append(f"90% of the bootstrap twins put it between {plan.risk_interval[0]:.0%} and "
                     f"{plan.risk_interval[1]:.0%}; {plan.chance_target_met:.0%} of them meet the "
                     f"{rec.target:.0%} target.")
    for v, paths in plan.paths.items():
        if paths:
            routes = "; ".join(" → ".join(LABELS[n] for n in path) for path in paths)
            lines.append(f"Why {LABELS[v]} matters: {routes}.")
    moved = sorted(plan.downstream.items(), key=lambda kv: -abs(kv[1]))[:3]
    if moved:
        lines.append("Knock-on effects after one hour: " + ", ".join(
            f"{LABELS[v]} {d:+.1f} {UNITS[v]}" for v, d in moved) + ".")
    if confidence:
        used = set()
        for paths in plan.paths.values():
            for path in paths:
                used.update(zip(path, path[1:]))
        weakest = min(((e, confidence.get(e, 0.0)) for e in used), key=lambda x: x[1], default=None)
        if weakest:
            (a, b), c = weakest
            lines.append(f"Weakest link relied on: {LABELS[a]} → {LABELS[b]}, found in {c:.0%} of bootstrap runs.")
    for v, gain in rec.negligible.items():
        lines.append(f"{LABELS[v].capitalize()}: negligible effect (at most {gain * 100:.1f} points), "
                     "because it has no causal path to a trip.")
    return "\n".join(lines)
