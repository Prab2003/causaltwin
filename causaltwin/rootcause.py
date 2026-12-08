"""Root-cause attribution: why is the trip risk high right now?

Root causes are the variables upstream of a trip that nothing else in the discovered graph explains
(for the demo plant: outside air temperature, line load and pump faults). Coolant flow and motor
temperature are steps between them and the trip, and readings that only react to the problem (motor
temperature, vibration) are symptoms.

To share out the current risk, the twin answers one question for every combination of root causes:
"what would the next-hour trip risk be if these causes were held at their normal level?". A cause's
share is its Shapley value: the average drop in risk from bringing it back to normal, taken over every
order in which the causes could be brought back. The shares always add up to the gap between the risk
now and the risk with every root cause at normal. A negative share means the cause is currently
*lowering* the risk (for example, cool night air).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial

import networkx as nx
import pandas as pd

from .plant import BINARY, OUTCOME
from .planner import LABELS, UNITS

ROOT, STEP, SYMPTOM, NO_ROLE = "root cause", "intermediate step", "symptom", "no causal role"


def root_causes(graph, outcome=OUTCOME) -> list:
    """Ancestors of the outcome that have no parents among those ancestors."""
    g = graph.to_networkx()
    if outcome not in g:
        return []
    ancestors = nx.ancestors(g, outcome)
    return [v for v in graph.variables if v in ancestors and not set(g.predecessors(v)) & ancestors]


def roles(graph, outcome=OUTCOME) -> dict:
    """Each variable's part in a trip, read off the graph.

    root cause:        see root_causes()
    symptom:           the last step before the outcome (e.g. motor temperature), or a reading that only
                       reacts to it (e.g. vibration, which follows motor temperature)
    intermediate step: any other variable on a causal path to the outcome (e.g. coolant flow)
    no causal role:    no causal path to the outcome (e.g. cabinet temperature)
    """
    g = graph.to_networkx()
    ancestors = nx.ancestors(g, outcome) if outcome in g else set()
    roots = set(root_causes(graph, outcome))
    last = (set(g.predecessors(outcome)) if outcome in g else set()) - roots
    reacting = {c for p in last for c in g.successors(p)} - ancestors - {outcome}
    out = {}
    for v in graph.variables:
        if v == outcome:
            continue
        if v in roots:
            out[v] = ROOT
        elif v in last or v in reacting:
            out[v] = SYMPTOM
        elif v in ancestors:
            out[v] = STEP
        else:
            out[v] = NO_ROLE
    return out


def normal_levels(frame: pd.DataFrame, fit_start: int, fit_end: int, causes, binary=BINARY) -> dict:
    """What counts as normal: the median over the twin's learning window; on/off causes are normally off."""
    window = frame.iloc[fit_start:fit_end]
    return {c: 0.0 if c in binary else float(window[c].median()) for c in causes}


def hold_at_normal(current: dict, normal: dict, binary=BINARY) -> dict:
    """do-operator multipliers that hold each cause at its normal level for the next hour.

    The do-operator scales a variable's natural value, so 'normal / now' brings it back to normal; an
    on/off cause (normally off) is switched off with 0. Causes already at normal are left out.
    """
    mult = {}
    for c, now in current.items():
        if c in binary:
            if now >= 0.5:
                mult[c] = 0.0
        elif abs(now) > 1e-12 and abs(normal[c] / now - 1) > 1e-9:
            mult[c] = normal[c] / now
    return mult


def shapley(risk_of, causes) -> tuple[dict, float, float]:
    """Shapley values for the game 'risk with this set of causes held at normal'.

    risk_of(frozenset of causes) -> risk. Returns (share of each cause, risk with none held at normal,
    risk with all held at normal). The shares add up exactly to the difference of the last two.
    """
    causes = list(causes)
    n = len(causes)
    cache = {}

    def value(subset):
        key = frozenset(subset)
        if key not in cache:
            cache[key] = float(risk_of(key))
        return cache[key]

    shares = {}
    for c in causes:
        others = [o for o in causes if o != c]
        share = 0.0
        for k in range(n):
            weight = factorial(k) * factorial(n - k - 1) / factorial(n)
            for subset in combinations(others, k):
                share += weight * (value(subset) - value(subset + (c,)))
        shares[c] = share
    return shares, value(()), value(tuple(causes))


@dataclass
class Attribution:
    """Why the next-hour trip risk is what it is, cause by cause."""
    points: dict        # root cause -> points of trip risk it adds (negative: it is lowering the risk)
    total: float        # risk now minus risk with every root cause at normal, in points
    risk_now: float     # next-hour trip risk as things stand (0 to 1)
    risk_normal: float  # next-hour trip risk with every root cause held at normal (0 to 1)
    current: dict       # root cause -> value now
    normal: dict        # root cause -> normal level
    multipliers: dict   # root cause -> do-multiplier that holds it at normal (causes away from normal only)
    paths: dict         # root cause -> causal paths to the outcome (lists of variables)
    roles: dict         # variable -> ROOT, STEP, SYMPTOM or NO_ROLE

    @property
    def causes(self) -> list:
        """Root causes away from their normal level: the ones that get a share."""
        return list(self.multipliers)

    @property
    def at_normal(self) -> list:
        return [c for c in self.current if c not in self.multipliers]

    def top(self):
        """The root cause adding the most risk, or None if no cause is raising it."""
        if not self.points:
            return None
        best = max(self.points, key=self.points.get)
        return best if self.points[best] > 0 else None

    def with_role(self, role) -> list:
        return [v for v, r in self.roles.items() if r == role]


def explain_risk(risk_of, current: dict, normal: dict, mult: dict, graph, outcome=OUTCOME) -> Attribution:
    """Shapley attribution for any risk function: the twin's, or the simulator's when checking it."""
    shares, risk_now, risk_normal = shapley(risk_of, list(mult))
    return Attribution(points={c: 100 * s for c, s in shares.items()}, total=100 * (risk_now - risk_normal),
                       risk_now=risk_now, risk_normal=risk_normal, current=dict(current), normal=dict(normal),
                       multipliers=dict(mult), paths={c: graph.paths(c, outcome) for c in current},
                       roles=roles(graph, outcome))


def attribute(twin, state: dict, roots, normal: dict, n_paths=600, seed=0, horizon=60) -> Attribution:
    """Share out the twin's next-hour trip risk among the root causes.

    Each scenario holds a set of causes at normal with twin.forecast(do={cause: normal / now}) (a pump
    fault: 0) and reuses the same random numbers, so differences between scenarios come from the causes
    alone. Causes already at normal are skipped.
    """
    current = {c: float(state[c]) for c in roots}
    mult = hold_at_normal(current, normal)

    def risk_of(subset):
        return twin.forecast(state, horizon, n_paths, {c: mult[c] for c in subset} or None, seed).risk

    return explain_risk(risk_of, current, normal, mult, twin.graph, twin.outcome)


def abnormal_readings(frame: pd.DataFrame, fit_start: int, fit_end: int, state: dict, variables,
                      outcome=OUTCOME, binary=BINARY) -> pd.DataFrame:
    """The usual alarm view, for comparison: every reading ranked by how far it is from normal.

    How abnormal = z-score against the learning window. An on/off reading (a pump fault) counts as
    abnormal only when it is on, with the z-score of 'on'. No causal knowledge is used.
    """
    window = frame.iloc[fit_start:fit_end]
    rows = []
    for v in variables:
        if v == outcome:
            continue
        mean, sd, now = float(window[v].mean()), float(window[v].std()), float(state[v])
        if sd < 1e-12:
            z = 0.0
        elif v in binary:
            z = (1 - mean) / sd if now >= 0.5 else 0.0
        else:
            z = abs(now - mean) / sd
        rows.append({"variable": v, "value": now, "z": z})
    return pd.DataFrame(rows).sort_values("z", ascending=False, ignore_index=True)


def value_text(variable: str, value: float) -> str:
    if variable in BINARY:
        return "on" if value >= 0.5 else "off"
    return f"{value:.1f} {UNITS.get(variable, '')}".strip()


def path_text(path) -> str:
    return " → ".join(LABELS.get(v, v) for v in path)


def compare_table(twin: Attribution, truth: Attribution | None = None) -> pd.DataFrame:
    """Root causes with the twin's share (and the simulator's, if given), largest first, plus the total."""
    def pts(attr, c):
        return f"{attr.points[c]:+.1f} pts" if c in attr.points else "at normal"

    order = sorted(twin.current, key=lambda c: -twin.points.get(c, float("-inf")))
    rows = []
    for c in order:
        row = {"root cause": LABELS.get(c, c), "now": value_text(c, twin.current[c]),
               "normal": value_text(c, twin.normal[c]), "CausalTwin": pts(twin, c)}
        if truth is not None:
            row["simulator truth"] = pts(truth, c)
        rows.append(row)
    total = {"root cause": "total", "now": "", "normal": "", "CausalTwin": f"{twin.total:+.1f} pts"}
    if truth is not None:
        total["simulator truth"] = f"{truth.total:+.1f} pts"
    return pd.DataFrame(rows + [total])
