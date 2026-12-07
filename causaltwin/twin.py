"""The digital twin: one small model per variable, wired by the causal graph.

Each variable is predicted only from its discovered causes one minute
earlier. Rolling the models forward simulates the plant; forcing a variable
during that roll-out is an intervention (the do-operator), and everything
downstream reacts on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .discovery import CausalGraph, logit_fit


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


@dataclass
class NodeModel:
    name: str
    parents: list
    binary: bool
    intercept: float
    coefs: np.ndarray
    residuals: np.ndarray | None = None

    def linear(self, columns):
        out = self.intercept
        for c, x in zip(self.coefs, columns):
            out = out + c * x
        return out


@dataclass
class Forecast:
    risk: float
    path_risk: np.ndarray
    trajectory: pd.DataFrame   # mean value of every variable, minute by minute


class CausalTwin:
    def __init__(self, graph: CausalGraph, prev: np.ndarray, curr: np.ndarray,
                 binary=(), outcome="failure"):
        self.graph = graph
        self.variables = list(graph.variables)
        self.outcome = outcome
        self.models = {}
        for j, v in enumerate(self.variables):
            parents = graph.parents(v) + ([v] if v in graph.self_lags else [])
            idx = [self.variables.index(p) for p in parents]
            X, y = prev[:, idx], curr[:, j]
            self.models[v] = self._fit(v, parents, X, y, v in binary)

    @staticmethod
    def _fit(name, parents, X, y, binary):
        if binary:
            if X.shape[1] == 0:
                rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
                return NodeModel(name, [], True, float(np.log(rate / (1 - rate))), np.zeros(0))
            mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
            A = np.column_stack([np.ones(len(y)), (X - mu) / sd])
            beta = logit_fit(A, y)
            coefs = beta[1:] / sd
            return NodeModel(name, parents, True, float(beta[0] - np.sum(coefs * mu)), coefs)
        A = np.column_stack([np.ones(len(y)), X])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        return NodeModel(name, parents, False, float(beta[0]), beta[1:], resid)

    def forecast(self, state: dict, horizon: int = 60, n_paths: int = 300, do: dict | None = None,
                 seed: int = 0) -> Forecast:
        """Simulate `horizon` minutes ahead from `state`.

        `do` maps variables to multipliers held for the whole horizon, e.g.
        {"load": 0.93} means "run the line at 93% of what it would otherwise do".
        The same random numbers are reused for every call with the same seed,
        so differences between scenarios come from the intervention alone.
        """
        do = do or {}
        rng = np.random.default_rng(seed)
        cur = {v: np.full(n_paths, float(state[v])) for v in self.variables}
        natural = {v: cur[v].copy() for v in do}
        survival = np.ones(n_paths)
        rows = []
        for _ in range(horizon):
            new, new_natural, hazard = {}, {}, None
            for v in self.variables:
                m = self.models[v]
                cols = [natural[p] if (p == v and v in do) else cur[p] for p in m.parents]
                lin = m.linear(cols)
                if m.binary:
                    prob = np.broadcast_to(_sigmoid(lin), (n_paths,))
                    value = (rng.random(n_paths) < prob).astype(float)
                    if v == self.outcome:
                        hazard = prob
                else:
                    value = lin + m.residuals[rng.integers(0, len(m.residuals), n_paths)]
                if v in do:
                    new_natural[v] = value
                    value = value * do[v]
                new[v] = value
            survival = survival * (1 - hazard)
            cur, natural = new, {**natural, **new_natural}
            rows.append({v: float(cur[v].mean()) for v in self.variables})
        path_risk = 1 - survival
        return Forecast(risk=float(path_risk.mean()), path_risk=path_risk,
                        trajectory=pd.DataFrame(rows, index=pd.RangeIndex(1, horizon + 1, name="minute")))


class TwinEnsemble:
    """Twins refitted on bootstrap resamples, each with its own discovered graph.

    Spreading predictions over the ensemble captures uncertainty about both
    the graph's shape and the strength of each link.
    """

    def __init__(self, twins: list[CausalTwin]):
        self.twins = twins

    def risks(self, state, do=None, horizon=60, n_paths=150, seed=0):
        return np.array([t.forecast(state, horizon, n_paths, do, seed + i).risk for i, t in enumerate(self.twins)])

    def interval(self, state, do=None, level=0.9, **kwargs):
        r = self.risks(state, do, **kwargs)
        lo, hi = np.quantile(r, [(1 - level) / 2, 1 - (1 - level) / 2])
        return float(lo), float(hi), r
