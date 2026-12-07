"""Time-lagged causal discovery with bootstrap confidence.

For every variable Y we ask: knowing the system one minute ago, does X(t-1)
still help predict Y(t) once the other relevant causes are accounted for?
If yes, X is a candidate direct cause of Y. Time order fixes the arrow's
direction, and conditioning removes links that exist only through a shared
cause or a middle step.

Two testing strategies, chosen per target:
* Continuous sensors (thousands of informative rows): each candidate is
  tested against all other candidates at once.
* Rare on/off events (trips, pump faults): testing against everything has
  almost no power, so we follow the two-stage idea of PCMCI (Runge et al.,
  2019). First shortlist candidates that survive small conditioning sets of
  the strongest rivals, then confirm each survivor against the others.

Assumptions: effects take at least one sampling step, the important
variables are measured, and the system is roughly stable inside one window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import erfc, sqrt

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class EdgeStat:
    coef: float        # effect of a one-standard-deviation change in the cause
    strength: float    # partial correlation, between -1 and 1
    pvalue: float


@dataclass
class CausalGraph:
    variables: list
    edges: dict                       # (cause, effect) -> EdgeStat
    self_lags: set
    confidence: dict = field(default_factory=dict)   # (cause, effect) -> bootstrap frequency

    def parents(self, v):
        return [s for (s, t) in self.edges if t == v]

    def edge_set(self):
        return set(self.edges)

    def to_networkx(self):
        g = nx.DiGraph()
        g.add_nodes_from(self.variables)
        g.add_edges_from(self.edges)
        return g

    def paths(self, source, target):
        g = self.to_networkx()
        if source not in g or target not in g:
            return []
        return list(nx.all_simple_paths(g, source, target))

    def table(self):
        rows = [{"cause": s, "effect": t, "sign": "+" if e.coef > 0 else "-",
                 "strength": round(abs(e.strength), 3),
                 "confidence": round(self.confidence.get((s, t), np.nan), 2),
                 "p_value": e.pvalue}
                for (s, t), e in self.edges.items()]
        return pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)


def lagged_pairs(frame: pd.DataFrame, variables) -> tuple[np.ndarray, np.ndarray]:
    values = frame[list(variables)].to_numpy(dtype=float)
    return values[:-1], values[1:]


def _pvalue(stat):
    return erfc(abs(stat) / sqrt(2))


def ols_tests(X, y):
    """Least squares with HC3 robust t statistics.

    HC3 stays honest when a rare on/off variable (like a trip) is used as a
    predictor, where the usual robust errors are far too optimistic.
    """
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    bread = np.linalg.pinv(A.T @ A)
    beta = bread @ (A.T @ y)
    resid = y - A @ beta
    leverage = np.einsum("ij,jk,ik->i", A, bread, A)
    scaled = resid / np.clip(1 - leverage, 1e-6, None)
    meat = (A * scaled[:, None] ** 2).T @ A
    cov = bread @ meat @ bread
    t = beta / np.sqrt(np.maximum(np.diag(cov), 1e-300))
    return beta[1:], t[1:], n - k - 1


RIDGE = 0.01


def _penalised_loglik(A, y, beta, ridge=RIDGE):
    eta = A @ beta
    return float(np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * ridge * np.sum(beta[1:] ** 2))


def logit_fit(A, y, init=None, ridge=RIDGE, iters=100, tol=1e-9):
    """Logistic regression by Newton's method with a backtracking line search.

    A already contains the intercept column. The small ridge keeps the fit
    stable when sensors move together; the line search guarantees that every
    step improves the fit, which matters when events are rare.
    """
    k = A.shape[1]
    if init is None:
        beta = np.zeros(k)
        rate = np.clip(y.mean(), 1e-4, 1 - 1e-4)
        beta[0] = np.log(rate / (1 - rate))
    else:
        beta = np.array(init, dtype=float)
    pen = np.full(k, ridge)
    pen[0] = 0.0
    obj = _penalised_loglik(A, y, beta, ridge)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ beta, -35, 35)))
        grad = A.T @ (y - p) - pen * beta
        hess = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen) + 1e-10 * np.eye(k)
        step = np.linalg.solve(hess, grad)
        size = 1.0
        while True:
            trial = beta + size * step
            trial_obj = _penalised_loglik(A, y, trial, ridge)
            if trial_obj >= obj - 1e-12 or size < 1e-8:
                break
            size *= 0.5
        beta, improvement, obj = trial, trial_obj - obj, trial_obj
        if np.max(np.abs(size * step)) < tol or abs(improvement) < 1e-10:
            break
    return beta


class _Tester:
    """Conditional-independence tests for one target, with cached fits."""

    def __init__(self, Z, y, binary):
        self.Z, self.y, self.binary = Z, y, binary
        self.n = len(y)
        self._cache = {}

    def _design(self, cols):
        return np.column_stack([np.ones(self.n)] + [self.Z[:, c] for c in cols])

    def _ll(self, cols):
        """Fit quality without the tested variable; reused across tests."""
        key = tuple(sorted(cols))
        if key not in self._cache:
            A = self._design(key)
            self._cache[key] = _penalised_loglik(A, self.y, logit_fit(A, self.y))
        return self._cache[key]

    def test(self, x, given):
        """Signed statistic, p-value, coefficient and degrees of freedom for x."""
        cols = [x] + [g for g in given if g != x]
        if self.binary:
            A = self._design(cols)
            beta = logit_fit(A, self.y)
            lr = max(2 * (_penalised_loglik(A, self.y, beta) - self._ll(cols[1:])), 0.0)
            stat, coef, dof = np.sign(beta[1]) * np.sqrt(lr), beta[1], self.n
        else:
            coef_all, t, dof = ols_tests(self._design(cols)[:, 1:], self.y)
            stat, coef = t[0], coef_all[0]
        return float(stat), _pvalue(stat), float(coef), dof


def _shortlist(tester, cands, pc_alpha, max_cond, keep_best=False):
    """Stage one for rare events: drop candidates that the strongest rivals explain away.

    With keep_best, the candidate that held up best is kept even if every
    candidate was explained away by another (two near-copies of the same
    signal can cancel each other out when events are scarce). Its bootstrap
    confidence then shows how sure we really are.
    """
    score = {c: abs(tester.test(c, [])[0]) for c in cands}
    cands = [c for c in cands if _pvalue(score[c]) < pc_alpha]
    for size in range(1, max_cond + 1):
        if len(cands) <= size:
            break
        ranked = sorted(cands, key=lambda c: -score[c])
        dropped = []
        for c in ranked:
            given = [r for r in ranked if r != c][:size]
            stat, p, _, _ = tester.test(c, given)
            score[c] = min(score[c], abs(stat))
            if p >= pc_alpha:
                dropped.append(c)
        survivors = [c for c in ranked if c not in dropped]
        if not survivors and keep_best:
            survivors = [max(ranked, key=lambda c: score[c])]
        cands = survivors
    return cands


def discover(prev, curr, variables, alpha=0.001, pc_alpha=0.05, max_cond=3,
             exogenous=(), binary=(), sinks=(), sink_alpha=0.01) -> CausalGraph:
    """Find lag-1 causes for every variable.

    exogenous:  variables nothing in the system can affect (e.g. the weather).
    sinks:      outcomes we only explain, never use as causes (e.g. the trip itself).
    sink_alpha: a looser threshold for the outcome, because trips are rare and
                missing their cause would hide every useful intervention.
    """
    variables = list(variables)
    sd = prev.std(axis=0)
    usable = sd > 1e-9
    Z = np.zeros_like(prev)
    Z[:, usable] = (prev[:, usable] - prev[:, usable].mean(axis=0)) / sd[usable]

    edges, self_lags = {}, set()
    for j, target in enumerate(variables):
        y = curr[:, j]
        if y.std() < 1e-9:
            continue
        if target in exogenous:
            cands = [j] if usable[j] else []
        else:
            cands = [i for i in range(len(variables))
                     if usable[i] and (variables[i] not in sinks or i == j)]
        tester = _Tester(Z, y, target in binary)
        if target in binary:
            cands = _shortlist(tester, cands, pc_alpha, max_cond, keep_best=target in sinks)

        threshold = sink_alpha if target in sinks else alpha
        for c in cands:
            stat, p, coef, dof = tester.test(c, [o for o in cands if o != c])
            if p >= threshold:
                continue
            if c == j:
                self_lags.add(target)
            else:
                strength = stat / sqrt(stat * stat + dof)
                edges[(variables[c], target)] = EdgeStat(coef=coef, strength=float(strength), pvalue=p)
    return CausalGraph(variables=variables, edges=edges, self_lags=self_lags)


def block_bootstrap_index(n, block, rng):
    starts = rng.integers(0, max(n - block, 1), size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n]


def discover_with_confidence(prev, curr, variables, n_boot=30, block=120, seed=0, **kwargs):
    """Discover once on all data, then measure how often each edge reappears
    when the data are resampled in blocks (blocks keep the time structure)."""
    graph = discover(prev, curr, variables, **kwargs)
    rng = np.random.default_rng(seed)
    counts, boot_graphs = {}, []
    for _ in range(n_boot):
        idx = block_bootstrap_index(len(prev), block, rng)
        g = discover(prev[idx], curr[idx], variables, **kwargs)
        boot_graphs.append((idx, g))
        for e in g.edges:
            counts[e] = counts.get(e, 0) + 1
    graph.confidence = {e: counts.get(e, 0) / max(n_boot, 1) for e in set(graph.edges) | set(counts)}
    return graph, boot_graphs


def rolling_strengths(frame: pd.DataFrame, variables, window: int, step: int, **kwargs) -> pd.DataFrame:
    """Re-run discovery on a sliding window to watch the graph change over time."""
    rows = []
    for end in range(window, len(frame) + 1, step):
        part = frame.iloc[end - window:end]
        prev, curr = lagged_pairs(part, variables)
        g = discover(prev, curr, variables, **kwargs)
        for (s, t), e in g.edges.items():
            rows.append({"window_end": part.index[-1], "edge": f"{s} → {t}", "strength": abs(e.strength)})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot_table(index="window_end", columns="edge", values="strength", fill_value=0.0)
