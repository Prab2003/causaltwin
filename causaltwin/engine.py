"""Glue: keep the twin up to date on a sliding window and answer questions about 'now'."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .baseline import CorrelationBaseline
from .discovery import discover_with_confidence, lagged_pairs, rolling_strengths
from .plant import BINARY, MINUTES_PER_DAY, OUTCOME, VARIABLES
from .twin import CausalTwin, TwinEnsemble

DISCOVERY_OPTIONS = dict(exogenous=("ambient_temp",), binary=BINARY, sinks=(OUTCOME,))


@dataclass
class EngineConfig:
    window_days: float = 4.0      # how much recent history the twin learns from
    refit_hours: float = 6.0      # how often the twin is rebuilt
    alpha: float = 0.001          # evidence needed to keep a causal link
    n_boot: int = 20              # bootstrap runs for the confidence layer
    horizon: int = 60             # minutes ahead that "risk" refers to


@dataclass
class Snapshot:
    """Everything the twin knows at one moment."""
    now: int
    fit_start: int
    fit_end: int
    graph: object
    twin: CausalTwin
    ensemble: TwinEnsemble
    baseline: CorrelationBaseline
    state: dict
    timestamp: pd.Timestamp


class CausalTwinEngine:
    def __init__(self, frame: pd.DataFrame, config: EngineConfig | None = None, variables=VARIABLES):
        self.frame = frame
        self.config = config or EngineConfig()
        self.variables = list(variables)

    def snapshot(self, now: int) -> Snapshot:
        """Rebuild the twin as it stood at minute `now` (last scheduled refit before it)."""
        cfg = self.config
        refit = int(cfg.refit_hours * 60)
        fit_end = max((now // refit) * refit, int(MINUTES_PER_DAY))
        fit_start = max(0, fit_end - int(cfg.window_days * MINUTES_PER_DAY))
        part = self.frame.iloc[fit_start:fit_end]
        prev, curr = lagged_pairs(part, self.variables)
        graph, boots = discover_with_confidence(prev, curr, self.variables, n_boot=cfg.n_boot,
                                                alpha=cfg.alpha, **DISCOVERY_OPTIONS)
        twin = CausalTwin(graph, prev, curr, binary=BINARY, outcome=OUTCOME)
        ensemble = TwinEnsemble([CausalTwin(g, prev[i], curr[i], binary=BINARY, outcome=OUTCOME)
                                 for i, g in boots])
        baseline = CorrelationBaseline(part, [v for v in self.variables if v != OUTCOME], OUTCOME, cfg.horizon)
        state = self.frame.iloc[now][self.variables].to_dict()
        return Snapshot(now, fit_start, fit_end, graph, twin, ensemble, baseline, state, self.frame.index[now])

    def risk_timeline(self, snap: Snapshot, hours=24, every=20) -> pd.DataFrame:
        """Twin and baseline risk over the hours leading up to `now`."""
        rows = []
        for m in range(max(snap.now - hours * 60, 1), snap.now + 1, every):
            state = self.frame.iloc[m][self.variables].to_dict()
            rows.append({"time": self.frame.index[m],
                         "CausalTwin": snap.twin.forecast(state, self.config.horizon, 200, None, 0).risk,
                         "Correlation model": snap.baseline.risk(state)})
        return pd.DataFrame(rows).set_index("time")

    def graph_history(self, step_hours=12) -> pd.DataFrame:
        cfg = self.config
        return rolling_strengths(self.frame, self.variables, int(cfg.window_days * MINUTES_PER_DAY),
                                 int(step_hours * 60), alpha=cfg.alpha, **DISCOVERY_OPTIONS)
