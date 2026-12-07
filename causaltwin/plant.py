"""Simulated motor-and-cooling plant that serves as the ground truth.

Every quantity is updated once per minute from the previous minute, so the
true cause-and-effect graph is known exactly. The plant also emits the raw,
messy inputs a real deployment sees: a 1-minute historian export with gaps,
a 5-minute weather feed and an irregular event log.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MINUTES_PER_DAY = 1440
START_TIME = pd.Timestamp("2026-11-20 15:00")  # day boundaries fall at 15:00, the hottest hour

SENSORS = ["ambient_temp", "load", "coolant_flow", "motor_temp",
           "vibration", "cabinet_temp", "line_voltage"]
VARIABLES = SENSORS + ["pump_fault", "failure"]
BINARY = ("pump_fault", "failure")
OUTCOME = "failure"

BASE_EDGES = frozenset({
    ("ambient_temp", "motor_temp"),
    ("load", "motor_temp"),
    ("coolant_flow", "motor_temp"),
    ("pump_fault", "coolant_flow"),
    ("motor_temp", "vibration"),
    ("ambient_temp", "cabinet_temp"),
    ("motor_temp", "failure"),
})
# After the pump wears out, high load starves the coolant loop.
DEGRADED_EDGES = BASE_EDGES | {("load", "coolant_flow")}


def true_edges(degraded: bool) -> frozenset:
    return DEGRADED_EDGES if degraded else BASE_EDGES


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def failure_hazard(motor_temp):
    """Chance of a trip in the next minute for a given motor temperature."""
    return sigmoid(-4.4 + 0.28 * (motor_temp - 65.0))


def ambient_profile(minute):
    return 28.0 + 6.0 * np.cos(2 * np.pi * np.asarray(minute) / MINUTES_PER_DAY)


@dataclass
class PlantConfig:
    days: float = 14.0
    degrade_day: float | None = 10.0      # pump degradation starts here (None = never)
    incidents: tuple = ((8.0, 68.0), (14.0, 64.0))  # (day the incident peaks, line load in %)
    fault_start_prob: float = 1 / 240
    fault_end_prob: float = 1 / 75
    dropout_rate: float = 0.002
    weather_every: int = 5
    seed: int = 7


@dataclass
class PlantRun:
    truth: pd.DataFrame                   # true per-minute state, incl. hidden columns
    raw: dict = field(default_factory=dict)
    config: PlantConfig = None

    def degraded_at(self, minute: int) -> bool:
        d = self.config.degrade_day
        return d is not None and minute >= d * MINUTES_PER_DAY


class Plant:
    """Vectorised plant dynamics: every array holds one value per simulated path."""

    def __init__(self, config: PlantConfig | None = None):
        self.config = config or PlantConfig()

    def step(self, prev, minute, rng, degraded, do=None, natural=None):
        """Advance one minute.

        `do` maps a variable to a multiplier applied to its natural value
        (e.g. {"load": 0.93} keeps the line at 93% of what it would have run).
        `natural` carries the un-intervened values of those variables.
        """
        do = do or {}
        natural = natural or {}
        n = prev["load"].shape[0]
        cfg = self.config

        def own(v):
            return natural[v] if v in do else prev[v]

        nat = {}
        weather = 0.998 * prev["_weather"] + rng.normal(0, 0.05, n)
        nat["ambient_temp"] = ambient_profile(minute) + weather

        jumps = (rng.random(n) < 0.004) * rng.normal(0, 10, n)
        nat["load"] = np.clip(62 + 0.995 * (own("load") - 62) + rng.normal(0, 0.6, n) + jumps, 20, 100)

        target = 50 * (1 - 0.35 * prev["pump_fault"])
        if degraded:
            target = target - 0.35 * (prev["load"] - 62)
        nat["coolant_flow"] = own("coolant_flow") + 0.3 * (target - own("coolant_flow")) + rng.normal(0, 0.6, n)

        eq_temp = 31 + 0.9 * prev["ambient_temp"] + 0.6 * prev["load"] - 1.0 * prev["coolant_flow"]
        nat["motor_temp"] = own("motor_temp") + 0.12 * (eq_temp - own("motor_temp")) + rng.normal(0, 0.25, n)

        nat["vibration"] = own("vibration") + 0.5 * (0.12 * prev["motor_temp"] - own("vibration")) + rng.normal(0, 0.45, n)
        nat["cabinet_temp"] = own("cabinet_temp") + 0.2 * (6 + prev["ambient_temp"] - own("cabinet_temp")) + rng.normal(0, 0.2, n)
        nat["line_voltage"] = 230 + 0.9 * (own("line_voltage") - 230) + rng.normal(0, 0.8, n)

        u = rng.random(n)
        stays = prev["pump_fault"] * (u > cfg.fault_end_prob)
        starts = (1 - prev["pump_fault"]) * (u < cfg.fault_start_prob)
        nat["pump_fault"] = (stays + starts).astype(float)

        hazard = failure_hazard(prev["motor_temp"])
        nat["failure"] = (rng.random(n) < hazard).astype(float)

        new = {v: (nat[v] * do[v] if v in do else nat[v]) for v in VARIABLES}
        new["_weather"] = weather
        new["_hazard"] = hazard
        new_natural = {v: nat[v] for v in do}
        return new, new_natural

    def initial_state(self, n=1):
        s = {"ambient_temp": 34.0, "load": 62.0, "coolant_flow": 50.0, "motor_temp": 47.0,
             "vibration": 5.6, "cabinet_temp": 40.0, "line_voltage": 230.0,
             "pump_fault": 0.0, "failure": 0.0, "_weather": 0.0}
        return {k: np.full(n, v, dtype=float) for k, v in s.items()}

    def simulate(self) -> PlantRun:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        total = int(cfg.days * MINUTES_PER_DAY)
        state = self.initial_state()
        # Staged incidents: a sustained demand spike, then the coolant pump trips.
        forced_load, forced_fault = {}, set()
        for day, level in cfg.incidents:
            end = int(day * MINUTES_PER_DAY)
            for t in range(end - 150, end):
                forced_load[t] = level
            forced_fault.update(range(end - 45, end))

        cols = VARIABLES + ["_weather", "_hazard"]
        out = np.empty((total, len(cols)))
        for t in range(total):
            degraded = cfg.degrade_day is not None and t >= cfg.degrade_day * MINUTES_PER_DAY
            state, _ = self.step(state, t, rng, degraded)
            if t in forced_load:
                state["load"][:] = forced_load[t] + rng.normal(0, 0.6)
            if t in forced_fault:
                state["pump_fault"][:] = 1.0
            out[t] = [state[c][0] for c in cols]

        index = pd.date_range(START_TIME, periods=total, freq="1min")
        truth = pd.DataFrame(out, index=index, columns=cols)
        truth["minute"] = np.arange(total)
        run = PlantRun(truth=truth, config=cfg)
        run.raw = self._raw_feeds(truth, rng)
        return run

    def _raw_feeds(self, truth, rng):
        cfg = self.config
        hist_cols = ["load", "coolant_flow", "motor_temp", "vibration", "cabinet_temp", "line_voltage"]
        historian = truth[hist_cols].round(2)
        historian = historian.mask(rng.random(historian.shape) < cfg.dropout_rate)
        historian = historian.rename_axis("timestamp").reset_index()

        weather = truth["ambient_temp"].iloc[::cfg.weather_every].round(1)
        weather = weather.rename_axis("timestamp").reset_index()

        events = []
        fault = truth["pump_fault"].to_numpy()
        change = np.flatnonzero(np.diff(fault, prepend=0.0))
        for i in change:
            kind = "pump_fault_start" if fault[i] == 1 else "pump_fault_end"
            events.append((truth.index[i] + pd.Timedelta(seconds=int(rng.integers(0, 60))), kind))
        for i in np.flatnonzero(truth["failure"].to_numpy() == 1):
            events.append((truth.index[i] + pd.Timedelta(seconds=int(rng.integers(0, 60))), "trip"))
        events = pd.DataFrame(events, columns=["timestamp", "event"]).sort_values("timestamp")
        return {"historian": historian, "weather": weather, "events": events.reset_index(drop=True)}

    def true_risk(self, run: PlantRun, minute: int, do=None, horizon=60, n_paths=800, seed=11):
        """Monte Carlo risk of at least one trip in the next `horizon` minutes, from the true state."""
        row = run.truth.iloc[minute]
        state = {c: np.full(n_paths, float(row[c])) for c in VARIABLES + ["_weather"]}
        natural = {v: state[v].copy() for v in (do or {})}
        rng = np.random.default_rng(seed)
        survival = np.ones(n_paths)
        for k in range(1, horizon + 1):
            t = minute + k
            state, natural = self.step(state, t, rng, run.degraded_at(t), do=do, natural=natural)
            survival *= 1 - state["_hazard"]
        return float(np.mean(1 - survival))
