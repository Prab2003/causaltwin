"""Turn heterogeneous raw feeds into one aligned, per-minute table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plant import VARIABLES


def align_feeds(historian: pd.DataFrame, weather: pd.DataFrame, events: pd.DataFrame,
                freq: str = "1min", max_gap: int = 5) -> pd.DataFrame:
    """Merge a sensor historian, a slower weather feed and an event log.

    * historian: timestamp + plant sensors, may contain gaps (NaN)
    * weather:   timestamp + ambient_temp, sampled less often
    * events:    timestamp + event in {pump_fault_start, pump_fault_end, trip}

    Only past values are carried forward, so no row ever sees the future.
    """
    hist = historian.set_index("timestamp").sort_index()
    grid = pd.date_range(hist.index.min().floor(freq), hist.index.max().floor(freq), freq=freq)

    frame = hist.reindex(grid).ffill(limit=max_gap)
    amb = weather.set_index("timestamp")["ambient_temp"].sort_index()
    frame["ambient_temp"] = amb.reindex(grid, method="ffill")

    ev = events.copy()
    ev["minute"] = ev["timestamp"].dt.floor(freq)

    fault = pd.Series(np.nan, index=grid)
    for kind, value in (("pump_fault_start", 1.0), ("pump_fault_end", 0.0)):
        stamps = ev.loc[ev["event"] == kind, "minute"]
        fault.loc[fault.index.intersection(stamps)] = value
    frame["pump_fault"] = fault.ffill().fillna(0.0)

    trips = ev.loc[ev["event"] == "trip", "minute"].value_counts()
    frame["failure"] = (trips.reindex(grid).fillna(0) > 0).astype(float)

    frame = frame[VARIABLES].bfill().ffill()
    frame.index.name = "timestamp"
    return frame


def data_quality(historian: pd.DataFrame, weather: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Small report of what came in, shown in the app's data tab."""
    rows = []
    for name, df in (("Plant historian", historian), ("Weather feed", weather)):
        step = df["timestamp"].diff().median()
        missing = float(df.drop(columns="timestamp").isna().mean().mean())
        rows.append({"source": name, "rows": len(df), "sampling": str(step), "missing values": f"{missing:.2%}"})
    rows.append({"source": "Event log", "rows": len(events), "sampling": "irregular",
                 "missing values": "n/a"})
    return pd.DataFrame(rows)
