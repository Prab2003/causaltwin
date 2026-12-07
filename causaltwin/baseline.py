"""The conventional approach: a predictive model with no notion of cause.

It is trained to answer "will the machine trip in the next hour?" from the
current sensor readings, which is how most predictive-maintenance models are
built. Asking it a what-if means editing one input and re-predicting while
every other reading stays frozen; that is exactly where it goes wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance


class CorrelationBaseline:
    def __init__(self, frame: pd.DataFrame, features, outcome="failure", horizon=60, seed=0):
        self.features = list(features)
        self.horizon = horizon
        trips = frame[outcome].to_numpy()
        # 1 if a trip happens in the next `horizon` minutes
        ahead = pd.Series(trips[::-1]).rolling(horizon, min_periods=1).max().to_numpy()[::-1]
        label = np.append(ahead[1:], 0.0)
        X = frame[self.features].to_numpy(dtype=float)
        self.X, self.y = X, label
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                    random_state=seed).fit(X, label)

    def risk(self, state: dict, do: dict | None = None) -> float:
        x = np.array([[state[f] * (do or {}).get(f, 1.0) for f in self.features]])
        return float(self.model.predict_proba(x)[0, 1])

    def importance(self, n_repeats=5, seed=0) -> pd.Series:
        cut = int(len(self.y) * 0.7)
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
        model.fit(self.X[:cut], self.y[:cut])
        result = permutation_importance(model, self.X[cut:], self.y[cut:], n_repeats=n_repeats,
                                        random_state=seed, scoring="roc_auc")
        return pd.Series(result.importances_mean, index=self.features).sort_values(ascending=False)
