"""Small model-averaging helper (importable, so that fitted ensembles pickle cleanly)."""

from __future__ import annotations

import numpy as np


class AveragedClassifier:
    """Mean of the class probabilities of several independently fitted models."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)
