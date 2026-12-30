"""Calibration, cross-validation and quantitative error metrics."""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold


def _matrix(data):
    array = np.asarray(data, dtype=float)
    if array.ndim < 2 or not len(array) or not np.isfinite(array).all():
        raise ValueError("Expected finite sample-major data")
    return array.reshape(len(array), -1)


class Calibration:
    """OLS on pure-vector areas or PLS on unfolded multiway measurements."""

    def __init__(self, method="linear", components=3):
        if method not in {"linear", "pls"}:
            raise ValueError("method must be linear or pls")
        self.method, self.components = method, components
        self.model_ = None

    def fit(self, data, concentrations):
        matrix = _matrix(data)
        target = np.asarray(concentrations, dtype=float)
        if len(target) != len(matrix) or not np.isfinite(target).all():
            raise ValueError("Targets must match sample count")
        self.model_ = (
            LinearRegression()
            if self.method == "linear"
            else PLSRegression(
                n_components=min(self.components, matrix.shape[1], len(matrix) - 1)
            )
        )
        self.model_.fit(matrix, target)
        return self

    def predict(self, data):
        if self.model_ is None:
            raise ValueError("Fit calibration first")
        return self.model_.predict(_matrix(data))

    def cross_validate(self, data, concentrations, *, folds=5, seed=42):
        """Return out-of-fold predictions; each fold trains an independent model."""
        matrix = _matrix(data)
        target = np.asarray(concentrations, dtype=float)
        predictions = np.empty_like(target, dtype=float)
        for train, test in KFold(folds, shuffle=True, random_state=seed).split(matrix):
            estimator = Calibration(self.method, self.components).fit(
                matrix[train], target[train]
            )
            prediction = estimator.predict(matrix[test])
            predictions[test] = prediction.reshape(predictions[test].shape)
        return predictions


def rmse(reference, prediction):
    """Root-mean-square error per analyte."""
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    if reference.shape != prediction.shape:
        raise ValueError("Predictions and references must match")
    return np.sqrt(np.mean((reference - prediction) ** 2, axis=0))
