"""Normalized functional peak spaces and batched projection."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def integration_weights(x):
    """Trapezoidal integration weights on a strictly increasing grid."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("A finite, strictly increasing grid is required")
    dx = np.diff(x)
    return np.r_[dx[0] / 2, (dx[:-1] + dx[1:]) / 2, dx[-1] / 2]


def peak_shape(x, center, width, family="gaussian"):
    """Evaluate a unit-area Gaussian, Lorentzian, Rayleigh or GIG peak."""
    x = np.asarray(x, dtype=float)
    weights = integration_weights(x)
    center, width = np.asarray(center, dtype=float), np.asarray(width, dtype=float)
    if (
        not np.isfinite(center).all()
        or not np.isfinite(width).all()
        or np.any(width <= 0)
    ):
        raise ValueError("Peak centers must be finite and widths positive")
    z = (x - center[..., None]) / width[..., None]
    if family == "gaussian":
        shape = np.exp(-0.5 * z**2)
    elif family == "lorentzian":
        shape = 1 / (1 + z**2)
    elif family == "rayleigh":
        positive = np.maximum(z + 1, 0)
        shape = positive * np.exp(-0.5 * positive**2)
    elif family == "gig":
        # Shape parameters match the original default GIG family; scale and
        # translation place the mode at the requested retention coordinate.
        a, b, p = 2.0, 1.0, -1.0
        mode = (p - 1 + np.sqrt((p - 1) ** 2 + a * b)) / a
        positive = z + mode
        safe = np.maximum(positive, 1e-15)
        log_density = (p - 1) * np.log(safe) - 0.5 * (a * safe + b / safe)
        log_density = np.where(positive > 0, log_density, -np.inf)
        maximum = np.max(log_density, axis=-1, keepdims=True)
        shape = np.exp(log_density - np.where(np.isfinite(maximum), maximum, 0))
    else:
        raise ValueError("Unknown functional family")
    integral = np.sum(shape * weights, axis=-1, keepdims=True)
    if np.any(integral <= 0):
        raise ValueError("A peak has no support on the supplied grid")
    return shape / integral


@dataclass
class PeakFits:
    """Maximum-projection peak parameters and reconstructed profiles."""

    center: np.ndarray
    width: np.ndarray
    coefficient: np.ndarray
    reconstruction: np.ndarray
    correlation: np.ndarray


class PeakDictionary:
    """Cached functional dictionary shared across chromatographic samples."""

    def __init__(self, x, centers=None, widths=None, *, family="gaussian"):
        self.x = np.asarray(x, dtype=float).copy()
        self.weights = integration_weights(self.x)
        span = self.x[-1] - self.x[0]
        self.centers = np.asarray(
            np.linspace(self.x[0], self.x[-1], 65) if centers is None else centers,
            dtype=float,
        )
        self.widths = np.asarray(
            np.geomspace(max(np.min(np.diff(self.x)), span / 300), span * 0.2, 16)
            if widths is None
            else widths,
            dtype=float,
        )
        if (
            self.centers.ndim != 1
            or self.widths.ndim != 1
            or not len(self.centers)
            or not len(self.widths)
        ):
            raise ValueError("Center and width ranges must be nonempty vectors")
        self.family = family
        center, width = np.meshgrid(self.centers, self.widths, indexing="ij")
        self.parameters = np.column_stack((center.ravel(), width.ravel()))
        # Skewed candidates near a boundary may have negligible support; their
        # sampled PDFs still have valid normalization because the mode is real.
        self.templates = peak_shape(
            self.x, self.parameters[:, 0], self.parameters[:, 1], family
        )
        self.sqrt_weights = np.sqrt(self.weights)
        weighted = self.templates * self.sqrt_weights
        self.norm = np.linalg.norm(weighted, axis=1)
        self.normalized = weighted / self.norm[:, None]

    def fit(self, profiles, *, nonnegative=True, refine=False):
        """Fit profiles by batched projection with optional bounded local refinement."""
        profiles = np.asarray(profiles, dtype=float)
        if (
            profiles.ndim < 1
            or profiles.shape[-1] != len(self.x)
            or not np.isfinite(profiles).all()
        ):
            raise ValueError("Profiles must end with the retention grid dimension")
        flat = profiles.reshape(-1, len(self.x))
        chosen = []
        coefficients = []
        scores = []
        for start in range(0, len(flat), 256):
            batch = flat[start : start + 256] * self.sqrt_weights
            projections = batch @ self.normalized.T
            objective = projections if nonnegative else np.abs(projections)
            index = np.argmax(objective, axis=1)
            projection = projections[np.arange(len(batch)), index]
            coefficient = projection / self.norm[index]
            if nonnegative:
                coefficient = np.maximum(coefficient, 0)
            correlation = np.divide(
                projection,
                np.linalg.norm(batch, axis=1),
                out=np.zeros_like(projection),
                where=np.linalg.norm(batch, axis=1) > 1e-15,
            )
            chosen.extend(index)
            coefficients.extend(coefficient)
            scores.extend(correlation)
        chosen = np.asarray(chosen, dtype=int)
        coefficients = np.asarray(coefficients)
        parameters = self.parameters[chosen].copy()
        templates = self.templates[chosen].copy()
        scores = np.asarray(scores)
        lower = self.parameters.min(axis=0)
        upper = self.parameters.max(axis=0)
        if refine and np.all(lower < upper):
            for index, profile in enumerate(flat):
                if abs(coefficients[index]) < 1e-10:
                    continue
                weighted_profile = profile * self.sqrt_weights

                def project(parameter):
                    template = peak_shape(self.x, *parameter, self.family)
                    weighted = template * self.sqrt_weights
                    coefficient = (weighted @ weighted_profile) / (weighted @ weighted)
                    if nonnegative:
                        coefficient = max(coefficient, 0)
                    return template, weighted, coefficient

                def residual(parameter):
                    _, weighted, coefficient = project(parameter)
                    return coefficient * weighted - weighted_profile

                fitted = least_squares(
                    residual, parameters[index], bounds=(lower, upper), max_nfev=18
                )
                template, weighted, coefficient = project(fitted.x)
                parameters[index] = fitted.x
                templates[index] = template
                coefficients[index] = coefficient
                scores[index] = (weighted @ weighted_profile) / max(
                    np.linalg.norm(weighted) * np.linalg.norm(weighted_profile), 1e-15
                )
        shape = profiles.shape[:-1]
        return PeakFits(
            parameters[:, 0].reshape(shape),
            parameters[:, 1].reshape(shape),
            coefficients.reshape(shape),
            (coefficients[:, None] * templates).reshape(profiles.shape),
            scores.reshape(shape),
        )

    def decompose(self, profiles, peaks=3, *, nonnegative=True):
        """Matching-pursuit decomposition of multiplet chromatographic profiles."""
        if not isinstance(peaks, (int, np.integer)) or peaks < 1:
            raise ValueError("peaks must be positive")
        residual = np.asarray(profiles, dtype=float).copy()
        fits = []
        for _ in range(peaks):
            fit = self.fit(residual, nonnegative=nonnegative)
            fits.append(fit)
            residual -= fit.reconstruction
        return fits, residual
