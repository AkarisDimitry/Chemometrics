"""Selectivity and retention variability diagnostics."""

from dataclasses import dataclass

import numpy as np

from .fapv import spectral_design


@dataclass
class Selectivity:
    """Singular values and pairwise cosine similarity of pure signatures."""

    rank: int
    condition_number: float
    similarity: np.ndarray
    singular_values: np.ndarray


def spectral_selectivity(spectra):
    """Assess the identifiability of matched multiway spectral signatures."""
    design, _ = spectral_design(spectra)
    norms = np.linalg.norm(design, axis=0)
    if np.any(norms == 0):
        raise ValueError("Zero spectral signatures are unidentifiable")
    normalized = design / norms
    singular = np.linalg.svd(normalized, compute_uv=False)
    return Selectivity(
        int(np.linalg.matrix_rank(normalized)),
        float(np.linalg.cond(normalized)),
        normalized.T @ normalized,
        singular,
    )


def retention_dispersion(centers, widths):
    """Standard deviation of fitted peak centers relative to mean width."""
    centers, widths = np.asarray(centers, dtype=float), np.asarray(widths, dtype=float)
    if (
        centers.ndim != 2
        or centers.shape != widths.shape
        or not np.isfinite(centers).all()
        or not np.isfinite(widths).all()
        or np.any(widths <= 0)
    ):
        raise ValueError(
            "Expected matching sample/component centers and positive widths"
        )
    return centers.std(axis=0) / widths.mean(axis=0)
