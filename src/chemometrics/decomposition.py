"""Chemometric factorization with MCR-ALS and TensorLy-backed tensor methods."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


@dataclass
class MCRResult:
    """Concentration and spectral factors of an augmented matrix."""

    concentrations: np.ndarray
    spectra: np.ndarray
    errors: np.ndarray

    def reconstruct(self):
        return self.concentrations @ self.spectra


def mcr_als(
    data,
    rank,
    *,
    initial_spectra=None,
    max_iter=200,
    tol=1e-7,
    nonnegative=True,
    seed=42,
):
    """Alternating least squares with optional true NNLS constraints."""
    matrix = np.asarray(data, dtype=float)
    if (
        matrix.ndim != 2
        or not np.isfinite(matrix).all()
        or not isinstance(rank, (int, np.integer))
        or not 1 <= rank <= min(matrix.shape)
        or max_iter < 1
        or tol <= 0
    ):
        raise ValueError("Invalid MCR inputs")
    rng = np.random.default_rng(seed)
    spectra = (
        rng.uniform(0.1, 1, (rank, matrix.shape[1]))
        if initial_spectra is None
        else np.array(initial_spectra, dtype=float, copy=True)
    )
    if spectra.shape != (rank, matrix.shape[1]) or not np.isfinite(spectra).all():
        raise ValueError("Invalid initial spectra")
    if nonnegative and np.any(spectra < 0):
        raise ValueError("Nonnegative MCR requires nonnegative initial spectra")
    errors = []
    norm = max(np.linalg.norm(matrix), 1e-15)
    for _ in range(max_iter):
        if nonnegative:
            concentration = np.asarray([nnls(spectra.T, row)[0] for row in matrix])
            spectra = np.column_stack(
                [nnls(concentration, column)[0] for column in matrix.T]
            )
        else:
            concentration = matrix @ np.linalg.pinv(spectra)
            spectra = np.linalg.pinv(concentration) @ matrix
        scale = np.maximum(np.linalg.norm(spectra, axis=1), 1e-15)
        spectra /= scale[:, None]
        concentration *= scale[None, :]
        error = float(np.linalg.norm(matrix - concentration @ spectra) / norm)
        errors.append(error)
        if len(errors) > 1 and abs(errors[-2] - error) < tol:
            break
    return MCRResult(concentration, spectra, np.asarray(errors))


def parafac(data, rank, *, nonnegative=False, max_iter=200, tol=1e-7, seed=42):
    """Fit CP/PARAFAC using TensorLy ALS or nonnegative HALS."""
    try:
        from tensorly.decomposition import non_negative_parafac_hals
        from tensorly.decomposition import parafac as cp
    except ImportError as exc:
        raise RuntimeError("Install akaris-chemometrics[tensor]") from exc
    array = np.asarray(data, dtype=float)
    if (
        array.ndim < 3
        or not np.isfinite(array).all()
        or not isinstance(rank, (int, np.integer))
        or rank < 1
    ):
        raise ValueError("Invalid tensor or rank")
    if nonnegative and np.any(array < 0):
        raise ValueError("Nonnegative PARAFAC requires nonnegative data")
    algorithm = non_negative_parafac_hals if nonnegative else cp
    return algorithm(
        array,
        rank=rank,
        n_iter_max=max_iter,
        tol=tol,
        random_state=seed,
        init="svd",
        return_errors=True,
        normalize_factors=True,
    )


def parafac2(slices, rank, *, max_iter=200, tol=1e-7, seed=42):
    """Fit PARAFAC2 to slices with equal spectral width and varying row counts."""
    try:
        from tensorly.decomposition import parafac2 as fit
    except ImportError as exc:
        raise RuntimeError("Install akaris-chemometrics[tensor]") from exc
    matrices = [np.asarray(matrix, dtype=float) for matrix in slices]
    if (
        not matrices
        or not isinstance(rank, (int, np.integer))
        or rank < 1
        or any(
            matrix.ndim != 2
            or not np.isfinite(matrix).all()
            or min(matrix.shape) < rank
            for matrix in matrices
        )
        or len({matrix.shape[1] for matrix in matrices}) != 1
    ):
        raise ValueError(
            "PARAFAC2 requires finite matrices with common column dimension"
        )
    return fit(
        matrices,
        rank=rank,
        n_iter_max=max_iter,
        tol=tol,
        random_state=seed,
        init="svd",
        return_errors=True,
        normalize_factors=True,
    )
