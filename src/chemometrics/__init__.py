"""Functional chromatographic alignment and multiway chemometrics."""

from .alignment import align_shifts, correlation_optimized_warping
from .calibration import Calibration, rmse
from .decomposition import MCRResult, mcr_als, parafac, parafac2
from .diagnostics import Selectivity, retention_dispersion, spectral_selectivity
from .fapv import FAPV, AlignmentResult, spectral_design
from .functional import PeakDictionary, PeakFits, peak_shape
from .io import load_samples
from .simulation import ChromatographicData, generate_chromatograms

__all__ = [
    "AlignmentResult",
    "Selectivity",
    "retention_dispersion",
    "spectral_selectivity",
    "Calibration",
    "ChromatographicData",
    "FAPV",
    "MCRResult",
    "PeakDictionary",
    "PeakFits",
    "align_shifts",
    "correlation_optimized_warping",
    "generate_chromatograms",
    "load_samples",
    "mcr_als",
    "parafac",
    "parafac2",
    "peak_shape",
    "rmse",
    "spectral_design",
]
