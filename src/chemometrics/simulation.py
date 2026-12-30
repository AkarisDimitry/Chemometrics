"""Seeded chromatographic tensors with independently warped pure profiles."""

from dataclasses import dataclass

import numpy as np

from .fapv import spectral_design
from .functional import peak_shape


@dataclass
class ChromatographicData:
    """Synthetic tensor with ground-truth factors and calibration partition."""

    tensor: np.ndarray
    reference_tensor: np.ndarray
    spectra: tuple
    retention_time: np.ndarray
    profiles: np.ndarray
    concentrations: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    calibration_count: int
    analytes: int


def generate_chromatograms(
    *,
    samples=48,
    analytes=3,
    interferents=0,
    spectral_sizes=(24, 18),
    time_points=180,
    calibration_count=32,
    shift=0.05,
    warp=0.25,
    overlap=0.7,
    noise=0.003,
    seed=42,
):
    """Generate nonnegative three/four-way data with retention shifts and overlap."""
    if (
        not all(
            isinstance(value, (int, np.integer))
            for value in [
                samples,
                analytes,
                interferents,
                time_points,
                calibration_count,
                *spectral_sizes,
            ]
        )
        or not 1 <= calibration_count < samples
        or analytes < 1
        or interferents < 0
        or time_points < 10
        or len(spectral_sizes) not in (1, 2)
        or min(spectral_sizes) < 3
        or not np.isfinite([shift, warp, overlap, noise]).all()
        or min(shift, warp, overlap, noise) < 0
        or overlap >= 1
    ):
        raise ValueError("Invalid synthetic chromatographic parameters")
    rng = np.random.default_rng(seed)
    count = analytes + interferents
    time = np.linspace(0, 1, time_points)
    spectra = []
    for index, size in enumerate(spectral_sizes):
        wavelength = np.linspace(0, 1, size)
        component_centers = np.linspace(0.22, 0.78, count)
        if index == 1:
            component_centers = component_centers[::-1]
        raw = np.exp(-0.5 * ((wavelength - component_centers[:, None]) / 0.12) ** 2)
        common = np.exp(-0.5 * ((wavelength - 0.5) / 0.20) ** 2)
        spectra.append((1 - overlap) * raw + overlap * common)
    concentrations = rng.uniform(0.4, 1.8, (samples, count))
    concentrations[:calibration_count, analytes:] = 0
    nominal_centers = np.linspace(0.35, 0.65, count)
    nominal_widths = np.linspace(0.035, 0.06, count)
    centers = np.clip(
        nominal_centers + rng.normal(0, shift, (samples, count)), 0.10, 0.90
    )
    widths = nominal_widths * np.exp(rng.normal(0, warp, (samples, count)))
    profiles = peak_shape(time, centers, widths) * concentrations[..., None]
    reference = (
        peak_shape(time, nominal_centers, nominal_widths) * concentrations[..., None]
    )
    design, shape = spectral_design(spectra)
    tensor = np.einsum("pk,nkt->npt", design, profiles, optimize=True).reshape(
        samples, *shape, time_points
    )
    reference_tensor = np.einsum(
        "pk,nkt->npt", design, reference, optimize=True
    ).reshape(tensor.shape)
    tensor += rng.normal(0, noise * tensor.max(), tensor.shape)
    return ChromatographicData(
        tensor,
        reference_tensor,
        tuple(spectra),
        time,
        profiles,
        concentrations,
        centers,
        widths,
        calibration_count,
        analytes,
    )
