"""Functional alignment of pure vectors for three- and four-way data."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .functional import PeakDictionary, integration_weights, peak_shape


def spectral_design(spectra):
    """Stack per-component outer products across aligned spectral modes."""
    factors = [np.asarray(factor, dtype=float) for factor in spectra]
    if (
        not factors
        or len(factors) > 2
        or any(factor.ndim != 2 or not np.isfinite(factor).all() for factor in factors)
    ):
        raise ValueError(
            "Supply one or two finite spectral matrices (components, channels)"
        )
    count = factors[0].shape[0]
    if count < 1 or any(
        factor.shape[0] != count or factor.shape[1] < 1 for factor in factors
    ):
        raise ValueError("Spectral modes must share a positive component count")
    design = factors[0]
    for factor in factors[1:]:
        design = np.einsum("fi,fj->fij", design, factor).reshape(count, -1)
    return design.T.copy(), tuple(factor.shape[1] for factor in factors)


@dataclass
class AlignmentResult:
    """Aligned tensor, extracted profiles and peak descriptors."""

    aligned: np.ndarray
    aligned_profiles: np.ndarray
    estimated_profiles: np.ndarray
    areas: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    relative_residual: float


class FAPV:
    """FAPV alignment with reusable calibration references.

    Tensor order is (sample, spectral[, spectral], retention). Known pure
    spectral matrices have components in rows. Reference profiles are learned
    exclusively during fit; transform never changes them.
    """

    def __init__(
        self,
        *,
        family="gaussian",
        shape="functional",
        area_mode="projection",
        nonnegative=True,
        centers=None,
        widths=None,
        reference_width=None,
        n_analytes=None,
        remove_interferents=False,
        ridge=0.0,
        refine_peaks=True,
    ):
        if (
            shape not in {"functional", "original"}
            or area_mode not in {"projection", "integral", "peak"}
            or not np.isfinite(ridge)
            or ridge < 0
        ):
            raise ValueError("Invalid FAPV configuration")
        self.family, self.shape, self.area_mode = family, shape, area_mode
        self.nonnegative = bool(nonnegative)
        self.centers, self.widths = centers, widths
        self.reference_width = reference_width
        self.n_analytes, self.remove_interferents = (
            n_analytes,
            bool(remove_interferents),
        )
        self.ridge = float(ridge)
        self.refine_peaks = bool(refine_peaks)
        self._fitted = False

    def _validate_data(self, data):
        data = np.asarray(data, dtype=float)
        if (
            data.ndim != len(self.spectral_shape_) + 2
            or tuple(data.shape[1:-1]) != self.spectral_shape_
            or data.shape[-1] != len(self.time_)
            or len(data) < 1
            or not np.isfinite(data).all()
        ):
            raise ValueError(
                "Data shape does not match fitted spectral and retention modes"
            )
        return data

    def _extract(self, data):
        data = self._validate_data(data)
        flat = data.reshape(len(data), -1, data.shape[-1])
        profiles = np.einsum("kp,npt->nkt", self._inverse, flat, optimize=True)
        if self.nonnegative:
            for sample, time in np.argwhere(np.any(profiles < 0, axis=1)):
                target = flat[sample, :, time]
                if self.ridge:
                    target = np.r_[target, np.zeros(self.design_.shape[1])]
                profiles[sample, :, time] = nnls(self._solve_design, target)[0]
        return profiles

    def _coefficient(self, profiles, fits):
        if self.area_mode == "projection":
            return fits.coefficient
        if self.area_mode == "peak":
            if self.nonnegative:
                return profiles.max(axis=-1)
            index = np.argmax(np.abs(profiles), axis=-1)
            return np.take_along_axis(profiles, index[..., None], axis=-1)[..., 0]
        return profiles @ self.integration_weights_

    def fit(self, data, spectra, retention_time=None):
        """Estimate calibration-only reference retention profiles."""
        self._fitted = False
        data = np.asarray(data, dtype=float)
        if data.ndim not in (3, 4):
            raise ValueError("Expected a three- or four-way data tensor")
        self.design_, self.spectral_shape_ = spectral_design(spectra)
        self.time_ = (
            np.arange(data.shape[-1], dtype=float)
            if retention_time is None
            else np.asarray(retention_time, dtype=float).copy()
        )
        self.integration_weights_ = integration_weights(self.time_)
        n_components = self.design_.shape[1]
        self.n_analytes_ = n_components if self.n_analytes is None else self.n_analytes
        if (
            not isinstance(self.n_analytes_, (int, np.integer))
            or not 1 <= self.n_analytes_ <= n_components
        ):
            raise ValueError("n_analytes must be between one and the component count")
        if np.linalg.matrix_rank(self.design_) < n_components and self.ridge == 0:
            raise ValueError(
                "Spectral design is rank-deficient; provide identifiable profiles or positive ridge"
            )
        self.condition_number_ = float(np.linalg.cond(self.design_))
        self._solve_design = (
            np.vstack((self.design_, np.sqrt(self.ridge) * np.eye(n_components)))
            if self.ridge
            else self.design_
        )
        self._inverse = np.linalg.pinv(self._solve_design)[:, : self.design_.shape[0]]
        self.dictionary_ = PeakDictionary(
            self.time_, self.centers, self.widths, family=self.family
        )
        profiles = self._extract(data)
        fits = self.dictionary_.fit(
            profiles, nonnegative=self.nonnegative, refine=self.refine_peaks
        )
        coefficients = self._coefficient(profiles, fits)
        reference_centers = []
        reference_widths = []
        references = []
        retained = self.n_analytes_ if self.remove_interferents else n_components
        for component in range(n_components):
            magnitude = np.abs(coefficients[:, component])
            present = magnitude > max(1e-12, magnitude.max() * 1e-5)
            if not np.any(present):
                if component < retained:
                    raise ValueError(
                        f"Component {component} absent from calibration; provide calibration containing it or remove interferents"
                    )
                reference_centers.append(np.median(self.time_))
                reference_widths.append(np.median(self.dictionary_.widths))
                references.append(np.zeros(len(self.time_)))
                continue
            center = float(np.median(fits.center[present, component]))
            width = float(np.median(fits.width[present, component]))
            if self.reference_width is not None:
                width = float(
                    np.broadcast_to(self.reference_width, (n_components,))[component]
                )
            reference = peak_shape(self.time_, center, width, self.family)
            if self.shape == "original":
                # Move each measured pure profile into the calibration
                # reference coordinate system before averaging its shape.
                warped = []
                for index in np.flatnonzero(present):
                    source = (
                        fits.center[index, component]
                        + (self.time_ - center) * fits.width[index, component] / width
                    )
                    profile = np.interp(
                        source, self.time_, profiles[index, component], left=0, right=0
                    )
                    norm = profile @ self.integration_weights_
                    if abs(norm) > 1e-12:
                        warped.append(profile / norm)
                if warped:
                    reference = np.mean(warped, axis=0)
                    reference /= reference @ self.integration_weights_
            if self.area_mode == "peak":
                reference /= np.max(reference)
            if component >= retained:
                reference = np.zeros_like(reference)
            reference_centers.append(center)
            reference_widths.append(width)
            references.append(reference)
        self.reference_centers_ = np.asarray(reference_centers)
        self.reference_widths_ = np.asarray(reference_widths)
        self.reference_profiles_ = np.asarray(references)
        self._fitted = True
        return self

    def transform(self, data):
        """Apply the frozen retention references to independent samples."""
        if not self._fitted:
            raise ValueError("Fit FAPV before transforming data")
        data = self._validate_data(data)
        profiles = self._extract(data)
        fits = self.dictionary_.fit(
            profiles, nonnegative=self.nonnegative, refine=self.refine_peaks
        )
        coefficients = self._coefficient(profiles, fits)
        aligned_profiles = (
            coefficients[..., None] * self.reference_profiles_[None, :, :]
        )
        aligned = np.einsum(
            "pk,nkt->npt", self.design_, aligned_profiles, optimize=True
        ).reshape(data.shape)
        estimated = np.einsum("pk,nkt->npt", self.design_, profiles, optimize=True)
        residual = np.linalg.norm(data.reshape(estimated.shape) - estimated) / max(
            np.linalg.norm(data), 1e-15
        )
        return AlignmentResult(
            aligned,
            aligned_profiles,
            profiles,
            coefficients,
            fits.center,
            fits.width,
            float(residual),
        )

    def fit_transform(self, data, spectra, retention_time=None):
        """Fit and align a calibration tensor."""
        return self.fit(data, spectra, retention_time).transform(data)
