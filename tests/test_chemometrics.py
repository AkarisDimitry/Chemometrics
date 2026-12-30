import importlib.util
import unittest

import numpy as np

from alig import FAPV21, FAPV32
from chemometrics import (
    FAPV,
    Calibration,
    PeakDictionary,
    align_shifts,
    correlation_optimized_warping,
    generate_chromatograms,
    mcr_als,
    parafac,
    parafac2,
    peak_shape,
    rmse,
)


class ChemometricsTests(unittest.TestCase):
    def test_peak_fit(self):
        x = np.linspace(0, 1, 150)
        basis = PeakDictionary(x, centers=[0.3, 0.5, 0.7], widths=[0.04, 0.06])
        signal = 2.4 * peak_shape(x, 0.5, 0.04)
        fit = basis.fit(signal)
        self.assertAlmostEqual(fit.center, 0.5)
        self.assertAlmostEqual(fit.width, 0.04)
        self.assertAlmostEqual(fit.coefficient, 2.4)
        for family in ["gaussian", "lorentzian", "rayleigh", "gig"]:
            self.assertTrue(np.isfinite(peak_shape(x, 0.5, 0.06, family)).all())

    def test_fapv_reference_is_frozen_and_area_preserved(self):
        for sizes in [(18,), (18, 12)]:
            data = generate_chromatograms(
                samples=20,
                analytes=2,
                interferents=1,
                spectral_sizes=sizes,
                time_points=100,
                calibration_count=12,
                noise=0,
                seed=7,
                overlap=0.4,
            )
            n = data.calibration_count
            model = FAPV(
                area_mode="integral", n_analytes=2, remove_interferents=True
            ).fit(data.tensor[:n], data.spectra, data.retention_time)
            references = model.reference_centers_.copy()
            result = model.transform(data.tensor[n:])
            np.testing.assert_allclose(result.areas, data.concentrations[n:], atol=1e-9)
            np.testing.assert_allclose(
                result.aligned_profiles[:, :2] @ model.integration_weights_,
                result.areas[:, :2],
                atol=1e-9,
            )
            np.testing.assert_array_equal(result.aligned_profiles[:, 2], 0)
            np.testing.assert_array_equal(model.reference_centers_, references)
            self.assertLess(result.relative_residual, 1e-10)

    def test_calibration_heldout(self):
        data = generate_chromatograms(
            samples=24, analytes=2, calibration_count=16, noise=0.0001, overlap=0.4
        )
        aligned = (
            FAPV(area_mode="integral")
            .fit(data.tensor[:16], data.spectra, data.retention_time)
            .transform(data.tensor)
        )
        model = Calibration().fit(aligned.areas[:16], data.concentrations[:16])
        self.assertLess(
            np.max(rmse(data.concentrations[16:], model.predict(aligned.areas[16:]))),
            0.02,
        )

    def test_shift_and_cow(self):
        x = np.arange(100)
        reference = np.exp(-(((x - 45) / 8) ** 2))
        shifted = np.exp(-(((x - 53) / 8) ** 2))
        aligned, lag = align_shifts([shifted], reference, max_shift=12)
        self.assertEqual(lag[0, 0], -8)
        self.assertLess(np.linalg.norm(aligned[0] - reference), 0.01)
        warped, _ = correlation_optimized_warping(
            shifted, reference, segment_length=20, slack=10
        )
        self.assertLess(
            np.linalg.norm(warped - reference), np.linalg.norm(shifted - reference)
        )

    def test_mcr(self):
        rng = np.random.default_rng(1)
        c = rng.uniform(0.2, 1, (18, 2))
        s = rng.uniform(0.2, 1, (2, 12))
        result = mcr_als(c @ s, 2, initial_spectra=s)
        self.assertLess(result.errors[-1], 1e-9)

    def test_tensor_decomposition(self):
        if importlib.util.find_spec("tensorly") is None:
            self.skipTest("TensorLy unavailable")
        from tensorly.cp_tensor import cp_to_tensor
        from tensorly.parafac2_tensor import parafac2_to_slices

        rng = np.random.default_rng(5)
        factors = [rng.uniform(0.1, 1, (dimension, 2)) for dimension in [8, 7, 6]]
        tensor = cp_to_tensor((np.ones(2), factors))
        cp, errors = parafac(tensor, 2, max_iter=300)
        self.assertLess(
            np.linalg.norm(cp_to_tensor(cp) - tensor) / np.linalg.norm(tensor), 0.02
        )
        slices = [
            rng.normal(size=(dimension, 2)) @ factors[2].T for dimension in [8, 10, 12]
        ]
        decomposition, errors = parafac2(slices, 2, max_iter=50)
        self.assertEqual(
            [item.shape for item in parafac2_to_slices(decomposition)],
            [item.shape for item in slices],
        )

    def test_legacy_fapv(self):
        for sizes, legacy in [((12,), FAPV21), ((12, 10), FAPV32)]:
            data = generate_chromatograms(
                samples=10,
                analytes=2,
                spectral_sizes=sizes,
                time_points=80,
                calibration_count=6,
                noise=0,
            )
            model = legacy()
            model.import_data_dict(
                {"D": data.tensor, "S": list(data.spectra), "Nc": 6, "Na": 2, "Ni": 0}
            )
            da, la, profiles = model.aling(area="sum")
            self.assertEqual(da.shape, data.tensor.shape)
            self.assertEqual(la.shape, profiles.shape)


if __name__ == "__main__":
    unittest.main()
