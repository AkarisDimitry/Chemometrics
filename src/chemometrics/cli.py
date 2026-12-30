"""Run a seeded FAPV and calibration demonstration."""

import argparse

import numpy as np

from .calibration import Calibration, rmse
from .fapv import FAPV
from .simulation import generate_chromatograms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-way", action="store_true")
    parser.add_argument("--output", default="chemometrics_results.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = generate_chromatograms(
        spectral_sizes=(24,) if args.three_way else (24, 18),
        seed=args.seed,
        interferents=1,
    )
    n = data.calibration_count
    model = FAPV(n_analytes=data.analytes, remove_interferents=True).fit(
        data.tensor[:n], data.spectra, data.retention_time
    )
    alignment = model.transform(data.tensor)
    areas = alignment.areas[:, : data.analytes]
    calibration = Calibration().fit(areas[:n], data.concentrations[:n, : data.analytes])
    prediction = calibration.predict(areas[n:])
    np.savez_compressed(
        args.output,
        aligned=alignment.aligned,
        profiles=alignment.aligned_profiles,
        areas=areas,
        prediction=prediction,
        reference=data.concentrations[n:, : data.analytes],
    )
    print("Held-out RMSE:", rmse(data.concentrations[n:, : data.analytes], prediction))


if __name__ == "__main__":
    main()
