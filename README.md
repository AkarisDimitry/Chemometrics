# Chemometrics & FAPV: Multiway Chromatographic Analysis

[![Tests](https://github.com/AkarisDimitry/Chemometrics/actions/workflows/tests.yml/badge.svg)](https://github.com/AkarisDimitry/Chemometrics/actions/workflows/tests.yml)
[![Documentation](https://github.com/AkarisDimitry/Chemometrics/actions/workflows/pages.yml/badge.svg)](https://akarisdimitry.github.io/Chemometrics/)

Unified chemometric algorithms for functional chromatographic alignment,
spectral resolution, tensor decomposition, quantitative calibration and
reproducible synthetic experiments.

The Functional Alignment of Pure Vectors (FAPV) project is integrated here.
Both original Git histories are preserved, and the
[FAPV repository](https://github.com/AkarisDimitry/FAPV_FourWay_Chromatographic_Alignment)
points to this maintained implementation.

![Animated four-way chromatographic analysis](examples/results/fapv_alignment.gif)

The gallery simulates 48 samples with overlapping analytes and a test-only
interferent, resolves the pure profiles, restores retention alignment and
evaluates a calibration model on independent test samples.

## Install

```bash
git clone https://github.com/AkarisDimitry/Chemometrics.git
cd Chemometrics
pip install .
pip install ".[tensor,visualization]"  # optional PARAFAC and plotting tools
```

Python 3.10+, NumPy, SciPy and scikit-learn are required.

## 30-second FAPV example

```python
from chemometrics import FAPV, Calibration, generate_chromatograms, rmse

data = generate_chromatograms(interferents=1)
n = data.calibration_count
model = FAPV(n_analytes=data.analytes, remove_interferents=True)
model.fit(data.tensor[:n], data.spectra, data.retention_time)
result = model.transform(data.tensor)

areas = result.areas[:, :data.analytes]
calibration = Calibration().fit(areas[:n], data.concentrations[:n, :data.analytes])
predicted = calibration.predict(areas[n:])
print(rmse(data.concentrations[n:, :data.analytes], predicted))
```

Three-way data use `(samples, spectral, retention)`; four-way data use
`(samples, spectral1, spectral2, retention)`. Known pure spectra have one
component per row.

## API

| Object | Purpose |
| --- | --- |
| `FAPV`, `AlignmentResult` | Three-/four-way functional alignment and extracted profiles |
| `PeakDictionary`, `peak_shape` | Cached Gaussian, Lorentzian, Rayleigh and GIG bases |
| `align_shifts` | Bounded FFT interval shifting |
| `correlation_optimized_warping` | Continuous dynamic-programming warping |
| `mcr_als` | Multivariate curve resolution with nonnegative least squares |
| `parafac`, `parafac2` | TensorLy-backed multilinear decomposition |
| `Calibration`, `rmse` | Linear/PLS inference and quantitative model evaluation |
| `spectral_selectivity` | Matched spectral signature condition and similarity |
| `generate_chromatograms` | Seeded simulated chromatographic tensor |
| `load_samples` | Numeric NPY and text caller-file inputs |

### Method

Matched spectral signatures are resolved together using known component
profiles. A functional dictionary is built once for the retention grid,
with batched projection and optional local refinement of centers and widths.
Calibration references are learned only on the supplied calibration tensor
and stay fixed during transform. The method supports projection, integral
and peak-preserving reconstructions, including optional removal of supplied
interferent signatures.

The original `from alig import FAPV21, FAPV32` interface remains available for
dictionary-based FAPV workflows. The maintained package is organized under
`src/chemometrics/`; historical experimental algorithms and revisions remain
in the merged Git histories.

## Gallery

![Quantitative four-way FAPV dashboard](examples/results/fapv_dashboard.png)

```bash
pip install ".[visualization]"
python examples/fapv_gallery.py
chemometrics-demo
chemometrics-demo --three-way
```

For the displayed synthetic experiment, the 16 independent test samples have
RMSE of approximately 0.00039, 0.00034 and 0.00089 in the three simulated
concentration channels. Spectra are supplied as known synthetic profiles;
experimental performance depends on spectral identifiability and validation.

## Documentation and tests

[Documentation website](https://akarisdimitry.github.io/Chemometrics/)

```bash
pip install ".[tensor,docs,visualization]"
python -m unittest discover -s tests -v
sphinx-build -W -b html docs/source docs/_build/html
```

## Research references

- J. M. Lombardi and S. A. Bortolato, functional alignment of three-way
  chromatographic-fluorescence data, *Microchemical Journal* 142 (2018), 219–228.
  [DOI](https://doi.org/10.1016/j.microc.2018.06.041).
- M. R. Alcaraz, M. Montemurro, P. L. Pisano, J. M. Lombardi and S. A. Bortolato,
  functional data analysis of non-quadrilinear four-way chromatography,
  *Analytica Chimica Acta* 1356 (2025), 344044.
  [DOI](https://doi.org/10.1016/j.aca.2025.344044).

The package builds on the original research code. The demonstration data
and regression tests are generated independently from the published experiments.
