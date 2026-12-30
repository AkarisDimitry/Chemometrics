User guide
==========

Installation
------------

.. code-block:: bash

   git clone https://github.com/AkarisDimitry/Chemometrics.git
   cd Chemometrics
   pip install '.[tensor,visualization]'

FAPV for four-way data
----------------------

.. code-block:: python

   from chemometrics import FAPV, generate_chromatograms, Calibration, rmse

   data = generate_chromatograms(interferents=1)
   n = data.calibration_count
   model = FAPV(n_analytes=data.analytes, remove_interferents=True)
   model.fit(data.tensor[:n], data.spectra, data.retention_time)
   result = model.transform(data.tensor)
   areas = result.areas[:, :data.analytes]
   calibration = Calibration().fit(areas[:n], data.concentrations[:n, :data.analytes])
   prediction = calibration.predict(areas[n:])
   print(rmse(data.concentrations[n:, :data.analytes], prediction))

Tensor conventions
------------------

Three-way arrays use (samples, spectral channels, retention coordinates). Four-way arrays use (samples, spectral channels 1, spectral channels 2, retention coordinates). Supplied pure spectral matrices have components in rows. Their matched outer products form the multiway signature matrix.

FAPV estimates each sample's pure chromatograms by least squares or nonnegative least squares. A cached functional dictionary searches Gaussian, Lorentzian, Rayleigh or GIG peak templates; optional bounded refinement estimates continuous retention centers and widths. Projection coefficients use unit-area functional templates. Integral and peak-preserving modes are also available.

Reference centers, widths and profiles are learned using calibration data only. Transform preserves those references. Interferents with supplied spectral signatures may be estimated and omitted from the aligned tensor. Rank-deficient spectral signatures require regularization or independent information.

Decomposition and alternatives
------------------------------

Correlation shifting uses FFT-based bounded shifts in specified intervals. Correlation-optimized warping uses a dynamic program to select a continuous piecewise-linear warp. MCR-ALS alternates constrained or unconstrained least squares. CP/PARAFAC and PARAFAC2 delegate to TensorLy. Calibration offers ordinary least squares or PLS on sample-major numeric data, together with cross-validation and per-component RMSE.

Research references
-------------------

* `Lombardi & Bortolato, Functional data analysis for three-way chromatography (2018) <https://doi.org/10.1016/j.microc.2018.06.041>`_.
* `Alcaraz, Montemurro, Pisano, Lombardi & Bortolato, Functional data analysis for non-quadrilinear four-way LC data (2025) <https://doi.org/10.1016/j.aca.2025.344044>`_.
* `TensorLy decomposition reference <https://tensorly.org/stable/modules/api.html>`_.

The implemented examples are independently generated synthetic demonstrations of the maintained algorithms. They do not reproduce the original experimental study or validate unknown spectral profiles.
