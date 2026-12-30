Examples and gallery
====================

Restoring chromatographic alignment
-----------------------------------

.. image:: ../../examples/results/fapv_alignment.gif
   :alt: Animated synthetic four-way chromatographic alignment and calibration results
   :width: 100%

The generated tensor contains 48 samples, 24 × 18 spectral channels and 180 retention points. Three analytes and one test-only interferent have overlapping spectral signatures and varying retention positions and widths. The reference shapes are fitted on 32 calibration samples, and a separate 16-sample test partition measures the quantitative predictions. The functional projection example gives held-out RMSE values of approximately 0.00039, 0.00034 and 0.00089 in synthetic concentration units.

Dashed pure profiles are extracted from the original tensor; solid profiles are reconstructed with the calibration retention references. The first 32 cells of the interferent center map are masked because that component is absent from calibration samples.

.. code-block:: bash

   pip install '.[visualization]'
   python examples/fapv_gallery.py
   chemometrics-demo

Select --three-way for a corresponding three-way synthetic experiment.
