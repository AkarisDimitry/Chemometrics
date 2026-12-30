Development
===========

Architecture
------------

The src/chemometrics package separates spectral designs and alignment, cached functional dictionaries, synthetic generation, factorization, calibration, diagnostics and safe I/O. The src/alig compatibility layer retains the original FAPV21 and FAPV32 dictionary-based entry points and the historical aling method. Advanced FAPV revisions and older experimental GPV, QuELA and visualization prototypes remain in the original history.

Repository integration
----------------------

The FAPV_FourWay_Chromatographic_Alignment repository contained identical Python implementations of the shared Chemometrics algorithms. Both original histories are now ancestors of the canonical Chemometrics default branch. Its historical commit 040b059 remains reachable.

Tests and documentation
-----------------------

.. code-block:: bash

   pip install '.[tensor,docs,visualization]'
   python -m unittest discover -s tests -v
   sphinx-build -W -b html docs/source docs/_build/html

Tests cover functional projections, three- and four-way alignment, calibration-only references, area conservation and interferent removal, held-out calibration, shift and COW alignment, MCR-ALS, PARAFAC/PARAFAC2 and legacy entry points.
