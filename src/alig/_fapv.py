"""Translate the historical dictionary interface to the maintained FAPV API."""

import numpy as np

from chemometrics import FAPV


class LegacyFAPV:
    def __init__(self, **data):
        self.import_data_dict(data)

    def import_data_dict(self, dictionary, **_):
        self.__dict__.update(dictionary)

    def aling(
        self,
        D=None,
        S=None,
        Nc=None,
        Na=None,
        Ni=None,
        shape="gaussian",
        area="gaussian_coeficient",
        non_negativity=True,
        SD=None,
        mu_range=None,
        sigma_range=None,
        interference_elimination=False,
        save=True,
        **_,
    ):
        D = np.asarray(self.D if D is None else D)
        S = self.S if S is None else S
        Nc = self.Nc if Nc is None else Nc
        Na = self.Na if Na is None else Na
        if not isinstance(Nc, (int, np.integer)) or not 1 <= Nc <= len(D):
            raise ValueError("Nc must select calibration samples")
        options = area if isinstance(area, dict) else {"mode": area}
        mode = options.get("mode", "sum")
        modes = {
            "sum": "integral",
            "max": "peak",
            "gaussian_coeficient": "projection",
            "proyection coeficient": "projection",
        }
        if mode not in modes:
            raise ValueError(
                f"Historical area mode {mode!r} is unavailable in the maintained API"
            )
        family = options.get(
            "functional", shape if shape != "original" else "gaussian"
        ).lower()
        family = {"ray": "rayleigh", "gig": "gig"}.get(family, family)
        width = SD.get("value") if SD and SD.get("mode") == "constant" else None
        model = FAPV(
            family=family,
            shape="original" if shape == "original" else "functional",
            area_mode=modes[mode],
            nonnegative=non_negativity,
            centers=options.get("mu_range", mu_range),
            widths=options.get("sigma_range", sigma_range),
            reference_width=width,
            n_analytes=Na,
            remove_interferents=bool(
                interference_elimination or (Na is not None and Na < np.shape(S[0])[0])
            ),
        )
        model.fit(D[:Nc], S)
        result = model.transform(D)
        if save:
            self.model_ = model
            self.Da, self.La, self.L, self.A = (
                result.aligned,
                result.aligned_profiles,
                result.estimated_profiles,
                result.areas,
            )
        return result.aligned, result.aligned_profiles, result.estimated_profiles
