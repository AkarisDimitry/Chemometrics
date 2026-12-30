"""Three-way FAPV compatibility class."""

from ._fapv import LegacyFAPV


class FAPV21(LegacyFAPV):
    """Historical three-way interface, backed by the common alignment engine."""
