"""Four-way FAPV compatibility class."""

from ._fapv import LegacyFAPV


class FAPV32(LegacyFAPV):
    """Historical four-way interface, backed by the common alignment engine."""
