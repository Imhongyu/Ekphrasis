"""Shared Brysbaert Conc.M → difficulty band mapping."""

from typing import Optional


def conc_m_band(conc_m: float) -> Optional[str]:
    """
    Brysbaert Conc.M partitions (1 = abstract, 5 = concrete on typical norms):
      - high-abstract:  [1.0, 1.5]
      - medium:         (1.5, 2.0)
      - low-abstract:   [2.0, 2.5]
    Values outside [1.0, 2.5] → None (excluded).
    """
    if 1.0 <= conc_m <= 1.5:
        return "high"
    if 1.5 < conc_m < 2.0:
        return "medium"
    if 2.0 <= conc_m <= 2.5:
        return "low"
    return None
