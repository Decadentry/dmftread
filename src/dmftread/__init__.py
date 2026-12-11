"""dmftread: position-aware DMFT read-outs and agreement statistics for dental detectors.

Research and education use only; not a medical device.
"""

from .agreement import (
    agreement_report,
    bland_altman,
    correlation_ceiling,
    icc_a1,
    spearman_brown,
    weighted_kappa_linear,
    wilson_ci,
)
from .boxes import Box, iou
from .readout import Readout, ReadoutConfig, count_based, position_aware, truth_from_chart

__version__ = "1.0.0"

__all__ = [
    "Box",
    "Readout",
    "ReadoutConfig",
    "agreement_report",
    "bland_altman",
    "correlation_ceiling",
    "count_based",
    "icc_a1",
    "iou",
    "position_aware",
    "spearman_brown",
    "truth_from_chart",
    "weighted_kappa_linear",
    "wilson_ci",
]
