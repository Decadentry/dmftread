"""DMFT-type read-outs from tooth-numbering and tooth-status detections.

Two read-outs are implemented, following the description in Saravi et al.,
Clin Oral Investig 2026 (doi:10.1007/s00784-026-07214-x):

* :func:`count_based` - no numbering: D and F are counts of status boxes and
  M = max(0, base - number of detected teeth).
* :func:`position_aware` - one tooth per FDI position, third molars excluded,
  status taken from overlapping status boxes, M = base - occupied positions.

The code is an independent implementation written from the paper's text; it
does not include or depend on any detector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .boxes import Box, iou
from .fdi import BASE28, THIRD_MOLARS, parse_fdi

STATUSES: tuple[str, ...] = ("healthy", "caries", "filled")
DEFAULT_PRECEDENCE: tuple[str, ...] = ("filled", "caries", "healthy")


@dataclass(frozen=True)
class ReadoutConfig:
    """Parameters of the position-aware read-out.

    tau: minimum confidence of a numbering box.
    position_iou: a numbering box is dropped if it overlaps an already retained
        box with IoU above this value (rule i).
    status_iou: minimum IoU for a status box to give its status to a position
        (rule iii) or to be removed together with a third molar (rule ii).
    exclude_third_molars: drop 18, 28, 38, 48 (28-tooth base).
    precedence: order in which statuses win when several overlap one position.
    """

    tau: float = 0.05
    position_iou: float = 0.5
    status_iou: float = 0.5
    exclude_third_molars: bool = True
    precedence: tuple[str, ...] = DEFAULT_PRECEDENCE

    def __post_init__(self) -> None:
        for name in ("tau", "position_iou", "status_iou"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if sorted(self.precedence) != sorted(STATUSES):
            raise ValueError(f"precedence must be a permutation of {STATUSES}")

    @property
    def base(self) -> int:
        return 28 if self.exclude_third_molars else 32


@dataclass
class Readout:
    """Result of a read-out for one radiograph."""

    method: str
    D: int
    M: int
    F: int
    chart: dict[int, str] = field(default_factory=dict)
    n_unmatched_status: int = 0
    n_numbering_kept: int = 0
    notes: list[str] = field(default_factory=list)
    n_teeth_counted: int | None = None

    @property
    def dmft(self) -> int:
        return self.D + self.M + self.F

    @property
    def present(self) -> int:
        """Teeth counted as present (positions for position-aware, boxes for count-based)."""
        if self.n_teeth_counted is not None:
            return self.n_teeth_counted
        return len(self.chart)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "D": self.D,
            "M": self.M,
            "F": self.F,
            "DMFT": self.dmft,
            "present": self.present,
            "n_unmatched_status": self.n_unmatched_status,
            "chart": {str(k): v for k, v in sorted(self.chart.items())},
        }


def _status(label: object) -> str:
    s = str(label).strip().lower()
    if s not in STATUSES:
        raise ValueError(f"status label must be one of {STATUSES}, got {label!r}")
    return s


def count_based(status_boxes: Sequence[Box], base: int = 28) -> Readout:
    """Count-based read-out without numbering.

    Every status box is one detected tooth: D = caries boxes, F = filled boxes,
    M = max(0, base - number of status boxes). Third molars cannot be excluded
    because the boxes carry no position.
    """
    labels = [_status(b.label) for b in status_boxes]
    d = labels.count("caries")
    f = labels.count("filled")
    m = max(0, base - len(labels))
    notes = []
    if len(labels) > base:
        notes.append(f"{len(labels)} tooth boxes > base {base}: M forced to 0")
    r = Readout("count_based", d, m, f, chart={}, notes=notes)
    r.n_teeth_counted = len(labels)
    return r


def select_positions(numbering_boxes: Sequence[Box], config: ReadoutConfig) -> dict[int, Box]:
    """Rule (i): one box per FDI position, no box on two positions.

    Boxes with score >= tau are visited in descending score; a box is kept if
    its position is still free and it overlaps no kept box with IoU above
    ``config.position_iou``. Third molars are still included here.
    """
    kept: dict[int, Box] = {}
    for b in sorted((b for b in numbering_boxes if b.score >= config.tau), key=lambda x: -x.score):
        pos = parse_fdi(b.label)
        if pos in kept:
            continue
        if any(iou(b, k) > config.position_iou for k in kept.values()):
            continue
        kept[pos] = b
    return kept


def position_aware(
    numbering_boxes: Sequence[Box],
    status_boxes: Sequence[Box] | None = None,
    config: ReadoutConfig | None = None,
    count_unmatched: bool = False,
) -> Readout:
    """Position-aware read-out (rules i-v).

    Implementation choices where the paper is silent (documented in README):
    third-molar numbering boxes compete in rule (i) before they are removed (paper order);
    status boxes are removed with a third molar only if IoU >= status_iou with a *kept*
    third-molar box; each status box goes to its single best-overlapping position; ties in
    rule (i) are broken by input order; no confidence threshold is applied to status boxes
    (filter them before calling, e.g. with per-class thresholds).

    Args:
        numbering_boxes: boxes labelled with FDI codes, with confidence scores.
        status_boxes: boxes labelled ``healthy`` / ``caries`` / ``filled``. If
            None, every occupied position is counted as present without status
            (D = F = 0), which is useful for studying the M component alone.
        config: read-out parameters.
        count_unmatched: sensitivity variant - status boxes that match no
            retained position count as present teeth of unknown position
            (capped at the base); they do not add to D or F.
    """
    cfg = config or ReadoutConfig()
    kept = select_positions(numbering_boxes, cfg)
    statuses = list(status_boxes or [])
    for b in statuses:
        _status(b.label)

    # Rule (ii): remove third molars and the status boxes overlapping them.
    if cfg.exclude_third_molars:
        molars = [kept.pop(p) for p in list(kept) if p in THIRD_MOLARS]
        statuses = [s for s in statuses if all(iou(s, m) < cfg.status_iou for m in molars)]

    # Rule (iii): status of each occupied position. Each status box is given to the single
    # position it overlaps most (IoU >= status_iou), so one box never counts on two teeth;
    # when several status boxes reach one position, the precedence decides.
    rank = {s: i for i, s in enumerate(cfg.precedence)}
    assigned: dict[int, list[str]] = {pos: [] for pos in kept}
    matched: set[int] = set()
    for j, s in enumerate(statuses):
        best_pos, best_iou = None, cfg.status_iou
        for pos, nb in kept.items():
            v = iou(s, nb)
            if v >= best_iou and (best_pos is None or v > best_iou):
                best_pos, best_iou = pos, v
        if best_pos is not None:
            matched.add(j)
            assigned[best_pos].append(_status(s.label))
    chart: dict[int, str] = {}
    for pos, labs in assigned.items():
        chart[pos] = min(labs, key=lambda x: rank[x]) if labs else "present"

    # Rule (iv): unmatched status boxes are not counted (unless sensitivity variant).
    n_unmatched = len(statuses) - len(matched)
    present = len(chart)
    notes: list[str] = []
    if count_unmatched and n_unmatched:
        extra = min(n_unmatched, cfg.base - present)
        extra = max(0, extra)
        present += extra
        notes.append(f"{n_unmatched} unmatched status boxes counted as present teeth (added {extra})")

    # Rule (v).
    d = sum(1 for v in chart.values() if v == "caries")
    f = sum(1 for v in chart.values() if v == "filled")
    m = cfg.base - present
    method = "position_aware_unmatched" if count_unmatched else "position_aware"
    return Readout(method, d, m, f, chart=chart, n_unmatched_status=n_unmatched, n_numbering_kept=len(kept), notes=notes)


def truth_from_chart(chart: dict[int, str], exclude_third_molars: bool = True) -> Readout:
    """D/M/F of a reference chart {FDI: status} listing every present tooth."""
    base_positions = BASE28 if exclude_third_molars else tuple(sorted(set(BASE28) | THIRD_MOLARS))
    present = {
        parse_fdi(p): "present" if str(s).strip().lower() == "present" else _status(s) for p, s in chart.items()
    }
    present = {p: s for p, s in present.items() if p in base_positions}
    d = sum(1 for s in present.values() if s == "caries")
    f = sum(1 for s in present.values() if s == "filled")
    m = len(base_positions) - len(present)
    return Readout("reference", d, m, f, chart=present)
