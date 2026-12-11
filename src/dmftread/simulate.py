"""Simple, explicit error models for tooth-numbering and tooth-status detectors.

The simulator starts from reference tooth boxes (FDI-labelled) and produces
what an imperfect detector might output. It is a stress test for read-out
rules, not a model of any particular network. Every error type is a separate
parameter so that its effect on D/M/F can be studied in isolation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .boxes import Box
from .fdi import PERMANENT, neighbours, parse_fdi


@dataclass(frozen=True)
class NumberingErrors:
    """Per-tooth error probabilities of a simulated numbering detector.

    p_miss: the tooth gets no box at all.
    p_shift: the tooth's box carries a neighbouring position's label.
    p_dup: an extra, lower-confidence box with a neighbouring label is added
        on the same tooth (a duplicate that rule i should suppress).
    fp_rate: mean number of spurious boxes per radiograph (Poisson), placed on
        background with a random label and low confidence.
    jitter: SD of box-coordinate noise as a fraction of box width/height.
    """

    p_miss: float = 0.0
    p_shift: float = 0.0
    p_dup: float = 0.0
    fp_rate: float = 0.0
    jitter: float = 0.0

    def __post_init__(self) -> None:
        for name in ("p_miss", "p_shift", "p_dup"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.fp_rate < 0 or self.jitter < 0:
            raise ValueError("fp_rate and jitter must be >= 0")


def _jitter(b: Box, sd: float, rng: np.random.Generator) -> Box:
    if sd <= 0:
        return b
    w, h = b.x2 - b.x1, b.y2 - b.y1
    dx1, dx2 = rng.normal(0, sd * w, 2)
    dy1, dy2 = rng.normal(0, sd * h, 2)
    x1, x2 = b.x1 + dx1, b.x2 + dx2
    y1, y2 = b.y1 + dy1, b.y2 + dy2
    if x2 - x1 < 0.2 * w:
        x1, x2 = b.x1, b.x2
    if y2 - y1 < 0.2 * h:
        y1, y2 = b.y1, b.y2
    return Box(x1, y1, x2, y2, b.label, b.score)


def simulate_numbering(
    teeth: Sequence[Box],
    errors: NumberingErrors,
    rng: np.random.Generator,
    image_size: tuple[float, float] | None = None,
) -> list[Box]:
    """Simulated numbering-detector output for one radiograph.

    Correct boxes get scores ~ U(0.6, 1.0); shifted labels ~ U(0.3, 0.9);
    duplicates ~ U(0.05, 0.5); false positives ~ U(0.01, 0.3).
    """
    out: list[Box] = []
    for t in teeth:
        pos = parse_fdi(t.label)
        if rng.random() < errors.p_miss:
            continue
        if rng.random() < errors.p_shift:
            nb = neighbours(pos)
            lab = int(nb[rng.integers(len(nb))])
            out.append(_jitter(t.with_label(lab, float(rng.uniform(0.3, 0.9))), errors.jitter, rng))
        else:
            out.append(_jitter(t.with_label(pos, float(rng.uniform(0.6, 1.0))), errors.jitter, rng))
        if rng.random() < errors.p_dup:
            nb = neighbours(pos)
            lab = int(nb[rng.integers(len(nb))])
            out.append(_jitter(t.with_label(lab, float(rng.uniform(0.05, 0.5))), max(errors.jitter, 0.05), rng))
    n_fp = int(rng.poisson(errors.fp_rate)) if errors.fp_rate > 0 else 0
    if n_fp:
        if image_size is None:
            xs = [b.x2 for b in teeth] or [1000.0]
            ys = [b.y2 for b in teeth] or [500.0]
            width, height = max(xs) * 1.1, max(ys) * 1.1
        else:
            width, height = image_size
        for _ in range(n_fp):
            w = rng.uniform(0.03, 0.06) * width
            h = rng.uniform(0.15, 0.25) * height
            x = rng.uniform(0, width - w)
            y = rng.uniform(0, height - h)
            out.append(Box(x, y, x + w, y + h, int(PERMANENT[rng.integers(len(PERMANENT))]), float(rng.uniform(0.01, 0.3))))
    return out


def simulate_status(
    teeth: Sequence[Box],
    true_status: dict[int, str] | None,
    rng: np.random.Generator,
    p_miss: float = 0.0,
    p_caries_fp: float = 0.0,
    p_caries_fn: float = 0.0,
    p_dup: float = 0.0,
) -> list[Box]:
    """Simulated status-detector output (one box per detected tooth).

    true_status maps FDI -> "healthy" / "caries" / "filled" (default healthy).
    p_caries_fp turns healthy teeth into caries calls, p_caries_fn the reverse;
    p_dup adds a second, overlapping box of the same status (which inflates
    tooth counts in a count-based read-out unless removed).
    """
    status = true_status or {}
    out: list[Box] = []
    for t in teeth:
        pos = parse_fdi(t.label)
        if rng.random() < p_miss:
            continue
        s = status.get(pos, "healthy")
        if s == "healthy" and rng.random() < p_caries_fp:
            s = "caries"
        elif s == "caries" and rng.random() < p_caries_fn:
            s = "healthy"
        b = t.with_label(s, float(rng.uniform(0.5, 1.0)))
        out.append(b)
        if rng.random() < p_dup:
            out.append(_jitter(b.with_label(s, float(rng.uniform(0.3, 0.6))), 0.1, rng))
    return out
