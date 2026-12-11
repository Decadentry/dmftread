"""Axis-aligned boxes and overlap helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class Box:
    """A detection or annotation box in pixel coordinates (x1, y1, x2, y2).

    ``label`` is an FDI code (int) for numbering boxes or a status string
    (``"healthy"``, ``"caries"``, ``"filled"``) for status boxes.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    label: Any = None
    score: float = 1.0

    def __post_init__(self) -> None:
        if not (self.x2 > self.x1 and self.y2 > self.y1):
            raise ValueError(f"degenerate box: {self}")
        if not (0.0 <= float(self.score) <= 1.0):
            raise ValueError(f"score must be in [0, 1], got {self.score}")

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float, label: Any = None, score: float = 1.0) -> Box:
        return cls(x, y, x + w, y + h, label, score)

    def with_label(self, label: Any, score: float | None = None) -> Box:
        return replace(self, label=label, score=self.score if score is None else score)


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / (a.area + b.area - inter)


def class_agnostic_nms(boxes: Iterable[Box], iou_threshold: float = 0.5) -> list[Box]:
    """Greedy non-maximum suppression ignoring labels (highest score first)."""
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda x: -x.score):
        if all(iou(b, k) <= iou_threshold for k in kept):
            kept.append(b)
    return kept


def box_from_dict(d: Mapping[str, Any]) -> Box:
    """Build a box from ``{"bbox": [x1, y1, x2, y2], "label": ..., "score": ...}``.

    ``"xywh": [x, y, w, h]`` (COCO style) is accepted instead of ``"bbox"``.
    """
    if not isinstance(d, Mapping):
        raise ValueError(f"each box must be an object, got {d!r}")
    key = "bbox" if "bbox" in d else "xywh" if "xywh" in d else None
    if key is None:
        raise ValueError("box needs 'bbox' [x1,y1,x2,y2] or 'xywh' [x,y,w,h]")
    vals = d[key]
    if not isinstance(vals, (list, tuple)) or len(vals) != 4:
        raise ValueError(f"'{key}' must be a list of 4 numbers, got {vals!r}")
    try:
        a, b, c, e = (float(v) for v in vals)
        score = float(d.get("score", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"non-numeric box values in {dict(d)!r}") from exc
    if key == "bbox":
        return Box(a, b, c, e, d.get("label"), score)
    return Box.from_xywh(a, b, c, e, d.get("label"), score)
