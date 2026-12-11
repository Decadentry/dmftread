"""Reading detector outputs and writing per-radiograph read-outs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .boxes import Box, box_from_dict


def load_predictions(path: str | Path) -> dict[str, dict[str, list[Box]]]:
    """Load detector outputs.

    Expected JSON: ``{"<image id>": {"numbering": [box, ...], "status": [box, ...]}}``
    where each box is ``{"bbox": [x1, y1, x2, y2], "label": ..., "score": ...}``
    (or ``"xywh"``). ``"status"`` may be omitted.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not data:
        raise ValueError("predictions must be a non-empty JSON object keyed by image id")
    out: dict[str, dict[str, list[Box]]] = {}
    for image, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"entry for {image!r} must be an object with 'numbering' and/or 'status'")
        unknown = set(entry) - {"numbering", "status"}
        if unknown:
            raise ValueError(f"unknown keys for {image!r}: {sorted(unknown)}")
        boxes = {}
        for k in ("numbering", "status"):
            items = entry.get(k) or []
            if not isinstance(items, list):
                raise ValueError(f"{image!r}: '{k}' must be a list of boxes")
            boxes[k] = [box_from_dict(b) for b in items]
        out[str(image)] = boxes
    return out


def read_counts_csv(path: str | Path, id_col: str = "image") -> dict[str, dict[str, float]]:
    """Read a CSV with one row per radiograph and numeric D/M/F (or other) columns."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: no rows")
    if id_col not in rows[0]:
        raise ValueError(f"{path}: missing id column {id_col!r}")
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        key = r[id_col]
        if key in out:
            raise ValueError(f"{path}: duplicate id {key!r}")
        vals = {}
        for k, v in r.items():
            if k is None:
                raise ValueError(f"{path}: row {key!r} has more fields than the header")
            if k == id_col or v is None or v == "":
                continue
            try:
                x = float(v)
            except ValueError:
                continue
            if x != x or x in (float("inf"), float("-inf")):
                raise ValueError(f"{path}: non-finite value in column {k!r} for {key!r}")
            vals[k] = x
        out[key] = vals
    return out


def write_rows(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("nothing to write")
    keys = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
