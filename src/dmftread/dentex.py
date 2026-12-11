"""Readers for the DENTEX 2023 annotation files (no images needed).

DENTEX (Hamamci et al., 2023) is distributed by its authors under CC BY-NC-SA
4.0 (Hugging Face dataset card ibrahimhamamci/DENTEX). This package never ships
the data; ``scripts/download_dentex_annotations.py`` fetches only the JSON
annotation files to a local folder.

The annotations are COCO-like: ``category_id_1`` is the quadrant (0-3 ->
1-4), ``category_id_2`` the tooth within the quadrant (0-7 -> 1-8) and, in the
disease partition, ``category_id_3`` the diagnosis.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .boxes import Box

DIAGNOSES = {0: "impacted", 1: "caries", 2: "periapical_lesion", 3: "deep_caries"}


def _fdi(ann: dict) -> int:
    q = int(ann["category_id_1"]) + 1
    t = int(ann["category_id_2"]) + 1
    if not (1 <= q <= 4 and 1 <= t <= 8):
        raise ValueError(f"unexpected categories in annotation {ann.get('id')}")
    return 10 * q + t


def _box(ann: dict, label: object) -> Box:
    x, y, w, h = (float(v) for v in ann["bbox"])
    return Box.from_xywh(x, y, w, h, label, 1.0)


def load_enumeration(path: str | Path) -> dict[str, list[Box]]:
    """Quadrant-enumeration partition: {file_name: [Box(label=FDI), ...]}."""
    d = json.loads(Path(path).read_text())
    names = {im["id"]: im["file_name"] for im in d["images"]}
    out: dict[str, list[Box]] = {name: [] for name in names.values()}
    for a in d["annotations"]:
        out[names[a["image_id"]]].append(_box(a, _fdi(a)))
    return out


def load_image_sizes(path: str | Path) -> dict[str, tuple[int, int]]:
    d = json.loads(Path(path).read_text())
    return {im["file_name"]: (int(im["width"]), int(im["height"])) for im in d["images"]}


def load_disease(path: str | Path) -> dict[str, list[tuple[Box, str]]]:
    """Quadrant-enumeration-disease partition: {file_name: [(Box(FDI), diagnosis), ...]}."""
    d = json.loads(Path(path).read_text())
    names = {im["id"]: im["file_name"] for im in d["images"]}
    out: dict[str, list[tuple[Box, str]]] = defaultdict(list)
    for name in names.values():
        out[name] = []
    for a in d["annotations"]:
        out[names[a["image_id"]]].append((_box(a, _fdi(a)), DIAGNOSES[int(a["category_id_3"])]))
    return dict(out)


def duplicate_positions(teeth: list[Box]) -> list[int]:
    """FDI positions annotated more than once in one radiograph."""
    seen: dict[int, int] = defaultdict(int)
    for b in teeth:
        seen[int(b.label)] += 1
    return sorted(p for p, c in seen.items() if c > 1)
