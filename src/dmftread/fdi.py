"""FDI (ISO 3950) tooth positions for the permanent dentition.

Only what the read-outs need: the 32 position codes, the third molars, the
28-tooth base used by DMFT-type indices, and the anatomical neighbours of a
position (used by the detector-error simulator).
"""

from __future__ import annotations

QUADRANTS: tuple[int, ...] = (1, 2, 3, 4)
PERMANENT: tuple[int, ...] = tuple(10 * q + t for q in QUADRANTS for t in range(1, 9))
THIRD_MOLARS: frozenset[int] = frozenset({18, 28, 38, 48})
BASE28: tuple[int, ...] = tuple(p for p in PERMANENT if p not in THIRD_MOLARS)

# Quadrants that meet at the midline (central incisors touch across it).
_MIDLINE = {1: 2, 2: 1, 3: 4, 4: 3}


def parse_fdi(code: int | str) -> int:
    """Return a validated two-digit FDI code for a permanent tooth.

    Accepts ``11``, ``"11"`` or ``"1.1"``; raises ``ValueError`` otherwise.
    """
    if isinstance(code, float) and code.is_integer():
        code = int(code)
    text = str(code).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    text = text.replace(".", "")
    if not text.isdigit() or len(text) != 2:
        raise ValueError(f"not a two-digit FDI code: {code!r}")
    value = int(text)
    if value not in PERMANENT:
        raise ValueError(f"not a permanent-tooth FDI code: {code!r}")
    return value


def quadrant(code: int) -> int:
    """Quadrant (1-4) of a permanent FDI code."""
    return parse_fdi(code) // 10


def tooth(code: int) -> int:
    """Tooth number within the quadrant (1 = central incisor ... 8 = third molar)."""
    return parse_fdi(code) % 10


def is_third_molar(code: int) -> bool:
    return parse_fdi(code) in THIRD_MOLARS


def neighbours(code: int) -> tuple[int, ...]:
    """Positions adjacent to ``code`` in the arch (mesial and distal).

    The central incisors are neighbours across the midline (11-21, 31-41).
    """
    c = parse_fdi(code)
    q, t = divmod(c, 10)
    out: list[int] = []
    if t == 1:
        out.append(10 * _MIDLINE[q] + 1)
    else:
        out.append(10 * q + t - 1)
    if t < 8:
        out.append(10 * q + t + 1)
    return tuple(out)
