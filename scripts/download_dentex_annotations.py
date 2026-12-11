"""Fetch only the DENTEX 2023 annotation JSON files (no images) for the experiments.

DENTEX: Hamamci IE et al., "DENTEX: Dental Enumeration and Tooth Pathosis Detection Benchmark
for Panoramic X-ray", arXiv:2305.19112 (2023). Distributed by its authors
on Hugging Face (ibrahimhamamci/DENTEX) under CC BY-NC-SA 4.0. The files are NOT included in
this repository; by running this script you obtain them from the original source and accept
the dataset licence (non-commercial, share-alike, attribution).

The training archive is ~11 GB because of the images. This script reads the zip central
directory with HTTP range requests and downloads only the three JSON members (~8 MB).

Usage: python scripts/download_dentex_annotations.py [--out data/dentex]
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import zlib
from pathlib import Path

import requests

URL = "https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/training_data.zip"
EXPECTED = {
    "train_quadrant_enumeration.json": "0ee103b5bc98d19bd875ac592e213c6aa7b844e4dda64b006a5784bc632e208d",
    "train_quadrant_enumeration_disease.json": "6e1f702cfd6c83bc63660d9a0fd79fe5b26d5a54b63d93b954a02cc254314483",
    "train_quadrant.json": "e78b0ced929f3bacc9a475f16bd437992b863cb3419dac7a2aaad5bbac49d8b8",
}  # sha256 of the files used for results/ (Hugging Face main, fetched 11 Dec 2026)


def _range(session: requests.Session, url: str, a: int, b: int) -> bytes:
    r = session.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
    r.raise_for_status()
    if r.status_code != 206:
        raise RuntimeError("server ignored the Range header; refusing to download the full 11 GB archive")
    return r.content


def central_directory(session: requests.Session, url: str) -> list[tuple[str, int, int, int]]:
    size = int(session.head(url, allow_redirects=True, timeout=60).headers["content-length"])
    tail = _range(session, url, max(0, size - 65557), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("zip end-of-central-directory record not found")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        j = tail.rfind(b"PK\x06\x07")
        z64 = struct.unpack("<Q", tail[j + 8 : j + 16])[0]
        rec = _range(session, url, z64, z64 + 55)
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
    cd = _range(session, url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        comp = struct.unpack("<H", cd[p + 10 : p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20 : p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28 : p + 34])
        off = struct.unpack("<I", cd[p + 42 : p + 46])[0]
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen : p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q : q + 4])
            if hid == 1:
                vals, k = extra[q + 4 : q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k : k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k : k + 8])[0]
                    k += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[k : k + 8])[0]
            q += 4 + hl
        if name.endswith(".json"):
            out.append((name, comp, csize, off))
        p += 46 + nlen + elen + clen
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/dentex")
    args = ap.parse_args(argv)
    print("DENTEX annotations are licensed CC BY-NC-SA 4.0 by their authors (non-commercial use).")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        for name, comp, csize, off in central_directory(s, URL):
            base = Path(name).name
            if base not in EXPECTED:
                continue
            head = _range(s, URL, off, off + 29)
            nlen, elen = struct.unpack("<HH", head[26:30])
            data = _range(s, URL, off + 30 + nlen + elen, off + 30 + nlen + elen + csize - 1)
            raw = zlib.decompress(data, -15) if comp == 8 else data
            (out / base).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            flag = "OK" if digest == EXPECTED[base] else "DIFFERS from the version used for results/"
            print(f"{base}: {len(raw):,} bytes sha256 {digest[:16]}... {flag}")
    missing = [n for n in EXPECTED if not (out / n).exists()]
    if missing:
        print(f"missing: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
