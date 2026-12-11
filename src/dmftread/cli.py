"""Command-line interface: ``dmftread {readout,agree,ceiling,demo}``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .agreement import agreement_report, correlation_ceiling, spearman_brown
from .boxes import Box
from .fdi import BASE28, THIRD_MOLARS
from .io import load_predictions, read_counts_csv, write_rows
from .readout import ReadoutConfig, count_based, position_aware
from .simulate import NumberingErrors, simulate_numbering, simulate_status

DISCLAIMER = "Research and education use only; not a medical device."


def _readout(args: argparse.Namespace) -> int:
    preds = load_predictions(args.predictions)
    cfg = ReadoutConfig(tau=args.tau, position_iou=args.position_iou, status_iou=args.status_iou)
    rows = []
    for image, p in preds.items():
        if args.method in ("position", "both"):
            if not p["numbering"]:
                print(f"warning: {image}: no numbering boxes; position-aware read-out gives M = {cfg.base}", file=sys.stderr)
            r = position_aware(p["numbering"], p["status"] or None, cfg, count_unmatched=args.count_unmatched)
            rows.append({"image": image, **{k: v for k, v in r.as_dict().items() if k != "chart"}})
        if args.method in ("count", "both"):
            if not p["status"]:
                raise ValueError(f"{image}: count-based read-out needs status boxes")
            r = count_based(p["status"], base=cfg.base)
            rows.append({"image": image, **{k: v for k, v in r.as_dict().items() if k != "chart"}})
    if args.out:
        if args.method == "both":
            from pathlib import Path

            out = Path(args.out)
            for method in ("position_aware", "count_based"):
                sub = [r for r in rows if r["method"].startswith(method)]
                target = out.with_name(f"{out.stem}_{method}{out.suffix or '.csv'}")
                write_rows(target, sub)
                print(f"wrote {len(sub)} rows to {target}")
        else:
            write_rows(args.out, rows)
            print(f"wrote {len(rows)} rows to {args.out}")
    else:
        print(json.dumps(rows, indent=2))
    return 0


def _agree(args: argparse.Namespace) -> int:
    est = read_counts_csv(args.estimate, args.id_col)
    ref = read_counts_csv(args.reference, args.id_col)
    common = sorted(set(est) & set(ref))
    if len(common) < 3:
        raise ValueError(f"only {len(common)} radiographs appear in both files (need >= 3)")
    missing = len(set(est) ^ set(ref))
    report: dict = {"n": len(common), "ids_not_in_both": missing, "note": DISCLAIMER}
    for col in args.cols.split(","):
        col = col.strip()
        try:
            a = np.array([est[i][col] for i in common])
            b = np.array([ref[i][col] for i in common])
        except KeyError as exc:
            raise ValueError(f"column {col!r} missing for some radiographs ({exc})") from exc
        report[col] = agreement_report(a, b, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(_finite(report), indent=2))
    return 0


def _finite(obj):
    """Replace NaN/inf by None so that the output is valid JSON."""
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _ceiling(args: argparse.Namespace) -> int:
    rel_mean = spearman_brown(args.reliability, args.k)
    print(
        json.dumps(
            {
                "single_rater_reliability": args.reliability,
                "k": args.k,
                "reliability_of_mean": rel_mean,
                "max_correlation_with_mean_reference": correlation_ceiling(rel_mean),
            },
            indent=2,
        )
    )
    return 0


def _demo(args: argparse.Namespace) -> int:
    """Synthetic dentition: 32 teeth on a grid, tooth 36 missing, 16 filled, 25 carious."""
    rng = np.random.default_rng(args.seed)
    teeth = []
    for i, pos in enumerate(sorted(BASE28 + tuple(THIRD_MOLARS))):
        if pos == 36:
            continue
        x = 100.0 * (i % 16)
        y = 0.0 if pos < 30 else 300.0
        teeth.append(Box(x + 5, y + 5, x + 85, y + 250, pos))
    truth = {16: "filled", 25: "caries"}
    numbering = simulate_numbering(teeth, NumberingErrors(p_shift=args.p_shift, p_dup=0.1, fp_rate=1.0), rng)
    status = simulate_status(teeth, truth, rng)
    pa = position_aware(numbering, status)
    cb = count_based(status)
    print(DISCLAIMER)
    print(f"Synthetic OPG with deliberately injected numbering errors (label-shift probability {args.p_shift}).")
    print("reference: D=1 M=1 F=1 (third molars present, excluded)")
    print(f"position-aware: D={pa.D} M={pa.M} F={pa.F}  DMFT={pa.dmft}")
    print(f"count-based:    D={cb.D} M={cb.M} F={cb.F}  DMFT={cb.dmft}  ({len(status)} status boxes)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    desc = f"Position-aware DMFT read-outs and agreement statistics. {DISCLAIMER}"
    p = argparse.ArgumentParser(prog="dmftread", description=desc)
    p.add_argument("--version", action="version", version=f"dmftread {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("readout", help="D/M/F per radiograph from detector boxes (JSON)")
    r.add_argument("predictions")
    r.add_argument("--method", choices=["position", "count", "both"], default="position")
    r.add_argument("--tau", type=float, default=0.05)
    r.add_argument("--position-iou", type=float, default=0.5)
    r.add_argument("--status-iou", type=float, default=0.5)
    r.add_argument("--count-unmatched", action="store_true", help="sensitivity variant: unmatched status boxes count as present")
    r.add_argument("--out", help="CSV output path (default: print JSON)")
    r.set_defaults(func=_readout)

    a = sub.add_parser("agree", help="agreement between two per-radiograph CSV files")
    a.add_argument("estimate")
    a.add_argument("reference")
    a.add_argument("--id-col", default="image")
    a.add_argument("--cols", default="D,M,F,DMFT")
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--seed", type=int, default=42)
    a.set_defaults(func=_agree)

    c = sub.add_parser("ceiling", help="Spearman-Brown reliability of a k-rater mean and the attainable correlation")
    c.add_argument("--reliability", type=float, required=True, help="single-rater reliability (e.g. inter-rater ICC)")
    c.add_argument("--k", type=float, default=2)
    c.set_defaults(func=_ceiling)

    d = sub.add_parser("demo", help="small synthetic example")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--p-shift", type=float, default=0.05)
    d.set_defaults(func=_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
