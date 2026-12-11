"""Read-out stress tests on DENTEX 2023 ground-truth tooth enumeration (634 OPGs).

Run: python scripts/download_dentex_annotations.py && python experiments/run_dentex.py
Writes results/*.json and docs/figures/*.png. CPU only, about 1.5 minutes.
Pre-specified before running (docs/SPEC.md): experiments E1-E6 below.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dmftread import ReadoutConfig, count_based, position_aware  # noqa: E402
from dmftread.agreement import (  # noqa: E402
    bland_altman,
    correlation_ceiling,
    icc_a1,
    spearman_brown,
    wilson_ci,
)
from dmftread.boxes import class_agnostic_nms, iou  # noqa: E402
from dmftread.dentex import duplicate_positions, load_enumeration, load_image_sizes  # noqa: E402
from dmftread.fdi import THIRD_MOLARS  # noqa: E402
from dmftread.simulate import NumberingErrors, simulate_numbering, simulate_status  # noqa: E402

DATA = ROOT / "data" / "dentex" / "train_quadrant_enumeration.json"
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SEED = 42


def m_metrics(est: np.ndarray, truth: np.ndarray) -> dict:
    est = np.asarray(est, float)
    truth = np.asarray(truth, float)
    loss = truth > 0
    det = est > 0
    k_sens, n_sens = int((det & loss).sum()), int(loss.sum())
    k_spec, n_spec = int((~det & ~loss).sum()), int((~loss).sum())
    over_complete = (~loss) & det
    out = {
        "n": int(truth.size),
        "mae": float(np.abs(est - truth).mean()),
        "bias": float((est - truth).mean()),
        "exact": float((est == truth).mean()),
        "within1": float((np.abs(est - truth) <= 1).mean()),
        "assigned_M0": int((est == 0).sum()),
        "truth_M0": int((truth == 0).sum()),
        "sensitivity_tooth_loss": k_sens / n_sens if n_sens else float("nan"),
        "sensitivity_ci": wilson_ci(k_sens, n_sens) if n_sens else None,
        "specificity_tooth_loss": k_spec / n_spec if n_spec else float("nan"),
        "specificity_ci": wilson_ci(k_spec, n_spec) if n_spec else None,
        "false_missing_teeth_per_overcalled_opg": float(est[over_complete].mean()) if over_complete.any() else 0.0,
        "mae_in_tooth_loss": float(np.abs(est - truth)[loss].mean()) if loss.any() else float("nan"),
        "exact_in_tooth_loss": float((est == truth)[loss].mean()) if loss.any() else float("nan"),
    }
    if np.std(est) > 0 and np.std(truth) > 0:
        out["icc_a1"] = icc_a1(est, truth)
        ba = bland_altman(est, truth)
        out["loa"] = [ba["loa_low"], ba["loa_high"]]
    return out


def main() -> int:
    if not DATA.exists():
        print("run scripts/download_dentex_annotations.py first", file=sys.stderr)
        return 1
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    enum = load_enumeration(DATA)
    sizes = load_image_sizes(DATA)
    names = sorted(enum)
    teeth = [enum[n] for n in names]
    truth_m = np.array([28 - len({b.label for b in t if b.label not in THIRD_MOLARS}) for t in teeth])
    n_boxes = np.array([len(t) for t in teeth])
    n_third = np.array([len({b.label for b in t if b.label in THIRD_MOLARS}) for t in teeth])
    dups = {n: duplicate_positions(t) for n, t in zip(names, teeth, strict=True)}

    # Overlap between boxes of different teeth in the reference
    from dmftread.fdi import neighbours

    high_overlap = 0
    overlap_pairs = []
    for name, t in zip(names, teeth, strict=True):
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                v = iou(t[i], t[j])
                if t[i].label != t[j].label and v > 0.5:
                    high_overlap += 1
                    a, b = sorted((int(t[i].label), int(t[j].label)))
                    overlap_pairs.append({"image": name, "pair": [a, b], "iou": round(v, 3), "adjacent": b in neighbours(a)})

    cohort = {
        "n_opg": len(names),
        "n_tooth_boxes": int(n_boxes.sum()),
        "opg_with_duplicate_position_labels": int(sum(1 for d in dups.values() if d)),
        "pairs_of_different_teeth_with_iou_gt_0.5": int(high_overlap),
        "overlap_pairs_non_adjacent": int(sum(1 for p in overlap_pairs if not p["adjacent"])),
        "overlap_pairs_iou_gt_0.8": int(sum(1 for p in overlap_pairs if p["iou"] > 0.8)),
        "boxes_per_opg_mean": float(n_boxes.mean()),
        "boxes_per_opg_range": [int(n_boxes.min()), int(n_boxes.max())],
        "opg_with_more_than_28_boxes": int((n_boxes > 28).sum()),
        "third_molars_per_opg_mean": float(n_third.mean()),
        "truth_M_mean": float(truth_m.mean()),
        "truth_M_max": int(truth_m.max()),
        "opg_with_tooth_loss": int((truth_m > 0).sum()),
        "opg_with_3plus_missing": int((truth_m >= 3).sum()),
        "source": "DENTEX 2023 training_data/quadrant_enumeration (CC BY-NC-SA 4.0); ground-truth boxes used as error-free detections",
    }

    # ---------- E1: error-free detections ----------
    e1 = {}
    status_all = [[b.with_label("healthy") for b in t] for t in teeth]
    e1["count_based"] = m_metrics(np.array([count_based(s).M for s in status_all]), truth_m)
    e1["count_based_nms"] = m_metrics(np.array([count_based(class_agnostic_nms(s)).M for s in status_all]), truth_m)
    oracle_m = np.array([max(0, 28 - sum(1 for b in t if b.label not in THIRD_MOLARS)) for t in teeth])
    e1["count_based_third_molars_removed_oracle"] = m_metrics(oracle_m, truth_m)
    e1["position_aware"] = m_metrics(np.array([position_aware(t).M for t in teeth]), truth_m)
    e1["position_aware_rule_i_off"] = m_metrics(
        np.array([position_aware(t, config=ReadoutConfig(position_iou=1.0)).M for t in teeth]), truth_m
    )
    e1["position_aware"]["complete_dentitions_overcalled"] = int(
        sum(1 for t, tm in zip(teeth, truth_m, strict=True) if tm == 0 and position_aware(t).M > 0)
    )
    (RES / "e1_error_free.json").write_text(
        json.dumps({"cohort": cohort, "readouts": e1, "overlap_pairs": overlap_pairs}, indent=2)
    )
    (RES / "cohort.json").write_text(json.dumps(cohort, indent=2))
    print("E1 done", {k: round(v["mae"], 3) for k, v in e1.items()})

    # ---------- E2: simulated numbering errors ----------
    reps = 5
    shifts = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    misses = [0.0, 0.01, 0.03]
    grid = []
    for p_miss in misses:
        for p_shift in shifts:
            err = NumberingErrors(p_miss=p_miss, p_shift=p_shift, p_dup=0.05, fp_rate=0.5, jitter=0.03)
            pa_m, cb_m, tr = [], [], []
            for r in range(reps):
                rng = np.random.default_rng([SEED, r, int(p_miss * 1000), int(p_shift * 1000)])
                for name, t, tm in zip(names, teeth, truth_m, strict=True):
                    num = simulate_numbering(t, err, rng, image_size=sizes[name])
                    st = simulate_status(t, None, rng, p_miss=p_miss)
                    pa_m.append(position_aware(num, st).M)
                    cb_m.append(count_based(st).M)
                    tr.append(tm)
            row = {
                "p_miss": p_miss,
                "p_shift": p_shift,
                "p_dup": 0.05,
                "fp_rate": 0.5,
                "jitter": 0.03,
                "replicates": reps,
                "position_aware": m_metrics(np.array(pa_m), np.array(tr)),
                "count_based": m_metrics(np.array(cb_m), np.array(tr)),
            }
            grid.append(row)
            print(
                f"E2 miss={p_miss} shift={p_shift}: PA spec {row['position_aware']['specificity_tooth_loss']:.3f} "
                f"sens {row['position_aware']['sensitivity_tooth_loss']:.3f} | CB sens {row['count_based']['sensitivity_tooth_loss']:.3f}"
            )
    (RES / "e2_simulation_grid.json").write_text(json.dumps(grid, indent=2))

    # ---------- E3: implied label-shift rate for the paper's over-call rate ----------
    target = 59 / 74  # specificity reported by Saravi et al. (15 of 74 complete dentitions over-called)
    fine = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03]
    e3 = []
    complete = [i for i, m in enumerate(truth_m) if m == 0]
    for p_shift in fine:
        err = NumberingErrors(p_miss=0.0, p_shift=p_shift, p_dup=0.05, fp_rate=0.5, jitter=0.03)
        ms = []
        for r in range(20):
            rng = np.random.default_rng([SEED, 3, r, int(p_shift * 10000)])
            for i in complete:
                ms.append(position_aware(simulate_numbering(teeth[i], err, rng, image_size=sizes[names[i]])).M)
        ms = np.array(ms)
        over = ms > 0
        e3.append(
            {
                "p_shift": p_shift,
                "specificity": float((~over).mean()),
                "false_missing_per_overcalled": float(ms[over].mean()) if over.any() else 0.0,
                "n": int(ms.size),
            }
        )
    spec = np.array([r["specificity"] for r in e3])
    ps = np.array(fine)
    implied = float(np.interp(target, spec[::-1], ps[::-1])) if spec.min() <= target <= spec.max() else None
    lo_spec, hi_spec = wilson_ci(59, 74)
    implied_range = [float(np.interp(hi_spec, spec[::-1], ps[::-1])), float(np.interp(lo_spec, spec[::-1], ps[::-1]))]
    (RES / "e3_implied_shift_rate.json").write_text(
        json.dumps(
            {
                "target_specificity_from_paper": target,
                "paper_false_missing_per_overcalled_opg": 41 / 15,
                "implied_p_shift": implied,
                "paper_specificity_wilson_ci": [lo_spec, hi_spec],
                "implied_p_shift_range_for_paper_ci": implied_range,
                "complete_dentitions_used": len(complete),
                "curve": e3,
                "note": "p_miss = 0 so that only label shifts (plus 5% low-confidence duplicates and 0.5 false positives) act",
            },
            indent=2,
        )
    )
    print("E3 implied p_shift", implied)

    # ---------- E4: tau sensitivity ----------
    e4 = []
    err = NumberingErrors(p_miss=0.01, p_shift=0.02, p_dup=0.2, fp_rate=2.0, jitter=0.03)
    sims = []
    for r in range(3):
        rng = np.random.default_rng([SEED, 4, r])
        sims += [
            (simulate_numbering(t, err, rng, image_size=sizes[n]), tm) for n, t, tm in zip(names, teeth, truth_m, strict=True)
        ]
    for tau in [0.01, 0.05, 0.1, 0.3, 0.5]:
        cfg = ReadoutConfig(tau=tau)
        est = np.array([position_aware(nb, config=cfg).M for nb, _ in sims])
        tr = np.array([tm for _, tm in sims])
        e4.append({"tau": tau, **m_metrics(est, tr)})
    (RES / "e4_tau.json").write_text(json.dumps({"errors": err.__dict__, "rows": e4}, indent=2))
    print("E4 done")

    # ---------- E5: rule (i) overlap threshold with error-free boxes ----------
    e5 = []
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 1.0]:
        est = np.array([position_aware(t, config=ReadoutConfig(position_iou=thr)).M for t in teeth])
        e5.append(
            {
                "position_iou": thr,
                "opg_with_any_error": int((est != truth_m).sum()),
                "complete_dentitions_overcalled": int(((truth_m == 0) & (est > 0)).sum()),
                **m_metrics(est, truth_m),
            }
        )
    e5_sim = []
    for p_dup in [0.05, 0.2]:
        err = NumberingErrors(p_miss=0.0, p_shift=0.0075, p_dup=p_dup, fp_rate=0.5, jitter=0.03)
        sims = []
        for r in range(3):
            rng = np.random.default_rng([SEED, 5, r, int(p_dup * 100)])
            sims += [
                (simulate_numbering(t, err, rng, image_size=sizes[n]), tm) for n, t, tm in zip(names, teeth, truth_m, strict=True)
            ]
        tr = np.array([tm for _, tm in sims])
        for thr in [0.5, 0.6, 0.7]:
            est = np.array([position_aware(nb, config=ReadoutConfig(position_iou=thr)).M for nb, _ in sims])
            e5_sim.append({"p_dup": p_dup, "p_shift": 0.0075, "position_iou": thr, **m_metrics(est, tr)})
    (RES / "e5_rule_i_threshold.json").write_text(json.dumps({"error_free": e5, "simulated": e5_sim}, indent=2))

    # ---------- E6: reliability ceilings from published inter-rater values ----------
    e6 = {}
    for label, rel in {"total_icc": 0.876, "decayed_r": 0.16, "missing_r": 0.995, "filled_r": 0.992}.items():
        sb = spearman_brown(rel, 2)
        e6[label] = {"single_rater": rel, "mean_of_two": sb, "max_correlation": correlation_ceiling(sb)}
    e6["source"] = "inter-rater values reported in Saravi et al. 2026 (Table 1 and Results); Spearman-Brown with k = 2"
    (RES / "e6_reliability_ceiling.json").write_text(json.dumps(e6, indent=2))

    make_figures(truth_m, e1, grid, e3, target)
    print("done")
    return 0


def make_figures(truth_m, e1, grid, e3, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: E1 bars
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    keys = ["count_based", "count_based_nms", "count_based_third_molars_removed_oracle", "position_aware"]
    labels = ["count-based", "count-based\n+ NMS", "count-based\n3rd molars removed", "position-aware"]
    sens = [e1[k]["sensitivity_tooth_loss"] for k in keys]
    m0 = [e1[k]["assigned_M0"] for k in keys]
    ax[0].bar(labels, sens, color=["#c96", "#c96", "#999", "#2a7"])
    ax[0].set_ylabel("Sensitivity for any tooth loss")
    ax[0].set_ylim(0, 1.05)
    ax[0].tick_params(axis="x", labelsize=8)
    ax[1].bar(labels, m0, color=["#c96", "#c96", "#999", "#2a7"])
    ax[1].axhline(e1["position_aware"]["truth_M0"], color="k", ls="--", lw=1, label="reference")
    ax[1].set_ylabel("OPGs assigned M = 0")
    ax[1].legend(frameon=False)
    ax[1].tick_params(axis="x", labelsize=8)
    fig.suptitle("Error-free detections on 634 DENTEX OPGs: the read-out rule alone", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "e1_readouts.png", dpi=150)
    plt.close(fig)

    # Figure 2: E2 curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for p_miss, col in zip([0.0, 0.01, 0.03], ["#2a7", "#37a", "#a37"], strict=True):
        rows = [r for r in grid if r["p_miss"] == p_miss]
        x = [r["p_shift"] for r in rows]
        ax[0].plot(x, [r["position_aware"]["specificity_tooth_loss"] for r in rows], "o-", color=col, label=f"miss {p_miss:g}")
        ax[1].plot(x, [r["position_aware"]["sensitivity_tooth_loss"] for r in rows], "o-", color=col, label=f"PA miss {p_miss:g}")
        ax[1].plot(
            x,
            [r["count_based"]["sensitivity_tooth_loss"] for r in rows],
            "x--",
            color=col,
            alpha=0.6,
            label=f"CB miss {p_miss:g}",
        )
    ax[0].axhline(target, color="k", ls=":", lw=1, label="paper (59/74)")
    ax[0].set_xlabel("per-tooth label-shift probability")
    ax[0].set_ylabel("Specificity (complete dentitions)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel("per-tooth label-shift probability")
    ax[1].set_ylabel("Sensitivity for any tooth loss")
    ax[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Simulated numbering errors: position-aware (PA) vs count-based (CB)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "e2_simulation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
