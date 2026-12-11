import json

import numpy as np
import pytest

from dmftread import Box, ReadoutConfig, count_based, icc_a1, iou, position_aware, truth_from_chart
from dmftread.agreement import (
    agreement_report,
    bland_altman,
    bootstrap_ci,
    component_compensation,
    correlation_ceiling,
    cumulative_agreement,
    mae,
    regression_loa,
    spearman_brown,
    weighted_kappa_linear,
    wilson_ci,
)
from dmftread.boxes import box_from_dict, class_agnostic_nms
from dmftread.cli import main
from dmftread.dentex import duplicate_positions, load_enumeration
from dmftread.fdi import BASE28, PERMANENT, THIRD_MOLARS, neighbours, parse_fdi
from dmftread.simulate import NumberingErrors, simulate_numbering, simulate_status


def dentition(missing=(), with_third_molars=True):
    """32 non-overlapping boxes on a grid, FDI labels."""
    teeth = []
    for i, pos in enumerate(sorted(PERMANENT)):
        if pos in missing or (not with_third_molars and pos in THIRD_MOLARS):
            continue
        x = 100.0 * (i % 16)
        y = 0.0 if pos < 30 else 300.0
        teeth.append(Box(x + 5, y + 5, x + 85, y + 250, pos))
    return teeth


# ---------- FDI ----------
def test_fdi_basics():
    assert len(PERMANENT) == 32 and len(BASE28) == 28
    assert parse_fdi("1.1") == 11 and parse_fdi(48) == 48
    for bad in (19, 50, "ab", 5, "111"):
        with pytest.raises(ValueError):
            parse_fdi(bad)
    assert neighbours(11) == (21, 12)
    assert neighbours(41) == (31, 42)
    assert neighbours(18) == (17,)


# ---------- boxes ----------
def test_box_and_iou():
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, Box(20, 20, 30, 30)) == 0.0
    with pytest.raises(ValueError):
        Box(0, 0, 0, 5)
    with pytest.raises(ValueError):
        Box(0, 0, 1, 1, score=1.5)
    assert box_from_dict({"xywh": [0, 0, 2, 3], "label": 11}).x2 == 2
    with pytest.raises(ValueError):
        box_from_dict({"label": 11})


def test_nms():
    boxes = [Box(0, 0, 10, 10, "healthy", 0.9), Box(1, 1, 10, 10, "caries", 0.8), Box(50, 0, 60, 10, "healthy", 0.7)]
    assert len(class_agnostic_nms(boxes)) == 2


# ---------- read-outs ----------
def test_position_aware_perfect_complete_dentition():
    r = position_aware(dentition())
    assert (r.D, r.M, r.F) == (0, 0, 0)
    assert r.present == 28


def test_position_aware_missing_teeth_and_statuses():
    teeth = dentition(missing=(36, 46))
    status = [t.with_label("filled" if t.label == 16 else "caries" if t.label == 25 else "healthy") for t in teeth]
    r = position_aware(teeth, status)
    assert (r.D, r.M, r.F) == (1, 2, 1)
    assert r.chart[16] == "filled" and r.chart[11] == "healthy"


def test_count_based_third_molar_bias():
    teeth = dentition(missing=(36, 46))  # 30 boxes incl. 4 third molars
    status = [t.with_label("healthy") for t in teeth]
    r = count_based(status)
    assert r.M == 0  # 28 - 30 < 0 -> structural M = 0
    assert r.notes
    r2 = count_based(status[:20])
    assert r2.M == 8


def test_precedence_filled_over_caries():
    teeth = dentition(with_third_molars=False)
    t = teeth[0]
    status = [t.with_label("caries", 0.9), t.with_label("filled", 0.6)]
    r = position_aware(teeth, status)
    assert r.chart[t.label] == "filled" and r.D == 0 and r.F == 1
    r2 = position_aware(teeth, status, ReadoutConfig(precedence=("caries", "filled", "healthy")))
    assert r2.D == 1 and r2.F == 0


def test_rule_i_duplicate_label_and_overlap():
    teeth = dentition(with_third_molars=False)
    t15 = next(b for b in teeth if b.label == 15)
    # A second box with label 14 on tooth 15 (higher score than the true 14) occupies 14 ...
    wrong = t15.with_label(14, 0.99)
    boxes = [b.with_label(b.label, 0.9) for b in teeth] + [wrong]
    r = position_aware(boxes)
    # ... so the true 14 box (lower score) is discarded and tooth 15's own box overlaps the kept 14 box -> 15 missing
    assert 15 not in r.chart or 14 not in r.chart
    assert r.M >= 1


def test_tau_filters_low_scores():
    teeth = [b.with_label(b.label, 0.03) for b in dentition(with_third_molars=False)]
    assert position_aware(teeth, config=ReadoutConfig(tau=0.05)).M == 28
    assert position_aware(teeth, config=ReadoutConfig(tau=0.01)).M == 0


def test_third_molar_status_boxes_removed_and_unmatched():
    teeth = dentition()
    status = [t.with_label("caries") for t in teeth if t.label in THIRD_MOLARS]
    r = position_aware(teeth, status)
    assert r.D == 0 and r.n_unmatched_status == 0
    stray = [Box(5000, 0, 5050, 100, "caries")]
    r2 = position_aware(dentition(missing=(11,)), stray)
    assert r2.n_unmatched_status == 1 and r2.D == 0 and r2.M == 1
    r3 = position_aware(dentition(missing=(11,)), stray, count_unmatched=True)
    assert r3.M == 0 and r3.method == "position_aware_unmatched"


def test_keep_third_molars_base32():
    r = position_aware(dentition(), config=ReadoutConfig(exclude_third_molars=False))
    assert r.M == 0 and r.present == 32


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ReadoutConfig(tau=2)
    with pytest.raises(ValueError):
        ReadoutConfig(precedence=("filled", "caries"))
    with pytest.raises(ValueError):
        count_based([Box(0, 0, 1, 1, "broken")])
    with pytest.raises(ValueError):
        position_aware([Box(0, 0, 1, 1, 99)])


def test_status_box_counts_once_and_float_labels():
    n1, n2 = Box(0, 0, 10, 10, 11), Box(5, 0, 15, 10, 12)
    s = Box(2.5, 0, 12.5, 10, "caries")
    r = position_aware([n1, n2], [s], ReadoutConfig(status_iou=0.3))
    assert r.D == 1
    assert parse_fdi(11.0) == 11 and parse_fdi("36.0") == 36
    assert count_based([Box(0, 0, 1, 1, "healthy")]).present == 1


def test_truth_from_chart():
    chart = {p: "present" for p in BASE28 if p != 36}
    chart[18] = "present"
    chart[16] = "filled"
    chart[11] = "Present"
    r = truth_from_chart(chart)
    assert (r.D, r.M, r.F) == (0, 1, 1)


# ---------- simulation ----------
def test_simulation_no_error_is_exact():
    rng = np.random.default_rng(0)
    teeth = dentition(missing=(36,))
    out = simulate_numbering(teeth, NumberingErrors(), rng)
    assert position_aware(out).M == 1


def test_simulation_shift_creates_overcalls():
    teeth = dentition()
    over = []
    for s in range(200):
        rng = np.random.default_rng(s)
        over.append(position_aware(simulate_numbering(teeth, NumberingErrors(p_shift=0.1), rng)).M)
    assert np.mean(over) > 0.5  # shifted labels collide -> false missing teeth


def test_simulation_status_and_validation():
    rng = np.random.default_rng(1)
    teeth = dentition()
    st = simulate_status(teeth, {16: "caries"}, rng, p_dup=1.0)
    assert len(st) == 64
    assert count_based(st).M == 0
    with pytest.raises(ValueError):
        NumberingErrors(p_miss=1.5)
    with pytest.raises(ValueError):
        NumberingErrors(fp_rate=-1)


def test_simulation_false_positives_low_score():
    rng = np.random.default_rng(2)
    out = simulate_numbering(dentition(), NumberingErrors(fp_rate=5), rng, image_size=(2000, 600))
    assert len(out) >= 32
    assert all(b.score <= 1 for b in out)


# ---------- agreement ----------
def test_icc_against_reference_values():
    # Shrout & Fleiss (1979) example (6 targets x 4 judges): ICC(2,1) = 0.29
    data = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], dtype=float)
    assert icc_a1(*data.T) == pytest.approx(0.29, abs=0.005)
    x = np.arange(10.0)
    assert icc_a1(x, x) == pytest.approx(1.0)
    assert icc_a1(x, x + 5) < 0.75  # absolute agreement penalises a constant offset


def test_icc_matches_pingouin():
    pg = pytest.importorskip("pingouin")
    import pandas as pd

    rng = np.random.default_rng(3)
    a = rng.integers(0, 20, 40).astype(float)
    b = a + rng.normal(1, 2, 40)
    df = pd.DataFrame({"t": np.r_[np.arange(40), np.arange(40)], "r": ["a"] * 40 + ["b"] * 40, "y": np.r_[a, b]})
    tab = pg.intraclass_corr(df, targets="t", raters="r", ratings="y").set_index("Type")
    key = "ICC(A,1)" if "ICC(A,1)" in tab.index else "ICC2"  # name differs across pingouin versions
    ref = tab.loc[key, "ICC"]
    assert icc_a1(a, b) == pytest.approx(ref, abs=1e-9)


def test_bland_altman_and_regression_loa():
    rng = np.random.default_rng(4)
    ref = rng.uniform(0, 20, 300)
    est = ref + 1 + rng.normal(0, 1, 300)
    ba = bland_altman(est, ref)
    assert ba["bias"] == pytest.approx(1, abs=0.2)
    lo, hi = regression_loa(ba, 10)
    assert lo < 1 < hi
    assert ba["loa_high"] - ba["loa_low"] == pytest.approx(2 * 1.96 * ba["sd"])


def test_kappa_and_misc():
    a = [0, 1, 2, 3, 4, 5]
    assert weighted_kappa_linear(a, a) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        weighted_kappa_linear([0.5, 1, 2], [1, 2, 3])
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    ca = cumulative_agreement([1, 2, 3, 10], [1, 3, 6, 10], max_units=3)
    assert ca[0] == 0.5 and ca[3] == 1.0
    lo, hi = wilson_ci(26, 26)
    assert hi == 1.0 and lo == pytest.approx(0.87, abs=0.01)  # matches the paper's 87% to 100%
    lo, hi = wilson_ci(59, 74)
    assert lo == pytest.approx(0.69, abs=0.01) and hi == pytest.approx(0.87, abs=0.01)
    with pytest.raises(ValueError):
        wilson_ci(3, 2)
    assert spearman_brown(0.876) == pytest.approx(2 * 0.876 / 1.876)
    assert correlation_ceiling(spearman_brown(0.876)) == pytest.approx(0.966, abs=0.001)
    with pytest.raises(ValueError):
        mae([1, 2], [1, 2])


def test_component_compensation():
    t = np.array([[1, 0, 2], [0, 0, 0], [3, 1, 1]])
    e = np.array([[3, 0, 0], [0, 0, 0], [3, 1, 1]])  # first: total ok, components off by 2
    r = component_compensation(t, e)
    assert r["total_within_tol_hiding_component_error"] == pytest.approx(1 / 3)
    assert r["all_components_within_tol"] == pytest.approx(2 / 3)


def test_bootstrap_and_report():
    rng = np.random.default_rng(5)
    ref = rng.integers(0, 15, 60).astype(float)
    est = ref + rng.integers(-1, 3, 60)
    lo, hi = bootstrap_ci(mae, est, ref, n_boot=300)
    assert lo <= mae(est, ref) <= hi
    rep = agreement_report(est, ref, n_boot=200)
    assert 0 < rep["icc_a1"] <= 1 and rep["n"] == 60


# ---------- DENTEX reader ----------
def test_dentex_reader(tmp_path):
    d = {
        "images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 50}],
        "annotations": [
            {"image_id": 1, "bbox": [0, 0, 5, 10], "category_id_1": 0, "category_id_2": 0},
            {"image_id": 1, "bbox": [6, 0, 5, 10], "category_id_1": 3, "category_id_2": 7},
            {"image_id": 1, "bbox": [12, 0, 5, 10], "category_id_1": 3, "category_id_2": 7},
        ],
    }
    p = tmp_path / "e.json"
    p.write_text(json.dumps(d))
    teeth = load_enumeration(p)["a.png"]
    assert sorted(b.label for b in teeth) == [11, 48, 48]
    assert duplicate_positions(teeth) == [48]


# ---------- CLI ----------
def test_cli_readout_agree_and_errors(tmp_path, capsys):
    teeth = dentition(missing=(36,))
    pred = {
        "img1": {
            "numbering": [{"bbox": [b.x1, b.y1, b.x2, b.y2], "label": b.label, "score": 0.9} for b in teeth],
            "status": [{"bbox": [b.x1, b.y1, b.x2, b.y2], "label": "healthy", "score": 0.9} for b in teeth],
        }
    }
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps(pred))
    out = tmp_path / "r.csv"
    assert main(["readout", str(pj), "--method", "both", "--out", str(out)]) == 0
    assert "position_aware" in (tmp_path / "r_position_aware.csv").read_text()
    assert "count_based" in (tmp_path / "r_count_based.csv").read_text()
    # agree
    est = tmp_path / "est.csv"
    ref = tmp_path / "ref.csv"
    rows_e = [f"i{i},{i % 3},{i % 2},{i % 4},{i % 3 + i % 2 + i % 4}" for i in range(12)]
    rows_r = [f"i{i},{i % 3},{i % 2},{(i + 1) % 4},{i % 3 + i % 2 + (i + 1) % 4}" for i in range(12)]
    est.write_text("image,D,M,F,DMFT\n" + "\n".join(rows_e))
    ref.write_text("image,D,M,F,DMFT\n" + "\n".join(rows_r))
    capsys.readouterr()
    assert main(["agree", str(est), str(ref), "--n-boot", "100"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["D"]["icc_a1"] == pytest.approx(1.0) and rep["n"] == 12
    # errors
    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    assert main(["readout", str(bad)]) == 2
    assert main(["readout", str(tmp_path / "nope.json")]) == 2
    with pytest.raises(SystemExit):
        main(["unknown"])
    nostatus = tmp_path / "ns.json"
    nostatus.write_text(json.dumps({"img1": {"numbering": pred["img1"]["numbering"]}}))
    assert main(["readout", str(nostatus), "--method", "count"]) == 2
    # malformed boxes and paths give clean errors (exit 2), not tracebacks
    for bad_entry in ({"img": {"numbering": [5]}}, {"img": {"numbering": None, "status": "x"}},
                      {"img": {"numbering": [{"bbox": [1, None, 9, 20], "label": 11}]}}):
        bj = tmp_path / "b.json"
        bj.write_text(json.dumps(bad_entry))
        assert main(["readout", str(bj)]) == 2
    assert main(["readout", str(tmp_path)]) == 2
    assert main(["ceiling", "--reliability", "0.5", "--k", "0"]) == 2
    # constant data -> valid JSON with nulls
    const = tmp_path / "c.csv"
    const.write_text("image,D\n" + "\n".join(f"i{i},1" for i in range(5)))
    capsys.readouterr()
    assert main(["agree", str(const), str(const), "--cols", "D", "--n-boot", "20"]) == 0
    assert json.loads(capsys.readouterr().out)["D"]["pearson_r"] is None
    assert main(["ceiling", "--reliability", "0.876"]) == 0
    assert main(["demo"]) == 0
