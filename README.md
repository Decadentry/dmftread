# dmftread

[![tests](https://github.com/Decadentry/dmftread/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/dmftread/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25102240.svg)](https://doi.org/10.5281/zenodo.25102240)

**Position-aware DMFT read-outs for panoramic-radiograph tooth detectors, with read-out stress tests on public
ground truth and agreement statistics for count endpoints.**

> Research and education use only. Not a medical device. Not for diagnosis, triage or treatment decisions.

A detector that finds teeth, caries and fillings on a panoramic radiograph (OPG) does not yet give a DMFT score: a
*read-out* rule has to turn boxes into Decayed, Missing and Filled counts. Saravi et al. (Clin Oral Investig 2026)
showed that this rule changes the result: counting boxes without tooth positions overlooked tooth loss in half of the
affected radiographs, while a position-aware read-out found it but over-called missing teeth in some complete
dentitions. `dmftread` turns that read-out into a small, tested, detector-agnostic library and measures how
each rule behaves when the detections are perfect and when they contain controlled errors.

## What it does

- **Read-outs** (`dmftread.readout`): the count-based read-out (M = max(0, 28 - detected teeth)) and the
  position-aware read-out described in the paper (rules i-v: one tooth per FDI position, third molars excluded,
  status from overlapping status boxes with Filled > Caries > Healthy, unmatched status boxes ignored,
  M = 28 - occupied positions), plus its sensitivity variant. Works with boxes from any detector (JSON in, CSV out).
- **Stress tests** (`dmftread.simulate`, `experiments/run_dentex.py`): DENTEX 2023 reference enumeration boxes are used
  as error-free detections, then explicit numbering errors are added one at a time (missed teeth, neighbour label
  shifts, low-confidence duplicates, false positives, box jitter).
- **Agreement statistics** (`dmftread.agreement`): ICC(2,1), Pearson r, MAE, conventional and regression-based
  Bland-Altman limits, cumulative agreement, component compensation (a good total hiding wrong components), Wilson
  intervals, percentile bootstrap, linear-weighted kappa, Spearman-Brown reliability ceilings.

No detector and no model weights are included.

## Quickstart

```bash
pip install git+https://github.com/Decadentry/dmftread
dmftread demo
dmftread ceiling --reliability 0.876
```

Detector outputs as JSON, one entry per radiograph (`label` is an FDI code for numbering boxes and `healthy`,
`caries` or `filled` for status boxes; `bbox` is `[x1, y1, x2, y2]` in pixels):

```json
{"opg_001": {"numbering": [{"bbox": [10, 20, 90, 260], "label": 11, "score": 0.93}],
             "status":    [{"bbox": [12, 22, 88, 255], "label": "filled", "score": 0.71}]}}
```

```bash
dmftread readout predictions.json --method both --out readouts.csv   # writes readouts_position_aware.csv and readouts_count_based.csv
dmftread agree readouts_position_aware.csv reference.csv --cols D,M,F,DMFT
```

```python
from dmftread import Box, position_aware, count_based, ReadoutConfig
r = position_aware(numbering_boxes, status_boxes, ReadoutConfig(tau=0.05))
print(r.D, r.M, r.F, r.dmft, r.chart)
```

`dmftread agree` expects two CSV files with an `image` column and numeric `D`, `M`, `F`, `DMFT` columns. Bootstrap
intervals use 2,000 resamples by default (`--n-boot`; the paper used 10,000). Status boxes are used as given: apply
your detector's per-class confidence thresholds (and any box fusion) before the read-out.

## Reproduce the experiments

```bash
pip install -e ".[dev,experiments]"
python scripts/download_dentex_annotations.py   # ~8 MB of annotation JSON only, no images (CC BY-NC-SA 4.0)
python experiments/run_dentex.py                # ~1.5 min on 2 CPU cores
python experiments/make_tables.py               # docs/results_tables.md
```

## Results

All numbers below come from `results/*.json` (tables in [docs/results_tables.md](docs/results_tables.md)). Data:
the DENTEX 2023 quadrant-enumeration partition, 634 OPGs with 18,095 tooth boxes; 371 have at least one missing tooth on
the 28-tooth base and 381 have more than 28 tooth boxes (third molars). This is the same public partition on which the
paper trained its numbering detector, so it is not an independent cohort; nothing is trained here.

The reference boxes serve both as the "detections" and as the truth (a missing label = a missing tooth). Experiment 1
therefore tests only the read-out rules themselves (third-molar handling and the overlap check of rule i); perfect
sensitivity of the position-aware rule holds by construction.

**1. With perfect detections, the count-based rule misses tooth loss in about half of the affected radiographs.**

| Read-out on error-free boxes (M component) | Sensitivity for any tooth loss | OPGs assigned M = 0 (true: 263) | MAE |
|---|---|---|---|
| Count-based | 48.2% (95% CI 43.2-53.3) | 455 | 0.860 |
| Count-based after class-agnostic NMS | 48.5% | 454 | 0.849 |
| Count-based, third molars removed by label | 99.2% | 266 | 0.039 |
| Position-aware (rules i-v) | 100.0% | 253 | 0.041 |

The paper reported tooth loss detected in 13 of 26 external radiographs (50%) by the count-based read-out; on DENTEX
reference boxes the same rule gives 48.2%, and removing third molars alone restores 99.2%. This is consistent with the
paper's explanation (third molars, not duplicate boxes, drive the count above 28), shown here on the public dataset
the paper's numbering detector was trained on.

**2. The overlap check of rule (i) can remove correctly labelled teeth.** In the reference boxes, 38 pairs of different
teeth overlap with IoU > 0.5, mostly neighbouring premolars and canines. With the reference labels as detections, the
position-aware read-out over-calls missing teeth in 10 of 263 complete dentitions (specificity 96.2%) and changes M in
26 of 634 OPGs. Some of these pairs may be DENTEX label errors rather than true overlap (1 pair is non-adjacent, e.g.
37/41, and 4 overlap with IoU > 0.8, which suggests one tooth labelled twice); the images would be needed to tell.
With an overlap threshold of 0.7, 1 complete dentition is over-called (2 OPGs with any M error), and under simulated
errors the M error falls slightly (MAE 0.248 to 0.205 at 5% duplicates). The paper traced 37 of its 41 false missing
teeth to neighbouring numbering boxes placed on the same tooth; the threshold of the overlap check is a further
setting worth reporting.

**3. Small numbering errors are enough for the paper's over-call rate.** Calibrating the simulator's per-tooth
label-shift probability to the paper's specificity (59/74 = 79.7%) gives 0.68% (0.36%-1.18% across the Wilson 95% CI
69.2%-87.3%), with the other error settings fixed (5% duplicates, 0.5 false positives per OPG, 3% jitter). This is a
one-parameter fit, not a prediction. Sensitivity for tooth loss stays above 99% across the grid, while the count-based
read-out stays near 48-61% (its rise with missed status boxes is an artefact of independent misses, not a property of
the rule). One mismatch is informative: the model gives about 1.1 false missing teeth per over-called OPG, the paper
reports 2.7 (41 in 15 OPGs), consistent with the paper's finding that errors concentrate on particular premolar
positions rather than occurring independently.

**4. Reliability ceilings.** Using the paper's inter-rater ICC for the total (0.876) and its inter-rater Pearson r for
the decayed component (0.16) as single-rater reliabilities, the two-rater mean reference limits the attainable
correlation to 0.966 and 0.525 (Spearman-Brown, k = 2). The paper gives "roughly 0.97" and "about 0.44"; the input
behind its decayed value is not stated, so the difference cannot be resolved here.

![Error-free read-outs](docs/figures/e1_readouts.png)
![Simulated numbering errors](docs/figures/e2_simulation.png)

### Honest comparison with the paper

`dmftread` does **not** reproduce the paper's external validation: the Duesseldorf cohort is not public, and no
detector is trained here. It reproduces the paper's read-out rules and tests them on public reference boxes and on
simulated detector errors. The simulation is a deliberately simple error model; its numbers describe the rules, not
any trained network. Decayed and filled components are not evaluated: DENTEX has no restoration labels, and its caries
labels sit in a different partition. The experiments therefore cover the missing component only.

## Limitations

- Truth M comes from DENTEX annotations, not clinical examination: an unlabelled tooth (root remnant, implant, label
  omission) counts as missing.
- Tooth loss is far more common in DENTEX (371 of 634 OPGs) than in the paper's external cohort (26 of 100), so
  sensitivity, specificity and the E3 calibration do not transfer directly.
- DENTEX reference boxes are axis-aligned and were drawn by annotators; overlap statistics depend on that convention.
- Simulation cells use 5 replicates (E3: 20); Monte Carlo error is not reported but results were identical across
  re-runs with fixed seeds.
- Implementation choices where the paper is silent: third-molar numbering boxes compete in rule (i) before removal;
  status boxes are removed with a third molar only if they overlap a *kept* third-molar box (IoU >= 0.5); each status
  box gives its status to the one position it overlaps most; ties in rule (i) follow input order; no confidence
  threshold is applied to status boxes.
- Scores in the simulator are drawn from fixed uniform ranges; the confidence threshold results (E4) only show that the
  read-out is insensitive to tau when correct and wrong boxes are well separated.
- 16 DENTEX OPGs label one position twice; positions are counted once.
- The sensitivity variant counts unmatched status boxes as present teeth but not as D or F (our reading of the paper).

## Intended use

Research and teaching on how detection outputs are turned into index scores, and on how such scores are validated.
Not intended for clinical use.

## Data and licences

Code: MIT. DENTEX 2023 (Hamamci et al., arXiv:2305.19112) is distributed by its authors on Hugging Face
(`ibrahimhamamci/DENTEX`) under CC BY-NC-SA 4.0 per the dataset card (the source paper describes it as a CC-BY research
licence; please check the current terms). This repository contains no DENTEX files; the download script fetches only
the annotation JSONs from the original source and checks their SHA-256 against the versions used for `results/`.

## Source paper and acknowledgement

Saravi B, Shavlokhova V, Tuerky A, Singh DD, Schrader F, Vollmer A, Kuebler N, Sproll C, Schorn L. Development and
external validation of an AI pipeline for automated estimation of a radiographic DMFT (rDMFT) score from panoramic
radiographs: a feasibility study. *Clin Oral Investig.* 2026;30(11):527.
[doi:10.1007/s00784-026-07214-x](https://doi.org/10.1007/s00784-026-07214-x)

This is an independent implementation written from the paper's text. The authors' training and inference code
(count-based version) is at github.com/Freiburg-AI-Research/automated-dmft-from-opg (MIT); no code was copied from it.
The authors have not reviewed or endorsed this tool.

## How to cite

See [CITATION.cff](CITATION.cff). Hossein Boustani Hezarani (2026). dmftread: position-aware DMFT read-outs and
agreement statistics for dental detectors (v1.0.0). Decadentry. Zenodo.
[doi:10.5281/zenodo.25102241](https://doi.org/10.5281/zenodo.25102241) (all versions:
[10.5281/zenodo.25102240](https://doi.org/10.5281/zenodo.25102240)). Technical note: [docs/technical_note.pdf](docs/technical_note.pdf), also on Zenodo:
[doi:10.5281/zenodo.25102340](https://doi.org/10.5281/zenodo.25102340).

Related Decadentry tools: [dentagree](https://github.com/Decadentry/dentagree) (observer agreement),
[dentmetrics](https://github.com/Decadentry/dentmetrics) (metrics for dental AI).
