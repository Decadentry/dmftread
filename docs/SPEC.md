# dmftread - specification (S1, 11 Dec 2026)

## Problem
Saravi et al. (Clin Oral Investig 2026;30(11):527, doi:10.1007/s00784-026-07214-x) estimate a radiographic DMFT (rDMFT)
from one panoramic radiograph by combining a tooth-status detector with an FDI tooth-numbering detector. The paper's
main methodological result concerns the read-out: counting teeth without positions (M = max(0, 28 - detected teeth))
structurally favours M = 0 because detected third molars push the count above 28, whereas a position-aware read-out
(one tooth per FDI position, third molars excluded) detects tooth loss but over-calls missing teeth in some complete
dentitions. The authors' public code (github.com/Freiburg-AI-Research/automated-dmft-from-opg, MIT, May 2026) contains
the count-based version and GPU training scripts.

## What dmftread adds (the "edges")
1. A detector-agnostic, tested Python implementation of both read-outs (paper rules i-v, plus the sensitivity variant),
   usable with any detector that outputs boxes (JSON in, CSV out, CLI).
2. Read-out stress tests on public ground truth: DENTEX 2023 enumeration labels (634 OPGs) used as error-free
   detections, then explicit simulated numbering errors (missed teeth, neighbour label shifts, duplicates, false
   positives, jitter). Separates what the rule does from what the detector does.
3. Agreement statistics for count endpoints: ICC(2,1), Pearson r, MAE, conventional and regression-based Bland-Altman
   limits, cumulative agreement, component compensation, Wilson CIs, percentile bootstrap, Spearman-Brown ceilings.
4. No detector and no weights are shipped (DENTEX is CC BY-NC-SA 4.0; images are never downloaded).

## Data and licence
DENTEX 2023 annotation JSONs only (Hugging Face ibrahimhamamci/DENTEX, CC BY-NC-SA 4.0), fetched by
scripts/download_dentex_annotations.py with HTTP range requests; not redistributed. Code MIT.

## Pre-specified experiments
E1 error-free read-outs on DENTEX enumeration ground truth (count-based, count-based + class-agnostic NMS,
   count-based with third molars removed by label (oracle), position-aware, position-aware with rule i disabled).
E2 grid of simulated numbering errors: p_shift {0, .005, .01, .02, .05, .10} x p_miss {0, .01, .03}; p_dup .05,
   0.5 false positives per OPG, jitter 3%; 5 replicates.
E3 label-shift probability implied by the paper's over-call rate (specificity 59/74) under this error model.
E4 sensitivity to the confidence threshold tau.
E5 rule (i) overlap threshold (0.3-1.0) with error-free boxes, and 0.5/0.6/0.7 under simulated errors.
E6 reliability ceilings (Spearman-Brown, k = 2) from the paper's published inter-rater values.

## Metrics
For M: MAE, bias, exact and within +-1 agreement, OPGs assigned M = 0, sensitivity and specificity for any tooth loss
(Wilson 95% CI), ICC(2,1), Bland-Altman limits.

## Acceptance criteria
Tests (pytest) and ruff pass on Python 3.10-3.12; ICC matches the Shrout-Fleiss example and pingouin; Wilson CIs
reproduce the paper's 26/26 and 59/74 intervals; every number in README and technical note comes from results/*.json.

## Repo
Decadentry/dmftread - "Position-aware DMFT read-outs for panoramic-radiograph tooth detectors, with read-out stress
tests on DENTEX and agreement statistics (research use only)". Topics: dental-ai, oral-health, panoramic-radiograph,
dmft, tooth-numbering, object-detection, agreement, reproducibility, python.
