# 3W claim (provisional; development only; holdout closed)

Wording is not locked. This note records the A30–A35 numbers after the support, fold, and
confidence checks.

## Provisional claim

On the 3W development wells, run-grouped accuracy near 96% does not by itself establish fault
diagnosis: well identity alone reaches 90% window accuracy (macro recall 0.78, per-well
accuracy 0.57). With the physical well held out, the sensor model falls to 15% window
accuracy, 0.37 macro recall and 0.41 per-well accuracy. Windows whose class has at least two
fitting wells still score only 17%.

Lead with the ≥2-support result. Zero-support windows were excluded by construction.

## Checks that changed the reading

- Folds match. Thirteen run-split test runs, from 13 wells, had no same-well fitting run.
  Sensor accuracy on those 1,046 windows is 0.860, not 0.15. Those wells are classes 2, 5, 7,
  8 and 9. The well-split drop is concentrated in class 4, which is 74% of well-split windows
  and has recall 0.101.
- Well-split recall by class: 2: 0.905; 3: 0.000; 4: 0.101; 5: 0.563; 7: 0.095; 8: 0.470;
  9: 0.435. Predictions shift away from class 4 (true share 0.743, predicted share 0.100).
- The pooled top 5% of confidence is entirely `WELL-00002`, with risk 0.945. Per-fold top-5%
  risk ranges from 0.280 to 1.000, so the pooled confidence ranking is not a clean
  selective-diagnosis result.
- `WELL-00014` classes 3 and 4 overlap in September 2017; class 9 is earlier. Say the classes
  separate in `WELL-00014`, not that they separate whenever the well is known.
- Shuffle nulls: window accuracy 0.923–0.942, macro recall 0.675–0.879, per-well accuracy
  0.529–0.684. The real scores sit above these ranges, but the margin is not clean fault
  signal.
- A20 0.182 vs A26/A32 0.152: same windows; A26/A32 add feature-column standardisation.
- Holdout wells outside development cover classes 0, 2, 8 and 9 only.

## Do not say

- Do not say that most of the run-split score is well recognition in the per-well metric.
  That statement is closer for window accuracy (0.904 of 0.965) than for per-well accuracy
  (0.565 of 0.903).
- Do not treat accuracy as an additive split into recognition plus remainder.
- Do not claim a 1% selective-risk guarantee.
- Do not use the holdout yet.
