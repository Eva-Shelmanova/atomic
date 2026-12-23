# 3W claim (locked after A38–A39; development only; holdout closed)

On the 3W development wells, run-grouped window accuracy near 96% does not by itself
establish fault diagnosis: well identity alone reaches 90%, although it is much weaker per
well (0.57 against 0.90 for the sensor model). Under the 5-fold well split (`GroupKFold` on
wells; fold `(k+1) mod 5` used for tuning), window accuracy is 0.15, macro recall 0.37 and
per-well accuracy 0.41. Class 4, with 74% of windows and recall 0.10, strongly affects the
window score, while class 2 recall is 0.905.

In a post-hoc subset of 13 run-split test runs from wells absent from fitting (classes 2, 5,
7, 8 and 9), window accuracy is 0.86, with one run entirely wrong. Twelve of those runs were
also evaluated in the well split. On those same 963 windows, accuracy is 0.848 under the run
split and 0.636 under the well split. Three wells flip from about 1.0 under the run split to
0.0 under the well split: `WELL-00031`, `WELL-00041`, and `WELL-00021`.

## Sensitivity

The recorded 0.152 used sklearn `early_stopping='auto'`, which held out a random 10% of
fitting windows. With early stopping off, well-split window accuracy is 0.172. Leave-one-well-out
window accuracy is 0.287, macro recall 0.387, per-well accuracy 0.509. Both remain far below
the run split. The A32 numbers stay on record.

## What not to claim

- Do not say that accuracy collapses whenever a well is held out.
- Do not use the pooled top-5% confidence inversion. Descriptively, no fold has top-5% risk
  below 0.280.
- Do not treat the shuffle margin as clean fault signal.
- Do not claim a 1% selective-risk guarantee.
- Do not use the holdout. The eight unseen holdout wells cover only classes 0, 2, 8 and 9.
