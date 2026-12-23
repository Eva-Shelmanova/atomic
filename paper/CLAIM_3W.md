# 3W claim (locked after A36–A37; development only; holdout closed)

On the 3W development wells, run-grouped window accuracy near 96% does not by itself
establish fault diagnosis: well identity alone reaches 90%, although it is much weaker per
well (0.57 against 0.90 for the sensor model). Under the well split, window accuracy is 0.15,
macro recall 0.37 and per-well accuracy 0.41. Class 4, with 74% of windows and recall 0.10,
strongly affects the window score, while class 2 recall is 0.905. In a post-hoc subset of 13
run-split test runs from wells absent from fitting (classes 2, 5, 7, 8 and 9), window accuracy
is 0.86, with one run entirely wrong.

## Same-run comparison

Twelve of those 13 runs were also evaluated in the well split (963 windows). On exactly those
windows, accuracy is 0.848 under the run split and 0.636 under the well split. Transfer
therefore varies by class and well, and the same unseen well can score differently depending
on what else is in fitting. `WELL-00015` was not evaluated in the well split because class 5
was unseen in that fold's fitting wells.

## Weighting

A26/A32 fitting is unweighted. `class_weight` is unset and no `sample_weight` is passed. The
shift of predictions away from class 4 is not a class-weight effect.

## What not to claim

- Do not say that accuracy collapses whenever a well is held out.
- Do not use the pooled top-5% confidence inversion. Descriptively, no fold has top-5% risk
  below 0.280.
- Do not treat the shuffle margin as clean fault signal. With 20 shuffles the smallest
  possible p-value is 1/21. Per-well real accuracy 0.903 against a null maximum of 0.684 is
  the wider margin; macro recall is 0.899 against 0.879.
- Do not claim a 1% selective-risk guarantee.
- Do not use the holdout. The eight unseen holdout wells cover only classes 0, 2, 8 and 9.
