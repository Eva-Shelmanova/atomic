# 3W claim (development only; holdout closed)

This is the writable 3W claim after A30–A33. It is not an abstract and not a 1% guarantee.

## Claim

On the Petrobras 3W development wells, a run-grouped score near 96% does not by itself show
fault diagnosis. Most of that score is available from well identity alone. When the physical
well is held out, accuracy collapses. The collapse is not explained by test classes with zero
training-well support. Inside the one multi-class well that can be tested, the same sensors
do separate fault classes.

## Numbers to use together

Do not quote window accuracy alone.

| Evaluation | Window acc | Macro recall | Mean per-well acc |
|---|---|---|---|
| Run split, sensor ABS | 0.965 | 0.899 | 0.903 |
| Run split, no-sensor well-majority | 0.904 | 0.779 | 0.565 |
| Run split, no-sensor global majority | 0.731 | 0.143 | 0.210 |
| Well split, sensor ABS | 0.152 | 0.367 | 0.406 |
| Well split, no-sensor global majority | 0.743 | 0.143 | 0.217 |

Support on the well split:

- 27,400 evaluation windows have at least two fitting wells of their class; sensor accuracy 0.168.
- 2,962 windows have exactly one fitting well of their class; sensor accuracy 0.0003.
- 498 windows have zero fitting wells of their class and were already excluded.

So the well-split failure is not “the test class was never seen.” Even supported windows stay
near 17% window accuracy. The 0.743 majority figure is window-weighted and dominated by class 4.
Its mean per-well accuracy is 0.217. Sensor well-split accuracy 0.152 is below that
window-weighted majority, and mean per-well sensor accuracy 0.406 is above the per-well
majority 0.217. Both comparisons have to be shown.

## What the controls say

- Label shuffle among the 25 single-class wells, B=20: null run-split accuracy 0.923–0.942.
  Real accuracy 0.965 is above every null draw. Well-label permutation does not fully
  reproduce the sensor score.
- No-sensor well-majority still reaches 0.904. Combined with the shuffle, most of the
  run-split score is well recognition, with a smaller remainder above that baseline.
- `WELL-00014` leave-one-run-out: accuracy 0.941, macro recall 0.917. Fault classes can be
  separated when the well is already known. The other four multi-class wells are unevaluable
  because a minority class has one run.

## Selective prediction

On held-out wells, ABS risk-coverage does not rescue the collapse: risk is 0.945 at 5%
coverage and 0.848 at full coverage. Well-level bootstrap intervals are wide. With about
30 wells, a 1% selective-risk guarantee is not available.

## What this claim does not say

- It does not say that 3W fault signatures never transfer to a new well.
- It does not say that window or run splits are a new discovery; related 3W and bearing
  work already argues for harder grouping.
- It does not treat WINREF or missingness masking as successful fixes.
- It does not use the holdout. Eight holdout wells are absent from the 30 development wells,
  but those files stay unread.

## Pipeline note

A20 well accuracy 0.182 and A26/A32 well accuracy 0.152 use the same 30,362 windows. Report
0.152 for the locked ABS pipeline used in the claim analyses.
