# Pre-registered protocol: paper experiments

Status: APPROVED by the author on 2026-12-15; binding from this commit. No experiment in this file may be run
before that commit. Any later change is a new dated section below, never an edit.

Branch `paper`, started from tag `v1.0-freeze`. The frozen thesis system is not modified;
paper code lives in `paper/` and imports from `atomic/` read-only.

## 0. Data and what is not clean

- NPPAD, 11 trainable scenarios (FLB, LLB, LOCA, LOCAC, LR, RI, RW, SGATR, SGBTR, SLBIC,
  SLBOC), 1111 runs. Probes (ATWS, LACP, LOF, Normal, SP, TT, MD) are never trained on.
- Disclosure: no NPPAD run is untouched. Design choices in the thesis (event memory,
  pairwise feature selection, onset latch, thresholds) were made while looking at
  train/val/test of these same runs, and the old test split was used for debugging
  (thesis D-038, D-039, D-042). A fresh split removes threshold-tuning bias, not design bias.
  The paper says this explicitly. Variable_Power (12 runs) is also touched.
- Severity is a per-scenario file index (1..100, 1..101 for LLB/SLBIC, 1..110 for SGBTR,
  -100..-1 for RI), not a common physical scale. All severity bands are defined by
  rank of |severity| within a scenario, as percentiles.

## 1. Splits (fixed now)

`paper/make_folds.py`, seed 20261215, output `paper/splits/folds.json`,
SHA-256 `44c01f69f8f05046e1861686413ccdd75a40726e2d0ef7657b7fba118937f80a`.

- Final holdout: 222 runs (every 5th run in severity order per scenario, random phase).
  Not loaded by any script until section 7 is reached.
- Development: 5 grouped folds over the remaining 889 runs, stratified by scenario and
  severity rank. Out-of-fold predictions are pooled over all 889 runs.
- Inside each fold, everything that is fitted (scaler, classifier, temperature,
  quantile intervals, verifier thresholds, novelty thresholds, decision margin) is fitted
  on the fold's training runs only; tuning uses an inner run-level split of those runs.

## 2. Leakage guards (hard assertions, fail the run)

1. No run ID in two of {holdout, fold k train, fold k test}.
2. Every fitted object records the run IDs it saw; asserted disjoint from evaluation runs.
3. Onset detection and event memory at time t read only samples <= t (tested by
   corrupting all samples > t and asserting identical output).
4. Hint channels and the label never reach any model input (existing barrier tests).
5. Every result file stores config hash, seed, git commit and folds.json hash.
6. Human check by the author: read `make_folds.py`, the fold loop, and one raw run end to
   end (CSV -> window -> features -> outcome) before results are interpreted.

## 3. Experiment 0: where does the gain come from

Arms: 2 x 2 x 2.

| Factor | Levels |
|---|---|
| inputs | 6 allowed parameters / 82 verifier parameters |
| features | window only / window + event memory |
| decision core | calibrated GBM with abstention / generator + verifier + decision rule |

All arms share the same novelty check (nearest-neighbour distance, thresholds refitted
per fold), so arms differ only in the decision core. The GBM baseline abstains when
max calibrated probability < tau. The thesis system abstains via its decision rule;
for the curve, its score is the leader's support fraction.

Metrics, per window, pooled out-of-fold:
- coverage = share of windows with a diagnosis;
- selective risk = share of wrong diagnoses among diagnosed windows;
- risk-coverage curve and AURC.

Operating points: primary, coverage at selective risk <= 1 %;
secondary, coverage at selective risk <= 0.1 %. The 0.1 % point rests on few, correlated
errors and is reported but does not drive decisions.

Uncertainty: run-level bootstrap, 2000 resamples, runs resampled within scenario;
differences between arms are paired (same resample for all arms). 95 % percentile CIs.

Decision rule (fixed now), on the primary point, thesis system (6 params, memory,
verifier) vs best baseline arm (82 params, memory, GBM with abstention):
- baseline clearly worse: CI of coverage difference excludes 0 and difference >= 2 pp
  -> variant B is viable;
- neither clearly better, but the thesis system is better on probes/LOSO
  (CI excludes 0) -> B reframed as reliability/abstention, or A;
- otherwise -> variant A only, with the 2x2x2 result reported as a negative finding.

Out-of-distribution, all arms: 7 probe runs, and leave-one-scenario-out over the 11
scenarios (share of left-out windows ending NOVEL/UNCONFIRMED/AMBIGUOUS vs wrong
IDENTIFIED), CI by run bootstrap.

## 4. Experiment 1: severity

- P1, interpolation across a gap: training excludes the 40-60th severity percentile
  band of each scenario; tested on that band.
- P2, extrapolation stress test: train <= 60th percentile, test > 70th.
Reported separately from the main result. Expected mechanical effect: quantile intervals
and novelty thresholds fitted on training severities push held-out windows to
UNCONFIRMED/NOVEL. Reported as coverage loss; wrong-diagnosis rate is the safety metric.

## 5. Experiment 2: onset robustness

With fixed recordings, "varying the fault-injection time" and "a prefix of random
length" are the same operation; both are done by one manipulation:
- prefix = the run's own first sample held constant for L steps, L ~ U{5..60}
  (50-600 s), drawn per run from the seed;
- noise per channel: Gaussian, sigma_c from documented instrument accuracy
  (source to be fixed in an addendum before this experiment runs), scaled by
  m in {0, 0.5, 1, 2};
- secondary: linear drift and dropped samples (hold last value), rates fixed in the
  same addendum;
- conditions: train clean / test noisy, and train noisy / test noisy.
Metrics: onset error |t_hat - t_true| (steps), false onsets inside the prefix, and
downstream coverage/risk and LOCA vs LOCAC separation with detected vs true onset.
The Normal run is a secondary check only (it is not stationary).
If the 1 % relative-threshold detector fails at m = 1, that is reported as a result;
a noise-robust detector may then be developed, tuned only on inner training runs.

## 6. Experiment 3: model families and protocols (variant C)

Literature search first: list NPPAD papers, their split protocol and reported numbers.
Then evaluate model families (GBM, 1D-CNN, LSTM or Transformer) under
(a) window-level random split and (b) the run-level folds above. Published numbers are
quoted separately; no claim of reproducing a specific paper unless its code is used.

## 7. Final holdout

Run once, after all choices above are frozen in a dated addendum and committed.
Reported as the paper's headline, with run-level bootstrap CIs.

## 8. Thesis side (separate, on branch `diploma`)

Re-run the frozen v1.0 benchmark unchanged with per-window outputs saved, compute
run-level bootstrap CIs for the headline numbers, and add to the thesis: the CIs, a
statement that the 6-vs-82 comparison confounds data access with architecture, and an
upper bound for "no false diagnoses" on 7 probe runs. Experiment 0's baseline row may be
added, labelled as an additional experiment after the freeze.

## Addendum A1 (2026-12-15, before any experiment was run)

Clarifies section 3; nothing in sections 1-2 changes.

Arms. Nine in total.
- GBM(i, f), i in {6, 82}, f in {W, WM}: one calibrated gradient-boosting classifier
  (same model class and hyperparameters as the thesis generator: HistGradientBoosting,
  300 iterations, learning rate 0.1) on the window features of the i parameters
  (7 per parameter, thesis `window_features`), plus, for WM, the event-memory deltas
  d30/d60/d120 of the same parameters (missing until observed). Diagnosis = argmax;
  abstains when max calibrated probability < tau.
- GV(i, f): the classifier of GBM(i, f) used as generator (top-3), followed by the
  thesis verifier on all verifier parameters, with event memory iff f = WM, and the
  thesis decision rule. GV vs GBM within a cell isolates the verifier.
- T: the thesis configuration (generator = 6 parameters, window only; verifier with
  event memory). This is the "thesis system" of the section 3 decision rule.
  GV(6, W) and GV(6, WM) bracket it.

Shared parts, identical for all arms and refitted per fold: deviation gate (thesis
values, fixed), novelty detector (thesis method, thresholds = 0.99 quantile on tuning
runs). Windows flagged NO_ANOMALY or NOVEL are never diagnosed by any arm.

Fold internals. For test fold k: tuning runs = fold (k+1) mod 5, fitting runs = the
other three folds. Normalisation, constant-channel removal, classifier, temperature,
signatures, novelty reference set are fitted on fitting runs; temperature, novelty
thresholds, verifier structure (min_weight in {0.3, 0.5, 0.7} x onset_top in {15, 30};
window-only fallback min_weight in {0.3, 0.5, 0.7}), margin in {0.05, 0.1, 0.2} and the
abstention threshold are chosen on tuning runs. Contrast mode is fixed as in the thesis
(pairwise with memory, mean without).

Operating point. "Coverage at selective risk <= 1 %" is read as: the abstention
threshold (tau for GBM; the confirm threshold s for GV/T, with s also sweeping the
risk-coverage curve) is the one giving maximum tuning coverage with tuning selective
risk <= 1 %; that threshold is then applied to the test fold, and test coverage and
test selective risk are reported. This tuned-threshold result drives the decision
rule. Coverage read off the pooled test curve at risk <= 1 % ("oracle threshold") and
AURC are reported as secondary. Verifier structure and margin are chosen by the same
criterion. The 0.1 % point is computed the same way.

Order of work. In-distribution comparison and the probe runs first (probe runs = the
106 runs of ATWS, LACP, LOF, MD, Normal, SP, TT, scored with each fold's models);
leave-one-scenario-out second.

Implementation check. The verifier is re-implemented in vectorised form for speed;
before use it is asserted equal to the frozen `HypothesisVerifier.verify_one`
(support ratio to 1e-9 and status) on at least 2000 random (window, hypothesis) cases
per fold.

## Addendum A2 (2026-12-15, after experiment 0 results were seen)

Data defect found while inspecting experiment 0 errors.
- `LOCAC/26.csv` (run 7763026eb508, fold 0) is not a cold-leg LOCA. Its simulator report
  carries malfunction code 3 (the code of all 101 SLBIC runs; the other 98 LOCAC runs carry 2),
  and its first 600 s are identical to `SLBIC/26.csv` (normalised RMS distance 0.000), while
  its distance to its LOCAC neighbours (25, 27, 28) is about 1.0. It is an SLBIC trace filed
  under LOCAC. Because it is labelled LOCAC in training, SLBIC/26 (run 7140e95800e4, fold 3)
  is then diagnosed LOCAC with confidence 1.000 by every arm.
- `LOCAC/30.csv` (run 507c8158f898) also carries code 3, but its data match its LOCAC
  neighbours (distance 0.12-0.25) and no SLBIC run (about 1.0): a report typo only. Kept.

Rule. A run is excluded if (i) its malfunction code differs from the code shared by the
other runs of its scenario and (ii) its first 600 s are within normalised RMS distance 0.05
of a run of the scenario its code belongs to. Criterion (i) is metadata and was checked
for all 1111 trainable runs: only LOCAC/26 and LOCAC/30 fail it, neither is in the holdout,
and only LOCAC/26 also fails (ii). Exclusion list: {7763026eb508}.

Consequences.
- Experiment 0 as already computed (as-published data) remains the primary, pre-registered
  result, and the section 3 decision is taken on it. A re-run with the exclusion list,
  folds otherwise unchanged, is reported as a sensitivity analysis.
- All experiments not yet run (leave-one-scenario-out, sections 4-7) use the corrected data
  (exclusion list applied) as primary and report the as-published result alongside.
- The thesis data check (thesis section 2.3) did not find this defect; this is reported.

## Addendum A3 (2026-12-15, before leave-one-scenario-out was run)

Design of the section 3 leave-one-scenario-out (LOSO) analysis. Data: corrected (A2).
- For each of the 11 scenarios L: the models are trained on the other 10. Fitting runs =
  folds 2, 3, 4 without L; tuning runs = fold 1 without L. Everything is fitted and tuned
  exactly as in experiment 0 (same code path, `fit_score`), operating point tuned for
  selective risk <= 1 % on the tuning runs.
- Evaluation: all development runs of L (all five folds; none was used for fitting or
  tuning). Any diagnosis given on these windows is wrong by construction.
- Metric per arm: share of L windows diagnosed (wrong), and the split of the rest into
  "no event", "new situation" and "abstained". Pooled over the 11 scenarios and per
  scenario; 95 % CI by run-level bootstrap within L. In-distribution coverage on fold 0
  runs of the 10 trained scenarios is reported alongside, to show the cost of each arm's
  caution.
- This analysis cannot change the section 3 decision (taken on the primary result); it
  characterises how each arm fails on an unknown accident.

## Addendum A4 (2026-12-15, before experiment 1 was run)

Design of section 4 (severity). Data: corrected (A2). All nine experiment 0 arms, same code
path (`fit_score`), operating point tuned for selective risk <= 1 % (and 0.1 %).
- Severity percentile of a run = rank of |severity| among all runs of its scenario
  (metadata of all 1111 trainable runs), scaled to 0-100.
- P1, gap interpolation: test = development runs with percentile in [40, 60]; fitting =
  the other development runs of folds 0, 2, 3, 4; tuning = the other development runs of
  fold 1.
- P2, extrapolation: test = development runs with percentile > 70; fitting = runs with
  percentile <= 60 in folds 0, 2, 3, 4; tuning = runs with percentile <= 60 in fold 1.
- Matched control: the same test runs as scored in the corrected experiment 0 re-run
  (`paper/results/exp0_a2`, out-of-fold, neighbours in severity present in training).
- Reported per arm: coverage, selective risk, wrong-of-all, and the split of
  non-diagnosed windows into no event / new situation / abstained, for P1, P2 and the
  control; 95 % CI by run-level bootstrap within scenario. Coverage loss with stable
  wrong-of-all is read as the expected effect of fitted intervals and thresholds; a rise
  in wrong-of-all is the safety-relevant finding.

## Addendum A5 (2026-12-15, before any LOSO or experiment 1 output was read)

Identical recordings. Zhang, Sha and Tao (Applied Sciences 16(19) 9622, 2026,
doi:10.3390/app16199622) report exact duplicate records in NPPAD. Reproduced on our
development and probe runs (holdout not read), comparing time stamps and all values:
- 995 runs, 896 distinct contents. No group of identical runs mixes scenarios.
- One RI group: 15 development runs (RI/-83 ... RI/-100), all 11 points long (110 s),
  spread over all five folds.
- Ten MD groups with 95 runs in total (probe runs only); 15 distinct MD recordings.

Effect on results already reported (experiment 0 as published, A2 re-run): none on any
evaluated window. A run of 11 points gives no window (a window is 12 points), so no test or
tuning window came from these runs, and the 56,081 windows of the corrected development
data are all distinct: no evaluated window had an identical copy in fitting. The
duplicates did enter fitting as repeated copies, in the per-channel normalisation (11
rows each) and in the episode references (novelty centre and scale, the RI event-memory
signature of the verifier), where one recording counted as up to nine runs. That is a
weighting effect, not leakage. Those results stand as reported.

Rules from this addendum on:
1. Guard 1b, added to `fit_score`: no window content (the raw values of its 12 points,
   all channels) may occur in two of fitting / tuning / evaluation parts. Hard assertion
   on corrected data; the as-published replay only records the count, since LOCAC/26
   repeats SLBIC/26 (A2).
2. Data "A5" = A2 plus, for each group of identical recordings, only the member with the
   smallest |severity| kept (ties by run ID). RI/-83 is kept and 14 RI runs dropped (the
   list is fixed in `paper/exp0.py`, `A5_RI_DROPPED`); 85 MD runs dropped, leaving 21
   probe runs, one per distinct recording. 100 runs excluded in total.
3. A5 data is primary for every experiment whose results have not been read: LOSO (A3),
   experiment 1 (A4), experiments 2 and 3. The LOSO run on A2 data, in progress when this
   was written, is kept as a sensitivity analysis; its output had not been read.
4. A4 is amended accordingly: the matched control for experiment 1 is experiment 0
   re-run on A5 data (`paper/results/exp0_a5`, out-of-fold), restricted to the same test
   runs. Experiment 0 on A5 data is otherwise a further sensitivity analysis; the section
   3 decision stays on the as-published data.
5. Probes: MD windows also repeat across the 15 distinct MD recordings (1,428 windows,
   105 distinct). Probe results are reported per run (share of probe runs with any
   diagnosis) as well as per window.
6. Holdout (section 7): immediately before the single evaluation, and before any model
   output on it is computed, the holdout runs are hashed. A holdout run identical to a
   development run, or a holdout window identical to a development window, is excluded
   from the holdout evaluation and the count reported; identical holdout runs collapse by
   the rule in 2. No other holdout content is read before section 7.
7. Guard 5 now also covers the LOSO and experiment 1 scripts, which write `meta.json`
   (git commit, uncommitted-code flag, folds hash, config fingerprint, seed, excluded
   runs). The A2 LOSO run predates this; its provenance is the commit recorded in
   `paper/results/loso/meta.json`, written by hand from git after it finishes.

## Addendum A6 (2026-12-15; exploratory, written after the A2 LOSO sensitivity output was read and before the primary A5 LOSO output existed)

The A2 LOSO run (sensitivity, A5 item 3) showed that windows of a left-out scenario are
mostly diagnosed as one physically close scenario (SGATR <-> SGBTR, LOCA -> LOCAC,
RW -> RI, SLBOC -> SLBIC). To report this, a family-level reading of LOSO is added. It is
exploratory: the idea came from seeing results, so it cannot count as pre-registered and
does not change the A3 measures, which stay primary.
- Families, from the NPPAD scenario definitions (Qi et al. 2022, README Table 1), not from
  the confusions: primary coolant leak {LOCA (hot leg), LOCAC (cold leg), LLB (letdown
  line, auxiliary building)}; steam generator tube rupture {SGATR, SGBTR};
  secondary-side pipe break {SLBIC, SLBOC (steam line), FLB (feedwater line)}; control
  rods {RI, RW}; load rejection {LR}.
- Measure: for each arm, the share of the left-out scenario's windows diagnosed as a
  member of its family, and the share diagnosed outside it; pooled over the 11
  left-out scenarios, 95 % CI by run-level bootstrap within scenario, plus per scenario.
  Script: `paper/loso_families.py`. Run on the primary A5 LOSO and the A2 sensitivity run.
- Reading fixed now: an in-family diagnosis of an unknown scenario is still a wrong
  diagnosis and is reported as such; the family split only says which kind of wrong.

## Addendum A7 (2026-12-15, before the shortcut measurement or experiment 2 was run)

Two data properties found while checking the experiment 2 prefix (see `paper/OBSTACLES.md`
A1, A2), checked on development and probe runs only:
- SLBIC/1-25 (20 development runs, 4 per fold) start from a different plant state than
  the other 854 development runs: 24 channels differ at t = 0, among them sump level LWRB
  4.0 m instead of 0.1 m, thermal power QMWT 3030 instead of 2895 MW, and steam and
  feedwater flows about 5 % higher. Two of the six thesis parameters (TAVG, PSGA) are
  among the 24.
- Seven channels (WECS, HTR, RHMT, RHFL, RH, WCHG, RBLK) change by more than 1 % between
  the first two samples of every run, including the Normal run: a simulator start-up
  artefact.

Shortcut measurement (new experiment S; A5 data; exp0 fold design; all nine arms through
`fit_score`; script `paper/exp_shortcut.py`):
- delta = initial state of SLBIC/1-25 minus the common initial state (per channel, raw
  units).
- Counterfactual "add": every test run of the ten other scenarios, shifted by +delta at
  all time steps. Counterfactual "remove": SLBIC/1-25 test runs shifted by -delta.
  Memory features are differences from t = 0 and do not change; window levels do.
  Counterfactual runs are evaluation-only copies; fitting and tuning are unchanged.
- Correctness check: original test outputs must equal `paper/results/exp0_a5`.
- Reported per arm at the 1 % operating point: share of "add" windows diagnosed SLBIC
  (original vs shifted), share whose diagnosis changes, share flagged new; for "remove",
  coverage and correct-diagnosis share on SLBIC/1-25 (original vs shifted).
- Data-level: per channel AUROC of the window mean for SLBIC/1-25 windows vs all other
  development windows.
- Reading fixed now: any rise in SLBIC diagnoses on other scenarios caused by the static
  offset alone is shortcut reliance; its size is the result. No threshold for "large".

Experiment 2 data rules (fixed now, before its noise values are set in a later addendum):
- SLBIC/1-25 are excluded from the primary experiment 2 analysis (a prefix built from a
  run's own first sample would reveal them); included in a sensitivity run.
- The onset detector ignores the seven start-up artefact channels; a sensitivity run
  includes them. They remain classifier inputs after the detected onset.

Observation recorded for later analysis design: in experiment 1, the systematic errors
fall on the first window of a run (0-120 s), e.g. every RW test run's first window
diagnosed RI by GV_82_WM and T in P1. Experiment 2 reports errors by time since onset.

## Addendum A8 (2026-12-15; venue decision and added scope, before any added analysis was run)

Decision by the author: the paper targets TMLR (Transactions on Machine Learning
Research), pitch 1 in `paper/VENUES.md`: a pre-registered stress test of selective fault
diagnosis. A follow-up for an AAAI-level conference (2027-28) is possible and is not part
of this protocol. Everything already run stays as reported; the additions below are
evaluated on the same folds, designs and operating points.

Added analyses on NPPAD (A5 data):
1. Standard baselines for selective prediction and unknown-class flagging, on the same
   features and folds:
   - maximum softmax probability (= the GBM arms);
   - energy score from the GBM raw outputs;
   - class-conditional Mahalanobis distance (shared covariance, fitting windows);
   - k-nearest-neighbour distance to fitting windows;
   - an ensemble of 5 GBMs with different seeds (disagreement as the score);
   - split-conformal prediction sets (class-conditional), with abstention unless the set
     is a single class.
   Each is reported in distribution (coverage at the 1 % and 0.1 % points), in LOSO
   (wrong share, family split) and on probes. Thresholds are tuned on the tuning fold
   only, as before.
2. One sequence model: a 1D convolutional network on the raw 12 x C window (with and
   without the memory features), trained on fitting runs, early stopping on tuning runs.
3. Seeds: headline arms re-run with model seeds 42-46; the spread is reported.

Second testbed: the extended Tennessee Eastman process data (Reinartz, Kulahci, Ravn 2021,
CC0, doi:10.11583/DTU.13385936), operating mode 1. Rules fixed now:
- Before the design addendum for this testbed (A9), only metadata may be read: group
  structure, run counts, array shapes, fault timing (`idv_init`) and labels. No process
  values.
- A9 fixes all of the following:
  - the run subset, by a deterministic rule on run indices (the server allows about
    0.1-0.3 MB/s, so not all 500 runs per fault are used);
  - a holdout of every 5th run per fault and magnitude, set aside before any values are
    read;
  - window length and stride for the 3-minute sampling;
  - fault families, from the published fault descriptions (type of disturbance: step,
    random variation, slow drift, sticking, unknown), not from results.
- No fault is removed for being hard to detect. Faults known in the literature to be
  nearly undetectable are kept and reported per fault. Simulations that ended in an
  emergency shutdown are reported separately.
- Mapping of the tests:
  - in-distribution: grouped folds by run;
  - leave-one-fault-out;
  - magnitude interpolation: 50 % held out;
  - magnitude extrapolation: fit on 25 % and 50 %, test on 100 %;
  - onset: the recorded normal operation before fault activation is the prefix; the
    simulator's own measurement noise is kept;
  - false alarms on setpoint-variation runs (normal operational transients).
- The NPPAD-specific thesis system (T: six channels, thesis thresholds) is not ported.
  GBM, GV and the baselines in 1 are.

## Addendum A9 (2026-12-15; Tennessee Eastman design, before any process values were read)

Metadata read so far, nothing else: file `TEP_Mode1.h5`, 54 process columns (time + 53
variables), 28 faults under `Mode1/SingleFault/SimulationCompleted` (IDV1-IDV28), each
with magnitude groups (100, 75, 50, 25 %) of numbered runs (`Run1`, `Run2`, ...).

Network constraint: this machine reaches the data at about 0.03-0.7 MB/s (DTU, Harvard
and GitHub all measured), so the full file (24 GB) is not downloaded. Runs are read
remotely, one at a time, through `paper/tep_remote.py`, and cached locally outside the
repository.

Subset and holdout, by run number only (no values involved):
- Per fault and magnitude, the 25 completed runs with the smallest run numbers.
  Fewer than 25: all of them, reported.
- Holdout: the 5th, 10th, ..., 25th of those (5 runs). Their values are not fetched
  before section 7.
- Development: the other 20, split into the same five-fold scheme as NPPAD (fold = rank
  among the 20, modulo 5, with the same seed-based phase). Runs are the grouping unit.
- Normal operation: the setpoint-variation runs with magnitude 100 (no change), the
  smallest 25 run numbers, the same holdout rule. Setpoint-change runs (other magnitudes,
  step profile only) are a later phase if bandwidth allows; they are used only as
  non-fault transients for false alarms.

Windows and memory, scaled to the 3-minute sampling (fault effects develop over hours):
- window 20 samples (60 min), stride 10 (30 min);
- memory features = change since onset at 5, 10 and 20 samples (15, 30, 60 min), the
  same 1:2:4 ratio as NPPAD's 30/60/120 s;
- onset = the fault activation time recorded in `idv_init` (onset-given condition);
  the onset-detected condition follows experiment 2's rules.
- Windows before onset are labelled normal, never a fault.

Fault families (for the A6-style reading), fixed before any values are read:
- IDV1-7 step, IDV8-12 random variation, IDV13 slow drift, IDV14-15 sticking, IDV16-20
  unknown type (Downs & Vogel 1993), IDV21 constant valve position (sticking family).
- IDV22-28: the type given in the dataset publication's fault table (Reinartz et al.
  2021) or in the revised simulator's documentation (Bathelt et al. 2015). It is copied
  into this protocol before any IDV22-28 values are read.

Tests: as listed in A8, with these runs and windows. The six-channel thesis system T is
not ported.

## Addendum A10 (2026-12-15; Tennessee Eastman corrections, before any process values were read)

Read since A9, nothing else: group and run names; array shapes; `idv_init`,
`setpoint_init` and `time_info` of fetched runs; the dataset Readme (`Readme.html` in the
figshare record); the revised simulator's paper (Bathelt, Ricker, Jelali, "Revision of
the Tennessee Eastman Process Model", ADCHEM 2015 / IFAC-PapersOnLine 48(8), Tables 2
and 5). Process values of fetched development runs are on disk and have not been looked
at.

Findings:
1. `idv_init` is a 3 x 28 table (one column per IDV): magnitude before activation,
   magnitude after activation, activation time in hours. In all 87 runs checked, exactly
   the run's own fault is active, at its group's magnitude, switching on at 30 h. Each run
   is 100 h, 2001 samples (`processdata` 2001 x 54, column 0 = time in hours).
2. IDV6 at 100 % has no completed simulation: all are under
   `SingleFault/SimulationStopped` (emergency shutdown). Under A9 ("fewer than 25: all of
   them, reported") the group is empty; under A8 stopped simulations are reported
   separately. Tests that need IDV6 at 100 % (magnitude extrapolation) run without IDV6
   and say so.
3. The A9 normal-operation path `SpVariation/SimulationCompleted/SP1/tRamp_0/SpMagnitude100`
   is one simulation, not a group of numbered runs. There are 60 such simulations
   (SP1-SP12 x ramp 0, 10, 20, 30, 40 h); in each, no IDV is active and the final
   setpoints equal the initial ones (Readme: magnitude 100 = 100 % of the initial value).
   `time_info` holds no seed, so whether they are distinct simulations is not known.
4. Error in A9: IDV21 is not a sticking valve in this dataset. The data were generated
   with the revised simulator of Bathelt et al. (Readme), whose Table 5 lists IDV21-28 as
   random variations: IDV21 A feed temperature (stream 1); IDV22 E feed temperature
   (stream 3); IDV23 A feed pressure (stream 1); IDV24 D feed pressure (stream 2); IDV25 E
   feed pressure (stream 3); IDV26 A and C feed pressure (stream 4); IDV27 pressure
   fluctuation in the cooling water re-circulating unit of the reactor; IDV28 the same for
   the condenser. "Constant valve position" for IDV21 belongs to an older extension of the
   benchmark. Table 2 of the same paper lists IDV16, 17, 18 and 20 among the
   random-variation disturbances (16-18 "originally specified as unknown").

Rules (they replace the corresponding A9 rules):
- Families: step IDV1-7; random variation IDV8-12 and IDV21-28; slow drift IDV13;
  sticking IDV14-15; unknown IDV16-20. Downs & Vogel's "unknown" is kept for 16-20; the
  Bathelt description is reported in the paper, not used for grouping.
- Inputs: the time column (column 0 of `processdata`) is never a model input. With the
  onset at 30 h in every run, time alone would identify fault windows (section 2,
  hint-channel guard).
- Window labels: a window takes the run's fault label if its last sample is at or after
  the activation time; otherwise it is normal.
- Onset condition: the prefix is the recorded 0-30 h of normal operation, the same length
  in every run. Detection delay is measured from 30 h; false alarms are counted on
  windows ending before 30 h and on normal-operation runs.
- Normal-operation runs: the 60 magnitude-100 simulations, ordered by SP number, then ramp
  time.
  - Holdout: the ramp-40 simulation of each SP (every 5th in this order; 12 runs), not
    fetched before section 7.
  - Development: the other 48. Before any other use, their `processdata` arrays are
    hashed (values used only for equality, as in A5); identical simulations collapse to
    the first in the order, and the count is reported. Holdout normal runs are hashed at
    section 7 under the same rule.
  - Folds: the A9 scheme on the distinct development runs.
  - Normal windows come from two sources: the 0-30 h part of every fault run (A9) and the
    normal-operation runs. If fewer than 5 distinct development normal runs remain, the
    normal-operation runs are not used for fitting, only for false-alarm counts over
    100 h; reported.
- Reader: `paper/tep_remote.py` keeps HTTPS connections open (a new connection costs
  3-4 s; the presigned URL is valid for 10 s) and the fetch runs in four parallel parts
  (commit 86663f9). The subset rule is unchanged. Manifest `paper/splits/tep_subset.json`
  (names only): 111 fault groups x (20 development + 5 holdout), IDV6_100 empty, normal
  operation per this addendum.

## Addendum A11 (2026-12-15; Tennessee Eastman time grid, before any process values were read)

Read since A10: the time column (column 0 of `processdata`) of all 2220 development fault
runs and the 4 distinct normal runs; `idv_init` of all of them. No other values.

Findings:
- All 2220 development fault runs are on disk, none failed, no holdout run was fetched.
  Every run has its own fault active at its group's magnitude, switching on at 30 h.
- Magnitude-100 runs have 2001 samples, from t = 0 to 100 h. All other runs (75, 50,
  25 % and normal operation) have 2000 samples, from t = 0.05 h to 100 h. The grids are
  otherwise identical (3-minute steps). The format differs with the label.
- Normal-operation duplicate check (A10): 48 development runs, 4 distinct (one per ramp
  time; the SP index does not change a no-change simulation). Under A10 they are used for
  false-alarm counts only.

Rules:
- The t = 0 sample is dropped wherever present, so every run has the same 2000-sample
  grid, t = 0.05 ... 100 h. Windows (20 samples, stride 10) start at the first sample of
  this grid.
- Window labels (replaces the A10 rule): a window takes the run's fault label if its last
  sample is strictly after the activation time (30 h); otherwise it is normal. The sample
  stamped 30.0 h is the activation instant and carries no fault effect yet.
- Memory features use the sample at the activation time (onset-given) or at the detected
  onset (onset-detected) as the reference.

## Addendum A12 (2026-12-16; implementation of the A8 additions on NPPAD, before any of their outputs was read)

A8 named the added baselines, the sequence model and the seeds; this fixes what it left open. Data: A5.
Designs: the experiment 0 folds (in distribution, plus the 21 probe runs) and the A3 LOSO design.
Code: `paper/exp_baselines.py` (runs), `paper/exp_baselines_report.py` (measures). The code was debugged on
fold 0 with only run times and the equality checks below printed; those outputs were deleted unread.
The 1D-CNN code had not been run when this was committed (torch was still being installed). A change
needed only to make it run is a bug fix; any change to a CNN setting below gets its own addendum before
any CNN output is read.

Common to every added arm:
- Inputs: the four experiment 0 cells (6 or 82 parameters; window features W, or window plus event memory
  WM), the same features as the GBM arms.
- A window can be diagnosed only if it passes the shared deviation gate. Two variants:
  - "shared" (primary): it must also pass the shared novelty detector, as in every experiment 0 arm, so
    arms differ only in their score and prediction;
  - "own": gate only, so the arm's own score is its only check for an unknown situation.
- Threshold: diagnose if and only if score >= t, with t chosen on the tuning runs by the A1 rule (maximum
  tuning coverage with tuning selective risk <= 1 %, and separately <= 0.1 %; `exp0.pick`), for each variant.
- Prediction: the cell's seed-42 GBM (argmax of temperature-scaled probabilities), unless stated below.

Score arms:
- MSP: the experiment 0 GBM arms. Recomputed and asserted equal, bit for bit, to the stored experiment 0
  (A5) and LOSO (A5) outputs: predictions, scores, diagnoses and tuning points. The shared gate and
  novelty outputs are asserted equal as well. This checks that the added arms run on the same data,
  folds and shared parts.
- ENERGY: log-sum-exp of the GBM's raw multiclass outputs, temperature 1 (Liu et al. 2020).
- MAHA: missing event-memory deltas (not yet observed) set to 0, features standardised on fitting windows
  (constant ones dropped); class means and one shared covariance on fitting windows, with Ledoit-Wolf
  shrinkage; score = minus the smallest squared class Mahalanobis distance (Lee et al. 2018, on features).
- KNN: the same standardised features; score = minus the Euclidean distance to the 50th nearest fitting
  window (Sun et al. 2022).
- ENSMI, ENSMSP: GBMs with model seeds 42-46, each temperature-scaled on the tuning runs; prediction =
  argmax of the mean probability. The only randomness in scikit-learn's HistGradientBoosting here is its
  early-stopping split (10 % of fitting windows, on above 10,000 windows), so members differ by that alone;
  this is the A8 definition and is reported as such. ENSMI (primary, "disagreement"): minus the mutual
  information (entropy of the mean minus mean member entropy). ENSMSP (secondary): maximum mean probability.
- CONF, CONFX: class-conditional split conformal on the uncalibrated seed-42 GBM probabilities;
  nonconformity 1 - p(true class); calibration windows = the tuning windows that can be diagnosed in the
  variant; quantile of class c = the ceil((n_c + 1)(1 - alpha))-th smallest score (none if that exceeds n_c,
  so c is always in the set); a diagnosis only when the set holds one class, which is the prediction.
  - CONF (primary): alpha from {0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, ..., 0.50} chosen by the A1 rule
    on the tuning runs, which then serve as both calibration and selection set (optimistic; stated).
  - CONFX (secondary): alpha fixed at 0.01 and 0.001, the textbook use. Its guarantee (true class outside
    the set for at most alpha of each class's windows) bounds wrong-of-all, not selective risk, and needs
    exchangeable windows; windows of one run are not exchangeable.

1D-CNN (A8 item 2):
- Input: the raw 12-point window of the cell's channels, scaled with the fitting-run mean and standard
  deviation (the experiment 0 normalisation). Windows are asserted identical to the experiment 0 windows
  (guard 1b hashes). WM appends the cell's event-memory deltas (missing = 0) after the convolutions.
- Network: two 1-D convolutions (64 filters, kernel 3, padding 1, ReLU), flattened (64 x 12), memory
  appended, a dense layer of 128 with ReLU and dropout 0.2, a dense output layer over the classes.
- Training: cross-entropy without class weights, Adam (learning rate 1e-3, weight decay 1e-4), batch 256,
  at most 60 epochs; early stopping on the tuning-run cross-entropy (patience 8, best epoch kept); then
  temperature on the tuning runs and abstention on the maximum probability, as for the GBM. CPU,
  deterministic algorithms.
- All four cells, in distribution, probes and LOSO. The settings are not tuned: the CNN is one reasonable
  sequence model, not an optimised one, and the paper says so.

Seeds (A8 item 3):
- All nine experiment 0 arms re-run through `exp0.fit_score` with model seeds 43-46 (seed 42 is experiment 0
  itself), in distribution and LOSO. Only the GBM seed changes; for GV and T this changes the generator's
  hypotheses. The single-seed MSP arms of the baseline run must equal these GBM outputs (asserted in the report).
- CNN: model seeds 42-46 in distribution for the two 82-parameter cells; seed 42 only elsewhere.
- Reported per arm: mean, standard deviation, minimum and maximum over the five seeds of in-distribution
  coverage at the 1 % point and of the LOSO wrong share, and T - GBM_82_WM (with its CI) per seed.

Measures, as for experiment 0, A3, A5 item 5 and A6:
- In distribution: pooled out-of-fold coverage, selective risk and wrong-of-all at the 1 % and 0.1 % points,
  95 % CI by the run-level bootstrap of `exp0_report.py` (same resamples), and the paired coverage
  difference to GBM_82_WM.
- Probes: number of the 21 probe runs with any diagnosis, and the share of windows.
- LOSO: wrong share with a run-level bootstrap within each left-out scenario, paired across arms; the
  paired difference to GBM_82_WM; the A6 family split (exploratory, as in A6); coverage on the fold-0 runs
  of the trained scenarios.

Reading fixed now: these rows are added comparisons. They do not change the section 3 decision (taken on
seed 42, as-published data) or the A3 measures; the seed spread qualifies that decision and is reported
next to it. No threshold for a "large" difference is set.

## Addendum A13 (2026-12-16; written after the A12 report was read)

Status. The A12 report has been read. In it, class-conditional split conformal (CONF, 82 parameters with
memory) cut the LOSO wrong share from 0.519 to 0.360 at a 1.2 pp in-distribution coverage cost. That was one
model seed and one arm of about seventy. Part 1 below is therefore a robustness check of a result already
seen, and is reported as such. Part 2 is a confirmatory hypothesis for the second testbed. It is fixed before
any Tennessee Eastman model has been fitted and before any process values have been analysed (A10, A11: only
time stamps, `idv_init` and equality hashes have been read).

Part 1, NPPAD (A5 data): conformal seed check.
- Arms: CONF and CONFX (A12 definitions) for the cells 82_WM (primary) and 6_WM, with model seeds 42-46. At
  each seed, the reference is MSP of the same cell and seed, which is the experiment 0 GBM arm at that seed.
  Variant "shared" is primary; "own" is reported.
- Code: `paper/exp_baselines.py conf indist|loso`; report `paper/exp_conf_report.py`. Hard assertions: at seed
  42 the conformal outputs equal the stored A12 outputs; at every seed the MSP arm equals the stored GBM arm
  (`exp0_a5`, `loso_a5`, `seeds_a5`, `seeds_loso_a5`). The prediction-set size of every window is stored.
- Measures per seed:
  - LOSO: wrong-share difference CONF - MSP, paired run-level bootstrap within each left-out scenario
    (B = 2000).
  - In distribution: coverage difference at the 1 % and 0.1 % points, paired, with the `exp0_report.py`
    resamples.
- Reading fixed now: the 82_WM conformal LOSO advantage is called seed-robust if, at all five seeds,
  (a) the 95 % CI of the LOSO difference lies below 0, and
  (b) the in-distribution coverage difference at the 1 % point is no worse than -2 pp (point estimate).
  Otherwise the paper reports the advantage as seed-dependent, with the per-seed numbers.
- Descriptive: why CONF abstains. Among eligible windows without a diagnosis, the share whose prediction set
  is empty and the share whose set holds two or more classes, in distribution and in LOSO.

Part 2, Tennessee Eastman: confirmatory hypothesis H1.
- H1: in the leave-one-fault-out test at the 1 % operating point, CONF (A12 definition) gives a lower wrong
  share on the left-out fault than MSP of the same GBM, in the same cell.
- Measures:
  - Wrong share: the share of the left-out fault's windows after activation (A11 labelling) that receive a
    diagnosis naming any trained fault. Pooled over all left-out faults, windows weighted. Paired run-level
    bootstrap within each left-out fault, 95 % CI.
  - In-distribution coverage: the share of test-fold windows after activation that receive a fault
    diagnosis, at the 1 % point, with a paired run-level bootstrap.
- H1 is supported if, at model seed 42:
  (a) the CI of the CONF - MSP wrong-share difference lies below 0, and
  (b) CONF's in-distribution coverage is no more than 2 pp below MSP's (point estimate).
  It is also reported for seeds 42-46, and called robust if it holds at all five.
- H1 is the only confirmatory comparison on Tennessee Eastman: one primary cell, one test. Everything else
  there is descriptive, including per-family and per-fault results and the set-size breakdown.
- The Tennessee Eastman design addendum (A14) fixes the primary cell, the features, how normal operation
  enters the classifier, the gate and novelty parts, and the tuning rule. These apply to both arms together.
  A14 is written before either arm is run on Tennessee Eastman values and may not refer to any model output
  on them.
- If H1 is not supported, the paper reports the NPPAD conformal result as specific to that testbed.

## Addendum A14 (2026-12-16; Tennessee Eastman design, phase 1, before any model was fitted on Tennessee Eastman values)

Read since A11: the array names and shapes of the fetched files. The pipeline `paper/tep_exp.py` has loaded the
development runs once. It computed window features and ran its data assertions: time grid, `idv_init`
against each run's label, and guard 3. It printed only the window count (442,576 windows, 2,224 runs). It was
stopped before the gate, the novelty detector or any model was fitted, because A13 requires this addendum first.

Scope of phase 1: onset given; in distribution, leave-one-fault-out (LOFO), and false alarms of the gate.
Magnitude interpolation and extrapolation, the onset-detected condition and setpoint transients are phase 2,
with their own addendum.

Data, folds, classes:
- Development fault runs: 111 groups x 20 = 2,220 (IDV6_100 is empty, A10). Normal-operation runs: the 4
  distinct ones (A11), used for false-alarm counts only.
- Folds: `paper/tep_make_folds.py`, output `paper/splits/tep_folds.json`, SHA-256
  `3988a33a57b34b183affe675e7c8d2a859c59798c0965d3380023abd8d421c2e`. Per fault-magnitude group, the 20
  development runs (ascending run number) are dealt round-robin over 5 folds from an offset drawn from seed
  20261215, as `make_folds.py` does. This gives 444 runs per fold, 4 per group.
- Classes: the 28 faults IDV1-28; the magnitudes of a fault are one class.

Windows and features (A9, A11):
- 20 samples, stride 10, on t = 0.05 ... 100 h: 199 windows per run. A window is a fault window if its last
  sample is after 30 h (140 per fault run); otherwise it is a normal window (59 per fault run).
- Inputs: the 53 process variables of `processdata`. Never the time column (A10). `additional_meas` was not
  fetched and is not used. Channels constant on the fitting runs are dropped.
- Window features: the 7 statistics per channel used by the NPPAD arms (`exp0.z_gen7`), scaled with the
  fitting runs' mean and standard deviation.
- Memory features (onset given): the change from the sample at 30.0 h to 5, 10 and 20 samples later, each
  missing until observed, scaled by the standard deviation (`exp0.z_onset`).
- Cells: all_W and all_WM. The primary cell for H1 is all_WM.
- With the onset given, diagnosis is attempted only on fault windows. The classifier is fitted on fault
  windows only, so it has no normal class. Normal windows enter through the gate.

Fitting, tuning, evaluation:
- In distribution: the experiment 0 design (fit on three folds, tune on fold k+1, test fold k).
- LOFO: the A3 design with faults in place of scenarios. Fit on folds 2-4 without fault F; tune on fold 1
  without F; evaluate all development runs of F (all magnitudes) and fold 0 of the other faults.
- For compute, fitting uses every 4th window of the grid (start index a multiple of 40 samples): 35 fault
  windows per run, about 46,600 per fold. Tuning and evaluation use all windows.

Shared parts:
- Gate. It replaces the NPPAD thesis gate, whose rule (1 % relative change since onset) does not transfer to
  the noisy Tennessee Eastman measurements.
  - Statistic: the squared Mahalanobis distance of a window's all_W features from the mean of the normal
    windows of the fitting runs, with a Ledoit-Wolf covariance.
  - Threshold: the 0.99 quantile over the normal windows of the tuning runs. A window above it passes.
  - A fault window below the threshold is never diagnosed; it is reported per fault as a missed detection.
- Novelty detector: the thesis method with unchanged settings (as in A1). Episodes are the memory deltas
  (5, 10, 20 samples) of the fitting runs; thresholds are 0.99 quantiles over the tuning fault windows.
- Variants "shared" (gate and novelty; primary) and "own" (gate only), as in A12.

Arms:
- As in A12, through the same code (`exp_baselines`): MSP, ENERGY, MAHA, KNN, ENSMI, ENSMSP, CONF, CONFX.
- PCT (descriptive): CONF's class quantiles used as per-class thresholds. The argmax class c is diagnosed if
  p_c >= 1 - q_c; there is no single-class condition. Alpha is chosen by the A1 rule. PCT separates "per-class
  thresholds" from "single-class set" in the NPPAD conformal result (A13).
- Seeds: model seeds 42-46 in the primary cell (MSP, CONF, CONFX, PCT; the ensemble is built from these);
  seed 42 only in all_W.
- Thresholds are tuned on the tuning runs' fault windows by the A1 rule (maximum tuning coverage with tuning
  selective risk <= 1 %, and <= 0.1 %).
- Not in phase 1:
  - GV, listed in A8. Experiment 0 and A12 settled the decision-core question on NPPAD, and porting the
    verifier needs its own tuning grid. If it is run later, it is descriptive.
  - The 1D-CNN: phase 2, descriptive.

Measures (report `paper/tep_report.py`):
- H1 exactly as in A13: LOFO wrong share, and in-distribution coverage on the test folds' fault windows.
- Descriptive:
  - in distribution: coverage, selective risk and wrong-of-all at 1 % and 0.1 %, run-level bootstrap within
    each fault;
  - LOFO: wrong share with the A10 family split, per fault and per family;
  - gate false alarms on the normal windows of test runs and on the normal-operation runs;
  - missed detections per fault.

Guards: 1 and 1b (runs and window contents disjoint, holdout never read), 3 (causality, 12 runs), 4 (the time
column is never an input; `idv_init` is asserted against every run's label), 5 (`meta.json` with commit,
uncommitted flag and folds hash).

Reading fixed now: H1 as in A13. Faults known to be hard to detect (for example IDV3, IDV9, IDV15) stay in
(A8). Their windows mostly fail the gate, so they count as neither diagnosed nor wrong; they are reported per
fault.

## Addendum A15 (2026-12-21; Experiment 3 design — window-level vs run-level split across model families, before any Experiment 3 run)

Status since A14: Tennessee Eastman phase 1 (`paper/tep_report.py`, `paper/results/tep/report.json`) has been
read. Confirmatory hypothesis H1 (A13 part 2) is **not supported** (`supported_at_seed_42 = False`,
`robust_all_seeds = False`): on `all_WM` (`shared`, 1 %), `CONF` reduces LOFO wrong share (0.078 -> 0.022 at
seed 42), but in-distribution coverage collapses by 22.0 to 44.0 pp across seeds 42-46 (well beyond the 2 pp
bound) because hard-to-detect faults leave too few eligible tuning windows per class, forcing infinite
class-conditional quantiles and eliminating singleton sets. The NPPAD conformal result is therefore reported
as specific to NPPAD, and the small-\(n_c\) collapse is reported as a structural failure mode of
class-conditional split conformal prediction under unequal fault detectability.

Literature search (PROTOCOL section 6): compiled in `paper/lit_nppad.md` before running Experiment 3. Published
numbers are quoted separately; no claim is made of reproducing any specific paper.

Experiment 3 design (A5 data, development runs only, holdout never read; script `paper/exp3.py`, report
`paper/exp3_report.py`):
- Purpose: isolate the inflation caused by splitting overlapping windows randomly instead of grouping by run,
  holding data, channels, windowing, and model families fixed.
- Inputs: the 82 observable non-constant channels (`82_W` window-only and `82_WM` window + event memory;
  12-step windows, stride 6, 56,081 windows across 874 development runs).
- Model families (3 families, model seed 42):
  1. **GBM**: `HistGradientBoostingClassifier` (experiment 0 settings) on `z_gen7` (+ `z_onset` for `WM`).
  2. **1D-CNN**: exact A12 architecture (`Conv1d(C,64,3) -> ReLU -> Conv1d(64,64,3) -> ReLU -> flatten (+ mem)
     -> Linear(128) -> ReLU -> Dropout(0.2) -> Linear(K)`) on raw standardised 12 x C windows.
  3. **GRU**: 2-layer GRU (`hidden = 64`, `dropout = 0.2`) on raw standardised 12 x C windows, final hidden
     state (+ mem) -> `Linear(128) -> ReLU -> Dropout(0.2) -> Linear(K)`, same optimiser (`Adam(1e-3,
     wd=1e-4)`), batch 256, max 60 epochs, early stopping on tuning cross-entropy (patience 8), deterministic CPU.
- Split protocols (exact same 56,081 windows, 5-fold CV, 3:1:1 fit:tune:test):
  - `run`: the pre-registered grouped run-level folds (`paper/splits/folds.json`, guards 1 and 1b enforced;
    normalisation fitted on fitting runs).
  - `win`: stratified 5-fold random split over windows (`StratifiedKFold`, seed 20261215, fold k test,
    (k+1) mod 5 tune, other 3 fit; normalisation fitted on fitting windows so only window-split leakage is
    measured, not global scaling leakage).
- Calibration & selective abstention: temperature scaling on tuning windows; thresholds tuned on tuning windows
  by the A1 rule for selective risk <= 1 % and <= 0.1 %, reported under both `all` (unfiltered MSP, directly
  comparable across protocols without run-level novelty reference sets) and `own` (shared deviation gate only).
- Measures (pooled out-of-fold over all 56,081 windows, aligned window-for-window between protocols):
  - plain closed-set accuracy and macro-F1;
  - selective coverage and realised selective risk at 1 % and 0.1 %;
  - paired inflation (`win - run`) with 95 % run-level bootstrap CIs (B = 2000, seed 20261215, resampled within
    scenario).
- Reading fixed now: descriptive protocol benchmark; no threshold for "large". Every arm and metric is reported.

## Addendum A16 (2026-12-21; Experiment 3 summary and TEP Phase 2 design, before SP fetch or Phase 2 is run)

Experiment 3 (`paper/results/exp3/report.json`) completed cleanly on all 56,081 windows (873 runs).
Window-level random splitting places 100 % of development runs (873/873) in both fitting and test in every
fold (vs 0/873 under the run split) and inflates every metric:
- Plain accuracy (`win - run`, 95 % run-level bootstrap CI): `GBM_82_W` 0.8847 -> 0.9870 (+10.23 pp [+9.09,
  +11.38]); `CNN_82_W` 0.8796 -> 0.9129 (+3.32 pp [+2.21, +4.47]); `CNN_82_WM` 0.9564 -> 0.9924 (+3.60 pp
  [+2.54, +4.74]); `GRU_82_W` 0.8739 -> 0.9022 (+2.83 pp [+1.66, +4.01]); `GRU_82_WM` 0.9653 -> 0.9889
  (+2.35 pp [+1.48, +3.30]); `GBM_82_WM` 0.9976 -> 0.9999 (+0.24 pp [-0.01, +0.64]).
- Selective coverage inflation (`all`, 1 % target): `GBM_82_W` +18.7 pp (0.808 -> 0.995), `CNN_82_W` +13.3 pp,
  `CNN_82_WM` +15.3 pp (0.847 -> 1.000), `GRU_82_W` +11.4 pp, `GRU_82_WM` +6.0 pp. At 0.1 % target, inflation
  reaches +20.9 pp (`GBM_82_W`), +28.9 pp (`CNN_82_W`), and +38.7 pp (`CNN_82_WM`, 0.591 -> 0.978), while
  window splitting masks the 2-6x risk overshoot that appears on unseen runs.

TEP Phase 2 design (development runs only, holdout never read; scripts `paper/tep_fetch_sp.py`,
`paper/tep_phase2.py`, `paper/tep_phase2_report.py`):
1. **Smoothed pre-onset memory (`all_WM_smooth`)**: to test whether Phase 1's in-distribution memory sign
   reversal (`MSP_all_WM` 0.513 vs `MSP_all_W` 0.591) is caused by subtracting a single noisy sample at
   30.0 h, replace the single-sample baseline with the causal 20-sample pre-onset window mean ending at
   `onset_idx`, and replace single-sample endpoints at `onset_idx + {5, 10, 20}` with trailing 5-sample
   means (strictly causal, guard 3 verified). Evaluated on all 5 folds alongside `all_W` and `all_WM`.
2. **Online causal onset detection (`onset`)**: on each 199-window test run (444 runs/fold x 5 = 2,220 runs)
   and the 4 distinct 100 h normal-operation runs, scan windows sequentially with the fold's Phase 1
   Mahalanobis gate. Detected onset window `w_hat` is the first window with `k_persist in {1, 2}` consecutive
   gate triggers; causal anchor sample is the last sample of window `w_hat - k_persist` (or 0 if `w_hat < k_persist`).
   Reports pre-onset false-alarm run share, post-onset detection rate, missed-run share, detection delay in
   hours (median, IQR, p90), normal-run trigger rate, and downstream coverage/selective risk/pre-onset false
   diagnoses for `all_W`, `all_WM`, and `all_WM_smooth` (`shared` and `own`, 1 % and 0.1 %).
3. **Setpoint-change transient false alarms (`sp`)**: fetch all non-100 step-profile runs under
   `Mode1/SpVariation/SimulationCompleted/SP*/tRamp_0/SpMagnitude*` (67 runs total), ordered by `(SP index,
   numeric magnitude)`, holding out every 5th run (13 holdout runs never fetched; 54 development runs fetched
   to `~/Documents/datasets/tep/runs/SPV_*.npz`, manifest `paper/splits/tep_sp_subset.json`). Score all 54
   runs x 199 windows with each of the 5 Phase 1 fold gates and classifiers (`k_persist in {1, 2}`, `shared`
   and `own`, 1 % and 0.1 %), reporting window-level and run-level false-alarm and false-diagnosis rates.
4. **Magnitude interpolation (M1) and extrapolation (M2)** (`mag`):
   - M1: 50 % magnitude held out (fit on 25/75/100 % in folds 0,2,3,4; tune on 25/75/100 % in fold 1; test on
     all 50 % development runs across all 28 faults).
   - M2: train/tune on 25 % and 50 % (same 4:1 fold split, 27 faults excluding empty `IDV6_100` per A10); test
     on all 100 % development runs.
   - Arms: `MSP`, `ENERGY`, `CONF` x `{all_W, all_WM}` (`shared` and `own`, 1 % and 0.1 %), compared against
     the matched control (exact same test runs from Phase 1 in-distribution CV) with run-level bootstrap CIs.
5. **1D-CNN on TEP (`cnn`)**: exact A12 architecture (`Conv1d(53,64,3) -> ReLU -> Conv1d(64,64,3) -> ReLU ->
   flatten (+ mem) -> Linear(128) -> ReLU -> Dropout(0.2) -> Linear(28)`), `all_W` and `all_WM`, seed 42,
   5 folds, temperature-scaled MSP, `shared` and `own` at 1 % and 0.1 %, asserting exact bit-equality of
   gate and novelty masks with Phase 1.

## Addendum A17 (2026-12-21; TEP Phase 2 summary and Experiment 2 noise model, before Experiment 2 is run)

TEP Phase 2 (`paper/results/tep_phase2/report.json`) completed cleanly on all development runs:
- **Smoothed memory (`all_WM_smooth`)**: 1 % coverage `0.533` (`risk 0.0132`) vs `all_WM 0.513` (`0.0122`) and
  `all_W 0.591` (`0.0100`); smoothing recovers only +2.0 pp of the -7.8 pp gap, showing the in-distribution
  memory penalty on TEP is not purely single-sample variance.
- **Online causal onset detection**: `k_persist = 1` triggers pre-onset false alarms on 41.4 % of fault runs
  and 100 % of 100 h normal runs; `k_persist = 2` cuts pre-onset false alarms to 5.4 % (25 % of 100 h normal
  runs), detects 77.4 % post-onset (median delay 1.50 h, IQR 1.00-2.50 h), and preserves `all_W` calibration
  (`0.575` cov, `0.0092` risk, `0.00001` pre-onset false diagnoses) while `all_WM` risk doubles (`0.0196`;
  `all_WM_smooth` `0.0293`) due to onset-anchor shift.
- **Setpoint-change false alarms** (54 dev runs, 10,746 windows): gate fires on 58.4 % of windows (90.7 % of
  runs); without novelty (`own`, `kp=2`, 1 %), false diagnoses hit 70.7 % of runs (`all_W`, 14.0 % of windows)
  and 45.6 % (`all_WM`, 12.8 %); the shared novelty detector cuts false diagnoses to 0.59 % of windows (13.0 %
  of runs) for `all_W` and 0.66 % (6.7 % of runs) for `all_WM_smooth`.
- **Magnitude shift**: under interpolation M1 (50 % held out), `MSP_all_W` risk rises `0.0062 -> 0.0175` while
  `MSP_all_WM` holds `0.0048`; under extrapolation M2 (25+50 % -> 100 %), `MSP_all_W` risk explodes 21x
  (`0.0058 -> 0.1220`, `ENERGY_all_W 0.1243`) and `MSP_all_WM` cuts it 2.5x (`0.0480`, still 4.8x over 1 %);
  `CONF` collapses to `0.000` coverage on both M1 and M2.
- **1D-CNN**: `CNN_all_W` matches GBM (`0.592` cov at `0.0100` risk; 0.1 %: `0.516` at `0.0010`) and replicates
  the exact memory sign reversal (`CNN_all_WM 0.497`, `acc|elig 0.895` vs `0.950`).

Experiment 2 design (PROTOCOL section 5 + A7; development runs only, holdout never read; scripts
`paper/exp2.py`, `paper/exp2_report.py`):
- **Noise model (locked from `paper/noise_model_proposal.md`; no plant-specific supervisor override was
  received, so the typical NRC/Westinghouse accuracy classes and multiplier sweep are fixed here)**:
  - Calibrated span per channel = 0.1-99.9 percentile range computed strictly on each fold's fitting runs.
  - Accuracy classes `a` (2-sigma % of span, so `sigma_c = m * (a / 200) * span_c`):
    - Pressure (1.0 %): `P, PSGA, PSGB, PRB, PRBA`;
    - Temperature (1.0 %): `TAVG, THA, THB, TCA, TCB, TRB`;
    - Level (2.0 %): `LVPZ, LSGA, LSGB, NSGA, NSGB, LVCR, LWRB, TKLV`;
    - Flow (2.0 %): `WRCA, WRCB, WFWA, WFWB, WSTA, WSTB, WHPI, WECS, WSPY, WCSP, WCFT, WLPI, WCHG, WLD, WUP, WRLA, WRLB`;
    - Power (2.0 %): `PWNT, PWR, QMWT, TBLD, QMGA, QMGB, HTR, QRHR, QFCL`;
    - Radiation (20 % relative, multiplicative `val * exp(N(0, m * ln(1.20) / 2))` with 1 % span near-zero floor):
      `RM1-RM4, RC87, RC131, STRB, STSG, STTB, DTHY, DWB`;
    - Computed (5.0 %): `SCMA, SCMB, TSAT, VOL, VOID, DNBR, RRCA, RRCB, RRCO, PPM, CNH2`;
    - Simulator internal states not measured in a plant (5.0 %, per author decision 2026-12-15):
      `RHBR, RHMT, RHFL, RHRD, RH, TF, TFSB, TFPK, TPCT, FRCL, FRZR, MH2, HUP, RBLK, SGLK, MDBR, MCRT, MGAS, TDBR, TSLP, TCRT`.
  - Noise multipliers `m in {0, 0.5, 1.0, 2.0}` plus secondary `m1_dd` (`m = 1` + per-channel linear drift to
    `+/- a %` of span over the run + independent 1 % per-run channel freeze/dropout from a random step).
- **Prefix & data rules (section 5, A7)**:
  - Prefix length `L_r ~ U{5..60}` drawn deterministically per run; `L_r` copies of `raw[0]` prepended before
    corrupting every step independently.
  - Primary analysis excludes `SLBIC/1-25` (854 dev runs, 5 folds) and excludes the 7 start-up artefact
    channels (`WECS, HTR, RHMT, RHFL, RH, WCHG, RBLK`) from onset monitoring (kept as classifier inputs).
  - Three sensitivity runs at `m = 1`: `inc_slbic125` (all 874 runs), `inc_artefact7` (monitor all 82 channels),
    and `plant_only` (drop the 21 unmeasured simulator internal states from both onset detection and classifiers).
  - Secondary check on the `Normal` probe run across all conditions.
- **Causal onset detectors (guard 3 verified)**:
  1. `thesis_rel1`: frozen thesis 1 % relative-threshold `AnomalyGate` + `stationary_points(lookback=6)` from
     `atomic/diagnostics/onset.py`.
  2. `robust_z`: causal top-5 channel mean squared z-score comparing trailing 3-step mean to running prefix mean
     (variance-normalised by `1/3 + 1/(t-2)`), persistence `k_persist = 2`. Per-channel noise scale fitted on
     inner fitting prefixes (or nominal `m = 1` class spec under clean training); threshold tuned strictly on
     tuning prefixes for <= 1 % per-run false-onset rate.
- **Training regimes & classifiers**: `clean_train` (fit on `m = 0`, test on all 5 conditions) and `noisy_train`
  (fit & test at same condition for `m0.5, m1, m2, m1_dd`), for `MSP_82_W`, `MSP_82_WM`, and `MSP_82_WM_smooth`
  (prefix-mean baseline + trailing 3-step delta endpoints), temperature-scaled at 1 % and 0.1 % target risk.
- **Reported metrics**: onset false-in-prefix rate, missed rate, `|t_hat - t_true|` (median, IQR, p90);
  downstream coverage, selective risk, wrong-of-all (with 95 % run-level bootstrap CIs); LOCA vs LOCAC
  separation and swap share; and errors stratified by time since onset (`0-120 s`, `120-300 s`, `300-600 s`,
  `>600 s`, per A7).

## Addendum A18 (2026-12-21; Experiment 2 summary — development programme complete before holdout freeze)

Experiment 2 (`paper/results/exp2/report.json`) completed cleanly across all 5 folds (854 primary runs + 3
sensitivity arms at `m = 1` + `Normal` probe):
- **Onset detection**:
  - Frozen `thesis_rel1` (1 % relative threshold) triggers a false onset inside the steady-state prefix on
    **100.0 % of runs** for every `m >= 0.5` (`m0.5, m1, m2, m1_dd`; median `|err| = 33` steps = 330 s), vs
    0.0 % at `m = 0` (median `|err| = 10` steps).
  - Causal `robust_z` (top-5 channel z-score, `k_persist = 2`, tuned on inner prefixes) cuts false-in-prefix
    onsets to **1.1-2.1 %** across all noisy training levels (`m0.5`: 1.4 %, `m1`: 1.4 %, `m2`: 2.1 %,
    `m1_dd`: 1.1 %) with median `|err| = 8` steps (80 s; p90 = 10-21 steps), and cleanly detects the
    non-stationary `Normal` probe transient at step 57-59 (`L = 54`) vs step 1 for `thesis_rel1`. Under
    `clean_train`, `robust_z` holds 0.0-1.6 % FA at `m <= 1` and `m1_dd`, but fails (100 % FA) at `m = 2`
    when true noise doubles the assumed class spec.
- **Clean-trained classifiers under noise (`clean_train / test_noisy`)**: fail catastrophically even with
  oracle onset (`m = 1`, 1 % target: `82_W` cov 0.159 / risk **0.538**; `82_WM` cov 0.604 / risk **0.764**).
- **Onset-memory fragility under causal detected onset (replicating TEP Phase 2)**:
  - Under `noisy_train` (`m = 1`, 1 % target) with oracle onset, `82_W` gives `cov 0.744, risk 0.0132` (75.2 %
    LOCA/LOCAC swap share) while `82_WM_smooth` cuts LOCA/LOCAC swaps to 6.3 % at `risk 0.0046`.
  - Switching from oracle onset to `robust_z` (median 8-step delay) keeps `82_W` calibrated (`cov 0.641,
    risk 0.0144`), whereas `82_WM` and `82_WM_smooth` lose half their coverage (`0.342`, `0.345`) and jump
    to **13.7 % and 15.2 % selective risk** — errors that persist across all horizons (`120-300 s`: 13-20 %,
    `300-600 s`: 17-21 %, `>600 s`: 14-15 %) because a shifted onset poisons the latched memory vector for
    the rest of the run. Even at `m = 0`, prepending a prefix reveals that `thesis_rel1`'s 10-step causal
    delay inflates `82_WM` risk from `0.0003` to `0.2947` (masked in the thesis by start-of-recording
    degeneracy at `t = 0`).
- **Sensitivity checks (`m = 1`)**: `inc_slbic125`, `inc_artefact7`, and `plant_only` (67 plant-measurable
  channels) reproduce every finding (`thesis_rel1` FA 100 %, `robust_z` FA 0.2-1.6 %, median `|err| = 8` steps,
  `clean__m1` risk 65-71 %, `noisy__m1` `robz+WM_smooth` risk 4.6-10.3 %).

All development experiments (Exp 0, Exp 1, Shortcut S, Baselines, TEP Phase 1, Exp 3, TEP Phase 2, Exp 2) are
now complete. Holdout runs (222 NPPAD, 567 TEP fault, 13 TEP setpoint) remain untouched pending a freeze
addendum (PROTOCOL section 7).

## Addendum A19 (2026-12-22; Methodological Boosts A & B pre-registered before running)

Two failure modes established in development experiments motivate two principled, zero-extra-hyperparameter
methodological fixes, pre-registered here before any boost code is run (all development folds only; holdout
remains untouched):

### Boost B — Detectability-Aware Selective Conformal Prediction (`DACP`, `paper/boost_b.py`, `paper/boost_b_report.py`)
- **Proposition 1 (Finite-sample collapse boundary of class-conditional split conformal)**: Under singleton-set
  abstention at level `alpha`, if any class `c*` has fewer than `n_min(alpha) = ceil((1 - alpha) / alpha)`
  eligible calibration windows (e.g., `n_c* <= 99` at `alpha = 0.01`), then `ceil((n_c* + 1)(1 - alpha)) > n_c*`,
  so `q_c*(alpha) = +inf` and `c*` enters every prediction set `C_alpha(x)`. Consequently, no class `c != c*`
  can ever form a singleton, collapsing overall singleton coverage toward zero even on abundant classes.
- **Proposed fixes** (partitioning classes strictly on the calibration split into feasible `K_+ = {c : n_c >= n_min}`
  and under-sampled `K_- = {c : n_c < n_min}`, with pooled marginal quantile `q_pool(alpha)`):
  1. `DACP_S` (Empirical-Bayes shrinkage): exact `q_c(alpha)` for `c in K_+`; for `c in K_-`,
     `q_c^EB = lambda_c * q_c^emp(alpha) + (1 - lambda_c) * q_pool(alpha)` with `lambda_c = n_c / (n_c + n_min)`.
  2. `DACP_A` (Certified feasible-set abstention): exact `q_c(alpha)` for `c in K_+`; blocking threshold
     `q_pool(alpha)` for `c in K_-`; abstain whenever the singleton class lies in `K_-` (preserving exact
     finite-sample per-class conformal validity for every diagnosed class in `K_+`).
  3. Baselines on identical probabilities: `MSP` (temperature-scaled), `MCONF` (pooled marginal conformal),
     standard `CONF`/`CONFX` (reproducing Phase 1 / A12), plus fixed-alpha `DACPX_S`/`DACPX_A`.
- **Evaluation**: NPPAD (`indist` + `LOSO`, `82_W` and `82_WM`), TEP (`indist` + `LOFO` + `M1`/`M2` magnitude
  shift, `all_W` and `all_WM`), `shared` and `own`, 1 % and 0.1 % target risk.
- **Pre-registered confirmatory criteria for H2 (Boost B on TEP, `all_WM`, `shared`, 1 % target, seed 42)**:
  `DACP_S` or `DACP_A` achieves (a) zero collapsed folds (`0` of 5 folds at zero coverage, vs 3/5 for `CONF`),
  (b) in-distribution coverage within 3 pp of `MSP_all_WM` (recovering the -31.3 pp collapse of `CONF`), and
  (c) strictly lower LOFO wrong-diagnosis share than `MSP_all_WM` (upper 95 % CI of `d_OOD < 0`).

### Boost A — Detected-Onset & Onset-Jitter-Aware Memory (`DOM`, `OJM`, `OJM_ENS`, `OJM_GATE`; `paper/boost_a_nppad.py`, `paper/boost_a_tep.py`, `paper/boost_a_report.py`)
- **Problem**: Oracle-trained event-onset memory (`WM`) fails under realistic causal onset detection because
  causal detectors fire with non-zero delay (`~8` steps on NPPAD, `~1.5 h` on TEP) or occasional pre-onset
  false alarms, shifting the latched memory anchor (`risk 0.0046 -> 0.1516` on NPPAD `m1`; `0.0132 -> 0.0293`
  on TEP `kp=2`).
- **Proposed fixes** (strictly causal, fitted & tuned inside each fold using that fold's causal onset detector):
  1. `DOM`: train and tune smoothed event memory + causal elapsed-time feature `tau = end - t_anchor` strictly
     on causally detected onsets inside each fold (`robust_z` on NPPAD; `kp=2` Mahalanobis gate on TEP).
  2. `OJM`: augment fitting runs with `K_jit` extra causal anchors sampled from the inner-fold empirical
     detection-error distribution (`K_jit = 3` on NPPAD, `K_jit = 2` on TEP), tuned on detected-onset tuning runs.
  3. `OJM_ENS` & `OJM_GATE`: dual-head pairings with onset-invariant window-only `W`:
     `OJM_ENS` averages calibrated probabilities `0.5 * (p_OJM + p_W)`; `OJM_GATE` uses agreement-gated
     confidence (`p_OJM` when `argmax(OJM) == argmax(W)`, else `0.5 * p_OJM`), swept on tuning runs with zero
     extra hyperparameters.
- **Pre-registered confirmatory criteria for H3 (Boost A)**:
  - On NPPAD (`m1`, causal `robust_z`, 1 % target): `DOM`/`OJM`/`OJM_GATE` reduces realized selective risk
    by at least 5x relative to `WM_oracle` (from `~0.15` toward `<= 0.025`) while maintaining LOCA/LOCAC
    separation strictly superior to window-only `W` (`loca_swap` < half of `W`).
  - On TEP (online `kp=2`, `shared`, 1 % target): restores realized selective risk from `WM_oracle` (`0.0293`)
    to `<= 0.015` while maintaining low setpoint-change false diagnoses on the 54 SP runs.

## Addendum A20 (2026-12-22; Real-world external validity — Petrobras 3W v2.0 offshore oil wells, pre-registered before any Parquet checkout)

To address the simulator-only limitation of NPPAD and TEP and establish real-world industrial external
validity, all three core phenomena and both methodological boosts are evaluated on the **Petrobras 3W v2.0.0**
dataset (`https://github.com/petrobras/3W`, CC-BY 4.0), strictly restricted to **real offshore oil-well
production instances (`WELL-*.parquet`)** — zero simulated (`SIMULATED_*`) and zero hand-drawn (`DRAWN_*`)
instances are included.

- **Frozen deterministic split (`paper/splits/w3_split.json`, `sha256[:16] = 97225ce3fe77004b`)**, constructed
  purely from `git ls-tree --name-only` metadata with zero Parquet files checked out or read:
  - **7 trainable real fault classes** (`{2, 3, 4, 5, 7, 8, 9}`, 515 real runs across 42 physical wells,
    natural 31:1 class imbalance): sorted by `(well, filename)` within each class, holding out every 5th
    instance (`idx % 5 == 4`) -> **415 development runs** (assigned to 5 stratified folds by `dev_idx % 5`:
    86/84/83/82/80 runs) and **100 untouched holdout runs** (never checked out before Section 7 freeze).
  - **2 real unseen OOD fault probe classes** (`class 1`: Abrupt Increase of BSW, 4 runs; `class 6`: Quick
    Restriction in PCK, 6 runs): last run per class held out -> **8 development OOD runs** (2 untouched
    holdout runs never checked out).
  - **Real normal operation (`class 0`)**: 594 real runs across 9 wells; every 5th run held out (118 untouched
    holdout runs never checked out); deterministic uniform 100-run subset across all 8 dev wells used for
    out-of-sample normal-operation gate fitting/tuning/testing (5-fold CV over normal runs).
- **Inputs & preprocessing (`paper/w3_fetch_dev.py`, `paper/w3_exp.py`)**:
  - Exact 27 real subsea/topside process sensors from `dataset/dataset.ini` (`timestamp`, `class`, `state`
    never used as inputs). Causal 5-second non-overlapping block averaging; window length 12 steps (60 s),
    stride 6 steps (30 s), capped at up to 120 pre-onset steps (10 min) and 500 post-onset steps (~42 min)
    per run. Real sensor `NaN`s handled natively by NaN-safe 7 window statistics (`z_gen7_nan`) and
    `HistGradientBoostingClassifier` (model seed 42). Guard 3 (causality) verified on 10 real runs.
  - Selective risk targets: **1 % (primary)** and **5 % (secondary, reflecting natural small-n real well counts)**.
- **Three pre-registered real-world benchmarks (`paper/w3_exp.py`)**:
  1. **Three-tier leakage hierarchy (`split`)**: 5-fold CV over the 415 real dev fault runs comparing random
     window split (`win`), instance/run-grouped split (`run`), and physical asset-grouped split (`well`,
     `GroupKFold` over `WELL-*`, evaluated on test windows whose class occurs in fitting wells).
  2. **Boost B under real 31:1 industrial imbalance (`boost_b`)**: `MSP`, `MCONF`, standard Mondrian
     `CONF`/`CONFX`, `DACP_S`/`DACPX_S`, `DACP_A`/`DACPX_A` (`all`, `own`, `shared` Ledoit-Wolf Mahalanobis
     gate + novelty) on 5-fold in-distribution CV, real unseen OOD probe (`class 1`, `class 6`), 7-class real
     LOFO, and 100 out-of-sample real normal runs (`class 0`).
  3. **Causal onset detection & Boost A (`boost_a`)**: strictly on real fault runs with a genuine pre-onset
     normal prefix (`>= 90 s` of `class == 0` before true onset) across classes with `>= 5` such runs;
     causal `robust_z` (`k_persist = 2`, tuned on inner normal prefixes for <= 5 % run FA) evaluating
     `W`, `WM_oracle`, `DOM`, `OJM` (`K_jit = 2`), `OJM_ENS`, and `OJM_GATE`.
- **Pre-registered confirmatory check for H4 (external validity)**:
  - Leakage hierarchy exhibits monotonic degradation (`acc(win) > acc(run) > acc(well)`).
  - Under natural 31:1 real-well imbalance at 1 % target risk, standard Mondrian `CONF` collapses on at least
    half the folds (`>= 3/5` collapsed folds) while `DACP_S` and `DACP_A` achieve `0/5` collapsed folds and
    restore positive calibrated coverage.

## Addendum A21 (2026-12-22; realised 3W development cache and Boost A RNG fix, before Boost A or 3W models are run)

Checked after A20 checkout/cache (`~/Documents/datasets/3w_dev_cache.npz`, split sha `97225ce3fe77004b`) and
before any Boost A or 3W model was fitted. Holdout files remain absent from disk (0/220). No evaluation
metrics were computed.

Realised development cache (A20 inclusion rule: a fault instance is kept only if the `class` column contains
at least 12 downsampled steps labelled `k` or `100+k`):
- fault: **380 / 415** pre-registered development instances kept;
- OOD probes: **8 / 8**;
- normal subset: **100 / 100**;
- skipped: **35**, all from class 9 (`HYDRATE_IN_SERVICE_LINE`). Each skipped file is long (7,144–184,906 rows)
  but its `class` column is constantly `0` (never `9` or `109`), so no onset/fault window can be formed from
  the labels. They are excluded from all three 3W benchmarks. Remaining class-9 development instances: **11**.
- fault instances with a genuine pre-onset normal prefix (`pre_len >= 18`): **79**.

Boost A implementation fix (no design change): `paper/boost_a_nppad.py` previously seeded OJM jitter with
Python's process-salted `hash(cname)`. Replaced by a stable condition index so the jitter draws are
reproducible. Boost A and 3W runs start only after this addendum is committed.

## Addendum A22 (2026-12-22; 3W Guard 3 false positive, before any 3W model is run)

The A20 Guard 3 check in `paper/w3_exp.py` failed on `z_mem_smooth_nan` with max abs diff `1.49e-7` after
perturbing samples strictly after the window end. Diagnosis (development cache only, no model fitted):
the prefix was bit-identical; `scale_run` returned a non-contiguous column slice, and `nansum` on that
view vs a contiguous copy differed at float32 roundoff. Fix: `scale_run` now returns a C-contiguous array,
and Guard 3 uses `allclose(rtol=1e-5, atol=1e-6)` rather than exact equality. No design, split, or
metric change. 3W experiments start only after this addendum is committed and Guard 3 passes.

## Addendum A23 (2026-12-22; 3W HGB all-NaN columns, before any 3W Boost B/A metrics are written)

The first 3W run after A22 completed Guard 3 and the pre-registered split hierarchy, then aborted
inside `run_boost_b` at the real 7-class LOFO loop (`paper/w3_exp.py` `clf.fit`). No Boost B or
Boost A metrics were written (`paper/results/w3/` remained empty). The aborted split log line is
discarded; split, Boost B, and Boost A are re-run after this addendum.

Diagnosis used only the development cache and fitting-window feature matrices (no model fitted, no
accuracy computed): leave-one-fault-out holding class 8 yields 14 all-NaN window-statistic columns
(`mean/std/min/max/last/slope/diff_std` of kept-channel indices 10 and 16 among 19 kept channels).
The raw-trace scaler can keep a channel that has finite variance somewhere on the fitting traces
while that channel is never finite in the post-onset fitting windows. sklearn 1.9.1
`HistGradientBoostingClassifier` binning then crashes (`window shape cannot be larger than input
array shape`) because `np.unique` of the remaining finite values is empty. Other LOFO holds and
the five in-distribution Boost B / run-level split folds had zero all-NaN columns.

Fix (implementation only): before every HGB fit in `paper/w3_exp.py`, drop columns that are
entirely non-finite on the fitting matrix and apply the same mask at tune/test/OOD/normal
prediction. No split, target, arm, or confirmatory-criterion change. Holdout files remain absent
from disk. 3W experiments restart only after this addendum is committed.

## Addendum A24 (2026-12-22; 3W Boost A missing detected-onset classes, before any 3W Boost A metrics are written)

The A23 rerun completed Guard 3, the split hierarchy, and Boost B, then aborted inside
`run_boost_a` at DOM temperature scaling (`IndexError: index 4 is out of bounds for axis 1 with
size 4`). `paper/results/w3/report.json` was not written. The printed Boost B completion line is
discarded; split, Boost B, and Boost A are re-run after this addendum.

Diagnosis used only development-cache onset detection and window labels (no classifier fitted, no
accuracy computed). Every Boost A fold has fitting *runs* from all five eligible classes
`{2, 5, 7, 8, 9}`, but detected-onset fitting *windows* can omit a class when the causal
`robust_z` detector misses those runs. Fold 0 detected-fit remapped labels were `[0, 1, 3, 4]`
while the tuning windows included label `4`; `HistGradientBoostingClassifier.predict_proba`
then returned 4 columns and temperature scaling indexed column 4. Fold 2 missed 43/48 fitting
runs; that detection rate is recorded as an experimental outcome, not retuned here.

Fix (implementation only): expand every 3W HGB probability matrix onto the closed label set
of that benchmark (`0 .. K-1` in distribution / LOFO remaining classes / Boost A eligible
classes) with zero mass on classes absent from the fitting windows. Also write
`report.json` after each completed 3W part so a later abort cannot erase earlier parts. No
split, detector, target, arm, or confirmatory-criterion change. Holdout files remain absent
from disk. 3W experiments restart only after this addendum is committed.

## Addendum A25 (2026-12-22; Boost A / Boost B / 3W development results)

Recorded after A19–A24 development runs completed. Holdout files remain unread (0/220 3W holdout
files on disk; NPPAD and TEP holdouts untouched). `paper/boost_b_report.py` previously requested
TEP LOFO arrays under the key suffix `unseen`; the runner writes `lofo`. The report now reads
`lofo`. No scores or thresholds were changed.

### H2 (Boost B on TEP, `all_WM`, `shared`, 1 %, seed 42) — not supported
- (a) supported: `CONF` collapses on 3/5 folds (coverage 0.200); `DACP_S` and `DACP_A` collapse on 0/5.
- (b) supported on the point estimates: `MSP` coverage 0.513; `DACP_S` 0.488 (−2.5 pp); `DACP_A` 0.486 (−2.7 pp).
- (c) not supported: LOFO wrong share `MSP` 0.078, `DACP_S` 0.076 (paired `d_OOD` −0.1 pp, 95 % CI [−0.5, +0.2] pp),
  `DACP_A` 0.076 (CI [−0.5, +0.1] pp). The upper CI is not strictly below 0. `CONF` still has the lower LOFO
  wrong share (0.022) at the cost of the coverage collapse that DACP was meant to repair.
- Magnitude shift: DACP restores non-zero coverage where `CONF` is 0.000, but M2 `all_W` risk rises
  (`MSP` 0.122, `DACP_S` 0.170). On NPPAD, DACP does not improve on standard Mondrian `CONF`.

### H3 (Boost A) — NPPAD supported; TEP not supported
- NPPAD `m1`, causal `robust_z`, 1 %: `WM_oracle` risk 0.1516. `DOM` 0.0133, `OJM` 0.0163, `OJM_GATE` 0.0120
  (all ≥ 5× lower and ≤ 0.025). LOCA swap: `W` 0.743, `DOM` 0.076, `OJM` 0.144, `OJM_GATE` 0.162
  (all < half of `W`). `DOM` coverage falls to 0.434 vs `W` 0.635.
- TEP online `kp=2`, `shared`, 1 %: `WM_oracle` risk 0.0241 (this run; A19 cited the Phase-2 value 0.0293).
  `DOM` and `OJM` have no finite tuning threshold with risk ≤ 1 % on any fold, so coverage is 0.
  `OJM_ENS` risk 0.0107 and `OJM_GATE` 0.0110 meet the numeric ≤ 0.015 bar, but setpoint-change run
  false-diagnosis rates are 0.137 and 0.167 vs `W` 0.111 and `WM_oracle` 0.081.

### H4 (Petrobras 3W real wells) — leakage clause supported; conformal-collapse clause not supported
- Split hierarchy accuracy: window 0.9998, run 0.9645, well 0.1819 (monotonic). Well-level 1 % selective
  risk is 0.933.
- Ungated `all` at 1 %: `CONF` collapses on 0/5 folds (coverage 0.888); `DACP_S` 0.895 and `DACP_A` 0.893
  also have 0/5 collapsed folds. The pre-registered requirement that `CONF` collapse on ≥ 3/5 folds fails.
- Under `own`/`shared` gates, `CONF` collapses on 5/5 folds because the Mahalanobis gate passes only
  0–8.7 % of fault windows; gated coverage stays near 3 %. Ungated MSP still diagnoses 49.1 % of unseen
  class-1/6 windows and 49.3 % of normal windows.
- Causal `robust_z` on the 79 real pre-onset runs: missed-onset rate 0.608, pre-onset run FA 0.101,
  median absolute error 165 s. Detected-onset `DOM` risk 0.059 vs `WM_oracle` on detected onset 0.090,
  with coverage 0.699 vs 0.916. `OJM` / `OJM_ENS` / `OJM_GATE` do not beat `W_det` risk (0.093).

These development results do not by themselves justify a holdout freeze. The next methodological
step, if pursued, must be pre-registered before any further model run.

## Addendum A26 (2026-12-22; asset-confounded real-well diagnosis and window-referenced features, before any A26 model is run)

Development-cache diagnostics, computed before this addendum and without fitting a classifier:
- 25 of 30 real 3W development wells have a single fault class. Predicting each well's majority class
  would score 0.934 run accuracy.
- 301 of 380 cached fault runs have `pre_len = 0`, so a pre-onset run prefix is unavailable for most
  instances.
- Within class 4 (275 runs, 7 wells), the mean standardised distance from a run-mean vector to its
  well centroid is 0.48, while the mean pairwise distance between class-4 well centroids is 7.17.
  The class-4 vs class-7 global mean distance is 2.40. Well identity is a stronger linear signal
  than this fault contrast.
- A20/A25 already recorded the split hierarchy: window accuracy 0.9998, run accuracy 0.9645, well
  accuracy 0.1819. Well accuracy is below the global majority-class share 275/380 = 0.724.

Interpretation locked before the method run: run-level 3W accuracy can be produced by recognising
the well. The proposed fix is **window-referenced features (`WINREF`)**: after the usual fitting-run
channel scaling, subtract each window's own per-channel mean and recompute the dataset's window
statistics. Absolute well baselines that are constant inside a 60 s / 120 s / 60 min window are
removed; within-window dynamics remain. The current absolute-level features are the `ABS` control.
A secondary `SHAPE` arm keeps only level-invariant statistics (`std` and `slope` on NPPAD/TEP;
`std`, `slope`, and `diff_std` on 3W).

Evaluation, development only, seed 42, HGB:
1. 3W well-grouped 5-fold (same `GroupKFold` and unseen-class restriction as A20) — primary.
2. 3W run-grouped 5-fold — leakage contrast.
3. NPPAD A5 run-level 5-fold, 82 observable channels, window-only.
4. TEP in-distribution 5-fold, post-activation windows, all non-constant channels, window-only.
Holdout runs are not read. Code: `paper/asset_inv.py`.

**Pre-registered confirmatory criteria for H5**:
- (a) 3W well-split `WINREF` accuracy exceeds `ABS` accuracy by at least 20 pp.
- (b) 3W well-split `WINREF` accuracy exceeds the majority-class accuracy on the same evaluation windows.
- (c) NPPAD run-split `WINREF` accuracy is at least `ABS` accuracy minus 10 pp.
- (d) TEP in-distribution `WINREF` accuracy is at least `ABS` accuracy minus 10 pp.
H5 is supported only if (a)–(d) all hold. Selective coverage/risk at the dataset's primary target
and the `SHAPE` arm are descriptive. A well-identity probe on the 3W run split is descriptive.

A26 models start only after this addendum is committed.

## Addendum A26b (2026-12-22; A26 output-path fix, before any A26 metric is read)

The first A26 launch started `w3`, `nppad`, and `tep` in parallel. All three processes wrote the
same `paper/results/asset_inv/report.json`. They were stopped during startup, before any fold
metric was printed or any report file was written. No A26 accuracy was read. The runner now
writes `w3.json`, `nppad.json`, and `tep.json` separately and builds `report.json` only after
all three parts exist. No design, split, arm, or confirmatory-criterion change. A26 runs restart
only after this addendum is committed.

## Addendum A27 (2026-12-22; A26 development results)

Recorded after A26/A26b completed. Holdouts unread.

### H5 — not supported
- 3W well-split accuracy: `ABS` 0.152, `WINREF` 0.217, `SHAPE` 0.187; majority on the same windows 0.743.
  Gain `WINREF − ABS` = 6.5 pp, below the 20 pp bar. `WINREF` remains far below majority.
- 3W run-split accuracy stays high: `ABS` 0.965, `WINREF` 0.958, `SHAPE` 0.956.
- NPPAD run-split accuracy: `ABS` 0.885, `WINREF` 0.861 (drop 2.3 pp). Passes the 10 pp bar.
- TEP in-distribution accuracy: `ABS` 0.763, `WINREF` 0.693 (drop 7.0 pp). Passes the 10 pp bar.
- Descriptive 3W run-split well-identity probe: mean fold accuracy `ABS` 0.510, `WINREF` 0.509.

Window-mean referencing does not restore unseen-well diagnosis. The run-to-well collapse remains the
central real-data result: 0.965 → 0.152, below majority.

### Post-hoc development-cache diagnostic, after A26 metrics
Leave-one-run nearest-centroid well identification from each run's per-channel missingness rates is
0.900 (chance 0.033). The same missingness vectors identify fault class at 0.392 (majority 0.724) and,
under leave-one-well, at 0.074. Missingness is a well fingerprint more than a fault fingerprint.
`WINREF` does not change NaN locations, so a tree model can still read well identity from missingness.
This diagnostic was not a pre-registered H5 criterion.

## Addendum A28 (2026-12-22; missingness-masked 3W features, before any A28 model is run)

Motivated by the A27 post-hoc missingness diagnostic. On 3W only, after fitting-run scaling, impute
remaining NaNs with the fitting-run channel median (0 in scaled coordinates) so HGB cannot split on
missingness. Arms:
- `ABS_IMP`: imputed absolute-level window statistics
- `WINREF_IMP`: impute, then subtract the window channel mean, then recompute statistics
- `SHAPE_IMP`: imputed `std`/`slope`/`diff_std`

Same 3W run and well splits as A26, seed 42. NPPAD and TEP are unchanged (no NaNs) and are not re-run.
Holdouts unread. Code: `paper/asset_inv.py mask`.

**Pre-registered confirmatory criteria for H6** (3W well split):
- (a) `WINREF_IMP` accuracy exceeds A26 `ABS` well accuracy 0.152 by at least 20 pp.
- (b) `WINREF_IMP` accuracy exceeds majority-class accuracy on the same evaluation windows.
- (c) Mean run-split well-identity probe accuracy for `WINREF_IMP` is at least 20 pp below the A26
  `ABS` probe mean 0.510.
H6 is supported only if (a)–(c) all hold. A28 models start only after this addendum is committed.

## Addendum A29 (2026-12-22; A28 development results)

Recorded after A28 completed. Holdouts unread.

### H6 — not supported
- 3W well-split accuracy: `ABS_IMP` 0.175, `WINREF_IMP` 0.231, `SHAPE_IMP` 0.252; majority 0.743.
  `WINREF_IMP` exceeds A26 `ABS` 0.152 by 7.9 pp, below the 20 pp bar, and remains far below majority.
- 3W run-split accuracy remains high: `ABS_IMP` 0.969, `WINREF_IMP` 0.948, `SHAPE_IMP` 0.965.
- Mean run-split well-identity probe for `WINREF_IMP` is 0.508, essentially unchanged from the A26
  `ABS` probe 0.510. Missingness masking does not remove well identity from the remaining values.

Neither window referencing nor missingness masking restores unseen-well diagnosis. The durable
cross-dataset result is evaluative: on real 3W wells, run-level accuracy 0.965 collapses to 0.152
under well holdout, below majority 0.743, while NPPAD and TEP have no physical-asset split of this
kind. These development results still do not justify a holdout freeze.

## Addendum A30 (2026-12-22; paper identity and 3W support diagnostics, before any A30 output is read)

Paper identity, locked before these diagnostics: write an evaluation paper for TMLR. No further
method cycle is started here. The 3W headline "well accuracy about 0.15, below majority 0.74" is
**not** adopted. It may partly reflect test classes with little or no training-well support.

The following checks are diagnostic, because the A20/A26/A28 well-split accuracies have already
been seen. They use development labels, folds, and cache metadata only. No new sensor classifier
is fitted in the first A30 pass. Holdout parquet files are not read. Holdout well IDs may be read
from `paper/splits/w3_split.json` filenames only.

1. Tabulate development wells per class, including the five multi-class wells.
2. Reconstruct the A20/A26 well split (`GroupKFold`, tune fold `(k+1) mod 5`) and, for every
   evaluation window, record how many **fitting** wells contain that window's class. Report
   window counts and majority accuracy separately for support 0, 1, and ≥2 fitting wells.
3. Under the run split, predict each test run by its well's majority class among that fold's
   fitting runs, using no sensor values. Also report the training-fold global majority baseline.
   If the no-sensor well-majority predictor is near the sensor run-split accuracy 0.965, that
   comparison becomes the candidate key figure.
4. Report window-weighted, macro-class, and per-well summaries for these no-sensor predictors.
5. Reconcile A20 well accuracy 0.182 (`n=30362`, 498 unseen-class windows dropped) with A26
   well accuracy 0.152 (`n=30362`) by comparing window counts, class mix, and pipeline differences
   already recorded in code: A26 applies an extra column standardisation and a well-split
   `seen_classes` remap.
6. From split-file metadata only, test whether any of the 220 holdout files belong to wells
   outside the development-well set.
7. H6 recheck, features only: after A28 median imputation, a fully missing channel is constant,
   so its window `std` and `slope` are exactly zero. Record whether A28 `SHAPE_IMP` therefore
   still encodes missingness. No retraining.

A locked HGB re-score of supported versus unsupported well-split windows is **not** part of this
first pass. If needed, it will be a later addendum. A30 outputs start only after this addendum
is committed. Code: `paper/w3_support_diag.py`.

## Addendum A31 (2026-12-22; A30 diagnostic results)

Recorded after A30 completed. Holdout parquet files unread. No sensor classifier was fitted.

- Development wells per class: 2→6, 3→2, 4→7, 5→3, 7→6, 8→7, 9→6. Multi-class wells:
  `WELL-00001`, `WELL-00002`, `WELL-00010`, `WELL-00014`, `WELL-00020`. Single-class wells: 25/30.
- Well-split evaluation windows: 30,362, matching A20/A26. Dropped unseen-class windows: 498.
  Support among evaluation windows: 27,400 with ≥2 fitting wells of that class; 2,962 with exactly
  1 fitting well; 0 with zero support, because those 498 windows were already dropped.
- Window-weighted global-majority accuracy on the well-split evaluation windows is 0.743.
  The same predictor's mean per-well accuracy is 0.217, and its macro recall is 0.143.
  On windows with exactly one fitting well, global majority accuracy is 0.000; on windows with
  ≥2 fitting wells it is 0.823. The 0.743 figure is therefore a window-weighted class-4 baseline,
  not a per-well baseline.
- Run-split no-sensor predictors, window-weighted: well-majority 0.904; global majority 0.731.
  Sensor run-split accuracy remains 0.965. Well identity accounts for most, but not all, of the
  run-split score. Mean per-well accuracy of the no-sensor well-majority predictor is 0.565.
  Thirteen test runs had no same-well fitting run in their fold.
- A20 well accuracy 0.182 and A26 well accuracy 0.152 use the same 30,362 evaluation windows.
  The remaining gap is consistent with the A26 pipeline differences already recorded: extra
  column standardisation and the well-split class remap.
- Split-file metadata: 8 holdout wells are absent from the 30 development wells
  (`WELL-00008`, `00009`, `00025`, `00028`, `00033`, `00034`, `00035`, `00038`). The holdout
  therefore could later test unseen wells, but it stays closed.
- H6 recheck: after median imputation, a constant channel has window `std = slope = diff_std = 0`.
  A28 `SHAPE_IMP` can still encode missingness. The A29 statement that well identity remains in
  the sensor values is not established.

The 3W headline is still not adopted. A well-split sensor accuracy near 0.15–0.18 is close to the
per-well majority baseline 0.217, and far below the window-weighted majority 0.743. The next
writing step must use window-weighted, macro, and per-well numbers together.

## Addendum A32 (2026-12-22; locked 3W claim analyses, before any A32 output is read)

These analyses support writing the 3W claim. They are diagnostic because A20/A26/A31 numbers
have already been seen. Holdout parquet files are not read. No new method is introduced.
Code: `paper/w3_claim.py`. ABS features and the A26 well/run splits are reused.

1. Locked re-score of A26 `ABS` on the run split and the well split. Save window labels,
   predictions, wells, and selective scores. Report window accuracy, macro recall, and mean
   per-well accuracy. On the well split, also report accuracy on windows with 1 versus ≥2
   fitting wells of that class.
2. Well-split risk-coverage curve for `ABS`, with a well-level bootstrap (B=1000). No 1%
   selective-risk guarantee is claimed for 3W.
3. Within-well positive control: only `WELL-00014` has at least two classes with ≥2 runs
   (`3:25`, `4:17`, `9:3`). Use leave-one-run-out within that well. The other multi-class wells
   are reported as unevaluable because a minority class has one run.
4. Permutation null: B=20 shuffles of class labels among the 25 single-class wells, keeping
   each well's runs together. Retrain the A26 `ABS` run-split model after each shuffle.
   If the real run-split accuracy 0.965 falls inside this null, the run-split score is not
   evidence of fault content beyond well identity.

A32 outputs start only after this addendum is committed. The 3W claim text is written only
after these outputs are recorded.

## Addendum A33 (2026-12-22; A32 3W claim results)

Recorded after A32 completed. Holdout parquet files unread. Locked ABS re-score reproduced
A26 window accuracies: run 0.965, well 0.152.

- Run split, sensor ABS: window accuracy 0.965, macro recall 0.899, mean per-well accuracy 0.903.
- Well split, sensor ABS: window accuracy 0.152, macro recall 0.367, mean per-well accuracy 0.406
  on 29 scored wells. Accuracy on windows with one fitting well of that class: 0.0003
  (`n=2962`). Accuracy on windows with ≥2 fitting wells: 0.168 (`n=27400`).
- Well-split risk-coverage for ABS stays poor: risk 0.945 at 5% coverage and 0.848 at full
  coverage. Well-level bootstrap intervals are wide. No 1% guarantee is claimed.
- Within-well positive control on `WELL-00014`: leave-one-run-out accuracy 0.941, macro recall
  0.917. Classes can be separated inside this well. The other multi-class wells remain
  unevaluable because a minority class has one run.
- Single-class-well label shuffle, B=20: null run-split accuracy mean 0.929, range
  [0.923, 0.942]. Real accuracy 0.965 lies above every null draw. The run-split score is
  therefore not fully explained by permuting which class a single-class well owns. Combined
  with the no-sensor well-majority baseline 0.904, most of the run-split score is still
  well recognition, with a smaller remainder above that baseline.

The writable 3W claim is: run-grouped evaluation on these real wells does not separate fault
diagnosis from well recognition; unseen-well accuracy collapses; the collapse is not explained
by zero training support; and within-well separation on `WELL-00014` shows that the sensors
can carry fault information when the well is already known.

## Addendum A34 (2026-12-22; 3W claim checks, before any A34 output is read)

The A33 wording is not locked. These checks are diagnostic because A31/A33 numbers have
already been seen. Holdout parquet files are not read. Code: `paper/w3_claim_checks.py`.

1. Confirm that the A30 no-sensor run-split rows and the A32 sensor run-split rows use the
   same fold assignment. List every run-split test run with no same-well fitting run.
   Report sensor ABS accuracy on exactly those runs, using the saved A32 predictions.
2. Re-run the A32 single-class-well label shuffle (B=20, same seed) and additionally save
   macro recall and mean per-well accuracy for each null draw.
3. Report well-split per-class recall with the number of wells contributing to each class.
   Report the well-split predicted-class distribution, to see whether predictions are pushed
   away from class 4.
4. On the well-split ABS scores, take the top 5% of windows by pooled confidence and report
   how many wells contribute, the risk, and the same top-5% risk computed inside each fold
   separately.
5. For `WELL-00014`, read timestamps from development filenames only and report the time
   span of each class.
6. Record the A20 versus A26/A32 pipeline differences from code, not from the shared window
   count alone.
7. From `paper/splits/w3_split.json` filenames only, list the classes covered by the eight
   holdout wells that are absent from the development-well set.

A34 outputs start only after this addendum is committed. The 3W wording stays provisional
until these checks are recorded.

## Addendum A35 (2026-12-22; A34 3W claim-check results)

Recorded after A34 completed. Holdout parquet files unread. A30 and A32 run-split folds match,
and the reconstructed window order matches the saved A32 predictions.

- Run-split test runs with no same-well fitting run: 13 runs from 13 wells, 1,046 windows.
  Sensor ABS accuracy on exactly those windows is 0.860. On windows whose well is present in
  fitting, sensor accuracy is 0.968. The 13 wells are classes 2, 5, 7, 8 and 9, not class 4.
  Per-run accuracies are 1.000 on 9 runs, 0.980 and 0.988 on two class-2 runs, 0.265 on
  `WELL-00027`, and 0.000 on `WELL-00006`.
- Well-split per-class recall: class 2 0.905 (6 wells), class 3 0.000 (2 wells), class 4 0.101
  (7 wells), class 5 0.563 (1 well), class 7 0.095 (6 wells), class 8 0.470 (7 wells),
  class 9 0.435 (6 wells). Class 4 is 0.743 of evaluation windows. Predicted-class shares:
  class 2 0.336, class 4 0.100, class 7 0.325. Predictions are pushed away from class 4.
- Pooled top-5% confidence windows all come from `WELL-00002`; risk 0.945. Per-fold top-5%
  risk is 0.777, 0.426, 1.000, 1.000 and 0.280. Pooling confidence across fold models drives
  the extreme pooled top-5% figure.
- `WELL-00014` filename timestamps: class 4 2017-09-15 to 2017-09-24; class 3 2017-09-17 to
  2017-10-28; class 9 2016-03-04 to 2017-02-14. Class 9 is a different period; classes 3 and 4
  overlap in September 2017.
- A20 versus A26/A32: same 30,362 windows. A26/A32 standardise feature columns on fitting
  windows; A20 does not. Report 0.152 for the locked pipeline.
- Eight holdout wells absent from development: `WELL-00008` class 0 only; `WELL-00009` class 2;
  `WELL-00025` and `WELL-00028` class 8; `WELL-00033`, `WELL-00034`, `WELL-00035` and
  `WELL-00038` class 9. They cannot test unseen-well transfer for classes 3, 4, 5 or 7.
- Shuffle null, B=20: window accuracy [0.923, 0.942], macro recall [0.675, 0.879], mean
  per-well accuracy [0.529, 0.684]. Real run-split macro recall 0.899 and per-well accuracy
  0.903 also sit above those null ranges. The shuffle margin is still not clean fault signal.

The 3W wording remains provisional.

## Addendum A36 (2026-12-23; same-run well-split score and class-weight check, before any A36 output is read)

The A35 headline that accuracy collapses whenever the well is held out is too broad: the 13
run-split runs from wells absent from fitting scored 0.860. Two checks are required before
locking the claim. Holdout parquet files are not read. Code: `paper/w3_same_run.py`.

1. Score the saved A32 well-split ABS predictions on the same 13 runs, wherever those runs
   were evaluated in the well split. Report window accuracy overall and per run. If a run was
   dropped because its class was unseen in fitting wells, record that.
2. Record from code whether A32/A26 fitting uses class weights or sample weights. If it does,
   re-fit the same well and run folds without weights and report both. If it does not, no
   unweighted re-fit is run.

A36 outputs start only after this addendum is committed. The 3W wording stays unlocked until
these checks are recorded.

## Addendum A37 (2026-12-23; A36 same-run and class-weight results)

Recorded after A36 completed. Holdout parquet files unread. Well-split window order matches
the saved A32 predictions.

- Of the 13 run-split runs from wells absent from fitting, 12 were evaluated in the well split
  (963 windows). `WELL-00015` class 5 was dropped because class 5 was unseen in that fold's
  fitting wells.
- On those same 963 windows, run-split sensor accuracy is 0.848 and well-split sensor accuracy
  is 0.636. The same unseen wells therefore score lower when the rest of the fitting pool is
  the well-split pool. Several wells flip from near 1.0 under the run split to 0.0 under the
  well split (`WELL-00031`, `WELL-00041`, `WELL-00021`). `WELL-00027` moves the other way,
  from 0.265 to 0.964.
- Fitting does not use class weights or sample weights: `HistGradientBoostingClassifier`
  `class_weight` is `None`, and `fit` is called without `sample_weight`. No unweighted re-fit
  was run.
- The pooled confidence inversion is withdrawn. Descriptively, no fold has top-5% risk below
  0.280.

The locked 3W claim is the A37 wording in `paper/CLAIM_3W.md`.

## Addendum A38 (2026-12-23; HGB early stopping and leave-one-well-out, before any A38 score is read)

A diagnostic fit of the A32 well-split fold-0 ABS model, read only for stopping state and
not for test accuracy, found `early_stopping='auto'`, 17,437 fitting windows,
`do_early_stopping_=True`, and `n_iter_=133` of `max_iter=300`. sklearn 1.9.1 enables this
window-level validation split above 10,000 samples. Test runs and wells remain excluded, so
this is not test leakage. It does conflict with the protocol rule that tuning uses an inner
run-level split.

The A32/A36 numbers stay on record. Sensitivity, seed 42, ABS features, same development
cache:
1. Re-run the run split, the well split, and the 12-run same-run comparison with
   `early_stopping=False` and `max_iter=300`.
2. Leave-one-well-out: for each of the 30 development wells, test on that well; tune on the
   next well in sorted order; fit on the remaining wells; drop test windows whose class is
   absent from fitting wells. Report window accuracy, macro recall, and mean per-well
   accuracy next to the well-split 0.152, whatever the result.

Holdout parquet files are not read. Code: `paper/w3_earlystop.py`. A38 outputs start only
after this addendum is committed. No further 3W experiment is planned after A38.

## Addendum A39 (2026-12-23; A38 sensitivity and leave-one-well-out results)

Recorded after A38 completed. Holdout parquet files unread. A32/A36 numbers remain on record.

With `early_stopping=False` and `n_iter_=300`:
- Run-split window accuracy 0.964, macro recall 0.898, mean per-well accuracy 0.895.
- Well-split window accuracy 0.172, macro recall 0.448, mean per-well accuracy 0.428.
- Same 963 windows: well-split accuracy 0.569; run-split accuracy 0.839.

Leave-one-well-out, early stopping off: window accuracy 0.287, macro recall 0.387, mean
per-well accuracy 0.509, on 30,860 windows and 30 wells, with no dropped windows. This is
reported next to the well-split 0.152 / 0.172 figures. The 5-fold well split is the more
severe grouping; leave-one-well-out still sits far below the run split.

The A32 well-split 0.152 used `GroupKFold` on wells, with fold `(k+1) mod 5` held out for
tuning. Early stopping changes the well-split window score from 0.152 to 0.172 and does not
remove the run-to-well gap.






