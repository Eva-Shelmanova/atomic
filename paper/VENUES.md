# Venue-driven pitch options (2026-12-15)

What a venue rewards decides what the paper must contain. Three pitches, each with its
venue, its claims, and the work it needs beyond the current plan.

Note on "AI safety": today much of that label means alignment of large language models.
Our work belongs to the safety of machine learning in safety-critical systems: reliable
and selective prediction, distribution shift, assurance. The pitches target that
community, not alignment venues.

## Pitch 1 — ML evaluation / reliable ML (recommended)

Working title: "Right family, wrong accident: a pre-registered stress test of selective
fault diagnosis in nuclear plant simulations".

Claims, as supported by the results so far:
1. A classifier tuned to 1 % selective risk in distribution confidently misdiagnoses
   34–53 % of windows from an unseen fault class (semantic shift). The wrong answer is
   almost always the physical sibling (near-OOD).
2. The feature that most improves in-distribution coverage (event memory) raises
   cross-family errors from at most 1 % to 8–18 %: an in-distribution versus near-OOD
   trade-off.
3. Covariate shift (unseen severity) is handled cautiously, by abstaining. Semantic
   shift (unseen class) is not.
4. Benchmark hygiene: a mislabelled run, duplicate recordings, a start-up artefact and an
   initial-state shortcut. Experiment S measured the shortcut:
   - sump level alone separates SLBIC/1–25 windows perfectly (AUROC 1.000);
   - removing the offset collapses the 82-channel window model's coverage on those runs
     from 92 % to 39 %;
   - adding it to other accidents makes the best model call 7 % of their windows SLBIC.
4b. Operating-point fragility: shifting the plant's initial state (about 5 % in power and
   flows) changes the diagnosis in 34–59 % of windows for window-only models, but in
   only 6–14 % with event memory, which is a difference from the start of the event.
5. Online setting with unknown onset and instrument noise (experiment 2): errors
   concentrate in the first window after onset.
6. Fully pre-registered evaluation with dated addenda; pre-registration is rare in ML.

Venues:
- TMLR — journal, free, rolling, decision targeted about 9 weeks after submission;
  accepts on "claims supported by evidence"; double-blind; no travel.
  https://www.jmlr.org/tmlr/acceptance-criteria.html
- NeurIPS 2027 Evaluations & Datasets track — stretch goal. Deadline about
  May 2027 (unverified); held in Europe (visa).
  https://blog.neurips.cc/2026/03/23/introducing-the-evaluations-datasets-track-at-neurips-2026/
- DMLR (JMLR family, datasets and benchmarks) — if the corrected benchmark becomes the
  core. https://data.mlr.press/

Upgrades needed (ML reviewers will ask):
- standard OOD and selective baselines on the same features: maximum softmax
  probability, energy, Mahalanobis, k-nearest-neighbour distance, deep ensembles;
  split-conformal sets with class-conditional coverage;
- one sequence model (1D-CNN or GRU);
- several seeds;
- a related-work section in selective classification under semantic shift and near-OOD
  detection (e.g. arXiv 2603.15574, 2505.15008, 2510.20242);
- a second testbed. Optional, but the single biggest acceptance booster ("one simulator"
  is the most predictable objection).
  - Best fit: the extended Tennessee Eastman dataset of Reinartz, Kulahci and Ravn
    (2021, DTU). It has repeat simulations and several magnitudes for every
    disturbance — the same structure as NPPAD's severity sweep — so fault-held-out,
    severity and onset experiments transfer directly.
    https://data.dtu.dk/articles/dataset/Tennessee_Eastman_Reference_Data_for_Fault-Detection_and_Decision_Support_Systems/13385936
  - Alternative: Rieth et al. 2017 (Harvard Dataverse, doi:10.7910/DVN/6C3JR1).
  - Check the licences of both before use.
- release of code, the exclusion manifest and the streaming protocol.

## Pitch 2 — safety engineering / assurance

Working title: "What evidence can a pre-registered evaluation give for an ML
operator-support function? A nuclear accident diagnosis case study".

Claims: the same findings, organised as an assurance argument. Failure modes (sibling
confusion, first-window error, shortcut) are hazards; data defects are assurance
hazards; noise robustness and abstention are mitigations. The operating envelope is
stated explicitly.

Venues:
- SAFECOMP 2027 (York, 6–9 Sep 2027). Abstract 22 Feb, full paper 1 Mar 2027,
  14 pages, LNCS. https://easychair.org/cfp/safecomp2027
- WAISE workshop at SAFECOMP: the 2027 edition is not announced yet.
- Reliability Engineering & System Safety (journal version).

Upgrades needed: map the findings to an assurance structure (e.g. AMLAS, developed at
York) and add a hazard table. Fewer ML baselines are needed. Experiment 2 must be done by
mid-February.

## Pitch 3 — nuclear engineering (current plan)

Venues: Nuclear Engineering and Technology (no author fee); Annals of Nuclear Energy;
Progress in Nuclear Energy; Nuclear Energy and Technology (MEPhI, no fee).

Upgrades: physical interpretation of the confusions, the noise model from plant
instrument specifications, and less ML formalism.

## Practical constraints common to all

- Payment from Russia: TMLR, DMLR and NET charge no author fee; NeurIPS and SAFECOMP
  require registration fees and travel (UK or Schengen visa).
- AAAI-27 workshops closed on 20 Nov 2026. The IJCAI 2027 safety workshops are not
  announced (past editions had deadlines in May).
- Venues should not overlap: one archival paper per contribution. A non-archival
  workshop is compatible with a later journal version.
