# Obstacles and problems for the paper (register, 2026-12-15)

Each item: what it is, how bad, what to do. "Checked" means verified on our data or code
today; "Source" means from a cited document; "Judgement" means my assessment.

## A. Data and experiment design

**A1. SLBIC/1–25 start from a different plant state. Serious; new finding (checked).**
- These 25 runs are the lowest SLBIC severities: 20 in development, 4 per fold, and 5 in
  the holdout. They are the same 25 files that have extra columns (WPCS, WPMU, WPFW).
- At t = 0 they differ from all other 854 development runs:
  - containment sump level LWRB is 4.0 m instead of 0.1 m;
  - thermal power QMWT is 3030 instead of 2895 MW;
  - steam and feedwater flows are about 5 % higher.
- Any model that sees LWRB or these flows can recognise the smallest SLBIC breaks from
  the initial state rather than from the accident. This affects every published NPPAD
  result, ours included (82-channel arms).
- To do, in an addendum written before running:
  - re-score experiment 0 (A5) with SLBIC/1–25 removed from evaluation, and with LWRB
    removed from the inputs;
  - in experiment 2, exclude these runs from the primary analysis, because a prefix
    built from a run's own first sample would reveal them.
- Worth reporting as a data finding next to LOCAC/26.

**A2. Start-up artefact in the first 10 s. Serious for experiment 2 (checked).**
- In every run, including the Normal run, seven channels jump by more than 1 % between
  the first two samples: WECS, HTR, RHMT, RHFL, RH, WCHG, RBLK.
- An onset detector would fire on this simulator artefact and look perfect.
- To do: the experiment 2 onset detector ignores these seven channels (they still feed
  the classifier), with a sensitivity run that includes them.

**A3. The prefix is otherwise clean (checked).**
- Apart from A1, all runs share one initial state; it matches the Normal run on every
  channel within 1 %.
- The first sample predicts the scenario at chance (9.7 % vs 9.1 %).
- So the section 5 prefix design is sound once A1 and A2 are handled.

**A4. One normal-operation run. Limits what can be claimed (checked; also in Ohemeng &
Sheldon).**
- NPPAD has a single Normal run of 302 points (50 min), so the false-alarm rate in normal
  operation cannot be measured.
- With a synthetic prefix plus added noise, the false-alarm rate is a property of our
  noise model, not of a plant.
- To do: report false onsets inside the prefix as "under the stated noise model" only,
  and never as a plant false-alarm rate.

**A5. The simulator is noise-free and lumped-parameter (Source).**
- PCTRAN uses a bulk, lumped-parameter approach. Its validation against NOTRUMP claims
  qualitative agreement only [S1].
- No study shows that models trained on PCTRAN transfer to plant data.
- To do: scope every claim to simulated transients. The noise sweep over m tests
  robustness, not realism.

**A6. Noise model values are typical, not plant-specific (Judgement).**
- The class values come from setpoint documents; drift and dropout rates are assumptions.
- To do: get supervisor confirmation or plant specifications. The m sweep and stating
  the values as assumptions cover most reviewer objections.

**A7. Sibling scenarios are nearly identical (checked in LOSO A2).**
- SGATR and SGBTR differ only by loop.
- LOCA and LOCAC differ only by leg.
- SLBIC and SLBOC are steam line breaks inside versus outside containment.
- Şüyun reports MD and SLBOC are identical on the primary side.
- Holding out one scenario therefore mostly tests "nearest sibling", not "new physics".
- To do: report both single-scenario LOSO and the family reading (A6, exploratory).
  SCOPE [C2] holds out whole families; cite the difference.

**A8. Within a scenario, runs form a one-dimensional severity sweep (Judgement).**
- Grouped folds by run are still interpolation between neighbouring severities.
- To do: report experiment 1 (P2 extrapolation) prominently. Zhang et al. covered 0 of
  20 extrapolation runs [C1].

**A9. Design bias from the thesis era (already disclosed, PROTOCOL section 0).**
- The 6 channels, the gate thresholds, the verifier design and the GBM settings were
  chosen on data that includes today's test folds and holdout.
- The fresh split removes threshold-tuning bias, not design bias.
- To do: keep the disclosure in the paper.

**A10. Pre-registration is not externally provable. Serious for credibility
(Judgement).**
- The protocol and addenda live in a local git branch, and git history can be rewritten
  (this repository's history was rewritten in October).
- A reviewer can only take the dates on trust.
- To do: timestamp the protocol publicly before experiment 2 and before the holdout run
  (OSF registration, a Zenodo snapshot, or pushing the branch). This is an outward-facing
  step; it needs your decision.

**A11. Forking paths (Judgement).**
- There are 9 arms, 2 operating points and several designs, and three addenda (A2, A5,
  A6) were written after some results were seen.
- To do: report every arm and design. Label A6 exploratory, as already done. Keep the
  experiment 0 decision on the as-published data.

**A12. Statistical power on rare errors (Judgement).**
- At a 1 % risk target, selective risk rests on a few runs with errors.
- The holdout has about 20 runs per scenario.
- To do: keep run-level bootstrap within scenario and report run counts next to rates.

**A13. Already handled.**
- LOCAC/26 is an SLBIC trace (A2).
- Identical recordings are collapsed (A5).
- A window-identity guard is in place (guard 1b).
- The holdout duplicate rule is fixed (A5 item 6).

## B. Novelty and competition

**B1. The field moved fast in 2026 (Source).** Four NPPAD papers or bundles appeared between
June and October:

| Work | What it covers | What it leaves open |
|---|---|---|
| Zhang, Sha, Tao [C1] | Data audit; onset-aligned benchmark; conformal sets; noise; severity extrapolation | Onset detection "not evaluated"; no leave-one-class-out |
| Aseeri, SCOPE [C2] | Unknown whole families; causal windows; run-level AUROC 0.884 | No closed-set misdiagnosis rate; no abstention or risk–coverage; onset not defined; its 7–12 min claim does not match its own table |
| Ohemeng & Sheldon [C3] | Detection only, trained on normal data | No onset latency (files start at the fault); no noise |
| Şüyun [C4] | One onset-aligned window per run; reject option; noise scaled to sensor spread; edge hardware | Random split by run with no de-duplication (MD: 100 runs, 15 distinct contents); not peer-reviewed |

- What remains ours:
  1. online diagnosis with the onset detected rather than given, under an
     instrument-based noise model (experiment 2; nobody has it);
  2. closed-set misdiagnosis of unseen single scenarios, with abstention, the family
     structure and the memory trade-off;
  3. the negative architecture result: the verifier does not beat a calibrated GBM;
  4. new data findings: the LOCAC/26 content proof, the SLBIC/1–25 initial-state
     shortcut, and the start-up artefact channels.
- Risk: someone publishes online onset detection first.
- To do: move fast on experiment 2. Consider an arXiv preprint as soon as results are
  final.

**B2. A partly negative paper (Judgement).** "The proposed system is not better than a
baseline" is harder to place in some journals. To do: frame the paper around honest
evaluation of early diagnosis (onset, noise, unknown accidents) with the architecture
comparison as one result, not the headline.

## C. Rules, institution, publishing

**C1. Export-control expert conclusion (Source).**
- Russian universities require an "экспертное заключение о возможности открытого
  опубликования" before publishing, including in foreign journals. It is done under the
  standard methodology approved by the Russian export control commission, usually within
  5–10 working days [R1–R3].
- A nuclear topic may draw closer review, even though the data is an open Chinese dataset
  and the simulator is generic.
- To do: ask your department how it works there; start it before submission.

**C2. Supervisor and affiliation (Judgement).** Decide co-authorship with your supervisor
and get their agreement before any submission or preprint.

**C3. Sanctions and payment (Source).**
- Russian authors often cannot pay article processing charges from Russia, and some
  journals have geopolitical-conflict policies [R4–R6].
- To do:
  - prefer journals without an author fee (subscription or hybrid without open access);
  - check whether your university is on a sanctions list (I did not search with its
    name, to keep it private);
  - check the target journal's policy.

**C4. Overlap with the thesis (Source).**
- Elsevier states that a thesis is not prior publication [R7]. Springer and Taylor &
  Francis decide per journal; MDPI's position was not found.
- The thesis goes into the university electronic library after the anti-plagiarism check
  [R8]. If the paper appears before the defence, the thesis must cite it; ask the
  department how self-citation is treated.
- To do:
  - cite the thesis in the paper and the paper in the thesis;
  - check the target journal's prior-publication rule.

**C5. Disclosure of AI assistance (Source).**
- Elsevier requires a separate AI declaration statement at submission, published with the
  article, when AI tools were used in preparing the manuscript [R9]. Many journals have
  similar rules.
- This is the author's obligation under the journal's policy; check the target journal.

**C6. Licences (checked).**
- The NPPAD GitHub repository is MIT-licensed; reuse with attribution is fine.
- Check the figshare record as well before quoting a licence in the paper.
- Raw data stays out of our public repository in any case.

**C7. Code release and anonymity (Judgement).**
- The thesis repository is public under your name, which breaks double-blind review.
- To do: use an anonymised copy for double-blind venues. The paper branch is not pushed
  yet.

**C8. arXiv (Judgement, from general knowledge; verify).** First-time submitters may need
an endorsement in the chosen category.

## D. Time

**D1. Thesis work comes first.** The practice defence is on 22–28 December 2026.
- The thesis-side fixes (PROTOCOL section 8) are small and should be done before it:
  - novelty wording;
  - the 7-probe-run caveat;
  - the LOCAC/26 sentence;
  - confidence intervals.
- Paper sequence after that:
  1. addendum A7: noise values, A1/A2 handling, drift and dropout;
  2. experiment 2;
  3. experiment 3;
  4. external timestamp;
  5. holdout once;
  6. writing;
  7. export-control conclusion;
  8. submission.

## Sources

- [C1] Zhang, Sha, Tao, Applied Sciences 16(19) 9622, 2026. https://www.mdpi.com/2076-3417/16/19/9622
- [C2] Aseeri, Electronics 15(11) 2408, 2026. https://www.mdpi.com/2079-9292/15/11/2408
- [C3] Ohemeng, Sheldon, Sensors 26(21) 6812, 2026. https://www.mdpi.com/1424-8220/26/21/6812
- [C4] Şüyun, Zenodo 10.5281/zenodo.23375644, 2026. https://zenodo.org/records/23375644
- [S1] PCTRAN AP1000 small-break LOCA study, Nuclear Technology (ANS). https://www.ans.org/pubs/journals/nt/article-57447/
- [R1] NUST MISIS, export-control expertise. https://misis.ru/science/expert/
- [R2] NSTU, instructions for the expert conclusion. https://www.nstu.ru/static_files/63523/expert_instructions.pdf
- [R3] ITMO, materials expertise procedure. https://student.itmo.ru/files/2552
- [R4] Moscow Times, 2026-08-06, Russian scientists working in isolation. https://www.themoscowtimes.com/2026/08/06/alienated-from-west-russias-scientists-grapple-with-working-in-isolation
- [R5] Scholarly Kitchen, "Decoupling from Russia". https://scholarlykitchen.sspnet.org/2022/03/02/decoupling-from-russia/
- [R6] EPJ A policy on geopolitical conflict. https://link.springer.com/journal/10050/updates/20227296
- [R7] Elsevier, clarification of prior publication policy. https://www.elsevier.com/connect/clarification-of-our-policy-on-prior-publication
- [R8] NSTU, instruction on ВКР and the electronic library. https://www.nstu.ru/public_files/6/vkr/Instrukcia_po_rabote_s_vkr.pdf
- [R9] Elsevier, generative AI policies for journals. https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
- NPPAD: Qi et al., Scientific Data 9, 766 (2022). https://www.nature.com/articles/s41597-022-01879-1 ; repository (MIT licence) https://github.com/thu-inet/NuclearPowerPlantAccidentData
