# Experiment 2 noise model — PROPOSAL (not binding until fixed in an addendum)

Status: draft, 2026-12-15, for the author and supervisor to confirm or replace with plant
instrument specifications. Once agreed, the values are copied into a dated PROTOCOL
addendum before experiment 2 is run.

## Principle

NPPAD (PCTRAN) values are noise-free. Each channel gets an accuracy class `a`, expressed as
a 95 % (2-sigma) accuracy in % of calibrated span. The noise added to every 10 s sample is
Gaussian with sigma = m * (a / 2) * span, with multiplier m in {0, 0.5, 1, 2} (PROTOCOL
section 5). The sweep over m makes the conclusions robust to the exact class values,
which are typical values, not plant-specific ones.

- Span: NPPAD gives no instrument ranges. Span = 0.1–99.9 percentile range of the channel
  over the fitting runs only (normal and accident values, as for wide-range accident
  monitoring instruments). Fitted on fitting runs, so no leakage.
- Radiation channels are log-range instruments: noise is multiplicative,
  value * exp(N(0, m * ln(1 + a) / 2)), with a floor of 1 % of span on near-zero
  readings.

## Classes

| Class | a (2σ, % span) | Channels | Basis |
|---|---|---|---|
| Pressure | 1.0 | P, PSGA, PSGB, PRB, PRBA | Transmitter reference accuracy ±0.5 % span (pressurizer pressure, 800 psi span) [2]; typical measurement uncertainty 1–2 % of calibrated span [3] |
| Temperature | 1.0 | TAVG, THA, THB, TCA, TCB, TRB | RTD/thermocouple channels; within the 1–2 % typical band [3] |
| Level | 2.0 | LVPZ, LSGA, LSGB, NSGA, NSGB, LVCR, LWRB, TKLV | Differential-pressure level channels carry the largest allowances in setpoint calculations [1, 4] |
| Flow | 2.0 | WRCA, WRCB, WFWA, WFWB, WSTA, WSTB, WHPI, WECS, WSPY, WCSP, WCFT, WLPI, WCHG, WLD, WUP, WRLA, WRLB | Differential-pressure flow; upper end of the 1–2 % band [3] |
| Power | 2.0 | PWNT, PWR, QMWT, TBLD, QMGA, QMGB, HTR, QRHR, QFCL | Ex-core nuclear instrumentation calibrated against heat balance; 2 % of rated power is the usual allowance |
| Radiation | 20 (relative) | RM1–RM4, RC87, RC131, STRB, STSG, STTB, DTHY, DWB | Log-range monitors; relative, not span-based |
| Computed | 5.0 | SCMA, SCMB, TSAT, VOL, VOID, DNBR, RRCA, RRCB, RRCO, PPM, CNH2 | Derived from measured quantities or sampled (boron); inherit the error of their inputs, so a wider class is used |
| Not measured in a plant | 5.0 (decided) | RHBR, RHMT, RHFL, RHRD, RH, TF, TFSB, TFPK, TPCT, FRCL, FRZR, MH2, HUP, RBLK, SGLK, severe-accident channels | Simulator internal states |

Channels the thesis treats as label proxies (WLR, HLW, WTRA, WTRB, WBK, MBK, EBK, WFLB) are
never model inputs and get no class.

## Choices the author must make

1. **Simulator internal states** (last row). DECIDED by the author on 2026-12-15: option A,
   the Computed class (5 %) for these channels, keeping the 82-channel arms comparable with
   experiment 0; a sensitivity arm restricted to plant-measurable channels is added.
   (Option B, dropping them from all arms, was not chosen.)
2. **Values**: confirm the classes, or replace them with plant specifications if the
   supervisor can provide them (better source than [1–4]).
3. **Drift and dropout** (PROTOCOL section 5), proposed:
   - drift = linear ramp to ±a (random sign per channel) over the run;
   - dropout = a channel freezes at its last value from a random time, each channel
     independently with probability 1 % per run.

## Sources

1. Westinghouse Setpoint Methodology for Protection Systems, NRC ADAMS ML010020072. https://www.nrc.gov/docs/ML0100/ML010020072.pdf
2. Engineering Standards Manual IES-3B, Instrument Loop Accuracy and Setpoint Calculation Methodology, NRC ADAMS ML043570383. https://www.nrc.gov/docs/ML0435/ML043570383.pdf
3. Duke Power Company letter on setpoint uncertainties, NRC ADAMS ML20092K342. https://www.nrc.gov/docs/ML2009/ML20092K342.pdf
4. Kewaunee Nuclear Plant setpoint enclosure, NRC ADAMS ML033210320. https://www.nrc.gov/docs/ML0332/ML033210320.pdf

The values in the table are typical figures drawn from these documents. They have not
been checked line by line against each one. Before the paper cites them, read the cited
pages and quote the exact numbers.
