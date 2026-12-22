# Walkthrough: `LOCA/51.csv`, window 5

## 1. Split

- run id `76c7c09e4456`, scenario **LOCA**, severity 51, simulator malfunction code 1
- test fold **3**; tuning fold 4; fitting folds [0, 1, 2]
- in test fold: True; in tuning runs: False; in fitting runs: False; in holdout: False

## 2. Original CSV vs processed data

- CSV `/Users/evashelmanova/Documents/atomic/NPPAD/raw/Operation_csv_data/LOCA/51.csv`: 348 rows, 97 columns; processed run: 348 rows, 96 channels
- max |time difference| = 0 s; max |value difference| = 4.73e-05 (largest relative 4.0e-08: processed data are stored as float32)

First three rows, the six generator parameters:

| TIME | PWNT | TAVG | PSGA | P | PRB | LVPZ |
|---|---|---|---|---|---|---|
| 0 | 100.0000 | 310.0000 | 67.0000 | 155.5000 | 1.0340 | 62.0000 |
| 10 | 100.3528 | 309.9801 | 66.9856 | 155.4682 | 1.0340 | 61.9441 |
| 20 | 100.3361 | 309.9777 | 66.9827 | 155.4674 | 1.0340 | 61.9461 |

## 3. Window 5: rows 30-41, t = 300-410 s

The decision for this window may only use rows 0 to 41 (t <= 410 s).

## 4. Normalisation (fitted on this fold's fitting runs only)

- primary pressure P: mean 134.4757, std 39.0371 over 532 fitting runs
- constant (dropped) channels in this fold: ['QRHR', 'QFCL', 'EBK', 'MDBR', 'MCRT', 'MGAS', 'TCRT']

## 5. Window features, channel P (by hand vs experiment)

| feature | by hand | experiment |
|---|---|---|
| first | -1.694509 | -1.694509 |
| last | -1.742010 | -1.742010 |
| mean | -1.719608 | -1.719608 |
| std | 0.014658 | 0.014658 |
| min | -1.742010 | -1.742010 |
| max | -1.694509 | -1.694509 |
| slope | -0.004240 | -0.004240 |

## 6. Event memory, channel P (by hand vs experiment)

Onset = start of record (t = 0 s). Memory = change of P at 30, 60, 120 s after onset, usable only if that moment is <= t_end = 410 s.

| offset | known at t_end? | by hand (in std units) | experiment |
|---|---|---|---|
| 30 s | True | -0.000721 | -0.000721 |
| 60 s | True | -0.000613 | -0.000613 |
| 120 s | True | -0.427540 | -0.427540 |

## 7. What experiment 0 decided for this window (as-published data, risk <= 1 % operating point)

- deviation gate: event; novelty check: familiar; truth: **LOCA**

| arm | diagnosis given | diagnosed scenario | correct |
|---|---|---|---|
| GBM_6_W | no (abstains) | - | - |
| GBM_6_WM | yes | LOCA | yes |
| GBM_82_W | no (abstains) | - | - |
| GBM_82_WM | yes | LOCA | yes |
| GV_6_W | no (abstains) | - | - |
| GV_6_WM | yes | LOCA | yes |
| GV_82_W | no (abstains) | - | - |
| GV_82_WM | yes | LOCA | yes |
| T | yes | LOCA | yes |

## 8. Code to read

- `paper/make_folds.py` (whole file): how runs are assigned to holdout and folds
- `paper/exp0.py` lines 285-425 (`run_fold`): what is fitted on which runs
- this file's checks: steps 2, 5 and 6 assert that the experiment used exactly these values
