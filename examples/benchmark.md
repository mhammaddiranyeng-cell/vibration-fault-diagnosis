# Fault diagnosis benchmark

Each scenario trains on 280 simulated records at 900-1800 rpm and tests on 175 records at **unseen speeds** (2000-3600 rpm).

| Scenario | Conditions | Analyst rules | Random forest |
|---|---|---|---|
| standard | fault severity 0.4-1.0, sensor noise 0.02-0.08 g, exact speed | 100.0% | 97.7% |
| hard | fault severity 0.15-1.0 (incipient faults), sensor noise up to 0.2 g, +/-3 % speed error, 0-1.5 mm/s of 100 Hz electrical vibration | 88.6% | 94.3% |

## Scenario: standard

| Class | Rules recall | Random forest recall |
|---|---|---|
| healthy | 100% | 100% |
| imbalance | 100% | 100% |
| misalignment | 100% | 100% |
| looseness | 100% | 100% |
| outer_race | 100% | 84% |
| inner_race | 100% | 100% |
| ball | 100% | 100% |

Random forest confusion matrix (rows = true, columns = predicted):

| true \ pred | hlth | imb | mis | loose | outer | inner | ball |
|---|---|---|---|---|---|---|---|
| hlth | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| imb | 0 | 25 | 0 | 0 | 0 | 0 | 0 |
| mis | 0 | 0 | 25 | 0 | 0 | 0 | 0 |
| loose | 0 | 0 | 0 | 25 | 0 | 0 | 0 |
| outer | 0 | 0 | 0 | 0 | 21 | 4 | 0 |
| inner | 0 | 0 | 0 | 0 | 0 | 25 | 0 |
| ball | 0 | 0 | 0 | 0 | 0 | 0 | 25 |

Rule engine confusion matrix:

| true \ pred | hlth | imb | mis | loose | outer | inner | ball |
|---|---|---|---|---|---|---|---|
| hlth | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| imb | 0 | 25 | 0 | 0 | 0 | 0 | 0 |
| mis | 0 | 0 | 25 | 0 | 0 | 0 | 0 |
| loose | 0 | 0 | 0 | 25 | 0 | 0 | 0 |
| outer | 0 | 0 | 0 | 0 | 25 | 0 | 0 |
| inner | 0 | 0 | 0 | 0 | 0 | 25 | 0 |
| ball | 0 | 0 | 0 | 0 | 0 | 0 | 25 |

Most important features: `env_bpfi_db` (0.089), `env_bsf_db` (0.088), `env_bpfo_db` (0.076), `v_1x` (0.063), `v_2x` (0.062), `v_rms_mm_s` (0.058)

## Scenario: hard

| Class | Rules recall | Random forest recall |
|---|---|---|
| healthy | 100% | 100% |
| imbalance | 76% | 84% |
| misalignment | 76% | 100% |
| looseness | 96% | 88% |
| outer_race | 92% | 100% |
| inner_race | 84% | 88% |
| ball | 96% | 100% |

Random forest confusion matrix (rows = true, columns = predicted):

| true \ pred | hlth | imb | mis | loose | outer | inner | ball |
|---|---|---|---|---|---|---|---|
| hlth | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| imb | 3 | 21 | 1 | 0 | 0 | 0 | 0 |
| mis | 0 | 0 | 25 | 0 | 0 | 0 | 0 |
| loose | 3 | 0 | 0 | 22 | 0 | 0 | 0 |
| outer | 0 | 0 | 0 | 0 | 25 | 0 | 0 |
| inner | 2 | 0 | 0 | 0 | 1 | 22 | 0 |
| ball | 0 | 0 | 0 | 0 | 0 | 0 | 25 |

Rule engine confusion matrix:

| true \ pred | hlth | imb | mis | loose | outer | inner | ball |
|---|---|---|---|---|---|---|---|
| hlth | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| imb | 5 | 19 | 1 | 0 | 0 | 0 | 0 |
| mis | 6 | 0 | 19 | 0 | 0 | 0 | 0 |
| loose | 1 | 0 | 0 | 24 | 0 | 0 | 0 |
| outer | 0 | 0 | 2 | 0 | 23 | 0 | 0 |
| inner | 2 | 0 | 0 | 2 | 0 | 21 | 0 |
| ball | 0 | 0 | 0 | 1 | 0 | 0 | 24 |

Most important features: `env_bpfo_db` (0.093), `env_bsf_db` (0.091), `v_2x` (0.085), `band_kurtosis` (0.081), `v_3x` (0.078), `ratio_2x_1x` (0.076)

Feature extraction: 67 ms per 1 s record at 12 kHz on the machine that ran this.
