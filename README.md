# vibration-fault-diagnosis

[![CI](https://github.com/mhammaddiranyeng-cell/vibration-fault-diagnosis/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/vibration-fault-diagnosis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Predictive maintenance for motors and pumps from one accelerometer.** `vibdiag` takes a vibration record and returns:

- a fault diagnosis (imbalance, misalignment, looseness, or an outer-race, inner-race or ball bearing defect)
- the evidence behind it
- an ISO 10816-3 severity zone
- a maintenance work order

It combines analyst rules you can explain to a technician with a random forest trained on speed-independent features. It runs fully offline. A simulator stands in for hardware, and Claude is optional.

## Why

Bearings cause a large share of motor and pump failures in water stations, factories and treatment plants. Waiting for a failure is expensive. A simple overall vibration reading misses early bearing damage completely: when a bearing starts to pit, the velocity level that ISO 10816 grades usually stays in the green zone. The damage first shows in the *envelope spectrum*, as small impacts repeating at the bearing's defect frequencies.

This project packages the standard analyst workflow (velocity orders, envelope demodulation and ISO grading) into a small Python tool that runs on a laptop or a Raspberry Pi next to the machine.

## How it works

```
 accelerometer (g)
        │
        ├─► speed refinement ── strongest 1× line within ±5 % of nameplate rpm (zero-padded FFT + parabolic fit)
        │
        ├─► time domain ─────── RMS, peak, crest factor, kurtosis, skewness, shape / impulse factor
        │
        ├─► velocity (mm/s) ─── ISO 10816-3 RMS 10–1000 Hz → zone A/B/C/D
        │                      orders 0.5×, 1×, 2×, 3×, 4–10× harmonics, 1.5/2.5/3.5× sub-harmonics
        │
        └─► envelope ────────── pick the most impulsive band (kurtogram-lite) → band-pass → Hilbert
                               → envelope spectrum → dB above floor at BPFO, BPFI, 2×BSF harmonics
                                         │
                 22 speed-normalised features
                    ┌────────────┴────────────┐
             analyst rules               random forest
         (diagnosis + evidence)     (second opinion + probs)
                    └────────────┬────────────┘
                     work order (Claude or offline template)
```

| Fault | Signature used |
|---|---|
| Imbalance | Dominant, clean 1× (≥ 2 mm/s, 2×/1× < 0.5) |
| Misalignment | 2× ≥ 1× and ≥ 1 mm/s, usually with 3× |
| Mechanical looseness | Many running-speed harmonics (≥ 4 of 3×–10× above 20 % of 1×) and/or 0.5× sub-harmonics |
| Outer race | Envelope lines at BPFO and harmonics |
| Inner race | Envelope lines at BPFI, modulated at 1× (shaft-rate sidebands) |
| Ball / roller | Envelope lines at 2×BSF, modulated at the cage frequency (FTF) |

The bearing calls use the **median** of the first three harmonic peaks, not the sum. One coincidental line, such as 3×BPFO sitting next to 2×BPFI, therefore cannot trigger a false bearing alarm.

### The simulator

The `vibdiag.signals` module generates realistic accelerometer records, so everything can be developed and tested without a test rig:

- Shaft components are specified in **velocity**, as they scale in real machines and as ISO grades them.
- Bearing defects are an impact train at the defect frequency with about 1 % slip jitter, ringing a 2.6–3.6 kHz structural resonance. Inner-race impacts are amplitude-modulated by the load zone and ball impacts by the cage.
- Optional **100 Hz electrical vibration** (2× the 50 Hz line frequency) and a **nameplate speed error** reproduce the most common false alarms in the field.
- Bearing geometries for the SKF 6205 (the CWRU test-rig bearing), 6203 and 6308 are included. Any other geometry can be added with `BearingGeometry(...)`.

## Example output

```text
$ vibdiag diagnose examples/inner_race_1750rpm.csv --rpm 1780 --plot
Diagnosis : INNER_RACE  (confidence: high)
Severity  : ISO 10816-3 zone A - 0.89 mm/s RMS (group2_rigid)
Evidence  :
  - Envelope spectrum (2000-4000 Hz, kurtosis 10.7): BPFI = 157.9 Hz and harmonics are 31.5 dB above the noise floor
  - ISO 10816-3 (group2_rigid): 0.89 mm/s RMS -> zone A (typical of newly commissioned machines); running speed refined from 1x peak: 1749 rpm (nominal 1780)
  - Overall velocity is still acceptable: early bearing damage shows up in the envelope long before it moves ISO velocity levels
Action    : Inner race defect: these progress faster than outer race faults. Check lubrication and plan bearing replacement within weeks; trend envelope dB every few days.

Envelope spectrum (band 2000-4000 Hz)
│                █
│                █
│                █
│                █               ▄
│  ▄            ▄█               █
│  █▄         █ ██ ▄             █               ▄
│  ██        ██ ██ █▄         ▄ ██ ▄             █
│  ██        ██ ██ ██        ██ ██ █▄        ▄█ ██ ▄▄         ▄ ▄
└────────────────────────────────────────────────────────────────
           O  B  I
 O=BPFO 104.5 Hz  I=BPFI 157.9 Hz  B=2xBSF 137.4 Hz
 0 Hz                                                    632 Hz
```

The nameplate said 1780 rpm, but the motor was actually running at 1749 rpm under load. Without the speed refinement, the 3rd BPFI harmonic would be searched about 9 Hz away from where it really is. The tall line is BPFI. The lines on each side of it are the 1× (shaft-rate) sidebands that are typical of an inner-race defect.

`vibdiag demo` diagnoses one simulated record of every class:

```text
true fault    rule diagnosis  conf    ISO   v_rms  key evidence
--------------------------------------------------------------------------------------------------------------
healthy       healthy         high    A      0.79  No defect frequency rises above the envelope noise floor (BPFO 5.9 ...
imbalance     imbalance       high    C      4.35  1x (30.0 Hz) = 4.35 mm/s dominates the spectrum; 2x/1x = 0.06, few ...
misalignment  misalignment    high    D      5.99  2x (60.0 Hz) = 5.59 mm/s is 397% of 1x (1.41 mm/s); 3x = 1.56 mm/s
looseness     looseness       high    B      2.77  8 of the 3x-10x running-speed harmonics exceed 20% of 1x; 0.5x is 6...
outer_race    outer_race      high    A      0.54  Envelope spectrum (500-2500 Hz, kurtosis 19.5): BPFO = 107.4 Hz and...
inner_race    inner_race      high    A      0.51  Envelope spectrum (500-2500 Hz, kurtosis 19.0): BPFI = 162.6 Hz and...
ball          ball            high    A      0.61  Envelope spectrum (500-2500 Hz, kurtosis 21.4): 2xBSF = 141.0 Hz an...
```

All three bearing faults are in ISO zone **A**. Their velocity looks fine, but the envelope catches them.

## Benchmark

`vibdiag benchmark` trains on 900–1800 rpm and tests on **speeds it has never seen** (2000–3600 rpm). This works because every feature is measured in orders of running speed or in defect-frequency dB. The full report is in [`examples/benchmark.md`](examples/benchmark.md).

| Scenario | Conditions | Analyst rules | Random forest |
|---|---|---|---|
| standard | fault severity 0.4–1.0, sensor noise 0.02–0.08 g, exact speed | **100.0 %** | 97.7 % |
| hard | incipient faults (severity 0.15–1.0), noise up to 0.2 g, ±3 % speed error, 0–1.5 mm/s of 100 Hz electrical vibration | 88.6 % | **94.3 %** |

What the numbers show:

- On clean data, the hand-written rules are already perfect, and they explain themselves.
- On hard, noisy data, the random forest recovers most of the incipient faults that fall just under the rule thresholds. It is best used as a **second opinion**: the work order flags it when the two disagree.
- An earlier version without speed refinement scored 68 % (rules) and 79 % (random forest) on the hard scenario. Correcting the nameplate speed from the spectrum was the single biggest improvement.
- Feature extraction takes about 70 ms per 1 s record at 12 kHz on a laptop CPU, which is light enough for a Raspberry Pi 4 gateway.

> These results come from simulated data. Before trusting the thresholds on a real machine, validate them on recorded data (for example the CWRU or Paderborn bearing datasets) and on a baseline from your own machine.

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/vibration-fault-diagnosis
cd vibration-fault-diagnosis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m vibdiag demo                                   # every fault class, end to end
python -m vibdiag simulate --fault outer_race --rpm 1480 --severity 0.4 -o pump.csv
python -m vibdiag diagnose pump.csv --plot --work-order  # fs / rpm read from the CSV header
python -m vibdiag train -o model.joblib                  # random forest on simulated data
python -m vibdiag diagnose pump.csv --model model.joblib --json
python -m vibdiag benchmark -o report.md
pytest -q
```

To diagnose your own data, use a one-column CSV of acceleration in **g**, and pass the sample rate and nominal speed:

```bash
python -m vibdiag diagnose motor_de.csv --fs 25600 --rpm 1480 --bearing 6308 --machine-class group1_rigid
```

### Optional: work orders written by Claude

```bash
export ANTHROPIC_API_KEY=...   # or: ant auth login
python -m vibdiag diagnose pump.csv --explain
```

`--explain` sends only the diagnosis, the evidence and about 10 key features to `claude-opus-5-5` through the official `anthropic` SDK. It does not send the raw signal. Claude returns a short work order covering what to check and in what order, the parts and tools to prepare, lock-out/tag-out, and how to verify the fix. When no key is set, or the call fails or is refused, the tool falls back to the offline template, so the CLI never breaks.

## Python API

```python
from vibdiag.signals import simulate
from vibdiag.features import extract_features
from vibdiag.rules import rule_diagnose

sig = simulate("ball", rpm=2950, severity=0.5, seed=1)
feats = extract_features(sig.accel_g, sig.fs, rpm=2950)
diag = rule_diagnose(feats, rpm=2950, machine_class="group2_rigid")
print(diag.label, diag.iso_zone, diag.evidence)
```

## Project layout

```
vibdiag/
  bearing.py    bearing geometry → FTF / BPFO / BPFI / BSF
  signals.py    fault simulator + CSV I/O
  features.py   spectra, velocity, envelope (kurtogram-lite), speed refinement, 22 features
  rules.py      analyst rules with evidence + ISO 10816-3 zones
  model.py      random-forest training / persistence / prediction
  benchmark.py  rules vs ML on unseen speeds, standard + hard scenarios
  explain.py    work orders (Claude or offline)
  plot.py       ASCII spectrum plot
  cli.py        simulate | diagnose | train | benchmark | demo
tests/          84 pytest tests (physics checks, rules, ML, CLI, a fake Claude client)
```

## Where it fits

The same pipeline can run on an edge gateway. An ESP32 with an ADXL345/ADXL1002, or an IEPE sensor on a DAQ, streams data over MQTT to a Raspberry Pi, which runs `vibdiag` every few minutes and writes the zone and diagnosis to a PLC or SCADA tag over Modbus. Only the alarm and the work order leave the site.

## Tech

Python 3.12 · NumPy · SciPy (Butterworth SOS filters, Hilbert transform, FFT) · scikit-learn (random forest) · joblib · Anthropic Python SDK (optional) · pytest · GitHub Actions

## License

MIT
