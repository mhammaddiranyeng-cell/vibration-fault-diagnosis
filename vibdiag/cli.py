"""Command-line interface: simulate, diagnose, train, benchmark, demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bearing import BEARINGS, get_bearing
from .benchmark import run_benchmark, to_markdown
from .explain import work_order
from .features import envelope_spectrum, extract_features
from .model import load_model, make_dataset, predict, save_model, train
from .plot import ascii_spectrum
from .rules import ISO_10816_3, rule_diagnose
from .signals import FAULTS, load_csv, save_csv, simulate


def _cmd_simulate(a: argparse.Namespace) -> int:
    sig = simulate(a.fault, rpm=a.rpm, fs=a.fs, duration=a.duration, severity=a.severity,
                   noise_g=a.noise, bearing=get_bearing(a.bearing), seed=a.seed)
    save_csv(sig, a.output)
    print(f"wrote {a.output}: {a.fault}, {a.rpm:g} rpm, {a.fs:g} Hz, {len(sig.accel_g)} samples")
    return 0


def diagnose_signal(accel, fs, rpm, bearing_name="6205", machine_class="group2_rigid", model_path=None):
    bearing = get_bearing(bearing_name)
    feats = extract_features(accel, fs, rpm, bearing)
    diag = rule_diagnose(feats, rpm, machine_class, bearing)
    if model_path:
        diag.ml = predict(load_model(model_path), feats)
    return diag


def _cmd_diagnose(a: argparse.Namespace) -> int:
    sig = load_csv(a.file, fs=a.fs, rpm=a.rpm)
    diag = diagnose_signal(sig.accel_g, sig.fs, sig.rpm, a.bearing, a.machine_class, a.model)
    order_text, source = work_order(diag, use_llm=a.explain) if (a.explain or a.work_order) else (None, None)

    if a.json:
        out = diag.to_dict()
        out["features"] = {k: round(v, 4) for k, v in out["features"].items()}
        if order_text:
            out["work_order"] = {"source": source, "text": order_text}
        print(json.dumps(out, indent=2))
        return 0

    print(f"Diagnosis : {diag.label.upper()}  (confidence: {diag.confidence})")
    print(f"Severity  : ISO 10816-3 zone {diag.iso_zone} - {diag.v_rms_mm_s:.2f} mm/s RMS ({diag.machine_class})")
    if diag.ml:
        print(f"ML model  : {diag.ml['label']} ({diag.ml['probability']:.0%})")
    print("Evidence  :")
    for e in diag.evidence:
        print(f"  - {e}")
    for s in diag.secondary:
        print(f"  + also: {s}")
    print(f"Action    : {diag.recommendation}")

    if a.plot:
        bearing = get_bearing(a.bearing)
        freqs, amps, band, _ = envelope_spectrum(sig.accel_g, sig.fs)
        d = bearing.defect_frequencies(diag.rpm / 60)  # refined running speed
        markers = [("O", "BPFO", d["bpfo"]), ("I", "BPFI", d["bpfi"]), ("B", "2xBSF", 2 * d["bsf"])]
        print()
        print(ascii_spectrum(freqs, amps, fmax=min(4 * d["bpfi"], 0.45 * (band[1] - band[0])), markers=markers,
                             title=f"Envelope spectrum (band {band[0]:.0f}-{band[1]:.0f} Hz)"))
    if order_text:
        print(f"\n--- work order ({source}) ---\n{order_text}")
    return 0


def _cmd_train(a: argparse.Namespace) -> int:
    ds = make_dataset(a.n_per_class, rpm_range=(a.rpm_min, a.rpm_max), seed=a.seed)
    clf = train(ds.X, ds.y, seed=a.seed)
    save_model(clf, a.output)
    print(f"trained on {len(ds.y)} simulated records ({a.rpm_min:g}-{a.rpm_max:g} rpm) -> {a.output}")
    return 0


def _cmd_benchmark(a: argparse.Namespace) -> int:
    scenarios = ["standard", "hard"] if a.scenario == "all" else [a.scenario]
    md = to_markdown([run_benchmark(a.n_train, a.n_test, seed=a.seed, scenario=s) for s in scenarios])
    if a.output:
        Path(a.output).write_text(md)
        print(f"wrote {a.output}")
    print(md)
    return 0


def _cmd_demo(a: argparse.Namespace) -> int:
    print(f"{'true fault':<13} {'rule diagnosis':<15} {'conf':<7} {'ISO':<4} {'v_rms':>6}  key evidence")
    print("-" * 110)
    for i, fault in enumerate(FAULTS):
        sig = simulate(fault, rpm=a.rpm, seed=a.seed + i)
        d = diagnose_signal(sig.accel_g, sig.fs, sig.rpm)
        ev = d.evidence[0]
        ev = ev if len(ev) <= 70 else ev[:67] + "..."
        print(f"{fault:<13} {d.label:<15} {d.confidence:<7} {d.iso_zone:<4} {d.v_rms_mm_s:>6.2f}  {ev}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vibdiag", description="Vibration-based machine fault diagnosis.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write a simulated accelerometer record to CSV")
    s.add_argument("--fault", choices=FAULTS, default="healthy")
    s.add_argument("--rpm", type=float, default=1800)
    s.add_argument("--fs", type=float, default=12000)
    s.add_argument("--duration", type=float, default=1.0)
    s.add_argument("--severity", type=float, default=1.0)
    s.add_argument("--noise", type=float, default=0.03, help="sensor noise in g RMS")
    s.add_argument("--bearing", choices=sorted(BEARINGS), default="6205")
    s.add_argument("--seed", type=int)
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=_cmd_simulate)

    d = sub.add_parser("diagnose", help="diagnose an accelerometer CSV (values in g)")
    d.add_argument("file")
    d.add_argument("--fs", type=float, help="sampling rate in Hz (default: from file header)")
    d.add_argument("--rpm", type=float, help="shaft speed (default: from file header)")
    d.add_argument("--bearing", choices=sorted(BEARINGS), default="6205")
    d.add_argument("--machine-class", choices=sorted(ISO_10816_3), default="group2_rigid")
    d.add_argument("--model", help="trained model from `vibdiag train` for a second opinion")
    d.add_argument("--plot", action="store_true", help="print an ASCII envelope spectrum")
    d.add_argument("--work-order", action="store_true", help="append an offline work order")
    d.add_argument("--explain", action="store_true", help="work order written by Claude (needs ANTHROPIC_API_KEY)")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=_cmd_diagnose)

    t = sub.add_parser("train", help="train the random-forest classifier on simulated data")
    t.add_argument("-o", "--output", default="vibdiag_model.joblib")
    t.add_argument("--n-per-class", type=int, default=60)
    t.add_argument("--rpm-min", type=float, default=900)
    t.add_argument("--rpm-max", type=float, default=3600)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=_cmd_train)

    b = sub.add_parser("benchmark", help="rules vs random forest on unseen machine speeds")
    b.add_argument("--n-train", type=int, default=40)
    b.add_argument("--n-test", type=int, default=25)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--scenario", choices=["standard", "hard", "all"], default="all")
    b.add_argument("-o", "--output")
    b.set_defaults(func=_cmd_benchmark)

    m = sub.add_parser("demo", help="simulate and diagnose every fault class")
    m.add_argument("--rpm", type=float, default=1800)
    m.add_argument("--seed", type=int, default=7)
    m.set_defaults(func=_cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
