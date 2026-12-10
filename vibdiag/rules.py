"""Explainable rule-based diagnosis and ISO 10816-3 severity grading.

These are the rules a vibration analyst applies by hand when looking at a
velocity spectrum and an envelope spectrum. Every call comes with the evidence
that triggered it, so a technician can check it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .bearing import SKF_6205, BearingGeometry

# ISO 10816-3 zone boundaries A/B, B/C, C/D in mm/s RMS (10-1000 Hz).
# Group 1: large machines 300 kW - 50 MW. Group 2: medium machines 15 - 300 kW.
ISO_10816_3: dict[str, tuple[float, float, float]] = {
    "group1_rigid": (2.3, 4.5, 7.1),
    "group1_flexible": (3.5, 7.1, 11.0),
    "group2_rigid": (1.4, 2.8, 4.5),
    "group2_flexible": (2.3, 4.5, 7.1),
}
ZONE_TEXT = {
    "A": "typical of newly commissioned machines",
    "B": "acceptable for unrestricted long-term operation",
    "C": "unsatisfactory - plan corrective action at the next opportunity",
    "D": "severe - vibration is likely to cause damage",
}

ENVELOPE_DB_THRESHOLD = 12.0
LABELS = ("healthy", "imbalance", "misalignment", "looseness", "outer_race", "inner_race", "ball")

RECOMMENDATIONS = {
    "healthy": "No action. Keep the normal route-based measurement interval.",
    "imbalance": "Check for build-up or erosion on the impeller/fan, then field-balance in one or two planes. Verify after balancing that 1x falls below 1.0 mm/s.",
    "misalignment": "Check coupling condition and soft foot, then laser-align the shafts (offset and angular) to the coupling manufacturer's tolerance. Re-measure 2x/1x afterwards.",
    "looseness": "Inspect base bolts, bearing housing caps and the baseplate/grout for cracks or loose fasteners; torque to spec. Check bearing fit on the shaft and in the housing.",
    "outer_race": "Outer race defect: increase monitoring to weekly, check lubrication, and plan a bearing replacement at the next planned stop. Order a replacement bearing now.",
    "inner_race": "Inner race defect: these progress faster than outer race faults. Check lubrication and plan bearing replacement within weeks; trend envelope dB every few days.",
    "ball": "Rolling-element defect: check lubrication and contamination, plan bearing replacement, and trend the 2x BSF envelope peak and cage (FTF) sidebands.",
}


@dataclass
class Diagnosis:
    label: str
    confidence: str  # high | medium | low
    evidence: list[str]
    iso_zone: str
    v_rms_mm_s: float
    machine_class: str
    rpm: float
    recommendation: str
    secondary: list[str] = field(default_factory=list)
    ml: dict | None = None
    features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def iso_zone(v_rms_mm_s: float, machine_class: str = "group2_rigid") -> str:
    """Evaluation zone A-D for a velocity RMS value under ISO 10816-3."""
    try:
        ab, bc, cd = ISO_10816_3[machine_class]
    except KeyError:
        raise ValueError(f"unknown machine class {machine_class!r}; choose from {sorted(ISO_10816_3)}") from None
    if v_rms_mm_s < ab:
        return "A"
    if v_rms_mm_s < bc:
        return "B"
    if v_rms_mm_s < cd:
        return "C"
    return "D"


def rule_diagnose(
    feats: dict[str, float],
    rpm: float,
    machine_class: str = "group2_rigid",
    bearing: BearingGeometry = SKF_6205,
) -> Diagnosis:
    """Apply analyst rules to a feature dict from :func:`vibdiag.features.extract_features`.

    If the features carry a refined speed (``_rpm``) it is used instead of ``rpm``.
    """
    nominal = rpm
    rpm = float(feats.get("_rpm", rpm))
    fr = rpm / 60.0
    freqs = bearing.defect_frequencies(fr)
    band = f"{feats.get('_band_lo', 0):.0f}-{feats.get('_band_hi', 0):.0f} Hz"
    findings: list[tuple[str, float, str]] = []  # (label, score >= 1 means rule fired, evidence)

    # --- bearing defects: envelope spectrum
    bearing_checks = [
        ("outer_race", "env_bpfo_db", "BPFO", freqs["bpfo"]),
        ("inner_race", "env_bpfi_db", "BPFI", freqs["bpfi"]),
        ("ball", "env_bsf_db", "2xBSF", 2 * freqs["bsf"]),
    ]
    for label, key, name, f in bearing_checks:
        db = feats[key]
        if db >= ENVELOPE_DB_THRESHOLD:
            findings.append(
                (
                    label,
                    db / ENVELOPE_DB_THRESHOLD,
                    f"Envelope spectrum ({band}, kurtosis {feats['band_kurtosis']:.1f}): "
                    f"{name} = {f:.1f} Hz and harmonics are {db:.1f} dB above the noise floor",
                )
            )

    # --- looseness: many harmonics and/or half-order sub-harmonics
    n_h = feats["n_sig_harmonics"]
    r_half = feats["ratio_half_1x"]
    if (n_h >= 4 and feats["ratio_harm_1x"] >= 0.5) or (r_half >= 0.25 and feats["v_half_x"] >= 0.4):
        findings.append(
            (
                "looseness",
                max(n_h / 4, r_half / 0.25),
                f"{int(n_h)} of the 3x-10x running-speed harmonics exceed 20% of 1x; "
                f"0.5x is {r_half:.0%} of 1x ({feats['v_half_x']:.2f} mm/s)",
            )
        )

    # --- misalignment: strong 2x relative to 1x
    r21 = feats["ratio_2x_1x"]
    if r21 >= 1.0 and feats["v_2x"] >= 1.0:
        findings.append(
            (
                "misalignment",
                r21,
                f"2x ({2 * fr:.1f} Hz) = {feats['v_2x']:.2f} mm/s is {r21:.0%} of 1x "
                f"({feats['v_1x']:.2f} mm/s); 3x = {feats['v_3x']:.2f} mm/s",
            )
        )

    # --- imbalance: dominant, clean 1x
    if feats["v_1x"] >= 2.0 and r21 < 0.5 and n_h < 4:
        findings.append(
            (
                "imbalance",
                feats["v_1x"] / 2.0,
                f"1x ({fr:.1f} Hz) = {feats['v_1x']:.2f} mm/s dominates the spectrum; "
                f"2x/1x = {r21:.2f}, few harmonics",
            )
        )

    v_rms = feats["v_rms_mm_s"]
    zone = iso_zone(v_rms, machine_class)
    zone_line = f"ISO 10816-3 ({machine_class}): {v_rms:.2f} mm/s RMS -> zone {zone} ({ZONE_TEXT[zone]})"
    if abs(rpm - nominal) > 0.002 * nominal:
        zone_line += f"; running speed refined from 1x peak: {rpm:.0f} rpm (nominal {nominal:.0f})"

    if not findings:
        evidence = [
            "No defect frequency rises above the envelope noise floor "
            f"(BPFO {feats['env_bpfo_db']:.1f} dB, BPFI {feats['env_bpfi_db']:.1f} dB, "
            f"2xBSF {feats['env_bsf_db']:.1f} dB; threshold {ENVELOPE_DB_THRESHOLD:.0f} dB)",
            f"1x = {feats['v_1x']:.2f} mm/s, 2x/1x = {r21:.2f}, {int(n_h)} significant harmonics",
            zone_line,
        ]
        label = "healthy"
        confidence = "high" if zone in "AB" else "low"
        if zone not in "AB":
            evidence.append("Overall level is high but no single fault pattern matches - investigate manually")
        return Diagnosis(label, confidence, evidence, zone, v_rms, machine_class, rpm, RECOMMENDATIONS[label], features=feats)

    findings.sort(key=lambda f: f[1], reverse=True)
    label, score, ev = findings[0]
    confidence = "high" if score >= 1.6 else "medium" if score >= 1.15 else "low"
    evidence = [ev, zone_line]
    if label in ("outer_race", "inner_race", "ball") and zone in "AB":
        evidence.append(
            "Overall velocity is still acceptable: early bearing damage shows up in the envelope long before it moves ISO velocity levels"
        )
    secondary = [f"{lbl}: {e}" for lbl, _, e in findings[1:]]
    return Diagnosis(label, confidence, evidence, zone, v_rms, machine_class, rpm, RECOMMENDATIONS[label], secondary, features=feats)
