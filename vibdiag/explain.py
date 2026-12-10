"""Turn a diagnosis into a maintenance work order: Claude when available, templates otherwise."""

from __future__ import annotations

import json
import logging
import os

from .rules import Diagnosis

MODEL = "claude-opus-5-5"
log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a senior reliability engineer writing a maintenance work order for a plant technician. "
    "Use only the measurements and evidence given. Be specific and practical: what to check, in which order, "
    "what tools and spare parts to prepare, safety notes (lock-out/tag-out), and how to verify the fix with a "
    "follow-up measurement. Keep it under 250 words, plain text with short numbered steps. "
    "If the evidence is weak, say so and recommend a confirming measurement instead of a repair."
)

PRIORITY = {"A": "P4 - routine", "B": "P3 - planned", "C": "P2 - within 2 weeks", "D": "P1 - urgent"}
BEARING_PRIORITY = {"outer_race": "P3 - planned (order bearing now)", "inner_race": "P2 - within 2 weeks",
                    "ball": "P2 - within 2 weeks"}


def _payload(d: Diagnosis) -> dict:
    keep = ("v_rms_mm_s", "v_1x", "v_2x", "v_3x", "ratio_2x_1x", "n_sig_harmonics", "kurtosis",
            "band_kurtosis", "env_bpfo_db", "env_bpfi_db", "env_bsf_db")
    return {
        "diagnosis": d.label,
        "confidence": d.confidence,
        "iso_10816_3_zone": d.iso_zone,
        "machine_class": d.machine_class,
        "rpm": d.rpm,
        "evidence": d.evidence,
        "secondary_findings": d.secondary,
        "ml_classifier": d.ml,
        "key_features": {k: round(float(d.features[k]), 3) for k in keep if k in d.features},
    }


def offline_work_order(d: Diagnosis, asset: str = "Motor-pump set") -> str:
    priority = BEARING_PRIORITY.get(d.label, PRIORITY[d.iso_zone]) if d.label != "healthy" else PRIORITY[d.iso_zone]
    lines = [
        f"WORK ORDER - {asset}",
        f"Finding:   {d.label.replace('_', ' ')} (confidence {d.confidence})",
        f"Priority:  {priority}",
        f"Severity:  ISO 10816-3 zone {d.iso_zone}, {d.v_rms_mm_s:.2f} mm/s RMS at {d.rpm:.0f} rpm",
        "Evidence:",
        *[f"  - {e}" for e in d.evidence],
    ]
    if d.ml:
        lines.append(f"  - ML classifier agrees: {d.ml['label']} ({d.ml['probability']:.0%})"
                     if d.ml["label"] == d.label else
                     f"  - ML classifier disagrees: {d.ml['label']} ({d.ml['probability']:.0%}) - confirm before acting")
    lines += [
        "Action:",
        f"  1. Lock out / tag out the drive before any hands-on inspection.",
        f"  2. {d.recommendation}",
        "  3. Re-measure at the same point and speed after the work and attach the new report.",
    ]
    return "\n".join(lines)


def llm_work_order(d: Diagnosis, client=None, asset: str = "Motor-pump set") -> str | None:
    """Ask Claude for a work order. Returns None when no key is set or the call fails."""
    if client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            import anthropic
        except ImportError:
            return None
        client = anthropic.Anthropic()

    prompt = (
        f"Asset: {asset}\n"
        "Vibration diagnosis (JSON):\n"
        f"{json.dumps(_payload(d), indent=2)}\n\n"
        "Write the work order."
    )
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=8000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # network, auth, rate limit: degrade to the offline template
        log.warning("Claude request failed (%s); using offline work order", type(exc).__name__)
        return None
    if getattr(response, "stop_reason", None) == "refusal":
        return None
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()
    return text or None


def work_order(d: Diagnosis, use_llm: bool = True, client=None, asset: str = "Motor-pump set") -> tuple[str, str]:
    """Return (text, source) where source is 'claude' or 'offline'."""
    if use_llm:
        text = llm_work_order(d, client=client, asset=asset)
        if text:
            return text, "claude"
    return offline_work_order(d, asset=asset), "offline"
