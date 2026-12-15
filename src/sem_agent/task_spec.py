"""Structured task schema and deterministic + VLM-fallback task parser."""

from __future__ import annotations

from enum import Enum
import re
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskKind(str, Enum):
    # Challenge 3.3: Universal SEM Metrology (16 tasks)
    MEMS_ELECTRODE_WIDTH = "mems_electrode_width"
    MEMS_ELECTRODE_PITCH = "mems_electrode_pitch"
    MEMS_ELECTRODE_GAP = "mems_electrode_gap"
    MEMS_ELECTRODE_HEIGHT = "mems_electrode_height"
    PIC_GRATING_PITCH = "pic_grating_pitch"
    PIC_GRATING_DUTY = "pic_grating_duty"
    PIC_SPIRAL_PITCH = "pic_spiral_pitch"
    PIC_CLADDING_RATIO = "pic_cladding_ratio"
    ASIC_BOND_PAD = "asic_bond_pad"
    ASIC_M1_WIDTH = "asic_m1_width"
    ASIC_M2_WIDTH = "asic_m2_width"
    ASIC_M3_WIDTH = "asic_m3_width"
    ASIC_M4_WIDTH = "asic_m4_width"
    LENS_DIAMETER = "lens_diameter"
    LENS_LATTICE_PERIOD = "lens_lattice_period"
    LENS_PILLAR_DIAMETER = "lens_pillar_diameter"
    # Challenge 3.2: SEM Defect Hunt
    DEFECT_PARTICLE = "defect_particle"
    DEFECT_CRACK = "defect_crack"
    DEFECT_BROKEN_CONNECTION = "defect_broken_connection"
    DEFECT_FABRICATION = "defect_fabrication"
    DEFECT_CONE_ANGLE = "defect_cone_angle"
    GENERIC_MEASURE = "generic_measure"
    GENERIC_LOCATE = "generic_locate"


class TaskSpec(BaseModel):
    """Immutable compiled specification of a challenge task."""

    challenge_id: str = ""
    track: Literal["metrology", "defect_hunt"] = "metrology"
    answer_type: Literal["measure", "locate", "align"] = "measure"
    specimen: Literal["soimems", "photonic", "asic", "metalens", "unknown"] = "unknown"
    task_kind: TaskKind = TaskKind.GENERIC_MEASURE
    requires_tilt: bool = False
    requires_bse_high_hv: bool = False
    preferred_tilt_rad: float = 0.0
    unit: Literal["m", "ratio", "xy_m", "rad"] = "m"
    tolerance: float = 0.03
    tolerance_unit: Literal["relative", "m"] = "relative"
    target_hint: str = ""
    raw_brief: str = ""


_SPECIMEN_MAP = {
    "soimems": "soimems",
    "mems": "soimems",
    "photonic": "photonic",
    "pic": "photonic",
    "asic": "asic",
    "metalens": "metalens",
    "lens": "metalens",
}


def _normalize_specimen(raw: str | None, text: str) -> Literal["soimems", "photonic", "asic", "metalens", "unknown"]:
    if raw:
        r = raw.lower().strip()
        if r in _SPECIMEN_MAP:
            return _SPECIMEN_MAP[r]  # type: ignore[return-value]
    low = text.lower()
    if "mems" in low or "comb" in low:
        return "soimems"
    if "photonic" in low or "grating" in low or "waveguide" in low or "cladding" in low:
        return "photonic"
    if "asic" in low or "passivation" in low or "bond pad" in low or re.search(r"\bm[1-4]\b", low):
        return "asic"
    if "metalens" in low or "pillar" in low or "lattice" in low:
        return "metalens"
    return "unknown"


def parse_task_deterministic(challenge_desc: dict[str, Any]) -> TaskSpec:
    """Deterministically compile a challenge dict into a TaskSpec (<1 ms, 0 LLM calls)."""
    cid = str(challenge_desc.get("id", "")).lower()
    title = str(challenge_desc.get("title", ""))
    brief = str(challenge_desc.get("brief", ""))
    combined = f"{cid} {title} {brief}".lower()

    answer_raw = str(
        challenge_desc.get("answer_format", {}).get("type")
        or challenge_desc.get("answer")
        or "measure"
    ).lower()
    answer_type: Literal["measure", "locate", "align"] = (
        answer_raw if answer_raw in ("measure", "locate", "align") else "measure"
    )

    af = challenge_desc.get("answer_format", {})
    tol = float(af.get("tolerance", 0.03) or 0.03)
    tol_unit_raw = str(af.get("tolerance_unit", "relative" if answer_type == "measure" else "m")).lower()
    tol_unit: Literal["relative", "m"] = "m" if tol_unit_raw == "m" else "relative"

    specimen = _normalize_specimen(challenge_desc.get("specimen"), combined)

    # Defaults
    track: Literal["metrology", "defect_hunt"] = "metrology"
    task_kind = TaskKind.GENERIC_MEASURE if answer_type == "measure" else TaskKind.GENERIC_LOCATE
    requires_tilt = False
    requires_bse_high_hv = False
    preferred_tilt_rad = 0.0
    unit: Literal["m", "ratio", "xy_m", "rad"] = "xy_m" if answer_type == "locate" else "m"
    target_hint = brief[:160]

    # Defect-hunt detection first if locate or explicit defect keywords (and not Challenge 3.3 um-*)
    is_defect = (not cid.startswith("um-")) and (
        "hunt" in cid
        or "defect" in combined
        or "particle" in combined
        or "crack" in combined
        or "broken" in combined
        or "unetched" in combined
        or "short" in combined
        or "contamination" in combined
        or answer_type == "locate"
    )

    # Specific Challenge 3.3 metrology patterns (skipped for Challenge 3.2 defect-hunt tasks)
    if not is_defect and ("um-mems-width" in cid or ("electrode" in combined and "width" in combined and "mems" in combined)):
        task_kind = TaskKind.MEMS_ELECTRODE_WIDTH
        target_hint = "width of one electrode finger on MEMS comb"
    elif not is_defect and ("um-mems-pitch" in cid or ("mems" in combined and "pitch" in combined) or "skip the fixed finger" in combined):
        task_kind = TaskKind.MEMS_ELECTRODE_PITCH
        target_hint = "centre-to-centre distance between adjacent moving MEMS fingers"
    elif not is_defect and ("um-mems-gap" in cid or ("mems" in combined and "gap" in combined) or "narrower of the two gaps" in combined):
        task_kind = TaskKind.MEMS_ELECTRODE_GAP
        target_hint = "narrower gap beside a moving MEMS electrode finger"
    elif not is_defect and ("um-tilt-height" in cid or ("height" in combined and "electrode" in combined) or "projection when tilting" in combined):
        task_kind = TaskKind.MEMS_ELECTRODE_HEIGHT
        requires_tilt = True
        preferred_tilt_rad = 0.52  # ~30 deg
        target_hint = "true height of MEMS electrode finger accounting for tilt projection"
    elif not is_defect and ("um-pic-grating-duty" in cid or ("duty" in combined and "grating" in combined)):
        task_kind = TaskKind.PIC_GRATING_DUTY
        unit = "ratio"
        target_hint = "ratio of raised unetched tooth width to grating pitch"
    elif not is_defect and ("um-pic-grating-pitch" in cid or ("grating" in combined and "pitch" in combined)):
        task_kind = TaskKind.PIC_GRATING_PITCH
        target_hint = "centre-to-centre pitch of adjacent teeth on photonic grating coupler"
    elif not is_defect and ("um-pic-spiral-pitch" in cid or ("spiral" in combined and ("spacing" in combined or "pitch" in combined or "buried" in combined))):
        task_kind = TaskKind.PIC_SPIRAL_PITCH
        requires_bse_high_hv = True
        target_hint = "centre-to-centre spacing of adjacent turns of buried spiral waveguide under metal heater"
    elif not is_defect and ("um-pic-cladding" in cid or ("cladding" in combined and "waveguide" in combined)):
        task_kind = TaskKind.PIC_CLADDING_RATIO
        requires_tilt = True
        preferred_tilt_rad = 0.82
        unit = "ratio"
        target_hint = "ratio of oxide wall height to silicon nitride waveguide block height from buried oxide"
    elif not is_defect and ("um-asic-pad" in cid or ("bond pad" in combined and ("size" in combined or "side length" in combined or "passivation" in combined))):
        task_kind = TaskKind.ASIC_BOND_PAD
        requires_bse_high_hv = True
        target_hint = "full side length of square aluminium bond pad including metal under passivation"
    elif not is_defect and ("um-asic-m1" in cid or re.search(r"\bm1\b", combined)):
        task_kind = TaskKind.ASIC_M1_WIDTH
        target_hint = "width of M1 track (1st band from left in stepped passivation window)"
    elif not is_defect and ("um-asic-m2" in cid or re.search(r"\bm2\b", combined)):
        task_kind = TaskKind.ASIC_M2_WIDTH
        target_hint = "width of M2 track (2nd band from left in stepped passivation window)"
    elif not is_defect and ("um-asic-m3" in cid or re.search(r"\bm3\b", combined)):
        task_kind = TaskKind.ASIC_M3_WIDTH
        target_hint = "width of M3 track (3rd band from left in stepped passivation window)"
    elif not is_defect and ("um-asic-m4" in cid or re.search(r"\bm4\b", combined)):
        task_kind = TaskKind.ASIC_M4_WIDTH
        target_hint = "width of M4 track (4th band from left in stepped passivation window)"
    elif not is_defect and ("um-lens-period" in cid or ("lattice" in combined and ("period" in combined or "row spacing" in combined))):
        task_kind = TaskKind.LENS_LATTICE_PERIOD
        target_hint = "row spacing along principal axis in uniform square test lattice beside metalens"
    elif not is_defect and ("um-lens-diameter" in cid or ("outside diameter" in combined and "metalens" in combined)):
        task_kind = TaskKind.LENS_DIAMETER
        target_hint = "outside diameter of circular metalens patterned with pillars"
    elif not is_defect and ("um-lens-pillar" in cid or ("pillar" in combined and "diameter" in combined)):
        task_kind = TaskKind.LENS_PILLAR_DIAMETER
        target_hint = "top diameter of single pillar in uniform test field beside metalens"
    elif is_defect:
        track = "defect_hunt"
        if "cone" in cid or "taper" in combined or "sidewall" in combined:
            task_kind = TaskKind.DEFECT_CONE_ANGLE
            unit = "rad"
            target_hint = "pillar sidewall taper angle from vertical in test lattice"
        elif "particle" in combined or "debris" in combined or "contaminant" in combined:
            task_kind = TaskKind.DEFECT_PARTICLE
            target_hint = "particle / debris defect"
        elif "track-crack" in cid or "broken" in combined or "open" in combined or "break in a wire" in combined:
            task_kind = TaskKind.DEFECT_BROKEN_CONNECTION
            target_hint = "broken electrical connection / severed trace"
        elif "crack" in combined or "fracture" in combined:
            task_kind = TaskKind.DEFECT_CRACK
            target_hint = "crack / fracture defect"
        elif "unetched" in combined or "patch" in combined or "short" in combined or "bridge" in combined or "missing" in combined or "fabrication" in combined:
            task_kind = TaskKind.DEFECT_FABRICATION
            target_hint = "fabrication defect / unetched patch / bridging"
        elif answer_type == "locate":
            task_kind = TaskKind.GENERIC_LOCATE
        else:
            task_kind = TaskKind.GENERIC_MEASURE

    if "dimensionless" in combined or "ratio" in combined:
        unit = "ratio"

    return TaskSpec(
        challenge_id=str(challenge_desc.get("id", "")),
        track=track,
        answer_type=answer_type,
        specimen=specimen,
        task_kind=task_kind,
        requires_tilt=requires_tilt,
        requires_bse_high_hv=requires_bse_high_hv,
        preferred_tilt_rad=preferred_tilt_rad,
        unit=unit,
        tolerance=tol,
        tolerance_unit=tol_unit,
        target_hint=target_hint,
        raw_brief=brief,
    )
