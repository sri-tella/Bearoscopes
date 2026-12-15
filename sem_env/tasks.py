"""Task specifications and randomized hard configurations for all 9 SEM Defect Hunt tasks."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from .randomizer import sample_dust, sample_hidden_overrides, sample_specimen_opts, sample_start_settings

LOCKED_BASE: tuple[str, ...] = (
    "autoBrightness",
    "autoCB",
    "autoContrast",
    "autoFocus",
    "autoLens",
    "autoSource",
    "autoStig",
    "autoStigCentre",
    "clearHistory",
    "load",
    "misalign",
    "seed",
    "specimen",
    "unload",
)

SEEDED_SPECIMENS: tuple[str, ...] = ("soimems", "photonic", "asic", "metalens")


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    brief: str
    specimens: tuple[str, ...]
    specimen_label: str
    answer: str  # "locate" | "measure"
    tolerance: float
    tolerance_unit: str  # "m" | "relative"
    flaw: str
    anchor: str | None
    truth_key: str | None
    size_key: str | None
    default_size_um: float
    locked: tuple[str, ...] = LOCKED_BASE
    time_budget: float = 600.0
    action_budget: int = 150
    attempts: int = 1
    base_score: float = 1000.0
    t_ref: float = 900.0
    alarm_penalty: float = 50.0
    attempt_penalty: float = 100.0

    def to_challenge_entry(self, status: str = "available", session_id: str | None = None) -> dict[str, Any]:
        fields = (
            [
                {"name": "x", "unit": "m", "description": "stage X that centres the target"},
                {"name": "y", "unit": "m", "description": "stage Y that centres the target"},
            ]
            if self.answer == "locate"
            else [{"name": "value", "unit": "SI", "description": "the measured quantity, see the brief"}]
        )
        accepted_when = (
            "the position is within the tolerance of the target, and at submission the target is in the field of view, at least 15 px across and sharp"
            if self.answer == "locate"
            else "the relative error of the value is within the tolerance"
        )
        return {
            "id": self.id,
            "title": self.title,
            "brief": self.brief,
            "specimen": self.specimen_label,
            "budget": {
                "time": self.time_budget,
                "dose": None,
                "actions": self.action_budget,
                "attempts": self.attempts,
            },
            "answer": self.answer,
            "clock": {"mode": "simulated", "scale": 1.0},
            "status": status,
            "attempts_left": self.attempts,
            "score": None,
            "session": session_id,
            "timing": "wall",
            "playtest": False,
            "restart": True,
            "answer_format": {
                "type": self.answer,
                "fields": fields,
                "tolerance": self.tolerance,
                "tolerance_unit": self.tolerance_unit,
                "accepted_when": accepted_when,
            },
            "scoring": {
                "formula": "base * q * exp(-t / t_ref) * exp(-charge / dose_ref) - alarm_penalty * alarms - attempt_penalty * (attempt - 1)",
                "notes": "never below 0; q in [0.5, 1] is the answer quality (1 = exact, 0.5 = at the tolerance)",
                "custom": False,
                "base": self.base_score,
                "t_ref": self.t_ref,
                "dose_ref": None,
                "alarm_penalty": self.alarm_penalty,
                "attempt_penalty": self.attempt_penalty,
            },
            "locked": list(self.locked),
        }


TASKS: dict[str, TaskSpec] = {
    "hunt-particle-find": TaskSpec(
        id="hunt-particle-find",
        title="SEM Defect Hunt · Loose particle",
        brief=(
            "Find the centre of the large loose particle on the sample. Report stage X and Y in metres, within 2 µm of the centre. "
            "Keep the target in view, magnified and sharp. The stage starts off centre, tilted and rotated. The column is misaligned "
            "and the image is out of focus. Watch for dust and other defects. Automatic corrections are off."
        ),
        specimens=SEEDED_SPECIMENS,
        specimen_label="varies",
        answer="locate",
        tolerance=2e-6,
        tolerance_unit="m",
        flaw="particle",
        anchor="particle",
        truth_key=None,
        size_key="particle_d",
        default_size_um=7.0,
    ),
    "hunt-particle-size": TaskSpec(
        id="hunt-particle-size",
        title="SEM Defect Hunt · Particle diameter",
        brief=(
            "Measure the diameter of the large loose particle in metres. Maximum relative error is 4%. "
            "The stage starts off centre, tilted and rotated. The column is misaligned and the image is out of focus. "
            "Watch for dust and other defects. Automatic corrections are off."
        ),
        specimens=SEEDED_SPECIMENS,
        specimen_label="varies",
        answer="measure",
        tolerance=0.04,
        tolerance_unit="relative",
        flaw="particle",
        anchor="particle",
        truth_key="particle_d",
        size_key="particle_d",
        default_size_um=7.0,
    ),
    "hunt-pad-crack": TaskSpec(
        id="hunt-pad-crack",
        title="SEM Defect Hunt · Cracked pad",
        brief=(
            "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor. Report stage X and Y in metres, within 1.5 µm of the centre. "
            "Keep the target in view, magnified and sharp. The stage starts off centre, tilted and rotated. The column is misaligned and the image is out of focus."
        ),
        specimens=("soimems",),
        specimen_label="soimems",
        answer="locate",
        tolerance=1.5e-6,
        tolerance_unit="m",
        flaw="pad_crack",
        anchor="pad_crack",
        truth_key=None,
        size_key="crack_w",
        default_size_um=1.0,
    ),
    "hunt-track-crack": TaskSpec(
        id="hunt-track-crack",
        title="SEM Defect Hunt · Open track",
        brief=(
            "Find the centre of a complete break in a wire on the fourth metal layer (M4). Look in the stepped window on the chip. "
            "A surface scratch does not count. Report stage X and Y in metres, within 0.6 µm of the centre. Keep the target in view, magnified and sharp."
        ),
        specimens=("asic",),
        specimen_label="asic",
        answer="locate",
        tolerance=6e-7,
        tolerance_unit="m",
        flaw="track_crack",
        anchor="track_crack",
        truth_key=None,
        size_key="crack_w",
        default_size_um=0.45,
    ),
    "hunt-track-short": TaskSpec(
        id="hunt-track-short",
        title="SEM Defect Hunt · Short circuit",
        brief=(
            "Find the centre of a metal particle that connects two neighbouring wires on the third metal layer (M3). "
            "Look in the stepped window on the chip. Report stage X and Y in metres, within 0.6 µm of the centre. Keep the target in view, magnified and sharp."
        ),
        specimens=("asic",),
        specimen_label="asic",
        answer="locate",
        tolerance=6e-7,
        tolerance_unit="m",
        flaw="track_short",
        anchor="track_short",
        truth_key=None,
        size_key="short_d",
        default_size_um=1.6,
    ),
    "hunt-patch-etched": TaskSpec(
        id="hunt-patch-etched",
        title="SEM Defect Hunt · Missing pillars",
        brief=(
            "Find the centre of a square on the metalens where both the film and the pillars are missing. Report stage X and Y in metres, within 3 µm of the centre. "
            "Keep the target in view, magnified and sharp."
        ),
        specimens=("metalens",),
        specimen_label="metalens",
        answer="locate",
        tolerance=3e-6,
        tolerance_unit="m",
        flaw="patch_etched",
        anchor="patch_etched",
        truth_key=None,
        size_key="patch_size",
        default_size_um=35.0,
    ),
    "hunt-patch-unetched": TaskSpec(
        id="hunt-patch-unetched",
        title="SEM Defect Hunt · Unetched film",
        brief=(
            "Measure the side length of the unetched square on the metalens in metres. Look for a flat film with no pillars. "
            "Maximum relative error is 3%."
        ),
        specimens=("metalens",),
        specimen_label="metalens",
        answer="measure",
        tolerance=0.03,
        tolerance_unit="relative",
        flaw="patch_unetched",
        anchor="patch_unetched",
        truth_key="patch_size",
        size_key="patch_size",
        default_size_um=35.0,
    ),
    "hunt-gap-particle": TaskSpec(
        id="hunt-gap-particle",
        title="SEM Defect Hunt · Electrode gap",
        brief=(
            "Find the centre of a particle smaller than 1 µm in a gap between the fingers of the MEMS sensor. "
            "Report stage X and Y in metres, within 0.45 µm of the centre. Keep the target in view, magnified and sharp."
        ),
        specimens=("soimems",),
        specimen_label="soimems",
        answer="locate",
        tolerance=4.5e-7,
        tolerance_unit="m",
        flaw="gap_particle",
        anchor="gap_particle",
        truth_key=None,
        size_key="gap_particle_d",
        default_size_um=0.5,
    ),
    "hunt-cone-angle": TaskSpec(
        id="hunt-cone-angle",
        title="SEM Defect Hunt · Pillar taper",
        brief=(
            "Measure the angle between the pillar sidewall and the vertical in radians. Use the test area beside the metalens. "
            "The pillars are 0.6 µm tall. Maximum relative error is 10%."
        ),
        specimens=("metalens",),
        specimen_label="metalens",
        answer="measure",
        tolerance=0.10,
        tolerance_unit="relative",
        flaw="cone",
        anchor="test_lattice",
        truth_key="cone_angle",
        size_key=None,
        default_size_um=1.0,
        locked=LOCKED_BASE + ("coat",),
    ),
}


def get_task(task_id: str) -> TaskSpec:
    """Lookup by ``hunt-*`` or ``try-hunt-*`` id."""
    norm = task_id[4:] if task_id.startswith("try-hunt-") else task_id
    if norm not in TASKS:
        raise KeyError(f"Unknown task id: {task_id!r}. Available: {list(TASKS)}")
    return TASKS[norm]


def sample_task_config(
    task_id: str,
    rng: random.Random | None = None,
    difficulty: str = "hard",
    seed32: int | None = None,
    specimen: str | None = None,
    dust: float | None = None,
) -> tuple[TaskSpec, dict[str, Any]]:
    """Build a ``window.semApi.configure(...)`` payload for ``task_id``."""
    rng = rng or random.Random()
    spec = get_task(task_id)
    chosen_specimen = specimen or rng.choice(spec.specimens)
    chosen_seed = int(seed32) if seed32 is not None else rng.randint(1, 2_000_000_000)
    chosen_dust = float(dust) if dust is not None else sample_dust(rng, difficulty)

    start_controls = sample_start_settings(rng, difficulty=difficulty)
    opts = sample_specimen_opts(chosen_specimen, rng, difficulty=difficulty)
    hidden = sample_hidden_overrides(rng, difficulty=difficulty)

    defects = []
    if spec.anchor is not None:
        defects.append(
            {
                "id": spec.id,
                "anchor": spec.anchor,
                "at": [0.0, 0.0, 0.0],
                "size": spec.default_size_um,
                "skip": [],
                "prims": [],
            }
        )

    cfg: dict[str, Any] = {
        "specimen": chosen_specimen,
        "seed32": chosen_seed,
        "flaws": [spec.flaw],
        "dust": chosen_dust,
        "opts": opts,
        "defects": defects,
        "hidden": hidden,
        "start": {"controls": start_controls, "vacuum": "vac", "beam": True, "sample": True},
        "lock": list(spec.locked),
    }
    return spec, cfg
