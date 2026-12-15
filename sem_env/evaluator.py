"""Server-identical grading logic for locate and measure SEM defect tasks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .tasks import TaskSpec


@dataclass
class EvalOutcome:
    correct: bool
    reason: str
    score: float
    q: float
    error: float
    in_view: bool
    big: bool
    sharp: bool


def defect_target_stage(metrics: dict[str, Any]) -> tuple[float, float] | None:
    """Return the stage ``(x, y)`` [m] that centres the anchored defect at ``tilt=0, bs=0``."""
    defects = metrics.get("defects") or []
    if not defects:
        return None
    at = defects[0].get("at")
    if not at or len(at) < 3:
        return None
    return -float(at[0]) * 1e-6, -float(at[2]) * 1e-6


def evaluate_answer(
    spec: TaskSpec,
    answer: dict[str, Any],
    metrics: dict[str, Any],
    readouts: dict[str, Any],
    time_used: float,
    attempt: int = 1,
) -> EvalOutcome:
    """Grade a submission against ground-truth ``semApi.metrics()`` and ``readouts()``."""
    alarms = int(metrics.get("alarms", 0))
    truth = metrics.get("truth") or {}

    if spec.answer == "locate":
        if "x" not in answer or "y" not in answer:
            return EvalOutcome(False, "locate answer requires x and y", 0.0, 0.0, float("inf"), False, False, False)
        x, y = float(answer["x"]), float(answer["y"])
        if not (math.isfinite(x) and math.isfinite(y)):
            return EvalOutcome(False, "non-finite coordinates", 0.0, 0.0, float("inf"), False, False, False)

        target = defect_target_stage(metrics)
        if target is None:
            raise RuntimeError(f"Task {spec.id} missing defect anchor in metrics")
        tx, ty = target
        err = math.hypot(x - tx, y - ty)

        defects = metrics.get("defects") or [{}]
        d0 = defects[0]
        in_view = bool(d0.get("inView", False))
        sharp = bool(d0.get("sharp", False))

        # Check sizePx >= 15 using the exact generated feature size when available
        size_um = float(truth[spec.size_key]) * 1e6 if (spec.size_key and spec.size_key in truth) else spec.default_size_um
        pixel_um = float(readouts.get("pixel", 1.0)) * 1e6
        size_px = size_um / max(pixel_um, 1e-9)
        big = bool(size_px >= 15.0)

        if err > spec.tolerance:
            return EvalOutcome(False, "not at the target", 0.0, 0.0, err, in_view, big, sharp)
        if not in_view:
            return EvalOutcome(False, "target not in view", 0.0, 0.0, err, in_view, big, sharp)
        if not big:
            return EvalOutcome(False, "target too small (< 15 px)", 0.0, 0.0, err, in_view, big, sharp)
        if not sharp:
            return EvalOutcome(False, "target not sharp", 0.0, 0.0, err, in_view, big, sharp)

        q = 1.0 - 0.5 * (err / spec.tolerance)
        raw_score = spec.base_score * q * math.exp(-time_used / spec.t_ref) - spec.alarm_penalty * alarms - spec.attempt_penalty * (attempt - 1)
        return EvalOutcome(True, "correct", round(max(0.0, raw_score), 2), q, err, in_view, big, sharp)

    # measure
    if "value" not in answer:
        return EvalOutcome(False, "measure answer requires value", 0.0, 0.0, float("inf"), True, True, True)
    val = float(answer["value"])
    if not math.isfinite(val) or val <= 0.0:
        return EvalOutcome(False, "value out of tolerance", 0.0, 0.0, float("inf"), True, True, True)
    if spec.truth_key is None or spec.truth_key not in truth:
        raise RuntimeError(f"Task {spec.id} truth key {spec.truth_key!r} missing from metrics.truth")

    gt = float(truth[spec.truth_key])
    rel_err = abs(val - gt) / max(abs(gt), 1e-18)
    if rel_err > spec.tolerance:
        return EvalOutcome(False, "value out of tolerance", 0.0, 0.0, rel_err, True, True, True)

    q = 1.0 - 0.5 * (rel_err / spec.tolerance)
    raw_score = spec.base_score * q * math.exp(-time_used / spec.t_ref) - spec.alarm_penalty * alarms - spec.attempt_penalty * (attempt - 1)
    return EvalOutcome(True, "correct", round(max(0.0, raw_score), 2), q, rel_err, True, True, True)
