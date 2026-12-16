"""Multi-scale stage navigation, coordinate mapping, Jacobian check, and spatial NMS."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np

from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta


@dataclass
class VisitedTile:
    stage_x: float
    stage_y: float
    hfw: float
    mag: float
    sharpness: float = 0.0
    anomaly_score: float = 0.0


@dataclass
class StageCandidate:
    stage_x: float
    stage_y: float
    score: float
    label: str = "candidate"
    meta: dict[str, Any] = field(default_factory=dict)


class StageMap:
    """Deterministic spatial memory tracking visited tiles in stage coordinates [m]."""

    def __init__(self) -> None:
        self.tiles: list[VisitedTile] = []

    def record(
        self,
        ro: dict[str, Any],
        sharpness: float = 0.0,
        anomaly_score: float = 0.0,
    ) -> VisitedTile:
        st = ro.get("stage", {})
        tile = VisitedTile(
            stage_x=float(st.get("x", 0.0)),
            stage_y=float(st.get("y", 0.0)),
            hfw=float(ro.get("hfw", 1e-4)),
            mag=float(ro.get("mag", 300.0)),
            sharpness=float(sharpness),
            anomaly_score=float(anomaly_score),
        )
        self.tiles.append(tile)
        return tile

    def was_visited(self, x: float, y: float, min_dist_m: float) -> bool:
        for t in self.tiles:
            if math.hypot(t.stage_x - x, t.stage_y - y) < min_dist_m:
                return True
        return False


def center_pixel(
    env: SEMEnvWrapper,
    u: float,
    v: float,
    ro: dict[str, Any] | None = None,
    **extra_controls: Any,
) -> tuple[float, float]:
    """Slew stage so pixel (u, v) moves to frame center (512, 384), batching extra controls."""
    ro = ro or env.readouts()
    res = env.move_stage_by_pixel(u, v, ro=ro, **extra_controls)
    applied = res.get("applied", {}) if isinstance(res, dict) else {}
    return (
        float(applied.get("stageX", env._last_controls.get("stageX", 0.0))),
        float(applied.get("stageY", env._last_controls.get("stageY", 0.0))),
    )


def verify_stage_jacobian(env: SEMEnvWrapper) -> np.ndarray:
    """Empirically measure the 2x2 pixel-to-stage Jacobian via cv2.phaseCorrelate."""
    img0, ro0 = env.acquire_fast(res="256x192", dwell=3e-7)
    st0 = ro0.get("stage", {})
    x0, y0 = float(st0.get("x", 0.0)), float(st0.get("y", 0.0))
    hfw = float(ro0.get("hfw", 2e-4))
    dx = 0.12 * hfw
    dy = 0.12 * hfw

    env.set(stageX=x0 + dx)
    img_x, _ = env.acquire_fast(res="256x192", dwell=3e-7)
    env.set(stageX=x0, stageY=y0 + dy)
    img_y, _ = env.acquire_fast(res="256x192", dwell=3e-7)
    env.set(stageX=x0, stageY=y0)

    f0 = img0.astype(np.float32)
    shift_x, _ = cv2.phaseCorrelate(f0, img_x.astype(np.float32))
    shift_y, _ = cv2.phaseCorrelate(f0, img_y.astype(np.float32))

    # shift is (du, dv) in pixels produced by (+dx, 0) and (0, +dy)
    J_stage_to_px = np.array(
        [
            [shift_x[0] / dx, shift_y[0] / dy],
            [shift_x[1] / dx, shift_y[1] / dy],
        ],
        dtype=np.float64,
    )
    det = float(np.linalg.det(J_stage_to_px))
    if abs(det) < 1e-6:
        pixel_m = float(ro0.get("pixel", 1e-7))
        return np.array([[-pixel_m, 0.0], [0.0, -pixel_m]], dtype=np.float64)
    return -np.linalg.inv(J_stage_to_px)


def serpentine_tiles(
    bounds_m: tuple[float, float, float, float],
    hfw: float,
    overlap: float = 0.15,
) -> list[tuple[float, float]]:
    """Generate a boustrophedon (serpentine) grid of stage coordinates [m]."""
    xmin, xmax, ymin, ymax = bounds_m
    step_x = max(hfw * (1.0 - overlap), 1e-6)
    step_y = max(hfw * 0.75 * (1.0 - overlap), 1e-6)
    xs = np.arange(xmin, xmax + 0.5 * step_x, step_x)
    ys = np.arange(ymin, ymax + 0.5 * step_y, step_y)
    coords: list[tuple[float, float]] = []
    for row_idx, y in enumerate(ys):
        row_xs = xs if row_idx % 2 == 0 else xs[::-1]
        for x in row_xs:
            coords.append((float(x), float(y)))
    return coords


def spiral_tiles(
    center_m: tuple[float, float],
    hfw: float,
    rings: int = 2,
    overlap: float = 0.15,
) -> list[tuple[float, float]]:
    """Generate an expanding square spiral around center_m [m]."""
    cx, cy = center_m
    step_x = hfw * (1.0 - overlap)
    step_y = hfw * 0.75 * (1.0 - overlap)
    coords: list[tuple[float, float]] = [(cx, cy)]
    for r in range(1, rings + 1):
        for ix in range(-r, r + 1):
            coords.append((cx + ix * step_x, cy - r * step_y))
        for iy in range(-r + 1, r + 1):
            coords.append((cx + r * step_x, cy + iy * step_y))
        for ix in range(r - 1, -r - 1, -1):
            coords.append((cx + ix * step_x, cy + r * step_y))
        for iy in range(r - 1, -r, -1):
            coords.append((cx - r * step_x, cy + iy * step_y))
    return coords


def nms_stage_candidates(
    candidates: list[StageCandidate],
    min_dist_m: float,
) -> list[StageCandidate]:
    """Greedy spatial Non-Maximum Suppression in global stage coordinates [m]."""
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    kept: list[StageCandidate] = []
    for cand in ordered:
        if all(math.hypot(cand.stage_x - k.stage_x, cand.stage_y - k.stage_y) >= min_dist_m for k in kept):
            kept.append(cand)
    return kept


def pixel_delta_to_stage_m(
    u: float,
    v: float,
    ro: dict[str, Any],
    srot: float = 0.0,
) -> tuple[float, float]:
    """Convenience wrapper converting image pixel (u, v) to stage target (X, Y)."""
    st = ro.get("stage", {})
    tilt = float(st.get("tilt", 0.0))
    dx, dy = pixel_to_stage_delta(u - 512.0, v - 384.0, float(ro["pixel"]), srot=srot, tilt=tilt)
    return float(st.get("x", 0.0)) + dx, float(st.get("y", 0.0)) + dy
