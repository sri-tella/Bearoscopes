"""Base VLM interface, image grid overlays, and JSON extraction helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import io
import json
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from sem_agent.task_spec import TaskSpec, parse_task_deterministic


class ROIBox(BaseModel):
    """Normalized [0, 1] bounding box + center pixel in 1024x768 coordinates."""

    found: bool = True
    u_px: float = 512.0
    v_px: float = 384.0
    x0_px: float = 0.0
    y0_px: float = 0.0
    x1_px: float = 1024.0
    y1_px: float = 768.0
    confidence: float = 0.5
    reason: str = ""


class Verification(BaseModel):
    """VLM sanity check on a proposed metrology/defect result."""

    approved: bool = True
    confidence: float = 0.8
    issue: str = ""
    shift_px: list[float] | None = None
    suggested_u_px: float | None = None
    suggested_v_px: float | None = None


def build_verify_prompt(spec: TaskSpec, proposal: dict[str, Any]) -> str:
    """Strict visual-QC prompt tailored to metrology measurement vs defect localization."""
    if spec.answer_type == "measure":
        return (
            "You are a strict SEM metrology quality-control verifier inspecting an annotated micrograph overlay.\n"
            f"Specimen: {spec.specimen}. Task: {spec.task_kind.value} ({spec.target_hint}).\n"
            f"Proposed measurement: {proposal}.\n"
            "Inspect the visual overlay (caliper lines, edge markers, pitch ticks, or feature contours) and verify:\n"
            "1. The annotated overlay aligns cleanly with the requested target structure rather than background noise or a wrong layer.\n"
            "2. The proposed numerical value (in meters or dimensionless ratio) is physically plausible for this micrograph.\n"
            "Set approved=true if the overlay correctly locks onto the target feature, or approved=false with an explanation and optional pixel shift.\n"
            'Respond ONLY with JSON: {"approved": bool, "confidence": float, '
            '"issue": "short string or empty", "shift_px": [dx_px, dy_px]}.'
        )
    return (
        "You are a strict quality-control verifier inspecting an SEM micrograph overlay.\n"
        f"Task: {spec.task_kind.value} ({spec.target_hint}). Proposed: {proposal}.\n"
        "First check whether the requested defect is ACTUALLY visible under the green box / red crosshair. "
        "Normal semiconductor structures (straight pad edges/corners, MEMS comb fingers, regular metal tracks, "
        "uniform pillar arrays, or blank noisy substrate) are NOT defects and MUST be rejected with approved=false.\n"
        "Set approved=true ONLY if you clearly see the true requested defect accurately centered by the marker.\n"
        'Respond ONLY with JSON: {"approved": bool, "confidence": float, '
        '"issue": "short string or empty", "shift_px": [dx_px, dy_px]}.'
    )


def draw_grid_overlay(img_u8: np.ndarray, step: int = 128) -> np.ndarray:
    """Render coordinate grid and pixel labels onto an 8-bit grayscale frame -> RGB uint8."""
    if img_u8.ndim == 2:
        vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    else:
        vis = img_u8.copy()
    h, w = vis.shape[:2]
    for x in range(step, w, step):
        cv2.line(vis, (x, 0), (x, h), (0, 180, 180), 1)
        cv2.putText(vis, str(x), (x + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 230), 1)
    for y in range(step, h, step):
        cv2.line(vis, (0, y), (w, y), (0, 180, 180), 1)
        cv2.putText(vis, str(y), (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 230), 1)
    return vis


def encode_png_b64(img_u8: np.ndarray, max_size: int = 512) -> tuple[str, float]:
    """Encode uint8 grayscale or RGB array as base64 PNG resized to max_size, returning (b64, scale)."""
    h, w = img_u8.shape[:2]
    scale = 1.0
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img_resized = cv2.resize(img_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_resized = img_u8
    pil_img = Image.fromarray(img_resized)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), scale


def extract_json_block(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model text output."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence:
        return json.loads(fence.group(1))
    brace = re.search(r"\{.*\}", text, flags=re.S)
    if brace:
        return json.loads(brace.group(0))
    raise ValueError(f"No JSON object found in VLM response: {text[:200]}")


class VisionLLM(ABC):
    """Abstract VLM interface enforcing hard call-budget caps and telemetry."""

    def __init__(self, max_calls: int = 3) -> None:
        self.max_calls = int(max_calls)
        self.calls_used = 0
        self.total_latency_s = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.estimated_cost_usd = 0.0

    def can_call(self) -> bool:
        return self.calls_used < self.max_calls

    def parse_task(self, challenge_desc: dict[str, Any]) -> TaskSpec:
        """Use deterministic parser first; call LLM only if task_kind is generic."""
        spec = parse_task_deterministic(challenge_desc)
        return spec

    @abstractmethod
    def locate_roi(
        self,
        img_u8: np.ndarray,
        spec: TaskSpec,
        meta: dict[str, Any] | None = None,
    ) -> ROIBox:
        """Locate target region of interest in 1024x768 image coordinates."""

    @abstractmethod
    def verify_result(
        self,
        annotated_rgb: np.ndarray,
        spec: TaskSpec,
        proposal: dict[str, Any],
    ) -> Verification:
        """Verify an annotated metrology or defect detection overlay."""
