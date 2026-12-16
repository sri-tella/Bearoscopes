"""MiniMax Coding Plan VLM backend (/v1/coding_plan/vlm — non-PAYG)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import numpy as np

from sem_agent.llm.base import (
    ROIBox,
    Verification,
    VisionLLM,
    build_verify_prompt,
    draw_grid_overlay,
    encode_png_b64,
    extract_json_block,
)
from sem_agent.llm.rule_backend import RuleVisionLLM
from sem_agent.task_spec import TaskSpec


class MiniMaxCodingPlanVisionLLM(VisionLLM):
    """Calls MiniMax Coding Plan VLM endpoint (`/v1/coding_plan/vlm`) via Bearer API key."""

    def __init__(
        self,
        api_key: str,
        vlm_url: str = "https://api.minimax.io/v1/coding_plan/vlm",
        max_calls: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(max_calls=max_calls)
        self.api_key = api_key
        self.vlm_url = vlm_url
        self.timeout_s = timeout_s
        self._fallback = RuleVisionLLM(max_calls=max_calls)

    def _call_vlm(self, img_u8: np.ndarray, prompt: str, max_size: int = 768) -> str:
        if not self.api_key:
            raise RuntimeError("MINIMAX_API_KEY not set")
        b64, _ = encode_png_b64(img_u8, max_size=max_size)
        payload = {
            "prompt": prompt,
            "image_url": f"data:image/png;base64,{b64}",
        }
        t0 = time.monotonic()
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                self.vlm_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
        self.total_latency_s += time.monotonic() - t0
        self.calls_used += 1
        base_resp = body.get("base_resp") or {}
        if int(base_resp.get("status_code", 0) or 0) != 0:
            raise RuntimeError(f"MiniMax Coding Plan error: {base_resp}")
        return str(body.get("content", ""))

    def locate_roi(
        self,
        img_u8: np.ndarray,
        spec: TaskSpec,
        meta: dict[str, Any] | None = None,
    ) -> ROIBox:
        if not self.can_call():
            return self._fallback.locate_roi(img_u8, spec, meta)
        grid = draw_grid_overlay(img_u8)
        h, w = img_u8.shape[:2]
        note = f" Grid context: {meta['note']}." if isinstance(meta, dict) and meta.get("note") else ""
        prompt = (
            f"You are inspecting a {w}x{h} SEM micrograph with cyan pixel grid labels.{note}\n"
            f"Specimen: {spec.specimen}. Target: {spec.target_hint}.\n"
            f"Locate the target region in full {w}x{h} pixel coordinates.\n"
            'Respond ONLY with JSON: {"found": true, "u_px": float, "v_px": float, '
            '"x0_px": float, "y0_px": float, "x1_px": float, "y1_px": float, '
            '"confidence": float, "reason": "short string"}.'
        )
        try:
            text = self._call_vlm(grid, prompt, max_size=max(w, h, 1024))
            data = extract_json_block(text)
            box = ROIBox(**data)
            box.u_px = float(np.clip(box.u_px, 0.0, float(w)))
            box.v_px = float(np.clip(box.v_px, 0.0, float(h)))
            return box
        except Exception as exc:
            fb = self._fallback.locate_roi(img_u8, spec, meta)
            fb.reason = f"minimax_fallback:{type(exc).__name__}"
            return fb

    def verify_result(
        self,
        annotated_rgb: np.ndarray,
        spec: TaskSpec,
        proposal: dict[str, Any],
    ) -> Verification:
        if not self.can_call():
            return self._fallback.verify_result(annotated_rgb, spec, proposal)
        prompt = build_verify_prompt(spec, proposal)
        try:
            text = self._call_vlm(annotated_rgb, prompt, max_size=768)
            data = extract_json_block(text)
            return Verification(**data)
        except Exception as exc:
            fb = self._fallback.verify_result(annotated_rgb, spec, proposal)
            fb.issue = f"minimax_verify_fallback:{type(exc).__name__}"
            return fb
