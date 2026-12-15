"""Local Apple Silicon open-source VLM backend via mlx-vlm."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
import numpy as np

from sem_agent.llm.base import (
    ROIBox,
    Verification,
    VisionLLM,
    draw_grid_overlay,
    extract_json_block,
)
from sem_agent.llm.rule_backend import RuleVisionLLM
from sem_agent.task_spec import TaskSpec

_MLX_CACHE: dict[str, tuple[Any, Any]] = {}


def _get_mlx_model(model_name: str) -> tuple[Any, Any]:
    """Lazily load and cache (model, processor) once per process."""
    if model_name not in _MLX_CACHE:
        import mlx_vlm

        model, processor = mlx_vlm.load(model_name)
        _MLX_CACHE[model_name] = (model, processor)
    return _MLX_CACHE[model_name]


class MLXVisionLLM(VisionLLM):
    """Local open-source Vision-Language Model running on Apple Silicon MLX."""

    def __init__(
        self,
        model_name: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
        max_calls: int = 3,
    ) -> None:
        super().__init__(max_calls=max_calls)
        self.model_name = model_name
        self._fallback = RuleVisionLLM(max_calls=max_calls)

    def _run_vlm(self, img_rgb_or_gray: np.ndarray, prompt: str, max_tokens: int = 256) -> str:
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        model, processor = _get_mlx_model(self.model_name)
        if img_rgb_or_gray.ndim == 2:
            img_bgr = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2BGR)

        h, w = img_bgr.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / float(max(h, w))
            img_bgr = cv2.resize(
                img_bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        try:
            cv2.imwrite(tmp_path, img_bgr)
            formatted_prompt = apply_chat_template(
                processor, model.config, prompt, num_images=1
            )
            t0 = time.monotonic()
            res = mlx_vlm.generate(
                model,
                processor,
                formatted_prompt,
                image=[tmp_path],
                max_tokens=max_tokens,
                temperature=0.0,
                verbose=False,
            )
            self.total_latency_s += time.monotonic() - t0
            self.calls_used += 1
            self.input_tokens += int(getattr(res, "prompt_tokens", 0) or 0)
            self.output_tokens += int(getattr(res, "generation_tokens", 0) or 0)
            return str(getattr(res, "text", res))
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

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
        prompt = (
            "You are inspecting a 1024x768 SEM micrograph with cyan pixel grid labels.\n"
            f"Specimen: {spec.specimen}. Target: {spec.target_hint}.\n"
            "Locate the target region in full 1024x768 pixel coordinates.\n"
            'Respond ONLY with JSON: {"found": true, "u_px": float, "v_px": float, '
            '"x0_px": float, "y0_px": float, "x1_px": float, "y1_px": float, '
            '"confidence": float, "reason": "short string"}.'
        )
        try:
            text = self._run_vlm(grid, prompt, max_tokens=220)
            data = extract_json_block(text)
            box = ROIBox(**data)
            box.u_px = float(np.clip(box.u_px, 0.0, float(w)))
            box.v_px = float(np.clip(box.v_px, 0.0, float(h)))
            return box
        except Exception as exc:
            fb = self._fallback.locate_roi(img_u8, spec, meta)
            fb.reason = f"mlx_fallback:{type(exc).__name__}"
            return fb

    def verify_result(
        self,
        annotated_rgb: np.ndarray,
        spec: TaskSpec,
        proposal: dict[str, Any],
    ) -> Verification:
        if not self.can_call():
            return self._fallback.verify_result(annotated_rgb, spec, proposal)
        prompt = (
            "You are verifying an automated SEM metrology/defect measurement overlay.\n"
            f"Task: {spec.task_kind.value} ({spec.target_hint}).\n"
            f"Proposed output: {proposal}.\n"
            "Check if the highlighted edges/markers align with the requested feature.\n"
            'Respond ONLY with JSON: {"approved": bool, "confidence": float, '
            '"issue": "short string or empty", "suggested_u_px": null, "suggested_v_px": null}.'
        )
        try:
            text = self._run_vlm(annotated_rgb, prompt, max_tokens=180)
            data = extract_json_block(text)
            return Verification(**data)
        except Exception as exc:
            fb = self._fallback.verify_result(annotated_rgb, spec, proposal)
            fb.issue = f"mlx_verify_fallback:{type(exc).__name__}"
            return fb
