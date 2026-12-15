"""OpenAI-compatible Vision-LLM client (used for Kodiak 2x L40S vLLM server)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import numpy as np

from sem_agent.llm.base import (
    ROIBox,
    Verification,
    VisionLLM,
    draw_grid_overlay,
    encode_png_b64,
    extract_json_block,
)
from sem_agent.llm.rule_backend import RuleVisionLLM
from sem_agent.task_spec import TaskSpec


class OpenAICompatVisionLLM(VisionLLM):
    """Calls an OpenAI-compatible /v1/chat/completions vision endpoint (e.g., vLLM on Kodiak)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_key: str = "EMPTY",
        max_calls: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(max_calls=max_calls)
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._fallback = RuleVisionLLM(max_calls=max_calls)

    def _chat(self, img_u8: np.ndarray, prompt: str, max_tokens: int = 256) -> str:
        b64, _ = encode_png_b64(img_u8, max_size=512)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        t0 = time.monotonic()
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
        self.total_latency_s += time.monotonic() - t0
        self.calls_used += 1
        usage = body.get("usage", {})
        self.input_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.output_tokens += int(usage.get("completion_tokens", 0) or 0)
        return body["choices"][0]["message"]["content"]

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
            text = self._chat(grid, prompt, max_tokens=220)
            data = extract_json_block(text)
            box = ROIBox(**data)
            box.u_px = float(np.clip(box.u_px, 0.0, float(w)))
            box.v_px = float(np.clip(box.v_px, 0.0, float(h)))
            return box
        except Exception as exc:
            fb = self._fallback.locate_roi(img_u8, spec, meta)
            fb.reason = f"kodiak_fallback:{type(exc).__name__}"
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
            text = self._chat(annotated_rgb, prompt, max_tokens=180)
            data = extract_json_block(text)
            return Verification(**data)
        except Exception as exc:
            fb = self._fallback.verify_result(annotated_rgb, spec, proposal)
            fb.issue = f"kodiak_verify_fallback:{type(exc).__name__}"
            return fb
