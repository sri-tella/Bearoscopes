"""Anthropic Claude Vision-LLM backend (reserved for final scored runs)."""

from __future__ import annotations

import time
from typing import Any

import anthropic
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
from sem_agent.task_spec import TaskKind, TaskSpec, parse_task_deterministic


class ClaudeVisionLLM(VisionLLM):
    """Production Anthropic Claude Vision backend using ANTHROPIC_API_KEY."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "claude-sonnet-4-6",
        max_calls: int = 3,
        workspace_id: str = "",
    ) -> None:
        super().__init__(max_calls=max_calls)
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for ClaudeVisionLLM")
        self.model_name = model_name
        client_kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 30.0}
        if workspace_id:
            client_kwargs["default_headers"] = {"anthropic-workspace-id": workspace_id}
        self._client = anthropic.Anthropic(**client_kwargs)
        self._fallback = RuleVisionLLM(max_calls=max_calls)

    def _ask(self, img_u8: np.ndarray, prompt: str, max_tokens: int = 4096) -> str:
        b64, _ = encode_png_b64(img_u8, max_size=512)
        t0 = time.monotonic()
        msg = self._client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        self.total_latency_s += time.monotonic() - t0
        self.calls_used += 1
        usage = getattr(msg, "usage", None)
        if usage is not None:
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            # Sonnet estimate: $3/M input, $15/M output
            self.estimated_cost_usd += (in_tok * 3.0 + out_tok * 15.0) / 1_000_000.0
        parts = [getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text"]
        return "\n".join(parts)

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
            "You are an expert SEM operator inspecting a 1024x768 micrograph with cyan pixel grid labels.\n"
            f"Specimen: {spec.specimen}. Target: {spec.target_hint}.\n"
            "Return the center (u_px, v_px) and bounding box of the target structure in 1024x768 pixels.\n"
            'Respond ONLY with JSON: {"found": true, "u_px": float, "v_px": float, '
            '"x0_px": float, "y0_px": float, "x1_px": float, "y1_px": float, '
            '"confidence": float, "reason": "short string"}.'
        )
        try:
            text = self._ask(grid, prompt, max_tokens=4096)
            data = extract_json_block(text)
            box = ROIBox(**data)
            box.u_px = float(np.clip(box.u_px, 0.0, float(w)))
            box.v_px = float(np.clip(box.v_px, 0.0, float(h)))
            return box
        except Exception as exc:
            fb = self._fallback.locate_roi(img_u8, spec, meta)
            fb.reason = f"claude_fallback:{type(exc).__name__}"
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
            text = self._ask(annotated_rgb, prompt, max_tokens=4096)
            data = extract_json_block(text)
            return Verification(**data)
        except Exception as exc:
            fb = self._fallback.verify_result(annotated_rgb, spec, proposal)
            fb.issue = f"claude_verify_fallback:{type(exc).__name__}"
            return fb

    def parse_task(self, challenge_desc: dict[str, Any]) -> TaskSpec:
        """Compile brief deterministically first; use Claude for novel generic briefs."""
        spec = parse_task_deterministic(challenge_desc)
        if spec.task_kind not in (TaskKind.GENERIC_MEASURE, TaskKind.GENERIC_LOCATE):
            return spec
        if not self.can_call():
            return spec
        allowed = ", ".join(k.value for k in TaskKind)
        prompt = (
            "Classify this SEM challenge brief into the closest TaskKind.\n"
            f"Challenge: {challenge_desc}\n"
            f"Allowed task_kind values: {allowed}\n"
            'Respond ONLY with JSON: {"task_kind": str, "requires_bse_high_hv": bool, "requires_tilt": bool, "target_hint": str}.'
        )
        t0 = time.monotonic()
        try:
            msg = self._client.messages.create(
                model=self.model_name,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            self.total_latency_s += time.monotonic() - t0
            self.calls_used += 1
            usage = getattr(msg, "usage", None)
            if usage is not None:
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.estimated_cost_usd += (in_tok * 3.0 + out_tok * 15.0) / 1_000_000.0
            parts = [getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text"]
            data = extract_json_block("\n".join(parts))
            updates: dict[str, Any] = {}
            if "task_kind" in data:
                updates["task_kind"] = TaskKind(str(data["task_kind"]))
            if "requires_bse_high_hv" in data:
                updates["requires_bse_high_hv"] = bool(data["requires_bse_high_hv"])
            if "requires_tilt" in data:
                updates["requires_tilt"] = bool(data["requires_tilt"])
            if data.get("target_hint"):
                updates["target_hint"] = str(data["target_hint"])
            return spec.model_copy(update=updates)
        except Exception:
            return spec
