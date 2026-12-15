"""Zero-latency deterministic rule-based VisionLLM backend for offline unit tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from sem_agent.llm.base import ROIBox, Verification, VisionLLM
from sem_agent.task_spec import TaskSpec


class RuleVisionLLM(VisionLLM):
    """Deterministic fallback backend making 0 external/VLM calls."""

    def __init__(self, max_calls: int = 3) -> None:
        super().__init__(max_calls=max_calls)

    def locate_roi(
        self,
        img_u8: np.ndarray,
        spec: TaskSpec,
        meta: dict[str, Any] | None = None,
    ) -> ROIBox:
        h, w = img_u8.shape[:2]
        return ROIBox(
            found=True,
            u_px=w / 2.0,
            v_px=h / 2.0,
            x0_px=0.0,
            y0_px=0.0,
            x1_px=float(w),
            y1_px=float(h),
            confidence=0.5,
            reason="rule_backend_default_center",
        )

    def verify_result(
        self,
        annotated_rgb: np.ndarray,
        spec: TaskSpec,
        proposal: dict[str, Any],
    ) -> Verification:
        conf = float(proposal.get("confidence", 0.85))
        return Verification(approved=True, confidence=conf, issue="")
