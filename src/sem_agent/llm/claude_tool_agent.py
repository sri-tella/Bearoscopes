"""Native Anthropic tool-use closed-loop SEM instrument agent."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import time
from typing import Any

import anthropic
import cv2
import numpy as np

from sem_agent.alignment import MicroscopeAligner, compute_sharpness
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta
from sem_agent.llm.base import draw_grid_overlay, encode_png_b64
from sem_agent.navigation import center_pixel
from sem_agent.perception.defect_detectors import run_defect_detector
from sem_agent.perception.metrology import run_metrology
from sem_agent.task_spec import TaskKind, TaskSpec, parse_task_deterministic


SEM_TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_task_and_schema",
        "description": (
            "Inspect the SEM challenge brief, specimen, compiled TaskSpec physics hints, "
            "remaining action/time budget, and live microscope control bounds."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "align_microscope",
        "description": (
            "Run the deterministic 4-phase autonomous column alignment cascade (with all auto* "
            "routines disabled): gun transmission, aperture wobble, stigmator centering, "
            "histogram-locked Auto-BC, WD-prior stigmation, and parabolic focus."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "overview_mag": {
                    "type": "number",
                    "description": "Target overview magnification after alignment (e.g., 300 to 1000).",
                }
            },
            "required": [],
        },
    },
    {
        "name": "configure_physics_mode",
        "description": (
            "Set SEM imaging physics mode (detector='etd' or 'bse', accelerating voltage hv in Volts "
            "from 4000-10000 for surface ETD or 20000-25000 for buried BSE, and stage tilt in radians)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "detector": {"type": "string", "enum": ["etd", "bse"]},
                "hv": {"type": "number", "description": "Accelerating voltage in Volts (e.g., 6000 or 25000)."},
                "tilt": {"type": "number", "description": "Stage tilt in radians (e.g., 0.0 or 0.65)."},
                "mag": {"type": "number", "description": "Optional magnification."},
            },
            "required": [],
        },
    },
    {
        "name": "acquire_micrograph",
        "description": (
            "Optionally slew a pixel coordinate to frame center, adjust magnification, run micro-autofocus, "
            "and acquire a 16-bit SEM micrograph returned with metadata and a coordinate-gridded PNG image."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mag": {"type": "number", "description": "Target magnification (e.g., 300, 1200, 3200)."},
                "center_u_px": {"type": "number", "description": "Optional horizontal pixel to center (0-1024)."},
                "center_v_px": {"type": "number", "description": "Optional vertical pixel to center (0-768)."},
                "refocus": {"type": "boolean", "description": "Run micro-autofocus before acquiring."},
                "res": {"type": "string", "enum": ["512x384", "1024x768"]},
            },
            "required": [],
        },
    },
    {
        "name": "run_perception",
        "description": (
            "Run subpixel CV metrology or defect localization on the most recently acquired 16-bit micrograph. "
            "Returns the measured value or localized stage coordinates, confidence, diagnostics, and an annotated overlay image."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["auto", "metrology", "defect"],
                    "description": "Perception pipeline ('auto' picks from TaskSpec).",
                }
            },
            "required": [],
        },
    },
    {
        "name": "submit_answer",
        "description": (
            "Submit the final verified measurement (value in meters or ratio) or defect location (x, y in stage meters) "
            "for grading. For locate tasks, automatically centers and zooms on (x, y) if needed so the defect is sharp."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Scalar measurement for 'measure' tasks."},
                "x": {"type": "number", "description": "Stage X coordinate in meters for 'locate' tasks."},
                "y": {"type": "number", "description": "Stage Y coordinate in meters for 'locate' tasks."},
            },
            "required": [],
        },
    },
]


@dataclass
class ClaudeToolRunResult:
    """Telemetry and outcome for one native tool-use Claude SEM run."""

    challenge_id: str
    specimen: str
    task_kind: str
    answer_type: str
    correct: bool
    score: float
    error_str: str
    actions_used: int
    tool_calls: int
    claude_turns: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    wall_elapsed_s: float
    touch_alarms: int
    answer: dict[str, Any] = field(default_factory=dict)
    reasoning_summary: str = ""


def _recommended_mag(spec: TaskSpec) -> float:
    return {
        TaskKind.MEMS_ELECTRODE_WIDTH: 3200.0,
        TaskKind.MEMS_ELECTRODE_PITCH: 2000.0,
        TaskKind.MEMS_ELECTRODE_GAP: 3200.0,
        TaskKind.MEMS_ELECTRODE_HEIGHT: 1600.0,
        TaskKind.PIC_GRATING_PITCH: 5500.0,
        TaskKind.PIC_GRATING_DUTY: 5500.0,
        TaskKind.PIC_SPIRAL_PITCH: 3200.0,
        TaskKind.PIC_CLADDING_RATIO: 2200.0,
        TaskKind.ASIC_BOND_PAD: 1200.0,
        TaskKind.ASIC_M1_WIDTH: 750.0,
        TaskKind.ASIC_M2_WIDTH: 750.0,
        TaskKind.ASIC_M3_WIDTH: 750.0,
        TaskKind.ASIC_M4_WIDTH: 750.0,
        TaskKind.LENS_DIAMETER: 1100.0,
        TaskKind.LENS_LATTICE_PERIOD: 6500.0,
        TaskKind.LENS_PILLAR_DIAMETER: 11000.0,
        TaskKind.DEFECT_PARTICLE: 1800.0,
        TaskKind.DEFECT_CRACK: 2000.0,
        TaskKind.DEFECT_BROKEN_CONNECTION: 2200.0,
        TaskKind.DEFECT_FABRICATION: 1400.0,
    }.get(spec.task_kind, 2000.0)


def _to_u8(img_u16: np.ndarray) -> np.ndarray:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.0))
    return np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


class ClaudeToolSEMAgent:
    """Closed-loop SEM agent driven directly by Anthropic Claude native tool_use."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        secrets: EnvSecrets | None = None,
        client: Any = None,
        max_turns: int = 12,
    ) -> None:
        self.config = config or AgentConfig(llm_backend="claude")
        self.secrets = secrets or EnvSecrets.from_env()
        self.max_turns = int(max_turns)
        self.aligner = MicroscopeAligner()
        if client is not None:
            self._client = client
        else:
            if not self.secrets.anthropic_api_key:
                raise ValueError("ANTHROPIC_API_KEY is required for ClaudeToolSEMAgent")
            kw: dict[str, Any] = {"api_key": self.secrets.anthropic_api_key, "timeout": 45.0}
            if self.secrets.anthropic_workspace_id:
                kw["default_headers"] = {"anthropic-workspace-id": self.secrets.anthropic_workspace_id}
            self._client = anthropic.Anthropic(**kw)

    def solve(
        self,
        session: Any,
        challenge_desc: dict[str, Any],
        truth: dict[str, Any] | None = None,
    ) -> ClaudeToolRunResult:
        """Run a multi-turn Claude tool-use loop on an SEM session."""
        t0 = time.monotonic()
        spec = parse_task_deterministic(challenge_desc)
        budget = challenge_desc.get("budget", {})
        env = SEMEnvWrapper(
            session,
            budget_actions=int(budget.get("actions", 180) or 180),
            budget_time_s=float(budget.get("time", 600.0) or 600.0),
            safety_fraction=self.config.budget_safety_fraction,
            timing=str(challenge_desc.get("timing", "wall")),
        )

        state: dict[str, Any] = {
            "last_img": None,
            "last_ro": None,
            "submitted": False,
            "answer": {},
            "submission_reply": {},
        }
        in_tok_total = 0
        out_tok_total = 0
        tool_calls = 0
        turns = 0
        reasoning_parts: list[str] = []

        system_prompt = (
            "You are an autonomous SEM instrument controller operating a scanning electron microscope with all "
            "built-in auto* routines disabled. You have physics-grounded tools to inspect the task, align the column, "
            "configure ETD (4-10 kV surface) vs BSE (20-25 kV buried subsurface) vs eucentric tilt, acquire live "
            "micrographs, run subpixel perception overlays, inspect them visually, and submit the verified answer.\n"
            "All micrograph grid overlays use normalized 1024x768 pixel coordinates.\n"
            "Efficient workflow (usually 5-6 tool calls total):\n"
            "1. Call inspect_task_and_schema + align_microscope (align_microscope already sets TaskSpec ETD/BSE/tilt physics defaults).\n"
            "2. Call acquire_micrograph at overview mag (e.g., mag=300, res='512x384') — it returns the gridded image and suggested_roi_1024.\n"
            "3. Call acquire_micrograph at the recommended high mag with res='1024x768', center_u_px/center_v_px set to the verified ROI, and refocus=true.\n"
            "4. Call run_perception on the high-SNR frame and visually inspect the overlay.\n"
            "5. Call submit_answer once confident."
        )

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Solve SEM challenge '{spec.challenge_id}' ({spec.specimen}).\n"
                    f"Brief: {spec.raw_brief}\n"
                    f"Answer type: {spec.answer_type}, Recommended high-mag: {_recommended_mag(spec):.0f}x."
                ),
            }
        ]

        try:
            for _ in range(self.max_turns):
                if state["submitted"] or env.budget_exhausted():
                    break
                turns += 1
                msg = self._client.messages.create(
                    model=self.config.claude_model,
                    max_tokens=1024,
                    system=system_prompt,
                    tools=SEM_TOOLS,
                    messages=messages,
                )
                usage = getattr(msg, "usage", None)
                if usage is not None:
                    in_tok_total += int(getattr(usage, "input_tokens", 0) or 0)
                    out_tok_total += int(getattr(usage, "output_tokens", 0) or 0)

                assistant_blocks: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for block in msg.content:
                    btype = getattr(block, "type", "")
                    if btype == "text":
                        txt = str(getattr(block, "text", "")).strip()
                        if txt:
                            reasoning_parts.append(txt)
                        assistant_blocks.append({"type": "text", "text": txt})
                    elif btype == "tool_use":
                        tid = str(getattr(block, "id", ""))
                        tname = str(getattr(block, "name", ""))
                        tinput = dict(getattr(block, "input", {}) or {})
                        assistant_blocks.append({
                            "type": "tool_use",
                            "id": tid,
                            "name": tname,
                            "input": tinput,
                        })
                        tool_calls += 1
                        res_content = self._dispatch_tool(tname, tinput, env, spec, state)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tid,
                            "content": res_content,
                        })

                messages.append({"role": "assistant", "content": assistant_blocks})
                if not tool_results:
                    break
                messages.append({"role": "user", "content": tool_results})
        finally:
            env.close()

        reply = state["submission_reply"]
        correct = bool(reply.get("correct", False))
        score = float(reply.get("score", 0.0) or 0.0)
        err_str = self._format_error(spec, state["answer"], truth, reply)
        cost = (in_tok_total * 3.0 + out_tok_total * 15.0) / 1_000_000.0
        return ClaudeToolRunResult(
            challenge_id=spec.challenge_id,
            specimen=spec.specimen,
            task_kind=spec.task_kind.value,
            answer_type=spec.answer_type,
            correct=correct,
            score=score,
            error_str=err_str,
            actions_used=env.telemetry.actions_used,
            tool_calls=tool_calls,
            claude_turns=turns,
            input_tokens=in_tok_total,
            output_tokens=out_tok_total,
            estimated_cost_usd=cost,
            wall_elapsed_s=time.monotonic() - t0,
            touch_alarms=env.telemetry.touch_alarms_seen,
            answer=state["answer"],
            reasoning_summary=" ".join(reasoning_parts)[:400],
        )

    def _dispatch_tool(
        self,
        name: str,
        inp: dict[str, Any],
        env: SEMEnvWrapper,
        spec: TaskSpec,
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        try:
            if name == "inspect_task_and_schema":
                ro = env.readouts()
                payload = {
                    "challenge_id": spec.challenge_id,
                    "specimen": spec.specimen,
                    "task_kind": spec.task_kind.value,
                    "answer_type": spec.answer_type,
                    "requires_bse_high_hv": spec.requires_bse_high_hv,
                    "requires_tilt": spec.requires_tilt,
                    "preferred_detector": "bse" if spec.requires_bse_high_hv else "etd",
                    "preferred_hv": 25000 if spec.requires_bse_high_hv else 6000,
                    "preferred_tilt_rad": spec.preferred_tilt_rad,
                    "recommended_mag": _recommended_mag(spec),
                    "remaining_actions": env.remaining_actions(),
                    "wdMin": ro.get("wdMin"),
                    "auto_routines_locked": sorted(c for c in env.allowed_actions if c.startswith("auto")),
                    "note": "align_microscope already applies these physics defaults; only call configure_physics_mode to override.",
                }
                return [{"type": "text", "text": json.dumps(payload)}]

            if name == "align_microscope":
                ov_mag = float(inp.get("overview_mag", 300.0))
                rep = self.aligner.align(env, spec, preserve_stage=False, overview_mag=ov_mag)
                payload = {
                    "aligned": True,
                    "actions_spent": rep.actions_spent,
                    "gun_transmission": round(rep.gun_transmission, 4),
                    "ap_wobble_px": round(rep.ap_wobble_px, 3),
                    "sc_shift_px": round(rep.sc_shift_px, 3),
                    "final_sharpness": round(rep.final_sharpness, 2),
                    "touch_alarms": env.telemetry.touch_alarms_seen,
                    "remaining_actions": env.remaining_actions(),
                }
                return [{"type": "text", "text": json.dumps(payload)}]

            if name == "configure_physics_mode":
                updates: dict[str, Any] = {}
                for k in ("detector", "hv", "tilt", "mag"):
                    if k in inp and inp[k] is not None:
                        updates[k] = inp[k]
                applied = env.set(**updates) if updates else {}
                if any(k in updates for k in ("detector", "hv", "tilt")) and not env.budget_exhausted():
                    self.aligner.auto_brightness_contrast(env, max_iters=1)
                ro = env.readouts()
                return [{"type": "text", "text": json.dumps({
                    "applied": applied,
                    "detector": ro.get("detector"),
                    "hv": ro.get("hv"),
                    "tilt": ro.get("stage", {}).get("tilt"),
                    "mag": ro.get("mag"),
                    "remaining_actions": env.remaining_actions(),
                })}]

            if name == "acquire_micrograph":
                ro_cur = state["last_ro"] or env.readouts()
                last_img = state["last_img"]
                last_w = int(last_img.shape[1]) if last_img is not None else 1024
                mag = inp.get("mag")
                if "center_u_px" in inp and "center_v_px" in inp:
                    kwargs: dict[str, Any] = {}
                    if mag is not None:
                        kwargs["mag"] = float(mag)
                    ro_1024 = dict(ro_cur)
                    if "pixel" in ro_1024:
                        ro_1024["pixel"] = float(ro_1024["pixel"]) * (float(last_w) / 1024.0)
                    center_pixel(env, float(inp["center_u_px"]), float(inp["center_v_px"]), ro=ro_1024, **kwargs)
                elif mag is not None:
                    env.set(mag=float(mag))
                if inp.get("refocus") and not env.budget_exhausted():
                    self.aligner.micro_autofocus(env, refine_stig=True)
                    self.aligner.auto_brightness_contrast(env, max_iters=1)
                res = str(inp.get("res", "1024x768"))
                img, ro = env.acquire_hq(res=res, dwell=2.0e-6 if res == "1024x768" else 1.0e-6)
                state["last_img"] = img
                state["last_ro"] = ro
                h, w = img.shape[:2]
                u8 = _to_u8(img)
                if (w, h) != (1024, 768):
                    u8 = cv2.resize(u8, (1024, 768), interpolation=cv2.INTER_AREA)
                grid_rgb = draw_grid_overlay(u8)
                b64, _ = encode_png_b64(grid_rgb, max_size=512)
                suggested_roi: dict[str, Any] | None = None
                if float(ro.get("mag", 0.0)) <= 600.0:
                    if spec.track == "metrology":
                        from sem_agent.agent import _locate_landmark_overview
                        u_r, v_r, conf_r = _locate_landmark_overview(img, spec)
                        suggested_roi = {
                            "u_px_1024": round(float(u_r) * 1024.0 / float(w), 1),
                            "v_px_1024": round(float(v_r) * 768.0 / float(h), 1),
                            "confidence": round(float(conf_r), 3),
                        }
                    else:
                        d_ov = run_defect_detector(spec.task_kind, img, float(ro["pixel"]), anomaly_dino=None)
                        if d_ov.found:
                            suggested_roi = {
                                "u_px_1024": round(float(d_ov.u_px) * 1024.0 / float(w), 1),
                                "v_px_1024": round(float(d_ov.v_px) * 768.0 / float(h), 1),
                                "confidence": round(float(d_ov.confidence), 3),
                            }
                meta = {
                    "shape": list(img.shape),
                    "grid_coords": "1024x768",
                    "mag": ro.get("mag"),
                    "pixel_m": ro.get("pixel"),
                    "stage": ro.get("stage"),
                    "hv": ro.get("hv"),
                    "detector": ro.get("detector"),
                    "sharpness": round(compute_sharpness(img), 2),
                    "suggested_roi_1024": suggested_roi,
                    "remaining_actions": env.remaining_actions(),
                }
                return [
                    {"type": "text", "text": json.dumps(meta)},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                ]

            if name == "run_perception":
                img = state["last_img"]
                ro = state["last_ro"]
                if img is None or ro is None:
                    return [{"type": "text", "text": json.dumps({"error": "No micrograph acquired yet. Call acquire_micrograph first."})}]
                mode = str(inp.get("mode", "auto"))
                use_defect = mode == "defect" or (mode == "auto" and spec.track == "defect_hunt")
                px_m = float(ro["pixel"])
                if not use_defect:
                    tilt_rad = float(ro.get("stage", {}).get("tilt", 0.0))
                    mres = run_metrology(spec.task_kind, img, px_m, tilt_rad=tilt_rad)
                    b64, _ = encode_png_b64(mres.annotated_rgb, max_size=512)
                    payload = {
                        "type": "measure",
                        "value": float(mres.value),
                        "unit": mres.unit,
                        "confidence": round(float(mres.confidence), 3),
                        "diagnostics": mres.diagnostics,
                    }
                    return [
                        {"type": "text", "text": json.dumps(payload, default=str)},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    ]
                h_img, w_img = img.shape[:2]
                dres = run_defect_detector(spec.task_kind, img, px_m, anomaly_dino=None)
                srot = float(env._last_controls.get("srot", 0.0))
                tilt = float(ro.get("stage", {}).get("tilt", env._last_controls.get("tilt", 0.0)))
                dx, dy = pixel_to_stage_delta(
                    dres.u_px - w_img / 2.0,
                    dres.v_px - h_img / 2.0,
                    px_m,
                    srot=srot,
                    tilt=tilt,
                )
                st = ro.get("stage", {})
                sx = float(st.get("x", 0.0)) + dx
                sy = float(st.get("y", 0.0)) + dy
                b64, _ = encode_png_b64(dres.annotated_rgb, max_size=512)
                payload = {
                    "type": "locate",
                    "found": bool(dres.found),
                    "u_px_1024": round(float(dres.u_px) * 1024.0 / float(w_img), 2),
                    "v_px_1024": round(float(dres.v_px) * 768.0 / float(h_img), 2),
                    "stage_x_m": sx,
                    "stage_y_m": sy,
                    "confidence": round(float(dres.confidence), 3),
                }
                return [
                    {"type": "text", "text": json.dumps(payload)},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                ]

            if name == "submit_answer":
                if spec.answer_type == "locate":
                    tx = float(inp["x"])
                    ty = float(inp["y"])
                    ro_cur = state["last_ro"] or env.readouts()
                    cur_mag = float(ro_cur.get("mag", 300.0))
                    target_mag = max(cur_mag, 2200.0)
                    env.set(stageX=tx, stageY=ty, mag=target_mag)
                    if not env.budget_exhausted():
                        self.aligner.micro_autofocus(env, refine_stig=False)
                    ans: dict[str, Any] = {"x": tx, "y": ty}
                else:
                    ans = {"value": float(inp["value"])}
                reply = env.submit(**ans)
                state["submitted"] = True
                state["answer"] = ans
                state["submission_reply"] = reply
                return [{"type": "text", "text": json.dumps(reply)}]

            return [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}]
        except Exception as exc:
            return [{"type": "text", "text": json.dumps({"error": f"{type(exc).__name__}: {exc}"})}]

    @staticmethod
    def _format_error(
        spec: TaskSpec,
        answer: dict[str, Any],
        truth: dict[str, Any] | None,
        reply: dict[str, Any],
    ) -> str:
        if not answer or not truth:
            return str(reply.get("reason", "not_submitted"))
        if spec.answer_type == "locate":
            err = math.hypot(float(answer["x"]) - float(truth["x"]), float(answer["y"]) - float(truth["y"]))
            return f"{err * 1e6:.2f} um"
        rel = abs(float(answer["value"]) - float(truth["value"])) / max(abs(float(truth["value"])), 1e-18)
        return f"{rel * 100:.2f}%"
