"""Safe environment wrapper around semtwin.Session and LocalSEMSession."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, TypeVar

import cv2
import httpx
import numpy as np
from semtwin import TwinError

T = TypeVar("T")


@dataclass
class TelemetryRecord:
    """Tracks resource usage and safety invariants for one episode."""

    start_wall_s: float = field(default_factory=time.monotonic)
    actions_used: int = 0
    waits_used: int = 0
    frames_acquired: int = 0
    llm_calls: int = 0
    http_calls: int = 0
    set_wall_s: float = 0.0
    wait_wall_s: float = 0.0
    img_wall_s: float = 0.0
    other_http_wall_s: float = 0.0
    sim_elapsed_s: float = 0.0
    touch_alarms_seen: int = 0
    last_score: float | None = None
    server_time_used: float = 0.0
    server_wall_used: float = 0.0
    server_sim_used: float = 0.0
    server_actions_used: int = 0
    server_attempts_used: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def wall_elapsed_s(self) -> float:
        return time.monotonic() - self.start_wall_s

    def timing_summary(self, llm_latency_s: float = 0.0) -> dict[str, Any]:
        """Return breakdown separating engine wait from client network, compute, and LLM time."""
        tot = self.wall_elapsed_s
        compute_s = max(0.0, tot - self.set_wall_s - self.wait_wall_s - self.img_wall_s - self.other_http_wall_s - llm_latency_s)
        non_wait_s = max(0.0, tot - self.wait_wall_s)
        return {
            "total_wall_s": round(tot, 3),
            "http_calls": self.http_calls,
            "set_wall_s": round(self.set_wall_s, 3),
            "wait_wall_s": round(self.wait_wall_s, 3),
            "img_wall_s": round(self.img_wall_s, 3),
            "other_http_wall_s": round(self.other_http_wall_s, 3),
            "llm_latency_s": round(llm_latency_s, 3),
            "client_compute_s": round(compute_s, 3),
            "non_wait_wall_s": round(non_wait_s, 3),
            "server_time_used": round(self.server_time_used, 3),
            "server_wall_used": round(self.server_wall_used, 3),
            "server_sim_used": round(self.server_sim_used, 3),
            "server_actions_used": self.server_actions_used,
        }


def patient_call(fn: Callable[[], T], max_tries: int = 6, max_sleep_s: float = 30.0) -> T:
    """Execute a server call with retry on transient 5xx/429 and httpx timeout/transport errors."""
    for attempt in range(max_tries):
        try:
            return fn()
        except TwinError as exc:
            is_retryable = exc.status in (500, 502, 503, 504) or (
                exc.status == 429 and exc.retry_after is not None
            )
            if attempt >= max_tries - 1 or not is_retryable:
                raise
            delay = max(min(float(exc.retry_after or 3.0), max_sleep_s), 0.25)
            print(
                f"[patient_call] retry {attempt + 1}/{max_tries} in {delay:.1f}s ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= max_tries - 1:
                raise
            delay = max(min(2.0 * (1.5 ** attempt), max_sleep_s), 0.25)
            print(
                f"[patient_call] retry {attempt + 1}/{max_tries} in {delay:.1f}s ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("patient_call exhausted retries")


def pixel_to_stage_delta(
    du: float,
    dv: float,
    pixel_m: float,
    srot: float = 0.0,
    tilt: float = 0.0,
) -> tuple[float, float]:
    """Convert image offset (du = u - 512, dv = v - 384) [px] to stage delta (dstageX, dstageY) [m].

    Per /docs: at srot=0 and tilt=0, increasing stageX moves image content right (+u)
    and increasing stageY moves image content down (+v), so centering (du, dv) requires
    dstageX = -du * pixel_m, dstageY = -dv * pixel_m.
    When tilted by `tilt`, image Y is foreshortened by cos(tilt), so stageY move is
    divided by max(cos(tilt), 0.2). When scan rotation `srot` is nonzero, rotate by -srot.
    """
    cos_t = max(abs(math.cos(tilt)), 0.2)
    dx_img = -du * pixel_m
    dy_img = (-dv * pixel_m) / cos_t
    if abs(srot) < 1e-9:
        return dx_img, dy_img
    c = math.cos(-srot)
    s = math.sin(-srot)
    return dx_img * c - dy_img * s, dx_img * s + dy_img * c


class SEMEnvWrapper:
    """Deterministic safety, clamping, retry, and telemetry wrapper for a SEM session."""

    def __init__(
        self,
        session: Any,
        budget_actions: int = 180,
        budget_time_s: float = 600.0,
        safety_fraction: float = 0.85,
        timing: str = "wall",
    ) -> None:
        self.session = session
        self.budget_actions = int(budget_actions)
        self.budget_time_s = float(budget_time_s)
        self.safety_fraction = float(safety_fraction)
        self.timing = timing
        self.telemetry = TelemetryRecord()

        t_init = time.monotonic()
        self._schema: dict[str, Any] = patient_call(self.session.schema)
        self.telemetry.http_calls += 1
        self._controls_meta: dict[str, dict[str, Any]] = {
            c["key"]: c for c in self._schema.get("controls", [])
        }
        self._allowed_actions: set[str] = set(self._schema.get("actions", []))
        self._frame_time_cache: dict[tuple[str, float, str], float] = {}
        self.optical_cal: dict[str, Any] = {
            "stig_calibrated": False,
            "stigX": 0.0,
            "stigY": 0.0,
            "focus_by_mode": {},
        }
        if hasattr(self.session, "state"):
            st = patient_call(self.session.state)
            self.telemetry.http_calls += 1
            self._last_controls = st.get("controls", {})
            self._last_readouts = st.get("readouts", {})
            self._sync_run_state(st)
        else:
            self._last_controls = patient_call(self.session.get)
            self._last_readouts = patient_call(self.session.readouts)
            self.telemetry.http_calls += 2
        self.telemetry.other_http_wall_s += time.monotonic() - t_init
        self._start_sim_t: float = float(self._last_readouts.get("t", 0.0))
        if "frameTime" in self._last_readouts:
            ft_k = (
                str(self._last_controls.get("res", "")),
                round(float(self._last_controls.get("dwell", 0.0)), 10),
                str(self._last_controls.get("scanMode", "")),
            )
            self._frame_time_cache[ft_k] = float(self._last_readouts["frameTime"])

    def _sync_run_state(self, st: dict[str, Any]) -> None:
        """Synchronize authoritative server run counters when returned by session.state()."""
        run_st = st.get("run") if isinstance(st, dict) else None
        if not isinstance(run_st, dict):
            return
        self.telemetry.server_time_used = float(run_st.get("time_used", self.telemetry.server_time_used) or 0.0)
        self.telemetry.server_wall_used = float(run_st.get("wall_used", self.telemetry.server_wall_used) or 0.0)
        self.telemetry.server_sim_used = float(run_st.get("sim_used", self.telemetry.server_sim_used) or 0.0)
        srv_acts = int(run_st.get("actions_used", 0) or 0)
        self.telemetry.server_actions_used = max(self.telemetry.server_actions_used, srv_acts)
        self.telemetry.actions_used = max(self.telemetry.actions_used, srv_acts)
        self.telemetry.server_attempts_used = int(run_st.get("attempts_used", self.telemetry.server_attempts_used) or 0)

    def fast_res(self) -> str:
        """Return fastest low-res option supported by schema ('256x192' if available, else '512x384')."""
        opts = self._controls_meta.get("res", {}).get("options", [])
        return "256x192" if "256x192" in opts else "512x384"

    @property
    def controls_meta(self) -> dict[str, dict[str, Any]]:
        return self._controls_meta

    @property
    def allowed_actions(self) -> set[str]:
        return self._allowed_actions

    def has_control(self, key: str) -> bool:
        return key in self._controls_meta

    def control_bounds(self, key: str) -> tuple[float, float] | None:
        meta = self._controls_meta.get(key)
        if not meta:
            return None
        if "min" in meta and "max" in meta:
            return float(meta["min"]), float(meta["max"])
        return None

    def budget_exhausted(self) -> bool:
        """True once 85% (safety_fraction) of actions or counted time budget is consumed."""
        action_limit = int(self.budget_actions * self.safety_fraction)
        if self.telemetry.actions_used >= max(action_limit, 1):
            return True
        time_limit = self.budget_time_s * self.safety_fraction
        elapsed = (
            self.telemetry.sim_elapsed_s
            if self.timing == "simulated"
            else self.telemetry.wall_elapsed_s
        )
        return elapsed >= time_limit

    def remaining_actions(self) -> int:
        return max(0, self.budget_actions - self.telemetry.actions_used)

    def _sanitize_controls(self, values: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        wd_min = float(self._last_readouts.get("wdMin", 0.003))
        for k, v in values.items():
            meta = self._controls_meta.get(k)
            if meta is None:
                continue
            kind = meta.get("kind", "number")
            if kind == "number":
                val = float(v)
                if not math.isfinite(val):
                    continue
                if "min" in meta:
                    val = max(val, float(meta["min"]))
                if "max" in meta:
                    val = min(val, float(meta["max"]))
                if k == "wd":
                    val = max(val, wd_min + 0.0005)
                clean[k] = val
            elif kind == "int":
                val_i = int(round(float(v)))
                if "min" in meta:
                    val_i = max(val_i, int(meta["min"]))
                if "max" in meta:
                    val_i = min(val_i, int(meta["max"]))
                clean[k] = val_i
            elif kind == "bool":
                clean[k] = bool(v)
            elif kind == "select":
                opts = meta.get("options", [])
                if str(v) in opts:
                    clean[k] = str(v)
        return clean

    def get(self) -> dict[str, Any]:
        t0 = time.monotonic()
        self._last_controls = patient_call(self.session.get)
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        return self._last_controls

    def readouts(self) -> dict[str, Any]:
        t0 = time.monotonic()
        self._last_readouts = patient_call(self.session.readouts)
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        if self._last_readouts.get("touchAlarm"):
            self.telemetry.touch_alarms_seen += 1
        self.telemetry.sim_elapsed_s = max(
            0.0, float(self._last_readouts.get("t", 0.0)) - self._start_sim_t
        )
        return self._last_readouts

    def state(self) -> dict[str, Any]:
        t0 = time.monotonic()
        st = patient_call(self.session.state)
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        self._last_controls = st.get("controls", self._last_controls)
        self._last_readouts = st.get("readouts", self._last_readouts)
        self._sync_run_state(st)
        return st

    def set(self, **values: Any) -> dict[str, Any]:
        """Clamp and filter controls, then apply via batched session.set."""
        sanitized = self._sanitize_controls(values)
        if not sanitized:
            return {"ok": True, "applied": {}, "errors": {}}
        t0 = time.monotonic()
        try:
            res = patient_call(lambda: self.session.set(**sanitized))
        except TwinError as exc:
            if exc.status == 422 and isinstance(exc.detail, dict) and "applied" in exc.detail:
                res = exc.detail
            else:
                raise
        finally:
            self.telemetry.set_wall_s += time.monotonic() - t0
            self.telemetry.http_calls += 1
        self.telemetry.actions_used += 1
        if isinstance(res, dict) and isinstance(res.get("applied"), dict):
            self._last_controls.update(res["applied"])
            applied = dict(res["applied"])
        else:
            self._last_controls.update(sanitized)
            applied = dict(sanitized)
        self.telemetry.events.append({
            "op": "set",
            "action": self.telemetry.actions_used,
            "wall_s": round(self.telemetry.wall_elapsed_s, 3),
            "requested": {k: v for k, v in values.items()},
            "applied": applied,
        })
        return res

    def act(self, name: str) -> dict[str, Any]:
        """Execute an allowed instrument action."""
        if name not in self._allowed_actions:
            raise TwinError(422, f"action '{name}' not in session schema", code="unknown_action")
        t0 = time.monotonic()
        res = patient_call(lambda: self.session.act(name))
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        self.telemetry.actions_used += 1
        self.telemetry.events.append({
            "op": "act",
            "name": name,
            "action": self.telemetry.actions_used,
            "wall_s": round(self.telemetry.wall_elapsed_s, 3),
        })
        return res

    def wait(self, seconds: float) -> dict[str, Any]:
        """Advance simulated clock (does not consume action budget)."""
        sec = max(0.001, min(float(seconds), 60.0))
        t0 = time.monotonic()
        res = patient_call(lambda: self.session.wait(sec))
        self.telemetry.wait_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        self.telemetry.waits_used += 1
        if isinstance(res, dict):
            if "readouts" in res:
                self._last_readouts = res["readouts"]
            if "controls" in res:
                self._last_controls = res["controls"]
        self.telemetry.sim_elapsed_s = max(
            0.0, float(self._last_readouts.get("t", 0.0)) - self._start_sim_t
        )
        return res

    def acquire(self, margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        """Wait for one full frame and return (uint16 (768, 1024), readouts)."""
        if hasattr(self.session, "client") and getattr(self.session, "clock", {}).get("mode") == "simulated":
            ft_key = (
                str(self._last_controls.get("res", "512x384")),
                round(float(self._last_controls.get("dwell", 1e-6)), 10),
                str(self._last_controls.get("scanMode", "")),
            )
            ft = self._frame_time_cache.get(ft_key)
            if ft is None:
                ft = float(self.readouts().get("frameTime", 1.0))
                self._frame_time_cache[ft_key] = ft
            dt = min(ft + margin, 60.0)
            wait_res = self.wait(dt)
            ro = wait_res.get("readouts") if isinstance(wait_res, dict) else None
            if not isinstance(ro, dict):
                ro = self.readouts()
            if "frameTime" in ro:
                self._frame_time_cache[ft_key] = float(ro["frameTime"])
            t_img = time.monotonic()
            r = patient_call(lambda: self.session.client.request("GET", self.session.base + "/image"))
            self.telemetry.http_calls += 1
            decoded = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None:
                img = patient_call(self.session.image)
                self.telemetry.http_calls += 1
            else:
                img = decoded
            self.telemetry.img_wall_s += time.monotonic() - t_img
        else:
            t_acq = time.monotonic()
            img, ro = patient_call(lambda: self.session.acquire(margin=margin))
            self.telemetry.wait_wall_s += time.monotonic() - t_acq
            self.telemetry.http_calls += 3
        self.telemetry.frames_acquired += 1
        self._last_readouts = ro
        if ro.get("touchAlarm"):
            self.telemetry.touch_alarms_seen += 1
        self.telemetry.sim_elapsed_s = max(
            0.0, float(ro.get("t", 0.0)) - self._start_sim_t
        )
        self.telemetry.events.append({
            "op": "acquire",
            "frame": self.telemetry.frames_acquired,
            "wall_s": round(self.telemetry.wall_elapsed_s, 3),
            "sim_t": round(float(ro.get("t", 0.0)), 3),
            "mag": float(ro.get("mag", 0.0)),
            "pixel": float(ro.get("pixel", 0.0)),
            "stage": ro.get("stage", {}),
        })
        return np.asarray(img, dtype=np.uint16), ro

    def acquire_fast(
        self,
        res: str = "256x192",
        dwell: float = 3e-7,
        **extra_controls: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Batch fast scan settings (if changed) and acquire one frame."""
        desired: dict[str, Any] = {"res": res, "dwell": dwell, **extra_controls}
        to_set = {
            k: v
            for k, v in desired.items()
            if k in self._controls_meta and self._last_controls.get(k) != v
        }
        if to_set:
            self.set(**to_set)
        return self.acquire()

    def acquire_hq(
        self,
        res: str = "1024x768",
        dwell: float = 1.5e-6,
        **extra_controls: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Batch high-quality scan settings (if changed) and acquire one frame."""
        desired: dict[str, Any] = {"res": res, "dwell": dwell, **extra_controls}
        to_set = {
            k: v
            for k, v in desired.items()
            if k in self._controls_meta and self._last_controls.get(k) != v
        }
        if to_set:
            self.set(**to_set)
        return self.acquire()

    def move_stage_by_pixel(
        self,
        u: float,
        v: float,
        ro: dict[str, Any] | None = None,
        **extra_controls: Any,
    ) -> dict[str, Any]:
        """Center pixel (u, v) in the 1024x768 frame, batching any extra controls in one set()."""
        ro = ro or self._last_readouts
        pixel_m = float(ro["pixel"])
        srot = float(self._last_controls.get("srot", 0.0))
        tilt = float(ro.get("stage", {}).get("tilt", self._last_controls.get("tilt", 0.0)))
        dx, dy = pixel_to_stage_delta(u - 512.0, v - 384.0, pixel_m, srot=srot, tilt=tilt)
        cur_x = float(ro.get("stage", {}).get("x", self._last_controls.get("stageX", 0.0)))
        cur_y = float(ro.get("stage", {}).get("y", self._last_controls.get("stageY", 0.0)))
        return self.set(stageX=cur_x + dx, stageY=cur_y + dy, **extra_controls)

    def submit(self, **answer: Any) -> dict[str, Any]:
        """Submit answer safely without blind timeout double-submission."""
        t0 = time.monotonic()
        pre_attempts = self.telemetry.server_attempts_used
        res: dict[str, Any] | None = None
        def _confirm_not_submitted() -> tuple[bool, dict[str, Any]]:
            """Return (confirmed_unsubmitted, reconciled_reply)."""
            if not hasattr(self.session, "state"):
                return True, {}
            for _s_try in range(2):
                try:
                    st = self.state()
                    run_st = st.get("run") or {}
                    used_now = int(run_st.get("attempts_used", pre_attempts) or 0)
                    if used_now > pre_attempts:
                        return False, {"status": "reconciled_after_timeout", "run": run_st}
                    if used_now == pre_attempts:
                        return True, {}
                except Exception:
                    if _s_try == 0:
                        time.sleep(1.0)
            return False, {}

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                res = self.session.submit(**answer)
                break
            except TwinError as exc:
                last_exc = exc
                if attempt < 2 and (exc.status in (500, 502, 503, 504) or (exc.status == 429 and exc.retry_after is not None)):
                    unsub, rec = _confirm_not_submitted()
                    if rec:
                        res = rec
                        break
                    if not unsub:
                        raise
                    delay = max(min(float(exc.retry_after or (1.5 * (attempt + 1))), 15.0), 0.25)
                    time.sleep(delay)
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                unsub, rec = _confirm_not_submitted()
                if rec:
                    res = rec
                    break
                if attempt < 2 and unsub:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        if res is None:
            if last_exc is not None:
                raise last_exc
            res = {}
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        self.telemetry.actions_used += 1
        if hasattr(self.session, "state"):
            try:
                self.state()
            except Exception:
                pass
        if isinstance(res, dict) and "score" in res:
            self.telemetry.last_score = float(res["score"])
        self.telemetry.events.append({
            "op": "submit",
            "action": self.telemetry.actions_used,
            "wall_s": round(self.telemetry.wall_elapsed_s, 3),
            "answer": answer,
            "reply": res,
        })
        return res

    def flush_trace(self, path: Path) -> None:
        """Write in-memory telemetry events as trace.jsonl (zero scored wall-clock impact)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(ev, default=str) for ev in self.telemetry.events]
        path.write_text("\n".join(lines) + ("\n" if lines else ""))
