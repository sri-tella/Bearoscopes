"""Safe environment wrapper around semtwin.Session and LocalSEMSession."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Callable, TypeVar

import cv2
import httpx
import numpy as np
from semtwin import MAGIC, TwinError
from websockets.sync.client import connect

T = TypeVar("T")
_REMOTE_SCHEMA_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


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


class StreamFrameBuffer:
    """Persistent binary WebSocket /stream frame receiver eliminating GET /image HTTP round-trips."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._work_buf = np.zeros((768, 1024), dtype=np.uint16)
        self._work_covered = np.zeros(768, dtype=bool)
        self._work_min_r0 = 768
        self._work_max_r1 = 0
        self._work_min_c0 = 1024
        self._work_max_c1 = 0
        self._cond = threading.Condition()
        self._t_threshold = -1.0
        self._exp_reduced = False
        self._exp_rsize = 25
        self._exp_stage: tuple[float, float, float] | None = None
        self._exp_focus: float | None = None
        self._exp_stig: tuple[float, float] | None = None
        self._ready: tuple[np.ndarray, tuple[int, int, int, int], dict[str, Any], float] | None = None
        self._last_hdr: dict[str, Any] = {}
        self._connected = threading.Event()
        self._dead = False
        self._closed = False
        self._ws: Any = None
        self._thread: threading.Thread | None = None

    def start(self, wait_connect: bool = False) -> None:
        if self._thread is not None or self._closed:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="sem-ws-stream")
        self._thread.start()
        if wait_connect:
            self._connected.wait(timeout=3.5)

    def _chunk_matches(self, hdr: dict[str, Any], c0: int, width: int) -> bool:
        st = hdr.get("settings") or {}
        if self._exp_stage is not None:
            exp_x, exp_y, exp_mag = self._exp_stage
            if abs(float(st.get("mag", 0.0)) - exp_mag) > max(1.0, 0.02 * exp_mag):
                return False
            if abs(float(st.get("stageX", 0.0)) - exp_x) > 5e-6:
                return False
            if abs(float(st.get("stageY", 0.0)) - exp_y) > 5e-6:
                return False
        if self._exp_focus is not None and abs(float(st.get("focus", 0.0)) - self._exp_focus) > 2e-7:
            return False
        if self._exp_stig is not None:
            if "stigX" in st and abs(float(st["stigX"]) - self._exp_stig[0]) > 2e-3:
                return False
            if "stigY" in st and abs(float(st["stigY"]) - self._exp_stig[1]) > 2e-3:
                return False
        if not self._exp_reduced:
            return c0 == 0 and width == 1024
        min_red_w = max(48, int(round(1024 * (max(self._exp_rsize, 10) / 100.0) * 0.90)))
        return width < 1024 and width >= min_red_w

    def _ingest_chunk(self, hdr: dict[str, Any], px: np.ndarray) -> None:
        r0 = int(hdr["row0"])
        rows = int(hdr["rows"])
        c0 = int(hdr["col0"])
        width = int(hdr["width"])
        t_msg = float(hdr.get("t", 0.0))
        with self._cond:
            self._last_hdr = hdr
            if t_msg <= self._t_threshold + 1e-9 or not self._chunk_matches(hdr, c0, width):
                return
            self._work_buf[r0 : r0 + rows, c0 : c0 + width] = px
            self._work_covered[r0 : r0 + rows] = True
            if r0 < self._work_min_r0:
                self._work_min_r0 = r0
            if r0 + rows > self._work_max_r1:
                self._work_max_r1 = r0 + rows
            if c0 < self._work_min_c0:
                self._work_min_c0 = c0
            if c0 + width > self._work_max_c1:
                self._work_max_c1 = c0 + width
            if not self._exp_reduced:
                complete = bool(np.all(self._work_covered))
                box = (0, 0, 1024, 768)
            else:
                exp_rh = int(round(768 * max(self._exp_rsize, 10) / 100.0))
                span_r = self._work_max_r1 - self._work_min_r0
                complete = (
                    span_r >= exp_rh - 2
                    and bool(np.all(self._work_covered[self._work_min_r0 : self._work_max_r1]))
                )
                box = (
                    self._work_min_c0,
                    self._work_min_r0,
                    self._work_max_c1 - self._work_min_c0,
                    span_r,
                )
            if complete:
                self._ready = (self._work_buf.copy(), box, hdr, t_msg)
                self._cond.notify_all()

    def _run(self) -> None:
        url = self._session.client.url.replace("http", "ws", 1) + self._session.base + "/stream"
        try:
            with connect(url, open_timeout=6.0, max_size=8 * (2**20)) as ws:
                self._ws = ws
                ws.send(json.dumps({"key": self._session.client.key}))
                self._connected.set()
                for msg in ws:
                    if self._closed:
                        break
                    if not isinstance(msg, bytes) or len(msg) < 8 or msg[:4] != MAGIC:
                        continue
                    n = struct.unpack("<I", msg[4:8])[0]
                    hdr = json.loads(msg[8 : 8 + n])
                    step = int(hdr.get("step", 1) or 1)
                    rows = int(hdr["rows"])
                    width = int(hdr["width"])
                    px = np.frombuffer(msg[8 + n :], "<u2").reshape(rows // step, width // step)
                    if step > 1:
                        px = np.repeat(np.repeat(px, step, 0), step, 1)
                    self._ingest_chunk(hdr, px)
        except Exception:
            pass
        finally:
            self._dead = True
            self._connected.set()
            with self._cond:
                self._cond.notify_all()

    def begin_frame(
        self,
        t_before: float,
        expected_reduced: bool = False,
        rsize: int = 25,
        expected_stage: tuple[float, float, float] | None = None,
        expected_focus: float | None = None,
        expected_stig: tuple[float, float] | None = None,
    ) -> None:
        if not self._connected.is_set() and not self._dead and not self._closed:
            self._connected.wait(timeout=3.5)
        with self._cond:
            self._t_threshold = float(t_before)
            self._exp_reduced = bool(expected_reduced)
            self._exp_rsize = int(rsize)
            self._exp_stage = expected_stage
            self._exp_focus = expected_focus
            self._exp_stig = expected_stig
            self._ready = None
            self._work_covered.fill(False)
            self._work_min_r0 = 768
            self._work_max_r1 = 0
            self._work_min_c0 = 1024
            self._work_max_c1 = 0

    def wait_frame(
        self,
        timeout: float = 0.85,
        min_t: float | None = None,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._closed:
                if self._ready is not None:
                    t_msg = self._ready[3]
                    if min_t is None or t_msg >= min_t - 1e-4:
                        buf_copy, box, _, _ = self._ready
                        return buf_copy, box
                    if t_msg >= min_t - 0.0501:
                        # Frame is within 1 WS tick of wait target; bounded short drain until t_msg catches up
                        drain_end = time.monotonic() + min(0.015, max(0.0, deadline - time.monotonic()))
                        while not self._closed and not self._dead:
                            if self._ready is not None and self._ready[3] >= min_t - 1e-4:
                                break
                            d = drain_end - time.monotonic()
                            if d <= 0.0:
                                break
                            self._cond.wait(timeout=d)
                        buf_copy, box, _, _ = self._ready
                        return buf_copy, box
                if self._dead:
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    if self._ready is not None:
                        buf_copy, box, _, _ = self._ready
                        return buf_copy, box
                    return None
                self._cond.wait(timeout=rem)
        return None

    def close(self) -> None:
        self._closed = True
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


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
        self.last_stream_box: tuple[int, int, int, int] = (0, 0, 1024, 768)
        self._is_sim_remote = bool(
            hasattr(self.session, "client")
            and hasattr(self.session.client, "url")
            and getattr(self.session, "clock", {}).get("mode") == "simulated"
        )
        self._pending_controls: dict[str, Any] = {}
        self._stream: StreamFrameBuffer | None = None
        if self._is_sim_remote:
            self._stream = StreamFrameBuffer(self.session)
            self._stream.start(wait_connect=False)

        t_init = time.monotonic()
        spec_name = str(getattr(self.session, "specimen", "") or "")
        cache_key = (str(self.session.client.url), spec_name) if (self._is_sim_remote and spec_name) else None
        if cache_key is not None and cache_key in _REMOTE_SCHEMA_CACHE:
            self._schema = _REMOTE_SCHEMA_CACHE[cache_key]
        else:
            self._schema = patient_call(self.session.schema)
            self.telemetry.http_calls += 1
            if cache_key is not None and isinstance(self._schema, dict) and self._schema.get("controls"):
                _REMOTE_SCHEMA_CACHE[cache_key] = self._schema
        self._controls_meta: dict[str, dict[str, Any]] = {
            c["key"]: c for c in self._schema.get("controls", [])
        }
        self._allowed_actions: set[str] = set(self._schema.get("actions", []))
        self._frame_time_cache: dict[tuple[Any, ...], float] = {}
        self.optical_cal: dict[str, Any] = {
            "stig_calibrated": False,
            "stig_verified": False,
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
            self._frame_time_cache[self._frame_time_key()] = float(self._last_readouts["frameTime"])

    def _frame_time_key(self) -> tuple[Any, ...]:
        c = self._last_controls
        return (
            str(c.get("res", "512x384")),
            round(float(c.get("dwell", 1e-6)), 10),
            str(c.get("scanMode", "")),
            bool(c.get("reduced", False)),
            int(c.get("rsize", 0) or 0),
            bool(c.get("tvScan", False)),
            str(c.get("tvres", "")),
        )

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
        pending = 1 if self._pending_controls else 0
        return max(0, self.budget_actions - self.telemetry.actions_used - pending)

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

    def _estimate_frame_time(self) -> float:
        """Conservative upper-bound raster frameTime when _frame_time_cache misses (exact cached on first wait)."""
        c = self._last_controls
        res_s = str(c.get("tvres") if c.get("tvScan") else c.get("res", "512x384"))
        try:
            w_str, h_str = res_s.lower().split("x", 1)
            w, h = max(1, int(w_str)), max(1, int(h_str))
        except Exception:
            w, h = 512, 384
        n_px = w * h
        dwell = max(1e-8, float(c.get("dwell", 1e-6) or 1e-6))
        is_red = bool(c.get("reduced", False)) and not bool(c.get("tvScan", False))
        if is_red:
            rsize = max(10, int(c.get("rsize", 25) or 25))
            n_px = int(round(n_px * ((rsize / 100.0) ** 2)))
            scale_h = (h * (rsize / 100.0)) / 768.0
            return n_px * dwell + 0.16 * scale_h + 0.08
        scale_h = h / 768.0
        return n_px * dwell + 0.72 * scale_h

    def get(self) -> dict[str, Any]:
        self.flush_controls()
        t0 = time.monotonic()
        self._last_controls = patient_call(self.session.get)
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        return self._last_controls

    def readouts(self) -> dict[str, Any]:
        self.flush_controls()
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
        self.flush_controls()
        t0 = time.monotonic()
        st = patient_call(self.session.state)
        self.telemetry.other_http_wall_s += time.monotonic() - t0
        self.telemetry.http_calls += 1
        self._last_controls = st.get("controls", self._last_controls)
        self._last_readouts = st.get("readouts", self._last_readouts)
        self._sync_run_state(st)
        return st

    def flush_controls(self) -> dict[str, Any]:
        """Flush any write-combined controls in a single POST /controls request."""
        if not self._pending_controls:
            return {"ok": True, "applied": {}, "errors": {}}
        sanitized = dict(self._pending_controls)
        self._pending_controls.clear()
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
            "requested": sanitized,
            "applied": applied,
        })
        return res

    def set(self, flush: bool = False, **values: Any) -> dict[str, Any]:
        """Clamp and filter controls, write-combining consecutive calls on simulated sessions."""
        sanitized = self._sanitize_controls(values)
        if not sanitized:
            return {"ok": True, "applied": {}, "errors": {}}
        if self._is_sim_remote and not flush:
            self._pending_controls.update(sanitized)
            self._last_controls.update(sanitized)
            return {"ok": True, "applied": dict(sanitized), "buffered": True}
        if self._pending_controls:
            merged = dict(self._pending_controls)
            merged.update(sanitized)
            self._pending_controls.clear()
            sanitized = merged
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
        self.flush_controls()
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
        self.flush_controls()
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

    def close(self) -> None:
        """Close persistent WebSocket stream if active."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def acquire(self, margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        """Wait for one full frame and return (uint16 (768, 1024), readouts)."""
        if hasattr(self.session, "client") and getattr(self.session, "clock", {}).get("mode") == "simulated":
            self.flush_controls()
            ft_key = self._frame_time_key()
            ft_cached = self._frame_time_cache.get(ft_key)
            ft = ft_cached if ft_cached is not None else self._estimate_frame_time()
            is_red = bool(self._last_controls.get("reduced", False))
            rsize = int(self._last_controls.get("rsize", 25) or 25)
            # Ensure >= 100% raster coverage during wait() ticks (50ms WS ticks, >=100ms for reduced)
            eff_margin = max(float(margin), 0.06 if ft_cached is not None else 0.12)
            dt = min(max(ft + eff_margin, 0.10 if is_red else ft + eff_margin), 60.0)
            exp_stage = (
                float(self._last_controls.get("stageX", 0.0) or 0.0),
                float(self._last_controls.get("stageY", 0.0) or 0.0),
                float(self._last_controls.get("mag", 0.0) or 0.0),
            )
            stream = self._stream
            exp_focus = (
                float(self._last_controls["focus"])
                if self.has_control("focus") and "focus" in self._last_controls
                else None
            )
            exp_stig = (
                (
                    float(self._last_controls.get("stigX", 0.0) or 0.0),
                    float(self._last_controls.get("stigY", 0.0) or 0.0),
                )
                if self.has_control("stigX") and self.has_control("stigY")
                else None
            )
            if stream is not None:
                stream.begin_frame(
                    float(self._last_readouts.get("t", 0.0)),
                    expected_reduced=is_red,
                    rsize=rsize,
                    expected_stage=exp_stage,
                    expected_focus=exp_focus,
                    expected_stig=exp_stig,
                )
            wait_res = self.wait(dt)
            ro = wait_res.get("readouts") if isinstance(wait_res, dict) else None
            if not isinstance(ro, dict):
                ro = self.readouts()
            if "frameTime" in ro:
                self._frame_time_cache[ft_key] = float(ro["frameTime"])
            t_img = time.monotonic()
            stream_timeout = 1.0 if not is_red else 0.55
            min_t = float(ro.get("t", 0.0)) if isinstance(ro, dict) and "t" in ro else None
            got_stream = stream.wait_frame(timeout=stream_timeout, min_t=min_t) if stream is not None else None
            if got_stream is not None:
                img, box = got_stream
                self.last_stream_box = box
                self.telemetry.img_wall_s += time.monotonic() - t_img
            else:
                r = patient_call(lambda: self.session.client.request("GET", self.session.base + "/image"))
                self.telemetry.http_calls += 1
                decoded = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
                if decoded is None:
                    img = patient_call(self.session.image)
                    self.telemetry.http_calls += 1
                else:
                    img = decoded
                self.last_stream_box = (0, 0, 1024, 768)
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
        desired: dict[str, Any] = {
            "res": res,
            "dwell": dwell,
            "reduced": False,
            "tvScan": False,
            "fastMove": False,
            **extra_controls,
        }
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
        """Batch high-quality full-frame scan settings (ensuring full native raster) and acquire one frame."""
        desired: dict[str, Any] = {
            "res": res,
            "dwell": dwell,
            "reduced": False,
            "tvScan": False,
            "fastMove": False,
            **extra_controls,
        }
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
        answer = {
            k: (float(v) if isinstance(v, np.floating) else (int(v) if isinstance(v, np.integer) else v))
            for k, v in answer.items()
        }
        self.flush_controls()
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
        if isinstance(res, dict):
            if "score" in res:
                self.telemetry.last_score = float(res["score"])
            if "time_used" in res:
                self.telemetry.server_time_used = float(res["time_used"] or self.telemetry.server_time_used)
            if "wall_used" in res:
                self.telemetry.server_wall_used = float(res["wall_used"] or self.telemetry.server_wall_used)
            if isinstance(res.get("run"), dict):
                self._sync_run_state({"run": res["run"]})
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
