"""Local HTTP + WebSocket server implementing the exact ``/v1/...`` SEM digital-twin API."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import io
import json
import random
import struct
import threading
import time
from typing import Any
import uuid

from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

from .engine import ChromeEngine
from .evaluator import evaluate_answer
from .tasks import TASKS, TaskSpec, get_task, sample_task_config

MAGIC = b"SEM1"


@dataclass
class SessionRecord:
    sid: str
    engine: ChromeEngine
    challenge_id: str | None = None
    spec: TaskSpec | None = None
    status: str = "open"
    created_wall: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    actions_used: int = 0
    attempts_used: int = 0
    sim_used: float = 0.0
    best_score: float = 0.0
    ws_subscribers: int = 0
    stream_queue: list[tuple[dict[str, Any], bytes]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def wall_used(self) -> float:
        return time.monotonic() - self.created_wall

    @property
    def attempts_left(self) -> int | None:
        if self.spec is None:
            return None
        return max(0, self.spec.attempts - self.attempts_used)

    def run_info(self) -> dict[str, Any]:
        return {
            "time_used": round(self.wall_used, 3),
            "wall_used": round(self.wall_used, 3),
            "sim_used": round(self.sim_used, 3),
            "actions_used": self.actions_used,
            "attempts_used": self.attempts_used,
            "timing": "wall",
        }


class LocalTwinBackend:
    """Manages local sandbox and challenge sessions backed by headless Chrome engines."""

    def __init__(
        self,
        difficulty: str = "hard",
        seed: int | None = None,
        html_path: str | None = None,
        max_sessions: int = 8,
    ):
        self.difficulty = difficulty
        self.rng = random.Random(seed)
        self.html_path = html_path
        self.max_sessions = max_sessions
        self.sessions: dict[str, SessionRecord] = {}
        self.open_by_challenge: dict[str, str] = {}
        self.runs: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _evict_if_full_unlocked(self) -> None:
        while len(self.sessions) >= self.max_sessions:
            oldest_sid = min(self.sessions, key=lambda s: self.sessions[s].last_used)
            self._close_session_unlocked(oldest_sid)

    def _new_engine(self) -> ChromeEngine:
        return ChromeEngine(html_path=self.html_path)

    def start_challenge(self, challenge_id: str, restart: bool = False) -> SessionRecord:
        spec = get_task(challenge_id)
        with self._lock:
            existing_sid = self.open_by_challenge.get(challenge_id)
            if existing_sid and existing_sid in self.sessions:
                rec = self.sessions[existing_sid]
                if not restart and rec.status == "open":
                    rec.last_used = time.monotonic()
                    return rec
                self._close_session_unlocked(existing_sid)

            self._evict_if_full_unlocked()
            sid = uuid.uuid4().hex[:12]
            engine = self._new_engine()
            _, cfg = sample_task_config(challenge_id, rng=self.rng, difficulty=self.difficulty)
            engine.configure(cfg)
            engine.acquire()
            rec = SessionRecord(sid=sid, engine=engine, challenge_id=challenge_id, spec=spec)
            self.sessions[sid] = rec
            self.open_by_challenge[challenge_id] = sid
            return rec

    def start_sandbox(self, specimen: str | None = None, seed: int | None = None) -> SessionRecord:
        with self._lock:
            self._evict_if_full_unlocked()
            sid = uuid.uuid4().hex[:12]
            engine = self._new_engine()
            cfg: dict[str, Any] = {
                "specimen": specimen or "mems",
                "seed32": int(seed) if seed is not None else self.rng.randint(1, 999999),
                "dust": 1.0,
            }
            engine.configure(cfg)
            engine.acquire()
            rec = SessionRecord(sid=sid, engine=engine, challenge_id=None, spec=None)
            self.sessions[sid] = rec
            return rec

    def get_session(self, sid: str) -> SessionRecord | None:
        rec = self.sessions.get(sid)
        if rec is not None:
            rec.last_used = time.monotonic()
        return rec

    def close_session(self, sid: str) -> bool:
        with self._lock:
            return self._close_session_unlocked(sid)

    def _close_session_unlocked(self, sid: str) -> bool:
        rec = self.sessions.pop(sid, None)
        if rec is None:
            return False
        if rec.challenge_id and self.open_by_challenge.get(rec.challenge_id) == sid:
            self.open_by_challenge.pop(rec.challenge_id, None)
        rec.engine.close()
        return True

    def record_finished(self, rec: SessionRecord) -> None:
        if rec.challenge_id:
            self.runs.setdefault(rec.challenge_id, []).append(
                {
                    "challenge": rec.challenge_id,
                    "status": rec.status,
                    "attempts": rec.attempts_used,
                    "best": rec.best_score,
                }
            )
            self.close_session(rec.sid)

    def shutdown(self) -> None:
        with self._lock:
            for sid in list(self.sessions):
                self._close_session_unlocked(sid)


def _err(status: int, code: str, detail: Any) -> JSONResponse:
    body = detail if isinstance(detail, dict) and "ok" in detail else {"code": code, "message": str(detail), "detail": detail}
    return JSONResponse(body, status_code=status)


def _check_budget(rec: SessionRecord) -> JSONResponse | None:
    if rec.status != "open":
        return _err(409, "run_over", f"run already ended ({rec.status})")
    if rec.spec is not None:
        if rec.wall_used > rec.spec.time_budget:
            rec.status = "budget-time"
            return _err(409, "budget_spent", "time budget spent")
        if rec.actions_used >= rec.spec.action_budget:
            rec.status = "budget-actions"
            return _err(409, "budget_spent", "action budget spent")
    return None


def create_app(difficulty: str = "hard", seed: int | None = None, html_path: str | None = None) -> tuple[Starlette, LocalTwinBackend]:
    backend = LocalTwinBackend(difficulty=difficulty, seed=seed, html_path=html_path)

    async def info(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "name": "Local SEM digital twin",
                "version": "1.15.0-local",
                "api": "v1",
                "registration": "open",
                "sandbox": True,
                "track": "SEM Defect Hunt (Local RL)",
                "image": {"width": 1024, "height": 768, "bits": 16},
                "limits": {"requests_per_second": 1000.0, "sessions_per_operator": 64, "sandboxes_per_operator": 64},
                "docs": {},
            }
        )

    async def me(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "team": "local-rl",
                "operator": "agent",
                "kind": "agent",
                "tester": False,
                "competition": {"slug": "sem-defect-hunt", "title": "SEM Defect Hunt (Local)", "state": "open", "starts": None, "ends": None},
            }
        )

    async def challenges(request: Request) -> JSONResponse:
        entries = []
        for cid, spec in TASKS.items():
            sid = backend.open_by_challenge.get(cid)
            rec = backend.get_session(sid) if sid else None
            status = rec.status if rec else "available"
            entries.append(spec.to_challenge_entry(status=status, session_id=sid))
            p_sid = backend.open_by_challenge.get(f"try-{cid}")
            p_rec = backend.get_session(p_sid) if p_sid else None
            p_entry = spec.to_challenge_entry(status=p_rec.status if p_rec else "available", session_id=p_sid)
            p_entry["id"] = f"try-{cid}"
            p_entry["title"] = f"Practice · {spec.title}"
            p_entry["budget"]["time"] = 1200.0
            p_entry["budget"]["actions"] = 420
            p_entry["budget"]["attempts"] = 3
            p_entry["scoring"]["formula"] = "0"
            p_entry["scoring"]["custom"] = True
            entries.append(p_entry)
        return JSONResponse({"challenges": entries})

    async def challenge_detail(request: Request) -> JSONResponse:
        cid = request.path_params["cid"]
        try:
            spec = get_task(cid)
        except KeyError:
            return _err(404, "not_found", f"unknown challenge {cid}")
        sid = backend.open_by_challenge.get(cid)
        rec = backend.get_session(sid) if sid else None
        entry = spec.to_challenge_entry(status=rec.status if rec else "available", session_id=sid)
        entry["id"] = cid
        if cid.startswith("try-hunt-"):
            entry["budget"]["time"] = 1200.0
            entry["budget"]["actions"] = 420
            entry["budget"]["attempts"] = 3
            entry["scoring"]["formula"] = "0"
            entry["scoring"]["custom"] = True
        return JSONResponse(entry)

    async def challenge_start(request: Request) -> JSONResponse:
        cid = request.path_params["cid"]
        try:
            rec = await asyncio.to_thread(backend.start_challenge, cid, False)
        except KeyError:
            return _err(404, "not_found", f"unknown challenge {cid}")
        entry = rec.spec.to_challenge_entry(status=rec.status, session_id=rec.sid)
        entry["id"] = cid
        return JSONResponse({"id": rec.sid, "challenge": entry})

    async def challenge_restart(request: Request) -> JSONResponse:
        cid = request.path_params["cid"]
        try:
            rec = await asyncio.to_thread(backend.start_challenge, cid, True)
        except KeyError:
            return _err(404, "not_found", f"unknown challenge {cid}")
        entry = rec.spec.to_challenge_entry(status=rec.status, session_id=rec.sid)
        entry["id"] = cid
        return JSONResponse({"id": rec.sid, "challenge": entry})

    async def create_session(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        rec = await asyncio.to_thread(backend.start_sandbox, body.get("specimen"), body.get("seed"))
        return JSONResponse({"id": rec.sid, "clock": {"mode": "simulated", "scale": 1.0}})

    async def list_sessions(request: Request) -> JSONResponse:
        out = []
        for sid, rec in list(backend.sessions.items()):
            chal = rec.spec.to_challenge_entry(status=rec.status, session_id=sid) if rec.spec else None
            if chal and rec.challenge_id:
                chal["id"] = rec.challenge_id
            out.append({"id": sid, "clock": {"mode": "simulated", "scale": 1.0}, "challenge": chal})
        return JSONResponse({"sessions": out})

    async def delete_session(request: Request) -> Response:
        sid = request.path_params["sid"]
        ok = await asyncio.to_thread(backend.close_session, sid)
        if not ok:
            return _err(404, "session_not_found", "session not found")
        return Response(status_code=204)

    async def session_schema(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        return JSONResponse(await asyncio.to_thread(rec.engine.schema))

    async def session_controls_get(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        return JSONResponse(await asyncio.to_thread(rec.engine.get))

    async def session_controls_set(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        bud_err = _check_budget(rec)
        if bud_err is not None:
            return bud_err
        body = await request.json()
        values = body.get("values", {})
        rec.actions_used += 1
        res = await asyncio.to_thread(rec.engine.set, **values)
        if not res.get("ok"):
            return JSONResponse(res, status_code=422)
        return JSONResponse(res)

    async def session_actions(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        bud_err = _check_budget(rec)
        if bud_err is not None:
            return bud_err
        body = await request.json()
        name = body.get("name", "")
        rec.actions_used += 1
        res = await asyncio.to_thread(rec.engine.act, name)
        if not res.get("ok"):
            return _err(422, "unknown_action" if res.get("error") in ("unknown action", "locked") else "instrument_refused", res.get("error", "refused"))
        return JSONResponse({"ok": True})

    async def session_wait(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        bud_err = _check_budget(rec)
        if bud_err is not None:
            return bud_err
        body = await request.json()
        secs = float(body.get("seconds", 0.05))
        if secs <= 0 or secs > 60.0:
            return _err(422, "invalid", "seconds must be in (0, 60]")
        want_chunks = rec.ws_subscribers > 0
        res, chunks = await asyncio.to_thread(rec.engine.step, secs, want_chunks)
        rec.sim_used += secs
        if chunks and rec.ws_subscribers > 0:
            with rec.lock:
                for hdr, px in chunks:
                    step = int(hdr.get("step", 1))
                    if step > 1:
                        px_wire = px[::step, ::step].astype("<u2", copy=False).tobytes()
                    else:
                        px_wire = px.astype("<u2", copy=False).tobytes()
                    rec.stream_queue.append((hdr, px_wire))
                if len(rec.stream_queue) > 64:
                    rec.stream_queue = rec.stream_queue[-64:]
        return JSONResponse(res)

    async def session_readouts(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        return JSONResponse(await asyncio.to_thread(rec.engine.readouts))

    async def session_state(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        ro, ctrl = await asyncio.gather(
            asyncio.to_thread(rec.engine.readouts),
            asyncio.to_thread(rec.engine.get),
        )
        return JSONResponse({"readouts": ro, "controls": ctrl, "run": rec.run_info()})

    async def session_image(request: Request) -> Response:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        img = rec.engine.image()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    async def session_stream(ws: WebSocket) -> None:
        sid = ws.path_params["sid"]
        rec = backend.get_session(sid)
        if rec is None:
            await ws.close(code=1008)
            return
        await ws.accept()
        with rec.lock:
            rec.ws_subscribers += 1
        try:
            # First message from semtwin.Session.stream() is {"key": ...}
            _ = await ws.receive_text()
            while True:
                batch: list[tuple[dict[str, Any], bytes]] = []
                with rec.lock:
                    if rec.stream_queue:
                        batch = rec.stream_queue
                        rec.stream_queue = []
                for hdr, px_bytes in batch:
                    hdr_bytes = json.dumps(hdr).encode("utf-8")
                    msg = MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + px_bytes
                    await ws.send_bytes(msg)
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            return
        finally:
            with rec.lock:
                rec.ws_subscribers = max(0, rec.ws_subscribers - 1)
                if rec.ws_subscribers == 0:
                    rec.stream_queue.clear()

    async def session_submit(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        if rec.spec is None:
            return _err(409, "no_challenge", "sandbox sessions cannot submit")
        bud_err = _check_budget(rec)
        if bud_err is not None:
            return bud_err

        body = await request.json()
        answer = body.get("answer", {})
        rec.actions_used += 1
        rec.attempts_used += 1
        # Step 1 tick so stage/camera transforms reflect latest controls before evaluating
        await asyncio.to_thread(rec.engine.step, 0.05)
        metrics = await asyncio.to_thread(rec.engine.metrics)
        ro = await asyncio.to_thread(rec.engine.readouts)

        max_attempts = 3 if (rec.challenge_id or "").startswith("try-hunt-") else rec.spec.attempts
        outcome = evaluate_answer(rec.spec, answer, metrics, ro, rec.wall_used, attempt=rec.attempts_used)
        if (rec.challenge_id or "").startswith("try-hunt-"):
            score = 0.0
        else:
            score = outcome.score

        attempts_left = max(0, max_attempts - rec.attempts_used)
        if outcome.correct:
            rec.status = "solved"
            rec.best_score = max(rec.best_score, score)
        elif attempts_left <= 0:
            rec.status = "failed"

        resp = {
            "correct": outcome.correct,
            "reason": outcome.reason,
            "score": score,
            "attempts_left": attempts_left,
            "status": rec.status,
        }
        if rec.status != "open":
            await asyncio.to_thread(backend.record_finished, rec)
        return JSONResponse(resp)

    async def session_give_up(request: Request) -> JSONResponse:
        rec = backend.get_session(request.path_params["sid"])
        if rec is None:
            return _err(404, "session_not_found", "session not found")
        rec.status = "abandoned"
        resp = {
            "correct": False,
            "reason": "given up",
            "score": 0.0,
            "attempts_left": rec.attempts_left,
            "status": "abandoned",
        }
        await asyncio.to_thread(backend.record_finished, rec)
        return JSONResponse(resp)

    async def scores_me(request: Request) -> JSONResponse:
        runs = []
        for cid, history in backend.runs.items():
            best = max(h["best"] for h in history)
            last = history[-1]
            runs.append({"challenge": cid, "status": last["status"], "attempts": last["attempts"], "best": best})
        return JSONResponse({"runs": runs})

    async def leaderboard(request: Request) -> JSONResponse:
        total = round(sum(max(h["best"] for h in hist) for cid, hist in backend.runs.items() if not cid.startswith("try-")), 2)
        return JSONResponse({"teams": [{"team": "local-rl", "score": total}], "operators": [{"operator": "agent", "team": "local-rl", "score": total}]})

    async def plays(request: Request) -> JSONResponse:
        return JSONResponse({"plays": []})

    routes = [
        Route("/v1/info", info),
        Route("/v1/me", me),
        Route("/v1/challenges", challenges),
        Route("/v1/challenges/{cid}", challenge_detail),
        Route("/v1/challenges/{cid}/start", challenge_start, methods=["POST"]),
        Route("/v1/challenges/{cid}/restart", challenge_restart, methods=["POST"]),
        Route("/v1/sessions", create_session, methods=["POST"]),
        Route("/v1/sessions", list_sessions, methods=["GET"]),
        Route("/v1/sessions/{sid}", delete_session, methods=["DELETE"]),
        Route("/v1/sessions/{sid}/schema", session_schema),
        Route("/v1/sessions/{sid}/controls", session_controls_get, methods=["GET"]),
        Route("/v1/sessions/{sid}/controls", session_controls_set, methods=["POST"]),
        Route("/v1/sessions/{sid}/actions", session_actions, methods=["POST"]),
        Route("/v1/sessions/{sid}/wait", session_wait, methods=["POST"]),
        Route("/v1/sessions/{sid}/readouts", session_readouts),
        Route("/v1/sessions/{sid}/state", session_state),
        Route("/v1/sessions/{sid}/image", session_image),
        WebSocketRoute("/v1/sessions/{sid}/stream", session_stream),
        Route("/v1/sessions/{sid}/submit", session_submit, methods=["POST"]),
        Route("/v1/sessions/{sid}/give-up", session_give_up, methods=["POST"]),
        Route("/v1/scores/me", scores_me),
        Route("/v1/leaderboard", leaderboard),
        Route("/v1/plays", plays),
    ]
    @asynccontextmanager
    async def lifespan(_app: Starlette):
        yield
        backend.shutdown()

    app = Starlette(routes=routes, lifespan=lifespan)
    return app, backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local protocol-compatible SEM digital-twin server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--difficulty", default="hard", choices=("easy", "medium", "hard", "competition"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    app, _ = create_app(difficulty=args.difficulty, seed=args.seed)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
