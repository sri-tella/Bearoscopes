"""Headless Chrome + CDP driver sharing one Chrome browser process across worker tabs."""

from __future__ import annotations

import asyncio
import atexit
import base64
import functools
import http.server
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
from typing import Any
import weakref

import httpx
import numpy as np
import websockets

IMG_W = 1024
IMG_H = 768

DEFAULT_CHROME_CANDIDATES = (
    os.environ.get("CHROME_BIN", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
)


def _find_chrome() -> str:
    for cand in DEFAULT_CHROME_CANDIDATES:
        if not cand:
            continue
        if Path(cand).exists():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise FileNotFoundError(
        "Could not find Google Chrome or Chromium. Set CHROME_BIN to the browser executable path."
    )


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _SharedStaticServer:
    """Serves ``standalone_sem.html`` over localhost HTTP so CSP and query params work cleanly."""

    _lock = threading.Lock()
    _servers: dict[Path, "_SharedStaticServer"] = {}

    def __init__(self, directory: Path):
        self.directory = directory
        handler = functools.partial(_QuietStaticHandler, directory=str(directory))
        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    @classmethod
    def get(cls, directory: Path) -> "_SharedStaticServer":
        directory = directory.resolve()
        with cls._lock:
            srv = cls._servers.get(directory)
            if srv is None:
                srv = cls(directory)
                cls._servers[directory] = srv
            return srv

    def close(self) -> None:
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


class _SharedChromeBrowser:
    """Manages one shared headless Chrome process and multiplexes tabs via CDP Target.*."""

    _lock = threading.Lock()
    _instances: dict[str, "_SharedChromeBrowser"] = {}

    def __init__(self, chrome_bin: str, startup_timeout: float = 30.0):
        self.chrome_bin = chrome_bin
        self.startup_timeout = startup_timeout
        self.user_dir: Path | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.cdp_port: int | None = None
        self.browser_ws_url: str | None = None
        self._browser_ws: Any = None
        self._browser_msg_id = 0
        self._browser_cmd_lock: asyncio.Lock | None = None
        self._refcount = 0
        self._op_lock = threading.Lock()

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        atexit.register(self.shutdown)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    @classmethod
    def acquire_browser(cls, chrome_bin: str, startup_timeout: float = 30.0) -> "_SharedChromeBrowser":
        with cls._lock:
            inst = cls._instances.get(chrome_bin)
            if inst is None:
                inst = cls(chrome_bin, startup_timeout=startup_timeout)
                cls._instances[chrome_bin] = inst
            inst._ensure_started()
            inst._refcount += 1
            return inst

    def release_browser(self) -> None:
        with self._op_lock:
            self._refcount = max(0, self._refcount - 1)
            if self._refcount == 0:
                self._stop_process()

    def run_coro(self, coro: Any, timeout: float = 120.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def _ensure_started(self) -> None:
        with self._op_lock:
            if self.proc is not None and self.proc.poll() is None and self.browser_ws_url:
                return
            self._stop_process()
            self.user_dir = Path(tempfile.mkdtemp(prefix="sem_chrome_shared_"))
            self.proc = subprocess.Popen(
                [
                    self.chrome_bin,
                    "--headless=new",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={self.user_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-timer-throttling",
                    "--disable-renderer-backgrounding",
                    "--disable-dev-shm-usage",
                    "--disable-extensions",
                    "--disable-sync",
                    "--mute-audio",
                    "--no-pings",
                    "--disk-cache-size=10485760",
                    "--disable-features=SpareRendererForSitePerProcess,BackForwardCache,Translate,OptimizationHints,MediaRouter",
                    "--disable-component-update",
                    "--disable-default-apps",
                    "--js-flags=--max-old-space-size=256",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )

            deadline = time.monotonic() + self.startup_timeout
            port_file = self.user_dir / "DevToolsActivePort"
            self.cdp_port = None
            self.browser_ws_url = None
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Chrome exited early with code {self.proc.returncode}")
                if port_file.exists():
                    try:
                        lines = port_file.read_text().splitlines()
                        port = int(lines[0])
                        ver = httpx.get(f"http://127.0.0.1:{port}/json/version", timeout=2.0).json()
                        ws = ver.get("webSocketDebuggerUrl")
                        if ws:
                            self.cdp_port = port
                            self.browser_ws_url = ws
                            break
                    except Exception:
                        pass
                time.sleep(0.05)

            if not self.browser_ws_url:
                self._stop_process()
                raise TimeoutError("Timed out waiting for shared Chrome DevTools endpoint")

            self.run_coro(self._connect_browser_ws())

    async def _connect_browser_ws(self) -> None:
        self._browser_cmd_lock = asyncio.Lock()
        self._browser_ws = await websockets.connect(self.browser_ws_url, max_size=16 * 1024 * 1024)
        # Close initial blank target so no spare idle renderer sits around
        targets = await self._browser_cmd("Target.getTargets", {})
        for info in targets.get("targetInfos", []):
            if info.get("type") == "page" and info.get("url") == "about:blank":
                await self._browser_cmd("Target.closeTarget", {"targetId": info["targetId"]})

    async def _browser_cmd(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._browser_cmd_lock is not None
        async with self._browser_cmd_lock:
            self._browser_msg_id += 1
            mid = self._browser_msg_id
            await self._browser_ws.send(json.dumps({"id": mid, "method": method, "params": params}))
            while True:
                msg = json.loads(await self._browser_ws.recv())
                if msg.get("id") == mid:
                    if "error" in msg:
                        raise RuntimeError(f"CDP browser error ({method}): {msg['error']}")
                    return msg.get("result", {})

    def create_tab(self, url: str) -> tuple[str, str]:
        self._ensure_started()
        res = self.run_coro(self._browser_cmd("Target.createTarget", {"url": url}))
        tid = res["targetId"]
        return tid, f"ws://127.0.0.1:{self.cdp_port}/devtools/page/{tid}"

    def close_tab(self, target_id: str) -> None:
        if self.proc is None or self.proc.poll() is not None or self._browser_ws is None:
            return
        try:
            self.run_coro(self._browser_cmd("Target.closeTarget", {"targetId": target_id}), timeout=5.0)
        except Exception:
            pass

    def _stop_process(self) -> None:
        if self._browser_ws is not None and self._loop.is_running():
            try:
                self.run_coro(self._browser_ws.close(), timeout=2.0)
            except Exception:
                pass
        self._browser_ws = None
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5.0)
            except Exception:
                self.proc.kill()
        self.proc = None
        self.browser_ws_url = None
        self.cdp_port = None
        if self.user_dir is not None:
            shutil.rmtree(self.user_dir, ignore_errors=True)
            self.user_dir = None

    def shutdown(self) -> None:
        with self._op_lock:
            self._refcount = 0
            self._stop_process()


class ChromeEngine:
    """Drives one isolated ``standalone_sem.html?engine`` tab inside a shared Chrome process."""

    def __init__(
        self,
        html_path: str | Path | None = None,
        chrome_bin: str | None = None,
        startup_timeout: float = 30.0,
        recycle_every: int = 250,
    ):
        if html_path is None:
            local_html = Path(__file__).resolve().parent / "standalone_sem.html"
            parent_html = Path(__file__).resolve().parent.parent / "standalone_sem.html"
            html_path = local_html if local_html.exists() else parent_html
        self.html_path = Path(html_path).resolve()
        if not self.html_path.exists():
            raise FileNotFoundError(f"Simulator HTML not found at {self.html_path}")

        self.chrome_bin = chrome_bin or _find_chrome()
        self.startup_timeout = startup_timeout
        self.recycle_every = recycle_every
        self._config_count = 0
        self.static = _SharedStaticServer.get(self.html_path.parent)
        self.url = f"http://127.0.0.1:{self.static.port}/{self.html_path.name}?engine"

        self._browser = _SharedChromeBrowser.acquire_browser(self.chrome_bin, startup_timeout=startup_timeout)
        self.target_id: str | None = None
        self.ws_url: str | None = None
        self._ws: Any = None
        self._msg_id = 0
        self._closed = False

        self.frame_u16 = np.zeros((IMG_H, IMG_W), dtype=np.uint16)
        self._open_tab_and_wait_ready()
        self._atexit_ref = weakref.ref(self)
        atexit.register(_close_engine_ref, self._atexit_ref)

    @property
    def proc(self) -> subprocess.Popen[str] | None:
        return self._browser.proc

    def _open_tab_and_wait_ready(self) -> None:
        self.target_id, self.ws_url = self._browser.create_tab(self.url)
        self._browser.run_coro(self._connect_and_wait_ready(self.startup_timeout))

    async def _connect_and_wait_ready(self, timeout: float) -> None:
        self._ws = await websockets.connect(self.ws_url, max_size=64 * 1024 * 1024)
        deadline = time.monotonic() + max(timeout, 10.0)
        while time.monotonic() < deadline:
            ready = await self._eval_async("Boolean(window.semApi)")
            if ready:
                mode = await self._eval_async("window.semApi.mode")
                if mode != "engine":
                    raise RuntimeError(f"Expected engine mode, got {mode!r}")
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("Timed out waiting for window.semApi (check Three.js CDN reachability)")

    async def _eval_async(self, expr: str) -> Any:
        if self._ws is None:
            raise RuntimeError("Engine WebSocket is not connected")
        self._msg_id += 1
        mid = self._msg_id
        payload = {
            "id": mid,
            "method": "Runtime.evaluate",
            "params": {"expression": expr, "returnByValue": True, "awaitPromise": True},
        }
        await self._ws.send(json.dumps(payload))
        while True:
            msg = json.loads(await self._ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error: {msg['error']}")
                res = msg.get("result", {})
                if "exceptionDetails" in res:
                    raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
                return res.get("result", {}).get("value")

    def eval_js(self, expr: str) -> Any:
        if self._closed:
            raise RuntimeError("ChromeEngine is closed")
        return self._browser.run_coro(self._eval_async(expr))

    def _recycle_tab(self) -> None:
        """Close and reopen just this worker's tab to reclaim V8/WebGL buffers."""
        if self._ws is not None:
            try:
                self._browser.run_coro(self._ws.close(), timeout=2.0)
            except Exception:
                pass
            self._ws = None
        if self.target_id is not None:
            self._browser.close_tab(self.target_id)
            self.target_id = None
        self._open_tab_and_wait_ready()

    def configure(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Configure specimen, seed32, flaws, dust, defects, start state, and locks."""
        self._config_count += 1
        if self.recycle_every > 0 and self._config_count > 1 and (self._config_count - 1) % self.recycle_every == 0:
            self._recycle_tab()

        self.frame_u16.fill(0)
        res = self.eval_js(f"window.semApi.configure({json.dumps(cfg)})")
        if not res or not res.get("ok"):
            raise ValueError(f"semApi.configure failed: {res}")
        self.eval_js("(() => { window.semApi.stream(false); window.semApi.stream(true); })()")
        return res

    def schema(self) -> dict[str, Any]:
        return self.eval_js("window.semApi.schema()")

    def get(self, keys: list[str] | None = None) -> dict[str, Any]:
        arg = json.dumps(keys) if keys is not None else "undefined"
        return self.eval_js(f"window.semApi.get({arg})")

    def set(self, **values: Any) -> dict[str, Any]:
        return self.eval_js(f"window.semApi.set({json.dumps(values)})")

    def act(self, name: str) -> dict[str, Any]:
        return self.eval_js(f"window.semApi.act({json.dumps(name)})")

    def readouts(self) -> dict[str, Any]:
        return self.eval_js("window.semApi.readouts()")

    def metrics(self) -> dict[str, Any]:
        return self.eval_js("window.semApi.metrics()")

    def step(
        self, seconds: float, collect_chunks: bool = False
    ) -> tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray]]]:
        """Advance the virtual engine clock in <=60s increments and collect scanned frames."""
        remaining = float(seconds)
        total_frames = 0
        last_t = 0.0
        chunks_out: list[tuple[dict[str, Any], np.ndarray]] = []
        while remaining > 1e-9:
            chunk_dt = min(remaining, 60.0)
            remaining -= chunk_dt
            res = self.eval_js(
                f"(() => {{ const r = window.semApi.step({chunk_dt}); const l = window.semApi.lines(); return {{r, l}}; }})()"
            )
            step_res = res["r"]
            if not step_res.get("ok"):
                raise RuntimeError(f"semApi.step failed: {step_res}")
            total_frames += int(step_res.get("frames", 0))
            last_t = float(step_res.get("t", 0.0))
            for ch in res["l"]["chunks"]:
                px = self._decode_chunk(ch)
                if collect_chunks:
                    hdr = {k: v for k, v in ch.items() if k != "pixels"}
                    chunks_out.append((hdr, px.copy()))

        ro = self.readouts()
        ctrl = self.get()
        return {"ok": True, "t": last_t, "frames": total_frames, "readouts": ro, "controls": ctrl}, chunks_out

    def _decode_chunk(self, ch: dict[str, Any]) -> np.ndarray:
        raw = base64.b64decode(ch["pixels"])
        step = int(ch.get("step", 1))
        rows = int(ch["rows"])
        width = int(ch["width"])
        r0 = int(ch["row0"])
        c0 = int(ch["col0"])
        px = np.frombuffer(raw, dtype="<u2").reshape(rows // step, width // step)
        if step > 1:
            px = np.repeat(np.repeat(px, step, axis=0), step, axis=1)
        self.frame_u16[r0 : r0 + rows, c0 : c0 + width] = px
        return px

    def acquire(self, margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        """Scan one full frame with current settings and return ``(uint16 (768, 1024), readouts)``."""
        ro = self.readouts()
        dt = min(float(ro["frameTime"]) + margin, 60.0)
        wait_res, _ = self.step(dt)
        return self.frame_u16.copy(), wait_res["readouts"]

    def image(self) -> np.ndarray:
        return self.frame_u16.copy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            try:
                self._browser.run_coro(self._ws.close(), timeout=2.0)
            except Exception:
                pass
            self._ws = None
        if self.target_id is not None:
            self._browser.close_tab(self.target_id)
            self.target_id = None
        self._browser.release_browser()

    def __del__(self) -> None:
        self.close()


def _close_engine_ref(ref: weakref.ReferenceType[ChromeEngine]) -> None:
    eng = ref()
    if eng is not None:
        eng.close()
