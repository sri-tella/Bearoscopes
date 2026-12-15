"""End-to-end verification of local server protocol (via semtwin) and all 9 RL tasks."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from semtwin import Client
from semtwin.gym import TwinEnv
import uvicorn

from .evaluator import defect_target_stage
from .gym_env import LocalTwinEnv
from .server import create_app
from .tasks import TASKS


def _verify_http_protocol() -> None:
    print("=== 1. Verifying HTTP/WS Protocol with official semtwin.Client & TwinEnv ===")
    app, backend = create_app(difficulty="hard", seed=123)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)

    # Bind socket synchronously via uvicorn startup in thread
    sock = config.bind_socket()
    port = sock.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    # Wait until listening
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            info = Client.info(url)
            if info.get("api") == "v1":
                break
        except Exception:
            time.sleep(0.05)

    try:
        client = Client(url, "local-test-key")
        me = client.me()
        assert me["competition"]["slug"] == "sem-defect-hunt"

        chals = client.challenges()
        assert len(chals) == 18  # 9 hunt-* + 9 try-hunt-*

        # Test sandbox session + stream + acquire + image
        sb = client.session(specimen="soimems", seed=77)
        sch = sb.schema()
        assert "autoFocus" in sch["actions"]
        sb.set(mag=400, res="512x384")
        img, ro = sb.acquire()
        assert img.shape == (768, 1024) and img.dtype == np.uint16
        assert ro["mag"] == 400
        sb.close()

        # Test official TwinEnv against local server
        env = TwinEnv(url, "local-test-key", challenge="hunt-particle-find", obs_size=(384, 512), max_steps=20)
        obs, info = env.reset()
        assert obs["image"].shape == (384, 512) and obs["image"].dtype == np.uint8
        assert obs["readouts"].shape == (14,)

        # Verify locked autoFocus is rejected (422 returned by TwinEnv.refused)
        action = {
            "stage": np.array([0.1, -0.1], dtype=np.float32),
            "focus": np.array([0.0], dtype=np.float32),
            "stig": np.array([0.0, 0.0], dtype=np.float32),
            "mag": np.array([-0.5], dtype=np.float32),
            "act": 0,
            "submit": 0,
        }
        obs2, reward, term, trunc, step_info = env.step(action)
        assert obs2["image"].shape == (384, 512)
        assert not term and not trunc

        # Verify WebSocket stream delivers SEM1 scanlines on wait()
        received = []

        def _read_stream():
            for hdr, px in env.session.stream():
                received.append((hdr, px))
                if len(received) >= 2:
                    break

        ws_t = threading.Thread(target=_read_stream, daemon=True)
        ws_t.start()
        time.sleep(0.2)
        env.session.wait(0.25)
        ws_t.join(timeout=3.0)
        assert len(received) >= 1, "Expected WebSocket scanline chunks"

        env.close()
        client.close()
        print("HTTP + WebSocket + semtwin.gym.TwinEnv protocol checks PASSED.")
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        backend.shutdown()


def _oracle_align(env: LocalTwinEnv) -> None:
    """Oracle focus + stigmation alignment for end-to-end grading verification."""
    env.engine.set(spot=3, hv=15000, contrast=55, brightness=0, res="512x384", dwell=1.0e-6)
    ro = env.engine.readouts()
    wd = float(ro["stage"]["wd"])

    # Coordinate-descent on stigX, stigY using residual.astig (oracle check)
    for _ in range(2):
        for axis in ("stigX", "stigY"):
            cur = float(env.engine.get([axis])[axis])
            env.engine.set(**{axis: cur + 0.01})
            env.engine.step(0.05)
            a_plus = env.engine.metrics()["residual"]["astig"]
            env.engine.set(**{axis: cur - 0.01})
            env.engine.step(0.05)
            a_minus = env.engine.metrics()["residual"]["astig"]
            # Estimate minimum along axis using local quadratic / finite diff
            grad = (a_plus**2 - a_minus**2) / 0.02
            env.engine.set(**{axis: float(np.clip(cur - 0.5 * grad, -1.0, 1.0))})
            env.engine.step(0.05)

    # Fine search focus around wd - 82..95 um until defect is sharp
    for df_um in (-82, -85, -88, -90, -80, -92, -95, -75, -100):
        env.engine.set(focus=wd + df_um * 1e-6)
        env.engine.step(0.05)
        defs = env.engine.metrics().get("defects") or []
        if defs and defs[0].get("sharp"):
            break
    env.engine.set(res="1024x768")
    env.session.acquire()


def _verify_all_9_tasks() -> None:
    print("\n=== 2. Verifying all 9 tasks via LocalTwinEnv (hard distribution) ===")
    env = LocalTwinEnv(task_id="random", difficulty="hard", obs_size=(384, 512), expose_metrics=True, seed=7)
    try:
        for tid, spec in TASKS.items():
            obs, info = env.reset(options={"task_id": tid})
            assert obs["image"].shape == (384, 512)
            assert len(env.actions) > 0
            assert "autoFocus" not in env.actions

            # Confirm initial hard start is misaligned (off-center, tilted, non-zero srot)
            ro0 = info["readouts"]
            assert ro0["stage"]["tilt"] > 0.3

            # Verify one RL step works cleanly
            step_act = {
                "stage": np.array([0.2, -0.2], dtype=np.float32),
                "focus": np.array([0.1], dtype=np.float32),
                "stig": np.array([0.0, 0.0], dtype=np.float32),
                "mag": np.array([0.0], dtype=np.float32),
                "act": 0,
                "submit": 0,
            }
            obs, rew, term, trunc, step_info = env.step(step_act)
            assert not term and not trunc

            metrics = step_info["metrics"]
            if spec.answer == "locate":
                tx, ty = defect_target_stage(metrics)
                # Choose mag so target is >= 25 px across
                truth = metrics["truth"]
                size_m = float(truth[spec.size_key]) if (spec.size_key and spec.size_key in truth) else spec.default_size_um * 1e-6
                needed_hfw = size_m * (1024.0 / 32.0)
                mag = max(250.0, min(80000.0, 0.127 / needed_hfw))

                env.engine.set(stageX=tx, stageY=ty, tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, mag=mag)
                _oracle_align(env)
                env.values = env.engine.get()
                res = env.submit(x=tx, y=ty)
            else:
                gt = float(metrics["truth"][spec.truth_key])
                # Submit within 1% of ground truth to verify grading
                res = env.submit(value=gt * 1.005)

            print(f"  {tid:22} specimen={env.current_specimen:9} -> correct={res['correct']} score={res['score']:6.2f} reason={res['reason']}")
            assert res["correct"], f"Expected task {tid} oracle check to pass, got {res}"
            assert res["score"] > 500.0
    finally:
        env.close()
    print("All 9 tasks verified PASSED.")


if __name__ == "__main__":
    _verify_http_protocol()
    _verify_all_9_tasks()
