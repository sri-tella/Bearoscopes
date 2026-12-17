"""Unscored-sandbox calibration experiments for Challenge 3.3 (timing, focus prior, column, readouts).

NEVER calls Client.start() or Session.submit(). Sandbox sessions only; always closed in `finally`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv
from semtwin import Client, TwinError

import randomizer
from sem_agent.perception.defect_detectors import find_mems_comb_banks_checked

OUT = Path("runs/c33_calib")


def _client(key_env: str) -> Client:
    load_dotenv(".env")
    c = Client(os.environ["SEMTWIN_URL"], os.environ[key_env], timeout=90.0)
    old = c.http
    c.http = httpx.Client(
        http2=False,
        base_url=c.url,
        headers={"X-API-Key": c.key},
        timeout=httpx.Timeout(connect=10.0, read=60.0, write=20.0, pool=15.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=30.0),
    )
    old.close()
    return c


def _open(c: Client, specimen: str, seed: int) -> Any:
    for _ in range(8):
        try:
            return c.session(specimen=specimen, seed=seed)
        except TwinError as exc:
            if exc.status in (429, 503):
                time.sleep(min(float(exc.retry_after or 5.0), 15.0))
            else:
                raise
    raise RuntimeError("cannot open sandbox")


def _align_factory(s: Any) -> None:
    s.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0)
    for a in ("autoSource", "autoLens", "autoStigCentre"):
        s.act(a)


def _acq(s: Any, res: str, dwell: float) -> tuple[np.ndarray, dict[str, Any]]:
    s.set(res=res, dwell=dwell, reduced=False)
    ro = s.readouts()
    s.wait(float(ro.get("frameTime", 0.5)) + 0.06)
    return s.image(), s.readouts()


def _med(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else float("nan")


def _timed(fn, n: int) -> list[float]:
    out = []
    for _ in range(n):
        t0 = time.monotonic()
        fn()
        out.append(time.monotonic() - t0)
    return out


# --------------------------------------------------------------------------- A1
def exp_timing(c: Client) -> dict[str, Any]:
    res: dict[str, Any] = {}
    s = _open(c, "soimems", 7)
    try:
        _align_factory(s)
        vals = [150, 160]
        it = iter(range(1000))
        res["set_rtt_ms"] = 1e3 * _med(_timed(lambda: s.set(mag=vals[next(it) % 2]), 10))
        res["readouts_rtt_ms"] = 1e3 * _med(_timed(s.readouts, 10))
        res["state_rtt_ms"] = 1e3 * _med(_timed(s.state, 10))
        res["get_rtt_ms"] = 1e3 * _med(_timed(s.get, 5))
        s.set(mag=3500, detector="bse", hv=10000)
        frames = []
        combos = [
            ("256x192", 3e-7, False), ("512x384", 4e-7, False), ("512x384", 1e-6, False),
            ("1024x768", 5e-7, False), ("1024x768", 1e-6, False), ("1024x768", 2e-6, False),
            ("1024x768", 4e-6, False), ("1024x768", 1e-6, True),
        ]
        xs, ys = [], []
        for rs, dw, red in combos:
            s.set(res=rs, dwell=dw, reduced=red, **({"rsize": 50} if red else {}))
            ft = float(s.readouts()["frameTime"])
            w = _timed(lambda: s.wait(ft + 0.06), 3)
            row = {"res": rs, "dwell": dw, "reduced": red, "frameTime": ft, "wait_wall_s_med": _med(w), "wait_walls": w}
            frames.append(row)
            xs.append(ft)
            ys.append(_med(w))
        A = np.column_stack([np.ones(len(xs)), xs])
        coef, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
        res["frame_table"] = frames
        res["wait_wall_fit_a_b"] = [float(coef[0]), float(coef[1])]
        # stream vs wait
        from sem_agent.env_wrapper import SEMEnvWrapper

        env = SEMEnvWrapper(s)
        try:
            env.set(res="1024x768", dwell=1e-6, reduced=False)
            t0 = time.monotonic()
            env.acquire()
            res["env_acquire_1024_1us_s"] = time.monotonic() - t0
            res["env_acquire_img_wall_s"] = env.telemetry.img_wall_s
            res["env_acquire_wait_wall_s"] = env.telemetry.wait_wall_s
            env.set(res="512x384", dwell=4e-7, reduced=False)
            t0 = time.monotonic()
            env.acquire()
            res["env_acquire_512_4e7_s"] = time.monotonic() - t0
        finally:
            env.close()
    finally:
        s.close()
    return res


# --------------------------------------------------------------------------- A2
SPEC_MODE = {
    "soimems": dict(detector="bse", hv=10000, spot=3),
    "photonic": dict(detector="etd", hv=5000, spot=2),
    "asic": dict(detector="etd", hv=4000, spot=2),
    "metalens": dict(detector="etd", hv=5000, spot=2),
}
SPEC_POS = {
    "soimems": [(0.0, 0.0), (117e-6, 4.5e-6)],
    "photonic": [(0.0, 0.0), (-500e-6, 0.0)],
    "asic": [(0.0, 0.0), (0.0, 480e-6)],
    "metalens": [(0.0, 0.0), (-225e-6, 15e-6)],
}


def _focus_probe(s: Any, pos: tuple[float, float], mode: dict[str, Any], extra: dict[str, Any] | None = None, mag: float = 5000.0) -> dict[str, Any]:
    wd = float(s.readouts()["stage"]["wd"])
    f0 = wd - 85e-6
    s.set(stageX=pos[0], stageY=pos[1], mag=mag, focus=f0, stigX=0.0, stigY=0.0, **mode, **(extra or {}))
    s.act("autoFocus")
    s.wait(0.8)
    st1 = s.get()
    df = float(st1["focus"]) - f0
    s.act("autoStig")
    s.wait(0.8)
    st2 = s.get()
    return {
        "pos": pos, "mag": mag, "extra": extra or {}, "wd": wd,
        "df_um": df * 1e6, "focus_um_from_wd": (float(st2["focus"]) - wd) * 1e6,
        "stigX": float(st2["stigX"]), "stigY": float(st2["stigY"]),
    }


def exp_focus(c: Client) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in ("soimems", "photonic", "asic", "metalens"):
        for seed in (7, 42):
            s = _open(c, spec, seed)
            try:
                _align_factory(s)
                rows = []
                for pos in SPEC_POS[spec]:
                    rows.append(_focus_probe(s, pos, SPEC_MODE[spec]))
                if spec == "soimems":
                    rows.append(_focus_probe(s, SPEC_POS[spec][1], dict(detector="etd", hv=5000, spot=2),
                                             dict(rot=0.5 * math.pi, tilt=0.65), mag=600.0))
                if spec == "photonic":
                    rows.append(_focus_probe(s, (-255e-6, 412e-6), dict(detector="etd", hv=5000, spot=2),
                                             dict(tilt=0.785), mag=1000.0))
                out[f"{spec}_s{seed}"] = rows
                print(spec, seed, [(round(r["df_um"], 1), round(r["stigX"], 3), round(r["stigY"], 3)) for r in rows], flush=True)
            finally:
                s.close()
    return out


# --------------------------------------------------------------------------- A3
def _edge_stats(img: np.ndarray, px_m: float) -> dict[str, float]:
    f = img.astype(np.float64)
    gx = np.abs(np.diff(f, axis=1)).mean()
    gy = np.abs(np.diff(f, axis=0)).mean()
    work = f if gy >= gx else f.T  # profile across features along axis 0
    p = work[:, 300:700].mean(axis=1) if work.shape[1] >= 700 else work.mean(axis=1)
    lo, hi = np.percentile(p, 2), np.percentile(p, 98)
    pn = (p - lo) / max(hi - lo, 1.0)
    on = pn > 0.5
    idx = np.flatnonzero(np.diff(on.astype(int)))
    runs = [(idx[i] + 1, idx[i + 1] + 1) for i in range(len(idx) - 1) if on[idx[i] + 1]]
    widths = [(r1 - r0) for r0, r1 in runs if r0 > 5 and r1 < len(p) - 5]
    ew = []
    for r0, r1 in runs:
        for i in (r0, r1):
            seg = pn[max(0, i - 40): i + 40]
            if len(seg) < 20:
                continue
            seg = cv2.GaussianBlur(seg.reshape(-1, 1).astype(np.float32), (1, 3), 0.8).ravel()
            c0 = min(len(seg) - 1, 40 if i >= 40 else i)
            a = c0
            while a > 0 and seg[a] > 0.1 and seg[a] < 0.9 or (a > 0 and abs(seg[a] - 0.5) < 0.5 and a > c0 - 40):
                a -= 1
                if a <= 0 or abs(c0 - a) > 35:
                    break
            ew.append(float(abs(c0 - a)))
    return {
        "mean": float(f.mean()), "std": float(f.std()), "p2": float(lo), "p98": float(hi),
        "n_runs": len(widths), "width_px_med": _med([float(w) for w in widths]),
        "width_um": _med([float(w) for w in widths]) * px_m * 1e6,
        "orient": "rows" if gy >= gx else "cols",
    }


def _edge_1090(img: np.ndarray) -> float:
    f = img.astype(np.float32)
    gx = np.abs(np.diff(f, axis=1)).mean()
    gy = np.abs(np.diff(f, axis=0)).mean()
    work = f if gy >= gx else f.T
    p = work[:, 300:700].mean(axis=1)
    lo, hi = np.percentile(p, 2), np.percentile(p, 98)
    pn = (p - lo) / max(hi - lo, 1.0)
    out = []
    for i in range(30, len(pn) - 30):
        if pn[i - 1] < 0.5 <= pn[i]:
            seg = pn[i - 25: i + 25]
            lo_i = np.flatnonzero(seg < 0.1)
            hi_i = np.flatnonzero(seg > 0.9)
            lo_i = lo_i[lo_i < 25]
            hi_i = hi_i[hi_i >= 25]
            if len(lo_i) and len(hi_i):
                out.append(float(hi_i[0] - lo_i[-1]))
    return _med(out)


def exp_column(c: Client) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # (a) factory-aligned: find the comb position
    s = _open(c, "soimems", 7)
    try:
        _align_factory(s)
        s.set(detector="etd", hv=5000, spot=2, mag=150.0)
        s.act("autoCB")
        s.act("autoFocus")
        img, ro = _acq(s, "1024x768", 8e-7)
        banks, ok = find_mems_comb_banks_checked(img)
        bx0, by0, bx1, by1 = banks[0]
        px = float(ro["pixel"])
        cx = float(ro["stage"]["x"]) - (0.5 * (bx0 + bx1) - 512.0) * px
        cy = float(ro["stage"]["y"]) - (0.5 * (by0 + by1) - 384.0) * px
        out["comb_pos_um"] = [cx * 1e6, cy * 1e6]
    finally:
        s.close()

    def measure(s: Any, label: str, ref_img: np.ndarray | None) -> tuple[dict[str, Any], np.ndarray]:
        wd = float(s.readouts()["stage"]["wd"])
        s.set(stageX=cx, stageY=cy, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0, stigX=0.0, stigY=0.0,
              focus=wd - 85e-6, detector="bse", hv=10000, spot=3, mag=3500.0)
        s.wait(0.15)
        ro0 = s.readouts()
        img, ro = _acq(s, "1024x768", 1.5e-6)
        px_m = float(ro["pixel"])
        row = {
            "label": label,
            "gunT": float(ro["gunTransmission"]),
            "apMeta": (ro.get("panel") or {}).get("apMeta"),
            "scMeta": (ro.get("panel") or {}).get("scMeta"),
            "apMeta_after_wait015": (ro0.get("panel") or {}).get("apMeta"),
            "edge_1090_px": _edge_1090(img),
        }
        row.update(_edge_stats(img, px_m))
        if ref_img is not None:
            a = cv2.GaussianBlur(ref_img.astype(np.float32), (0, 0), 2.0)
            b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0)
            (dx, dy), resp = cv2.phaseCorrelate(a, b)
            row["shift_px"] = [float(dx), float(dy)]
            row["shift_resp"] = float(resp)
        return row, img

    ref_img = None
    rows = []
    conds = [("a_factory", None), ("b_misaligned", None), ("c_autoSource", ["autoSource"]), ("d_autoLens", ["autoLens"]),
             ("e_autoStigCentre", ["autoStigCentre"]), ("f_all3", ["autoSource", "autoLens", "autoStigCentre"])]
    for label, acts in conds:
        s = _open(c, "soimems", 7)
        try:
            if label == "a_factory":
                _align_factory(s)
            else:
                rng = random.Random(7)
                before = {k: v for k, v in s.get().items() if k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "stigX", "stigY", "focus", "wd")}
                s.set(**randomizer.sandbox_settings(s.get(), rng))
                s.act("misalign")
                after = {k: v for k, v in s.get().items() if k in before}
                for a in acts or []:
                    s.act(a)
                out.setdefault("misalign_before_after", {})[label] = {"before": before, "after": after}
            row, img = measure(s, label, ref_img)
            if label == "a_factory":
                ref_img = img
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k in ("label", "gunT", "apMeta", "scMeta", "edge_1090_px", "width_um", "shift_px")}, flush=True)
        finally:
            s.close()
    out["conditions"] = rows
    return out


# --------------------------------------------------------------------------- A4
def _px(txt: str | None) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*px", txt or "")
    return float(m.group(1)) if m else float("nan")


def _fit_v(vs: list[float], ys: list[float]) -> dict[str, float]:
    best = None
    for v0 in np.linspace(-1.0, 1.0, 401):
        for form in ("abs",):
            x = np.abs(np.array(vs) - v0)
            k = float(np.dot(x, ys) / max(np.dot(x, x), 1e-12))
            r = float(np.sqrt(np.mean((k * x - np.array(ys)) ** 2)))
            if best is None or r < best["rms"]:
                best = {"v0": float(v0), "k": k, "rms": r}
    return best or {}


def exp_readout(c: Client) -> dict[str, Any]:
    out: dict[str, Any] = {}
    s = _open(c, "soimems", 7)
    try:
        rng = random.Random(7)
        s.set(**randomizer.sandbox_settings(s.get(), rng))
        s.act("misalign")
        base = s.get()
        out["base"] = {k: base[k] for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")}
        grid = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
        for mag in (10000.0, 2000.0):
            s.set(mag=mag)
            for key in ("apX", "apY", "scX", "scY"):
                if mag == 2000.0 and key != "apX":
                    continue
                meta = "apMeta" if key.startswith("ap") else "scMeta"
                vals, ys = [], []
                for v in grid:
                    s.set(**{key: v})
                    w = s.wait(0.15)
                    ro = w.get("readouts") or s.readouts()
                    y = _px((ro.get("panel") or {}).get(meta))
                    vals.append(v)
                    ys.append(y)
                s.set(**{key: base[key]})
                fit = _fit_v(vals, [0.0 if math.isnan(y) else y for y in ys])
                out[f"{key}_mag{int(mag)}"] = {"vals": vals, "swing_px": ys, "fit": fit}
                print(key, int(mag), [round(y, 3) for y in ys], fit, flush=True)
        s.set(mag=10000.0)
        for key in ("gtX", "gsX", "gtY", "gsY"):
            vals, Ts = [], []
            for v in grid:
                s.set(**{key: v})
                Ts.append(float(s.readouts()["gunTransmission"]))
                vals.append(v)
            s.set(**{key: base[key]})
            lt = np.log(np.maximum(Ts, 1e-9))
            ok = np.array(Ts) > 5e-5
            fit = {}
            if ok.sum() >= 3:
                a2, a1, a0 = np.polyfit(np.array(vals)[ok], lt[ok], 2)
                fit = {"a": float(-a2), "v0": float(-a1 / (2 * a2)) if a2 != 0 else float("nan"), "c": float(a0)}
            out[f"{key}_gun"] = {"vals": vals, "T": Ts, "fit": fit}
            print(key, [round(t, 4) for t in Ts], fit, flush=True)
    finally:
        s.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-env", default="SEMTWIN_KEY")
    ap.add_argument("--exp", nargs="+", choices=["timing", "focus", "column", "readout"], required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = _client(args.key_env)
    try:
        for e in args.exp:
            t0 = time.monotonic()
            res = {"timing": exp_timing, "focus": exp_focus, "column": exp_column, "readout": exp_readout}[e](c)
            res["_elapsed_s"] = time.monotonic() - t0
            (OUT / f"{e}.json").write_text(json.dumps(res, indent=1, default=str))
            print(f"== {e} done in {res['_elapsed_s']:.1f}s -> {OUT / (e + '.json')}", flush=True)
    finally:
        left = c.sessions()
        for s in left:
            try:
                s.close()
            except Exception:
                pass
        print("open sessions at exit:", len(c.sessions()))
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
