"""Stage 1 unscored sandbox physics & speed reconnaissance for Challenge 3.3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
from scipy.signal import find_peaks
from semtwin import Client, TwinError

from randomizer import sandbox_settings
from sem_agent.alignment import (
    _parse_px_metric,
    compute_sharpness,
    fft_sharpness,
    masked_norm_lag1,
)
from sem_agent.config import EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, patient_call, pixel_to_stage_delta
from sem_agent.navigation import center_pixel
from sem_agent.perception.defect_detectors import (
    _lattice_period_and_fold,
    _subpixel_peak_1d,
    find_asic_stepped_window,
    find_mems_comb_banks_checked,
    find_metalens_test_area,
    locate_asic_layer_band_with_margin,
    segment_metalens_disk,
)
from sem_agent.perception.metrology import (
    _find_subpixel_edges,
    _pair_alternating_edges,
    _to_norm,
    _to_u8,
    measure_bond_pad,
    measure_circle_diameter,
    measure_grating,
    measure_lattice_period,
    measure_mems_comb,
    measure_periodic_pitch,
    measure_pillar_diameter,
)


def _make_client(sec: EnvSecrets, timeout: float = 45.0) -> Client:
    c = Client(sec.semtwin_url, sec.semtwin_key, timeout=90.0)
    old = c.http
    c.http = httpx.Client(
        http2=False,
        base_url=c.url,
        headers={"X-API-Key": c.key},
        timeout=httpx.Timeout(connect=10.0, read=timeout, write=20.0, pool=15.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=30.0),
    )
    old.close()
    return c


def _open_sandbox(c: Client, specimen: str, seed: int) -> Any:
    for i in range(6):
        try:
            return c.session(specimen=specimen, seed=seed)
        except TwinError as exc:
            if exc.status in (429, 503):
                time.sleep(min(float(exc.retry_after or 5.0), 15.0))
            else:
                raise
    raise RuntimeError(f"Could not open sandbox for {specimen} seed={seed}")


def _save_u16_and_u8(out_dir: Path, stem: str, img_u16: np.ndarray, label: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_u16.png"), img_u16)
    u8 = _to_u8(img_u16)
    rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if label:
        cv2.putText(rgb, label[:80], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{stem}_u8.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _make_contact_sheet(
    out_path: Path,
    tiles: list[tuple[str, np.ndarray]],
    cols: int = 3,
    tile_w: int = 400,
    tile_h: int = 300,
) -> None:
    if not tiles:
        return
    rows = math.ceil(len(tiles) / cols)
    cells: list[np.ndarray] = []
    for title, img in tiles:
        u8 = _to_u8(img) if img.dtype == np.uint16 else img
        if u8.ndim == 2:
            rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
        else:
            rgb = u8.copy()
        rgb = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(rgb, title[:48], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        cells.append(rgb)
    while len(cells) < rows * cols:
        cells.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid_rows = [np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)]
    sheet = np.vstack(grid_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def _safe_act(env: SEMEnvWrapper, *names: str) -> list[str]:
    done: list[str] = []
    for name in names:
        if name in env.allowed_actions:
            try:
                env.act(name)
                done.append(name)
            except TwinError:
                pass
    return done


def _auto_align_sandbox(env: SEMEnvWrapper, stage_x: float = 0.0, stage_y: float = 0.0) -> list[str]:
    env.set(
        stageX=stage_x,
        stageY=stage_y,
        rot=0.0,
        srot=0.0,
        tilt=0.0,
        bsX=0.0,
        bsY=0.0,
    )
    return _safe_act(env, "autoSource", "autoLens", "autoStigCentre", "autoCB", "autoFocus", "autoStig")


def _auto_cb_focus_stig(env: SEMEnvWrapper) -> list[str]:
    return _safe_act(env, "autoCB", "autoFocus", "autoStig")


def _unclipped_cb(env: SEMEnvWrapper, img: np.ndarray, max_iters: int = 2) -> np.ndarray:
    cur = img
    for _ in range(max_iters):
        p1, p50, p99 = np.percentile(cur, (1.0, 50.0, 99.0))
        sat_lo = float(np.mean(cur <= 50))
        sat_hi = float(np.mean(cur >= 65485))
        span = max(float(p99 - p1), 1.0)
        if 18000.0 <= p50 <= 45000.0 and 22000.0 <= span <= 58000.0 and sat_lo < 0.01 and sat_hi < 0.01:
            break
        br = float(env._last_controls.get("brightness", 0.0))
        ct = float(env._last_controls.get("contrast", 50.0))
        d_br = ((32768.0 - p50) / 65535.0) * 60.0
        scale = float(np.clip(40000.0 / span, 0.45, 2.2))
        env.set(
            brightness=float(np.clip(br + d_br, -50.0, 50.0)),
            contrast=float(np.clip(ct * scale, 10.0, 95.0)),
        )
        cur, _ = env.acquire_fast(res="512x384", dwell=4e-7)
    return cur


def _img_stats(img_u16: np.ndarray) -> dict[str, Any]:
    p1, p50, p99 = np.percentile(img_u16, (1.0, 50.0, 99.0))
    return {
        "p1": float(p1),
        "p50": float(p50),
        "p99": float(p99),
        "sat_lo": round(float(np.mean(img_u16 <= 50)), 6),
        "sat_hi": round(float(np.mean(img_u16 >= 65500)), 6),
        "sharp_comp": round(compute_sharpness(img_u16), 3),
        "fft_tot": round(fft_sharpness(img_u16, mode="tot"), 3),
        "fft_geo4": round(fft_sharpness(img_u16, mode="geo4"), 3),
        "nlag1": round(masked_norm_lag1(img_u16), 4),
    }


def _profile_edge_variants(profile: np.ndarray) -> dict[str, Any]:
    """Compare 50%-crossing vs gradient-peak vs inflection widths on a 1D periodic/step profile."""
    p = profile.astype(np.float64)
    p = (p - float(np.percentile(p, 5.0))) / max(float(np.percentile(p, 95.0) - np.percentile(p, 5.0)), 1e-9)
    p = np.clip(p, 0.0, 1.5)
    # 50% crossing via existing _find_subpixel_edges
    r50, f50 = _find_subpixel_edges(p, min_prominence_frac=0.16, min_distance=4)
    b50, d50 = _pair_alternating_edges(r50, f50)

    # Pure gradient peak (forward diff smoothed lightly)
    ps = cv2.GaussianBlur(p.reshape(1, -1).astype(np.float32), (3, 1), 0.7).ravel().astype(np.float64)
    g = np.gradient(ps)
    gs = max(float(np.max(np.abs(g))), 1e-9)
    rp, _ = find_peaks(g, height=0.20 * gs, prominence=0.20 * gs, distance=4)
    fp, _ = find_peaks(-g, height=0.20 * gs, prominence=0.20 * gs, distance=4)
    rg = [_subpixel_peak_1d(g, int(i)) for i in rp]
    fg = [_subpixel_peak_1d(-g, int(i)) for i in fp]
    bg, dg = _pair_alternating_edges(rg, fg)

    w50 = [b[1] - b[0] for b in b50 if (b[1] - b[0]) > 2.0]
    wg = [b[1] - b[0] for b in bg if (b[1] - b[0]) > 2.0]
    g50 = [d[1] - d[0] for d in d50 if (d[1] - d[0]) > 2.0]
    gg = [d[1] - d[0] for d in dg if (d[1] - d[0]) > 2.0]

    # Moving-to-moving pitch (every 2nd bright interval if comb, else every 1st)
    c50 = [0.5 * (b[0] + b[1]) for b in b50 if (b[1] - b[0]) > 2.0]
    cg = [0.5 * (b[0] + b[1]) for b in bg if (b[1] - b[0]) > 2.0]

    return {
        "n_bright_50": len(w50),
        "n_bright_grad": len(wg),
        "bright_50_med_px": float(np.median(w50)) if w50 else 0.0,
        "bright_50_all_px": [round(float(x), 3) for x in w50[:12]],
        "bright_grad_med_px": float(np.median(wg)) if wg else 0.0,
        "bright_grad_all_px": [round(float(x), 3) for x in wg[:12]],
        "dark_50_all_px": [round(float(x), 3) for x in g50[:12]],
        "dark_grad_all_px": [round(float(x), 3) for x in gg[:12]],
        "pitch1_50_px": float(np.median(np.diff(c50))) if len(c50) >= 2 else 0.0,
        "pitch2_50_px": float(np.median([c50[i + 2] - c50[i] for i in range(len(c50) - 2)])) if len(c50) >= 3 else 0.0,
        "pitch1_grad_px": float(np.median(np.diff(cg))) if len(cg) >= 2 else 0.0,
        "pitch2_grad_px": float(np.median([cg[i + 2] - cg[i] for i in range(len(cg) - 2)])) if len(cg) >= 3 else 0.0,
    }


def _stage_xy_of_px(ro: dict[str, Any], u: float, v: float, srot: float = 0.0, tilt: float = 0.0) -> tuple[float, float]:
    st = ro.get("stage") or {}
    dx, dy = pixel_to_stage_delta(u - 512.0, v - 384.0, float(ro["pixel"]), srot=srot, tilt=tilt)
    return float(st.get("x", 0.0)) + dx, float(st.get("y", 0.0)) + dy


# ---------------------------------------------------------------------------
# PROBE 0: Schema, HTTP/WS RTT, Column Alignment Update Timing & Sensitivity
# ---------------------------------------------------------------------------

def run_probe0(c: Client, out_dir: Path) -> dict[str, Any]:
    print("\n=== PROBE 0: Schema, HTTP/WS RTT & Alignment Physics (soimems seed=7) ===", flush=True)
    sess = _open_sandbox(c, "soimems", 7)
    try:
        schema = patient_call(sess.schema)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "schema.json").write_text(json.dumps(schema, indent=2))
        print(f"Saved schema.json ({len(schema.get('controls', []))} controls, {len(schema.get('actions', []))} actions)")

        # Raw HTTP RTT benchmarks
        rtts: dict[str, list[float]] = {"set": [], "wait_005": [], "readouts": [], "state": [], "image": []}
        t0 = time.monotonic()
        set_reply = sess.set(mag=1000, res="512x384", dwell=5e-7)
        rtts["set"].append(time.monotonic() - t0)
        set_keys = sorted(set_reply.keys()) if isinstance(set_reply, dict) else []

        for _ in range(3):
            t0 = time.monotonic()
            sess.set(mag=1000)
            rtts["set"].append(time.monotonic() - t0)

            t0 = time.monotonic()
            wait_reply = sess.wait(0.05)
            rtts["wait_005"].append(time.monotonic() - t0)

            t0 = time.monotonic()
            sess.readouts()
            rtts["readouts"].append(time.monotonic() - t0)

            t0 = time.monotonic()
            sess.state()
            rtts["state"].append(time.monotonic() - t0)

        t0 = time.monotonic()
        _ = sess.image()
        rtts["image"].append(time.monotonic() - t0)

        # Now test SEMEnvWrapper + StreamFrameBuffer vs GET /image MAD
        env = SEMEnvWrapper(sess)
        try:
            _auto_align_sandbox(env, 0.0, 0.0)
            t0 = time.monotonic()
            img_ws, ro_ws = env.acquire_fast(res="512x384", dwell=5e-7)
            ws_fast_s = time.monotonic() - t0
            t0 = time.monotonic()
            img_http_chk = sess.image()
            http_chk_s = time.monotonic() - t0
            ws_mad_512 = float(np.mean(np.abs(img_ws.astype(np.float64) - img_http_chk.astype(np.float64))))

            t0 = time.monotonic()
            img_ws_hq, _ = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            ws_hq_s = time.monotonic() - t0
            img_http_hq = sess.image()
            ws_mad_1024 = float(np.mean(np.abs(img_ws_hq.astype(np.float64) - img_http_hq.astype(np.float64))))

            # Test misalignment magnitudes from sandbox_settings and act("misalign")
            rng = random.Random(33)
            ctrl_cur = env.get()
            mis_settings = sandbox_settings(ctrl_cur, rng)
            env.set(**mis_settings)
            ro_imm = env.readouts()
            env.wait(0.05)
            ro_w05 = env.readouts()
            env.wait(0.1)
            ro_w10 = env.readouts()

            # Also test act("misalign") if supported
            misalign_act_ro = None
            if "misalign" in env.allowed_actions:
                env.act("misalign")
                misalign_act_ro = env.readouts()

            # Test how fast gtX/apX/scX updates appear in readouts (immediate vs wait(0.05))
            _auto_align_sandbox(env, 0.0, 0.0)
            env.set(mag=10000)
            ro_aligned = env.readouts()
            env.set(gtX=0.35, apX=0.5, scX=0.5)
            ro_after_set_imm = env.readouts()
            w_05 = env.wait(0.05)
            ro_after_05 = (w_05.get("readouts") if isinstance(w_05, dict) else None) or env.readouts()
            w_10 = env.wait(0.10)
            ro_after_15 = (w_10.get("readouts") if isinstance(w_10, dict) else None) or env.readouts()

            # Sensitivity of edge width & sharpness to column alignment (aligned vs partially misaligned)
            _auto_align_sandbox(env, 0.0, 0.0)
            img_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=150, hv=5000, spot=2, detector="etd")
            banks, found_b = find_mems_comb_banks_checked(img_ov)
            sens_res: dict[str, Any] = {}
            if found_b:
                bx0, by0, bx1, by1 = banks[0]
                center_pixel(env, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), ro=ro_ov, mag=5000)
                _auto_cb_focus_stig(env)
                im_al, ro_al = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                m_al = measure_mems_comb(im_al, float(ro_al["pixel"]), mode="width")

                # Partial misalignment (apX=0.15, scX=0.15, gtX=0.10 -> mild residual)
                env.set(apX=0.15, scX=0.15, gtX=0.10)
                im_mis, ro_mis = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                m_mis = measure_mems_comb(im_mis, float(ro_mis["pixel"]), mode="width")
                sens_res = {
                    "aligned": {
                        "gunT": ro_al.get("gunTransmission"),
                        "ap": (ro_al.get("panel") or {}).get("apMeta"),
                        "sc": (ro_al.get("panel") or {}).get("scMeta"),
                        "width_um": m_al.value * 1e6,
                        **_img_stats(im_al),
                    },
                    "partial_misaligned": {
                        "gunT": ro_mis.get("gunTransmission"),
                        "ap": (ro_mis.get("panel") or {}).get("apMeta"),
                        "sc": (ro_mis.get("panel") or {}).get("scMeta"),
                        "width_um": m_mis.value * 1e6,
                        "rel_diff_pct": 100.0 * (m_mis.value - m_al.value) / max(m_al.value, 1e-12),
                        **_img_stats(im_mis),
                    },
                }

            res = {
                "controls_count": len(schema.get("controls", [])),
                "actions": schema.get("actions", []),
                "res_options": next((c.get("options") for c in schema.get("controls", []) if c["key"] == "res"), []),
                "detector_options": next((c.get("options") for c in schema.get("controls", []) if c["key"] == "detector"), []),
                "set_reply_keys": set_keys,
                "wait_reply_keys": sorted(wait_reply.keys()) if isinstance(wait_reply, dict) else [],
                "rtt_median_ms": {k: round(1000.0 * statistics.median(v), 1) for k, v in rtts.items() if v},
                "ws_stream_vs_http": {
                    "fast_512_s": round(ws_fast_s, 3),
                    "hq_1024_s": round(ws_hq_s, 3),
                    "http_image_s": round(http_chk_s, 3),
                    "mad_512": round(ws_mad_512, 4),
                    "mad_1024": round(ws_mad_1024, 4),
                    "stream_box": env.last_stream_box,
                },
                "sandbox_settings_readouts": {
                    "imm": {"gunT": ro_imm.get("gunTransmission"), "panel": ro_imm.get("panel")},
                    "wait_005": {"gunT": ro_w05.get("gunTransmission"), "panel": ro_w05.get("panel")},
                    "wait_010": {"gunT": ro_w10.get("gunTransmission"), "panel": ro_w10.get("panel")},
                },
                "misalign_act_readout": (
                    {"gunT": misalign_act_ro.get("gunTransmission"), "panel": misalign_act_ro.get("panel")}
                    if misalign_act_ro
                    else None
                ),
                "col_update_latency": {
                    "aligned": {"gunT": ro_aligned.get("gunTransmission"), "ap": (ro_aligned.get("panel") or {}).get("apMeta"), "sc": (ro_aligned.get("panel") or {}).get("scMeta")},
                    "imm_after_set": {"gunT": ro_after_set_imm.get("gunTransmission"), "ap": (ro_after_set_imm.get("panel") or {}).get("apMeta"), "sc": (ro_after_set_imm.get("panel") or {}).get("scMeta")},
                    "after_wait_005": {"gunT": ro_after_05.get("gunTransmission"), "ap": (ro_after_05.get("panel") or {}).get("apMeta"), "sc": (ro_after_05.get("panel") or {}).get("scMeta")},
                    "after_wait_015": {"gunT": ro_after_15.get("gunTransmission"), "ap": (ro_after_15.get("panel") or {}).get("apMeta"), "sc": (ro_after_15.get("panel") or {}).get("scMeta")},
                },
                "alignment_sensitivity_mems": sens_res,
            }
            print("Probe 0 summary:", json.dumps(res, indent=2), flush=True)
            return res
        finally:
            env.close()
    finally:
        sess.close()


# ---------------------------------------------------------------------------
# PROBE 1: SOIMEMS (width, pitch, gap, tilt-height)
# ---------------------------------------------------------------------------

def probe_soimems(c: Client, seeds: list[int], out_dir: Path) -> dict[str, Any]:
    print(f"\n=== PROBE 1: soimems seeds={seeds} ===", flush=True)
    spec_dir = out_dir / "soimems"
    spec_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"seeds": {}}
    contact_tiles: list[tuple[str, np.ndarray]] = []

    for seed in seeds:
        print(f"  [soimems] seed={seed}", flush=True)
        sess = _open_sandbox(c, "soimems", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align_sandbox(env, 0.0, 0.0)
            img_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=150, hv=5000, spot=2, detector="etd")
            _save_u16_and_u8(spec_dir / f"s{seed}", "ov150_etd5k", img_ov, f"soimems s{seed} ov150")
            contact_tiles.append((f"s{seed} ov150", img_ov))

            banks, found_b = find_mems_comb_banks_checked(img_ov)
            bank_stage = []
            for bx0, by0, bx1, by1 in banks:
                sx0, sy0 = _stage_xy_of_px(ro_ov, bx0, by0)
                sx1, sy1 = _stage_xy_of_px(ro_ov, bx1, by1)
                cx_s, cy_s = _stage_xy_of_px(ro_ov, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
                bank_stage.append({
                    "px_bbox": [bx0, by0, bx1, by1],
                    "center_um": [round(cx_s * 1e6, 2), round(cy_s * 1e6, 2)],
                    "size_um": [round(abs(sx1 - sx0) * 1e6, 2), round(abs(sy1 - sy0) * 1e6, 2)],
                })

            bx0, by0, bx1, by1 = banks[0]
            cx_px, cy_px = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            cx_m, cy_m = _stage_xy_of_px(ro_ov, cx_px, cy_px)

            # Sweep mag x hv x detector at comb center
            combos = [
                ("etd", 2000, 2000),
                ("etd", 5000, 2000),
                ("etd", 5000, 5000),
                ("etd", 5000, 10000),
                ("etd", 10000, 5000),
                ("bse", 5000, 5000),
                ("bse", 10000, 5000),
            ]
            if seed != seeds[0]:
                # Representative sweep on additional seeds to save time
                combos = [("etd", 5000, 2000), ("etd", 5000, 5000), ("etd", 10000, 5000), ("bse", 5000, 5000)]

            comb_meas: list[dict[str, Any]] = []
            for det, hv, mag in combos:
                env.set(stageX=cx_m, stageY=cy_m, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag, spot=2)
                _auto_cb_focus_stig(env)
                im_tmp, _ = env.acquire_fast(res="512x384", dwell=4e-7)
                _unclipped_cb(env, im_tmp, max_iters=1)
                im_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_m = float(ro_hq["pixel"])
                # Note: real MEMS comb fingers in bank[0] are horizontal -> transpose to vertical for 1D profile
                # Measure vertical profile along Y (axis=1 mean across central columns)
                norm = _to_norm(im_hq)
                prof_y = np.median(norm[:, 384:640], axis=1)
                ev = _profile_edge_variants(prof_y)
                # Also call existing measure_mems_comb to see how it behaves
                mw = measure_mems_comb(im_hq, px_m, mode="width")
                mp = measure_mems_comb(im_hq, px_m, mode="moving_pitch")
                mg = measure_mems_comb(im_hq, px_m, mode="gap_narrow")
                rec = {
                    "det": det,
                    "hv": hv,
                    "mag": mag,
                    "pixel_nm": round(px_m * 1e9, 4),
                    "w_50_um": round(ev["bright_50_med_px"] * px_m * 1e6, 4),
                    "w_grad_um": round(ev["bright_grad_med_px"] * px_m * 1e6, 4),
                    "gap_50_min_um": round(min(ev["dark_50_all_px"]) * px_m * 1e6, 4) if ev["dark_50_all_px"] else 0.0,
                    "gap_grad_min_um": round(min(ev["dark_grad_all_px"]) * px_m * 1e6, 4) if ev["dark_grad_all_px"] else 0.0,
                    "pitch2_50_um": round(ev["pitch2_50_px"] * px_m * 1e6, 4),
                    "pitch2_grad_um": round(ev["pitch2_grad_px"] * px_m * 1e6, 4),
                    "cur_metrology_width_um": round(mw.value * 1e6, 4),
                    "cur_metrology_pitch_um": round(mp.value * 1e6, 4),
                    "cur_metrology_gap_um": round(mg.value * 1e6, 4),
                    "edge_details": ev,
                    **_img_stats(im_hq),
                }
                comb_meas.append(rec)
                if seed == seeds[0] and mag in (2000, 5000):
                    stem = f"comb_{det}_{hv}v_{mag}x"
                    _save_u16_and_u8(spec_dir / f"s{seed}", stem, im_hq, f"s{seed} {det} {hv}V {mag}x")
                    contact_tiles.append((f"s{seed} {det} {hv}V {mag}x", im_hq))

            # Tilt height probe (um-tilt-height)
            # Test rot = 0, pi/2, pi, 3*pi/2 at tilt=0.52 on seed[0], then test tilt=(0.40, 0.52, 0.65)
            tilt_meas: list[dict[str, Any]] = []
            # Aim near finger tips (left/right edge of bank or center of bank)
            rot_list = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi] if seed == seeds[0] else [0.0, 0.5 * math.pi]
            for rot_v in rot_list:
                tilt_vals = [0.40, 0.52, 0.65] if (seed == seeds[0] or rot_v == 0.0) else [0.52]
                for tilt_v in tilt_vals:
                    env.set(stageX=cx_m, stageY=cy_m, rot=rot_v, tilt=tilt_v, srot=0.0, detector="etd", hv=5000, mag=2000, spot=2)
                    _auto_cb_focus_stig(env)
                    im_t, ro_t = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                    px_t = float(ro_t["pixel"])
                    tilt_actual = float((ro_t.get("stage") or {}).get("tilt", tilt_v))
                    rot_actual = float((ro_t.get("stage") or {}).get("rot", rot_v))
                    # Measure vertical & horizontal feature spans
                    norm_t = _to_norm(im_t)
                    # Check both Y-profiles (columns) and X-profiles (rows)
                    y_spans: list[float] = []
                    for xcol in range(200, 824, 16):
                        col = cv2.GaussianBlur(norm_t[:, xcol - 3 : xcol + 4].mean(axis=1).reshape(-1, 1), (1, 3), 0.7).ravel()
                        r_c, f_c = _find_subpixel_edges(col, min_prominence_frac=0.14, min_distance=4)
                        evs = sorted([(y, "R") for y in r_c] + [(y, "F") for y in f_c], key=lambda e: e[0])
                        for i in range(len(evs) - 1):
                            if evs[i][1] == evs[i + 1][1] and 5.0 <= (evs[i + 1][0] - evs[i][0]) <= 350.0:
                                y_spans.append(evs[i + 1][0] - evs[i][0])
                    x_spans: list[float] = []
                    for yrow in range(150, 618, 16):
                        row = cv2.GaussianBlur(norm_t[yrow - 3 : yrow + 4, :].mean(axis=0).reshape(1, -1), (3, 1), 0.7).ravel()
                        r_r, f_r = _find_subpixel_edges(row, min_prominence_frac=0.14, min_distance=4)
                        evs = sorted([(x, "R") for x in r_r] + [(x, "F") for x in f_r], key=lambda e: e[0])
                        for i in range(len(evs) - 1):
                            if evs[i][1] == evs[i + 1][1] and 5.0 <= (evs[i + 1][0] - evs[i][0]) <= 350.0:
                                x_spans.append(evs[i + 1][0] - evs[i][0])
                    sin_t = max(abs(math.sin(tilt_actual)), 0.1)
                    med_y = float(np.median(y_spans)) if y_spans else 0.0
                    med_x = float(np.median(x_spans)) if x_spans else 0.0
                    tilt_meas.append({
                        "rot_rad": round(rot_actual, 4),
                        "tilt_rad": round(tilt_actual, 4),
                        "pixel_nm": round(px_t * 1e9, 4),
                        "y_same_sign_spans_px": [round(float(v), 2) for v in y_spans[:10]],
                        "x_same_sign_spans_px": [round(float(v), 2) for v in x_spans[:10]],
                        "y_med_h_um": round(med_y * px_t / sin_t * 1e6, 3),
                        "x_med_h_um": round(med_x * px_t / sin_t * 1e6, 3),
                        **_img_stats(im_t),
                    })
                    stem = f"tilt_r{int(round(math.degrees(rot_v)))}_t{int(round(math.degrees(tilt_v)))}"
                    _save_u16_and_u8(spec_dir / f"s{seed}", stem, im_t, f"s{seed} {stem}")
                    contact_tiles.append((f"s{seed} {stem}", im_t))

            out["seeds"][str(seed)] = {
                "found_banks": found_b,
                "banks": bank_stage,
                "comb_measurements": comb_meas,
                "tilt_measurements": tilt_meas,
            }
        finally:
            env.close()
            sess.close()

    _make_contact_sheet(spec_dir / "contact_sheet.png", contact_tiles, cols=3)
    return out


# ---------------------------------------------------------------------------
# PROBE 2: PHOTONIC (grating pitch/duty, buried spiral, cladding ratio)
# ---------------------------------------------------------------------------

def _analyze_photonic_overview(img_u16: np.ndarray, ro: dict[str, Any]) -> list[dict[str, Any]]:
    """Find all distinct structured regions in a wide photonic die overview."""
    u8 = _to_u8(img_u16).astype(np.float32) / 255.0
    h, w = u8.shape
    gx = np.abs(cv2.Sobel(u8, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(u8, cv2.CV_32F, 0, 1, ksize=3))
    env_e = cv2.GaussianBlur(gx + gy, (0, 0), 8.0)
    bg = float(np.percentile(env_e, 35.0))
    mad = max(float(np.percentile(env_e, 85.0)) - bg, 1e-4)
    bw = (env_e > bg + 0.55 * mad).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw)
    regs: list[dict[str, Any]] = []
    px_m = float(ro["pixel"])
    for lbl in range(1, n_lbl):
        x, y, bx, by, area = [int(v) for v in stats[lbl]]
        if area < 150:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        sx, sy = _stage_xy_of_px(ro, cx, cy)
        regs.append({
            "cx_px": round(cx, 1),
            "cy_px": round(cy, 1),
            "bbox_px": [x, y, x + bx, y + by],
            "area_px": area,
            "stage_um": [round(sx * 1e6, 2), round(sy * 1e6, 2)],
            "size_um": [round(bx * px_m * 1e6, 2), round(by * px_m * 1e6, 2)],
            "gx_mean": round(float(np.mean(gx[y : y + by, x : x + bx])), 4),
            "gy_mean": round(float(np.mean(gy[y : y + by, x : x + bx])), 4),
            "u8_mean": round(float(np.mean(u8[y : y + by, x : x + bx])), 4),
        })
    regs.sort(key=lambda r: r["area_px"], reverse=True)
    return regs


def _safe_measure_grating(img_u16: np.ndarray, px_m: float, mode: str) -> tuple[float, dict[str, Any]]:
    try:
        r = measure_grating(img_u16, px_m, mode=mode)
        return float(r.value), dict(r.diagnostics)
    except Exception as exc:
        return 0.0, {"error": str(exc)}


def _safe_measure_periodic(img_u16: np.ndarray, px_m: float) -> tuple[float, dict[str, Any]]:
    try:
        r = measure_periodic_pitch(img_u16, px_m)
        return float(r.value), dict(r.diagnostics)
    except Exception as exc:
        return 0.0, {"error": str(exc)}


def probe_photonic(c: Client, seeds: list[int], out_dir: Path) -> dict[str, Any]:
    print(f"\n=== PROBE 2: photonic seeds={seeds} ===", flush=True)
    spec_dir = out_dir / "photonic"
    spec_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"seeds": {}}
    contact_tiles: list[tuple[str, np.ndarray]] = []

    for seed in seeds:
        print(f"  [photonic] seed={seed}", flush=True)
        sess = _open_sandbox(c, "photonic", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align_sandbox(env, 0.0, 0.0)
            ov_data: dict[str, Any] = {}
            im_ov100_bse: np.ndarray | None = None
            ro_ov100_bse: dict[str, Any] = {}
            im_ov150_etd: np.ndarray | None = None
            ro_ov150_etd: dict[str, Any] = {}
            for mag_ov in (100, 150, 250):
                for det, hv in (("etd", 5000), ("bse", 25000)):
                    if seed != seeds[0] and mag_ov == 250:
                        continue
                    env.set(stageX=0.0, stageY=0.0, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag_ov, spot=3)
                    _auto_cb_focus_stig(env)
                    im_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7)
                    stem = f"ov{mag_ov}_{det}{hv // 1000}k"
                    _save_u16_and_u8(spec_dir / f"s{seed}", stem, im_ov, f"pic s{seed} {stem}")
                    contact_tiles.append((f"s{seed} {stem}", im_ov))
                    regs = _analyze_photonic_overview(im_ov, ro_ov)
                    ov_data[stem] = {
                        "hfw_um": round(float(ro_ov["hfw"]) * 1e6, 2),
                        "regions": regs[:12],
                        **_img_stats(im_ov),
                    }
                    if mag_ov == 100 and det == "bse":
                        im_ov100_bse, ro_ov100_bse = im_ov, ro_ov
                    if mag_ov == 150 and det == "etd":
                        im_ov150_etd, ro_ov150_etd = im_ov, ro_ov

            # Explicitly extract key candidate coordinates from ov100_bse & ov150_etd:
            # 1) left_flare, right_flare, top_right_rect, spiral_heater from ov100_bse
            # 2) ring/cladding window below center from ov150_etd
            merged_pts: list[tuple[float, float, str]] = []
            if im_ov100_bse is not None:
                f_b = im_ov100_bse.astype(np.float32)
                for lbl_n, y0, y1, x0, x1 in (
                    ("left_flare", 330, 440, 60, 260),
                    ("right_flare", 330, 440, 760, 960),
                    ("top_right_rect", 25, 140, 630, 820),
                    ("spiral_heater", 200, 420, 420, 600),
                ):
                    sub = cv2.GaussianBlur(f_b[y0:y1, x0:x1], (9, 9), 2.5)
                    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
                    sx, sy = _stage_xy_of_px(ro_ov100_bse, float(x0 + ix), float(y0 + iy))
                    merged_pts.append((sx, sy, lbl_n))

            if im_ov150_etd is not None:
                # Ring resonator / cladding box sits below center in ov150_etd (y in 420..700, x in 460..820)
                f_e = _to_u8(im_ov150_etd).astype(np.float32) / 255.0
                ge = np.abs(cv2.Sobel(f_e, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(f_e, cv2.CV_32F, 0, 1, ksize=3))
                sub_e = cv2.GaussianBlur(ge[420:720, 460:820], (25, 25), 7.0)
                iy, ix = np.unravel_index(int(np.argmax(sub_e)), sub_e.shape)
                sx, sy = _stage_xy_of_px(ro_ov150_etd, float(460 + ix), float(420 + iy))
                merged_pts.append((sx, sy, "ring_cladding_win"))

            # Also add top distinct ETD overview regions not within 45 um
            for idx_r, reg in enumerate(ov_data.get("ov150_etd5k", {}).get("regions", [])[:6]):
                sx, sy = reg["stage_um"][0] * 1e-6, reg["stage_um"][1] * 1e-6
                if all(math.hypot(sx - px, sy - py) > 45e-6 for px, py, _ in merged_pts):
                    merged_pts.append((sx, sy, f"etd_reg_{idx_r}"))

            region_snaps: list[dict[str, Any]] = []
            for idx_p, (sx, sy, tag) in enumerate(merged_pts[:8]):
                env.set(stageX=sx, stageY=sy, tilt=0.0, rot=0.0, srot=0.0, detector="etd", hv=5000, mag=1500, spot=2)
                _auto_cb_focus_stig(env)
                im_e, ro_e = env.acquire_hq(res="1024x768", dwell=1.0e-6)
                env.set(detector="bse", hv=25000, mag=1500, spot=3)
                _auto_cb_focus_stig(env)
                im_b, ro_b = env.acquire_hq(res="1024x768", dwell=1.0e-6)

                mg_val, mg_diag = _safe_measure_grating(im_e, float(ro_e["pixel"]), "pitch")
                ms_val, _ = _safe_measure_periodic(im_b, float(ro_b["pixel"]))
                stem_e = f"{tag}_1500_etd"
                stem_b = f"{tag}_1500_bse"
                _save_u16_and_u8(spec_dir / f"s{seed}", stem_e, im_e, f"s{seed} {tag} etd ({sx*1e6:.0f},{sy*1e6:.0f})")
                _save_u16_and_u8(spec_dir / f"s{seed}", stem_b, im_b, f"s{seed} {tag} bse ({sx*1e6:.0f},{sy*1e6:.0f})")
                contact_tiles.append((f"s{seed} {tag} etd", im_e))
                contact_tiles.append((f"s{seed} {tag} bse", im_b))

                region_snaps.append({
                    "idx": idx_p,
                    "tag": tag,
                    "stage_um": [round(sx * 1e6, 2), round(sy * 1e6, 2)],
                    "etd_stats": _img_stats(im_e),
                    "bse_stats": _img_stats(im_b),
                    "grating_pitch_est_nm": round(mg_val * 1e9, 2),
                    "grating_duty_est": round(float(mg_diag.get("duty", 0.0)), 4),
                    "spiral_pitch_est_um": round(ms_val * 1e6, 3),
                })

            grating_meas: list[dict[str, Any]] = []
            spiral_meas: list[dict[str, Any]] = []
            cladding_meas: list[dict[str, Any]] = []

            # Grating sweep on left_flare, right_flare, top_right_rect (if present), else top fft_tot ETD
            grat_tags = ("left_flare", "right_flare", "top_right_rect")
            grat_cands = [r for r in region_snaps if r["tag"] in grat_tags]
            if not grat_cands:
                grat_cands = sorted(region_snaps, key=lambda r: r["etd_stats"]["fft_tot"], reverse=True)[:1]
            for g_reg in grat_cands[: (3 if seed == seeds[0] else 2)]:
                gx_m, gy_m = g_reg["stage_um"][0] * 1e-6, g_reg["stage_um"][1] * 1e-6
                combos_g = (
                    [("etd", 2000, 6000), ("etd", 5000, 3000), ("etd", 5000, 6000), ("etd", 5000, 12000), ("bse", 10000, 6000)]
                    if seed == seeds[0]
                    else [("etd", 5000, 6000), ("bse", 10000, 6000)]
                )
                for det, hv, mag in combos_g:
                    env.set(stageX=gx_m, stageY=gy_m, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag, spot=2)
                    _auto_cb_focus_stig(env)
                    im_g, ro_g = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                    px_g = float(ro_g["pixel"])
                    vp, dp = _safe_measure_grating(im_g, px_g, "pitch")
                    vd, dd = _safe_measure_grating(im_g, px_g, "duty")
                    grating_meas.append({
                        "tag": g_reg["tag"],
                        "det": det,
                        "hv": hv,
                        "mag": mag,
                        "pitch_nm": round(vp * 1e9, 3),
                        "duty": round(vd, 5),
                        "tooth_px": round(float(dd.get("tooth_px", 0.0)), 3),
                        "pitch_px": round(float(dp.get("pitch_px", 0.0)), 3),
                        "angle_deg": round(float(dp.get("angle_deg", 0.0)), 3),
                        **_img_stats(im_g),
                    })
                    if mag == 6000:
                        _save_u16_and_u8(spec_dir / f"s{seed}", f"grat_{g_reg['tag']}_{det}{hv//1000}k_6k", im_g)
                        contact_tiles.append((f"s{seed} {g_reg['tag']} {det} 6k", im_g))

            # Spiral sweep on spiral_heater
            spir_cands = [r for r in region_snaps if r["tag"] == "spiral_heater"] or sorted(
                region_snaps, key=lambda r: r["bse_stats"]["fft_tot"], reverse=True
            )[:1]
            for s_reg in spir_cands[:1]:
                sx_m, sy_m = s_reg["stage_um"][0] * 1e-6, s_reg["stage_um"][1] * 1e-6
                for hv, mag in ((15000, 1500), (20000, 1500), (25000, 500), (25000, 1500), (25000, 3000), (30000, 1500)):
                    if seed != seeds[0] and (hv, mag) not in ((25000, 1500), (25000, 3000)):
                        continue
                    env.set(stageX=sx_m, stageY=sy_m, tilt=0.0, rot=0.0, srot=0.0, detector="bse", hv=hv, mag=mag, spot=4)
                    _auto_cb_focus_stig(env)
                    im_s, ro_s = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                    vs, ds = _safe_measure_periodic(im_s, float(ro_s["pixel"]))
                    spiral_meas.append({
                        "tag": s_reg["tag"],
                        "hv": hv,
                        "mag": mag,
                        "pitch_um": round(vs * 1e6, 4),
                        "pitch_px": round(float(ds.get("pitch_px", 0.0)), 3),
                        **_img_stats(im_s),
                    })
                    if mag == 1500 and hv in (20000, 25000):
                        _save_u16_and_u8(spec_dir / f"s{seed}", f"spiral_bse{hv//1000}k_1500", im_s)
                        contact_tiles.append((f"s{seed} spiral bse{hv//1000}k", im_s))

            # Cladding window tilted sweep on ring_cladding_win and top_right_rect
            clad_cands = [r for r in region_snaps if r["tag"] in ("ring_cladding_win", "top_right_rect")] or region_snaps[:2]
            for c_reg in clad_cands[: (2 if seed == seeds[0] else 1)]:
                cx_m, cy_m = c_reg["stage_um"][0] * 1e-6, c_reg["stage_um"][1] * 1e-6
                for rot_v in ([0.0, 0.5 * math.pi] if seed == seeds[0] else [0.0]):
                    for tilt_v in ([0.50, 0.70, 0.78] if seed == seeds[0] else [0.70]):
                        env.set(stageX=cx_m, stageY=cy_m, rot=rot_v, tilt=tilt_v, srot=0.0, detector="etd", hv=5000, mag=4000, spot=2)
                        _auto_cb_focus_stig(env)
                        im_c, ro_c = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                        stem = f"clad_{c_reg['tag']}_r{int(round(math.degrees(rot_v)))}_t{int(round(math.degrees(tilt_v)))}"
                        _save_u16_and_u8(spec_dir / f"s{seed}", stem, im_c, stem)
                        contact_tiles.append((f"s{seed} {stem}", im_c))
                        cladding_meas.append({
                            "tag": c_reg["tag"],
                            "rot_rad": round(rot_v, 4),
                            "tilt_rad": round(float((ro_c.get("stage") or {}).get("tilt", tilt_v)), 4),
                            "pixel_nm": round(float(ro_c["pixel"]) * 1e9, 4),
                            **_img_stats(im_c),
                        })

            out["seeds"][str(seed)] = {
                "overviews": ov_data,
                "regions_1500": region_snaps,
                "grating": grating_meas,
                "spiral": spiral_meas,
                "cladding_tilted": cladding_meas,
            }
        finally:
            env.close()
            sess.close()

    _make_contact_sheet(spec_dir / "contact_sheet.png", contact_tiles, cols=3)
    return out


# ---------------------------------------------------------------------------
# PROBE 3: ASIC (bond pad size, M1..M4 widths)
# ---------------------------------------------------------------------------

def probe_asic(c: Client, seeds: list[int], out_dir: Path) -> dict[str, Any]:
    print(f"\n=== PROBE 3: asic seeds={seeds} ===", flush=True)
    spec_dir = out_dir / "asic"
    spec_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"seeds": {}}
    contact_tiles: list[tuple[str, np.ndarray]] = []

    for seed in seeds:
        print(f"  [asic] seed={seed}", flush=True)
        sess = _open_sandbox(c, "asic", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align_sandbox(env, 0.0, 0.0)
            ov_info: dict[str, Any] = {}
            img_ov_etd = None
            ro_ov_etd: dict[str, Any] = {}
            for mag_ov in (100, 150):
                for det, hv in (("etd", 4000), ("bse", 25000)):
                    if seed != seeds[0] and mag_ov == 150:
                        continue
                    env.set(stageX=0.0, stageY=0.0, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag_ov, spot=3)
                    _auto_cb_focus_stig(env)
                    im, ro = env.acquire_hq(res="1024x768", dwell=8e-7)
                    stem = f"ov{mag_ov}_{det}{hv // 1000}k"
                    _save_u16_and_u8(spec_dir / f"s{seed}", stem, im, f"asic s{seed} {stem}")
                    contact_tiles.append((f"s{seed} {stem}", im))
                    ov_info[stem] = _img_stats(im)
                    if mag_ov == 100 and det == "etd":
                        img_ov_etd, ro_ov_etd = im, ro

            # Locate peripheral square Al bond pad by scanning top ring (0, +480 um) & left ring (+500 um, 0)
            pad_meas: list[dict[str, Any]] = []
            pad_cands: list[tuple[float, float, float, dict[str, Any]]] = []
            for p_tag, sx_ring, sy_ring in (("top_ring", 0.0, 480e-6), ("left_ring", 500e-6, 0.0)):
                env.set(stageX=sx_ring, stageY=sy_ring, tilt=0.0, rot=0.0, srot=0.0, detector="bse", hv=25000, mag=150, spot=3)
                _auto_cb_focus_stig(env)
                im_ring, ro_ring = env.acquire_hq(res="1024x768", dwell=8e-7)
                if seed == seeds[0]:
                    _save_u16_and_u8(spec_dir / f"s{seed}", f"pad_{p_tag}_150_bse", im_ring, f"s{seed} {p_tag}")
                    contact_tiles.append((f"s{seed} {p_tag}", im_ring))
                u8_b = _to_u8(im_ring)
                _, bw_p = cv2.threshold(u8_b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                n_l, _, st_p, ct_p = cv2.connectedComponentsWithStats(bw_p)
                px_r = float(ro_ring["pixel"])
                for lbl in range(1, n_l):
                    x, y, bx, by, area = [int(v) for v in st_p[lbl]]
                    if x <= 6 or y <= 6 or x + bx >= 1018 or y + by >= 762:
                        continue
                    w_um = bx * px_r * 1e6
                    h_um = by * px_r * 1e6
                    fill = float(area) / max(float(bx * by), 1.0)
                    # Real Al bond pads are ~40-100 um square with high fill
                    if 35.0 <= w_um <= 120.0 and 35.0 <= h_um <= 120.0 and 0.78 <= bx / max(by, 1) <= 1.28 and fill >= 0.75:
                        pad_cands.append((float(area), float(ct_p[lbl][0]), float(ct_p[lbl][1]), ro_ring))
            pad_cands.sort(key=lambda item: item[0], reverse=True)
            if pad_cands:
                _, pu, pv, ro_pad_src = pad_cands[0]
                px_m_pad, py_m_pad = _stage_xy_of_px(ro_pad_src, pu, pv)
                for hv in ([15000, 20000, 25000, 30000] if seed == seeds[0] else [25000]):
                    for mag in ([800, 1200, 1500] if seed == seeds[0] else [1200]):
                        if seed == seeds[0] and hv != 25000 and mag != 1200:
                            continue
                        env.set(stageX=px_m_pad, stageY=py_m_pad, tilt=0.0, rot=0.0, srot=0.0, detector="bse", hv=hv, mag=mag, spot=4)
                        _auto_cb_focus_stig(env)
                        im_p, ro_p = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                        mpad = measure_bond_pad(im_p, float(ro_p["pixel"]))
                        px_s = float(ro_p["pixel"])
                        norm_p = _to_norm(im_p)
                        px_prof = norm_p[256:512, :].mean(axis=0)
                        rx, fx = _find_subpixel_edges(px_prof, min_prominence_frac=0.14, min_distance=10)
                        inner_x = (fx[0] - rx[-1]) * px_s * 1e6 if (rx and fx and fx[0] > rx[-1]) else 0.0
                        pad_meas.append({
                            "stage_um": [round(px_m_pad * 1e6, 2), round(py_m_pad * 1e6, 2)],
                            "hv": hv,
                            "mag": mag,
                            "outer_x_um": round(float(mpad.diagnostics.get("side_x_px", 0.0)) * px_s * 1e6, 3),
                            "outer_y_um": round(float(mpad.diagnostics.get("side_y_px", 0.0)) * px_s * 1e6, 3),
                            "outer_mean_um": round(mpad.value * 1e6, 3),
                            "rx_count": len(rx),
                            "fx_count": len(fx),
                            "inner_x_um": round(inner_x, 3),
                            **_img_stats(im_p),
                        })
                        if mag == 1200 and hv == 25000:
                            _save_u16_and_u8(spec_dir / f"s{seed}", "pad_bse25k_1200", im_p, f"s{seed} pad 25k 1200")
                            contact_tiles.append((f"s{seed} pad 25k 1200", im_p))

            # Locate stepped passivation window from ov100_etd4k & measure M1..M4 bands
            band_meas: dict[str, Any] = {}
            if img_ov_etd is not None:
                wx, wy, wbx, wby = find_asic_stepped_window(img_ov_etd)
                wcx_m, wcy_m = _stage_xy_of_px(ro_ov_etd, wx + 0.5 * wbx, wy + 0.5 * wby)
                env.set(stageX=wcx_m, stageY=wcy_m, tilt=0.0, rot=0.0, srot=0.0, detector="etd", hv=4000, mag=250, spot=2)
                _auto_cb_focus_stig(env)
                im_win_etd, ro_win_etd = env.acquire_hq(res="1024x768", dwell=1.0e-6)
                env.set(detector="bse", hv=20000, mag=250, spot=3)
                _auto_cb_focus_stig(env)
                im_win_bse, _ = env.acquire_hq(res="1024x768", dwell=1.0e-6)
                _save_u16_and_u8(spec_dir / f"s{seed}", "stepwin_250_etd4k", im_win_etd, f"s{seed} win etd4k")
                _save_u16_and_u8(spec_dir / f"s{seed}", "stepwin_250_bse20k", im_win_bse, f"s{seed} win bse20k")
                contact_tiles.append((f"s{seed} stepwin etd4k", im_win_etd))
                contact_tiles.append((f"s{seed} stepwin bse20k", im_win_bse))

                b_m3, sc_m3, marg_m3 = locate_asic_layer_band_with_margin(im_win_etd, "M3")
                b_m4, sc_m4, marg_m4 = locate_asic_layer_band_with_margin(im_win_etd, "M4")
                m3_w = b_m3[2] - b_m3[0]
                m4_w = b_m4[2] - b_m4[0]
                s_est = 0.5 * (m3_w + m4_w)
                m1_cx = b_m3[0] - 1.5 * s_est
                m2_cx = b_m3[0] - 0.5 * s_est
                m3_cx = 0.5 * (b_m3[0] + b_m3[2])
                m4_cx = 0.5 * (b_m4[0] + b_m4[2])
                band_cy = 0.5 * (b_m3[1] + b_m3[3])

                band_meas["window_center_um"] = [round(wcx_m * 1e6, 2), round(wcy_m * 1e6, 2)]
                band_meas["m3_bbox_px"] = list(b_m3)
                band_meas["m4_bbox_px"] = list(b_m4)
                band_meas["m3_mf"] = [round(sc_m3, 3), round(marg_m3, 3)]
                band_meas["m4_mf"] = [round(sc_m4, 3), round(marg_m4, 3)]
                band_meas["layers"] = {}

                for lname, lcx in (("M1", m1_cx), ("M2", m2_cx), ("M3", m3_cx), ("M4", m4_cx)):
                    lx_m, ly_m = _stage_xy_of_px(ro_win_etd, lcx, band_cy)
                    layer_recs: list[dict[str, Any]] = []
                    combos_l = (
                        [("etd", 2000, 10000), ("etd", 4000, 5000), ("etd", 4000, 10000), ("etd", 4000, 20000), ("bse", 15000, 10000), ("bse", 25000, 10000)]
                        if seed == seeds[0]
                        else [("etd", 4000, 10000), ("bse", 20000, 10000)]
                    )
                    for det, hv, mag in combos_l:
                        env.set(stageX=lx_m, stageY=ly_m, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag, spot=2)
                        _auto_cb_focus_stig(env)
                        im_l, ro_l = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                        px_l = float(ro_l["pixel"])
                        norm_l = _to_norm(im_l)
                        gx_e = float(np.mean(np.abs(cv2.Sobel(norm_l, cv2.CV_32F, 1, 0, ksize=3))))
                        gy_e = float(np.mean(np.abs(cv2.Sobel(norm_l, cv2.CV_32F, 0, 1, ksize=3))))
                        if gy_e > gx_e:
                            prof = np.median(norm_l[:, 384:640], axis=1)
                            orient = "HORIZ"
                        else:
                            prof = np.median(norm_l[256:512, :], axis=0)
                            orient = "VERT"
                        ev = _profile_edge_variants(prof)
                        layer_recs.append({
                            "det": det,
                            "hv": hv,
                            "mag": mag,
                            "orient": orient,
                            "gx": round(gx_e, 4),
                            "gy": round(gy_e, 4),
                            "w_50_um": round(ev["bright_50_med_px"] * px_l * 1e6, 4),
                            "w_grad_um": round(ev["bright_grad_med_px"] * px_l * 1e6, 4),
                            "pitch_50_um": round(ev["pitch1_50_px"] * px_l * 1e6, 4),
                            "n_wires": ev["n_bright_50"],
                            **_img_stats(im_l),
                        })
                        if (det == "etd" and hv == 4000 and mag == 10000) or (seed == seeds[0] and det == "bse" and hv == 25000 and mag == 10000):
                            _save_u16_and_u8(spec_dir / f"s{seed}", f"{lname}_{det}{hv//1000}k_10k", im_l, f"s{seed} {lname} {det}{hv//1000}k 10k")
                            contact_tiles.append((f"s{seed} {lname} {det}{hv//1000}k", im_l))
                    band_meas["layers"][lname] = {"stage_um": [round(lx_m * 1e6, 2), round(ly_m * 1e6, 2)], "recs": layer_recs}

            out["seeds"][str(seed)] = {
                "overviews": ov_info,
                "bond_pad": pad_meas,
                "stepped_window": band_meas,
            }
        finally:
            env.close()
            sess.close()

    _make_contact_sheet(spec_dir / "contact_sheet.png", contact_tiles, cols=3)
    return out


# ---------------------------------------------------------------------------
# PROBE 4: METALENS (lens diameter, lattice period, pillar top diameter)
# ---------------------------------------------------------------------------

def _measure_radial_pillar_features(img_u16: np.ndarray, pixel_m: float) -> dict[str, Any]:
    """Extract folded unit-cell radial profile and all candidate pillar diameters."""
    c0, px, py, cnt = _lattice_period_and_fold(img_u16.astype(np.float32), out_size=140)
    c0_center = 0.5 * 139.0
    r_max = max(16, min(68, int(0.49 * min(px, py))))
    rs = np.arange(0.0, float(r_max), 0.5)
    th = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float32)[:, None]
    rr_grid = rs[None, :].astype(np.float32)
    map_x = (c0_center + rr_grid * np.cos(th)).astype(np.float32)
    map_y = (c0_center + rr_grid * np.sin(th)).astype(np.float32)
    rad_map = cv2.remap(c0.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR).astype(np.float64)
    rad_prof = rad_map.mean(axis=0)
    rps = cv2.GaussianBlur(rad_prof.reshape(1, -1).astype(np.float32), (0, 0), 0.8).ravel().astype(np.float64)

    lo_in = max(2, int(0.15 * len(rs)))
    pk_start = max(lo_in + 1, int(0.20 * len(rs)))
    pk_end = max(pk_start + 1, min(len(rs) - 2, int(0.88 * len(rs))))
    pk_idx = pk_start + int(np.argmax(rps[pk_start:pk_end]))
    dr = np.gradient(rps, 0.5)
    in_idx = lo_in + int(np.argmax(dr[lo_in : pk_idx + 1]))
    out_idx = pk_idx + int(np.argmin(dr[pk_idx:]))

    r_inner_grad = float(rs[0]) + 0.5 * _subpixel_peak_1d(dr, in_idx)
    r_peak = float(rs[0]) + 0.5 * _subpixel_peak_1d(rps, pk_idx)
    r_outer_grad = float(rs[0]) + 0.5 * _subpixel_peak_1d(-dr, out_idx)

    # 50% crossing on outer slope
    pk_val = float(rps[pk_idx])
    min_out = float(np.min(rps[pk_idx:]))
    half_out = min_out + 0.5 * (pk_val - min_out)
    r_outer_50 = r_outer_grad
    for k in range(pk_idx, len(rps) - 1):
        if rps[k] >= half_out >= rps[k + 1]:
            dv = rps[k + 1] - rps[k]
            if abs(dv) > 1e-9:
                r_outer_50 = float(rs[k] + (half_out - rps[k]) / dv * 0.5)
            break

    # 50% crossing on inner slope (between core and peak)
    core_val = float(np.mean(rps[: max(4, int(0.12 * len(rs)))]))
    half_in = core_val + 0.5 * (pk_val - core_val)
    r_inner_50 = r_inner_grad
    for k in range(0, pk_idx):
        if rps[k] <= half_in <= rps[k + 1]:
            dv = rps[k + 1] - rps[k]
            if abs(dv) > 1e-9:
                r_inner_50 = float(rs[k] + (half_in - rps[k]) / dv * 0.5)
            break

    return {
        "folds": cnt,
        "period_x_nm": round(px * pixel_m * 1e9, 2),
        "period_y_nm": round(py * pixel_m * 1e9, 2),
        "d_inner_grad_nm": round(2.0 * r_inner_grad * pixel_m * 1e9, 2),
        "d_inner_50_nm": round(2.0 * r_inner_50 * pixel_m * 1e9, 2),
        "d_peak_nm": round(2.0 * r_peak * pixel_m * 1e9, 2),
        "d_outer_50_nm": round(2.0 * r_outer_50 * pixel_m * 1e9, 2),
        "d_outer_grad_nm": round(2.0 * r_outer_grad * pixel_m * 1e9, 2),
        "core_val": round(core_val, 1),
        "pk_val": round(pk_val, 1),
        "min_out": round(min_out, 1),
    }


def probe_metalens(c: Client, seeds: list[int], out_dir: Path, det_opts: list[str]) -> dict[str, Any]:
    print(f"\n=== PROBE 4: metalens seeds={seeds} ===", flush=True)
    spec_dir = out_dir / "metalens"
    spec_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"seeds": {}}
    contact_tiles: list[tuple[str, np.ndarray]] = []
    avail_dets = [d for d in ("etd", "bse", "inlens") if d in det_opts] or ["etd"]

    for seed in seeds:
        print(f"  [metalens] seed={seed}", flush=True)
        sess = _open_sandbox(c, "metalens", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align_sandbox(env, 0.0, 0.0)
            ov_meas: list[dict[str, Any]] = []
            best_disk_center = (0.0, 0.0)
            best_disk_r_m = 50e-6
            best_test_xy = (100e-6, 0.0)

            for mag_ov in (140, 180):
                for det, hv in (("etd", 4000), ("bse", 15000)):
                    if seed != seeds[0] and mag_ov == 140 and det == "bse":
                        continue
                    env.set(stageX=0.0, stageY=0.0, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag_ov, spot=2)
                    _auto_cb_focus_stig(env)
                    im_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7)
                    px_ov = float(ro_ov["pixel"])
                    _, dcx, dcy, dr_px = segment_metalens_disk(im_ov)
                    mc = measure_circle_diameter(im_ov, px_ov)
                    tx_c, ty_c, box_t = find_metalens_test_area(im_ov)
                    disk_cx_m, disk_cy_m = _stage_xy_of_px(ro_ov, dcx, dcy)
                    test_cx_m, test_cy_m = _stage_xy_of_px(ro_ov, tx_c, ty_c)
                    if mag_ov == 180 and det == "etd":
                        best_disk_center = (disk_cx_m, disk_cy_m)
                        best_disk_r_m = dr_px * px_ov
                        best_test_xy = (test_cx_m, test_cy_m)
                    ov_meas.append({
                        "mag": mag_ov,
                        "det": det,
                        "hv": hv,
                        "disk_center_um": [round(disk_cx_m * 1e6, 2), round(disk_cy_m * 1e6, 2)],
                        "seg_diam_um": round(2.0 * dr_px * px_ov * 1e6, 3),
                        "metrology_circle_diam_um": round(mc.value * 1e6, 3),
                        "test_area_um": [round(test_cx_m * 1e6, 2), round(test_cy_m * 1e6, 2)],
                        "test_box_px": list(box_t),
                        **_img_stats(im_ov),
                    })
                    if mag_ov == 180:
                        _save_u16_and_u8(spec_dir / f"s{seed}", f"ov180_{det}", im_ov, f"s{seed} ov180 {det}")
                        contact_tiles.append((f"s{seed} ov180 {det}", im_ov))

            # High-mag N/S/E/W rim check on seed[0]
            rim_meas: dict[str, Any] = {}
            if seed == seeds[0]:
                dcx_m, dcy_m = best_disk_center
                rim_edges: dict[str, float] = {}
                for rname, dx_dir, dy_dir in (("E", 1.0, 0.0), ("W", -1.0, 0.0), ("S", 0.0, 1.0), ("N", 0.0, -1.0)):
                    sx_r = dcx_m + dx_dir * best_disk_r_m
                    sy_r = dcy_m + dy_dir * best_disk_r_m
                    env.set(stageX=sx_r, stageY=sy_r, tilt=0.0, rot=0.0, srot=0.0, detector="etd", hv=4000, mag=1500, spot=2)
                    _auto_cb_focus_stig(env)
                    im_r, ro_r = env.acquire_hq(res="1024x768", dwell=1.0e-6)
                    px_r = float(ro_r["pixel"])
                    # Envelope gradient edge in central strip
                    norm_r = _to_norm(im_r)
                    gx_r = np.abs(cv2.Sobel(norm_r, cv2.CV_32F, 1, 0, ksize=3))
                    gy_r = np.abs(cv2.Sobel(norm_r, cv2.CV_32F, 0, 1, ksize=3))
                    env_r = cv2.GaussianBlur(np.hypot(gx_r, gy_r), (0, 0), 3.0)
                    if rname in ("E", "W"):
                        prof = env_r[256:512, :].mean(axis=0)
                        dr_1d = np.gradient(prof)
                        idx_e = int(np.argmin(dr_1d) if rname == "E" else np.argmax(dr_1d))
                        edge_px = _subpixel_peak_1d(-dr_1d if rname == "E" else dr_1d, idx_e)
                        ex_m, _ = _stage_xy_of_px(ro_r, edge_px, 384.0)
                        rim_edges[rname] = ex_m
                    else:
                        prof = env_r[:, 384:640].mean(axis=1)
                        dr_1d = np.gradient(prof)
                        idx_e = int(np.argmin(dr_1d) if rname == "S" else np.argmax(dr_1d))
                        edge_px = _subpixel_peak_1d(-dr_1d if rname == "S" else dr_1d, idx_e)
                        _, ey_m = _stage_xy_of_px(ro_r, 512.0, edge_px)
                        rim_edges[rname] = ey_m
                    _save_u16_and_u8(spec_dir / f"s{seed}", f"rim_{rname}_1500", im_r, f"rim {rname} 1500x")
                rim_meas = {
                    "ew_diam_um": round(abs(rim_edges["E"] - rim_edges["W"]) * 1e6, 3),
                    "ns_diam_um": round(abs(rim_edges["S"] - rim_edges["N"]) * 1e6, 3),
                }

            # Test lattice: period & pillar diameter sweep
            tx_m, ty_m = best_test_xy
            lat_combos = [
                ("etd", 1500, 10000, 1),
                ("etd", 3000, 10000, 2),
                ("etd", 5000, 5000, 2),
                ("etd", 5000, 10000, 2),
                ("etd", 5000, 20000, 1),
                ("etd", 5000, 30000, 1),
                ("etd", 10000, 20000, 1),
                ("bse", 5000, 20000, 2),
            ]
            if "inlens" in avail_dets:
                lat_combos.append(("inlens", 3000, 20000, 1))
            if seed != seeds[0]:
                lat_combos = [("etd", 3000, 10000, 2), ("etd", 5000, 20000, 1), ("etd", 10000, 20000, 1)]

            lat_meas: list[dict[str, Any]] = []
            for det, hv, mag, sp in lat_combos:
                # Offset slightly each run to avoid charging/damage if any
                env.set(stageX=tx_m, stageY=ty_m, tilt=0.0, rot=0.0, srot=0.0, detector=det, hv=hv, mag=mag, spot=sp)
                _auto_cb_focus_stig(env)
                im_l, ro_l = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_l = float(ro_l["pixel"])
                m_per = measure_lattice_period(im_l, px_l)
                m_pil = measure_pillar_diameter(im_l, px_l)
                rad_feats = _measure_radial_pillar_features(im_l, px_l)
                lat_meas.append({
                    "det": det,
                    "hv": hv,
                    "mag": mag,
                    "spot": sp,
                    "pixel_nm": round(px_l * 1e9, 4),
                    "fft2_period_nm": round(m_per.value * 1e9, 2),
                    "cur_pillar_d_nm": round(m_pil.value * 1e9, 2),
                    "folded": rad_feats,
                    **_img_stats(im_l),
                })
                if seed == seeds[0] and mag in (10000, 20000, 30000) and det in ("etd", "inlens"):
                    stem = f"lat_{det}_{hv}v_{mag}x"
                    _save_u16_and_u8(spec_dir / f"s{seed}", stem, im_l, f"s{seed} {stem}")
                    contact_tiles.append((f"s{seed} {stem}", im_l))

            # Tilted lattice check on seed[0] for direct 3D top vs base visualization
            if seed == seeds[0]:
                env.set(stageX=tx_m, stageY=ty_m, tilt=0.50, rot=0.0, srot=0.0, detector="etd", hv=3000, mag=20000, spot=1)
                _auto_cb_focus_stig(env)
                im_lt, _ = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                _save_u16_and_u8(spec_dir / f"s{seed}", "lat_tilted_050_20k", im_lt, f"s{seed} tilted 0.5rad 20kx")
                contact_tiles.append((f"s{seed} lat tilted 0.5rad", im_lt))

            out["seeds"][str(seed)] = {
                "overviews": ov_meas,
                "rim_check": rim_meas,
                "lattice": lat_meas,
            }
        finally:
            env.close()
            sess.close()

    _make_contact_sheet(spec_dir / "contact_sheet.png", contact_tiles, cols=3)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Stage 1 unscored Challenge 3.3 sandbox reconnaissance")
    p.add_argument("--specimens", default="soimems,photonic,asic,metalens")
    p.add_argument("--seeds", default="7,42,101")
    p.add_argument("--out", default="runs/c33_sandbox_probe")
    p.add_argument("--probe0-only", action="store_true")
    p.add_argument("--skip-probe0", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report: dict[str, Any] = json.loads(report_path.read_text()) if report_path.exists() else {}

    sec = EnvSecrets.from_env()
    if not sec.semtwin_url or not sec.semtwin_key:
        raise RuntimeError("SEMTWIN_URL and SEMTWIN_KEY must be set in .env")

    specimens = [s.strip() for s in args.specimens.split(",") if s.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    c = _make_client(sec)
    try:
        if not args.skip_probe0:
            report["probe0"] = run_probe0(c, out_dir)
            report_path.write_text(json.dumps(report, indent=2))
            if args.probe0_only:
                return 0

        schema_path = out_dir / "schema.json"
        det_opts = ["etd", "bse"]
        if schema_path.exists():
            sc = json.loads(schema_path.read_text())
            det_opts = next((ctl.get("options", det_opts) for ctl in sc.get("controls", []) if ctl["key"] == "detector"), det_opts)

        for sp in specimens:
            if sp == "soimems":
                report["soimems"] = probe_soimems(c, seeds, out_dir)
            elif sp == "photonic":
                report["photonic"] = probe_photonic(c, seeds, out_dir)
            elif sp == "asic":
                report["asic"] = probe_asic(c, seeds, out_dir)
            elif sp == "metalens":
                report["metalens"] = probe_metalens(c, seeds, out_dir, det_opts)
            report_path.write_text(json.dumps(report, indent=2))

        open_sessions = [s.id for s in c.sessions()]
        report["open_sessions_after"] = open_sessions
        report_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved {report_path} | open_sessions_after={open_sessions}", flush=True)
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
