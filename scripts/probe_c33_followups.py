"""Stage 1 targeted follow-ups for Challenge 3.3 (ASIC bond pad, photonic spiral/cladding/grating, MEMS tilt)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
from scipy.signal import find_peaks
from semtwin import Client, TwinError

from sem_agent.alignment import compute_sharpness, fft_sharpness
from sem_agent.config import EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta
from sem_agent.perception.defect_detectors import find_mems_comb_banks_checked
from sem_agent.perception.metrology import (
    _find_subpixel_edges,
    _pair_alternating_edges,
    _to_norm,
    _to_u8,
    measure_grating,
    measure_periodic_pitch,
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
    import time
    for _ in range(6):
        try:
            return c.session(specimen=specimen, seed=seed)
        except TwinError as exc:
            if exc.status in (429, 503):
                time.sleep(min(float(exc.retry_after or 5.0), 15.0))
            else:
                raise
    raise RuntimeError(f"Could not open sandbox for {specimen} seed={seed}")


def _safe_act(env: SEMEnvWrapper, *names: str) -> None:
    for name in names:
        if name in env.allowed_actions:
            try:
                env.act(name)
            except TwinError:
                pass


def _auto_align(env: SEMEnvWrapper) -> None:
    env.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0)
    _safe_act(env, "autoSource", "autoLens", "autoStigCentre", "autoCB", "autoFocus", "autoStig")


def _unclipped_cb(env: SEMEnvWrapper, max_iters: int = 2) -> None:
    for _ in range(max_iters):
        cur, _ = env.acquire_fast(res="512x384", dwell=4e-7)
        p1, p50, p99 = np.percentile(cur, (1.0, 50.0, 99.0))
        sat_lo = float(np.mean(cur <= 50))
        sat_hi = float(np.mean(cur >= 65400))
        span = max(float(p99 - p1), 1.0)
        if 18000.0 <= p50 <= 42000.0 and 22000.0 <= span <= 52000.0 and sat_lo < 0.005 and sat_hi < 0.005:
            break
        br = float(env._last_controls.get("brightness", 0.0))
        ct = float(env._last_controls.get("contrast", 50.0))
        d_br = ((30000.0 - p50) / 65535.0) * 55.0
        scale = float(np.clip(36000.0 / span, 0.45, 1.8))
        if sat_hi >= 0.005:
            d_br -= 6.0
            scale = min(scale, 0.85)
        env.set(
            brightness=float(np.clip(br + d_br, -50.0, 50.0)),
            contrast=float(np.clip(ct * scale, 10.0, 90.0)),
        )


def _save_pair(out_dir: Path, stem: str, img_u16: np.ndarray, label: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_u16.png"), img_u16)
    u8 = _to_u8(img_u16)
    rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if label:
        cv2.putText(rgb, label[:80], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{stem}_u8.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _contact_sheet(out_path: Path, tiles: list[tuple[str, np.ndarray]], cols: int = 3) -> None:
    if not tiles:
        return
    tw, th = 400, 300
    rows = math.ceil(len(tiles) / cols)
    cells = []
    for title, im in tiles:
        u8 = _to_u8(im) if im.dtype == np.uint16 else im
        rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB) if u8.ndim == 2 else u8.copy()
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(rgb, title[:48], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
        cells.append(rgb)
    while len(cells) < rows * cols:
        cells.append(np.zeros((th, tw, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def _stage_xy(ro: dict[str, Any], u: float, v: float, srot: float = 0.0, tilt: float = 0.0) -> tuple[float, float]:
    st = ro.get("stage") or {}
    dx, dy = pixel_to_stage_delta(u - 512.0, v - 384.0, float(ro["pixel"]), srot=srot, tilt=tilt)
    return float(st.get("x", 0.0)) + dx, float(st.get("y", 0.0)) + dy


def followup_asic_pad(c: Client, out_dir: Path) -> dict[str, Any]:
    print("\n=== FOLLOW-UP A: ASIC peripheral bond pad (seeds 7, 42, 101) ===", flush=True)
    res: dict[str, Any] = {}
    tiles: list[tuple[str, np.ndarray]] = []
    fdir = out_dir / "asic_pad"

    for seed in (7, 42, 101):
        sess = _open_sandbox(c, "asic", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align(env)
            env.set(stageX=0.0, stageY=480e-6, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=25000, mag=150, spot=3)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_r, ro_r = env.acquire_hq(res="1024x768", dwell=8e-7)
            u8 = _to_u8(im_r)
            _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bw_open = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
            n_l, _, st_p, ct_p = cv2.connectedComponentsWithStats(bw_open)
            px_r = float(ro_r["pixel"])
            cands = []
            for lbl in range(1, n_l):
                x, y, bx, by, area = [int(v) for v in st_p[lbl]]
                if x <= 8 or y <= 8 or x + bx >= 1016 or y + by >= 760:
                    continue
                w_um = bx * px_r * 1e6
                h_um = by * px_r * 1e6
                fill = float(area) / max(float(bx * by), 1.0)
                if 35.0 <= w_um <= 130.0 and 35.0 <= h_um <= 130.0 and 0.78 <= bx / max(by, 1) <= 1.28 and fill >= 0.75:
                    cx, cy = float(ct_p[lbl][0]), float(ct_p[lbl][1])
                    dist = math.hypot(cx - 512.0, cy - 384.0)
                    cands.append((dist, cx, cy, w_um, h_um))
            cands.sort(key=lambda t: t[0])
            if not cands:
                res[str(seed)] = {"found": False}
                continue
            _, pu, pv, est_w, est_h = cands[0]
            px_m, py_m = _stage_xy(ro_r, pu, pv)

            combos = (
                [("etd", 4000, 1000), ("bse", 15000, 1000), ("bse", 20000, 1000), ("bse", 25000, 1000), ("bse", 30000, 1000)]
                if seed == 7
                else [("etd", 4000, 1000), ("bse", 25000, 1000), ("bse", 30000, 1000)]
            )
            recs: list[dict[str, Any]] = []
            for det, hv, mag in combos:
                env.set(stageX=px_m, stageY=py_m, rot=0.0, srot=0.0, tilt=0.0, detector=det, hv=hv, mag=mag, spot=3 if det == "etd" else 4)
                _safe_act(env, "autoCB", "autoFocus", "autoStig")
                _unclipped_cb(env)
                im_p, ro_p = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_p = float(ro_p["pixel"])
                norm = _to_norm(im_p)
                # Horizontal profile through upper-mid pad (avoid bottom feed trace!)
                prof_x = np.median(norm[300:420, :], axis=0)
                # Vertical profile across left & right off-center strips (avoid center feed trace!)
                prof_y_l = np.median(norm[:, 320:420], axis=1)
                prof_y_r = np.median(norm[:, 600:700], axis=1)
                rx, fx = _find_subpixel_edges(prof_x, min_prominence_frac=0.14, min_distance=15)
                ryl, fyl = _find_subpixel_edges(prof_y_l, min_prominence_frac=0.14, min_distance=15)
                ryr, fyr = _find_subpixel_edges(prof_y_r, min_prominence_frac=0.14, min_distance=15)
                sx_um = (max(fx) - min(rx)) * px_p * 1e6 if (rx and fx and max(fx) > min(rx)) else 0.0
                syl_um = (max(fyl) - min(ryl)) * px_p * 1e6 if (ryl and fyl and max(fyl) > min(ryl)) else 0.0
                syr_um = (max(fyr) - min(ryr)) * px_p * 1e6 if (ryr and fyr and max(fyr) > min(ryr)) else 0.0
                recs.append({
                    "det": det,
                    "hv": hv,
                    "mag": mag,
                    "side_x_um": round(sx_um, 3),
                    "side_y_left_um": round(syl_um, 3),
                    "side_y_right_um": round(syr_um, 3),
                    "sat_hi": round(float(np.mean(im_p >= 65400)), 5),
                    "p1": float(np.percentile(im_p, 1.0)),
                    "p99": float(np.percentile(im_p, 99.0)),
                })
                stem = f"s{seed}_{det}_{hv//1000}k"
                _save_pair(fdir, stem, im_p, f"pad s{seed} {det} {hv//1000}k x={sx_um:.2f} y={0.5*(syl_um+syr_um):.2f}")
                tiles.append((f"s{seed} {det}{hv//1000}k x={sx_um:.2f}", im_p))

            res[str(seed)] = {"stage_um": [round(px_m * 1e6, 2), round(py_m * 1e6, 2)], "est_um": [round(est_w, 2), round(est_h, 2)], "recs": recs}
            print(f"  [pad s{seed}]", recs, flush=True)
        finally:
            env.close()
            sess.close()

    _contact_sheet(fdir / "contact_sheet.png", tiles, cols=3)
    return res


def followup_photonic(c: Client, out_dir: Path) -> dict[str, Any]:
    print("\n=== FOLLOW-UP B: Photonic spiral center, cladding window & grating (seeds 7, 42, 101) ===", flush=True)
    res: dict[str, Any] = {}
    tiles: list[tuple[str, np.ndarray]] = []
    fdir = out_dir / "photonic_fu"

    for seed in (7, 42, 101):
        sess = _open_sandbox(c, "photonic", seed)
        env = SEMEnvWrapper(sess)
        try:
            _auto_align(env)
            env.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=25000, mag=100, spot=3)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_b100, ro_b100 = env.acquire_hq(res="1024x768", dwell=8e-7)

            env.set(detector="etd", hv=5000, mag=150, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_e150, ro_e150 = env.acquire_hq(res="1024x768", dwell=8e-7)

            # 1) Buried spiral center: find the vertical serpentine heater bbox in ov100_bse (center x in 380..640, y in 180..440)
            u8_b = _to_u8(im_b100)
            roi_h = u8_b[180:460, 380:660]
            _, bw_h = cv2.threshold(cv2.GaussianBlur(roi_h, (9, 9), 2.0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ys_h, xs_h = np.where(bw_h > 0)
            sp_cx_px = 380.0 + float(np.mean(xs_h)) if len(xs_h) else 520.0
            sp_cy_px = 180.0 + float(np.mean(ys_h)) if len(ys_h) else 310.0
            sp_x_m, sp_y_m = _stage_xy(ro_b100, sp_cx_px, sp_cy_px)

            spiral_recs = []
            # Sample both center and +28 um X offset (concentric arcs away from heater vertical bar if needed)
            sp_combos = (
                [(0.0, 20000, 1200), (0.0, 25000, 1200), (0.0, 25000, 2000), (0.0, 25000, 3000), (0.0, 30000, 2000), (22e-6, 25000, 2000)]
                if seed == 7
                else [(0.0, 25000, 1200), (0.0, 25000, 2000), (22e-6, 25000, 2000)]
            )
            for dx_off, hv, mag in sp_combos:
                env.set(stageX=sp_x_m + dx_off, stageY=sp_y_m, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=hv, mag=mag, spot=3)
                _safe_act(env, "autoCB", "autoFocus", "autoStig")
                _unclipped_cb(env)
                im_sp, ro_sp = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_sp = float(ro_sp["pixel"])
                try:
                    mp = measure_periodic_pitch(im_sp, px_sp)
                    fft_p = float(mp.value) * 1e6
                except Exception:
                    fft_p = 0.0
                # Also 1D radial/vertical spacing between adjacent arcs (suppressing bright vertical heater bars!)
                arr_s = im_sp.astype(np.float32)
                col_med = np.median(arr_s, axis=0)
                # Columns without bright heater metal have lower median intensity
                bg_cols = np.where(col_med < float(np.percentile(col_med, 65.0)))[0]
                arc_pitch_um = 0.0
                if len(bg_cols) >= 40:
                    # Take median of a contiguous strip of non-metal columns
                    runs = np.split(bg_cols, np.where(np.diff(bg_cols) > 2)[0] + 1)
                    longest = max(runs, key=len)
                    if len(longest) >= 15:
                        prof_v = np.mean(arr_s[:, longest[3:-3]], axis=1) if len(longest) > 8 else np.mean(arr_s[:, longest], axis=1)
                        prof_v = prof_v - cv2.GaussianBlur(prof_v.reshape(-1, 1), (1, 31), 8.0).ravel()
                        pks, _ = find_peaks(prof_v, prominence=max(float(np.std(prof_v)) * 0.6, 50.0), distance=6)
                        if len(pks) >= 3:
                            arc_pitch_um = float(np.median(np.diff(pks))) * px_sp * 1e6
                spiral_recs.append({
                    "dx_um": round(dx_off * 1e6, 1),
                    "hv": hv,
                    "mag": mag,
                    "fft2_um": round(fft_p, 4),
                    "arc_1d_um": round(arc_pitch_um, 4),
                    "sat_hi": round(float(np.mean(im_sp >= 65400)), 5),
                })
                stem = f"s{seed}_sp_dx{int(dx_off*1e6)}_{hv//1000}k_{mag}"
                _save_pair(fdir, stem, im_sp, f"s{seed} sp {hv//1000}k {mag}x arc={arc_pitch_um:.3f}")
                tiles.append((f"s{seed} sp {hv//1000}k {mag}x", im_sp))

            # 2) Cladding window: find ring/cladding window in ov150_etd (y in 420..720, x in 460..820)
            f_e = _to_u8(im_e150).astype(np.float32) / 255.0
            ge = np.abs(cv2.Sobel(f_e, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(f_e, cv2.CV_32F, 0, 1, ksize=3))
            sub_e = cv2.GaussianBlur(ge[420:720, 460:820], (25, 25), 7.0)
            iy_c, ix_c = np.unravel_index(int(np.argmax(sub_e)), sub_e.shape)
            cw_x_m, cw_y_m = _stage_xy(ro_e150, float(460 + ix_c), float(420 + iy_c))

            # Scout at mag=1200 to find the exact Y of the horizontal upper cladding wall and straight waveguide
            env.set(stageX=cw_x_m, stageY=cw_y_m, rot=0.0, srot=0.0, tilt=0.0, detector="etd", hv=5000, mag=1200, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_cw, ro_cw = env.acquire_hq(res="1024x768", dwell=8e-7)
            _save_pair(fdir, f"s{seed}_cw_1200_flat", im_cw, f"s{seed} cw flat 1200x")
            tiles.append((f"s{seed} cw flat 1200x", im_cw))

            # Find horizontal lines in im_cw via row-averaged intensity/gradient
            norm_cw = _to_norm(im_cw)
            row_gy = np.mean(np.abs(cv2.Sobel(norm_cw, cv2.CV_32F, 0, 1, ksize=3)), axis=1)
            row_gy[:20] = 0.0
            row_gy[-20:] = 0.0
            hpks, _ = find_peaks(row_gy, height=0.30 * float(np.max(row_gy)), distance=15)
            # Pick top-most strong horizontal structure (cladding upper wall / straight waveguide)
            target_v = float(np.mean(hpks[:2])) if len(hpks) >= 2 else (float(hpks[0]) if len(hpks) == 1 else 300.0)
            cw_t_x, cw_t_y = _stage_xy(ro_cw, 512.0, target_v)

            clad_recs = []
            rot_cands = [0.0, math.pi] if seed == 7 else [0.0]
            tilt_cands = [0.50, 0.65, 0.785] if seed == 7 else [0.55, 0.785]
            for rot_v in rot_cands:
                for tilt_v in tilt_cands:
                    env.set(stageX=cw_t_x, stageY=cw_t_y, rot=rot_v, srot=0.0, tilt=tilt_v, detector="etd", hv=5000, mag=3000, spot=2)
                    _safe_act(env, "autoCB", "autoFocus", "autoStig")
                    _unclipped_cb(env)
                    im_cl, ro_cl = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                    stem = f"s{seed}_cw_r{int(round(math.degrees(rot_v)))}_t{int(round(math.degrees(tilt_v)))}"
                    _save_pair(fdir, stem, im_cl, stem)
                    tiles.append((stem, im_cl))
                    clad_recs.append({
                        "rot_deg": round(math.degrees(rot_v), 1),
                        "tilt_rad": round(float((ro_cl.get("stage") or {}).get("tilt", tilt_v)), 4),
                        "pixel_nm": round(float(ro_cl["pixel"]) * 1e9, 4),
                        "sat_hi": round(float(np.mean(im_cl >= 65400)), 5),
                    })

            # 3) Grating coupler check via left_flare -> mag=600 scout -> mag=6000
            f_b100 = im_b100.astype(np.float32)
            sub_lf = cv2.GaussianBlur(f_b100[330:440, 60:260], (9, 9), 2.5)
            iy_lf, ix_lf = np.unravel_index(int(np.argmax(sub_lf)), sub_lf.shape)
            lf_x, lf_y = _stage_xy(ro_b100, float(60 + ix_lf), float(330 + iy_lf))
            # Step 50 um inward toward center where grating teeth sit
            env.set(stageX=lf_x - 35e-6, stageY=lf_y, rot=0.0, srot=0.0, tilt=0.0, detector="etd", hv=5000, mag=600, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_g600, ro_g600 = env.acquire_hq(res="1024x768", dwell=8e-7)
            # Find periodic vertical teeth patch via horizontal gradient energy
            g6_n = _to_norm(im_g600)
            gx6 = cv2.GaussianBlur(np.abs(cv2.Sobel(g6_n, cv2.CV_32F, 1, 0, ksize=3)), (21, 21), 5.0)
            gx6[:40, :] = 0.0
            gx6[-40:, :] = 0.0
            gx6[:, :40] = 0.0
            gx6[:, -40:] = 0.0
            iy_g, ix_g = np.unravel_index(int(np.argmax(gx6)), gx6.shape)
            gx_m, gy_m = _stage_xy(ro_g600, float(ix_g), float(iy_g))

            grat_recs = []
            for det, hv, mag in (("etd", 5000, 6000), ("bse", 10000, 6000)):
                env.set(stageX=gx_m, stageY=gy_m, rot=0.0, srot=0.0, tilt=0.0, detector=det, hv=hv, mag=mag, spot=2)
                _safe_act(env, "autoCB", "autoFocus", "autoStig")
                _unclipped_cb(env)
                im_gh, ro_gh = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_gh = float(ro_gh["pixel"])
                rp = measure_grating(im_gh, px_gh, mode="pitch")
                rd = measure_grating(im_gh, px_gh, mode="duty")
                grat_recs.append({
                    "det": det,
                    "hv": hv,
                    "mag": mag,
                    "pitch_nm": round(rp.value * 1e9, 3),
                    "duty": round(rd.value, 5),
                    "tooth_px": round(float(rd.diagnostics.get("tooth_px", 0.0)), 3),
                    "pitch_px": round(float(rp.diagnostics.get("pitch_px", 0.0)), 3),
                })
                _save_pair(fdir, f"s{seed}_grat_{det}_{mag}", im_gh, f"s{seed} grat {det} p={rp.value*1e9:.1f}nm d={rd.value:.3f}")
                tiles.append((f"s{seed} grat {det} {rp.value*1e9:.1f}nm", im_gh))

            res[str(seed)] = {
                "spiral_center_um": [round(sp_x_m * 1e6, 2), round(sp_y_m * 1e6, 2)],
                "spiral_recs": spiral_recs,
                "cladding_target_um": [round(cw_t_x * 1e6, 2), round(cw_t_y * 1e6, 2)],
                "cladding_recs": clad_recs,
                "grating_stage_um": [round(gx_m * 1e6, 2), round(gy_m * 1e6, 2)],
                "grating_recs": grat_recs,
            }
            print(f"  [photonic s{seed}] spiral={spiral_recs[:2]} grat={grat_recs}", flush=True)
        finally:
            env.close()
            sess.close()

    _contact_sheet(fdir / "contact_sheet.png", tiles, cols=3)
    return res


def followup_soimems_tilt(c: Client, out_dir: Path) -> dict[str, Any]:
    print("\n=== FOLLOW-UP C: soimems tilt height clean isolation (seed 7) ===", flush=True)
    fdir = out_dir / "soimems_tilt"
    tiles: list[tuple[str, np.ndarray]] = []
    sess = _open_sandbox(c, "soimems", 7)
    env = SEMEnvWrapper(sess)
    try:
        _auto_align(env)
        im_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=150, hv=5000, spot=2, detector="etd")
        banks, _ = find_mems_comb_banks_checked(im_ov)
        bx0, by0, bx1, by1 = banks[0]
        cx_m, cy_m = _stage_xy(ro_ov, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))

        # First view finger tips at rot=pi/2, tilt=0.52, mag=1200 to center cleanly on tips + etch holes
        env.set(stageX=cx_m, stageY=cy_m, rot=0.5 * math.pi, srot=0.0, tilt=0.52, detector="etd", hv=5000, mag=1200, spot=2)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        im_sc, ro_sc = env.acquire_hq(res="1024x768", dwell=8e-7)
        _save_pair(fdir, "s7_scout_r90_1200", im_sc, "scout r90 t30 1200x")
        tiles.append(("scout r90 1200x", im_sc))

        recs = []
        for tilt_v in (0.35, 0.50, 0.65, 0.75):
            env.set(stageX=cx_m, stageY=cy_m, rot=0.5 * math.pi, srot=0.0, tilt=tilt_v, detector="etd", hv=5000, mag=2000, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            _unclipped_cb(env)
            im_t, ro_t = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            px_t = float(ro_t["pixel"])
            t_act = float((ro_t.get("stage") or {}).get("tilt", tilt_v))
            sin_t = max(abs(math.sin(t_act)), 0.1)

            # Find rectangular etch holes in bottom half (high contrast dark boxes with top inner sidewall!)
            u8_t = _to_u8(im_t)
            # Etch holes are dark squares surrounded by bright Si floor
            _, bw_dark = cv2.threshold(u8_t, int(np.percentile(u8_t, 28.0)), 255, cv2.THRESH_BINARY_INV)
            bw_dark = cv2.morphologyEx(bw_dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            nl, _, st_l, _ = cv2.connectedComponentsWithStats(bw_dark)
            hole_spans = []
            norm_t = _to_norm(im_t)
            for lbl in range(1, nl):
                x, y, bx, by, area = [int(v) for v in st_l[lbl]]
                if 20 <= bx <= 160 and 15 <= by <= 160 and area > 400 and x > 15 and x + bx < 1009 and y > 25 and y + by < 750:
                    fill = float(area) / max(bx * by, 1)
                    if fill > 0.70:
                        # Measure top sidewall width just above/inside top edge of etch hole
                        strip = norm_t[max(0, y - 28) : min(768, y + by // 2), x + 5 : x + bx - 5].mean(axis=1)
                        # Top bright edge -> inner dark floor edge
                        r_s, f_s = _find_subpixel_edges(strip, min_prominence_frac=0.14, min_distance=3)
                        evs = sorted([(p, "R") for p in r_s] + [(p, "F") for p in f_s], key=lambda e: e[0])
                        # Look for bright rim / step span across top wall
                        if len(f_s) >= 2:
                            hole_spans.append(float(f_s[-1] - f_s[0]))

            stem = f"s7_r90_t{int(round(math.degrees(tilt_v)))}"
            _save_pair(fdir, stem, im_t, f"r90 tilt={t_act:.3f}rad")
            tiles.append((stem, im_t))
            recs.append({
                "tilt_rad": round(t_act, 4),
                "sin_tilt": round(sin_t, 5),
                "pixel_nm": round(px_t * 1e9, 4),
                "n_holes": len(hole_spans),
                "hole_spans_px": [round(v, 2) for v in hole_spans[:8]],
            })

        _contact_sheet(fdir / "contact_sheet.png", tiles, cols=3)
        return {"recs": recs}
    finally:
        env.close()
        sess.close()


def main() -> int:
    out_dir = Path("runs/c33_sandbox_probe/followups")
    out_dir.mkdir(parents=True, exist_ok=True)
    sec = EnvSecrets.from_env()
    c = _make_client(sec)
    try:
        report = {
            "asic_pad": followup_asic_pad(c, out_dir),
            "photonic": followup_photonic(c, out_dir),
            "soimems_tilt": followup_soimems_tilt(c, out_dir),
            "open_sessions_after": [s.id for s in c.sessions()],
        }
        (out_dir.parent / "followups.json").write_text(json.dumps(report, indent=2))
        print("Saved runs/c33_sandbox_probe/followups.json | open_sessions_after=", report["open_sessions_after"], flush=True)
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
