"""Stage 1.5 laser-focused physics calibration on seed=7 across 5 key Challenge 3.3 tasks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
from scipy.signal import find_peaks
from semtwin import Client, TwinError

from sem_agent.config import EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta
from sem_agent.perception.defect_detectors import (
    _lattice_period_and_fold,
    _subpixel_peak_1d,
    find_mems_comb_banks_checked,
    find_metalens_test_area,
)
from sem_agent.perception.metrology import (
    _find_subpixel_edges,
    _pair_alternating_edges,
    _to_norm,
    _to_u8,
    measure_grating,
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


def _open_sandbox(c: Client, specimen: str, seed: int = 7) -> Any:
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
        if 16000.0 <= p50 <= 44000.0 and 20000.0 <= span <= 54000.0 and sat_lo < 0.005 and sat_hi < 0.005:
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


def _stage_xy(ro: dict[str, Any], u: float, v: float, srot: float = 0.0, tilt: float = 0.0) -> tuple[float, float]:
    st = ro.get("stage") or {}
    dx, dy = pixel_to_stage_delta(u - 512.0, v - 384.0, float(ro["pixel"]), srot=srot, tilt=tilt)
    return float(st.get("x", 0.0)) + dx, float(st.get("y", 0.0)) + dy


def _save_pair(out_dir: Path, stem: str, img_u16: np.ndarray, label: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_u16.png"), img_u16)
    u8 = _to_u8(img_u16)
    rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if label:
        cv2.putText(rgb, label[:60], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{stem}_u8.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _contact_sheet(out_path: Path, tiles: list[tuple[str, np.ndarray]], cols: int = 3) -> None:
    if not tiles:
        return
    tw, th = 420, 315
    rows = math.ceil(len(tiles) / cols)
    cells = []
    for title, im in tiles:
        u8 = _to_u8(im) if im.dtype == np.uint16 else im
        rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB) if u8.ndim == 2 else u8.copy()
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(rgb, title[:46], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
        cells.append(rgb)
    while len(cells) < rows * cols:
        cells.append(np.zeros((th, tw, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# 1. SOIMEMS um-tilt-height calibration (seed=7)
# ---------------------------------------------------------------------------

def cal_soimems_tilt(c: Client, out_dir: Path, tiles: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    print("\n=== CAL 1: soimems um-tilt-height (seed=7) ===", flush=True)
    sess = _open_sandbox(c, "soimems", 7)
    env = SEMEnvWrapper(sess)
    try:
        _auto_align(env)
        im_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=150, hv=5000, spot=2, detector="etd")
        banks, _ = find_mems_comb_banks_checked(im_ov)
        bx0, by0, bx1, by1 = banks[0]
        cx_m, cy_m = _stage_xy(ro_ov, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))

        recs: list[dict[str, Any]] = []
        for tilt_v in (0.35, 0.52, 0.68, 0.78):
            # Scout at mag=600 with rot=pi/2 to find and center the finger-tip row
            env.set(stageX=cx_m, stageY=cy_m, rot=0.5 * math.pi, srot=0.0, tilt=tilt_v, detector="etd", hv=5000, mag=600, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_sc, ro_sc = env.acquire_hq(res="1024x768", dwell=8e-7)
            # Detect row where vertical comb fingers end (sudden drop in horizontal variance across rows)
            norm_sc = _to_norm(im_sc)
            row_std = np.std(norm_sc, axis=1)
            # Find transition row near center [150..620] where high-contrast finger region meets frame edge
            g_rstd = np.gradient(cv2.GaussianBlur(row_std.reshape(-1, 1), (1, 15), 4.0).ravel())
            tip_v = float(150 + int(np.argmin(g_rstd[150:620])))
            tx_m, ty_m = _stage_xy(ro_sc, 512.0, tip_v, tilt=float((ro_sc.get("stage") or {}).get("tilt", tilt_v)))

            sub_combos = [("etd", 5000, 2500)]
            if abs(tilt_v - 0.68) < 0.02:
                sub_combos.append(("bse", 10000, 2500))
            for det, hv, mag in sub_combos:
                env.set(stageX=tx_m, stageY=ty_m, rot=0.5 * math.pi, srot=0.0, tilt=tilt_v, detector=det, hv=hv, mag=mag, spot=2)
                _safe_act(env, "autoCB", "autoFocus", "autoStig")
                _unclipped_cb(env)
                im_t, ro_t = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                px_t = float(ro_t["pixel"])
                t_act = float((ro_t.get("stage") or {}).get("tilt", tilt_v))
                sin_t = max(abs(math.sin(t_act)), 0.1)
                stem = f"mems_tilt_{det}_t{int(round(t_act*100))}"
                _save_pair(out_dir, stem, im_t, f"mems {det} tilt={t_act:.3f}rad")
                tiles.append((f"mems {det} t={t_act:.2f}", im_t))

                # Extract 1D vertical profiles along finger centers AND along etch holes
                norm_t = _to_norm(im_t)
                # Find bright vertical finger columns in upper half (y in 40..280)
                col_m = np.mean(norm_t[40:280, :], axis=0)
                c_thr = float(np.percentile(col_m, 72.0))
                mask_c = col_m > c_thr
                # Contiguous finger runs
                pads = np.concatenate([[0], mask_c.astype(np.uint8), [0]])
                d = np.diff(pads)
                starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
                finger_cols = [(int(s), int(e)) for s, e in zip(starts, ends) if 12 <= (e - s) <= 120]

                tip_spans_all: list[list[float]] = []
                sample_tip_prof: list[float] = []
                for s0, e0 in finger_cols[:5]:
                    xc0 = int(round(s0 + 0.25 * (e0 - s0)))
                    xc1 = max(xc0 + 1, int(round(e0 - 0.25 * (e0 - s0))))
                    prof = np.median(norm_t[:, xc0:xc1], axis=1)
                    r_p, f_p = _find_subpixel_edges(prof, min_prominence_frac=0.14, min_distance=4)
                    evs = sorted([(y, "R") for y in r_p] + [(y, "F") for y in f_p], key=lambda x: x[0])
                    # Record spans between consecutive events near the tip drop (where prof transitions from bright finger to dark trench)
                    # Tip region = largest negative gradient drop
                    g_prof = np.gradient(cv2.GaussianBlur(prof.reshape(-1, 1), (1, 5), 1.0).ravel())
                    y_drop = int(np.argmin(g_prof[60:650])) + 60
                    near_evs = [e for e in evs if y_drop - 30 <= e[0] <= y_drop + 260]
                    if len(near_evs) >= 2:
                        spans = [round(near_evs[i + 1][0] - near_evs[i][0], 3) for i in range(len(near_evs) - 1)]
                        tip_spans_all.append(spans)
                    if not sample_tip_prof:
                        y_a = max(0, y_drop - 20)
                        y_b = min(768, y_drop + 220)
                        sample_tip_prof = [round(float(v), 3) for v in prof[y_a:y_b:2]]

                # Also etch-hole top sidewall spans (dark boxes in lower half)
                u8_t = _to_u8(im_t)
                _, bw_d = cv2.threshold(u8_t, int(np.percentile(u8_t, 28.0)), 255, cv2.THRESH_BINARY_INV)
                bw_d = cv2.morphologyEx(bw_d, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
                nl, _, st_l, _ = cv2.connectedComponentsWithStats(bw_d)
                hole_spans_all: list[list[float]] = []
                for lbl in range(1, nl):
                    x, y, bx, by, _ = [int(v) for v in st_l[lbl]]
                    if 25 <= bx <= 180 and 15 <= by <= 180 and x > 15 and x + bx < 1009 and y > 350 and y + by < 740:
                        hprof = np.median(norm_t[max(0, y - 35) : min(768, y + by + 10), x + 6 : x + bx - 6], axis=1)
                        rh, fh = _find_subpixel_edges(hprof, min_prominence_frac=0.14, min_distance=3)
                        hevs = sorted([(yv, "R") for yv in rh] + [(yv, "F") for yv in fh], key=lambda q: q[0])
                        if len(hevs) >= 2:
                            hole_spans_all.append([round(hevs[i + 1][0] - hevs[i][0], 3) for i in range(len(hevs) - 1)])

                recs.append({
                    "det": det,
                    "hv": hv,
                    "mag": mag,
                    "tilt_rad": round(t_act, 5),
                    "sin_tilt": round(sin_t, 5),
                    "pixel_nm": round(px_t * 1e9, 4),
                    "n_fingers": len(finger_cols),
                    "tip_spans_px": tip_spans_all[:4],
                    "tip_spans_h_um": [[round(sp * px_t / sin_t * 1e6, 3) for sp in row] for row in tip_spans_all[:4]],
                    "hole_spans_px": hole_spans_all[:4],
                    "hole_spans_h_um": [[round(sp * px_t / sin_t * 1e6, 3) for sp in row] for row in hole_spans_all[:4]],
                    "sample_tip_prof_step2px": sample_tip_prof[:45],
                })
        return {"recs": recs}
    finally:
        env.close()
        sess.close()


# ---------------------------------------------------------------------------
# 2. PHOTONIC: outer spiral turns, cladding window, grating HV extrapolation
# ---------------------------------------------------------------------------

def cal_photonic(c: Client, out_dir: Path, tiles: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    print("\n=== CAL 2: photonic spiral, cladding & grating (seed=7) ===", flush=True)
    sess = _open_sandbox(c, "photonic", 7)
    env = SEMEnvWrapper(sess)
    try:
        _auto_align(env)
        env.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=25000, mag=100, spot=3)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        im_b100, ro_b100 = env.acquire_hq(res="1024x768", dwell=8e-7)

        env.set(detector="etd", hv=5000, mag=150, spot=2)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        im_e150, ro_e150 = env.acquire_hq(res="1024x768", dwell=8e-7)

        # A) Buried spiral outer turns
        u8_b = _to_u8(im_b100)
        roi_h = u8_b[180:460, 380:660]
        _, bw_h = cv2.threshold(cv2.GaussianBlur(roi_h, (9, 9), 2.0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ys_h, xs_h = np.where(bw_h > 0)
        sp_x_m, sp_y_m = _stage_xy(ro_b100, 380.0 + float(np.mean(xs_h)), 180.0 + float(np.mean(ys_h)))

        env.set(stageX=sp_x_m, stageY=sp_y_m, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=25000, mag=400, spot=3)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        _unclipped_cb(env)
        im_sp400, _ = env.acquire_hq(res="1024x768", dwell=1.5e-6)
        _save_pair(out_dir, "pic_spiral_400", im_sp400, "spiral bse25k 400x")
        tiles.append(("pic spiral 400x", im_sp400))

        spiral_recs: list[dict[str, Any]] = []
        for tag, dx, dy, mag in (
            ("top_bundle", 0.0, 55e-6, 1500),
            ("top_bundle_2500", 0.0, 55e-6, 2500),
            ("bot_bundle", 0.0, -55e-6, 1500),
            ("right_bundle", -60e-6, 0.0, 1500),
            ("left_bundle", 60e-6, 0.0, 1500),
        ):
            env.set(stageX=sp_x_m + dx, stageY=sp_y_m + dy, rot=0.0, srot=0.0, tilt=0.0, detector="bse", hv=25000, mag=mag, spot=3)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            _unclipped_cb(env)
            im_s, ro_s = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            px_s = float(ro_s["pixel"])
            arr = im_s.astype(np.float32)
            # Mask bright vertical metal heater bars
            col_med = np.median(arr, axis=0)
            bg_cols = np.where(col_med < float(np.percentile(col_med, 65.0)))[0]
            arc_spacings_um: list[float] = []
            if len(bg_cols) >= 30:
                runs = np.split(bg_cols, np.where(np.diff(bg_cols) > 2)[0] + 1)
                for r in sorted(runs, key=len, reverse=True)[:2]:
                    if len(r) < 12:
                        continue
                    prof_v = np.median(arr[:, r[2:-2] if len(r) > 6 else r], axis=1)
                    hp = prof_v - cv2.GaussianBlur(prof_v.reshape(-1, 1), (1, 25), 6.0).ravel()
                    pks, _ = find_peaks(hp, prominence=max(float(np.std(hp)) * 0.7, 80.0), distance=6)
                    if len(pks) >= 2:
                        arc_spacings_um.extend([round(float(d) * px_s * 1e6, 4) for d in np.diff(pks)])
            spiral_recs.append({
                "tag": tag,
                "mag": mag,
                "pixel_nm": round(px_s * 1e9, 4),
                "spacings_um": arc_spacings_um[:16],
                "median_um": round(float(np.median(arc_spacings_um)), 4) if arc_spacings_um else 0.0,
            })
            _save_pair(out_dir, f"pic_sp_{tag}", im_s, f"sp {tag} med={spiral_recs[-1]['median_um']:.3f}")
            tiles.append((f"sp {tag}", im_s))

        # B) Cladding window: inspect BOTH top_right_rect & ring_cladding_win with post-tilt mag=500 scout
        f_b100 = im_b100.astype(np.float32)
        sub_tr = cv2.GaussianBlur(f_b100[25:140, 630:820], (9, 9), 2.5)
        iy_tr, ix_tr = np.unravel_index(int(np.argmax(sub_tr)), sub_tr.shape)
        tr_x, tr_y = _stage_xy(ro_b100, float(630 + ix_tr), float(25 + iy_tr))

        f_e150 = _to_u8(im_e150).astype(np.float32) / 255.0
        ge = np.abs(cv2.Sobel(f_e150, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(f_e150, cv2.CV_32F, 0, 1, ksize=3))
        sub_rw = cv2.GaussianBlur(ge[420:720, 460:820], (25, 25), 7.0)
        iy_rw, ix_rw = np.unravel_index(int(np.argmax(sub_rw)), sub_rw.shape)
        rw_x, rw_y = _stage_xy(ro_e150, float(460 + ix_rw), float(420 + iy_rw))

        clad_recs: list[dict[str, Any]] = []
        for cname, cx0, cy0 in (("top_right_rect", tr_x, tr_y), ("ring_clad_win", rw_x, rw_y)):
            # First flat scout at mag=1200 to record exact structure
            env.set(stageX=cx0, stageY=cy0, rot=0.0, srot=0.0, tilt=0.0, detector="etd", hv=5000, mag=1200, spot=2)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            im_f, _ = env.acquire_hq(res="1024x768", dwell=8e-7)
            _save_pair(out_dir, f"clad_{cname}_flat1200", im_f, f"{cname} flat 1200x")
            tiles.append((f"{cname} flat", im_f))

            for tilt_v in (0.55, 0.785):
                # Set tilt, then take mag=250 scout to re-center cleanly!
                env.set(stageX=cx0, stageY=cy0, rot=0.0, srot=0.0, tilt=tilt_v, detector="etd", hv=5000, mag=250, spot=2)
                _safe_act(env, "autoCB", "autoFocus", "autoStig")
                im_sc, ro_sc = env.acquire_hq(res="1024x768", dwell=8e-7)
                t_act = float((ro_sc.get("stage") or {}).get("tilt", tilt_v))
                # Locate strongest localized gradient structure near center
                n_sc = _to_norm(im_sc)
                g_sc = cv2.GaussianBlur(
                    np.abs(cv2.Sobel(n_sc, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(n_sc, cv2.CV_32F, 0, 1, ksize=3)),
                    (19, 19), 5.0,
                )
                g_sc[:40, :] = 0.0
                g_sc[-40:, :] = 0.0
                g_sc[:, :40] = 0.0
                g_sc[:, -40:] = 0.0
                if cname == "ring_clad_win":
                    # Look in upper half of ring window where straight waveguide + wall sit
                    iy_s, ix_s = np.unravel_index(int(np.argmax(g_sc)), g_sc.shape)
                else:
                    iy_s, ix_s = np.unravel_index(int(np.argmax(g_sc)), g_sc.shape)
                tx_c, ty_c = _stage_xy(ro_sc, float(ix_s), float(iy_s), tilt=t_act)
                for mag_c in (2500, 5000):
                    env.set(stageX=tx_c, stageY=ty_c, rot=0.0, srot=0.0, tilt=tilt_v, detector="etd", hv=5000, mag=mag_c, spot=2)
                    _safe_act(env, "autoCB", "autoFocus", "autoStig")
                    _unclipped_cb(env)
                    im_c, ro_c = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                    px_c = float(ro_c["pixel"])
                    stem = f"clad_{cname}_t{int(round(t_act*100))}_{mag_c}"
                    _save_pair(out_dir, stem, im_c, f"{cname} t={t_act:.2f} {mag_c}x")
                    if mag_c == 2500:
                        tiles.append((f"{cname} t={t_act:.2f} 2500", im_c))
                    # Measure vertical edge spans across central strips
                    nc = _to_norm(im_c)
                    v_spans: list[list[float]] = []
                    for xc in (300, 512, 720):
                        col = np.median(nc[:, xc - 12 : xc + 12], axis=1)
                        rc, fc = _find_subpixel_edges(col, min_prominence_frac=0.14, min_distance=3)
                        evs = sorted([(yv, "R") for yv in rc] + [(yv, "F") for yv in fc], key=lambda q: q[0])
                        if len(evs) >= 2:
                            v_spans.append([round(evs[i + 1][0] - evs[i][0], 3) for i in range(len(evs) - 1)])
                    clad_recs.append({
                        "name": cname,
                        "tilt_rad": round(t_act, 4),
                        "mag": mag_c,
                        "pixel_nm": round(px_c * 1e9, 4),
                        "v_spans_px": v_spans,
                    })

        # C) Grating duty cycle HV-extrapolation at left_flare (mag=500 scout directly on left_flare!)
        sub_lf = cv2.GaussianBlur(f_b100[330:440, 60:260], (9, 9), 2.5)
        iy_lf, ix_lf = np.unravel_index(int(np.argmax(sub_lf)), sub_lf.shape)
        lf_x, lf_y = _stage_xy(ro_b100, float(60 + ix_lf), float(330 + iy_lf))
        env.set(stageX=lf_x, stageY=lf_y, rot=0.0, srot=0.0, tilt=0.0, detector="etd", hv=5000, mag=400, spot=2)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        im_g400, ro_g400 = env.acquire_hq(res="1024x768", dwell=8e-7)
        gn = _to_norm(im_g400)
        gx4 = cv2.GaussianBlur(np.abs(cv2.Sobel(gn, cv2.CV_32F, 1, 0, ksize=3)), (17, 17), 4.0)
        gx4[:30, :] = 0.0
        gx4[-30:, :] = 0.0
        gx4[:, :30] = 0.0
        gx4[:, -30:] = 0.0
        iy_g, ix_g = np.unravel_index(int(np.argmax(gx4)), gx4.shape)
        gx_m, gy_m = _stage_xy(ro_g400, float(ix_g), float(iy_g))

        grat_recs: list[dict[str, Any]] = []
        for det, hv, sp in (
            ("etd", 1000, 1),
            ("etd", 2000, 1),
            ("etd", 5000, 2),
            ("bse", 2000, 1),
            ("bse", 5000, 2),
            ("bse", 10000, 2),
        ):
            env.set(stageX=gx_m, stageY=gy_m, rot=0.0, srot=0.0, tilt=0.0, detector=det, hv=hv, mag=6000, spot=sp)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            _unclipped_cb(env)
            im_g, ro_g = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            px_g = float(ro_g["pixel"])
            rp = measure_grating(im_g, px_g, mode="pitch")
            rd = measure_grating(im_g, px_g, mode="duty")
            # Direct 50%-crossing width & gradient-peak width on raw profile
            norm_g = _to_norm(im_g)
            prof_g = norm_g[192:576, :].mean(axis=0)
            r50, f50 = _find_subpixel_edges(prof_g, min_prominence_frac=0.18, min_distance=6)
            b50, _ = _pair_alternating_edges(r50, f50)
            w50_px = [b[1] - b[0] for b in b50 if 4.0 < (b[1] - b[0]) < 80.0]
            pitch_px = float(rp.diagnostics.get("pitch_px", 0.0))
            grat_recs.append({
                "det": det,
                "hv": hv,
                "pitch_nm": round(rp.value * 1e9, 3),
                "pitch_px": round(pitch_px, 3),
                "mg_duty": round(rd.value, 5),
                "mg_tooth_px": round(float(rd.diagnostics.get("tooth_px", 0.0)), 3),
                "w50_med_px": round(float(np.median(w50_px)), 3) if w50_px else 0.0,
                "duty_50": round(float(np.median(w50_px)) / max(pitch_px, 1e-6), 5) if w50_px else 0.0,
            })
            if hv in (1000, 5000, 10000):
                _save_pair(out_dir, f"grat_{det}_{hv//1000}k", im_g, f"grat {det}{hv//1000}k d={grat_recs[-1]['duty_50']:.3f}")
                tiles.append((f"grat {det} {hv//1000}k", im_g))

        return {"spiral": spiral_recs, "cladding": clad_recs, "grating": grat_recs}
    finally:
        env.close()
        sess.close()


# ---------------------------------------------------------------------------
# 3. METALENS pillar top diameter HV-extrapolation + 3D tilt (seed=7)
# ---------------------------------------------------------------------------

def cal_metalens_pillar(c: Client, out_dir: Path, tiles: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    print("\n=== CAL 3: metalens pillar HV-extrapolation + 3D tilt (seed=7) ===", flush=True)
    sess = _open_sandbox(c, "metalens", 7)
    env = SEMEnvWrapper(sess)
    try:
        _auto_align(env)
        im_ov, ro_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=180, hv=4000, spot=2, detector="etd")
        tx_c, ty_c, _ = find_metalens_test_area(im_ov)
        tx_m, ty_m = _stage_xy(ro_ov, tx_c, ty_c)

        pil_recs: list[dict[str, Any]] = []
        for det, hv in (
            ("etd", 1000),
            ("etd", 1500),
            ("etd", 3000),
            ("etd", 5000),
            ("bse", 1500),
            ("bse", 3000),
            ("bse", 5000),
        ):
            env.set(stageX=tx_m, stageY=ty_m, rot=0.0, srot=0.0, tilt=0.0, detector=det, hv=hv, mag=20000, spot=1)
            _safe_act(env, "autoCB", "autoFocus", "autoStig")
            _unclipped_cb(env)
            im_l, ro_l = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            px_l = float(ro_l["pixel"])
            c0, per_x, per_y, cnt = _lattice_period_and_fold(im_l.astype(np.float32), out_size=140)
            r_max = max(16, min(68, int(0.49 * min(per_x, per_y))))
            rs = np.arange(0.0, float(r_max), 0.5)
            th = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float32)[:, None]
            mx = (69.5 + rs[None, :] * np.cos(th)).astype(np.float32)
            my = (69.5 + rs[None, :] * np.sin(th)).astype(np.float32)
            rps = cv2.GaussianBlur(cv2.remap(c0.astype(np.float32), mx, my, cv2.INTER_LINEAR).mean(axis=0).reshape(1, -1), (0, 0), 0.8).ravel().astype(np.float64)

            lo_in = max(2, int(0.15 * len(rs)))
            pk_start = max(lo_in + 1, int(0.20 * len(rs)))
            pk_end = max(pk_start + 1, min(len(rs) - 2, int(0.88 * len(rs))))
            pk_i = pk_start + int(np.argmax(rps[pk_start:pk_end]))
            dr = np.gradient(rps, 0.5)
            in_i = lo_in + int(np.argmax(dr[lo_in : pk_i + 1]))
            out_i = pk_i + int(np.argmin(dr[pk_i:]))

            r_in_g = 0.5 * _subpixel_peak_1d(dr, in_i)
            r_pk = 0.5 * _subpixel_peak_1d(rps, pk_i)
            r_out_g = 0.5 * _subpixel_peak_1d(-dr, out_i)
            core_val = float(np.mean(rps[: max(4, int(0.12 * len(rs)))]))
            pk_val = float(rps[pk_i])
            min_out = float(np.min(rps[pk_i:]))
            h_out = min_out + 0.5 * (pk_val - min_out)
            r_out_50 = next((float(rs[k] + (h_out - rps[k]) / (rps[k + 1] - rps[k]) * 0.5) for k in range(pk_i, len(rps) - 1) if rps[k] >= h_out >= rps[k + 1]), r_out_g)
            h_in = core_val + 0.5 * (pk_val - core_val)
            r_in_50 = next((float(rs[k] + (h_in - rps[k]) / (rps[k + 1] - rps[k]) * 0.5) for k in range(0, pk_i) if rps[k] <= h_in <= rps[k + 1]), r_in_g)

            pil_recs.append({
                "det": det,
                "hv": hv,
                "folds": cnt,
                "period_nm": round(0.5 * (per_x + per_y) * px_l * 1e9, 2),
                "d_in_g_nm": round(2.0 * r_in_g * px_l * 1e9, 2),
                "d_in_50_nm": round(2.0 * r_in_50 * px_l * 1e9, 2),
                "d_pk_nm": round(2.0 * r_pk * px_l * 1e9, 2),
                "d_out_50_nm": round(2.0 * r_out_50 * px_l * 1e9, 2),
                "d_out_g_nm": round(2.0 * r_out_g * px_l * 1e9, 2),
                "core_val": round(core_val, 1),
                "pk_val": round(pk_val, 1),
                "min_out": round(min_out, 1),
            })
            if hv in (1000, 1500, 3000):
                _save_pair(out_dir, f"pil_{det}_{hv}", im_l, f"pil {det} {hv}V")
                tiles.append((f"pil {det} {hv}V", im_l))

        # 3D tilt view at tilt=0.60 with mag=500 scout re-centering
        env.set(stageX=tx_m, stageY=ty_m, rot=0.0, srot=0.0, tilt=0.60, detector="etd", hv=3000, mag=500, spot=2)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        im_sc, ro_sc = env.acquire_hq(res="1024x768", dwell=8e-7)
        t_act = float((ro_sc.get("stage") or {}).get("tilt", 0.60))
        # Test lattice is brightest textured patch in scout
        n_sc = _to_norm(im_sc)
        g_sc = cv2.GaussianBlur(
            np.abs(cv2.Sobel(n_sc, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(n_sc, cv2.CV_32F, 0, 1, ksize=3)),
            (25, 25), 7.0,
        )
        g_sc[:30, :] = 0.0
        g_sc[-30:, :] = 0.0
        g_sc[:, :30] = 0.0
        g_sc[:, -30:] = 0.0
        iy_t, ix_t = np.unravel_index(int(np.argmax(g_sc)), g_sc.shape)
        ttx, tty = _stage_xy(ro_sc, float(ix_t), float(iy_t), tilt=t_act)
        env.set(stageX=ttx, stageY=tty, rot=0.0, srot=0.0, tilt=0.60, detector="etd", hv=3000, mag=20000, spot=1)
        _safe_act(env, "autoCB", "autoFocus", "autoStig")
        _unclipped_cb(env)
        im_lt, _ = env.acquire_hq(res="1024x768", dwell=1.5e-6)
        _save_pair(out_dir, "pil_tilt_060_20k", im_lt, "pil tilted 0.60rad 20kx")
        tiles.append(("pil tilted 0.60rad", im_lt))

        return {"hv_sweep": pil_recs}
    finally:
        env.close()
        sess.close()


def main() -> int:
    out_dir = Path("runs/c33_sandbox_probe/cal_s7")
    out_dir.mkdir(parents=True, exist_ok=True)
    sec = EnvSecrets.from_env()
    c = _make_client(sec)
    tiles: list[tuple[str, np.ndarray]] = []
    try:
        report = {
            "soimems_tilt": cal_soimems_tilt(c, out_dir, tiles),
            "photonic": cal_photonic(c, out_dir, tiles),
            "metalens_pillar": cal_metalens_pillar(c, out_dir, tiles),
            "open_sessions_after": [s.id for s in c.sessions()],
        }
        _contact_sheet(out_dir / "cal_contact.png", tiles, cols=3)
        (out_dir / "cal_report.json").write_text(json.dumps(report, indent=2))
        print("Saved runs/c33_sandbox_probe/cal_s7/cal_report.json | open_sessions_after=", report["open_sessions_after"], flush=True)
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
