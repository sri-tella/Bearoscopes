"""Unscored sandbox accuracy & speed benchmark across all 16 Challenge 3.3 tasks.

NEVER calls Client.start(), Session.submit(), or scored challenges. Only opens unscored
`Client.session(specimen=..., seed=...)`, misaligns via `randomizer.sandbox_settings()` + `act("misalign")`,
wraps the session in a strict proxy that blocks ALL `auto*` actions (matching scored locks),
and compares `UniversalSEMAgent.solve(..., dry_run=True)` against an independent high-mag
auto-aligned reference measurement on the SAME specimen & seed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
from semtwin import Client, TwinError

import randomizer
from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import pixel_to_stage_delta
from sem_agent.perception.defect_detectors import (
    find_asic_stepped_window,
    find_mems_comb_banks_checked,
    find_metalens_test_area,
    locate_asic_layer_band_with_margin,
    segment_metalens_disk,
)
from sem_agent.perception.metrology import (
    measure_asic_single_layer_track,
    measure_bond_pad,
    measure_circle_diameter,
    measure_cladding_step_wall,
    measure_grating,
    measure_lattice_period,
    measure_mems_comb,
    measure_metalens_rim_edge,
    measure_periodic_pitch,
    measure_pillar_diameter,
    measure_tilt_height,
)


class BlockedAutoSessionProxy:
    """Session proxy that removes and blocks all auto* actions just like scored challenges."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)

    def schema(self) -> dict[str, Any]:
        sc = dict(self._s.schema())
        sc["actions"] = [a for a in sc.get("actions", []) if not str(a).startswith("auto")]
        return sc

    def act(self, name: str) -> dict[str, Any]:
        if str(name).startswith("auto"):
            raise RuntimeError(f"Blocked forbidden auto action in scored-equivalent run: {name}")
        return self._s.act(name)

    def submit(self, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Blocked submit() in unscored sandbox benchmark!")


def _make_client(sec: EnvSecrets) -> Client:
    c = Client(sec.semtwin_url, sec.semtwin_key, timeout=90.0)
    old = c.http
    c.http = httpx.Client(
        http2=False,
        base_url=c.url,
        headers={"X-API-Key": c.key},
        timeout=httpx.Timeout(connect=10.0, read=45.0, write=20.0, pool=15.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=30.0),
    )
    old.close()
    return c


def _open_sandbox(c: Client, specimen: str, seed: int) -> Any:
    for _ in range(6):
        try:
            return c.session(specimen=specimen, seed=seed)
        except TwinError as exc:
            if exc.status in (429, 503):
                time.sleep(min(float(exc.retry_after or 5.0), 15.0))
            else:
                raise
    raise RuntimeError(f"Could not open sandbox {specimen} seed={seed}")


def _acq(s: Any, res: str = "1024x768", dwell: float = 1.5e-6) -> tuple[np.ndarray, dict[str, Any]]:
    s.set(res=res, dwell=dwell, reduced=False)
    ro = s.readouts()
    s.wait(float(ro.get("frameTime", 0.5)) + 0.08)
    return s.image(), s.readouts()


def _st_xy(ro: dict[str, Any], u: float, v: float, tilt: float = 0.0) -> tuple[float, float]:
    st = ro["stage"]
    px = float(ro["pixel"])
    return float(st["x"]) - (u - 512.0) * px, float(st["y"]) - (v - 384.0) * px / max(math.cos(tilt), 0.2)


def _ref_soimems(c: Client, seed: int) -> dict[str, Any]:
    s = _open_sandbox(c, "soimems", seed)
    try:
        s.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0)
        for act in ("autoSource", "autoLens", "autoStigCentre"):
            s.act(act)
        s.set(detector="etd", hv=5000, spot=2, mag=150.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_ov, ro_ov = _acq(s, "1024x768", 8e-7)
        banks, _ = find_mems_comb_banks_checked(im_ov)
        bx0, by0, bx1, by1 = banks[0]
        cx, cy = _st_xy(ro_ov, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))

        # High-mag BSE 10 kV comb references (3500x for width/gap so >=3 fingers fit, 1800x for moving pitch)
        s.set(stageX=cx, stageY=cy, detector="bse", hv=10000, spot=3, mag=3500.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im35, ro35 = _acq(s, "1024x768", 2.0e-6)
        w_res = measure_mems_comb(im35, float(ro35["pixel"]), "width")
        g_res = measure_mems_comb(im35, float(ro35["pixel"]), "gap_narrow")

        s.set(stageX=cx, stageY=cy, detector="bse", hv=10000, spot=3, mag=1800.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im18, ro18 = _acq(s, "1024x768", 2.0e-6)
        p_res = measure_mems_comb(im18, float(ro18["pixel"]), "moving_pitch")

        # Dual-tilt height check at 0.52 and 0.68 rad
        h_vals: dict[str, float] = {}
        for t_v in (0.52, 0.68):
            s.set(stageX=cx, stageY=cy + 85e-6 * math.tan(t_v), rot=0.5 * math.pi, srot=0.0, tilt=t_v, detector="etd", hv=5000, spot=2, mag=600.0)
            s.act("autoCB"); s.act("autoFocus")
            im_sc, ro_sc = _acq(s, "512x384", 5e-7)
            n_sc = (im_sc.astype(np.float32) - np.percentile(im_sc, 2)) / max(np.percentile(im_sc, 98) - np.percentile(im_sc, 2), 1.0)
            g_rs = np.gradient(cv2.GaussianBlur(np.std(n_sc, axis=1).reshape(-1, 1), (1, 15), 4.0).ravel())
            tip_v = float(120 + int(np.argmin(g_rs[120:640])))
            t_act = float(ro_sc["stage"]["tilt"])
            tx_h, ty_h = _st_xy(ro_sc, 512.0, min(720.0, tip_v + 60.0), tilt=t_act)
            s.set(stageX=tx_h, stageY=ty_h, mag=2500.0)
            s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
            im_h, ro_h = _acq(s, "1024x768", 2.0e-6)
            hr = measure_tilt_height(im_h, float(ro_h["pixel"]), float(ro_h["stage"]["tilt"]))
            h_vals[str(t_v)] = float(hr.value)

        return {
            "um-mems-width": float(w_res.value),
            "um-mems-gap": float(g_res.value),
            "um-mems-pitch": float(p_res.value),
            "um-tilt-height": 0.5 * (h_vals["0.52"] + h_vals["0.68"]),
            "tilt_height_dual": h_vals,
        }
    finally:
        s.close()


def _ref_photonic(c: Client, seed: int) -> dict[str, Any]:
    s = _open_sandbox(c, "photonic", seed)
    try:
        s.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0, detector="bse", hv=25000, spot=4, mag=100.0)
        for act in ("autoSource", "autoLens", "autoStigCentre", "autoCB", "autoFocus"):
            s.act(act)
        im100, ro100 = _acq(s, "512x384", 5e-7)
        fov = im100.astype(np.float32)

        # Grating (25th-pct X left flare -> 1500x 1024x768 scout -> 6000x ETD 5 kV)
        sub_lf = cv2.GaussianBlur(fov[280:488, 40:320], (5, 5), 1.5)
        p90_lf = float(np.percentile(sub_lf, 90.0))
        thr_lf = p90_lf + 0.35 * max(float(sub_lf.max()) - p90_lf, 1.0)
        yl_i, xl_i = np.where(sub_lf > thr_lf)
        if len(xl_i) >= 8:
            ux_lf, uy_lf = 40.0 + float(np.percentile(xl_i, 25.0)), 280.0 + float(np.median(yl_i))
        else:
            iy_l, ix_l = np.unravel_index(int(np.argmax(sub_lf)), sub_lf.shape)
            ux_lf, uy_lf = float(40 + ix_l), float(280 + iy_l)
        lfx, lfy = _st_xy(ro100, ux_lf, uy_lf)
        s.set(stageX=lfx, stageY=lfy, detector="etd", hv=5000, spot=2, mag=1500.0)
        s.act("autoCB"); s.act("autoFocus")
        im_gs, ro_gs = _acq(s, "1024x768", 5e-7)
        ug, vg, _ = UniversalSEMAgent._find_periodic_grating_roi(im_gs, float(ro_gs["pixel"]))
        gx, gy = _st_xy(ro_gs, ug, vg)
        s.set(stageX=gx, stageY=gy, mag=6000.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_g, ro_g = _acq(s, "1024x768", 2.0e-6)
        gp = measure_grating(im_g, float(ro_g["pixel"]), "pitch")
        gd = measure_grating(im_g, float(ro_g["pixel"]), "duty")

        # Spiral pitch (heater bbox center -> 400x 1024x768 -> top bundle @ 2000x BSE 25 kV)
        sub_sp = cv2.GaussianBlur(fov[180:520, 340:684], (5, 5), 1.5)
        p92_sp = float(np.percentile(sub_sp, 92.0))
        thr_sp = p92_sp + 0.30 * max(float(sub_sp.max()) - p92_sp, 1.0)
        ys_s, xs_s = np.where(sub_sp > thr_sp)
        if len(xs_s) >= 16:
            ux_sp = 340.0 + 0.5 * (float(xs_s.min()) + float(xs_s.max()))
            uy_sp = 180.0 + 0.5 * (float(ys_s.min()) + float(ys_s.max()))
        else:
            iy_s, ix_s = np.unravel_index(int(np.argmax(sub_sp)), sub_sp.shape)
            ux_sp, uy_sp = float(340 + ix_s), float(180 + iy_s)
        spx, spy = _st_xy(ro100, ux_sp, uy_sp)
        s.set(stageX=spx, stageY=spy, detector="bse", hv=25000, spot=4, mag=400.0)
        s.act("autoCB"); s.act("autoFocus")
        im_s4, ro_s4 = _acq(s, "1024x768", 5e-7)
        arr4 = im_s4.astype(np.float64)
        hy_idx, hx_idx = np.where((arr4 > np.percentile(arr4, 93.0))[:, 200:824])
        if len(hy_idx) >= 50:
            y_top_bar = float(np.percentile(hy_idx, 2.0))
            y_bot_bar = float(np.percentile(hy_idx, 98.0))
            x_mid_h = 200.0 + float(np.median(hx_idx))
        else:
            y_top_bar, y_bot_bar, x_mid_h = 120.0, 680.0, 512.0
        cm4 = np.median(arr4, axis=0)
        bad4 = cm4 > np.percentile(cm4, 70.0) + 0.25 * max(float(cm4.max() - np.percentile(cm4, 70.0)), 1.0)
        bad4 = cv2.dilate(bad4.astype(np.uint8).reshape(1, -1), np.ones((1, 21), np.uint8)).ravel() > 0
        c4 = [ci for ci in range(max(16, int(round(x_mid_h - 180))), min(1008, int(round(x_mid_h + 180)))) if not bad4[ci]]
        yb0 = max(20, int(round(y_top_bar + 6.0)))
        yb1 = min(748, max(yb0 + 40, int(round(y_top_bar + 0.28 * max(y_bot_bar - y_top_bar, 100.0)))))
        ty_px = y_top_bar + 0.14 * max(y_bot_bar - y_top_bar, 100.0)
        if len(c4) >= 16:
            vp4 = arr4[:, c4].mean(axis=1)
            hp4 = cv2.GaussianBlur(vp4.reshape(-1, 1), (1, 3), 1.0).ravel() - cv2.GaussianBlur(vp4.reshape(-1, 1), (1, 35), 9.0).ravel()
            m_seg = float(hp4[yb0:yb1].max())
            pks = [y for y in range(yb0 + 1, yb1 - 1) if hp4[y] > hp4[y - 1] and hp4[y] >= hp4[y + 1] and hp4[y] > 0.3 * m_seg]
            if len(pks) >= 2:
                ty_px = float(np.median(pks))
        txs, tys = _st_xy(ro_s4, x_mid_h, ty_px)
        s.set(stageX=txs, stageY=tys, mag=2000.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_sp, ro_sp = _acq(s, "1024x768", 2.0e-6)
        sp_res = measure_periodic_pitch(im_sp, float(ro_sp["pixel"]))

        # Cladding dual-tilt check at 0.55 and 0.68 rad using bright SiN block locator
        col_p90 = np.percentile(fov[:320, :], 90.0, axis=0)
        bmask = col_p90 > float(np.percentile(col_p90, 80.0)) + 0.3 * max(float(col_p90.max() - np.percentile(col_p90, 80.0)), 1.0)
        bxs = np.where(bmask)[0]
        xhr = int(np.percentile(bxs, 98.0)) if len(bxs) >= 10 else 580
        u_min = min(900, max(600, xhr + 25))
        sub_tr = cv2.GaussianBlur(fov[15:185, u_min:960], (9, 9), 2.5)
        iy_tr, ix_tr = np.unravel_index(int(np.argmax(sub_tr)), sub_tr.shape)
        trx, try_ = _st_xy(ro100, float(u_min + ix_tr), float(15 + iy_tr))
        s.set(stageX=trx, stageY=try_, tilt=0.0, detector="etd", hv=5000, spot=2, mag=1000.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_fl, ro_fl = _acq(s, "1024x768", 8e-7)
        nfl = ((im_fl.astype(np.float32) - float(np.percentile(im_fl, 2))) / max(float(np.percentile(im_fl, 98) - np.percentile(im_fl, 2)), 1.0)).astype(np.float32)
        gy_fl = np.abs(cv2.Sobel(nfl, cv2.CV_32F, 0, 1, ksize=3))
        sm_fl = cv2.GaussianBlur(nfl, (15, 15), 4.0)
        med_fl, p98_fl = float(np.median(sm_fl[100:720, 40:980])), float(np.percentile(sm_fl[100:720, 40:980], 98.0))
        bw_fl = np.zeros_like(nfl, dtype=np.uint8)
        bw_fl[100:720, 40:980] = (sm_fl[100:720, 40:980] > med_fl + max(0.06, 0.35 * max(p98_fl - med_fl, 1e-4))).astype(np.uint8) * 255
        bw_fl = cv2.morphologyEx(bw_fl, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        bw_fl = cv2.morphologyEx(bw_fl, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n_fl, _, st_fl, _ = cv2.connectedComponentsWithStats(bw_fl)
        scands = [(int(st_fl[l][4]), int(st_fl[l][0]), int(st_fl[l][1]), int(st_fl[l][2]), int(st_fl[l][3])) for l in range(1, n_fl) if st_fl[l][2] >= 80 and st_fl[l][3] >= 50]
        if scands:
            _, x_bl, y_bt, w_b, h_b = max(scands, key=lambda t: t[0])
            y_bb = y_bt + h_b
            cx_b = x_bl + 0.5 * w_b
            rgy_ox = np.median(gy_fl[:, max(20, x_bl):min(1004, x_bl + w_b)], axis=1)
            y_ox_lo = max(40, y_bt - 260)
            y_ox_hi = max(y_ox_lo + 10, y_bt - 40)
            y_ox = y_ox_lo + int(np.argmax(rgy_ox[y_ox_lo:y_ox_hi]))
            blk_sx, ox_sy = _st_xy(ro_fl, cx_b, float(y_ox))
            _, bb_sy = _st_xy(ro_fl, cx_b, float(y_bb))
        else:
            rgy = np.percentile(gy_fl[:, 250:774], 75.0, axis=1)
            eys = []
            for yi in np.argsort(rgy)[::-1]:
                if 25 <= yi <= 743 and all(abs(int(yi) - e0) >= 45 for e0 in eys):
                    eys.append(int(yi))
                if len(eys) >= 4: break
            eys.sort()
            y_ox, y_bt, y_bb = eys[0], eys[1], eys[2]
            cgx = np.median(np.abs(cv2.Sobel(nfl, cv2.CV_32F, 1, 0, ksize=3))[y_bt+15:y_bb-15, :], axis=0)
            cx_b = 0.5 * ((30 + int(np.argmax(cgx[30:512]))) + (512 + int(np.argmax(cgx[512:994]))))
            blk_sx, ox_sy = _st_xy(ro_fl, cx_b, float(y_ox))
            _, bb_sy = _st_xy(ro_fl, cx_b, float(y_bb))
        sep_y = max(5e-6, abs(ox_sy - bb_sy))

        clad_ratios: dict[str, dict[str, Any]] = {}
        for t_c in (0.55, 0.68):
            s.set(stageX=blk_sx, stageY=0.5 * (ox_sy + bb_sy) + 85e-6 * math.tan(t_c), tilt=t_c, mag=800.0, detector="etd", hv=5000, spot=2)
            s.act("autoCB"); s.act("autoFocus")
            im_ts, ro_ts = _acq(s, "1024x768", 5e-7)
            t_act = float(ro_ts["stage"]["tilt"])
            px_ts = float(ro_ts["pixel"])
            nts = ((im_ts.astype(np.float32) - float(np.percentile(im_ts, 2))) / max(float(np.percentile(im_ts, 98) - np.percentile(im_ts, 2)), 1.0)).astype(np.float32)
            rts = np.percentile(np.abs(cv2.Sobel(nts, cv2.CV_32F, 0, 1, ksize=3))[:, 280:744], 75.0, axis=1)
            sm_ts = cv2.GaussianBlur(nts[:, 260:764], (15, 15), 4.0)
            med_ts, p98_ts = float(np.median(sm_ts)), float(np.percentile(sm_ts, 98.0))
            bw_ts = (sm_ts > med_ts + max(0.06, 0.35 * max(p98_ts - med_ts, 1e-4))).astype(np.uint8) * 255
            bw_ts = cv2.morphologyEx(bw_ts, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            bw_ts = cv2.morphologyEx(bw_ts, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
            n_ts, _, st_ts, _ = cv2.connectedComponentsWithStats(bw_ts)
            tcands = [(int(st_ts[l][4]), int(st_ts[l][1]), int(st_ts[l][3])) for l in range(1, n_ts) if st_ts[l][2] >= 40 and st_ts[l][3] >= 25]
            exp_px = sep_y * math.cos(t_act) / px_ts
            if tcands:
                interior_ts = [c for c in tcands if c[1] + c[2] < 764]
                _, y_ts_t, h_ts_b = max(interior_ts or tcands, key=lambda t: t[0])
                yb_c = y_ts_t + h_ts_b
                b0 = max(20, min(747, yb_c - 20))
                b1 = min(748, max(b0 + 1, yb_c + 21))
                y_bb_t = float(b0 + int(np.argmax(rts[b0:b1]))) if b1 > b0 else float(min(745, yb_c))
                yp_o = int(round(y_bb_t - exp_px))
                o0, o1 = max(20, yp_o - 45), min(int(y_bb_t) - 20, yp_o + 46)
                y_ox_t = float(o0 + int(np.argmax(rts[o0:o1]))) if o1 > o0 else float(max(20, yp_o))
                _, sy_ox_t = _st_xy(ro_ts, 512.0, y_ox_t, tilt=t_act)
                _, sy_bb_t = _st_xy(ro_ts, 512.0, y_bb_t, tilt=t_act)
            else:
                eys_ts = []
                for yi in np.argsort(rts)[::-1]:
                    if 25 <= yi <= 743 and all(abs(int(yi) - e0) >= 28 for e0 in eys_ts):
                        eys_ts.append(int(yi))
                    if len(eys_ts) >= 5: break
                eys_ts.sort()
                pair = min(((a, b) for a in eys_ts for b in eys_ts if b > a), key=lambda q: abs((q[1] - q[0]) - exp_px))
                _, sy_ox_t = _st_xy(ro_ts, 512.0, float(pair[0]), tilt=t_act)
                _, sy_bb_t = _st_xy(ro_ts, 512.0, float(pair[1]), tilt=t_act)

            s.set(stageX=blk_sx, stageY=sy_ox_t, mag=4000.0, tilt=t_c)
            s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
            im_ox, ro_ox = _acq(s, "1024x768", 2.0e-6)
            r_ox = measure_cladding_step_wall(im_ox, float(ro_ox["pixel"]), t_act, wall_kind="oxide")

            s.set(stageX=blk_sx, stageY=sy_bb_t, mag=4000.0, tilt=t_c)
            s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
            im_sin, ro_sin = _acq(s, "1024x768", 2.0e-6)
            r_sin = measure_cladding_step_wall(im_sin, float(ro_sin["pixel"]), t_act, wall_kind="sin")
            clad_ratios[str(t_c)] = {
                "h_ox_um": round(r_ox.value * 1e6, 4),
                "h_sin_um": round(r_sin.value * 1e6, 4),
                "ratio": round(r_ox.value / max(r_sin.value, 1e-12), 4),
                "ox_mode": r_ox.diagnostics.get("mode"),
                "sin_mode": r_sin.diagnostics.get("mode"),
            }

        return {
            "um-pic-grating-pitch": float(gp.value),
            "um-pic-grating-duty": float(gd.value),
            "um-pic-spiral-pitch": float(sp_res.value),
            "um-pic-cladding": 0.5 * (clad_ratios["0.55"]["ratio"] + clad_ratios["0.68"]["ratio"]),
            "cladding_dual": clad_ratios,
        }
    finally:
        s.close()


def _ref_asic(c: Client, seed: int) -> dict[str, Any]:
    s = _open_sandbox(c, "asic", seed)
    try:
        s.set(stageX=0.0, stageY=480e-6, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0, detector="bse", hv=20000, spot=4, mag=120.0)
        for act in ("autoSource", "autoLens", "autoStigCentre", "autoCB", "autoFocus"):
            s.act(act)
        def _find_p(im_r: np.ndarray) -> list[tuple[float, float]]:
            u8_p = cv2.normalize(im_r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            _, bw_p = cv2.threshold(u8_p, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            op_p = cv2.morphologyEx(bw_p, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
            n_l, _, st_l, ct_l = cv2.connectedComponentsWithStats(op_p)
            return [(ct_l[i][0], ct_l[i][1]) for i in range(1, n_l) if st_l[i][2] >= 36 and st_l[i][3] >= 36 and 0.75 <= st_l[i][2] / max(st_l[i][3], 1) <= 1.33]

        im_p, ro_p = _acq(s, "512x384", 5e-7)
        pads = _find_p(im_p)
        for sxa, sya in ((0.0, -480e-6), (480e-6, 0.0), (-480e-6, 0.0)):
            if pads:
                break
            s.set(stageX=sxa, stageY=sya)
            im_p, ro_p = _acq(s, "512x384", 5e-7)
            pads = _find_p(im_p)
        bp = min(pads, key=lambda q: abs(q[0] - 512) + abs(q[1] - 384))
        pxm, pym = _st_xy(ro_p, float(bp[0]), float(bp[1]))
        s.set(stageX=pxm, stageY=pym, detector="bse", hv=15000, spot=4, mag=800.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_pad, ro_pad = _acq(s, "1024x768", 2.0e-6)
        pad_res = measure_bond_pad(im_pad, float(ro_pad["pixel"]))

        out: dict[str, Any] = {"um-asic-pad": float(pad_res.value)}
        s.set(stageX=0.0, stageY=0.0, detector="etd", hv=4000, spot=2, mag=100.0)
        s.act("autoCB"); s.act("autoFocus")
        im100, ro100 = _acq(s, "512x384", 5e-7)
        wx0, wy0, wbx, wby = find_asic_stepped_window(im100)
        wsx, wsy = _st_xy(ro100, wx0 + 0.5 * wbx, wy0 + 0.5 * wby)
        s.set(stageX=wsx, stageY=wsy, mag=250.0)
        s.act("autoCB"); s.act("autoFocus")
        im250, ro250 = _acq(s, "512x384", 5e-7)

        for cid, ln, hv, mag in [
            ("um-asic-m1-width", "M1", 15000, 18000.0),
            ("um-asic-m2-width", "M2", 18000, 12000.0),
            ("um-asic-m3-width", "M3", 18000, 10000.0),
            ("um-asic-m4-width", "M4", 18000, 6000.0),
        ]:
            (x0, y0, x1, y1), _, _ = locate_asic_layer_band_with_margin(im250, target_layer=ln)
            bx, by = _st_xy(ro250, 0.5 * (x0 + x1), 0.5 * (y0 + y1))
            s.set(stageX=bx, stageY=by, detector="bse", hv=hv, spot=3, mag=mag)
            s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
            im_m, ro_m = _acq(s, "1024x768", 2.0e-6)
            out[cid] = float(measure_asic_single_layer_track(im_m, float(ro_m["pixel"]), ln).value)
        return out
    finally:
        s.close()


def _ref_metalens(c: Client, seed: int) -> dict[str, Any]:
    s = _open_sandbox(c, "metalens", seed)
    try:
        s.set(stageX=0.0, stageY=0.0, rot=0.0, srot=0.0, tilt=0.0, bsX=0.0, bsY=0.0, detector="etd", hv=5000, spot=2, mag=180.0)
        for act in ("autoSource", "autoLens", "autoStigCentre", "autoCB", "autoFocus", "autoStig"):
            s.act(act)
        im_ov, ro_ov = _acq(s, "1024x768", 1.5e-6)
        c_res = measure_circle_diameter(im_ov, float(ro_ov["pixel"]))
        r_px = float(c_res.diagnostics["r_px"])
        cx_h, cy_h = float(c_res.diagnostics["cx"]), float(c_res.diagnostics["cy"])
        lx, ly = _st_xy(ro_ov, cx_h - r_px, cy_h)
        rx, ry = _st_xy(ro_ov, cx_h + r_px, cy_h)
        s.set(stageX=lx, stageY=ly, mag=1500.0); s.act("autoFocus"); im_l, ro_l = _acq(s, "1024x768", 1.0e-6)
        el = measure_metalens_rim_edge(im_l, float(ro_l["pixel"]), "left")
        s.set(stageX=rx, stageY=ry, mag=1500.0); s.act("autoFocus"); im_r, ro_r = _acq(s, "1024x768", 1.0e-6)
        er = measure_metalens_rim_edge(im_r, float(ro_r["pixel"]), "right")
        xl_w, _ = _st_xy(ro_l, float(el.diagnostics["x_px"]), 384.0)
        xr_w, _ = _st_xy(ro_r, float(er.diagnostics["x_px"]), 384.0)
        d_rim_raw = abs(xl_w - xr_w) if (el.confidence >= 0.85 and er.confidence >= 0.85) else float(c_res.value)
        if c_res.value > 0 and abs(d_rim_raw - float(c_res.value)) / float(c_res.value) <= 0.015:
            d_rim = d_rim_raw
        else:
            d_rim = float(c_res.value)

        tx_c, ty_c, _ = find_metalens_test_area(im_ov)
        tx, ty = _st_xy(ro_ov, tx_c, ty_c)
        s.set(stageX=tx, stageY=ty, detector="etd", hv=5000, spot=2, mag=10000.0)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_lat, ro_lat = _acq(s, "1024x768", 2.0e-6)
        lat = measure_lattice_period(im_lat, float(ro_lat["pixel"]))

        t_mag = round(float(np.clip(0.127 / (1024.0 * (float(lat.value) / 95.0)), 14000.0, 40000.0)) / 100.0) * 100.0
        s.set(stageX=tx + 4e-6, stageY=ty, detector="etd", hv=2000, spot=2, mag=t_mag)
        s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
        im_pil, ro_pil = _acq(s, "1024x768", 2.0e-6)
        pil = measure_pillar_diameter(im_pil, float(ro_pil["pixel"]))

        return {
            "um-lens-diameter": float(d_rim),
            "lens_circle_fit_m": float(c_res.value),
            "um-lens-period": float(lat.value),
            "um-lens-pillar-diameter": float(pil.value),
        }
    finally:
        s.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--out-dir", type=Path, default=Path("runs/c33_sandbox_bench_v2"))
    parser.add_argument("--key-env", default="SEMTWIN_KEY")
    args = parser.parse_args()

    sec = EnvSecrets.from_env()
    if args.key_env != "SEMTWIN_KEY":
        val = os.environ.get(args.key_env, "")
        if not val:
            raise RuntimeError(f"Missing env key {args.key_env}")
        sec = replace(sec, semtwin_key=val)
    c = _make_client(sec)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch 16 Challenge 3.3 task definitions READ-ONLY (never start/submit!)
    ch_list = [ch for ch in c.challenges() if ch["id"].startswith("um-")]
    ch_specs = [c.challenge(ch["id"]) for ch in ch_list]
    print(f"Loaded {len(ch_specs)} Challenge 3.3 task specs (read-only).", flush=True)

    all_runs: list[dict[str, Any]] = []
    try:
        for seed in args.seeds:
            print(f"\n==================== SEED {seed} ====================", flush=True)
            refs: dict[str, Any] = {}
            refs.update(_ref_soimems(c, seed))
            refs.update(_ref_photonic(c, seed))
            refs.update(_ref_asic(c, seed))
            refs.update(_ref_metalens(c, seed))
            print(f"Computed independent references for seed {seed}:", json.dumps(refs, indent=2), flush=True)

            agent = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", use_dinov2=False, save_telemetry_dir=out_dir / f"s{seed}"), secrets=sec)
            for idx_c, ch in enumerate(ch_specs):
                cid = ch["id"]
                sp = ch["specimen"]
                tol = float(ch["answer_format"]["tolerance"])
                s = _open_sandbox(c, sp, seed)
                try:
                    # Misalign exactly like competition sandbox (randomizer + misalign)
                    rng = random.Random(seed * 1000 + idx_c)
                    st0 = s.get()
                    s.set(**randomizer.sandbox_settings(st0, rng))
                    s.act("misalign")
                    proxy = BlockedAutoSessionProxy(s)
                    res = agent.solve(proxy, ch, dry_run=True)
                finally:
                    s.close()

                pred = float(res.answer["value"])
                ref = float(refs[cid])
                rel_err = abs(pred - ref) / max(abs(ref), 1e-18)
                tb = {}
                tel_p = out_dir / f"s{seed}" / cid / "telemetry.json"
                if tel_p.exists():
                    tb = json.loads(tel_p.read_text()).get("timing_breakdown", {})
                nw_s = float(tb.get("non_wait_wall_s", res.wall_elapsed_s))
                wall_s = float(res.wall_elapsed_s)
                http_calls = int(tb.get("http_calls", 0))
                eu_wall_s = max(0.2, wall_s - 0.30 * http_calls)
                q = max(0.0, 1.0 - 0.5 * (rel_err / tol)) if rel_err <= tol else 0.0
                score = 1000.0 * q * math.exp(-wall_s / 500.0) - 50.0 * res.touch_alarms
                score_eu = 1000.0 * q * math.exp(-eu_wall_s / 500.0) - 50.0 * res.touch_alarms
                row = {
                    "seed": seed,
                    "id": cid,
                    "specimen": sp,
                    "pred": pred,
                    "ref": ref,
                    "rel_err_pct": round(rel_err * 100.0, 4),
                    "tol_pct": round(tol * 100.0, 2),
                    "within_tol": rel_err <= tol,
                    "actions": res.actions_used,
                    "frames": res.frames_acquired,
                    "http_calls": http_calls,
                    "non_wait_s": round(nw_s, 3),
                    "total_wall_s": round(wall_s, 2),
                    "eu_wall_est_s": round(eu_wall_s, 2),
                    "alarms": res.touch_alarms,
                    "proj_score": round(score, 2),
                    "proj_score_eu": round(score_eu, 2),
                }
                all_runs.append(row)
                print(
                    f"  {cid:22s} | pred={pred:10.4e} ref={ref:10.4e} | err={row['rel_err_pct']:6.3f}%/{row['tol_pct']:4.1f}% "
                    f"| acts={row['actions']:2d} fr={row['frames']:2d} http={row['http_calls']:2d} wall={row['total_wall_s']:5.2f}s | sc={row['proj_score']:6.2f} (eu={row['proj_score_eu']:6.2f})",
                    flush=True,
                )

            seed_rows = [r for r in all_runs if r["seed"] == seed]
            tot_sc = sum(r["proj_score"] for r in seed_rows)
            tot_eu = sum(r["proj_score_eu"] for r in seed_rows)
            print(f"---> SEED {seed} PROJECTED TOTAL: {tot_sc:.2f} / 16000 (EU est: {tot_eu:.2f}) | open sessions: {len(c.sessions())}", flush=True)
    finally:
        open_s = c.sessions()
        for s_obj in c.sessions():
            try:
                s_obj.close()
            except Exception:
                pass
        assert len(c.sessions()) == 0, f"Leaked sessions: {c.sessions()}"
        c.close()

    (out_dir / "summary.json").write_text(json.dumps(all_runs, indent=2))
    print(f"\nSaved {len(all_runs)} rows to {out_dir / 'summary.json'} (open sessions: 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
