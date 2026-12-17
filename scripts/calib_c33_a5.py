"""A5: stig/focus sensitivity at actual measurement mags + analytic column-solve prototype (sandbox only)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import randomizer
from calib_c33_timing_physics import _acq, _align_factory, _client, _open, _px
from sem_agent.agent import UniversalSEMAgent
from sem_agent.alignment import fft_sharpness
from sem_agent.perception.defect_detectors import (
    find_asic_stepped_window,
    find_mems_comb_banks_checked,
    find_metalens_test_area,
    locate_asic_layer_band_with_margin,
)
from sem_agent.perception.metrology import (
    measure_asic_single_layer_track,
    measure_grating,
    measure_lattice_period,
    measure_mems_comb,
    measure_pillar_diameter,
)

OUT = Path("runs/c33_calib")


def _xy(ro: dict[str, Any], u: float, v: float) -> tuple[float, float]:
    st = ro["stage"]
    px = float(ro["pixel"])
    return float(st["x"]) - (u - 512.0) * px, float(st["y"]) - (v - 384.0) * px


def _optimum(s: Any) -> tuple[float, float, float]:
    s.act("autoFocus")
    s.wait(0.8)
    s.act("autoStig")
    s.wait(0.8)
    st = s.get()
    wd = float(s.readouts()["stage"]["wd"])
    return float(st["stigX"]), float(st["stigY"]), wd


def _sweep(s: Any, base_set: dict[str, Any], measure, S: tuple[float, float], wd: float, tag: str) -> list[dict[str, Any]]:
    f0 = wd - 85e-6
    rows = []
    for sname, (sx, sy) in (("S*", S), ("0", (0.0, 0.0)), ("S*/2", (S[0] / 2, S[1] / 2))):
        for dname, df in (("f+2", 2e-6), ("f+12", 12e-6)):
            s.set(**base_set, stigX=sx, stigY=sy, focus=f0 + df)
            img, ro = _acq(s, "1024x768", 2e-6)
            row = {"tag": tag, "stig": sname, "focus": dname, "fft_tot": float(fft_sharpness(img, "tot"))}
            try:
                row.update(measure(img, float(ro["pixel"])))
            except Exception as exc:  # noqa: BLE001
                row["err"] = str(exc)[:80]
            rows.append(row)
    ref = rows[0]
    for r in rows:
        for k in list(r.keys()):
            if k in ("tag", "stig", "focus", "err") or k.startswith("rel_"):
                continue
            if isinstance(r[k], float) and isinstance(ref.get(k), float) and ref[k]:
                r["rel_" + k] = (r[k] - ref[k]) / abs(ref[k])
    for r in rows:
        print(tag, r["stig"], r["focus"], {k: round(v, 4) for k, v in r.items() if k.startswith("rel_") or k == "fft_tot"}, flush=True)
    return rows


def exp_stig(c: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for seed in (7, 42):
        # ---- soimems
        s = _open(c, "soimems", seed)
        try:
            _align_factory(s)
            s.set(detector="etd", hv=5000, spot=2, mag=150.0)
            s.act("autoCB"); s.act("autoFocus")
            img, ro = _acq(s, "1024x768", 8e-7)
            banks, _ = find_mems_comb_banks_checked(img)
            cx, cy = _xy(ro, 0.5 * (banks[0][0] + banks[0][2]), 0.5 * (banks[0][1] + banks[0][3]))
            mode = dict(stageX=cx, stageY=cy, detector="bse", hv=10000, spot=3, mag=3500.0)
            s.set(**mode)
            S0x, S0y, wd = _optimum(s)
            s.act("autoCB")
            out[f"soimems_s{seed}_S"] = [S0x, S0y]

            def m_comb(im, px):
                return {
                    "width_um": measure_mems_comb(im, px, "width").value * 1e6,
                    "gap_um": measure_mems_comb(im, px, "gap_narrow").value * 1e6,
                    "pitch_um": measure_mems_comb(im, px, "moving_pitch").value * 1e6,
                }
            out[f"soimems_s{seed}_3500"] = _sweep(s, mode, m_comb, (S0x, S0y), wd, f"mems3500_s{seed}")
            mode18 = dict(mode, mag=1800.0)
            out[f"soimems_s{seed}_1800"] = _sweep(s, mode18, lambda im, px: {"pitch_um": measure_mems_comb(im, px, "moving_pitch").value * 1e6}, (S0x, S0y), wd, f"mems1800_s{seed}")
        finally:
            s.close()
        # ---- metalens
        s = _open(c, "metalens", seed)
        try:
            _align_factory(s)
            s.set(stageX=0.0, stageY=0.0, detector="etd", hv=5000, spot=2, mag=180.0)
            s.act("autoCB"); s.act("autoFocus")
            img, ro = _acq(s, "1024x768", 1.2e-6)
            _, _, tb = find_metalens_test_area(img)
            tx, ty = _xy(ro, tb[0] + 0.5 * tb[2], tb[1] + 0.5 * tb[3])
            mode = dict(stageX=tx, stageY=ty, detector="etd", hv=4000, spot=2, mag=10000.0)
            s.set(**mode)
            Sx, Sy, wd = _optimum(s)
            s.act("autoCB")
            out[f"metalens_s{seed}_S"] = [Sx, Sy]
            rows_lat = _sweep(s, mode, lambda im, px: {"period_nm": measure_lattice_period(im, px).value * 1e9}, (Sx, Sy), wd, f"lat10k_s{seed}")
            out[f"metalens_s{seed}_lat"] = rows_lat
            P = rows_lat[0]["period_nm"] * 1e-9
            tmag = round(float(np.clip(0.127 / (1024.0 * (P / 95.0)), 12000.0, 50000.0)) / 100.0) * 100.0
            modep = dict(mode, mag=tmag)
            s.set(**modep)
            s.act("autoCB"); s.act("autoFocus"); s.act("autoStig")
            Sx2, Sy2 = float(s.get()["stigX"]), float(s.get()["stigY"])
            out[f"metalens_s{seed}_pil"] = _sweep(s, modep, lambda im, px: {"pillar_nm": measure_pillar_diameter(im, px).value * 1e9}, (Sx2, Sy2), wd, f"pil{int(tmag)}_s{seed}")
        finally:
            s.close()
    # ---- asic s7
    s = _open(c, "asic", 7)
    try:
        _align_factory(s)
        s.set(stageX=0.0, stageY=0.0, detector="etd", hv=4000, spot=2, mag=100.0)
        s.act("autoCB"); s.act("autoFocus")
        im100, ro100 = _acq(s, "1024x768", 1e-6)
        wx0, wy0, wbx, wby = find_asic_stepped_window(im100)
        wsx, wsy = _xy(ro100, wx0 + 0.5 * wbx, wy0 + 0.5 * wby)
        s.set(stageX=wsx, stageY=wsy, mag=250.0)
        s.act("autoCB"); s.act("autoFocus")
        im250, ro250 = _acq(s, "1024x768", 1e-6)
        for ln, hv, mag in (("M1", 15000, 18000.0), ("M4", 18000, 6000.0)):
            (x0, y0, x1, y1), _, _ = locate_asic_layer_band_with_margin(im250, target_layer=ln)
            bx, by = _xy(ro250, 0.5 * (x0 + x1), 0.5 * (y0 + y1))
            mode = dict(stageX=bx, stageY=by, detector="bse", hv=hv, spot=3, mag=mag)
            s.set(**mode)
            Sx, Sy, wd = _optimum(s)
            s.act("autoCB")
            out[f"asic_s7_{ln}"] = _sweep(s, mode, lambda im, px, ln=ln: {"w_nm": measure_asic_single_layer_track(im, px, ln).value * 1e9}, (Sx, Sy), wd, f"asic{ln}")
    finally:
        s.close()
    # ---- photonic s7 grating
    s = _open(c, "photonic", 7)
    try:
        _align_factory(s)
        s.set(stageX=0.0, stageY=0.0, detector="bse", hv=25000, spot=4, mag=100.0)
        s.act("autoCB"); s.act("autoFocus")
        im100, ro100 = _acq(s, "512x384", 5e-7)
        fov = im100.astype(np.float32)
        sub = cv2.GaussianBlur(fov[130:260, 20:260], (9, 9), 2.5)
        iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
        lfx, lfy = _xy(ro100, float(20 + ix), float(130 + iy))
        s.set(stageX=lfx, stageY=lfy, detector="etd", hv=5000, spot=2, mag=1500.0)
        s.act("autoCB"); s.act("autoFocus")
        ims, ros = _acq(s, "512x384", 5e-7)
        ug, vg, snr = UniversalSEMAgent._find_periodic_grating_roi(ims, float(ros["pixel"]))
        prof = ims[int(vg) - 48: int(vg) + 48, max(0, int(ug) - 80): int(ug) + 80].astype(np.float64).mean(axis=0)
        sp = np.abs(np.fft.rfft((prof - prof.mean()) * np.hanning(len(prof))))
        k = int(np.argmax(sp[2:])) + 2
        out["grating_scout"] = {"ug": ug, "vg": vg, "snr": snr, "fft_period_nm": len(prof) / k * float(ros["pixel"]) * 1e9}
        print("grating scout", out["grating_scout"], flush=True)
        gx, gy = _xy(ros, ug, vg)
        mode = dict(stageX=gx, stageY=gy, detector="etd", hv=5000, spot=2, mag=6000.0)
        s.set(**mode)
        Sx, Sy, wd = _optimum(s)
        s.act("autoCB")
        out["grating"] = _sweep(
            s, mode,
            lambda im, px: {"pitch_nm": measure_grating(im, px, "pitch").value * 1e9, "duty": measure_grating(im, px, "duty").value},
            (Sx, Sy), wd, "grating",
        )
    finally:
        s.close()
    return out


# ------------------------------------------------------------------ column solve
KEYS = ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")
A_GT, A_GS = 1.0 / 0.06, 1.0 / 0.1
K_AP, K_SC = 29.7, 65.0


def _read_meta(ro: dict[str, Any]) -> tuple[float, float, float]:
    p = ro.get("panel") or {}
    return float(ro.get("gunTransmission", float("nan"))), _px(p.get("apMeta")), _px(p.get("scMeta"))


def _probe_solve(s: Any, x0: dict[str, float], T0: float, ap0: float, sc0: float, d: float, calls: list[int]) -> dict[str, Any]:
    probes = [
        {"gtX": +d, "apX": +d, "scX": +d},
        {"gtY": +d, "apY": +d, "scY": +d},
        {"gsX": +d, "apX": -d, "scX": -d},
        {"gsY": +d, "apY": -d, "scY": -d},
    ]
    res = []
    for p in probes:
        vals = {k: x0[k] + p.get(k, 0.0) for k in KEYS}
        s.set(**vals)
        w = s.wait(0.15)
        calls[0] += 2
        res.append(_read_meta(w["readouts"]))
    lnT0 = math.log(max(T0, 1e-12))
    sol: dict[str, float] = {}
    flags = []
    for key, idx, a in (("gtX", 0, A_GT), ("gtY", 1, A_GT), ("gsX", 2, A_GS), ("gsY", 3, A_GS)):
        T = res[idx][0]
        if T < 1e-9:
            flags.append("gun_underflow")
        dl = math.log(max(T, 1e-12)) - lnT0
        delta = -dl / (2 * a * d) - d / 2
        sol[key] = x0[key] - delta
    for name, mi, k_cal in (("ap", 1, K_AP), ("sc", 2, K_SC)):
        r0 = (ap0 if name == "ap" else sc0)
        ks = []
        for ax, (ip, im_) in (("X", (0, 2)), ("Y", (1, 3))):
            rp, rm = res[ip][mi], res[im_][mi]
            ks.append((rp ** 2 + rm ** 2 - 2 * r0 ** 2) / (2 * d * d))
        k2 = float(np.mean([k for k in ks if k > 0])) if any(k > 0 for k in ks) else k_cal ** 2
        for ax, (ip, im_) in (("X", (0, 2)), ("Y", (1, 3))):
            rp, rm = res[ip][mi], res[im_][mi]
            sol[f"{name}{ax}"] = x0[f"{name}{ax}"] - (rp ** 2 - rm ** 2) / (4 * d * k2)
        sol[f"_k_{name}"] = math.sqrt(k2)
        sol[f"_k_{name}_axes"] = [math.sqrt(max(k, 0)) for k in ks]
    sol["_flags"] = flags
    return sol


def solve_column(s: Any, d: float = 0.2) -> dict[str, Any]:
    t0 = time.monotonic()
    calls = [1]
    st = s.state()
    x0 = {k: float(st["controls"][k]) for k in KEYS}
    T0, ap0, sc0 = _read_meta(st["readouts"])
    waited = False
    if math.isnan(ap0) or math.isnan(sc0):
        w = s.wait(0.15)
        calls[0] += 1
        T0, ap0, sc0 = _read_meta(w["readouts"])
        waited = True
    rec: dict[str, Any] = {"start": {"T": T0, "ap": ap0, "sc": sc0}, "needed_base_wait": waited}
    sol = _probe_solve(s, x0, T0, ap0, sc0, d, calls)
    new = {k: float(np.clip(sol[k], -1.0, 1.0)) for k in KEYS}
    s.set(**new)
    w = s.wait(0.15)
    calls[0] += 2
    T1, ap1, sc1 = _read_meta(w["readouts"])
    rec["first"] = {"T": T1, "ap": ap1, "sc": sc1, "k_ap": sol["_k_ap"], "k_sc": sol["_k_sc"], "k_ap_axes": sol["_k_ap_axes"], "k_sc_axes": sol["_k_sc_axes"], "flags": sol["_flags"]}
    rec["refined"] = False
    if T1 < 0.985 or ap1 > 0.5 or sc1 > 0.5:
        rec["refined"] = True
        sol2 = _probe_solve(s, new, T1, ap1, sc1, 0.1, calls)
        new = {k: float(np.clip(sol2[k], -1.0, 1.0)) for k in KEYS}
        s.set(**new)
        w = s.wait(0.15)
        calls[0] += 2
        T1, ap1, sc1 = _read_meta(w["readouts"])
    rec.update({"final": {"T": T1, "ap": ap1, "sc": sc1}, "calls": calls[0], "wall_s": time.monotonic() - t0, "solved": new})
    return rec


def exp_column(c: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec, seed in (("soimems", 7), ("soimems", 42), ("soimems", 101), ("photonic", 7), ("asic", 42)):
        s = _open(c, spec, seed)
        try:
            s.set(**randomizer.sandbox_settings(s.get(), random.Random(seed * 13)))
            s.act("misalign")
            rec = solve_column(s)
            for a in ("autoSource", "autoLens", "autoStigCentre"):
                s.act(a)
            st = s.get()
            rec["auto_values"] = {k: float(st[k]) for k in KEYS}
            rec["delta_vs_auto"] = {k: rec["solved"][k] - rec["auto_values"][k] for k in KEYS}
            out[f"{spec}_s{seed}"] = rec
            print(spec, seed, "calls", rec["calls"], "wall %.1f" % rec["wall_s"], "start", rec["start"], "first", {k: rec["first"][k] for k in ("T", "ap", "sc")},
                  "refined", rec["refined"], "final", rec["final"],
                  "k_ap", [round(x, 1) for x in rec["first"]["k_ap_axes"]], "k_sc", [round(x, 1) for x in rec["first"]["k_sc_axes"]],
                  "dAuto", {k: round(v, 3) for k, v in rec["delta_vs_auto"].items()}, flush=True)
        finally:
            s.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-env", default="SEMTWIN_KEY")
    ap.add_argument("--exp", choices=["stig", "column"], required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = _client(args.key_env)
    try:
        t0 = time.monotonic()
        res = {"stig": exp_stig, "column": exp_column}[args.exp](c)
        res["_elapsed_s"] = time.monotonic() - t0
        (OUT / f"a5_{args.exp}.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"== {args.exp} done in {res['_elapsed_s']:.1f}s", flush=True)
    finally:
        for s in c.sessions():
            try:
                s.close()
            except Exception:
                pass
        print("open sessions at exit:", len(c.sessions()))
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
