"""High-fidelity offline Virtual SEM simulator matching semtwin.Session API."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import cv2
import numpy as np
from semtwin import TwinError


@dataclass
class LocalBenchmarkTask:
    """One offline benchmark task with challenge metadata and exact hidden ground truth."""

    challenge: dict[str, Any]
    specimen: str
    seed: int
    truth: dict[str, Any]


def _default_controls() -> dict[str, Any]:
    return {
        "hv": 10000.0,
        "mag": 400.0,
        "focus": 0.010,
        "spot": 3.0,
        "dwell": 1.0e-6,
        "contrast": 50.0,
        "brightness": 0.0,
        "stigX": 0.0,
        "stigY": 0.0,
        "stageX": 0.0,
        "stageY": 0.0,
        "wd": 0.010,
        "tilt": 0.0,
        "rot": 0.0,
        "srot": 0.0,
        "bsX": 0.0,
        "bsY": 0.0,
        "gtX": 0.0,
        "gtY": 0.0,
        "gsX": 0.0,
        "gsY": 0.0,
        "apX": 0.0,
        "apY": 0.0,
        "scX": 0.0,
        "scY": 0.0,
        "res": "1024x768",
        "detector": "etd",
    }


_CONTROL_SCHEMA: list[dict[str, Any]] = [
    {"key": "hv", "label": "High Voltage", "kind": "number", "unit": "V", "min": 500.0, "max": 30000.0},
    {"key": "mag", "label": "Magnification", "kind": "number", "unit": "", "min": 50.0, "max": 500000.0},
    {"key": "focus", "label": "Focus", "kind": "number", "unit": "m", "min": 0.0015, "max": 0.04},
    {"key": "spot", "label": "Spot Size", "kind": "number", "unit": "", "min": 1.0, "max": 10.0},
    {"key": "dwell", "label": "Dwell Time", "kind": "number", "unit": "s", "min": 1e-7, "max": 1e-4},
    {"key": "contrast", "label": "Contrast", "kind": "number", "unit": "%", "min": 0.0, "max": 100.0},
    {"key": "brightness", "label": "Brightness", "kind": "number", "unit": "%", "min": -100.0, "max": 100.0},
    {"key": "stigX", "label": "Stig X", "kind": "number", "unit": "", "min": -0.5, "max": 0.5},
    {"key": "stigY", "label": "Stig Y", "kind": "number", "unit": "", "min": -0.5, "max": 0.5},
    {"key": "stageX", "label": "Stage X", "kind": "number", "unit": "m", "min": -0.0006, "max": 0.0006},
    {"key": "stageY", "label": "Stage Y", "kind": "number", "unit": "m", "min": -0.0006, "max": 0.0006},
    {"key": "wd", "label": "Working Distance", "kind": "number", "unit": "m", "min": 0.003, "max": 0.04},
    {"key": "tilt", "label": "Stage Tilt", "kind": "number", "unit": "rad", "min": -0.2, "max": 1.05},
    {"key": "rot", "label": "Stage Rotation", "kind": "number", "unit": "rad", "min": -6.3, "max": 6.3},
    {"key": "srot", "label": "Scan Rotation", "kind": "number", "unit": "rad", "min": -3.15, "max": 3.15},
    {"key": "bsX", "label": "Beam Shift X", "kind": "number", "unit": "m", "min": -5e-5, "max": 5e-5},
    {"key": "bsY", "label": "Beam Shift Y", "kind": "number", "unit": "m", "min": -5e-5, "max": 5e-5},
    {"key": "gtX", "label": "Gun Tilt X", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "gtY", "label": "Gun Tilt Y", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "gsX", "label": "Gun Shift X", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "gsY", "label": "Gun Shift Y", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "apX", "label": "Aperture X", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "apY", "label": "Aperture Y", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "scX", "label": "Stig Center X", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "scY", "label": "Stig Center Y", "kind": "number", "unit": "", "min": -1.0, "max": 1.0},
    {"key": "res", "label": "Resolution", "kind": "select", "options": ["1024x768", "512x384", "256x192", "128x96", "64x48"]},
    {"key": "detector", "label": "Detector", "kind": "select", "options": ["etd", "bse", "inlens", "lvd"]},
]


class LocalSEMSession:
    """Offline Virtual SEM session implementing the exact semtwin.Session contract."""

    def __init__(
        self,
        specimen: str = "soimems",
        seed: int = 42,
        challenge: dict[str, Any] | None = None,
        truth: dict[str, Any] | None = None,
        start_controls: dict[str, Any] | None = None,
        locked_actions: list[str] | None = None,
    ) -> None:
        self.id = f"local-{specimen}-{seed}"
        self.specimen = specimen
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.challenge = challenge
        self.clock = {"mode": "simulated", "scale": 1.0}
        self.truth = dict(truth or {})

        self.controls = _default_controls()
        if challenge and isinstance(challenge.get("start", {}).get("controls"), dict):
            self.controls.update(challenge["start"]["controls"])
        if start_controls:
            self.controls.update(start_controls)

        self.locked = set(locked_actions or (challenge.get("locked", []) if challenge else []))
        self.actions_list = [
            a
            for a in (
                "vent", "pump", "load", "unload", "beamOn", "beamOff",
                "freeze", "resume", "autoFocus", "autoStig", "zeroStig",
                "autoCB", "autoContrast", "autoBrightness", "photo", "home",
                "autoLens", "autoStigCentre", "autoSource",
            )
            if a not in self.locked
        ]

        # Hidden column calibration targets (aligned when controls == targets)
        self._col_target = {
            "gtX": float(self.truth.get("gtX_target", 0.0)),
            "gtY": float(self.truth.get("gtY_target", 0.0)),
            "gsX": float(self.truth.get("gsX_target", 0.0)),
            "gsY": float(self.truth.get("gsY_target", 0.0)),
            "apX": float(self.truth.get("apX_target", 0.0)),
            "apY": float(self.truth.get("apY_target", 0.0)),
            "scX": float(self.truth.get("scX_target", 0.0)),
            "scY": float(self.truth.get("scY_target", 0.0)),
        }

        self.sim_t = 0.5
        self.start_wall = time.monotonic()
        self.frame_idx = 0
        self.actions_used = 0
        self.attempts_used = 0
        self.touch_alarms = 0
        self.wd_min = 0.003
        self.status = "open"
        self._last_img: np.ndarray | None = None

        # Parametric geometry for each specimen (in metres)
        self._init_specimen_params()

    def _init_specimen_params(self) -> None:
        r = self.rng
        self.geom: dict[str, Any] = {}
        if self.specimen == "soimems":
            w_m = float(self.truth.get("mems_width", r.uniform(2.8e-6, 4.5e-6)))
            w_f = float(self.truth.get("mems_fixed_width", w_m * r.uniform(0.92, 1.08)))
            g_n = float(self.truth.get("mems_gap_narrow", r.uniform(1.6e-6, 2.8e-6)))
            g_w = float(self.truth.get("mems_gap_wide", g_n * r.uniform(1.6, 2.2)))
            h_f = float(self.truth.get("mems_height", r.uniform(12.0e-6, 22.0e-6)))
            self.geom = {
                "center": (float(self.truth.get("roi_x", 0.0)), float(self.truth.get("roi_y", 0.0))),
                "w_move": w_m,
                "w_fix": w_f,
                "g_narrow": g_n,
                "g_wide": g_w,
                "height": h_f,
                "moving_pitch": w_m + g_n + w_f + g_w,
            }
        elif self.specimen == "photonic":
            g_pitch = float(self.truth.get("pic_grating_pitch", r.uniform(0.65e-6, 1.10e-6)))
            g_duty = float(self.truth.get("pic_grating_duty", r.uniform(0.40, 0.62)))
            sp_pitch = float(self.truth.get("pic_spiral_pitch", r.uniform(1.8e-6, 3.2e-6)))
            h_sin = float(self.truth.get("pic_sin_height", r.uniform(0.6e-6, 1.1e-6)))
            ratio = float(self.truth.get("pic_cladding_ratio", r.uniform(1.6, 2.8)))
            h_ox = h_sin * ratio
            self.geom = {
                "grating_center": (-120e-6, 0.0),
                "spiral_center": (0.0, 0.0),
                "cladding_center": (120e-6, 0.0),
                "grating_pitch": g_pitch,
                "grating_duty": g_duty,
                "spiral_pitch": sp_pitch,
                "h_sin": h_sin,
                "h_ox": h_ox,
                "cladding_ratio": ratio,
            }
        elif self.specimen == "asic":
            pad_side = float(self.truth.get("asic_pad_side", r.uniform(55e-6, 85e-6)))
            m_widths = [
                float(self.truth.get("asic_m1", r.uniform(0.9e-6, 1.4e-6))),
                float(self.truth.get("asic_m2", r.uniform(1.6e-6, 2.3e-6))),
                float(self.truth.get("asic_m3", r.uniform(2.6e-6, 3.6e-6))),
                float(self.truth.get("asic_m4", r.uniform(4.0e-6, 5.5e-6))),
            ]
            self.geom = {
                "pad_center": (-100e-6, 0.0),
                "bands_center": (100e-6, 0.0),
                "pad_side": pad_side,
                "m_widths": m_widths,
            }
        elif self.specimen == "metalens":
            lens_d = float(self.truth.get("lens_diameter", r.uniform(70e-6, 110e-6)))
            lat_p = float(self.truth.get("lens_period", r.uniform(0.75e-6, 1.25e-6)))
            pil_d = float(self.truth.get("lens_pillar", lat_p * r.uniform(0.38, 0.55)))
            self.geom = {
                "lens_center": (-80e-6, 0.0),
                "lattice_center": (120e-6, 0.0),
                "lens_diameter": lens_d,
                "lattice_period": lat_p,
                "pillar_diameter": pil_d,
            }

        # Optional Challenge 3.2 defect injection
        self.defect = self.truth.get("defect")

    def schema(self) -> dict[str, Any]:
        controls = []
        for c in _CONTROL_SCHEMA:
            item = dict(c)
            item["value"] = self.controls.get(c["key"])
            controls.append(item)
        return {"version": 1, "controls": controls, "actions": list(self.actions_list)}

    def get(self) -> dict[str, Any]:
        return dict(self.controls)

    def _frame_time(self) -> float:
        rw, rh = (int(x) for x in str(self.controls.get("res", "1024x768")).split("x"))
        return float(rw * rh * float(self.controls.get("dwell", 1e-6)))

    def _column_metrics(self) -> tuple[float, float, float]:
        g_err = math.sqrt(
            (self.controls["gtX"] - self._col_target["gtX"]) ** 2
            + (self.controls["gtY"] - self._col_target["gtY"]) ** 2
            + 0.7 * (self.controls["gsX"] - self._col_target["gsX"]) ** 2
            + 0.7 * (self.controls["gsY"] - self._col_target["gsY"]) ** 2
        )
        gun_t = float(max(0.05, math.exp(-3.5 * g_err * g_err)))
        ap_err = math.hypot(self.controls["apX"] - self._col_target["apX"], self.controls["apY"] - self._col_target["apY"])
        sc_err = math.hypot(self.controls["scX"] - self._col_target["scX"], self.controls["scY"] - self._col_target["scY"])
        return gun_t, ap_err * 35.0, sc_err * 25.0

    def readouts(self) -> dict[str, Any]:
        mag = float(self.controls["mag"])
        hfw = 0.127 / mag
        pixel = hfw / 1024.0
        gun_t, ap_px, sc_px = self._column_metrics()
        touch = bool(float(self.controls["wd"]) < self.wd_min)
        if touch:
            self.touch_alarms += 1
        return {
            "t": self.sim_t,
            "vacuum": "vac",
            "beam": True,
            "gunTransmission": gun_t,
            "probeCurrent": 4.5e-12 * gun_t,
            "hv": float(self.controls["hv"]),
            "mag": mag,
            "hfw": hfw,
            "pixel": pixel,
            "focus": float(self.controls["focus"]),
            "dwell": float(self.controls["dwell"]),
            "frameTime": self._frame_time(),
            "detector": str(self.controls["detector"]),
            "stage": {
                "x": float(self.controls["stageX"]),
                "y": float(self.controls["stageY"]),
                "wd": float(self.controls["wd"]),
                "tilt": float(self.controls["tilt"]),
                "rot": float(self.controls["rot"]),
            },
            "wdMin": self.wd_min,
            "touchAlarm": touch,
            "scan": {"frame": self.frame_idx, "progress": 1.0, "tv": False, "frozen": False},
            "panel": {
                "apMeta": f"Wobble image swing ≈ {ap_px:.2f} px · aim for 0",
                "scMeta": f"Image shift on stigmating ≈ {sc_px:.2f} px per modulation · aim for 0",
            },
        }

    def state(self) -> dict[str, Any]:
        return {"readouts": self.readouts(), "controls": self.get()}

    def set(self, **values: Any) -> dict[str, Any]:
        applied: dict[str, Any] = {}
        errors: dict[str, str] = {}
        meta_map = {c["key"]: c for c in _CONTROL_SCHEMA}
        for k, v in values.items():
            if k not in meta_map:
                raise TwinError(422, f"unknown control {k}", code="unknown_control")
            m = meta_map[k]
            if m["kind"] == "number":
                val = float(np.clip(float(v), float(m["min"]), float(m["max"])))
                self.controls[k] = val
                applied[k] = val
            elif m["kind"] == "select":
                if str(v) not in m["options"]:
                    errors[k] = "not allowed"
                else:
                    self.controls[k] = str(v)
                    applied[k] = str(v)
        self.actions_used += 1
        return {"ok": len(errors) == 0, "applied": applied, "errors": errors}

    def act(self, name: str) -> dict[str, Any]:
        if name not in self.actions_list:
            raise TwinError(422, f"unknown action {name}", code="unknown_action")
        self.actions_used += 1
        return {"ok": True}

    def wait(self, seconds: float) -> dict[str, Any]:
        self.sim_t += float(seconds)
        self.frame_idx += 1
        self._last_img = self._render_frame()
        return {"ok": True, "t": self.sim_t, "frames": 1, "readouts": self.readouts(), "controls": self.get()}

    def acquire(self, margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        dt = min(self._frame_time() + margin, 60.0)
        self.wait(dt)
        return self.image(), self.readouts()

    def image(self) -> np.ndarray:
        if self._last_img is None:
            self._last_img = self._render_frame()
        return self._last_img.copy()

    def _render_frame(self) -> np.ndarray:
        """Render 1024x768 uint16 frame using physical SEM optics & specimen geometry."""
        rw, rh = (int(x) for x in str(self.controls.get("res", "1024x768")).split("x"))
        mag = float(self.controls["mag"])
        hfw = 0.127 / mag
        pixel_full = hfw / 1024.0

        # Grid in sample plane (X_s, Y_s) [m]
        # At rot=0, srot=0, tilt=0: pixel (u, v) corresponds to specimen coordinate:
        # X_s = -stageX + bsX + (u - 512) * pixel_full
        # Y_s = -stageY + bsY + (v - 384) * pixel_full
        # Wait: let's match /docs exact convention!
        # /docs: increasing stageX moves image content RIGHT (+u).
        # That means a feature at specimen world X_feat appears at u = 512 + (X_feat + stageX) / pixel!
        # Check: if feature is at u > 512, du = u - 512 = (X_feat + stageX)/pixel.
        # Moving stage by dstageX = -du * pixel sets stageX_new = stageX - (X_feat + stageX) = -X_feat,
        # so u_new = 512 + (X_feat - X_feat)/pixel = 512 (centered)!
        xs_1d = (np.arange(rw, dtype=np.float32) + 0.5) * (1024.0 / rw) - 512.0
        ys_1d = (np.arange(rh, dtype=np.float32) + 0.5) * (768.0 / rh) - 384.0
        du_grid, dv_grid = np.meshgrid(xs_1d * pixel_full, ys_1d * pixel_full)

        srot = float(self.controls["srot"])
        if abs(srot) > 1e-8:
            cs, sn = math.cos(srot), math.sin(srot)
            dx_cam = du_grid * cs - dv_grid * sn
            dy_cam = du_grid * sn + dv_grid * cs
        else:
            dx_cam, dy_cam = du_grid, dv_grid

        tilt = float(self.controls["tilt"])
        cos_t = max(abs(math.cos(tilt)), 0.2)
        dy_cam = dy_cam / cos_t

        sx = float(self.controls["stageX"]) - float(self.controls["bsX"])
        sy = float(self.controls["stageY"]) - float(self.controls["bsY"])
        xw = dx_cam - sx
        yw = dy_cam - sy

        rot = float(self.controls["rot"])
        if abs(rot) > 1e-8:
            cr, sr = math.cos(-rot), math.sin(-rot)
            xr = xw * cr - yw * sr
            yr = xw * sr + yw * cr
        else:
            xr, yr = xw, yw

        img_f = self._eval_specimen(xr, yr, tilt)

        # Optical blur: defocus + stigmation + spot size
        step_scale = 1024.0 / rw
        defocus_m = abs(float(self.controls["focus"]) - float(self.controls["wd"]))
        stig_x = float(self.controls["stigX"])
        stig_y = float(self.controls["stigY"])
        spot = float(self.controls["spot"])

        # Effective PSF in full-frame pixels scaled down to render resolution
        sig_def = (defocus_m / 2.2e-4) * (mag / 400.0) * 3.5
        sig_spot = max(0.35, 0.14 * spot)
        sig_stig_mag = math.hypot(stig_x, stig_y) * 95.0 * (mag / 600.0)
        sig_base = math.hypot(sig_def, sig_spot) / step_scale

        sig_major = max(0.3, sig_base + sig_stig_mag / step_scale)
        sig_minor = max(0.3, sig_base)

        if sig_major > 0.45:
            if sig_stig_mag > 0.3:
                ang = 0.5 * math.atan2(stig_y, stig_x)
                # Build anisotropic Gaussian kernel
                k_rad = int(min(25, max(3, math.ceil(sig_major * 2.5))))
                ax = np.arange(-k_rad, k_rad + 1, dtype=np.float32)
                kx, ky = np.meshgrid(ax, ax)
                ca, sa = math.cos(ang), math.sin(ang)
                u_k = kx * ca + ky * sa
                v_k = -kx * sa + ky * ca
                kern = np.exp(-0.5 * ((u_k / sig_major) ** 2 + (v_k / sig_minor) ** 2))
                kern /= float(np.sum(kern))
                img_f = cv2.filter2D(img_f, -1, kern, borderType=cv2.BORDER_REPLICATE)
            else:
                img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sig_major, sigmaY=sig_major)

        # Contrast / brightness + gun transmission + shot noise -> uint16 ADC
        gun_t, _, _ = self._column_metrics()
        img_f = img_f * (0.25 + 0.75 * gun_t)
        dwell = float(self.controls["dwell"])
        noise_sigma = 0.035 * math.sqrt(1e-6 / max(dwell, 1e-7))
        img_f = img_f + self.rng.normal(0.0, noise_sigma, size=img_f.shape).astype(np.float32)

        ct = float(self.controls["contrast"]) / 50.0
        br = float(self.controls["brightness"]) / 100.0
        adc = ((img_f - 0.5) * ct + 0.5 + br) * 65535.0
        u16_small = np.clip(np.rint(adc), 0, 65535).astype(np.uint16)

        if rw != 1024 or rh != 768:
            fx = 1024 // rw
            fy = 768 // rh
            return np.repeat(np.repeat(u16_small, fy, axis=0), fx, axis=1)
        return u16_small

    def _eval_specimen(self, x: np.ndarray, y: np.ndarray, tilt: float) -> np.ndarray:
        """Evaluate normalized [0, 1] physical specimen reflectance/SE yield."""
        img = np.full(x.shape, 0.22, dtype=np.float32)
        det = str(self.controls.get("detector", "etd"))
        hv = float(self.controls.get("hv", 10000.0))

        if self.specimen == "soimems":
            cx, cy = self.geom["center"]
            dx = x - cx
            dy = y - cy
            w_m = self.geom["w_move"]
            w_f = self.geom["w_fix"]
            g_n = self.geom["g_narrow"]
            g_w = self.geom["g_wide"]
            period = self.geom["moving_pitch"]
            finger_h = self.geom["height"]

            # Comb region: |dx| < 180 um, |dy| < 45 um
            in_x = np.abs(dx) < 180e-6
            # Finger unit cell along X: [0, w_m) moving, [w_m, w_m+g_n) gap_n, [..+w_f) fixed, [..+g_w) gap_w
            u_cell = np.mod(dx + 180e-6, period)
            is_move = u_cell < w_m
            is_fix = (u_cell >= (w_m + g_n)) & (u_cell < (w_m + g_n + w_f))
            # Staggered vertical spans so moving & fixed fingers interdigitate cleanly
            in_move = in_x & is_move & (dy >= -32e-6) & (dy <= 26e-6)
            in_fix = in_x & is_fix & (dy >= -26e-6) & (dy <= 32e-6)
            top_mask = in_move | in_fix
            img[top_mask] = 0.78

            # Sidewall projection on tilt > 0 along +Y: true image-plane projection is H * sin(tilt),
            # which corresponds to H * tan(tilt) in foreshortened specimen-plane dy coordinates.
            sin_t = abs(math.sin(tilt))
            cos_t = max(abs(math.cos(tilt)), 0.2)
            if sin_t > 0.08:
                proj_h = finger_h * sin_t / cos_t
                sw_move = in_x & is_move & (dy > 26e-6) & (dy <= 26e-6 + proj_h)
                sw_fix = in_x & is_fix & (dy > 32e-6) & (dy <= 32e-6 + proj_h)
                img[sw_move | sw_fix] = 0.50

        elif self.specimen == "photonic":
            # 1) Grating coupler around (-120 um, 0)
            gx0, gy0 = self.geom["grating_center"]
            gp = self.geom["grating_pitch"]
            gd = self.geom["grating_duty"]
            in_gr = (np.abs(x - gx0) < 40e-6) & (np.abs(y - gy0) < 30e-6)
            u_gr = np.mod(x - gx0 + 40e-6, gp)
            img[in_gr & (u_gr < gp * gd)] = 0.76
            img[in_gr & (u_gr >= gp * gd)] = 0.28

            # 2) Buried spiral waveguide around (0, 0) — strong under BSE + high HV
            sx0, sy0 = self.geom["spiral_center"]
            sp = self.geom["spiral_pitch"]
            in_sp = (np.abs(x - sx0) < 45e-6) & (np.abs(y - sy0) < 35e-6)
            bse_gain = 1.0 if (det == "bse" and hv >= 15000.0) else 0.12
            wave = 0.5 + 0.5 * np.cos(2.0 * math.pi * (x - sx0) / sp)
            img[in_sp] = 0.45 + bse_gain * 0.35 * wave[in_sp]

            # 3) Cladding window around (+120 um, 0): left = SiN block, right = oxide wall
            cx0, cy0 = self.geom["cladding_center"]
            sin_t = max(abs(math.sin(tilt)), 0.01)
            cos_t = max(abs(math.cos(tilt)), 0.2)
            h_sin_proj = self.geom["h_sin"] * sin_t / cos_t
            h_ox_proj = self.geom["h_ox"] * sin_t / cos_t
            # Left block (SiN): x in [cx0 - 30um, cx0 - 4um]
            sin_top = (x >= cx0 - 30e-6) & (x <= cx0 - 4e-6) & (y >= -10e-6) & (y <= 0.0)
            sin_sw = (x >= cx0 - 30e-6) & (x <= cx0 - 4e-6) & (y > 0.0) & (y <= h_sin_proj)
            # Right block (Oxide wall): x in [cx0 + 4um, cx0 + 30um]
            ox_top = (x >= cx0 + 4e-6) & (x <= cx0 + 30e-6) & (y >= -10e-6) & (y <= 0.0)
            ox_sw = (x >= cx0 + 4e-6) & (x <= cx0 + 30e-6) & (y > 0.0) & (y <= h_ox_proj)
            img[sin_top | ox_top] = 0.80
            if sin_t > 0.08:
                img[sin_sw | ox_sw] = 0.48

        elif self.specimen == "asic":
            # 1) Square Al bond pad at (-100 um, 0) with smaller passivation window
            px0, py0 = self.geom["pad_center"]
            half_pad = 0.5 * self.geom["pad_side"]
            half_win = 0.32 * self.geom["pad_side"]
            in_pad = (np.abs(x - px0) <= half_pad) & (np.abs(y - py0) <= half_pad)
            in_win = (np.abs(x - px0) <= half_win) & (np.abs(y - py0) <= half_win)
            bse_boost = 0.72 if (det == "bse" and hv >= 15000.0) else 0.28
            img[in_pad] = bse_boost
            img[in_win] = 0.90

            # 2) Stepped passivation window at (+100 um, 0) with M1..M4 left-to-right bands
            bx0, by0 = self.geom["bands_center"]
            band_centers = [bx0 - 36e-6, bx0 - 12e-6, bx0 + 12e-6, bx0 + 36e-6]
            in_win_y = np.abs(y - by0) <= 35e-6
            for b_idx, w_track in enumerate(self.geom["m_widths"]):
                bc = band_centers[b_idx]
                # 2 clean parallel tracks per band
                for off in (-w_track * 1.1, w_track * 1.1):
                    in_trk = in_win_y & (np.abs(x - (bc + off)) <= 0.5 * w_track)
                    img[in_trk] = 0.82

        elif self.specimen == "metalens":
            # 1) Circular metalens at (-80 um, 0)
            lx0, ly0 = self.geom["lens_center"]
            rad_lens = 0.5 * self.geom["lens_diameter"]
            r_dist = np.hypot(x - lx0, y - ly0)
            in_disk = r_dist <= rad_lens
            p_lat = self.geom["lattice_period"]
            # Modulate pillars inside circular metalens
            qx = np.mod(x - lx0 + 0.5 * p_lat, p_lat) - 0.5 * p_lat
            qy = np.mod(y - ly0 + 0.5 * p_lat, p_lat) - 0.5 * p_lat
            in_pil_lens = in_disk & (np.hypot(qx, qy) <= 0.32 * p_lat)
            img[in_disk] = 0.30
            img[in_pil_lens] = 0.82

            # 2) Uniform square test lattice at (+120 um, 0)
            tx0, ty0 = self.geom["lattice_center"]
            in_test = (np.abs(x - tx0) < 40e-6) & (np.abs(y - ty0) < 40e-6)
            pqx = np.mod(x - tx0 + 0.5 * p_lat, p_lat) - 0.5 * p_lat
            pqy = np.mod(y - ty0 + 0.5 * p_lat, p_lat) - 0.5 * p_lat
            r_pil = 0.5 * self.geom["pillar_diameter"]
            in_pil = in_test & (np.hypot(pqx, pqy) <= r_pil)
            img[in_test] = 0.25
            img[in_pil] = 0.85

        # Inject Challenge 3.2 defect if present
        if isinstance(self.defect, dict):
            kind = self.defect["kind"]
            dx0 = float(self.defect["x"])
            dy0 = float(self.defect["y"])
            if kind == "particle":
                rad = float(self.defect.get("radius", 2.0e-6))
                m = np.hypot(x - dx0, y - dy0) <= rad
                img[m] = 0.94
            elif kind == "crack":
                length = float(self.defect.get("length", 25e-6))
                width = float(self.defect.get("width", 0.9e-6))
                # Slight zig-zag dark microcrack
                dy_curve = dy0 + 1.5e-6 * np.sin((x - dx0) / (length * 0.25) * math.pi)
                m = (np.abs(x - dx0) <= 0.5 * length) & (np.abs(y - dy_curve) <= 0.5 * width)
                img[m] = 0.04
            elif kind == "broken_connection":
                gap = float(self.defect.get("gap", 3.5e-6))
                trace_w = float(self.defect.get("trace_w", 2.2e-6))
                in_trace = (np.abs(y - dy0) <= 0.5 * trace_w) & (np.abs(x - dx0) <= 45e-6)
                in_gap = np.abs(x - dx0) <= 0.5 * gap
                img[in_trace & (~in_gap)] = 0.86
                img[in_trace & in_gap] = 0.16
            elif kind == "fabrication_defect":
                # Unetched bright patch bridging periodic pattern
                size = float(self.defect.get("size", 6.0e-6))
                m = (np.abs(x - dx0) <= 0.5 * size) & (np.abs(y - dy0) <= 0.5 * size)
                img[m] = 0.88

        return img

    def submit(self, **answer: Any) -> dict[str, Any]:
        if self.status != "open":
            raise TwinError(409, "run_over", code="run_over")
        self.attempts_used += 1
        af = (self.challenge or {}).get("answer_format", {})
        ans_type = af.get("type", "measure")
        tol = float(af.get("tolerance", 0.03))
        base = float((self.challenge or {}).get("scoring", {}).get("base", 1000.0))
        t_ref = float((self.challenge or {}).get("scoring", {}).get("t_ref", 500.0))
        t_wall = time.monotonic() - self.start_wall

        correct = False
        reason = "wrong"
        q = 0.0
        if ans_type == "measure":
            pred = float(answer["value"])
            true_val = float(self.truth["value"])
            rel_err = abs(pred - true_val) / max(abs(true_val), 1e-18)
            if rel_err <= tol:
                correct = True
                q = 1.0 - 0.5 * (rel_err / tol)
                reason = "correct"
            else:
                reason = f"value out of tolerance (rel_err={rel_err:.4f} > {tol})"
        elif ans_type == "locate":
            px = float(answer["x"])
            py = float(answer["y"])
            tx = float(self.truth["x"])
            ty = float(self.truth["y"])
            err = math.hypot(px - tx, py - ty)
            ro = self.readouts()
            target_px = (2.0 * float(self.defect.get("radius", 2.0e-6))) / float(ro["pixel"]) if self.defect else 20.0
            defocus = abs(float(self.controls["focus"]) - float(self.controls["wd"]))
            if err > tol:
                reason = f"not at the target (err={err:.2e} > {tol:.2e})"
            elif target_px < 12.0:
                reason = "target too small in the image"
            elif defocus > 2.5e-4:
                reason = "target not sharp"
            else:
                correct = True
                q = 1.0 - 0.5 * (err / tol)
                reason = "correct"

        score = 0.0
        if correct:
            score = max(0.0, base * q * math.exp(-t_wall / t_ref) - 50.0 * self.touch_alarms - 100.0 * (self.attempts_used - 1))
            self.status = "solved"
        elif (self.challenge or {}).get("budget", {}).get("attempts") == 1:
            self.status = "failed"
        return {
            "correct": correct,
            "reason": reason,
            "score": round(score, 2),
            "attempts_left": 0 if self.status != "open" else None,
            "status": self.status,
        }

    def give_up(self) -> dict[str, Any]:
        self.status = "abandoned"
        return {"status": "abandoned"}

    def close(self) -> None:
        pass


def build_benchmark_suite(seed: int = 101) -> list[LocalBenchmarkTask]:
    """Construct all 16 Challenge 3.3 metrology tasks + 4 Challenge 3.2 defect tasks."""
    rng = np.random.default_rng(seed)

    def rand_misalign() -> dict[str, Any]:
        wd = float(rng.uniform(0.0088, 0.0122))
        return {
            "wd": wd,
            "focus": wd + float(rng.choice([-1, 1]) * rng.uniform(3.0e-4, 6.5e-4)),
            "stageX": float(rng.choice([-1, 1]) * rng.uniform(2.5e-4, 4.2e-4)),
            "stageY": float(rng.choice([-1, 1]) * rng.uniform(1.5e-4, 3.5e-4)),
            "rot": float(rng.uniform(0.6, 5.5)),
            "tilt": float(rng.uniform(0.35, 0.58)),
            "srot": float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.3)),
            "stigX": float(rng.choice([-1, 1]) * rng.uniform(0.015, 0.045)),
            "stigY": float(rng.choice([-1, 1]) * rng.uniform(0.015, 0.045)),
            "bsX": float(rng.choice([-1, 1]) * rng.uniform(8e-6, 1.5e-5)),
            "bsY": float(rng.choice([-1, 1]) * rng.uniform(8e-6, 1.5e-5)),
            "mag": int(rng.integers(750, 1450)),
            "spot": int(rng.integers(5, 8)),
            "hv": int(rng.choice([2500, 4000, 6500, 8000])),
            "dwell": 1e-6,
            "brightness": float(rng.uniform(3, 12)),
            "contrast": float(rng.uniform(46, 63)),
            "res": "512x384",
            "detector": "etd",
        }

    locked_all = [
        "autoBrightness", "autoCB", "autoContrast", "autoFocus",
        "autoLens", "autoSource", "autoStig", "autoStigCentre",
        "load", "misalign", "seed", "specimen", "unload",
    ]

    # Shared deterministic geometry params per specimen
    mems_w, mems_f, mems_gn, mems_gw, mems_h = 3.4e-6, 3.4e-6, 2.0e-6, 3.8e-6, 18.0e-6
    mems_pitch = mems_w + mems_gn + mems_f + mems_gw
    pic_gp, pic_gd, pic_sp = 0.85e-6, 0.48, 2.4e-6
    pic_h_sin, pic_ratio = 0.8e-6, 2.25
    asic_pad = 72.0e-6
    asic_ms = [1.15e-6, 1.95e-6, 3.10e-6, 4.65e-6]
    lens_d, lens_p, lens_pil = 88.0e-6, 1.05e-6, 0.48e-6

    mems_truth = {
        "mems_width": mems_w, "mems_fixed_width": mems_f,
        "mems_gap_narrow": mems_gn, "mems_gap_wide": mems_gw, "mems_height": mems_h,
    }
    pic_truth = {
        "pic_grating_pitch": pic_gp, "pic_grating_duty": pic_gd,
        "pic_spiral_pitch": pic_sp, "pic_sin_height": pic_h_sin, "pic_cladding_ratio": pic_ratio,
    }
    asic_truth = {
        "asic_pad_side": asic_pad,
        "asic_m1": asic_ms[0], "asic_m2": asic_ms[1], "asic_m3": asic_ms[2], "asic_m4": asic_ms[3],
    }
    lens_truth = {"lens_diameter": lens_d, "lens_period": lens_p, "lens_pillar": lens_pil}

    metrology_defs = [
        ("um-mems-width", "soimems", "Measure the width of one electrode finger on the MEMS comb. Report the value in metres.", 0.02, {**mems_truth, "value": mems_w}),
        ("um-mems-pitch", "soimems", "Measure the centre-to-centre distance between adjacent moving MEMS fingers. Skip the fixed finger between them.", 0.01, {**mems_truth, "value": mems_pitch}),
        ("um-mems-gap", "soimems", "Measure the narrower of the two gaps beside a moving MEMS electrode finger.", 0.03, {**mems_truth, "value": mems_gn}),
        ("um-tilt-height", "soimems", "Measure the true height of a MEMS electrode finger from its base to its top. Account for projection when tilting.", 0.03, {**mems_truth, "value": mems_h}),
        ("um-pic-grating-pitch", "photonic", "Measure the centre-to-centre pitch of adjacent teeth on a photonic grating coupler.", 0.01, {**pic_truth, "value": pic_gp}),
        ("um-pic-grating-duty", "photonic", "Measure the duty cycle of the photonic grating coupler. Divide the width of a raised, unetched tooth by its pitch.", 0.03, {**pic_truth, "value": pic_gd}),
        ("um-pic-spiral-pitch", "photonic", "Measure the centre-to-centre spacing of adjacent turns of the buried spiral waveguide under the metal heater.", 0.02, {**pic_truth, "value": pic_sp}),
        ("um-pic-cladding", "photonic", "In the photonic cladding window, divide the oxide wall height by the silicon nitride waveguide block height.", 0.04, {**pic_truth, "value": pic_ratio}),
        ("um-asic-pad", "asic", "Measure the full side length of one square aluminium bond pad, including metal under the passivation.", 0.015, {**asic_truth, "value": asic_pad}),
        ("um-asic-m1-width", "asic", "Measure the width of an M1 track in the stepped passivation window. M1 is the first band from the left.", 0.04, {**asic_truth, "value": asic_ms[0]}),
        ("um-asic-m2-width", "asic", "Measure the width of an M2 track in the stepped passivation window. M2 is the second band from the left.", 0.04, {**asic_truth, "value": asic_ms[1]}),
        ("um-asic-m3-width", "asic", "Measure the width of an M3 track in the stepped passivation window. M3 is the third band from the left.", 0.025, {**asic_truth, "value": asic_ms[2]}),
        ("um-asic-m4-width", "asic", "Measure the width of an M4 track in the stepped passivation window. M4 is the fourth band from the left.", 0.02, {**asic_truth, "value": asic_ms[3]}),
        ("um-lens-diameter", "metalens", "Measure the outside diameter of the circular metalens patterned with pillars.", 0.01, {**lens_truth, "value": lens_d}),
        ("um-lens-period", "metalens", "Measure the row spacing in the uniform square test lattice beside the metalens. Use a principal axis.", 0.015, {**lens_truth, "value": lens_p}),
        ("um-lens-pillar-diameter", "metalens", "Measure the top diameter of a single pillar in the uniform test field beside the metalens.", 0.03, {**lens_truth, "value": lens_pil}),
    ]

    tasks: list[LocalBenchmarkTask] = []
    for idx, (cid, spec_name, brief, tol, truth) in enumerate(metrology_defs):
        ch = {
            "id": cid,
            "title": cid,
            "brief": brief,
            "specimen": spec_name,
            "budget": {"time": 600.0, "dose": None, "actions": 180, "attempts": 1},
            "timing": "wall",
            "answer": "measure",
            "answer_format": {"type": "measure", "tolerance": tol, "tolerance_unit": "relative"},
            "scoring": {"base": 1000.0, "t_ref": 500.0},
            "locked": locked_all,
            "start": {"controls": rand_misalign()},
        }
        tasks.append(LocalBenchmarkTask(ch, spec_name, seed + idx, truth))

    # 4 Challenge 3.2 Defect-Hunt tasks (locate)
    # Note: in our world coords at rot=0, stageX = -X_feat centers X_feat!
    defect_defs = [
        ("hunt-particle", "soimems", "Find and centre the gold contamination particle on the MEMS die.", 6e-6, {"kind": "particle", "x": 45e-6, "y": -65e-6, "radius": 3.0e-6}),
        ("hunt-crack", "asic", "Locate and centre the microcrack defect on the ASIC die.", 8e-6, {"kind": "crack", "x": -20e-6, "y": 75e-6, "length": 30e-6, "width": 1.4e-6, "radius": 5e-6}),
        ("hunt-broken-wire", "soimems", "Locate the broken electrical connection / severed trace.", 7e-6, {"kind": "broken_connection", "x": -10e-6, "y": 80e-6, "gap": 4.5e-6, "trace_w": 2.4e-6, "radius": 3e-6}),
        ("hunt-fab-unetched", "photonic", "Locate the unetched fabrication defect patch on the photonic grating.", 6e-6, {"kind": "fabrication_defect", "x": -120e-6, "y": 5e-6, "size": 7.0e-6, "radius": 3.5e-6}),
    ]
    for idx, (cid, spec_name, brief, tol, defect_dict) in enumerate(defect_defs):
        ch = {
            "id": cid,
            "title": cid,
            "brief": brief,
            "specimen": spec_name,
            "budget": {"time": 600.0, "dose": None, "actions": 180, "attempts": 1},
            "timing": "wall",
            "answer": "locate",
            "answer_format": {"type": "locate", "tolerance": tol, "tolerance_unit": "m"},
            "scoring": {"base": 1000.0, "t_ref": 300.0},
            "locked": locked_all,
            "start": {"controls": rand_misalign()},
        }
        # Centering stage at (-x, -y) places (x, y) at image center (512, 384)
        truth = {"x": -float(defect_dict["x"]), "y": -float(defect_dict["y"]), "defect": defect_dict}
        tasks.append(LocalBenchmarkTask(ch, spec_name, seed + 100 + idx, truth))

    return tasks
