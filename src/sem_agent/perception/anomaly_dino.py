"""Zero-shot AnomalyDINO patch-memory detector + periodic autocorrelation self-subtraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any

import cv2
import numpy as np
import torch


@dataclass
class AnomalyResult:
    """Dense anomaly heatmap and peak candidate bounding boxes in 1024x768 coordinates."""

    heatmap: np.ndarray
    max_score: float
    mean_score: float
    boxes: list[tuple[int, int, int, int, float]]  # (x0, y0, x1, y1, score)
    backend: str


def _extract_classical_patch_descriptors(img_u8: np.ndarray, grid_hw: tuple[int, int] = (24, 32)) -> np.ndarray:
    """Fast multi-scale local texture + gradient descriptor per patch (offline fallback)."""
    gh, gw = grid_hw
    f = cv2.resize(img_u8.astype(np.float32) / 255.0, (gw * 8, gh * 8), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(f, cv2.CV_32F, ksize=3))
    blur_s = cv2.GaussianBlur(f, (0, 0), 2.0)
    dog = np.abs(f - blur_s)

    feats = []
    for ch in (f, grad, lap, dog, np.abs(gx), np.abs(gy)):
        blocks = ch.reshape(gh, 8, gw, 8)
        m = blocks.mean(axis=(1, 3))
        s = blocks.std(axis=(1, 3))
        feats.append(m)
        feats.append(s)
    vec = np.stack(feats, axis=-1).reshape(gh * gw, -1)
    norms = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8
    return (vec / norms).astype(np.float32)


_DINO_MODELS: dict[str, tuple[str, str]] = {
    "small": ("vit_small_patch14_dinov2.lvd142m", "dinov2_vits14"),
    "base": ("vit_base_patch14_dinov2.lvd142m", "dinov2_vitb14"),
    "large": ("vit_large_patch14_dinov2.lvd142m", "dinov2_vitl14"),
}


class AnomalyDINO:
    """Training-free patch-memory anomaly detector using frozen DINOv2 (with classical fallback)."""

    def __init__(
        self,
        use_dinov2: bool = True,
        device: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.use_dinov2 = use_dinov2
        self.device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        req = (model_name or os.environ.get("SEM_DINO_MODEL", "small")).strip().lower()
        self._timm_name, self._target_backend = _DINO_MODELS.get(req, (req, f"dinov2_{req}"))
        self._model: Any = None
        self._backend: str = "classical_patch"
        self._memory_bank: np.ndarray | None = None
        self._grid_hw: tuple[int, int] = (24, 32)

        if self.use_dinov2:
            self._try_load_dinov2()

    def reset_memory_bank(self) -> None:
        """Clear in-episode normal patch bank between runs."""
        self._memory_bank = None

    def _try_load_dinov2(self) -> None:
        try:
            import timm

            # Try local cached weights first so offline runs never hang downloading
            try:
                model = timm.create_model(
                    self._timm_name,
                    pretrained=True,
                    num_classes=0,
                    pretrained_cfg_overlay={"local_files_only": True},
                )
            except Exception:
                model = timm.create_model(
                    self._timm_name,
                    pretrained=True,
                    num_classes=0,
                )
            model.eval().to(self.device)
            self._model = model
            self._backend = self._target_backend
            self._grid_hw = (37, 37)  # 518 / 14 = 37
        except Exception:
            self._model = None
            self._backend = "classical_patch"
            self._grid_hw = (24, 32)

    @property
    def backend_name(self) -> str:
        return self._backend

    def _to_u8(self, img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return img
        arr = img.astype(np.float32)
        lo, hi = np.percentile(arr, (0.5, 99.5))
        return np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)

    def _extract_patches(self, img: np.ndarray) -> np.ndarray:
        u8 = self._to_u8(img)
        if self._model is None:
            return _extract_classical_patch_descriptors(u8, self._grid_hw)

        rgb = cv2.cvtColor(cv2.resize(u8, (518, 518), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
        t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        t = ((t - mean) / std).to(self.device)
        with torch.no_grad():
            feats = self._model.forward_features(t)
            # Strip CLS + register tokens if any; keep last 37*37=1369 patch tokens
            n_patches = 37 * 37
            patch_tokens = feats[:, -n_patches:, :][0]
            patch_tokens = torch.nn.functional.normalize(patch_tokens, dim=-1)
            return patch_tokens.cpu().numpy().astype(np.float32)

    def fit_reference_tiles(self, tiles: list[np.ndarray], outlier_trim_frac: float = 0.10) -> None:
        """Build in-episode normal patch bank, dropping top outlier patches."""
        if not tiles:
            return
        all_feats = np.concatenate([self._extract_patches(t) for t in tiles], axis=0)
        if len(all_feats) > 32 and outlier_trim_frac > 0.0:
            centroid = all_feats.mean(axis=0, keepdims=True)
            centroid /= np.linalg.norm(centroid) + 1e-8
            sim = (all_feats @ centroid.T).ravel()
            keep_n = max(16, int(len(all_feats) * (1.0 - outlier_trim_frac)))
            idx = np.argsort(sim)[-keep_n:]
            all_feats = all_feats[idx]
        self._memory_bank = all_feats

    def score(self, img: np.ndarray, top_k: int = 3) -> AnomalyResult:
        """Score image against reference bank (or self-tiles if no bank fitted)."""
        feats = self._extract_patches(img)
        bank = self._memory_bank
        if bank is None:
            # Self-reference: trim top 15% outliers from current frame
            centroid = feats.mean(axis=0, keepdims=True)
            centroid /= np.linalg.norm(centroid) + 1e-8
            sim = (feats @ centroid.T).ravel()
            keep_n = max(16, int(len(feats) * 0.85))
            bank = feats[np.argsort(sim)[-keep_n:]]

        # Cosine distance to nearest patches in bank
        sims = feats @ bank.T
        k = min(top_k, sims.shape[1])
        top_sims = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
        dists = np.clip(1.0 - top_sims, 0.0, 2.0)

        gh, gw = self._grid_hw
        grid_map = dists.reshape(gh, gw).astype(np.float32)
        h_out, w_out = img.shape[:2]
        heatmap = cv2.resize(grid_map, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0.0, None)

        # Extract candidate bounding boxes above threshold
        thr = float(np.mean(heatmap) + 2.2 * np.std(heatmap))
        mask = (heatmap >= max(thr, 1e-4)).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes: list[tuple[int, int, int, int, float]] = []
        for lbl in range(1, n_labels):
            x, y, bw, bh, area = stats[lbl]
            if area < 64:
                continue
            roi_score = float(np.max(heatmap[y : y + bh, x : x + bw]))
            boxes.append((int(x), int(y), int(x + bw), int(y + bh), roi_score))
        boxes.sort(key=lambda b: b[4], reverse=True)

        return AnomalyResult(
            heatmap=heatmap,
            max_score=float(np.max(heatmap)),
            mean_score=float(np.mean(heatmap)),
            boxes=boxes[:5],
            backend=self._backend,
        )

    def _prep_rgb_chw(self, img: np.ndarray) -> np.ndarray:
        u8 = self._to_u8(img)
        rgb = cv2.cvtColor(cv2.resize(u8, (518, 518), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
        return rgb.astype(np.float32).transpose(2, 0, 1) / 255.0

    def score_batch(
        self,
        imgs: list[np.ndarray],
        top_k: int = 3,
        batch_size: int = 32,
        workers: int = 8,
    ) -> list[tuple[np.ndarray, float]]:
        """Batched BF16 DINOv2 anomaly scoring for fast multi-image evaluation."""
        if not imgs:
            return []
        if self._model is None:
            return [(r.heatmap, r.max_score) for r in (self.score(im, top_k=top_k) for im in imgs)]

        shapes = [(im.shape[0], im.shape[1]) for im in imgs]
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        bank_t = (
            torch.from_numpy(self._memory_bank).to(device=self.device, dtype=torch.float32)
            if self._memory_bank is not None
            else None
        )

        grid_maps: list[np.ndarray] = []
        gh, gw = self._grid_hw
        n_patches = gh * gw

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            prepped = list(pool.map(self._prep_rgb_chw, imgs))

        use_amp = str(self.device).startswith("cuda")
        with torch.no_grad():
            for off in range(0, len(prepped), batch_size):
                arr = np.stack(prepped[off : off + batch_size], axis=0)
                t = (torch.from_numpy(arr).to(self.device) - mean) / std
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        feats = self._model.forward_features(t)[:, -n_patches:, :]
                else:
                    feats = self._model.forward_features(t)[:, -n_patches:, :]
                feats = torch.nn.functional.normalize(feats.float(), dim=-1)

                if bank_t is not None:
                    sims = torch.matmul(feats, bank_t.T)
                    k = min(top_k, bank_t.shape[0])
                else:
                    cent = torch.nn.functional.normalize(feats.mean(dim=1, keepdim=True), dim=-1)
                    csim = torch.bmm(feats, cent.transpose(1, 2)).squeeze(-1)
                    keep_n = max(16, int(n_patches * 0.85))
                    _, keep_idx = torch.topk(csim, k=keep_n, dim=1, largest=True)
                    keep_exp = keep_idx.unsqueeze(-1).expand(-1, -1, feats.shape[-1])
                    self_bank = torch.gather(feats, dim=1, index=keep_exp)
                    sims = torch.bmm(feats, self_bank.transpose(1, 2))
                    k = min(top_k, keep_n)

                top_sims = torch.topk(sims, k=k, dim=-1).values.mean(dim=-1)
                dists = torch.clamp(1.0 - top_sims, 0.0, 2.0).reshape(-1, gh, gw).cpu().numpy().astype(np.float32)
                grid_maps.extend(dists[i] for i in range(dists.shape[0]))

        def _resize_one(pair: tuple[np.ndarray, tuple[int, int]]) -> tuple[np.ndarray, float]:
            gm, (h_out, w_out) = pair
            hm = np.clip(cv2.resize(gm, (w_out, h_out), interpolation=cv2.INTER_CUBIC), 0.0, None)
            return hm, float(np.max(hm))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(_resize_one, zip(grid_maps, shapes)))


def periodic_self_subtraction(img_u16: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Detect repeating lattice pitch via 2D autocorrelation and return |I - shifted(I)|."""
    arr = img_u16.astype(np.float32)
    arr_zm = arr - float(np.mean(arr))
    f = np.fft.fft2(arr_zm)
    ac = np.real(np.fft.ifft2(f * np.conj(f)))
    ac = np.fft.fftshift(ac)
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2

    # Mask DC peak around center
    yy, xx = np.ogrid[: ac.shape[0], : ac.shape[1]]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ac_masked = ac.copy()
    ac_masked[dist2 <= 18 ** 2] = -np.inf
    # Restrict search to quarter-frame shifts so overlap stays large
    h, w = ac.shape
    ac_masked[: h // 4, :] = -np.inf
    ac_masked[3 * h // 4 :, :] = -np.inf
    ac_masked[:, : w // 4] = -np.inf
    ac_masked[:, 3 * w // 4 :] = -np.inf

    py, px = np.unravel_index(int(np.argmax(ac_masked)), ac_masked.shape)
    dx, dy = int(px - cx), int(py - cy)
    if dx == 0 and dy == 0:
        return np.zeros_like(arr), (0, 0)

    shifted_p = np.roll(np.roll(arr, shift=dy, axis=0), shift=dx, axis=1)
    shifted_m = np.roll(np.roll(arr, shift=-dy, axis=0), shift=-dx, axis=1)
    # Taking min(|I - I_{+d}|, |I - I_{-d}|) cancels BOTH ghost copies of an isolated defect!
    residual = np.minimum(np.abs(arr - shifted_p), np.abs(arr - shifted_m))
    # Zero out wrap-around margins on both sides
    ay, ax = abs(dy), abs(dx)
    if ay > 0:
        residual[:ay, :] = 0.0
        residual[-ay:, :] = 0.0
    if ax > 0:
        residual[:, :ax] = 0.0
        residual[:, -ax:] = 0.0
    return residual, (dx, dy)
