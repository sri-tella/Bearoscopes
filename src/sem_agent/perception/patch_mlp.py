"""DINOv2 per-patch MLP defect localizer and specimen zone-tile planners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from sem_agent.perception.anomaly_dino import AnomalyDINO
from sem_agent.task_spec import TaskKind, TaskSpec

MLP_TASK_KEYS: tuple[str, ...] = (
    "hunt-particle-find",
    "hunt-particle-size",
    "hunt-pad-crack",
    "hunt-track-crack",
    "hunt-track-short",
    "hunt-patch-etched",
    "hunt-patch-unetched",
    "hunt-gap-particle",
)
MLP_TASK_INDEX: dict[str, int] = {k: i for i, k in enumerate(MLP_TASK_KEYS)}
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "patch_mlp.pt"


def normalize_hunt_key(spec_or_id: TaskSpec | str) -> str:
    """Map a ``TaskSpec`` or challenge ID to one of ``MLP_TASK_KEYS``."""
    if isinstance(spec_or_id, str):
        cid = spec_or_id.lower()
        if cid.startswith("try-hunt-"):
            cid = cid[4:]
        if cid in MLP_TASK_INDEX:
            return cid
        return "hunt-particle-find"

    cid = (spec_or_id.challenge_id or "").lower()
    if cid.startswith("try-hunt-"):
        cid = cid[4:]
    if cid in MLP_TASK_INDEX:
        return cid

    if spec_or_id.task_kind == TaskKind.DEFECT_CRACK:
        return "hunt-pad-crack"
    if spec_or_id.task_kind == TaskKind.DEFECT_BROKEN_CONNECTION:
        return "hunt-track-crack"
    if spec_or_id.task_kind == TaskKind.DEFECT_PARTICLE:
        return "hunt-particle-find"
    return "hunt-patch-etched"


@dataclass(frozen=True)
class ZoneSearchPlan:
    detector: str
    hv: float
    search_mag: float
    zoom_mag: float
    tiles: tuple[tuple[float, float], ...]


def zone_plan_for_task(task_key: str) -> ZoneSearchPlan:
    """Return physical specimen-zone stage tiles ``(stageX, stageY)`` [m] for a task."""
    if task_key == "hunt-pad-crack":
        return ZoneSearchPlan(
            detector="bse",
            hv=10000.0,
            search_mag=1500.0,
            zoom_mag=6000.0,
            tiles=tuple((520e-6, -(-250 + i * 100) * 1e-6) for i in range(6)),
        )
    if task_key == "hunt-track-crack":
        return ZoneSearchPlan(
            detector="etd",
            hv=10000.0,
            search_mag=2400.0,
            zoom_mag=14000.0,
            tiles=tuple((-468e-6, float(y)) for y in np.linspace(-130e-6, 230e-6, 11)),
        )
    if task_key == "hunt-track-short":
        return ZoneSearchPlan(
            detector="etd",
            hv=10000.0,
            search_mag=2400.0,
            zoom_mag=10000.0,
            tiles=tuple((-420e-6, float(y)) for y in np.linspace(-130e-6, 230e-6, 11)),
        )
    if task_key == "hunt-gap-particle":
        xs = (-225e-6, -135e-6, 135e-6, 225e-6)
        ys = (-100e-6, 0.0, 100e-6)
        return ZoneSearchPlan(
            detector="etd",
            hv=10000.0,
            search_mag=1150.0,
            zoom_mag=20000.0,
            tiles=tuple((float(x), float(y)) for x in xs for y in ys),
        )
    if task_key in ("hunt-patch-etched", "hunt-patch-unetched"):
        return ZoneSearchPlan(
            detector="etd",
            hv=10000.0,
            search_mag=320.0,
            zoom_mag=2200.0,
            tiles=((0.0, -90e-6), (0.0, 90e-6)),
        )
    if task_key == "hunt-cone-angle":
        return ZoneSearchPlan(
            detector="etd",
            hv=15000.0,
            search_mag=900.0,
            zoom_mag=50000.0,
            tiles=tuple((-260e-6, float(y)) for y in (-90e-6, 0.0, 90e-6)),
        )

    # hunt-particle-find / hunt-particle-size / generic: full 3x3 chip sweep
    xs = (-360e-6, 0.0, 360e-6)
    ys = (-360e-6, 0.0, 360e-6)
    return ZoneSearchPlan(
        detector="etd",
        hv=10000.0,
        search_mag=320.0,
        zoom_mag=4500.0,
        tiles=tuple((float(x), float(y)) for y in ys for x in xs),
    )


class PatchDefectMLP(nn.Module):
    """Per-patch defect classifier on ``[384-D DINOv2, ref_bank_dist, self_dist, task_onehot]``."""

    def __init__(self, feat_dim: int = 384, n_tasks: int = len(MLP_TASK_KEYS)):
        super().__init__()
        in_dim = feat_dim + 2 + n_tasks
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(192, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def extract_patch_features_for_tiles(
    dino: AnomalyDINO,
    tiles: list[np.ndarray],
    task_key: str,
    top_k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(N_tiles, 1369, 386)`` float32 patch features ``[dino_384, bank_dist, self_dist]`` + task one-hot.

    Returns ``(features_flat_per_tile, task_onehot)`` where ``features_flat_per_tile`` has
    shape ``(N_tiles, 37*37, 386)`` if DINOv2 is loaded.
    """
    if dino._model is None:
        raise RuntimeError("PatchMLPDetector requires DINOv2 backend to be loaded")

    dino.fit_reference_tiles(tiles, outlier_trim_frac=0.10)
    bank_t = torch.from_numpy(dino._memory_bank).to(device=dino.device, dtype=torch.float32)

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=dino.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=dino.device).view(1, 3, 1, 1)
    gh, gw = dino._grid_hw
    n_patches = gh * gw

    prepped = np.stack([dino._prep_rgb_chw(im) for im in tiles], axis=0)
    feats_list: list[np.ndarray] = []
    with torch.no_grad():
        for off in range(0, len(prepped), 16):
            t = (torch.from_numpy(prepped[off : off + 16]).to(dino.device) - mean) / std
            feats = dino._model.forward_features(t)[:, -n_patches:, :]
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)

            # 1) Distance to multi-tile reference bank
            sims_bank = torch.matmul(feats, bank_t.T)
            kb = min(top_k, bank_t.shape[0])
            bank_dist = torch.clamp(1.0 - torch.topk(sims_bank, k=kb, dim=-1).values.mean(dim=-1), 0.0, 2.0)

            # 2) Self-reference centroid distance
            cent = torch.nn.functional.normalize(feats.mean(dim=1, keepdim=True), dim=-1)
            csim = torch.bmm(feats, cent.transpose(1, 2)).squeeze(-1)
            keep_n = max(16, int(n_patches * 0.85))
            _, keep_idx = torch.topk(csim, k=keep_n, dim=1, largest=True)
            self_bank = torch.gather(feats, dim=1, index=keep_idx.unsqueeze(-1).expand(-1, -1, feats.shape[-1]))
            sims_self = torch.bmm(feats, self_bank.transpose(1, 2))
            ks = min(top_k, keep_n)
            self_dist = torch.clamp(1.0 - torch.topk(sims_self, k=ks, dim=-1).values.mean(dim=-1), 0.0, 2.0)

            combined = torch.cat([feats, bank_dist.unsqueeze(-1), self_dist.unsqueeze(-1)], dim=-1)
            feats_list.append(combined.cpu().numpy().astype(np.float32))

    one_hot = np.zeros(len(MLP_TASK_KEYS), dtype=np.float32)
    one_hot[MLP_TASK_INDEX[task_key]] = 1.0
    return np.concatenate(feats_list, axis=0), one_hot


class PatchMLPDetector:
    """Scores a set of zone tiles using frozen DINOv2 + trained ``PatchDefectMLP``."""

    def __init__(
        self,
        dino: AnomalyDINO,
        weights_path: str | Path | None = None,
    ):
        self.dino = dino
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self.model: PatchDefectMLP | None = None
        if self.weights_path.exists() and self.dino._model is not None:
            ckpt = torch.load(self.weights_path, map_location=self.dino.device, weights_only=False)
            m = PatchDefectMLP().to(self.dino.device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            self.model = m

    @property
    def available(self) -> bool:
        return self.model is not None and self.dino._model is not None

    def score_tiles(
        self,
        tiles: list[np.ndarray],
        task_key: str,
    ) -> list[tuple[np.ndarray, float, float, float]]:
        """Score all tiles and return ``[(heatmap (H,W), max_prob, peak_u_px, peak_v_px), ...]``."""
        assert self.model is not None
        feats_386, one_hot = extract_patch_features_for_tiles(self.dino, tiles, task_key)
        n_t, n_p, _ = feats_386.shape
        oh_b = np.broadcast_to(one_hot[None, None, :], (n_t, n_p, len(MLP_TASK_KEYS)))
        full_x = np.concatenate([feats_386, oh_b], axis=-1)

        gh, gw = self.dino._grid_hw
        with torch.no_grad():
            xt = torch.from_numpy(full_x.reshape(-1, full_x.shape[-1])).to(self.dino.device)
            probs = torch.sigmoid(self.model(xt)).reshape(n_t, gh, gw).cpu().numpy().astype(np.float32)

        out: list[tuple[np.ndarray, float, float, float]] = []
        for i, im in enumerate(tiles):
            h_out, w_out = im.shape[:2]
            pmap = cv2.resize(probs[i], (w_out, h_out), interpolation=cv2.INTER_CUBIC)
            pmap = np.clip(pmap, 0.0, 1.0)
            py, px = np.unravel_index(int(np.argmax(pmap)), pmap.shape)
            out.append((pmap, float(np.max(pmap)), float(px), float(py)))
        return out
