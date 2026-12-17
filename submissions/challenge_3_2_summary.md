# Challenge 3.2: SEM Defect Hunt - Project Summary

**Team:** Bearoscopes — Baylor University (Waco, TX, USA — Student Team): Sri Tella [Team Leader], Nicholas, Liam, Joseph, Banny  
**Repository:** [https://github.com/sri-tella/Bearoscopes](https://github.com/sri-tella/Bearoscopes)  
**Project Page:** [https://sri-tella.github.io/Bearoscopes/challenge-3-2.html](https://sri-tella.github.io/Bearoscopes/challenge-3-2.html)

---

## 1. Challenge Overview & Result Highlights

Challenge 3.2 (`sem-defect-hunt`) evaluates autonomous scanning electron microscope (SEM) agents across 9 physical defect localization and quantitative measurement tasks (`hunt-patch-unetched`, `hunt-patch-etched`, `hunt-pad-crack`, `hunt-particle-find`, `hunt-particle-size`, `hunt-track-short`, `hunt-track-crack`, `hunt-gap-particle`, and `hunt-cone-angle`). Each scored challenge starts far from the target with severe column misalignment, defocus, astigmatism, stage tilt, and scan rotation, while locking all built-in microscope `auto*` routines (`autoFocus`, `autoStig`, `autoCB`, `autoSource`, `autoLens`, `autoStigCentre`). Every operator receives **one attempt per task** with no restarts under a strict budget of **150 actions** and **600 simulated seconds**, including the final submission action.

Team Bearoscopes built a unified hybrid neuro-symbolic computer-vision and vision-language agent (`UniversalSEMAgent`) that solved **9/9 tasks on scored one-attempt evaluation** with a **Team Best score of 8,528.85 / 9,000 (Rank #2 overall)**, **0 touch alarms**, and **0 charging artifacts**. High-confidence detections execute deterministically (`0` wasted LLM calls on scored runs), while ambiguous detections and closed-loop instrument sessions escalate to Anthropic Claude (`claude-sonnet-4-6`), local Apple Silicon `Qwen2.5-VL-7B`, or MiniMax VLM.

![Challenge 3.2 Pipeline Overview](../docs/assets/pipeline_3_2_defect_hunt.png)

---

## 2. Technical Approach

### 2.1 Safety Wrapper & Deterministic 4-Phase Alignment (`auto*` Disabled)
- **Safety & Budget Control (`src/sem_agent/env_wrapper.py`):** Every microscope command is clamped against live `schema()` bounds, working distance is guarded above `wdMin + 0.5 mm` to prevent stage collisions (`0` touch alarms across all scored and practice runs), transient `429`/`503` responses follow `Retry-After` backoff, and an 85% budget watchdog forces clean verification and submission before running out of actions or simulated time.
- **11-Action Multiplexed Column Alignment (`src/sem_agent/alignment.py`):** Phase 0 batches initial beam and stage reset (`rot`, `srot`, `bsX/Y`, `stigX/Y`, optimal detector/HV). Phase 1 optimizes gun transmission (`gtX/Y`, `gsX/Y`), aperture wobble (`apX/Y`), and stigmator centering (`scX/Y`) in 11 actions using live readout derivatives and extrapolation limits.
- **WD-Prior Stigmation & Parabolic Focus:** Stigmation (`stigX/Y`) is calibrated at the working-distance prior using a 5-point coarse grid **before** focus sweeps, preventing sagittal focus traps on periodic patterns and buried metal lines. Coarse-to-fine parabolic focus (`fft_tot` and Tenengrad sharpness) with high-magnification polish delivers sharp native-resolution frames in minimal actions.

### 2.2 Frame Integrity: 100%-Coverage WebSocket Stream Assembly & FFT Decimation
- **Zero-Drift Frame Streaming:** Rather than polling slow full HTTP frames during sweeps, a rolling 100%-coverage WebSocket `StreamFrameBuffer` with a 25 ms drain window assembles complete 16-bit frames with `0.0` mean absolute difference compared to `GET /image` and `0` fallback failures across 18 live practice sweeps.
- **Automatic 2x2 Block-Repeat Decimation:** `fft_sector_stats()` automatically detects and decimates 2x2 block-repeated `512x384` frames so high-frequency Nyquist artifacts cannot distort sharpness or stigmation curves.

### 2.3 Routed Subpixel Defect Detectors & High-Confidence VLM Gate
Each task compiles deterministically in under 1 ms (`src/sem_agent/task_spec.py`) and dispatches to a physics-grounded detector (`src/sem_agent/perception/defect_detectors.py`) paired with `AnomalyDINO` (`dinov2_vits14`) and periodic self-subtraction:
1. **Metalens Etched & Unetched Squares (`hunt-patch-etched`, `hunt-patch-unetched`):** Overview fast-path locates missing-film or unetched square defects in 19 to 31 actions; directional signed subpixel edge fitting measures square side length within 1%.
2. **Gold Bond-Pad Microcrack (`hunt-pad-crack`):** Morphological interior segmentation (`45x45` closing + `41x41` erosion) paired with leave-one-out pad template residual ranking and MAD-gated crack scoring eliminates false positives on passivation boundaries.
3. **Particle Localization & Sizing (`hunt-particle-find`, `hunt-particle-size`):** A `140x` low-mag compact bright-sphere locator feeds a 360-ray unclipped outer-limb deconvolution caliper (with 18-gon correction and adaptive brightness/contrast) for subpixel diameter measurement without saturation clipping.
4. **Buried ASIC M3 Short & M4 Track Crack (`hunt-track-short`, `hunt-track-crack`):** A 5-column stepped-window matched filter isolates M3 vs. M4 passivation bands under `20 kV` BSE imaging; symmetric `|f_blur - row_med|` fusion and orientation/border guards pinpoint shorts and severed metal tracks within 0.6 um.
5. **MEMS Electrode Gap Particle (`hunt-gap-particle`):** Comb-bank detector with square-pit core rejection and a `1400x` `relaxed=True` fallback finds sub-micron particles between comb fingers (`940.50` pts).
6. **Pillar Cone Angle (`hunt-cone-angle`):** Median 2D affine lattice folding across 48 to 63 unit cells plus 8-sector radial edge calibration (`14.40 nm` PSF offset) recovers pillar sidewall taper angle (`895.80` pts).
7. **Multi-Tier VLM Verification:** High-confidence detections execute deterministically, while ambiguous cases can route to local Apple Silicon (`Qwen2.5-VL-7B-Instruct-4bit`), MiniMax VLM, or Claude Sonnet.

---

## 3. Scored One-Attempt Results & Generalization

### 3.1 Official Scored Challenge 3.2 Breakdown (`Bearoscopes`)

| Challenge | Sri Score (Acts / Wall) | Nick Score (Acts / Wall) | Liam Score (Acts / Wall) | Team Best |
|---|---:|---:|---:|---:|
| `hunt-patch-unetched` | 811.77 (22 / 28.0s) | 907.70 (19 / 22.7s) | **971.83** (31 / 32.9s) | **971.83** |
| `hunt-patch-etched` | 963.05 (26 / 28.9s) | 726.89 (22 / 31.0s) | **974.99** (19 / 20.9s) | **974.99** |
| `hunt-pad-crack` | 918.74 (73 / 100.0s) | **935.24** (63 / 93.0s) | 923.91 (70 / 81.0s) | **935.24** |
| `hunt-particle-find` | 943.39 (49 / 62.3s) | 926.40 (38 / 74.3s) | **965.80** (39 / 44.2s) | **965.80** |
| `hunt-particle-size` | 738.18 (47 / 65.4s) | 702.83 (40 / 60.9s) | **965.50** (39 / 47.4s) | **965.50** |
| `hunt-track-short` | 823.90 (72 / 92.6s) | 853.70 (62 / 135.6s) | **948.30** (61 / 71.5s) | **948.30** |
| `hunt-track-crack` | 901.43 (83 / 111.1s) | 895.40 (71 / 111.4s) | **930.89** (78 / 85.8s) | **930.89** |
| `hunt-gap-particle` | 909.29 (64 / 88.4s) | 0.00 (87 / 29.2s) | **940.50** (67 / 75.7s) | **940.50** |
| `hunt-cone-angle` | **895.80** (51 / 65.3s) | 834.19 (47 / 68.4s) | 891.45 (47 / 50.4s) | **895.80** |
| **Total** | **7,905.55 (9/9)** | **6,782.35 (8/9)** | **8,513.17 (9/9)** | **8,528.85 (Rank #2)** |

- **Pre-Submission Practice & Replay Gates:** `18/18` live practice sweeps passed (`9/9` rule + `9/9` claude flag, `0` alarms, `0` charging). Replay across all 18 archived 16-bit scored sessions achieved an offline quality ceiling of `8,814.07` (`8,765.24` at 5s/task).
- **Real Public SEM Validation (47,381 Images across 8 Datasets):** `Carinthia-S` (4,365 wafer SEMs): `97.27%` localization hit rate (`0.0 px` median peak distance); `UniEM-3M` (9,106 images): `94.82%` microscopy type accuracy and `87.16%` particle density accuracy; `NFFA-Europe-Full` (25,537 images): `73.73%` particle F1 (`92.69%` recall); `Long-Tailed-Wafer-SEM` (625 images): `0.7974` DINOv2 defect AUC and `83.84%` binary VLM accuracy with `Qwen2.5-VL-72B`.

---

## 4. Reproducing Offline Verification

```bash
uv sync
uv run --no-sync pytest -q
uv run --no-sync sem-agent benchmark-local --llm rule --no-dino
uv run --no-sync sem-agent claude-demo --tasks um-mems-width,um-asic-pad,um-tilt-height,hunt-broken-wire --seed 101
# Evaluates local runs/scored_* 16-bit archives (exits cleanly with instructions on fresh clones)
uv run --no-sync python scripts/evaluate_archives.py
```
