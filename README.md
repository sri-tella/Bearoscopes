# Team Bearoscopes - Universal SEM Autonomous Agent

**ML for Microscopy Hackathon 3 (Challenges 3.2 & 3.3)**  
**Team:** Sri Tella (Team Leader), Nicholas, Liam, Joseph, Banny  
**Project Website:** [https://sri-tella.github.io/Bearoscopes/](https://sri-tella.github.io/Bearoscopes/)

- **Challenge 3.2 (`sem-defect-hunt`):** **9/9 solved** on scored one-attempt evaluation, **8,528.85 / 9,000 Team Best (Rank #2 overall)**, **0 touch alarms**, **0 charging**, **0 LLM calls**. See [Challenge 3.2 Summary](submissions/challenge_3_2_summary.md).
- **Challenge 3.3 (`universal-sem-metrology`):** Single unified agent covering **16 quantitative `measure` tasks** across **4 specimens** (`soimems`, `photonic`, `asic`, `metalens`) with all `auto*` routines disabled (`16/16` offline physics twin PASS at `0.02%` to `2.78%` relative error; `4/4` pyMOE optics PASS; `59` pytest PASS). See [Challenge 3.3 Summary](submissions/challenge_3_3_summary.md).
- **Video Walkthrough Scripts:** See [Video Scripts](submissions/video_scripts.md).

![Universal SEM Autonomous Agent Overview](docs/assets/overview_architecture.png)

---

## Submission Highlights

| Track | Scope | Key Result | Summary Link |
|---|---|---|---|
| **Challenge 3.2** | 9 defect localization & measurement tasks (`sem-defect-hunt`) | **9/9 solved**, **8,528.85 / 9,000** (Rank #2), 0 alarms, 0 LLM calls | [Challenge 3.2 Summary](submissions/challenge_3_2_summary.md) |
| **Challenge 3.3** | 16 unified metrology tasks across 4 specimens (`universal-sem-metrology`) | **16/16 offline twin PASS** (`0.02%` to `2.78%` err), `4/4` pyMOE PASS | [Challenge 3.3 Summary](submissions/challenge_3_3_summary.md) |
| **Real Public SEM Validation** | 8 public SEM benchmarks (**47,381 images**) | **97.27%** Carinthia-S hit rate, **94.82%** UniEM-3M acc, **73.73%** NFFA F1 | [Real SEM Results](#real-public-sem-generalization) |

---

## Unified System Architecture

1. **Deterministic Task Compiler (`src/sem_agent/task_spec.py`):** Compiles challenge briefs into an immutable `TaskSpec` in `<1 ms` (`0` LLM calls), binding specimen, `TaskKind`, tolerance, and detector/HV/tilt policy, with VLM fallback for novel prompts.
2. **Safety & Budget Wrapper (`src/sem_agent/env_wrapper.py`):** Clamps all controls to live `schema()` bounds, enforces `wd >= wdMin + 0.5 mm` (`0` touch alarms), retries `503`/`429` via `Retry-After`, and triggers an 85% budget watchdog.
3. **4-Phase Deterministic Alignment (`src/sem_agent/alignment.py`):**
   - Phase 0: 1 batched `set()` resetting `rot`, `srot`, `bsX/Y`, `stigX/Y`, `focus=wd`, and optimal detector/HV.
   - Phase 1: 11-action multiplexed column alignment optimizing `gunTransmission` (`gtX/Y`, `gsX/Y`), aperture wobble (`apX/Y`), and stigmator centering (`scX/Y`).
   - Phase 2: Histogram-locked Auto-BC with blank-region spiral escape.
   - Phase 3: WD-prior stigmation calibration (preventing sagittal focus traps) followed by coarse-to-fine parabolic focus (`fft_tot` and Tenengrad sharpness) plus rolling 100%-coverage WebSocket `StreamFrameBuffer` assembly and 2x2 FFT block-repeat auto-decimation.
4. **Dual-Track Navigation & Subpixel Perception (`src/sem_agent/navigation.py`, `src/sem_agent/perception/`):**
   - `StageMap`, pixel-to-stage kinematics, `cv2.phaseCorrelate` Jacobian verification, tiling, and spatial NMS.
   - `AnomalyDINO` (`vit_small_patch14_dinov2.lvd142m` + classical patch fallback) and ghost-free `periodic_self_subtraction`.
   - 16 subpixel metrology engines (`metrology.py`) and 9 routed defect detectors (`defect_detectors.py`).
5. **Multi-Tier VLM Gate (`src/sem_agent/llm/`):** Deterministic `rule` fast-path (`0` LLM calls when high-confidence), local Apple Silicon `mlx` (`Qwen2.5-VL-7B-Instruct-4bit`), `minimax` Coding Plan VLM, and `claude` API rescue.

---

## Challenge 3.2: SEM Defect Hunt (Rank #2, 8,528.85 / 9,000)

![Challenge 3.2 Defect Hunt Pipeline](docs/assets/pipeline_3_2_defect_hunt.png)

### Scored One-Attempt Results (`Bearoscopes`)

| Challenge | Sri (9/9) | Nick (8/9) | Liam (9/9) | Team Best | Liam Acts / Wall |
|---|---:|---:|---:|---:|---:|
| `hunt-patch-unetched` | 811.77 | 907.70 | **971.83** | **971.83** | 31 / 32.9s |
| `hunt-patch-etched` | 963.05 | 726.89 | **974.99** | **974.99** | 19 / 20.9s |
| `hunt-pad-crack` | 918.74 | **935.24** | 923.91 | **935.24** | 70 / 81.0s |
| `hunt-particle-find` | 943.39 | 926.40 | **965.80** | **965.80** | 39 / 44.2s |
| `hunt-particle-size` | 738.18 | 702.83 | **965.50** | **965.50** | 39 / 47.4s |
| `hunt-track-short` | 823.90 | 853.70 | **948.30** | **948.30** | 61 / 71.5s |
| `hunt-track-crack` | 901.43 | 895.40 | **930.89** | **930.89** | 78 / 85.8s |
| `hunt-gap-particle` | 909.29 | 0.00 | **940.50** | **940.50** | 67 / 75.7s |
| `hunt-cone-angle` | **895.80** | 834.19 | 891.45 | **895.80** | 47 / 50.4s |
| **Total** | **7,905.55** | **6,782.35** | **8,513.17** | **8,528.85** | **451 / 509.8s** |

- **Pre-submission live practice gate:** `18/18` PASS across Sweep 1 (`--llm rule --no-dino`) and Sweep 2 (`--llm claude`), `0` touch alarms, `0` charging, `0` LLM calls.
- **16-bit scored archive replay ceiling:** `8,814.07` quality ceiling (`8,765.24` at 5s/task).

---

## Challenge 3.3: Universal SEM Metrology (16 Tasks, 4 Specimens)

![Challenge 3.3 Metrology Pipeline](docs/assets/pipeline_3_3_metrology.png)

A single unified agent handles all 16 quantitative measurement tasks across `soimems`, `photonic`, `asic`, and `metalens` using physics-routed imaging (`4 to 10 kV` ETD surface mode, `20 to 25 kV` BSE buried passivation penetration, and eucentric tilt projection `H = L_proj / sin(tilt)`):

- **20-task offline physics twin (`sem-agent benchmark-local --llm rule --no-dino`):** **20/20 PASS** (`18,174.7 / 20,000` total score, `0` LLM calls), with all 16 metrology tasks between `0.02%` and `2.78%` relative error (`27` to `55` actions).
- **Diffractive optics (`scripts/validate_pymoe_geometry.py`):** **4/4 PASS** (`0.018%` to `2.011%` relative error).
- **Unit & real-SEM test suite (`pytest -q`):** **59 passed, 2 skipped**.

---

## Real Public SEM Generalization

Evaluated across **47,381 real SEM images** from 8 public benchmarks:
- **Carinthia-S (4,365 wafer SEMs):** `97.27%` localization hit rate (`0.0 px` median peak distance, `0.4364` mean IoU).
- **UniEM-3M (9,106 images):** `94.82%` microscopy type accuracy, `87.16%` particle density accuracy.
- **NFFA-Europe-Full (25,537 images):** `73.73%` particle F1 (`61.20%` precision, `92.69%` recall).
- **Long-Tailed-Wafer-SEM (625 images):** `0.7974` DINOv2 defect-vs-normal AUC, `74.56%` (`7B`) to `83.84%` (`72B`) VLM binary accuracy.
- **BAM-Nanoparticle-SEM (40 images) & EMPS (465 images):** `0.3967` and `0.3932` watershed particle F1.

---

## Setup & Offline Testing (`uv`)

```bash
# Sync dependencies
uv sync

# Run full automated test suite (59 passed, 2 skipped)
uv run --no-sync pytest -q

# Run 20-task offline benchmark (16 metrology + 4 defect hunt)
uv run --no-sync sem-agent benchmark-local --llm rule --no-dino

# Validate pyMOE diffractive optics & semi-synthetic defect composites
uv run --no-sync python scripts/validate_pymoe_geometry.py
uv run --no-sync python scripts/build_sandbox_bench.py --fallback-local

# Run local Apple Silicon open-source VLM test (Metal GPU)
uv run --no-sync pytest -v tests/test_mlx_vlm.py
```

---

## Remote Server & Safety Rules

- **Never** run `sem-agent run-challenge` unless ready to spend the **single scored attempt** (`attempts: 1, restart: false`).
- Read-only inspection and unscored sandbox dry-run:
  ```bash
  uv run --no-sync sem-agent inspect
  uv run --no-sync sem-agent test-sandbox --specimen soimems --llm rule --no-dino
  ```
- Scored run (explicit guard flag required):
  ```bash
  uv run --no-sync sem-agent run-challenge <challenge_id> --llm claude --i-understand-one-attempt
  ```
