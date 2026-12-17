# Challenge 3.3: Universal SEM Metrology - Project Summary

**Team:** Bearoscopes — Baylor University (Waco, TX, USA — Student Team): Sri Tella [Team Leader], Nicholas, Liam, Joseph, Banny  
**Repository:** [https://github.com/sri-tella/Bearoscopes](https://github.com/sri-tella/Bearoscopes)  
**Project Page:** [https://sri-tella.github.io/Bearoscopes/challenge-3-3.html](https://sri-tella.github.io/Bearoscopes/challenge-3-3.html)

---

## 1. Challenge Overview

Challenge 3.3 (`universal-sem-metrology`) requires a **single unified autonomous SEM algorithm** capable of solving all **16 quantitative metrology tasks** spanning **4 distinct semiconductor and nanophotonic specimens**:

1. **SOI-MEMS (`soimems`):** electrode finger width, moving-finger pitch, narrow inter-digitated gap, and true eucentric-tilted finger height.
2. **Photonic Integrated Circuit (`photonic`):** grating coupler pitch, grating duty cycle, buried spiral waveguide pitch beneath metal heater bars, and tilted cladding oxide-to-SiN step ratio.
3. **ASIC (`asic`):** full buried aluminium bond pad side length (including metal beneath passivation) and individual M1, M2, M3, and M4 track widths inside a stepped passivation window.
4. **Metalens (`metalens`):** circular metalens outer diameter, 2D uniform test lattice period, and individual pillar top diameter.

Every task starts off-center with severe column misalignment, defocus, stage tilt, and scan rotation, disables all built-in microscope `auto*` actions, permits only **one submission with no restarts**, and enforces tight **1% to 4% relative error tolerances**.

![Challenge 3.3 Pipeline Overview](../docs/assets/pipeline_3_3_metrology.png)

---

## 2. Unified Architecture & Physics-Aware Acquisition

### 2.1 Deterministic Task Compilation & Safety Wrapper
- **Zero-Latency Compiler (`src/sem_agent/task_spec.py`):** Compiles any challenge brief into an immutable `TaskSpec` in under 1 ms, binding specimen identity, `TaskKind`, tolerance, and imaging physics policy (surface ETD, buried high-kV BSE, or tilted projection).
- **Instrument Guardrails (`src/sem_agent/env_wrapper.py`):** Enforces `schema()` bounds on every control, holds working distance above `wdMin + 0.5 mm` (`0` touch alarms), handles `429`/`503` backoff, and enforces action/time watchdogs.

### 2.2 4-Phase Alignment Without `auto*`
`MicroscopeAligner` (`src/sem_agent/alignment.py`) restores nominal imaging geometry from arbitrary misalignment:
- **Phase 0:** Single batched reset of stage rotation, scan rotation, beam shift, stigmation, and initial detector/HV.
- **Phase 1:** 11-action multiplexed column alignment optimizing `gunTransmission` (`gtX/Y`, `gsX/Y`), aperture wobble (`apX/Y`), and stigmator centering (`scX/Y`).
- **Phase 2:** Histogram-locked Auto-BC with a blank-region spiral escape loop.
- **Phase 3:** WD-prior stigmation calibration followed by coarse-to-fine parabolic focus (`fft_tot` and Tenengrad sharpness).

### 2.3 Physics-Routed Imaging Modes
- **Surface Topography Mode (`4 to 10 kV` ETD):** Resolves crisp MEMS comb edges, shallow photonic gratings, and sub-micron metalens pillars without charging.
- **Buried Subsurface Mode (`20 to 25 kV` BSE):** Penetrates passivation layers to expose full underlying ASIC bond pads, M1-M4 metal layers, and spiral waveguides buried beneath bright surface heater bars.
- **Eucentric Tilt Projection Mode:** Tilts the stage (`0.60 to 0.785 rad`) and recovers true out-of-plane geometry via `H = L_proj / sin(tilt)` for MEMS finger height (double-rim base/top tracking) and photonic cladding step-wall ratios.

---

## 3. 16-Task Subpixel Metrology Coverage & Verification

All 16 routines in `src/sem_agent/perception/metrology.py` operate on 16-bit raw frames with subpixel interpolation (half-maximum crossings, quadratic edge peaks, 2D affine lattice folding, and Fourier harmonic analysis):

| Challenge ID | Specimen | Measurement Target | Physics Mode | Max Tol | Offline Twin Error | Acts |
|---|---|---|---|---:|---:|---:|
| `um-mems-width` | `soimems` | Electrode finger width | ETD Surface | 2.0% | 0.26% | 54 |
| `um-mems-pitch` | `soimems` | Moving-finger pitch | ETD Surface | 1.0% | 0.09% | 55 |
| `um-mems-gap` | `soimems` | Narrow electrode gap | ETD Surface | 3.0% | 1.17% | 53 |
| `um-tilt-height` | `soimems` | True finger height | ETD + Tilt | 3.0% | 0.34% | 54 |
| `um-pic-grating-pitch` | `photonic` | Grating coupler pitch | ETD Surface | 1.0% | 0.47% | 32 |
| `um-pic-grating-duty` | `photonic` | Grating duty cycle | ETD Surface | 3.0% | 0.98% | 30 |
| `um-pic-spiral-pitch` | `photonic` | Buried spiral waveguide pitch | 25 kV BSE | 2.0% | 0.09% | 53 |
| `um-pic-cladding` | `photonic` | Oxide wall / SiN ratio | ETD + Tilt | 4.0% | 2.78% | 28 |
| `um-asic-pad` | `asic` | Buried bond pad side length | 25 kV BSE | 1.5% | 0.05% | 27 |
| `um-asic-m1-width` | `asic` | M1 track width (band 1) | 25 kV BSE | 4.0% | 1.63% | 35 |
| `um-asic-m2-width` | `asic` | M2 track width (band 2) | 25 kV BSE | 4.0% | 0.70% | 33 |
| `um-asic-m3-width` | `asic` | M3 track width (band 3) | 25 kV BSE | 2.5% | 0.02% | 34 |
| `um-asic-m4-width` | `asic` | M4 track width (band 4) | 25 kV BSE | 2.0% | 0.43% | 28 |
| `um-lens-diameter` | `metalens` | Circular metalens outer diameter | ETD Surface | 1.0% | 0.04% | 28 |
| `um-lens-period` | `metalens` | Square test lattice period | ETD Surface | 1.5% | 0.01% | 32 |
| `um-lens-pillar-diameter` | `metalens` | Pillar top diameter | ETD High-Mag | 3.0% | 0.14% | 32 |

### Key Verification Results
- **20-Task Offline Physics Twin Benchmark (`benchmark-local --llm rule --no-dino`):** **20/20 PASS** (`18,180.9 / 20,000` total score). All 16 Challenge 3.3 tasks pass within `0.01%` to `2.78%` relative error in `27` to `55` actions (`0.58s` to `1.27s` per task).
- **Anthropic Claude (`claude-sonnet-4-6`) Tool-Use, Visual QA & MCP:**
  - Native `tool_use` closed-loop control (`sem-agent claude-demo`): **4/4 PASS** (`0` touch alarms, `26` tool calls, `86.51s`, `$0.2438`) across `um-mems-width` (`0.32%`), `um-asic-pad` (`0.05%` buried 25 kV BSE), `um-tilt-height` (`0.05%` eucentric tilt), and `hunt-broken-wire` (`0.05 µm`).
  - Visual QA overlay verification (`--llm claude --verify-vlm --limit 4 --no-dino`): **4/4 PASS** (`3,622.3` score, `4` Claude verification calls, `$0.0080`, `4.71s` LLM latency).
  - Stdio MCP server (`sem-agent mcp-serve`): exposes `sem_list_tasks`, `sem_compile_brief`, `sem_run_offline_task`, and `sem_check_safety_bounds`.
- **Diffractive Optics Validation (`INLnano/pyMOE`):** **4/4 PASS** (`fresnel_lens_diameter` `0.298%`, `grating_pitch` `0.018%`, `grating_duty` `2.011%`, `lattice_period` `0.011%`).
- **Automated Test Suite (`pytest -q`):** **64 passed, 2 skipped** covering column alignment, all 16 metrology tasks, 4 defect hunt tasks, real-SEM metrology edge cases, controller safety guards, MCP/Claude tool-use, and 18 scored archive replays.
- **Unscored Locked-`auto*` Remote Sandbox Probe:** Validated live remote microscope acquisition with all `auto*` actions blocked (`0` touch alarms across verified `soimems`, `photonic`, `asic`, and `metalens` runs in `23` to `62` actions).

---

## 4. Reproducing Verification

```bash
uv sync
uv run --no-sync pytest -q
uv run --no-sync sem-agent benchmark-local --llm rule --no-dino
uv run --no-sync sem-agent claude-demo
uv run --no-sync python scripts/validate_pymoe_geometry.py
```
