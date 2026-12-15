# Universal SEM Autonomous Agent

Hybrid hierarchical AI + computer vision agent built with `uv` for **both** Virtual SEM tracks:
- **Challenge 3.3 (`universal-sem-metrology`)**: 16 quantitative `measure` tasks across `soimems`, `photonic`, `asic`, and `metalens` (1 attempt per task, no restarts, all `auto*` procedures locked).
- **Challenge 3.2 (`sem-defect-hunt`)**: `locate` and `measure` tasks for particles, microcracks, broken electrical connections, and fabrication defects.

---

## Architecture

1. **Task Compilation (`src/sem_agent/task_spec.py`)**
   - Deterministic rule/regex compiler parses task briefs into an immutable `TaskSpec` (`<1 ms`, 0 LLM calls), with VLM fallback for novel prompts.
2. **Safety & Budget Wrapper (`src/sem_agent/env_wrapper.py`)**
   - Clamps all controls to live `schema()` ranges, enforces `wd >= wdMin + 0.0005` (zero touch alarms), retries `503`/`429` via `Retry-After`, and triggers an 85% budget watchdog.
3. **Deterministic 4-Phase Alignment (`src/sem_agent/alignment.py`)**
   - Phase 0: 1 batched `set()` resetting `rot`, `srot`, `bsX/Y`, `stigX/Y`, `focus=wd`, optimal detector (`bse` + `25 kV` for buried structures vs. `etd` + `10 kV`).
   - Phase 1: Live readout optimization for `gunTransmission` (`gtX/Y`, `gsX/Y`), aperture wobble (`apX/Y`), and stigmator centering (`scX/Y`).
   - Phase 2: Histogram-locked Auto-BC + Blank-Region Escape spiral.
   - Phase 3: Coarse 5-point smoothed Tenengrad sweep + Rudnaya quadratic peak + alternating parabolic focus/stigmation refinement, plus high-mag `micro_autofocus`.
4. **Navigation & Perception (`src/sem_agent/navigation.py`, `src/sem_agent/perception/`)**
   - `StageMap`, pixel-to-stage kinematics, `cv2.phaseCorrelate` Jacobian verification, tiling & spatial NMS.
   - `AnomalyDINO` (`vit_small_patch14_dinov2.lvd142m` + classical patch fallback) + ghost-free `periodic_self_subtraction` (`min(|I - I_{+d}|, |I - I_{-d}|)`).
   - 16 subpixel metrology routines (`metrology.py`) + 4 routed defect detectors (`defect_detectors.py`).
5. **3-Tier VLM Stack (`src/sem_agent/llm/`)**
   - `rule`: Deterministic zero-latency fallback (0 LLM calls).
   - `mlx`: Local Apple Silicon `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` (`mlx-vlm`).
   - `kodiak`: Kodiak HPC 2× L40S `vllm` OpenAI-compatible server (`OpenAICompatVisionLLM`).
   - `claude`: Anthropic Claude API (`ANTHROPIC_API_KEY`) reserved for final scored runs.

---

## Setup & Testing (`uv`)

```bash
# Sync dependencies (local Mac)
uv sync

# Run offline deterministic E2E test suite (21 tests: alignment + 16 metrology + 4 defect hunt)
uv run --no-sync pytest -v tests/test_alignment.py tests/test_metrology_e2e.py tests/test_defect_hunt_e2e.py

# Run 20-task offline benchmark table
uv run --no-sync sem-agent benchmark-local --llm rule --no-dino

# Run local Apple Silicon open-source VLM test (Metal GPU)
uv run --no-sync pytest -v tests/test_mlx_vlm.py
uv run --no-sync sem-agent benchmark-local --llm mlx --no-dino --limit 2

# Validate pyMOE diffractive optics & semi-synthetic 16-bit defect composites
uv run --no-sync python scripts/validate_pymoe_geometry.py
uv run --no-sync python scripts/build_sandbox_bench.py --fallback-local
```

---

## Kodiak HPC (2× L40S on `idlegpu`, 72h)

1. Sync code (never copying `.env`):
   ```bash
   rsync -avz --delete --exclude='.env' --exclude='.venv' --exclude='runs' --exclude='.pytest_cache' --exclude='__pycache__' ./ orojoa@kodiak.baylor.edu:~/min-hack/
   ```
2. Setup & submit 3-day `idlegpu` job (1 node, 2 GPUs max):
   ```bash
   ssh orojoa@kodiak.baylor.edu "cd ~/min-hack && qsub scripts/kodiak/serve_vlm.pbs"
   ```
3. Tunnel from Mac and run against Kodiak vLLM:
   ```bash
   bash scripts/kodiak/tunnel.sh
   KODIAK_VLM_URL=http://127.0.0.1:8000/v1 uv run --no-sync sem-agent benchmark-local --llm kodiak --no-dino --limit 2
   ```

---

## Remote Server & Safety Rules

- **Never** run `sem-agent run-challenge` unless ready to spend the **single attempt** (`attempts: 1, restart: false`).
- Read-only inspection and unscored sandbox dry-run:
  ```bash
  uv run --no-sync sem-agent inspect
  uv run --no-sync sem-agent test-sandbox --specimen mems --llm rule --no-dino
  ```
- Scored run (explicit guard flag required, Claude API last):
  ```bash
  uv run --no-sync sem-agent run-challenge <challenge_id> --llm claude --i-understand-one-attempt
  ```
