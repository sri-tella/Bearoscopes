# Bearoscopes Final Challenge 3.2 UK Runbook (`c32-uk-final`)

This branch (`c32-uk-final`) contains the frozen, offline- and Practice-verified Challenge 3.2 (`sem-defect-hunt`) agent ready for the **4th & final `Bearoscopes` teammate slot** from a low-latency **UK** connection (`~25–45 ms` RTT to the SemTwin server in Portugal).

> **Important:** SemTwin team scoring keeps the **best score per challenge** across all teammates (`max(Sri, Nick, Liam, UK_teammate)`). Previous scores (`8,528.85` team best) are permanently safe, and this final attempt can only improve our score toward **`8,850 – 8,950+`**.

---

## 0. Pre-Run Machine Checklist
1. **Use wired Ethernet** (avoid Wi-Fi jitter or VPNs — verify no corporate/university VPN routes via US/Germany).
2. **Disable OS sleep / display lock** during the 2–4 minute run (`caffeinate -d` on macOS, AC power plugged in).
3. **Close ALL SemTwin browser viewer tabs** during automated runs so browser polling/rendering never contends with the simulation engine.
4. **Never share or print API keys** in Slack, screenshots, or terminal logs.

---

## 1. Environment Setup (Fresh Clone)

```bash
git clone -b c32-uk-final https://github.com/sri-tella/Bearoscopes.git sem-uk-final
cd sem-uk-final
uv sync
```

*(If updating an existing clone:)*
```bash
git fetch origin
git checkout c32-uk-final
git pull --ff-only origin c32-uk-final
uv sync
```

Create `.env` in the repository root (`sem-uk-final/.env`) with **your unused 4th `Bearoscopes` Track 3.2 API key**:

```env
SEMTWIN_URL=https://virtual-sem-hackathon.bracara-photonics.com
SEMTWIN_KEY_3_2=<YOUR_UNUSED_BEAROSCOPES_TRACK_3_2_KEY>
# Optional safety fallback (not called unless a specialized detector has low confidence):
ANTHROPIC_API_KEY=<OPTIONAL_OR_EMPTY>
```

---

## 2. Mandatory Pre-Flight Test Gates (Run ALL 3 Before `--scored`)

Do **not** touch any scored `hunt-*` task until **all 3 gates pass cleanly**:

### Gate 1 — Offline Self-Test (`0` network calls)
Verifies environment imports, WebSocket/write-combining safety invariants, detectors, and local 20-task benchmark:

```bash
uv run --no-sync python scripts/run_uk_final.py --offline-gate
```
*(Equivalent to `uv run --no-sync pytest -q && uv run --no-sync sem-agent benchmark-local --llm rule --no-dino`.)*

**Pass criteria (verified baseline on `c32-uk-final`):**
- `pytest -q`: **53 passed, 2 skipped** (`0` failures)
- `benchmark-local`: **20/20 PASS** (`Total Score: 18036.4`, `0` LLM calls)
- Optional archive replay check (`uv run --no-sync python scripts/evaluate_archives.py` if local `runs/scored_*` archives exist): `Team-Best Quality Ceiling 8941.10`, `Liam-Replay Quality 8888.97`, `Calibration summary: 9/9 PASS`

---

### Gate 2 — UK Identity, Clean Session & Latency Check (`0` scored actions)
Confirms the `.env` key belongs to **`Bearoscopes` / `sem-defect-hunt`**, zero stale open sessions exist, all **9/9 `hunt-*`** challenges are `available`, and measures real HTTP RTT from your UK host:

```bash
uv run --no-sync python scripts/run_uk_final.py --check-uk
```

**Pass criteria:**
- `Identity: team=Bearoscopes | operator=<YOUR_NAME> | ... | comp=sem-defect-hunt`
- `Sessions: open=0`
- `Hunt tasks: available=9/9`
- `RTT median <= 50 ms` *(if `> 65 ms`, check Wi-Fi / VPN before running Gate 3)*

---

### Gate 3 — Live UK 9/9 Randomized Practice Sweep (`0`-pt `try-hunt-*`, `--scored-budget`)
Runs all 9 Practice tasks end-to-end with random seeds using the real Challenge 3.2 budget (`150` actions / `600s` per task):

```bash
uv run --no-sync python scripts/run_uk_final.py --practice
```

**Pass criteria (enforced by `--practice` — must hit 9/9 cleanly before Gate 4):**
- **`9/9` solved** (`correct=True` on every `try-hunt-*` task)
- **`0` touch alarms** (`ta=0`) and **`0` charging** (`chg=False`)
- **`img_wall_s < 2.0 s`** on every task (confirms WebSocket `/stream` is working cleanly without HTTP fallback stalls)
- **Safe charge drift:** hard pass requires `drift <= 600.0 nm` (`run_uk_final.py` prints `[WARN high drift]` above `450 nm` on `try-hunt-track-crack`, `120 nm` on `try-hunt-gap-particle`, and `200 nm` on other tasks)
- **Zero rate-limit errors:** ~330–350 total actions across all 9 tasks, `0` LLM calls, zero HTTP `429` errors

### Verified 18/18 Pre-Release Practice Baseline (from US host before push)
- **Sweep 1 (`--llm rule --no-dino`): `9/9` solved** | `335` acts | `690` HTTP calls | `496.6s` wall | `max_drift = 52.4 nm` | `0` touch alarms | `0` charging | `0` LLM calls
- **Sweep 2 (`--llm claude`): `9/9` solved** | `344` acts | `707` HTTP calls | `471.3s` wall | `max_drift = 34.2 nm` | `0` touch alarms | `0` charging | `0` LLM calls

| Practice Task (`--scored-budget`) | Sweep 1 Acts / Wall / Drift | Sweep 2 Acts / Wall / Drift |
| --- | --- | --- |
| `try-hunt-patch-unetched` | 25 / 28.9s / 0.0 nm | 25 / 34.1s / 0.0 nm |
| `try-hunt-patch-etched` | 17 / 21.7s / 3.0 nm | 17 / 22.5s / 13.6 nm |
| `try-hunt-pad-crack` | 30 / 46.4s / 0.7 nm | 32 / 45.2s / 2.6 nm |
| `try-hunt-particle-find` | 34 / 50.5s / 15.5 nm | 34 / 48.8s / 0.0 nm |
| `try-hunt-particle-size` | 33 / 45.2s / 0.0 nm | 34 / 41.0s / 2.1 nm |
| `try-hunt-track-short` | 52 / 77.7s / 14.2 nm | 54 / 76.3s / 19.8 nm |
| `try-hunt-track-crack` | 57 / 81.2s / 52.4 nm | 66 / 91.3s / 34.2 nm |
| `try-hunt-gap-particle` | 48 / 87.6s / 0.0 nm | 43 / 61.1s / 0.0 nm |
| `try-hunt-cone-angle` | 39 / 57.4s / 0.0 nm | 39 / 51.1s / 0.0 nm |

---

## 3. Gate 4 — Final 1-Attempt Scored Submission (Canary-Protected)

Once Gates 1, 2, and 3 all pass:

```bash
uv run --no-sync python scripts/run_uk_final.py --scored --i-understand-one-attempt
```

**What this command does automatically:**
1. Runs **`hunt-patch-etched` first as a live UK canary** (~17 actions, `< 5s` wall time from UK).
2. **Automatic Canary Safety Guard:** If `hunt-patch-etched` scores `< 975.0` (which would indicate unexpected network lag, WS issues, or rate limiting), the script **stops automatically** *before* touching the remaining 8 one-attempt challenges!
3. If `hunt-patch-etched >= 975.0`, it sequentially runs the remaining 8 scored challenges with `3.0s` spacing (`--track 3.2 --i-understand-one-attempt --llm claude`), archives every run under `runs/scored_uk_<challenge_id>/`, saves `runs/scored_uk_summary.json`, and prints the live **Bearoscopes Team Leaderboard** score.

*(To override the canary threshold only if explicitly decided by the team: pass `--no-canary-stop`.)*

---

## 4. Troubleshooting & Post-Run Handoff

- **If Gate 2 shows `open > 0` sessions:** close stale Practice/sandbox sessions (never close a live `hunt-*` scored session blindly!).
- **If Gate 3 shows `img_wall_s > 1.0s` repeatedly:** check corporate firewall/proxy blocking `wss://` WebSocket upgrades on `virtual-sem-hackathon.bracara-photonics.com/v1/sessions/.../stream`.
- **If Gate 4 stops at the canary (`hunt-patch-etched < 975`):** share `runs/scored_uk_hunt-patch-etched/telemetry.json` and `trace.jsonl` with the team before running the remaining 8 tasks.
- **After completion:** send back `runs/scored_uk_summary.json` and `runs/scored_uk_*/telemetry.json` (plus `runs/uk_practice_summary.json`) so the team can verify every run and score.
