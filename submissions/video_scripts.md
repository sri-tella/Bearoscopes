# ~2-Minute Hackathon Video Walkthrough Scripts

Use these concise recording guides to capture clean, legible ~2-minute videos for the submission form. Keep browser zoom at 125%+ so all text, tables, and diagrams remain crisp.

---

## Video 1: Challenge 3.2 (SEM Defect Hunt) - 120s Script

**Visual Deck / Screen Order:**
1. **0:00 - 0:15 (Hook & Result):** Open [https://sri-tella.github.io/Bearoscopes/challenge-3-2.html](https://sri-tella.github.io/Bearoscopes/challenge-3-2.html).
   - Script: "Hi, I am [Name] from Team Bearoscopes at Baylor University in Texas. For Challenge 3.2, SEM Defect Hunt, our hybrid neuro-symbolic autonomous agent solved all 9 defect hunt challenges on one-attempt scored evaluation, reaching a Team Best of 8,528.85 out of 9,000 for Rank #2 overall, with zero touch alarms and zero charging."
2. **0:15 - 0:45 (Problem & Alignment):** Zoom into `pipeline_3_2_defect_hunt.png` (stages 1 to 3).
   - Script: "Every task starts misaligned and out of focus with all built-in microscope auto routines locked, and a hard cap of 150 actions and 600 simulated seconds. Our agent first runs an 11-action multiplexed column alignment for gun transmission, aperture wobble, and stigmator centering, then calibrates stigmation at the working-distance prior before sweeping focus so periodic structures never fall into a sagittal focus trap. Frames stream over a rolling 100%-coverage WebSocket buffer with 2x2 FFT decimation, matching HTTP GET /image at 0.0 mean difference."
3. **0:45 - 1:25 (Routed Subpixel Detectors):** Pan across Stage 4 of the diagram and show a 4-panel forensic image from `runs/scored_liam_hunt-particle-size/` or `runs/scored_liam_hunt-track-crack/`.
   - Script: "A deterministic compiler routes each task to a specialized subpixel computer-vision pipeline: overview fast-path for metalens patches in 19 to 31 actions, leave-one-out template residuals for gold pad cracks, a 360-ray unclipped outer-limb deconvolution caliper for particle sizing, 5-column stepped-window filtering under 20 kV BSE for buried ASIC M3 shorts and M4 cracks, comb-gap search with 1400x rescue for MEMS gap particles, and 2D affine lattice folding for pillar cone angles."
4. **1:25 - 1:42 (Live WebGL Telemetry Replay):** Open [https://sri-tella.github.io/Bearoscopes/viewer.html](https://sri-tella.github.io/Bearoscopes/viewer.html) and step through a recorded run.
   - Script: "We also built an interactive Three.js WebGL telemetry viewer that replays exact-seed trace.jsonl and telemetry.json logs step by step, showing live Tenengrad sharpness curves, patch saliency, and physical defect accuracy."
5. **1:42 - 1:58 (Results & Generalization):** Scroll to the 9-task scored table and real-SEM validation metrics.
   - Script: "Across Liam's 9/9 run of 8,513.17, Sri's 9/9 run of 7,905.55, and Nick's 8/9 run, our team reached 8,528.85 points. Beyond the simulator, we benchmarked our detectors and VLM stack on 47,381 real SEM images across 8 public datasets including 97.27% localization hit rate on Carinthia-S and 94.82% classification on UniEM-3M. Thank you."

---

## Video 2: Challenge 3.3 (Universal SEM Metrology) - 120s Script

**Visual Deck / Screen Order:**
1. **0:00 - 0:18 (Hook & Scope):** Open [https://sri-tella.github.io/Bearoscopes/challenge-3-3.html](https://sri-tella.github.io/Bearoscopes/challenge-3-3.html).
   - Script: "Hi, I am [Name] from Team Bearoscopes, a student team at Baylor University in the US. For Challenge 3.3, Universal SEM Metrology, we built a single unified agent that handles all 16 quantitative measurement tasks across four completely different specimens: SOI-MEMS, Photonic PICs, ASICs, and Metalenses, with all microscope auto routines disabled."
2. **0:18 - 0:50 (Architecture & Physics Routing):** Zoom into `pipeline_3_3_metrology.png`.
   - Script: "From the natural-language brief, a deterministic compiler classifies the target metrology task in under one millisecond and sets the microscope physics mode. Surface features like MEMS comb fingers, photonic gratings, and metalens pillars use 4 to 10 kV ETD to avoid charging. Buried features like ASIC bond pads, M1 to M4 interconnect bands, and buried photonic waveguides under metal heater bars switch to 20 to 25 kV BSE. Three-dimensional step heights tilt the stage and recover true height via H equals projected length divided by sine of tilt."
3. **0:50 - 1:25 (Subpixel Metrology, Claude Tool-Use & Live Verification):** Scroll through the 16-task table and show `uv run --no-sync sem-agent benchmark-local --llm rule --no-dino` (plus `claude-demo` / MCP support) in a large-font terminal.
   - Script: "Each feature is measured on 16-bit images using subpixel half-max edge interpolation, periodic pitch estimation with heater masking, 2D affine lattice folding, and double-rim tilt projection. On our 20-task offline physics twin, all 16 Challenge 3.3 tasks pass in 27 to 55 actions with 0.01% to 2.78% relative error. We also verified closed-loop Anthropic Claude Sonnet 4.6 tool-use control at 4/4 pass across surface ETD, 25 kV BSE subsurface, tilt height, and defect localization, plus a stdio MCP server and 64 automated pytest checks."
4. **1:25 - 1:42 (WebGL Telemetry Replay):** Show [https://sri-tella.github.io/Bearoscopes/viewer.html](https://sri-tella.github.io/Bearoscopes/viewer.html) playing back a trace.
   - Script: "Judges can also inspect any run step-by-step in our Three.js WebGL telemetry viewer."
5. **1:42 - 1:58 (Wrap-Up):** Show [https://sri-tella.github.io/Bearoscopes/](https://sri-tella.github.io/Bearoscopes/) and the GitHub repo.
   - Script: "All code, offline benchmarks, and documentation are open under MIT license on our GitHub repository and project site. Thank you."
