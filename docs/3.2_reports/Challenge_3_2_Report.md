# Universal SEM Defect Hunt: Automated Defect Detection and Metrology in a Virtual SEM

**Challenge 3.2 · Microscopy Hackathon 3**  
_Interactive WebGL Telemetry Replay:_ https://sri-tella.github.io/Bearoscopes/  
_Submission Note:_ Re-registered from `[Previous Team Name]` to `[New Team Name]` (single operator, per organizer instruction following a lost team API key).

---

## 1. Background and Motivation

Scanning electron microscopy (SEM) is a key tool for inspecting microfabricated devices such as microelectromechanical systems (MEMS), integrated circuits (ASICs), and optical metalenses. It reveals tiny defects, from contaminant particles to cracks and problems with interconnects. A good inspection answers four questions: _Is there a defect? Where is it? What is it? How big is it?_ The answers help trace the problem back to the manufacturing step that caused it. After adjusting the microscope for a sharp, clear image, operators scan a wide area at low magnification, then zoom in on anything suspicious. The challenge is to capture enough detail without spending too long on each scan.

## 2. Challenges in Real SEM Inspection

Before inspecting a microfabricated device, an operator must optimize focus and stigmation—repeating both whenever magnification or working distance changes—to prevent blur, charging, drift, or edge brightening from masking small defects or creating false artefacts. Low-magnification surveys can miss sub-micron flaws, whereas slow high-resolution scans increase inspection time and electron dose, risking carbon contamination or beam damage. Measurements also depend strongly on calibration, focus, and stage tilt for three-dimensional features.

Challenge 3.2 of Microscopy Hackathon 3, set by Diogo Aguiam and Joana Santos of INL, recreates these constraints across MEMS, ASIC, and metalens samples in a virtual SEM: each task begins with the column misaligned and the stage at an unknown position, requiring the operator to select an appropriate accelerating voltage, spot size, and detector mode alongside alignment and localization (and, in some cases, measurement) in a single attempt scored on accuracy and time.

## 3. Overview of the Nine Inspection Tasks

The nine tasks cover common challenges in inspecting microfabricated devices with an SEM, including contamination, electrical or mechanical damage, and fabrication defects. They range from finding stray particles, cracks, breaks, shorts, missing pillars, and leftover film to measuring particle size, electrode spacing, and pillar taper. The main difficulty is that defects can be tiny or low contrast, resemble normal features, or be affected by charging, focus, and sample orientation. Reliable detection and measurement therefore depend on careful imaging and calibration. Together, the tasks cover the three things an operator must do: find features that differ from the surroundings (particles, residues), find breaks or bridges in continuous structures (cracks, opens, shorts), and measure dimensions against the design (diameter, gap, taper). Accordingly, our automated process selects task-specific beam conditions before scanning—using low accelerating voltage (`1.5–4 kV`) and a fine spot size (`spot 2–3`) with secondary-electron (ETD) imaging for surface-sensitive topography and fine pillars, and switching to higher voltage (`10–25 kV`) with backscattered-electron (BSE) detection when subsurface metal or compositional contrast is required.

## 4. Inspection Workflow

The nine SEM defect-inspection tasks follow a practical workflow: first optimize brightness, contrast, focus, and astigmatism; then survey the device at low magnification with fast scans to locate key features and likely defects; inspect suspicious regions for particles, cracks, open circuits, shorts, missing pillars, or residual film; and finally confirm and measure defects at high magnification using slower scans and calibrated pixels. The process balances field of view, resolution, and time by scanning broadly at first and focusing detailed inspection where defects are most likely.

---

## 5. Automated Inspection Strategy

Our automated operator (`UniversalSEMAgent`) mirrors this microscopy workflow while minimizing wasted scans, electron dose, and stage travel:

- **Single-Step Stage Reset & Readout-Based Column Alignment:** Rather than stepping through alignment knobs one by one, the system levels the stage (`0°` tilt, `0°` rotation) in one command and aligns gun tilt, gun shift, aperture wobble, and stigmator centering directly from live beam-transmission readouts—reaching **100% gun transmission** before acquiring a slow image.
- **Fast Reduced-Area Focus, Stigmation & Exposure:** Using a **50% reduced-area scan** (scanning only the central quarter of the frame area, 4× faster than a full scan), the system brackets focus and stigmation to maximize edge sharpness, then sets brightness and contrast so subtle features are neither crushed nor saturated.
- **Wide-Area Survey → High-Magnification Verification:**
  - The system acquires a fast low-magnification overview (or sweeps across candidate tiles at short dwell times) to flag regions that deviate from normal repeating structures—such as missing metalens pillars, bridged ASIC tracks, or sub-micron particles inside MEMS finger gaps.
  - Depending on the inspection brief, it applies targeted feature measurements (edge spacing, particle diameter, or crack gap) and reserves slower secondary visual verification only for ambiguous cases.
  - Once a candidate is located, the stage slews directly onto the target, zooms in, performs a fine focus polish, and captures one crisp `1024×768` verification frame before reporting the final coordinates or dimension.

---

## 6. Results & Performance

Across the 9 scored Challenge 3.2 Defect Hunt tasks, the automated system solved **9/9** on the first attempt with a total score of **8,413.17 / 9,000** (`0` stage touch alarms, `0` secondary visual escalations needed):

| Task                  | Sample       | Result |  Score | Actions | Frames | Wall Time (s) |
| --------------------- | ------------ | -----: | -----: | ------: | -----: | ------------: |
| `hunt-patch-etched`   | Metalens     |   Pass | 974.99 |      19 |      6 |         20.88 |
| `hunt-patch-unetched` | Metalens     |   Pass | 971.83 |      31 |     17 |         32.89 |
| `hunt-particle-find`  | Wafer / MEMS |   Pass | 965.80 |      39 |     25 |         44.17 |
| `hunt-particle-size`  | Wafer / MEMS |   Pass | 965.50 |      39 |     26 |         47.39 |
| `hunt-track-short`    | ASIC         |   Pass | 948.30 |      61 |     45 |         71.46 |
| `hunt-gap-particle`   | SOI MEMS     |   Pass | 940.50 |      67 |     47 |         75.70 |
| `hunt-track-crack`    | ASIC         |   Pass | 930.89 |      78 |     59 |         85.75 |
| `hunt-pad-crack`      | SOI MEMS     |   Pass | 923.91 |      70 |     52 |         81.01 |
| `hunt-cone-angle`     | Metalens     |   Pass | 891.45 |      47 |     30 |         50.42 |

**Key Takeaways:**

- **Low Electron Dose & High Speed:** Readout-based column alignment and reduced-area focusing kept total imaging to `6–59` frames per task (`20.9–85.8 s` total wall time).
- **Interactive Replay:** Every microscope command and resulting WebGL detector frame can be inspected step by step in our static WebGL Telemetry Viewer (`docs/index.html`).

---

## 7. Practical Applications & Specimen Preservation

Beyond benchmark scoring, an automated inspection workflow offers three immediate benefits in a real semiconductor or microscopy lab:

- **Assisting SEM Operators:** Routine column alignment, stigmation, and low-magnification wafer screening consume significant operator time. Offloading repetitive setup and candidate flagging to an automated assistant lets operators focus on root-cause failure analysis and ambiguous edge cases.
- **Reducing Specimen Damage:** Because every alignment step uses live beam-transmission readouts and 50% reduced-area focusing instead of repeated full-frame scans, total electron dose is kept low (`6–59` frames per task) with `0` stage touch alarms. Precise automated calibration also enables reliable imaging at lower accelerating voltages (`1.5–4 kV`) than manual operators typically use for fast screening—further reducing charging, penetration depth, and beam damage on delicate photoresist, oxide, or MEMS structures.
- **Increasing Sample Throughput:** Reducing image acquisition overhead and shifting scan interpretation to fast automated data processing shortens per-sample microscope occupancy, allowing more specimens to be processed within the same session.

---

## 8. Limitations & Outlook

Aligning the electron column from live beam readouts before scanning saves substantial time and electron dose, while multi-scale overview-to-high-mag verification keeps localization accurate even on low-contrast features. Moving from a virtual SEM to a physical instrument introduces additional challenges—including mechanical stage backlash, thermal drift during long dwell scans, and dynamic sample charging—which would require periodic re-centering and drift-compensated imaging in real-world deployment.
