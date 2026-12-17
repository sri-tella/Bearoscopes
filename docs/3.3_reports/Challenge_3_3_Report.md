# Universal SEM Metrology: Automated Critical-Dimension Measurement in a Virtual SEM

**Challenge 3.3 · Microscopy Hackathon 3**  
*Interactive WebGL Telemetry Replay:* https://sri-tella.github.io/Bearoscopes/

---

## 1. Background and Motivation

In microfabrication, verifying that critical dimensions match design specifications is just as important as finding isolated defects. Scanning electron microscopy (SEM) provides the nanometer-scale resolution needed to measure ASIC metal interconnects, photonic waveguide gratings, MEMS comb-drive clearances, and optical metalens pillars. Unlike defect hunting—which asks *whether* and *where* a flaw exists—dimensional metrology asks *how large* a normal feature is within strict relative tolerances. Accurate measurements allow engineers to detect process drift in lithography, etching, or deposition before devices fail electrically or optically.

## 2. Challenges in Real SEM Metrology

Reliable SEM dimensional measurement is constrained by microscope calibration and beam-sample physics. Focus blur and residual astigmatism broaden edge transitions, directly skewing narrow line-width and gap measurements. Sample rotation or tilt introduces geometric foreshortening, while uncalibrated magnification or working distance shifts pixel scale. Beam conditions must also be matched to the specimen: buried ASIC metal layers (`M1–M4`, bond pads) and photonic spiral waveguides beneath surface heater bars require higher accelerating voltage (`20–25 kV`) and backscattered-electron (BSE) detection for subsurface layer contrast, whereas delicate photonic gratings, metalens pillars, and MEMS comb fingers require lower accelerating voltage (`4–10 kV`) with secondary-electron (ETD) imaging to preserve surface edges and limit charging. Challenge 3.3 of Microscopy Hackathon 3 recreates these constraints across 16 tasks spanning ASIC, metalens, SOI MEMS, and photonic integrated circuit (PIC) samples, starting from a misaligned column and unknown stage position with `1%–4%` relative error tolerances.

## 3. Overview of the 16 Metrology Tasks & Workflow

The 16 tasks span three core metrology regimes: (1) **isolated feature dimensions** (`um-asic-m1-width` to `m4-width`, `um-asic-pad`, `um-lens-diameter`, `um-lens-pillar-diameter`, `um-mems-width`, `um-mems-gap`), (2) **periodic spacing and duty cycle** (`um-lens-period`, `um-mems-pitch`, `um-pic-grating-pitch`, `um-pic-grating-duty`, `um-pic-spiral-pitch`), and (3) **three-dimensional tilted geometry** (`um-tilt-height` for MEMS finger height and `um-pic-cladding` for oxide-to-SiN step ratio). Following standard microscopy practice, our workflow levels the stage (`0°` rotation and tilt, or eucentric stage tilt for 3D features), calibrates column alignment, focus, stigmation, and exposure, navigates to the target structure, and acquires calibrated high-magnification frames to extract edge-to-edge widths, periodic pitch, or tilt-projected step heights.

## 4. Automated Calibration & Measurement Strategy

Our automated operator (`UniversalSEMAgent`) executes this metrology workflow while minimizing scan count and wall time:

- **Single-Step Stage Reset & Readout-Based Column Alignment:** Levels the stage in one step and aligns gun tilt, gun shift, aperture wobble, and stigmator centering from live beam-transmission readouts (`100%` transmission) before slow imaging.
- **Reduced-Area Focus, Stigmation & Exposure:** Brackets focus and stigmation using 50% reduced-area scans (4× faster than full frames) and sets brightness/contrast to prevent clipped edge profiles.
- **Structure Navigation & Dimension Extraction:** Slews to the design region specified by the brief and uses calibrated high-resolution images to measure edge-to-edge widths and gaps, repeating spacing for periodic pitches and duty cycles, or projected vertical step offsets under `35°–45°` stage tilt for `um-tilt-height` and `um-pic-cladding`.

## 5. Results Across All 16 Metrology Tasks

Evaluated on our local `LocalSEMSession` metrology suite, the system solved **16/16** tasks (`0` touch alarms):

| Task                          | Sample   | Result |  Score | Actions | Frames |
|-------------------------------|----------|-------:|-------:|--------:|-------:|
| `um-asic-m1-width`            | ASIC     | Pass   | 795.21 |      35 |     28 |
| `um-asic-m2-width`            | ASIC     | Pass   | 911.20 |      33 |     27 |
| `um-asic-m3-width`            | ASIC     | Pass   | 995.53 |      34 |     28 |
| `um-asic-m4-width`            | ASIC     | Pass   | 891.78 |      28 |     22 |
| `um-asic-pad`                 | ASIC     | Pass   | 982.80 |      27 |     23 |
| `um-lens-diameter`            | Metalens | Pass   | 980.28 |      28 |     23 |
| `um-lens-period`              | Metalens | Pass   | 986.42 |      32 |     27 |
| `um-lens-pillar-diameter`     | Metalens | Pass   | 974.70 |      32 |     27 |
| `um-mems-gap`                 | SOI MEMS | Pass   | 803.42 |      53 |     48 |
| `um-mems-pitch`               | SOI MEMS | Pass   | 952.06 |      55 |     51 |
| `um-mems-width`               | SOI MEMS | Pass   | 934.21 |      54 |     47 |
| `um-pic-cladding`             | Photonic | Pass   | 652.13 |      28 |     23 |
| `um-pic-grating-duty`         | Photonic | Pass   | 835.13 |      30 |     27 |
| `um-pic-grating-pitch`        | Photonic | Pass   | 762.98 |      32 |     27 |
| `um-pic-spiral-pitch`         | Photonic | Pass   | 974.47 |      53 |     48 |
| `um-tilt-height`              | SOI MEMS | Pass   | 941.61 |      54 |     50 |

## 6. Practical Applications & Outlook

- **Automated In-Line CD & Process Control:** Offloading repetitive column alignment, stigmation, and edge-to-edge critical-dimension (CD) extraction lets SEM operators audit lithography and etch tolerances across ASIC `M1–M4` interconnects, photonic grating pitch/duty cycles, MEMS comb clearances, and metalens pillar arrays without manual line-profile cursor placement.
- **Non-Destructive Metrology on Sensitive Structures:** Readout-based alignment and 50% reduced-area focusing keep electron dose low (`22–51` frames per task) with `0` touch alarms, while precise calibration supports reliable edge metrology at `4 kV` ETD—preventing charging distortion and linewidth shrinkage on delicate photonic waveguides and suspended MEMS fingers.
- **Higher Wafer & Die Sampling Throughput:** Reducing image acquisition overhead and shifting pitch, width, and tilt-height calculations to fast automated processing shortens per-site measurement time, allowing more dies and process-control structures to be verified per microscope session.

---

## 7. Limitations & Outlook

Automated column calibration and sub-pixel edge/pitch extraction provide consistent dimensional repeatability while minimizing electron dose. Extending this metrology workflow from a virtual SEM to physical instruments requires accounting for mechanical stage backlash, thermal drift during high-magnification line scans, and specimen-specific edge-threshold calibration (especially on low-contrast or charging dielectric layers).
