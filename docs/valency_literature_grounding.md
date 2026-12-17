# Valency Literature Grounding — Bearoscopes SEM Agent

> **Provenance: dual-MCP.** This report comes from two live MCP servers, called in one Claude Code session on 2026-12-17:
>
> 1. **`bearoscopes-sem-agent`**: offline SEM physics-twin benchmark and safety guardrails.
> 2. **`valency-mcp`** at <https://mcp.valency.io>: scholarly corpus search and BibTeX export.
>
> **MCP tools called:**
>
> | Server | Tool | Calls |
> |---|---|---|
> | bearoscopes-sem-agent | `mcp__bearoscopes-sem-agent__sem_run_offline_task` | 4 |
> | bearoscopes-sem-agent | `mcp__bearoscopes-sem-agent__sem_check_safety_bounds` | 1 |
> | valency-mcp | `mcp__valency-mcp__semantic_search_papers` | 5 |
> | valency-mcp | `mcp__valency-mcp__search_by_abstract_batch` | 1 (returned 0 hits) |
> | valency-mcp | `mcp__valency-mcp__export_papers_bibtex` | 1 (16/16 resolved) |
>
> **Citation rule:** Every paper below was returned by a `valency-mcp` tool call. Titles, authors, years, DOIs, and URLs are copied from the tool output. None were added from memory.

---

## 1. Live SEM MCP telemetry

All runs used `seed=101`.

| Challenge ID | Specimen | Task kind | Correct | Score | Error | Actions | Touch alarms | Answer |
|---|---|---|---|---|---|---|---|---|
| `um-mems-width` | soimems | mems_electrode_width | ✅ true | 933.59 | 0.258 % | 54 | 0 | 3.3912 µm (3.391219779887502e-06 m) |
| `um-asic-pad` | asic | asic_bond_pad | ✅ true | 982.80 | 0.049 % | 27 | 0 | 72.035 µm (7.203512178564667e-05 m) |
| `um-tilt-height` | soimems | mems_electrode_height | ✅ true | 941.72 | 0.337 % | 54 | 0 | 17.939 µm (1.7939312499713456e-05 m) |
| `hunt-broken-wire` | soimems | defect_broken_connection | ✅ true | 991.34 | 0.080 µm | 46 | 0 | (x, y) = (10.077 µm, −80.021 µm) |

**Aggregate:** 4/4 correct. Mean score 962.36. 181 actions in total. 0 touch alarms.

### Safety-bounds check

| Input | Result |
|---|---|
| `wd = 0.002 m`, `wd_min = 0.004 m` | **`safe: false`** |
| Warning | `wd=0.00200 m violates safety floor 0.00450 m (wdMin + 0.5 mm)` |
| Clamped value | `wd = 0.0045 m` |

The guardrail rejected a working distance 2.5 mm below the floor (wdMin + 0.5 mm margin) and clamped it to the minimum safe value.

---

## 2. Literature grounding by physics technique

### (a) BSE imaging at 20–25 kV through passivation vs. ETD surface imaging at 4–10 kV

**What the agent does:** It routes buried-feature tasks such as the ASIC bond pad and broken-wire hunt to high-kV backscattered-electron imaging. Higher beam energy lets the signal come from beneath dielectric or passivation layers. Surface-topography tasks go to low-kV secondary-electron (ETD) imaging.

| # | Paper | Authors | Year | Venue | DOI / URL | How it grounds the agent |
|---|---|---|---|---|---|---|
| A1 | Non-destructive imaging of buried electronic interfaces using a decelerated scanning electron beam | Hirohata, A.; Yamamoto, Y.; Murphy, B. A.; Vick, A. J. | 2016 | *Nature Communications* 7:12701 | [doi:10.1038/ncomms12701](https://doi.org/10.1038/ncomms12701) · [PubMed 27586090](https://pubmed.ncbi.nlm.nih.gov/27586090/) | Shows that controlling landing energy selects the depth of buried device interfaces that can be imaged without damage. |
| A2 | Resolution of non-destructive imaging by controlled acceleration voltage in scanning electron microscopy | Elphick, K.; Aditya, B. D.; Wu, J.; Ohta, M.; Hirohata, A. | 2021 | *Ultramicroscopy* 228:113316 | [doi:10.1016/j.ultramic.2021.113316](https://doi.org/10.1016/j.ultramic.2021.113316) · [PubMed 34119806](https://pubmed.ncbi.nlm.nih.gov/34119806/) | Quantifies how imaging resolution of buried layers depends on acceleration voltage. This is the trade-off behind the kV routing policy. |
| A3 | About the information depth of backscattered electron imaging | Piňos, J.; Mikmeková, Š.; Frank, L. | 2017 | *Journal of Microscopy* 266(3):335–342 | [doi:10.1111/jmi.12542](https://doi.org/10.1111/jmi.12542) · [PubMed 28248420](https://pubmed.ncbi.nlm.nih.gov/28248420/) | Measures BSE information depth against beam energy directly, using buried precipitates and FIB cross-sections, and compares it with Monte Carlo. Supports the depth-vs-kV model. |
| A4 | Backscattered electron imaging and scanning transmission electron microscopy imaging of multi-layers | Merli, P. G.; Morandi, V.; Corticelli, F. | 2003 | *Ultramicroscopy* 94(2):89–98 | [PubMed 12505758](https://pubmed.ncbi.nlm.nih.gov/12505758/) (no DOI returned) | Shows that BSE contrast in semiconductor multilayers depends on Z/density and on interaction-volume size. |

> **Caveat:** None of these papers tests the exact 20–25 kV BSE vs. 4–10 kV ETD operating points. They ground the physics underneath that choice: information depth rises with beam energy. The specific kV windows are engineering choices in the agent.

### (b) Autonomous SEM autofocus and astigmatism correction by sharpness optimization (Tenengrad / FFT)

**What the agent does:** It maximizes an image-sharpness metric over working distance and stigmator settings. Tenengrad is a gradient-energy metric. The FFT metric measures high-frequency spectral energy.

| # | Paper | Authors | Year | Venue | DOI / URL | How it grounds the agent |
|---|---|---|---|---|---|---|
| B1 | Evaluating sharpness functions for automated scanning electron microscopy | Rudnaya, M. E.; Mattheij, R. M. M.; Maubach, J. M. L. | 2010 | *Journal of Microscopy* 240(1):38–49 | [doi:10.1111/j.1365-2818.2010.03383.x](https://doi.org/10.1111/j.1365-2818.2010.03383.x) · [PubMed 21050212](https://pubmed.ncbi.nlm.nih.gov/21050212/) | **Most direct support.** Benchmarks SEM autofocus functions and finds that **derivative-based (Tenengrad-family) and Fourier-transform metrics** beat statistical, intensity, and histogram metrics. |
| B2 | Combining gradient ascent search and support vector machines for effective autofocus of a field emission-scanning electron microscope | Dembélé, S.; Lehmann, O.; Medjaher, K.; Marturi, N.; Piat, N. | 2016 | *Journal of Microscopy* 264(1):79–87 | [doi:10.1111/jmi.12419](https://doi.org/10.1111/jmi.12419) · [PubMed 27159047](https://pubmed.ncbi.nlm.nih.gov/27159047/) | Gradient-ascent search over focus measures on a Zeiss Auriga FE-SEM from ×300 to ×160 000. Same search pattern as the agent's focus loop. |
| B3 | DeepFocus: fast focus and astigmatism correction for electron microscopy | Schubert, P. J.; Saxena, R.; Kornfeld, J. | 2024 | *Nature Communications* 15(1):948 | [doi:10.1038/s41467-024-45042-3](https://doi.org/10.1038/s41467-024-45042-3) · [PubMed 38296974](https://pubmed.ncbi.nlm.nih.gov/38296974/) · preprint [arXiv:2305.04977](https://arxiv.org/abs/2305.04977) | Recent data-driven joint focus and **astigmatism** correction for high-throughput SEM. A learned alternative to the agent's metric-based loop. |
| B4 | Support system for fine focusing and astigmatism correction using an auditory signal in scanning electron microscopy | Oho, E.; Suzuki, K.; Yamazaki, S. | 2017 | *Microscopy (Oxford)* 66(3):187–197 | [doi:10.1093/jmicro/dfx007](https://doi.org/10.1093/jmicro/dfx007) · [PubMed 28339777](https://pubmed.ncbi.nlm.nih.gov/28339777/) | Uses an SNR-based focus metric for fine focus and astigmatism correction on noisy TV-rate SEM images. |

### (c) Eucentric stage-tilt 3D SEM height and sidewall metrology

**What the agent does:** For `um-tilt-height`, it images the feature at two or more eucentric stage tilts. It then recovers height (and sidewall geometry) from parallax, which is stereo-photogrammetry.

| # | Paper | Authors | Year | Venue | DOI / URL | How it grounds the agent |
|---|---|---|---|---|---|---|
| C1 | Three-Dimensional (3D) Nanometrology Based on Scanning Electron Microscope (SEM) Stereophotogrammetry | Tondare, V. N.; Villarrubia, J. S.; Vladár, A. E. | 2017 | *Microscopy and Microanalysis* 23(5):967–977 | [doi:10.1017/S1431927617012521](https://doi.org/10.1017/S1431927617012521) · [PubMed 28918765](https://pubmed.ncbi.nlm.nih.gov/28918765/) | NIST validation of tilt-pair SEM height reconstruction against Monte Carlo virtual samples (JMONSEL). Reports ≈46 % error on low-contrast uniform zones, which is a known failure mode to guard against. |
| C2 | Virtual rough samples to test 3D nanometer-scale scanning electron microscopy stereo photogrammetry | Villarrubia, J. S.; Tondare, V. N.; Vladár, A. E. | 2016 | *Proc. SPIE* 9778 | [doi:10.1117/12.2219777](https://doi.org/10.1117/12.2219777) · [PubMed 28736475](https://pubmed.ncbi.nlm.nih.gov/28736475/) | Uses trapezoidal lines with known geometry. Line **height and width** come out within ≈1 nm, which is the same CD/height task family as the agent. |
| C3 | Calibration-free quantitative surface topography reconstruction in scanning electron microscopy | Faber, E. T.; Martinez-Martinez, D.; Mansilla, C.; Ocelík, V.; De Hosson, J. Th. M. | 2015 (epub 2014) | *Ultramicroscopy* 148:31–41 | [doi:10.1016/j.ultramic.2014.08.009](https://doi.org/10.1016/j.ultramic.2014.08.009) · [PubMed 25255373](https://pubmed.ncbi.nlm.nih.gov/25255373/) | Multi-tilt digital image correlation for 3D topography without precise knowledge of the rotation axis. |
| C4 | A technique for the non-destructive EUV mask sidewall angle measurement using scanning electron microscope | Lee, S.; Lee, J.; Ban, S.; Oh, H.-K.; Nam, B.; Kim, S.; Yim, D.; Kim, O. | 2013 | *Journal of Nanoscience and Nanotechnology* 13(12):8032–8035 | [PubMed 24266186](https://pubmed.ncbi.nlm.nih.gov/24266186/) (no DOI returned) | Measures **sidewall angle** non-destructively from SEM edge width plus height. Agrees with TEM cross-sections to within 0.62° on average. |

### (d) Foundation models (DINOv2) and deep-learning anomaly detection in semiconductor SEM inspection

**What the agent does:** For defect hunts such as `hunt-broken-wire`, it uses patch-level features from a foundation model (DINOv2) or deep-learning anomaly scoring to localize defects. No defect labels are needed.

| # | Paper | Authors | Year | Venue | DOI / URL | How it grounds the agent |
|---|---|---|---|---|---|---|
| D1 | Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers | Huang, C.-F. (Frank); Sieg, K.; Karlinksy, L.; Flores, N.; Sheraw, R.; Zhang, X. | 2025 | IEEE ASMC 2025 (per DOI) | [doi:10.1109/ASMC64512.2025.11010396](https://doi.org/10.1109/ASMC64512.2025.11010396) · [arXiv:2506.03345](https://arxiv.org/abs/2506.03345) | **Direct DINOv2 + wafer SEM support.** Transfer learning from DINOv2 on 300 mm IBM Albany fab SEM defect images. Reaches >90 % accuracy with fewer than 15 images per class. |
| D2 | AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2 | Damm, S.; Laszkiewicz, M.; Lederer, J.; Fischer, A. | 2024 | arXiv preprint (no peer-review venue or DOI returned by valency-mcp) | [arXiv:2405.14529](https://arxiv.org/abs/2405.14529) | Training-free DINOv2 patch nearest-neighbour anomaly detection and segmentation for industrial inspection. Same paradigm as the agent's detector. |
| D3 | SEM-CLIP: Precise Few-Shot Learning for Nanoscale Defect Detection in Scanning Electron Microscope Image | Jin, Q.; Jiang, Y.; Lu, X.; Liu, Y.; Chen, Y.; Gao, D.; Sun, Q.; Zhuo, C. | 2025 (arXiv) | ACM proceedings (per DOI) | [doi:10.1145/3676536.3676752](https://doi.org/10.1145/3676536.3676752) · [arXiv:2502.14884](https://arxiv.org/abs/2502.14884) | Few-shot foundation-model (CLIP) classification and segmentation of nanoscale wafer defects in SEM images. |
| D4 | Automatic defect segmentation by unsupervised anomaly learning | Ofir, N.; Yacobi, R.; Granoviter, O.; Levant, B.; Shtalrid, O. | 2022 | IEEE ICIP 2022 (per DOI) | [doi:10.1109/ICIP46576.2022.9898035](https://doi.org/10.1109/ICIP46576.2022.9898035) · [arXiv:2202.02998](https://arxiv.org/abs/2202.02998) | Unsupervised SEM defect segmentation trained only on clean semiconductor images. |

> **Venue note:** For D1, D3, and D4, valency-mcp returned arXiv records with publisher DOIs. The venues shown are inferred from those DOI prefixes and were not separately verified. For D2, valency-mcp returned no DOI, so it is cited only as an arXiv preprint.

---

## 3. Verified BibTeX bibliography

The entries below are copied verbatim from `mcp__valency-mcp__export_papers_bibtex` (16 of 16 IDs resolved, `not_found: 0`). Each entry's provenance `source` field was `metadata`. That means the server built the BibTeX from corpus metadata and did not fetch it live from CrossRef or arXiv. Check page ranges and venues against the publisher record before submitting a camera-ready version.

```bibtex
@article{hirohata2016nondestructive,
  title = {Non-destructive imaging of buried electronic interfaces using a decelerated scanning electron beam.},
  author = {Hirohata, Atsufumi and Yamamoto, Yasuaki and Murphy, Benedict A and Vick, Andrew J},
  year = {2016},
  journal = {Nature communications. 2016;7:12701},
  doi = {10.1038/ncomms12701}
}

@article{elphick2021resolution,
  title = {Resolution of non-destructive imaging by controlled acceleration voltage in scanning electron microscopy.},
  author = {Elphick, Kelvin and Aditya, Bernardus D and Wu, Jiaqi and Ohta, Michihiro and Hirohata, Atsufumi},
  year = {2021},
  journal = {Ultramicroscopy. 2021;228:113316},
  doi = {10.1016/j.ultramic.2021.113316}
}

@article{pinos2017about,
  title = {About the information depth of backscattered electron imaging.},
  author = {Piňos, J and Mikmeková, Š and Frank, L},
  year = {2017},
  journal = {Journal of microscopy. 2017;266(3):335-342},
  doi = {10.1111/jmi.12542}
}

@article{merli2003backscattered,
  title = {Backscattered electron imaging and scanning transmission electron microscopy imaging of multi-layers.},
  author = {Merli, P G and Morandi, V and Corticelli, F},
  year = {2003},
  journal = {Ultramicroscopy. 2003;94(2):89-98}
}

@article{rudnaya2010evaluating,
  title = {Evaluating sharpness functions for automated scanning electron microscopy.},
  author = {Rudnaya, M E and Mattheij, R M M and Maubach, J M L},
  year = {2010},
  journal = {Journal of microscopy. 2010;240(1):38-49},
  doi = {10.1111/j.1365-2818.2010.03383.x}
}

@article{dembele2016combining,
  title = {Combining gradient ascent search and support vector machines for effective autofocus of a field emission-scanning electron microscope.},
  author = {Dembélé, S and Lehmann, O and Medjaher, K and Marturi, N and Piat, N},
  year = {2016},
  journal = {Journal of microscopy. 2016;264(1):79-87},
  doi = {10.1111/jmi.12419}
}

@article{schubert2024deepfocus,
  title = {DeepFocus: fast focus and astigmatism correction for electron microscopy.},
  author = {Schubert, P J and Saxena, R and Kornfeld, J},
  year = {2024},
  journal = {Nature communications. 2024;15(1):948},
  doi = {10.1038/s41467-024-45042-3}
}

@article{oho2017support,
  title = {Support system for fine focusing and astigmatism correction using an auditory signal in scanning electron microscopy.},
  author = {Oho, Eisaku and Suzuki, Kazuhiko and Yamazaki, Sadao},
  year = {2017},
  journal = {Microscopy (Oxford, England). 2017;66(3):187-197},
  doi = {10.1093/jmicro/dfx007}
}

@article{tondare2017threedimensional,
  title = {Three-Dimensional (3D) Nanometrology Based on Scanning Electron Microscope (SEM) Stereophotogrammetry.},
  author = {Tondare, Vipin N and Villarrubia, John S and Vladár, András E},
  year = {2017},
  journal = {Microscopy and microanalysis : the official journal of Microscopy Society of America, Microbeam Analysis Society, Microscopical Society of Canada. 2017;23(5):967-977},
  doi = {10.1017/S1431927617012521}
}

@article{villarrubia2016virtual,
  title = {Virtual rough samples to test 3D nanometer-scale scanning electron microscopy stereo photogrammetry.},
  author = {Villarrubia, J S and Tondare, V N and Vladár, A E},
  year = {2016},
  journal = {Proceedings of SPIE--the International Society for Optical Engineering. 2016;9778},
  doi = {10.1117/12.2219777}
}

@article{faber2014calibrationfree,
  title = {Calibration-free quantitative surface topography reconstruction in scanning electron microscopy.},
  author = {Faber, E T and Martinez-Martinez, D and Mansilla, C and Ocelík, V and Hosson, J Th M De},
  year = {2014},
  journal = {Ultramicroscopy. 2015;148:31-41},
  doi = {10.1016/j.ultramic.2014.08.009}
}

@article{lee2013technique,
  title = {A technique for the non-destructive EUV mask sidewall angle measurement using scanning electron microscope.},
  author = {Lee, Sangheon and Lee, Junhwan and Ban, Sanghyun and Oh, Hye-Keun and Nam, Byungho and Kim, Sangpyo and Yim, Donggyu and Kim, Ohyun},
  year = {2013},
  journal = {Journal of nanoscience and nanotechnology. 2013;13(12):8032-5}
}

@misc{huang2025semiconductor,
  title = {Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers},
  author = {Chien-Fu (Frank) Huang and Katherine Sieg and Leonid Karlinksy and Nash Flores and Rebekah Sheraw and Xin Zhang},
  year = {2025},
  doi = {10.1109/ASMC64512.2025.11010396},
  eprint = {2506.03345},
  archiveprefix = {arXiv},
  primaryclass = {cs.CV}
}

@misc{damm2024anomalydino,
  title = {AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},
  author = {Simon Damm and Mike Laszkiewicz and Johannes Lederer and Asja Fischer},
  year = {2024},
  eprint = {2405.14529},
  archiveprefix = {arXiv},
  primaryclass = {cs.CV}
}

@misc{jin2025semclip,
  title = {SEM-CLIP: Precise Few-Shot Learning for Nanoscale Defect Detection in Scanning Electron Microscope Image},
  author = {Qian Jin and Yuqi Jiang and Xudong Lu and Yumeng Liu and Yining Chen and Dawei Gao and Qi Sun and Cheng Zhuo},
  year = {2025},
  doi = {10.1145/3676536.3676752},
  eprint = {2502.14884},
  archiveprefix = {arXiv},
  primaryclass = {cs.CV}
}

@misc{ofir2022automatic,
  title = {Automatic defect segmentation by unsupervised anomaly learning},
  author = {Nati Ofir and Ran Yacobi and Omer Granoviter and Boris Levant and Ore Shtalrid},
  year = {2022},
  doi = {10.1109/ICIP46576.2022.9898035},
  eprint = {2202.02998},
  archiveprefix = {arXiv},
  primaryclass = {cs.CV}
}
```
