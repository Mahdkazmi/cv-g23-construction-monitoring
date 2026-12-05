# G-23: Project Progress & Findings
**Construction progress monitoring from photos: images → metric 3D → BIM → per-element status**
Computer Vision (CS4059), Fall 2026, FAST-NUCES Islamabad · status as of **1 Dec 2026**

> Numbers marked **(chart)** were read from `results/plot_macro_f1.png` and `plot_fscore.png` and are accurate
> to about ±0.01. Replace them with the exact values from `G23_outputs/results/table_main.md` before submitting.
> Numbers without a mark were printed directly by the pipeline.

---

## 1. Verdict in one paragraph

The project meets **every requirement** of the course statement: a reproducible baseline built on the selected
paper, an end-to-end pipeline, a documented dataset with a stress-test subset, a systematic failure analysis,
an improved system, a quantitative comparison with ablations, a working demo and a full README. Its **strongest part is the failure
analysis**. We found and measured a silent, severe failure of the published pipeline: RAP placed the model **48° and 7.6 m off** (F@10 cm 0.005).
We also found a **13.3 % metric-scale error** in AMB3R. Our registration check raises element-status macro-F1 from **0.15 to ~0.41** and 3D accuracy from **0.005 to ~0.59** on the standard split.
The rest of the improved method gives **clear gains under poor lighting, noise and low resolution**, for example
dark images, where 3D F@10 cm goes from 0.29 to 0.49 (chart). The average gain over the fixed baseline is **small (+0.01)**, and
**motion blur is a regression**. This is a solid, defensible project with honest results. It is not a
dramatic improvement across the board.

---

## 2. Checklist against the project statement

### 2.1 Requirements (section 2 of the statement)
| Requirement | What we have | Status |
|---|---|---|
| Implement the selected paper(s) as a reproducible baseline | AMB3R (CVPR'26, base paper) + RAP (ECCV'26), pinned commits, authors' weights, minimal T4 patches documented | ✅ done |
| End-to-end pipeline: data → preprocessing → inference → evaluation → demo | Steps 0–10, one Colab notebook, resume-safe, results on Drive | ✅ done |
| Custom/public dataset, documented, with stress-test scenarios | LivingBIM (public, CC BY 4.0) → 36 views made by us; 14 stress splits made by us (7 conditions × mild/severe); simulated construction states | ✅ done (data document due 2 Dec) |
| Explore limitations & failure cases (illumination, occlusion, noise, low-res, …) | Blur, dark, noise, low-res, JPEG, occlusion, few views; plus registration and scale failures found on clean data | ✅ done, strong |
| Overcome identified limitations | Registration check, adaptive enhancement, AMB3R + DA3 fusion, confidence filtering, BIM-guided scale, crop | ✅ done |
| Document & validate improvement (standard + challenging, gains and trade-offs) | `table_main`, `table_failure_analysis`, `table_ablation`, plots, oracle upper bound | ✅ done (tables to be copied into the report) |
| Live demo showing improved behaviour on failing cases | Gradio app: Compare / Timeline / Drone / Results. A Gradio file-path bug was fixed on 30 Nov | ⚠️ needs a final test on Colab with the real results |
| Documentation for reproducibility | README: install, run baseline vs improved, expected outputs, troubleshooting, licences | ✅ done |

### 2.2 Deliverables (section 3)
| Deliverable | Due | Status |
|---|---|---|
| Code + models + dataset (+ data document) | **2 Dec** | Code ready; dataset on Kaggle (`g23-views-std`). **To do:** zip the code, share the dataset link, write the 1–2 page data document (README §3 and §11 have the content) |
| Report (PDF, 12 sections) | **3 Dec** | ❌ not written |
| Slides (.pptx) + 10–15 min talk | **4 Dec** | ❌ not made |
| Live demo | **4 Dec** | ⚠️ app works on test data; rehearse on Colab, record a backup video |

### 2.3 Self-assessment against the grading criteria (section 4)
| Criterion | Our evidence | Expected standing |
|---|---|---|
| Baseline implementation & pipeline design | Three 2026 papers integrated, 11 modular steps, runs on a free T4 | **Strong** |
| Systematic exploration of where the baseline fails | 8 splits × 2 metrics, failure table, registration and scale failures quantified, old results kept as evidence (`results_rap_only/`) | **Strong** |
| Design of a solution to the limitations | Every fix targets a measured failure (see §5) | **Good** |
| Verified improvement on standard & challenging cases | Large gain from the registration fix; condition-specific gains; small average gain; one regression (blur) | **Moderate**, our weakest point |
| Code quality, modularity, reproducibility | Baseline / improved / ablations selected by flags in one pipeline; seeded; tuning separated from testing | **Strong** |
| Report: failure depth & root cause | Root causes are known (symmetric plain room for RAP, scale bias, enhancement × blur) | Strong *if written up well* |
| Report: comparative results, ablations, visuals | Tables + plots exist; ablation table still to be read and interpreted | Good once filled in |
| Presentation & Q&A | Story is clear; Q&A risks listed in §9 | Depends on rehearsal |

---

## 3. What we built (short)

```
photos ─► [enhance]* ─► AMB3R ─► [+ DA3 fusion, filter]* ─► 3D points (m)
                                                            │
BIM (IFC) ─► labelled points per element ─────────────────► registration: RAP + classical candidate,
                                                            checked against the BIM [+ BIM scale, crop]*
                                                            │
                                     per element: built / missing / deviated / not visible + deviation (cm)
                                                            │
                         simulated construction stages ─► scores (macro-F1, progress error, F@10 cm vs scan)
* = improved method only
```

| Variant | Purpose |
|---|---|
| `baseline` | AMB3R + RAP (with our registration check, see §6) |
| `improved` | + enhancement, AMB3R+DA3 fusion, filtering, BIM-guided scale, crop |
| `abl_no_enhance / no_fusion / no_filter / no_bimscale` | improved minus one part (ablations) |
| `oracle` | true camera poses, an upper bound and not a method |
| RAP alone (`results_rap_only/`) | the papers exactly as published, kept as failure evidence |

---

## 4. Dataset

| Item | Source | Made by us? |
|---|---|---|
| BIM (IFC), laser scan, 3 panoramas of one classroom (6 × 8 × 5.7 m) | **LivingBIM**, Zenodo 10.5281/zenodo.8084421, CC BY 4.0 | No, public (disclosed) |
| 36 pinhole views (1024×768, 90° FOV) with exact poses | cut from the panoramas | **Yes** |
| 1 % laser-scan subsample (324 k points) | from the scan | **Yes** |
| 14 stress splits: blur, dark, noise, low-res, JPEG, occlusion, few views (mild/severe), seed 23 | from the 36 views | **Yes** |
| Simulated progress: 4 cumulative stages, 25 % elements removed, 25 % moved 10 cm | from the BIM | **Yes** |
| 197 Pix4D drone images (24 used) | Pix4D example dataset ("Courtesy of Pix4D") | No, qualitative only |

**Stated limitation:** no public dataset pairs images of a site *under construction* with its BIM, so
construction states are simulated on a finished room.

---

## 5. Findings: where the base method fails (failure analysis)

| # | Finding | Evidence | Root cause |
|---|---|---|---|
| F1 | **RAP silently returns a wrong placement** | 48.6° rotation, 7.64 m shift; F@10 cm **0.005**; macro-F1 **0.155** (std) | Symmetric, plain-walled box room; photo-based cloud (noise, gaps, points through windows) differs from the clean scans RAP was trained on; no error raised |
| F2 | **AMB3R's metric scale is 13.3 % too large** | sim3 scale 0.882 on std; scale_ratio 1.132 in step 4 | Feed-forward metric scale is biased on this indoor scene |
| F3 | **Degraded images break reconstruction** | 3D F@10 cm drops from 0.59 (std) to 0.18–0.29 on low-res, noise, dark, JPEG, occlusion (chart) | Low-confidence depth on textureless walls and degraded pixels |
| F4 | **Few views (6) are hardest for status** | baseline macro-F1 0.31 (chart), the lowest of all splits | Large parts of the room unseen → "not visible" / missing confusion |
| F5 | Reference AMB3R quality on clean data is good *up to scale* | 36 views: 117 s, 11.4 GB GPU, median rotation error 1.08°, F@10 cm 0.81 (sim3-aligned) | The failure is in scale and registration, not the shape |

---

## 6. What we did about it

| Fix | Targets | Effect measured |
|---|---|---|
| **Registration check** (RAP + classical yaw search + ICP candidate; keep whichever puts more points within 10 cm of the BIM) | F1 | On std: RAP 3.4 % vs classical 39 % of points within 10 cm → classical chosen; rotation error **2.3°**, median fit **7.1 cm**; macro-F1 0.15 → **0.41**, F@10 cm 0.005 → **0.59** |
| **BIM-guided scale** (room height from the BIM, then similarity ICP on structural elements, scale clamped 0.7–1.3) | F2 | part of `improved`; its contribution is in the ablation table (pending) |
| **Adaptive enhancement** (dark / noise / JPEG) | F3 | dark: F@10 cm 0.29 → 0.49 (chart) |
| **AMB3R + DA3 fusion where AMB3R is unsure, plus filtering** | F3, F4 | noise: 0.26 → 0.38; low-res: 0.18 → 0.25 (F@10 cm, chart) |
| **Threshold tuning on even element ids only** | fair evaluation | best r_cov 0.15 m, cov_min 0.4, dev_thr 0.06 m (macro-F1 0.70 on tuning elements); all reported scores use odd ids |

> **Note on fairness.** The registration check is applied to *all* methods, including the baseline, so the
> "baseline" in the main table is already "AMB3R + RAP + our check". The papers exactly as published are kept in
> `results_rap_only/`. In the report, show three rows: **published → + check → + full improved**.

---

## 7. Results

### 7.1 Effect of the registration fix (std split)
| | macro-F1 | 3D F@10 cm (vs laser scan) |
|---|---|---|
| Published pipeline (RAP alone) | 0.155 | ~0.005 |
| + our registration check (= baseline) | ~0.41 (chart) | ~0.59 (chart) |
| + full improved method | ~0.48 (chart) | ~0.54 (chart) |
| Oracle (true camera poses, earlier run) | 0.656 | 0.807 |

### 7.2 Baseline vs improved on all splits (chart values)
| Split | macro-F1 base → impr | 3D F@10 cm base → impr | Verdict |
|---|---|---|---|
| std | 0.41 → **0.48** | **0.59** → 0.54 | mixed |
| dark_severe | 0.38 → **0.49** | 0.29 → **0.49** | ✅ clear win |
| lowres_severe | 0.44 → **0.54** | 0.18 → **0.25** | ✅ win |
| noise_severe | 0.46 ≈ 0.45 | 0.26 → **0.38** | ✅ better 3D |
| jpeg_severe | **0.41** → 0.38 | 0.21 → **0.27** | mixed |
| occlusion_severe | **0.48** → 0.46 | 0.26 → **0.30** | mixed |
| views_severe | 0.31 → **0.34** | **0.31** → 0.23 | mixed |
| blur_severe | **0.46** → 0.31 | **0.56** → 0.29 | ❌ regression |
| **mean of 8** | **0.42 → 0.43** | **0.33 → 0.34** | small gain |

Improved wins 4/8 splits on macro-F1 and 5/8 on 3D F@10 cm.

### 7.3 Detailed baseline run (std, default thresholds, before tuning)
- Registration: classical candidate chosen; rotation error 2.30°; scale ratio 1.132; centre shift 0.84 m; median fit 0.071 m
- Status: accuracy 0.692, macro-F1 0.541; built F1 0.80, missing F1 0.49, deviated F1 0.33 (**only 3 deviated test elements**)
- Simulated stages, true vs detected progress: 15 → 31 %, 54 → 77 %, 77 → 77 %, 100 → 85 %; mean progress error 13.5 pp

### 7.4 Drone (Pix4D, qualitative)
24 of 197 images. Baseline: 4.87 M points in 46.8 s. Improved: 3.31 M points in 51.8 s (filtered, cleaner).
There is no BIM or ground truth for this site, so it is reconstruction only.

### 7.5 Ablations
**Pending:** read `results/table_ablation.md`. Main question to answer: does `abl_no_enhance` beat `improved` on
blur_severe? If so, enhancement causes the blur regression (see §8).

---

## 8. How promising are the results? (honest assessment)

**Promising**
- The single most valuable result: the **published pipeline does not work on a real BIM scenario**, and we show
  *why* and fix it. That goes from almost zero to usable (macro-F1 ×2.6, F@10 cm ×100). This is exactly the "identify
  where the article fails, then overcome it" that the statement asks for.
- The improved method gives **large, targeted gains under poor illumination** (the main real-site problem) and
  under noise and low resolution.
- Evaluation is **rigorous**: separate tuning and test elements, an oracle upper bound, ablations, all splits reported,
  the old failing results kept, nothing cherry-picked.

**Less promising / limitations to state**
- The **average** gain of the full improved method over the fixed baseline is small (+0.01 macro-F1, +0.01 F@10 cm).
- **Blur regression** (0.46 → 0.31 macro-F1). Likely cause: enhancement sharpens or denoises blurred images into
  artefacts. Future fix: detect blur (e.g. Laplacian variance) and skip enhancement.
- On std, improved has *lower* 3D F@10 cm (0.54 vs 0.59) despite better labels, so filtering or scale changes cost some geometric accuracy.
- The registration success comes from the **classical** candidate, not from RAP. The contribution is the *verification*,
  not a better learned registration.
- **Small test set for "deviated"** (≈3 elements), so macro-F1 per split is noisy. Lean on the 3D metric and the averages.
- One room, simulated construction, drone data without ground truth: **generalisation is not proven**.
- Gap to the oracle (0.66 / 0.81) shows **camera pose and scale estimation** remain the main bottleneck.

**Overall:** a well-executed reproduction and failure study with a **convincing fix for a critical failure** and a
**condition-specific improvement**. It is not a universal one. Presented honestly, this satisfies the statement fully.

---

## 9. Likely Q&A questions and short answers
| Question | Answer |
|---|---|
| Did you just replace RAP? | No. RAP still runs; we added a check against the BIM and a classical fallback. On this room the fallback wins, and `--no_verify` reproduces RAP alone. |
| Why is the improvement so small on average? | The biggest error (registration) is fixed in both methods; the remaining gains are condition-specific: big for dark, noise and low-res, negative for blur. |
| Why does blur get worse? | Enhancement is tuned for dark, noise and JPEG; on blurred images it adds artefacts that DA3/AMB3R turn into wrong depth. The ablation shows which part causes it. |
| Did you tune on the test set? | No. Thresholds were tuned on even element ids of the baseline/std run; scores use odd ids. |
| Is the dataset yours? | The raw data is LivingBIM (public, cited). The views, stress splits and construction simulation are ours. |
| Why simulate construction? | No public dataset pairs images of an unfinished site with its BIM. Simulation gives exact ground truth. |

---

## 10. Remaining to-do (in order)
1. Copy `table_main.md`, `table_ablation.md`, `table_failure_analysis.md` from Drive; replace every **(chart)** value above.
2. Interpret the ablation table (which part helps where; cause of the blur regression).
3. Generate pictures: `status_views.png` for dark_severe and blur_severe (cell F2), `align_topview.png`, and the RAP-alone vs checked placement.
4. **2 Dec:** zip the code, share the Kaggle dataset link + stress splits, write the data document.
5. **3 Dec:** report (Abstract, Intro, Literature, Baseline, Dataset, Failure Analysis, Proposed Solution,
   Implementation, Experiments + ablations, Discussion, Conclusion, References).
6. **4 Dec:** slides (.pptx), rehearse 10–15 min, test the demo on Colab (Compare → dark_severe), record a backup video.
7. Optional, if GPU time allows: a blur check that skips enhancement for blurred images, rerun `improved` on
   blur_severe, and report it as an additional, clearly labelled experiment.
