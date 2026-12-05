# G-23 Project, Explained Simply
**Checking construction progress from ordinary photos**
Computer Vision (CS4059), Fall 2026, FAST-NUCES Islamabad

This file is for anyone who wants to understand the project quickly: what problem it solves, how the pipeline works
step by step, what we changed, and what the results mean. No prior 3D knowledge needed.

---

## 1. The problem in one minute

On a construction site, managers keep asking three questions:
1. **What has been built so far?**
2. **What is still missing?**
3. **Was anything built in the wrong place?**

Every building has a digital 3D plan called the **BIM** (Building Information Model, stored as an `.ifc` file). It
lists every wall, column, slab and beam with its exact position. Today, people compare the real building with the
BIM using measuring tapes or an expensive **laser scanner**.

**Our idea:** use only **normal photos**. Turn them into 3D, lay that 3D on top of the BIM, and check each element
automatically.

Think of it like a LEGO model and its instruction booklet: we photograph the model, rebuild it in the computer,
put it next to the booklet, and tick off which bricks are there, which are missing and which are in the wrong spot.

---

## 2. The research papers we used

The course asks us to take a published paper as the **baseline**, find where it fails, and improve it.
We used three 2026 papers with the authors' pretrained weights, so no training was needed:

| Paper | What it does (simply) | Its job in our project |
|---|---|---|
| **AMB3R** (CVPR 2026), **our base paper** | Photos in → 3D point cloud in real **metres** + where each camera was. One fast pass, no slow optimisation | Turns the photos into 3D |
| **RAP** (ECCV 2026) | Finds how to rotate and move one 3D shape so it sits exactly on another | Lays our 3D on top of the BIM |
| **Depth Anything 3 (DA3)** (ICLR 2026) | Another model that estimates how far away each pixel is | A "second opinion" in our improved method |

The papers are about 3D reconstruction and registration in general, not construction. **We built the construction-checking
system around them.**

---

## 3. The data

| What | Where it comes from | Did we make it? |
|---|---|---|
| A real classroom (6 × 8 × 5.7 m): its BIM, a laser scan, 3 panoramic (360°) photos | **LivingBIM** public dataset (Zenodo, CC BY 4.0) | No, public (cited) |
| **36 normal photos** cut out of the panoramas, with the exact camera position of each | from the panoramas | **Yes** |
| **Damaged versions** of the photos: blur, dark, noise, low resolution, JPEG, occlusion, only 6 views (each mild and severe = 14 sets) | from the 36 photos | **Yes** |
| **Fake construction stages**: 4 stages (structure → walls → frame → complete); 25 % of elements removed, 25 % moved by 10 cm | from the BIM | **Yes** |
| 197 drone photos of a real building (24 used) | Pix4D example data | No, used only as a visual demo |

**Why fake construction stages?** The classroom is already finished, and no public dataset has photos of an
*unfinished* building together with its BIM. By removing and moving elements ourselves, we know the right answer
for every element, so we can score the system exactly.

**What is "the truth"?** The laser scan is the real as-built geometry. The camera positions are known exactly.

---

## 4. The pipeline, step by step

```
             ┌──────────────────────────── BASELINE ────────────────────────────┐
 36 photos ─►│ AMB3R: photos → 3D points (metres) → RAP: place 3D on the BIM     │─► check every element ─► scores
             └──────────────────────────────────────────────────────────────────┘
 BIM (.ifc) ─► dots on every wall / column / slab / beam ──────────┘
```

| Step | Folder | What happens | Simple picture |
|---|---|---|---|
| 0 | `step0_data_prep` | Cut panoramas into 36 photos; prepare drone photos | Get the photos ready |
| 1 | `step1_bim_to_points` | Turn every BIM element into a cloud of labelled dots ("this dot belongs to Wall_3") | Turn the plan into dots |
| 2 | `step2_align_bim_to_scan` | Line the BIM up with the laser scan once (this is our "truth" frame) | Put plan and reality in the same place |
| 3 | `step3_reconstruction` | **AMB3R** turns photos into a 3D point cloud (and DA3 for the improved method) | Rebuild the room in 3D |
| 4 | `step4_registration` | **RAP** places the 3D cloud on the BIM (+ our check, see §6) | Lay tracing paper over the drawing |
| 5 | `step5_element_status` | For each element: dots close to it → **built**; no dots → **missing**; dots ~6+ cm off → **deviated**; no camera saw it → **not visible** | Tick off each brick |
| 6 | `step6_stress_tests` | Make the damaged photo sets | Test in bad conditions |
| 7 | `step7_simulate_progress` | Apply the fake construction stages, run step 5 again, compare with the known answer | Exam with an answer key |
| 8 | `step8_improved` | Our improvements: image enhancement, AMB3R+DA3 fusion, filtering | The fix |
| 9 | `step9_evaluation` | Metrics, tables, plots, threshold tuning | Mark the exam |
| 10 | `step10_demo` | Web demo app (Gradio) | Show it live |

Everything is run from one Colab notebook: `notebooks/MAIN_run_full_pipeline_colab.ipynb` (free T4 GPU).
Results are saved on Google Drive in `G23_outputs/`.

---

## 5. What went wrong with the original method (failure analysis)

When we tested the papers as they are, we found these problems:

| # | Problem | Numbers | Why |
|---|---|---|---|
| 1 | **RAP placed the 3D model in the wrong place, silently** | 48° rotated and 7.6 m off; label score 0.15, 3D score 0.005 (both near zero) | The classroom is a plain, symmetric box: turned around it looks almost the same. Photo-based 3D is also noisier than the clean scans RAP was trained on. And RAP gives no warning |
| 2 | **AMB3R's size was wrong** | everything 13 % too big | Its "metres" are biased on this indoor scene |
| 3 | **Bad photos give bad 3D** | 3D score drops from 0.59 (clean) to 0.18–0.29 (dark, noise, low-res, JPEG, occlusion) | Plain white walls and damaged pixels give wrong depth |
| 4 | **Few photos are hardest** | lowest label score (0.31) with only 6 views | Big parts of the room are never seen |

Problem 1 is the most important: a wrong placement makes **every** later answer wrong.

---

## 6. What we changed

### Fix 1: check the placement (registration check)
We no longer trust RAP blindly:
1. Stand the 3D model upright (floor flat, walls vertical) using the camera directions.
2. **Candidate A:** RAP's placement.
3. **Candidate B:** a simple classical search. Take a horizontal slice of the walls (1.0–2.2 m high), which looks like the
   room's outline from above. Try every rotation in 2° steps, find the best overlap with the BIM's outline, then fine-tune
   with **ICP** (repeatedly snap each point to its nearest BIM point and nudge the model closer).
4. Fine-tune both candidates the same way, then **measure what share of points lies within 10 cm of the BIM**.
5. Keep the winner, and write which one won into `reg_report.json`.

On the clean photos: RAP 3.4 % vs classical **39 %** within 10 cm, so the classical candidate was chosen.
The placement is now **2.3° and about 7 cm off** instead of 48° and 7.6 m.

### Fix 2: the improved method (4 additions on top)
| Addition | What it does | Problem it targets |
|---|---|---|
| **Image enhancement** | brighten dark photos, remove noise and JPEG blocks, leave good photos alone | bad photos |
| **AMB3R + DA3 fusion** | where AMB3R is unsure, use Depth Anything 3's depth | wrong depth on plain walls |
| **Filtering** | throw away dots that are clearly wrong | noise in 3D |
| **BIM-guided scale** | use the real room height from the BIM to fix the 13 % size error | wrong size |

### Fair testing
- **Ablations:** the improved method with one addition switched off each time (`abl_no_enhance`, `abl_no_fusion`,
  `abl_no_filter`, `abl_no_bimscale`), to see what each part contributes.
- **Oracle:** the system given the *perfect* camera positions, which shows the best score possible.
- **No cheating:** decision thresholds were tuned on half of the elements (even IDs). All reported scores use the other
  half (odd IDs). Best thresholds: coverage radius 15 cm, min coverage 40 %, deviation threshold 6 cm.

---

## 7. How to read the scores

| Score | Meaning | Range |
|---|---|---|
| **macro-F1** (label score) | How well each element gets the correct label (built / missing / deviated), averaged so every class counts equally | 0 = useless, 1 = perfect |
| **e2e F@10 cm** (3D score) | What share of our 3D lies within 10 cm of the real laser scan, after our own placement | 0 = useless, 1 = perfect |
| **progress error** | How far the detected "% built" is from the true "% built" | lower is better |

---

## 8. Results

### 8.1 The registration fix (clean photos)
| Version | Label score | 3D score |
|---|---|---|
| Papers exactly as published (RAP alone) | 0.15 | 0.005 |
| + our registration check (this is our **baseline** from now on) | ~0.41 | ~0.59 |
| + full improved method | ~0.48 | ~0.54 |
| Oracle (perfect camera positions), best possible | 0.66 | 0.81 |

### 8.2 Baseline vs improved on every photo condition
| Photos | Label score base → improved | 3D score base → improved | Verdict |
|---|---|---|---|
| Clean (std) | 0.41 → **0.48** | **0.59** → 0.54 | mixed |
| **Dark** | 0.38 → **0.49** | 0.29 → **0.49** | ✅ big win |
| **Low resolution** | 0.44 → **0.54** | 0.18 → **0.25** | ✅ win |
| **Noise** | 0.46 ≈ 0.45 | 0.26 → **0.38** | ✅ better 3D |
| JPEG | **0.41** → 0.38 | 0.21 → **0.27** | mixed |
| Occlusion | **0.48** → 0.46 | 0.26 → **0.30** | mixed |
| Few views (6) | 0.31 → **0.34** | **0.31** → 0.23 | mixed |
| **Blur** | **0.46** → 0.31 | **0.56** → 0.29 | ❌ worse |
| **Average** | 0.42 → 0.43 | 0.33 → 0.34 | small gain |

*(Values read from the result plots; the exact values are in `G23_outputs/results/table_main.md`.)*

### 8.3 Construction stages (baseline, clean photos, before tuning)
| Stage | True % built | Detected % built |
|---|---|---|
| 1 structure | 15 | 31 |
| 2 walls | 54 | 77 |
| 3 frame | 77 | 77 |
| 4 complete | 100 | 85 |

Average error 13.5 percentage points. Built elements are found well (F1 0.80), missing ones moderately (0.49), and
"deviated" is hardest (0.33, with only 3 test elements).

### 8.4 Drone photos (visual only)
Both methods rebuilt a real building from 24 drone photos: baseline 4.9 M points (47 s), improved 3.3 M points (52 s,
cleaner after filtering). There is no BIM for this site, so this is just a picture comparison.

---

## 9. What it all means

**What worked**
- We showed that the **published pipeline fails on a real BIM scene** (silently, 48° off) and we **fixed it**:
  label score ×2.6, 3D score from ~0 to 0.59.
- The improved method **helps a lot under bad lighting**, the most common real-site problem, and also with noise and
  low resolution.
- The testing is **fair and complete**: separate tuning and test elements, an oracle, ablations, all conditions
  reported, including the bad ones.

**What did not work / limitations**
- On average the improved method is only slightly better than the fixed baseline (+0.01).
- **Blurry photos get worse**, probably because the enhancement step creates artefacts on blurred images.
  Possible fix: detect blur and skip enhancement.
- The placement success comes from the **classical** method; our contribution is the *check*, not a better RAP.
- One room only, simulated construction, few "deviated" test elements, so results are noisy and generalisation is
  unproven.
- Even the best-case oracle is at 0.81, so **camera position and scale estimation** remain the main bottleneck.

**One-sentence summary:**
*We reproduced a 2026 photo-to-3D pipeline for construction monitoring, found that it silently fails to line up with
the building plan, fixed that with an automatic check, and added improvements that clearly help on dark, noisy and
low-resolution photos, though not on blurry ones.*

---

## 10. Where things are

| You want… | Look here |
|---|---|
| Full technical guide (setup, running, troubleshooting) | `README.md` |
| Progress vs the course requirements | `PROJECT_PROGRESS_AND_FINDINGS.md` |
| Run everything | `notebooks/MAIN_run_full_pipeline_colab.ipynb` (Colab, T4 GPU) |
| Run only the demo | `notebooks/DEMO_app_colab.ipynb` (CPU is fine) → open the `gradio.live` link → Compare tab → `dark_severe` |
| Final tables and plots | Google Drive → `G23_outputs/results/` |
| Results of the papers as published (failure evidence) | Google Drive → `G23_outputs/results_rap_only/` |
| Per-element answers of one run | `G23_outputs/runs/<method>/<condition>/status/element_status.csv` |
| Which placement won and how good it was | `G23_outputs/runs/<method>/<condition>/reg/reg_report.json` |
| Settings (paths, thresholds) | `config.py` |

### Glossary
| Word | Meaning |
|---|---|
| **BIM / IFC** | the building's digital 3D plan / its file format |
| **Point cloud** | a 3D shape made of millions of dots |
| **Registration** | moving and rotating one 3D shape to sit on another |
| **ICP** | a classic way to fine-tune registration: match nearest points, nudge, repeat |
| **Metric scale** | sizes in real metres (not just the right shape) |
| **Stress test / split** | a set of deliberately damaged photos |
| **Ablation** | turning off one part of a method to see what it contributes |
| **Oracle** | a cheat run with perfect information, which shows the best possible score |
| **macro-F1** | the label score: how well every class (built / missing / deviated) is recognised |
| **F@10 cm** | the 3D score: share of points within 10 cm of the truth |
