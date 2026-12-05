# CV project latest: Construction Progress Monitoring (images → 3D → BIM)
Computer Vision (CS4059), Fall 2026, Group G-23, FAST-NUCES Islamabad

Photos of a building → 3D point cloud in metres → placed on the BIM (the plan) → every wall, column, beam…
gets a status: **built / deviated / missing / not visible** + its deviation in cm.
A baseline made from three 2026 papers is stress-tested, its failures are measured, and an improved pipeline
fixes them.

Everything runs on **Google Colab (T4 GPU)**. Data comes from **your Kaggle dataset**. No training is needed:
all models use the authors' pretrained weights.

---

## 1. Quick start (what to click, in order)

| # | Do this | Where | Time |
|---|---|---|---|
| 1 | Add **2 files** to your Kaggle dataset `g23-views-std` (see §3) | kaggle.com | 5 min |
| 2 | Upload this whole folder **`CV project latest`** to Google Drive → `My Drive/` | drive.google.com | 2 min |
| 3 | Make a Kaggle API key and add it as **2 Colab secrets** (see §4) | kaggle.com + Colab | 3 min |
| 4 | Open **`notebooks/MAIN_run_full_pipeline_colab.ipynb`** in Colab, set the **T4 GPU** | Colab | – |
| 5 | In cell **A1**, write your Kaggle dataset name in `KAGGLE_DATASET` | Colab | – |
| 6 | Run sections **A → H** from top to bottom | Colab | ~2–3 h total |
| 7 | Copy the tables from `G23_outputs/results/` into the report | Drive | – |
| 8 | On presentation day: open **`notebooks/DEMO_app_colab.ipynb`** → Run all → open the link | Colab | 1 min |

If Colab disconnects: open the notebook again, **run section A**, then run the cell you were at.
Finished work is saved on Drive and **skipped automatically**.

---

## 2. What the project does (in simple words)

```
 36 photos of the classroom ──► AMB3R ──► 3D points (metres) ──┐
                                (CVPR'26)                       ├──► RAP ──► 3D points sitting on the BIM ──► compare
 BIM file (.ifc) ──► points on every element ───────────────────┘   (ECCV'26)                                 │
                                                                                                             ▼
                                                     Wall_3 ✅ built · Column_2 ❌ missing · Beam_14 ⚠️ 6 cm off
```

| Paper (2026) | Venue | Job in our pipeline |
|---|---|---|
| **AMB3R**: Accurate Feed-forward Metric-scale 3D Reconstruction with Backend | CVPR 2026 | photos → 3D point cloud in metres + camera poses (**base paper / baseline**) |
| **RAP**: Register Any Point, 3D registration by flow matching | ECCV 2026 | places the 3D cloud on the BIM |
| **Depth Anything 3 (DA3)** | ICLR 2026 | second depth "opinion" used inside our improvement |

### What is baseline and what is improved
| | Baseline (the papers, reproduced) | Improved (our fix) |
|---|---|---|
| Images | raw | **adaptive enhancement** (fixes dark / noisy / JPEG-blocky images, leaves clean ones untouched) |
| 3D | AMB3R | AMB3R + **DA3 fusion** where AMB3R's confidence is low |
| Cleaning | – | **confidence filter + outlier removal** |
| Scale | AMB3R's own metric scale | **BIM-guided scale**: room height from the BIM, then similarity ICP on large structural elements only |
| Registration | RAP + rigid ICP | RAP + similarity ICP + crop to the BIM box (removes the view through the windows) |

**Why these fixes:** the measured baseline failures. On the standard split AMB3R's metric scale was **13.3 % too
large** (sim3 scale 0.882), and RAP is rigid, so the whole cloud misses the BIM by up to ~1 m. Plain white walls,
windows and the stress conditions (dark, blur, noise, occlusion, few views) give low-confidence, wrong depth.

**Ablations** (each switches off one part): `abl_no_enhance`, `abl_no_fusion`, `abl_no_filter`, `abl_no_bimscale`.
**Oracle** = AMB3R aligned with the *true* camera poses (an upper bound, not a method).

---

## 3. Data on Kaggle (what must be in your dataset)

Your private Kaggle dataset (`<your-username>/g23-views-std`) must contain:

| File | Already there? | What |
|---|---|---|
| 36 × `NNN_Setup…_yaw…_pitch….jpg` | ✅ yes | standard views cut from the 3 LivingBIM panoramas |
| `poses_c2w.npy`, `intrinsics.npy`, `views.json` | ✅ yes | exact camera poses / lens of each view (ground truth) |
| `scan_sub100.npz` | ⚠️ add if missing | laser scan subsample (324k points), made by `step0_data_prep/s0a_subsample_scan.py` |
| `L3_HW_C102.ifc` | ⚠️ **add** (0.3 MB, from `data/L3_C102/`) | the BIM. If missing, the notebook downloads it from Zenodo (859 MB, slower) |
| `manual_T_scan_from_bim.txt` | optional | only if the automatic BIM ↔ scan alignment is wrong (see §6, step 2) |

How to add files: kaggle.com → Your Work → Datasets → `g23-views-std` → **New Version** → upload → Create.

**Pix4D drone images** are downloaded by the notebook from Pix4D directly (1.7 GB). Optionally upload them as a
second Kaggle dataset and put its name in `config.py` → `KAGGLE_PIX4D_DATASET`.

---

## 4. One-time setup on Colab

1. **Kaggle API key:** kaggle.com → your picture → Settings → API → **Create New Token** (downloads `kaggle.json`).
2. **Colab secrets:** in the notebook click 🔑 (left bar) → add
   - `KAGGLE_USERNAME` = the `username` from `kaggle.json`
   - `KAGGLE_KEY` = the `key` from `kaggle.json`

   and switch **Notebook access** on for both.
3. **GPU:** Runtime → Change runtime type → **T4 GPU**.
4. **Drive:** the notebook asks for Google Drive permission (cell A1). Results go to `My Drive/G23_outputs/`,
   and model weights are cached in `My Drive/G23_weights/` (a few GB, so next sessions start faster).
   **Keep ~10 GB free on Drive**: each AMB3R run stores its full point maps (~0.3 GB per split and image variant).

Nothing is installed on your laptop. Colab installs everything in cell A2 (≈10 min per session).

---

## 5. Folder layout (file names follow the pipeline order)

```
CV project latest/
├── README.md                    ← this file
├── config.py                    ← ALL paths, dataset names, thresholds (edit here)
├── pipeline.py                  ← runs the steps in order; the notebook only calls this
├── notebooks/
│   ├── MAIN_run_full_pipeline_colab.ipynb   ← RUN THIS (sections A–H)
│   ├── DEMO_app_colab.ipynb                 ← presentation day: demo app only (no GPU)
│   └── OPTIONAL_00_smoke_test_colab.ipynb   ← checks the 3 models run on this GPU
├── setup/
│   ├── colab_setup.sh           ← environment: pinned paper repos, T4 patches, Python 3.10 venv, weights
│   ├── get_data.py              ← downloads your Kaggle dataset (+ IFC from Zenodo, + Pix4D)
│   └── patches/                 ← our minimal fixes so AMB3R / RAP run on a T4 (no flash-attn, fp16)
├── common/                      ← shared helpers (PLY files, geometry/ICP, status rules, simulation)
├── step0_data_prep/             ← panoramas → 36 views (ALREADY DONE locally) + Pix4D image selection
├── step1_bim_to_points/         ← IFC → labelled points on every element
├── step2_align_bim_to_scan/     ← BIM → laser-scan frame (ground truth, once)
├── step3_reconstruction/        ← AMB3R (baseline) and DA3 inference
├── step4_registration/          ← RAP registration to the BIM (+ BIM-guided scale for improved)
├── step5_element_status/        ← built / deviated / missing / not visible per element
├── step6_stress_tests/          ← 14 hard versions of the 36 views (blur, dark, noise, …)
├── step7_simulate_progress/     ← fake construction stages with known truth + scores
├── step8_improved/              ← our fix: image enhancement, AMB3R+DA3 fusion, filtering
├── step9_evaluation/            ← metrics, tables, threshold tuning, plots
└── step10_demo/                 ← demo app (gradio) + picture renderer
```

---

## 6. The steps, one by one

The notebook runs these for you. You can also run any script alone; each one has its usage line at the top.

| Step | Script | Input → Output | GPU? |
|---|---|---|---|
| 0 | `step0_data_prep/s0a…s0d` | panoramas + scan → 36 views with exact poses (**done 29 Nov**, results on Kaggle) | no |
| 0e | `step0_data_prep/s0e_prepare_pix4d.py` | 197 drone photos → 24 evenly spaced, 1024 px | no |
| 1 | `step1_bim_to_points/s1_bim_to_points.py` | `.ifc` → `bim_points.npz` (points + element id) + `bim_elements.json` | no |
| 2 | `step2_align_bim_to_scan/s2_align_bim_to_scan.py` | BIM points + scan → `T_scan_from_bim.npy`, `align_topview.png` | no |
| 3a | `step3_reconstruction/s3a_run_amb3r.py` | images → `points.ply`, `poses_c2w.npy`, `raw.npz` (metres) | **yes** |
| 3b | `step3_reconstruction/s3b_run_da3.py` | images → depth + confidence (`raw.npz`) | **yes** |
| 4 | `step4_registration/s4_register_to_bim.py` | 3D cloud + BIM → cloud in the BIM frame (`aligned.npz`) | yes (RAP) |
| 5 | `step5_element_status/s5_element_status.py` | aligned cloud + BIM → `element_status.csv`, coloured `bim_status.ply` | no |
| 6 | `step6_stress_tests/s6a_make_stress_splits.py` | 36 views → 14 stress splits (+ `_preview.jpg`) | no |
| 7 | `step7_simulate_progress/s7_simulate_progress.py` | status under fake stages / missing / moved elements → scores | no |
| 8a | `step8_improved/s8a_enhance_images.py` | images → enhanced images + log of what was fixed | no |
| 8b | `step8_improved/s8b_fuse_and_filter.py` | AMB3R + DA3 → fused, filtered cloud (same format as step 3) | no |
| 9a | `step9_evaluation/s9a_eval_reconstruction.py` | cloud + true poses + scan → camera / cloud errors | no |
| 9b | `step9_evaluation/s9b_summarize_stress.py` | step-9a results of all splits → failure table | no |
| 9c | `step9_evaluation/s9c_collect_results.py` | all runs → final tables + plots in `results/` | no |
| 9d | `step9_evaluation/s9d_tune_thresholds.py` | one run → best status thresholds (tuning elements only) | no |
| 10 | `step10_demo/app.py` | results → demo web app | no |

**Step 2 check (important):** look at `G23_outputs/bim/step2_scan_frame/align_topview.png`. The red BIM must sit on the
grey scan walls. If not, or `align_report.json` shows a WARNING (a rectangular room can look the same turned
180°), align by hand once in **CloudCompare**: open the scan + `bim_points.ply` → *Tools → Registration → Align
(point pairs picking)*, pick 4 matching corners → *Fine registration (ICP)* → copy the 4×4 matrix into
`manual_T_scan_from_bim.txt`. Then add it to the Kaggle dataset, delete `G23_outputs/bim/step2_scan_frame/` and run A3 + B1 again.

---

## 7. Notebook sections (MAIN_run_full_pipeline_colab.ipynb)

| Section | What happens | Output on Drive (`G23_outputs/`) |
|---|---|---|
| **A** Start | copy code, install environment, download data | – |
| **B** Shared prep | steps 1, 2, reference status from the laser scan, step 6 | `bim/`, `reference_scan/` |
| **C** Baseline | steps 3→4→5→7 for `baseline` on `SPLITS_MAIN` (std + 7 severe splits) | `recon/amb3r_raw/`, `runs/baseline/` |
| **D** Tuning | thresholds chosen on even element ids, then status recomputed (CPU) | `tuned_status_thresholds.json` |
| **E** Improved | `improved` on all main splits + 4 ablations + oracle on `SPLITS_ABLATION` | `runs/improved/`, `runs/abl_*/` |
| **F** Results | all tables + plots + pictures for the slides | `results/` |
| **G** Drone | Pix4D: baseline vs improved reconstruction (no BIM exists there) | `pix4d/` |
| **H** Demo | starts the demo app with a public link | – |

To run **all 14** stress splits instead of the 7 severe ones, use `config.SPLITS_ALL` in cells C2 and E1 (about +1 h).

### Expected outputs
| File | What it shows |
|---|---|
| `results/table_main.md` | baseline vs improved on every split: status macro-F1, accuracy, missing/deviated recall, progress error, end-to-end cloud F-score, scale, registration error |
| `results/table_failure_analysis.md` | how each condition hurts the baseline (AMB3R scale, rotation error, F-score, status F1) |
| `results/table_ablation.md` | improved minus one component at a time |
| `results/plot_macro_f1.png`, `plot_fscore.png` | bar charts baseline vs improved per split |
| `runs/<method>/<split>/status/element_status.csv` | one row per BIM element: status, coverage, deviation (cm) |
| `runs/<method>/<split>/status/bim_status.ply` | BIM coloured green/yellow/red/grey (open in CloudCompare) |
| `runs/<method>/<split>/status/deviation_heatmap.ply` | 3D points coloured by distance to the BIM |
| `runs/<method>/<split>/sim/stages_progress.json` | true vs detected progress for construction stages 1–4 |
| `pix4d/pix4d_baseline_vs_improved.png` | real drone reconstruction, side by side |

Reference numbers already measured (Kaggle, 29 Nov): AMB3R on the 36 standard views took 117 s and 11.4 GB GPU memory,
rotation error median 1.08°, cloud F@10 cm 0.81 (up to scale), **metric scale 13.3 % too large**.

---

## 8. How the evaluation works (for the report and Q&A)

* **Ground truth.** The 36 views have exact poses in the laser-scan frame. The laser scan is the as-built
  truth. The BIM is moved into the scan frame once (step 2).
* **Simulated progress.** The classroom is finished, so we create states with known answers (step 7):
  4 cumulative construction stages (structure → walls → frame → complete), 25 % of elements removed (missing),
  25 % of elements moved 10 cm in the BIM (deviated). Only elements the laser scan itself shows as built and
  visible are scored.
* **No tuning on test data.** Status thresholds are tuned on **even** element ids (step 9d). All reported scores
  use the **odd** ids. Tuning uses the *baseline* run, which if anything favours the baseline.
* **End-to-end metrics** (`e2e_*`) compare the cloud **after our own registration** with the laser scan, so
  scale and registration errors count. `s9a` metrics are up to a similarity transform (reconstruction quality only).
* **RAP check.** On the LivingBIM room RAP runs but can return a wrong pose (measured: 48 deg / 7.6 m off,
  F@10cm 0.005). Step 4 therefore checks every candidate placement (RAP, and a classical yaw search + ICP)
  against the BIM (share of points within 10 cm) and keeps the best one; `reg_method_used` and
  `candidates_within_10cm` in `reg_report.json` say which one won. `--no_verify` gives "RAP alone". The tables
  made before this check are kept in `results_rap_only/` (evidence for the failure analysis). Report it.

---

## 9. Demo on presentation day
1. Open `notebooks/DEMO_app_colab.ipynb` in Colab (CPU is fine) → Run all → click the `gradio.live` link.
2. **Compare** tab: choose `dark_severe` (or `views_severe`). The baseline shows many wrong red/yellow elements, while
   the improved version is mostly green. The numbers below each show macro-F1, scale and registration error.
3. **Timeline** tab: move the slider from stage 1 to 4. Progress grows and missing elements turn green.
4. **Drone** tab: real Pix4D drone reconstruction, baseline vs improved.
5. **No-server version (most reliable):** run `!python /content/code/step10_demo/export_static_demo.py --out_root /content/drive/MyDrive/G23_outputs` once (CPU, no install). It writes `G23_outputs/G23_demo.html`; download it and double-click it. It has the same Compare / Timeline / Results views and works offline, with no link needed.
6. **Backup:** record a screen video of the demo beforehand; screenshots are in `results/` and `runs/*/status_views.png`.

Run it locally instead: download `G23_outputs` from Drive, `pip install gradio plotly numpy scipy`, then
`python step10_demo/app.py --out_root <path to G23_outputs>`.

---

## 10. Troubleshooting
| Problem | Fix |
|---|---|
| `Set KAGGLE_DATASET…` | write `owner/slug` in cell A1 |
| `401 / Unauthorized` from Kaggle | check the two Colab secrets and *Notebook access* |
| `scan_sub100.npz is not in the Kaggle dataset` | add it (New Version), run A3 again |
| AMB3R `CUDA out of memory` | the T4 has 15 GB; 36 views need ~11.4 GB. Restart runtime (frees memory), run again |
| gdown cannot download `amb3r.pt` (quota) | download it in your browser from the AMB3R README link, put it in `My Drive/G23_weights/amb3r.pt` |
| A run printed `FAILED` | the message shows the last lines; the full log is `runs/<method>/<split>/log.txt` |
| BIM picture misaligned | §6, step 2 check (manual CloudCompare alignment) |
| Want to redo one step | delete that step's folder on Drive (e.g. `runs/improved/std/reg/`), run the cell again |

---

## 11. Data, licences, ethics (for the 2 Dec data document)
* **LivingBIM** (Zenodo 10.5281/zenodo.8084421), **CC BY 4.0**: BIM, laser scan, 3 panoramas of one classroom
  (6 × 8 × 5.7 m). We derived 36 pinhole views (1024×768, 90° FOV) and a 1 % scan subsample.
* **Stress-test split:** 7 conditions × mild/severe (blur 15/35 px, dark ×0.20/×0.06 + sensor noise, noise σ 15/35,
  low-res ÷4/÷8, JPEG q15/q5, occlusion 20/40 %, views 12/6), seeded (seed 23), same ground truth.
* **Pix4D example dataset**: "Courtesy of Pix4D". The originals carry GPS in EXIF, and our resized copies drop EXIF.
  Qualitative demo only (no BIM, no ground truth).
* **Models:** AMB3R, RAP (code + weights from the authors), DA3-LARGE-1.1 (CC BY-NC, fine for coursework).
* **Limitation to state:** no public dataset pairs UAV images of a site under construction with its BIM. We use
  ground-level views of a finished room and simulate construction states. Drone images are shown qualitatively.

## 12. Third-party code (pinned commits; patches in `setup/patches/`)
| Repo | Commit | Our change |
|---|---|---|
| HengyiWang/amb3r | `92c4081` | flash-attn → PyTorch SDPA shim in the PTv3 backend; fp16 on pre-Ampere GPUs; smaller interpolation chunks |
| PRBonn/RAP | `876d48d` | flash-attn → per-segment SDPA fallback; preview renderer off; checkpoint `rap_model_12.ckpt` |
| ByteDance-Seed/Depth-Anything-3 | `3d835ec` | none |

The patches change *how* the attention runs on the GPU, not *what* is computed (max error vs exact attention ≈ 1e-3).
