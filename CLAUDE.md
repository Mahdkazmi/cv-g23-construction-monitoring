# CLAUDE.md — CV Project, Group G-23 (Fall 2026)

Project context for Claude. Update this file whenever a decision is made or a step is completed.
Last updated: 2026-11-30

## Working style
- Guide one step at a time; wait for Mahd to finish before giving the next step.
- Be direct, concise, plain language. Critique ideas with pros/cons and recommend the best option.
- This is the **Computer Vision** course (CS4059), not Computer Networks.
- Claude commits and pushes each finished step itself, **directly to `main`** (Mahd's decision, 29 Nov). The
  branch + review workflow is for the teammates.

## Topic (assigned)
UAV drone imagery + 3D reconstruction to track construction progress: compare the reconstructed
as-built structure against the CAD/BIM model, detect structural deviations, track material usage
and project timelines.

**Scoped core (agreed):** images → metric 3D point cloud → register to BIM → per-element status
(built / missing / deviated) + deviation in metres. Material usage and timelines are only derived
from element status (stretch goal).

## Deadlines (hard)
| Date | Deliverable |
|---|---|
| 2 Dec 2026 | Code (.zip or GitHub), models, dataset (incl. stress-test split) |
| 3 Dec 2026 | Report (.pdf) |
| 4 Dec 2026 | Slides (.pptx), 10–15 min presentation, live demo |
Late submissions are penalised; submission closes 3 days after the due date. Upload via GCR.

## What gets marks (from guidelines PDF)
1. Reproduce the selected papers' method as a baseline + end-to-end pipeline
   (data → preprocessing → inference → evaluation → demo).
2. Systematically find where the baseline fails (lighting, occlusion, noise, low resolution,
   domain shift, etc.), with numbers and visual examples.
3. Design + implement a fix for those failures.
4. Prove the improvement: baseline vs improved on standard AND hard cases, with ablations.
5. Live demo showing a previously failing case now working.
6. Clean, modular code that separates **baseline/** from **improved/**; README with install,
   how to run both, expected outputs.
7. Dataset submission (2 Dec) = files or download link, **including the stress-test split**, plus a short
   data document: sources, size + format, preprocessing steps, curated hard conditions (and any
   augmentation), ethics/legal (licences; Pix4D images carry GPS).
8. Code submission also needs: reproducible eval scripts comparing baseline vs improved on standard
   AND failure-case sets, config files, links to pretrained weights.
9. Grading also covers defending design choices in Q&A (every member must understand the pipeline).
Report sections: Abstract, Intro, Lit Review, Baseline Method, Dataset, Failure Analysis,
Proposed Solution, Implementation, Experiments + Ablations, Discussion/Trade-offs, Conclusion, References.

## Paper rules
3 articles, published 2026, from: CVPR, ICCV, ECCV, WACV, BMVC, NeurIPS, ICML, ICLR, TPAMI, IJCV,
TIP, PR, CVIU, MedIA, TMI, TIFS. All venues were searched on 2026-11-29; no allowed-venue paper does
UAV→BIM end to end, so the pipeline is built from three general CV papers.

## Selected papers (decided)
| Role | Paper | Venue | Code |
|---|---|---|---|
| Baseline reconstruction (metric scale, VO/SfM on sequences) | AMB3R: Accurate Feed-forward Metric-scale 3D Reconstruction with Backend | CVPR 2026 (Highlight) | github.com/HengyiWang/amb3r |
| Registration of reconstruction to BIM | Register Any Point (RAP): Scaling 3D Point Cloud Registration by Flow Matching | ECCV 2026 | github.com/PRBonn/RAP |
| Plug-in front-end / improvement + comparison | Depth Anything 3 (DA3) | ICLR 2026 (oral) | depth-anything-3.github.io |

Dropped: π³ (ICLR 2026), which overlapped with DA3. Rejected for no venue or no code: PTNet/UCCD,
UAV-SCC, VGGT-CD, UAVFF3D. WACV 2026 SAC-Net (construction deblurring) has no public code; it can be
cited in the literature review only.

## Datasets
Location: `data/` in this folder.
| Dataset | Use | Status |
|---|---|---|
| **LivingBIM** (Zenodo 10.5281/zenodo.8084421, CC BY 4.0): as-designed BIM + as-built laser point clouds + 360° panoramas of an academic building | Main quantitative dataset | `L3_C102.zip` extracted to `data/L3_C102/` (4.6 GB), no errors. Other zips not downloaded: L1_C106 (1.5 GB), L1_CR102 (1.5 GB) |
| **Pix4D construction dataset** (`example_soda_bim.zip`): real senseFly eBee images of a Swiss construction site; no BIM, no ground truth | Real-UAV qualitative demo | Re-downloaded (1.70 GB, valid). Extracted to `data/example_soda_bim/`: **197 JPGs, all 5472×3648**, GPS in EXIF, plus a Pix4D `.p4d` project file |

**LivingBIM L3_C102 contents (inspected 2026-11-29):** one classroom, about 6 × 8 × 5.7 m.
- BIM: `L3_HW_C102.ifc`, **IFC2X3**, 0.3 MB, units metres (Revit export, imperial type names). About 110
  elements: 9 walls, 3 columns, 1 slab, 5 ceilings, 69 beams, 10 members, 9 proxies, 1 door, 1 curtain wall, 2 plates.
- As-built scan: `L3_C102.pts`, 32.4 M points, ASCII `x y z intensity r g b`, 1.17 GB.
- `L3_C102_Slices/`: the scan split into 4 parts (S1–S4); each part is segmented into labelled
  elements (`wall_N`, `ceiling_N`, `floor_N`, `window_N`, `door_N`, plus chairs, tables, vents and unknown
  clutter), ASCII `x,y,z,r,g,b,intensity`. Labels do **not** link to IFC GUIDs.
- Panoramas: **only 3** (`Setup119–121`), 8192×4096 equirectangular, each with a `.txt` pose
  (position + quaternion) in the scan frame. The 3 setups are about 2 m apart.
- Frames: panoramas and scan share one local frame. The **BIM is in a different frame** (project
  coordinates, storey elevation 50 m), and no transform is provided.

Rejected datasets: ConSLAM (download server stalls at 0%), synthetic Blender renders (too much work),
UAVID3D (no ground truth), UrbanScene3D (huge and hard to download).

Plan for LivingBIM:
- Cut panoramas into perspective views (py360convert).
- Simulate construction progress by hiding BIM elements ("not yet built") → known ground truth for
  element status.
- Measure deviation against the laser-scanned as-built cloud.
- Limitation to state in the report: no public dataset pairs UAV images with BIM; LivingBIM images
  are ground-level panoramas.

## Planned pipeline (draft)
1. Preprocess: panorama → perspective crops; frame selection.
2. Baseline: AMB3R → metric point cloud.
3. Sample the BIM (IFC) into a point cloud; RAP registration (reconstruction ↔ BIM).
4. Cloud-to-BIM distances → per-element status + deviation map.
5. Stress tests: low light, blur, noise, fewer views, low texture, occlusion.
6. Improvement (to finalise after failure analysis): e.g. DA3 front-end, confidence filtering,
   scale correction before registration.
7. Evaluate baseline vs improved on standard + stress splits; ablations.

## Team & repo
- Repo: https://github.com/Mahdkazmi/cv-g23-construction-monitoring (private). The repo root is this
  Project folder. Teammates are not added yet; Claude is not a collaborator.
- Workflow: own branch per person/task → PR to `main` → one teammate reviews. Data never goes into Git
  (see `data/README.md`). GPU work runs in Kaggle/Colab notebooks that clone the repo.
- Roles: A (Mahd) = `baseline/`; B = `data_prep/`; C = `improved/` + `eval/`; all = report + slides + demo.
- Interfaces: point clouds `.ply` in metres; poses as 4×4 `.npy`.

## Compute
- Local: GTX 1660 Super, 6 GB VRAM (Turing; no bf16, weak fp16). Suitable for preprocessing, RAP,
  DA3-Small/Base and evaluation. AMB3R and DA3-Large/Giant run on Kaggle (T4/P100 16 GB) or Colab.
- No training: all three papers run with released pretrained weights (inference only).

## Environment findings (repos read 2026-11-29)
| Repo | Official env | Problem on T4 / 1660 (Turing, sm_75) | Our fix |
|---|---|---|---|
| AMB3R | Py3.9, torch 2.5.0 cu118, torch-scatter, spconv, pytorch3d (built from source), xformers; checkpoint `checkpoints/amb3r.pt` on Google Drive | Inference hard-codes **bf16** autocast (slow/unsupported on Turing). flash-attn is in the install list but **never imported** → skip it. pytorch3d is only used for `knn_points/knn_gather` in `backend.py`. `demo.py` caps at 4 images; use `sfm/run.py` or `slam/run.py` for real sequences | Switch autocast to fp16 on GPUs older than Ampere; skip flash-attn |
| RAP | Py3.10, torch 2.5.1 cu124, PyG wheels, pytorch3d + flash-attn Linux wheels; weights from ipb.uni-bonn.de (`rap_model.ckpt`, `mini_spinnet_t.pth`) | **Hard-imports flash-attn 2** (`flow_model/layer.py`, varlen attention), and flash-attn 2 needs Ampere or newer. Linux only. Input: folder of `.ply`. Rigid only; scale differences are listed as future work | ~25-line patch: replace varlen flash-attn with per-segment `torch.nn.functional.scaled_dot_product_attention`. Fix the scale **before** RAP (AMB3R is metric) |
| DA3 | `pip install -e .`, torch>=2, xformers; picks bf16/fp16 automatically | None; runs on T4. Small/Base (Apache 2.0) may fit locally; Large/Giant/Nested are CC BY-NC (fine for coursework) | Use `-1.1` models; DA3NESTED-GIANT-LARGE outputs metric depth |

Decision: all model inference on **Kaggle T4 (Linux, 16 GB)**. Locally (Windows, 1660): preprocessing,
evaluation, plots. Fallbacks if the patches fail: (1) the university GPU lab (available from the morning of
30 Nov 2026; check its GPU model); (2) Colab Pro (L4/A100), with no patches needed.
Patches to third-party code are kept in `third_party_patches/` and recorded in the report as reproduction details.

## Open items / next steps
- [x] Pix4D re-download (1.70 GB, valid zip, 197 images)
- [x] Extract and inspect L3_C102 (see Datasets)
- [x] GPU known: 1660 Super 6 GB plus Kaggle/Colab
- [x] Decided: go ahead with the 3 panoramas of L3_C102
- [x] Mahd: Kaggle phone-verified; `GITHUB_TOKEN` (fine-grained, read-only) stored as a Kaggle secret
- [x] Written (branch `env-setup`): `notebooks/00_kaggle_setup_smoketest.ipynb`, `baseline/amb3r_infer.py`,
      `improved/da3_infer.py`, `third_party_patches/patch_rap.py` (patch tested locally; scripts not yet run on a GPU)
- Run 1 of notebook 00 (29 Nov) failed: (a) cloning our repo failed, so our scripts were missing (cell 2 did not
  stop on error; fixed); (b) RAP weights are `rap_model_12.ckpt`, not `rap_model.ckpt` (fixed); (c) RAP renders with
  mitsuba by default (patched to `none`).
- Run 2 (29 Nov): **DA3 OK** (DA3-LARGE-1.1, 2 imgs, 2.0 s, 2.8 GB peak). **RAP OK** with our patch (demo
  indoor_scan_arena, 20 s, transforms written). AMB3R failed: PTv3 backend asserts flash-attn → added
  `third_party_patches/patch_amb3r.py` (SDPA shim) + `test_attention_shims.py`.
- [x] Run 3 (29 Nov): **all three models run on Kaggle T4.** Shim max error vs exact fp32 attention:
  4.7e-4 (equal segments) and 8.1e-4 (unequal), i.e. fp16 rounding level. AMB3R: 2 imgs at 518×392, fp16, 5.9 s,
  **5.7 GB peak** (watch memory with ~30 images). DA3-LARGE-1.1: 1.3 s, 2.8 GB. RAP demo: 18 s.
  The university GPU lab is not needed (backup only).
- [x] 29 Nov: `env-setup` merged into `main` (fast-forward, no PR: `gh` CLI not installed). Notebook 00 now uses `main`.
- [x] Local CPU env: `.venv/` + `requirements-local.txt` (numpy, opencv, scipy, open3d 0.18, matplotlib, ifcopenshell 0.8.4).
- [x] Panorama → views (branch `data-prep-views`): 36 views in `data/derived/views_std/` (3 setups × [8 horizontal + 4 up
  at 35°], 90° HFOV, 1024×768) with exact GT poses. Quaternion convention verified by colour fit: (w,x,y,z),
  R_world_from_pano, agreement < 0.1°. GT-pose check: scan↔view colour corr mean 0.72; side-by-side scan renders align.
- Observations useful for failure analysis: many views are plain white walls (low texture); windows show the
  outside (not in the scan or BIM); the scan has blank floor discs under each scanner setup.
- [x] Mahd: Kaggle private dataset `g23-views-std` (36 views + poses/intrinsics/views.json)
- [x] Branch `baseline-amb3r`: `eval/recon_eval.py` (validated on synthetic data), `notebooks/kaggle_setup.sh`
  (shared setup), `notebooks/01_amb3r_baseline_std.ipynb`
- [ ] Mahd: add `scan_sub100.npz` to dataset `g23-views-std` (New Version), run notebook 01, send summary
- Run 1 of notebook 01: OOM (T4 14.6 GB) in the backend voxel→point interpolation (AMB3R chunk 50000 → 3 GB per
  chunk; frontend alone held 11.4 GB for 36 views). Fix: `--interp_chunk 8000` + expandable_segments (same result).
- Run 2 of notebook 01 (29 Nov, 36 views, 117 s, 11.35 GB): geometry good. After sim3 alignment: rotation err
  median 1.08° (max 4.2°), centre err median 7.6 cm (max 30 cm), same-centre spread 6.5-10.6 cm; cloud
  F@5cm 0.50, F@10cm 0.81, accuracy median 6.2 cm, completeness median 3.1 cm; 3.2 % of points outside the room
  (windows). Scale 3.67: our script saved VGGT-normalised `world_points`, not metric. AMB3R's metric scale is a
  scene factor k = depth_metric/depth (frontend.py). Fixed: points and camera translations × k. Re-run needed for
  the metric (se3) numbers.
- Run 3 of notebook 01 (metric applied, k = 4.160): **baseline standard-split result.** AMB3R's metric scale is
  **13.3 % too large** (sim3 scale 0.882). Without scale correction (se3): centre err RMSE 24.4 cm (vs 10.9 cm with
  sim3). Rotations and up-to-scale cloud unchanged (F@5cm 0.50, F@10cm 0.81). **First key failure: metric scale
  error.** It matters for BIM because RAP registration is rigid (no scale): 13 % on an 8 m wall is ~1 m.
- [x] eval: `cloud_all_se3` (cloud metrics with scale fixed to 1) added to `recon_eval.py`; "F@10cm metric" column added
  to `summarize_stress.py`. Synthetic check: 0.8× scaled copy → F@10cm 1.0 (sim3) vs 0.08 (metric).
- [x] Branch `abdullah-ilyas-stress-split` (Abdullah Ilyas): `data_prep/make_stress_split.py` (14 splits = 7 conditions ×
  mild/severe: blur 15/35 px, dark ×0.20/×0.06 exposure + sensor noise, noise σ 15/35, lowres ÷4/÷8, JPEG q 15/5,
  occlusion 20/40 %, views 12/6; seed 23; poses/intrinsics unchanged), `eval/summarize_stress.py` (failure table),
  `notebooks/02_amb3r_stress.ipynb` (builds the split on Kaggle, runs AMB3R + recon_eval per split, resumable).
  Tested locally on synthetic views (counts, determinism, table incl. failed splits); not yet run on Kaggle.
- 29 Nov 19:45: Abdullah merged PR #2 into `main` himself (no review). Claude checked it afterwards: additions only
  (7 files, +440/-0), stress split verified on the real views (poses = GT, reproducible). Notebook 02 now uses `main`.
- [x] Notebook 02 run (29 Nov, all 15 splits OK). Metrics in `eval/results/02_amb3r_stress/` (tracked; `.gitignore`
  exception for small json/csv/md), notes in its `FINDINGS.md`. Both zips copied to `data/derived/kaggle_runs/`
  (`g23_stress_split.zip`, 81 MB = stress split for the 2 Dec dataset submission). **Key failures:** (1) metric scale
  wrong everywhere and worse under degradation (sim3 scale 0.88 std → 0.38 lowres_severe; F@10cm metric ≤ 0.32 on
  all splits); (2) few views (12: F 0.46; 6: collapse); (3) lowres_severe F 0.08; (4) occlusion_severe F 0.39.
  Pose outliers always start at low-texture wall views 4/16/28 (`yaw180`). Mild blur/JPEG/lowres slightly improve F.
  Top-50 % confidence filtering does not fix anything (±0.05-0.09).
- Not in the stress split (on purpose): low texture and windows are already in the standard views (white walls,
  outside view); domain shift = the real-UAV Pix4D images (qualitative).
- 29 Nov: `data-prep-views` and `baseline-amb3r` merged into `main`; notebook 01 now uses `main`.
- Env design: one uv venv, Py3.10 + torch 2.5.1 cu124 + prebuilt wheels (pytorch3d 0.7.8, torch-scatter,
  spconv-cu124). Third-party repos pinned: amb3r@92c4081, RAP@876d48d, DA3@3d835ec.
- [x] BIM → labelled point cloud (`data_prep/ifc_to_points.py`) and **automatic** GT scan→BIM alignment
  (`data_prep/align_bim_to_scan.py`, replaces the manual CloudCompare plan). Result: yaw 180.0°, 76 % of scan points
  within 2 cm of the BIM. Transform in `data_prep/gt/T_bim_from_scan_L3_C102.txt`. Ray-cast visibility from the
  scanners: 30 % of BIM points visible (`bim_visible_from_scanners.npy`). BIM is incomplete: no west or north
  (window) wall; beams sit at the ceiling. NW column ~10 cm off (likely a real deviation).
- [x] Baseline registration code (29 Nov): `baseline/rap_register.py` (BIM centroid-shifted as `0_bim.ply`, recon as
  `1_recon.ply`, RAP `-a --no_is_aligned_to_global_z`, T = inv(T0)·T1 → `T_bim_from_recon.npy`), `eval/reg_eval.py`
  (GT cameras in BIM frame; RRE/RTE vs oracle rigid fit; success RRE<5°, RTE<0.5 m; cloud→BIM distances),
  `notebooks/03_rap_registration_std.ipynb` (baseline scale vs oracle GT scale, 3 seeds). Tested locally with a fake
  RAP: exact recovery; 0.88 scale → even oracle rigid only 7 % of points within 10 cm of the BIM (82 % with scale fixed).
- [x] Element status + simulated progress (30 Nov): `baseline/element_status.py` (observability = ray casting from the
  cameras incl. image bounds; per-element 3D shift by point-to-plane LS, rcond 0.3; coverage from the element's OWN
  points; built/deviated/missing/uncertain; glass = "transparent", not judged), `configs/element_status.json`
  (tau 10 cm, dev 5 cm, cov 0.2/0.5, min 200 visible samples), `eval/progress_eval.py` (10 scenarios × 30 % hidden, points
  removed with the TRUE transform, classified in the ESTIMATED frame). `reg_eval.py` now also saves `T_oracle_rigid/
  sim3.npy` + `gt_cameras_bim.npy`. Notebook 03 cell 7 runs progress eval for RAP / oracle rigid / oracle sim3.
  **Laser-scan upper bound:** 23 judged elements, 20 built, 3 deviated (column 3: 10.7 cm, WT-1 boards 11-12 cm),
  progress F1 1.00, 0 false missing. **Synthetic 0.88 scale:** oracle sim3 F1 1.00 vs oracle rigid F1 0.46 with 11/23
  false "missing" → scale error alone breaks the output. Results in `eval/results/scan_upper_bound/`.
- [x] Notebook 03 run (30 Nov). Results in `eval/results/03_rap_std/` (+ `FINDINGS.md`). **RAP fails: 0/6 runs**
  (RRE 85-135°, RTE 3.4-7.0 m), and **also with the oracle scale** → not only a scale problem (noisy partial photo
  cloud vs clean incomplete CAD of a near-symmetric room). Progress F1: RAP 0.45 (22/23 false missing), oracle rigid
  0.53 (3/23), **oracle sim3 1.00 (0/23) = laser upper bound** → the AMB3R cloud is good enough; all loss is in
  registration + scale. The improvement = robust scale-aware cloud→BIM registration.
- [x] **Improvement written (30 Nov): `improved/register_bim.py`** (replaces RAP; CPU, ~25 s). Up from cameras + floor/
  ceiling normals → **scale = BIM room height / cloud floor-ceiling distance** → 2D floor-plan yaw search (FFT, 1°) →
  top-6 hypotheses, ±40 cm start grid, trimmed sim3 ICP **against room-facing BIM surfaces only** (ray casting from
  virtual viewpoints; with both wall faces ICP locked onto the back face = 12 cm offset) → ±15 cm multi-start → best
  inliers@5cm. Developed on stand-ins (`eval/standin_reg_test.py`, scan → fake recon), since the AMB3R cloud was not
  downloaded: standard 5/5 (RTE ≤ 1 cm, scale err ≤ 0.3 %), hard 5/6 (fail: 25 % crop + ×2.6 scale → 90° yaw).
- [x] Eval fix (30 Nov): `progress_eval.py` now also empties a hidden element's space within tau (`--r_clear`). Before,
  thin hidden elements kept a strip of neighbour points and looked "built" after mm-level registration error, so oracle
  results were optimistic. New numbers: laser upper bound F1 0.93 (was 1.00); synthetic AMB3R-scale: oracle sim3 0.93,
  **improved 0.89 (0 false missing)**, oracle rigid 0.51 (11/23). The nb03 oracle_sim3 F1 1.00 used the old eval.
- [x] `eval/run_compare.py` (one split, all methods, resumable) + `eval/summarize_compare.py` (report tables) +
  `notebooks/04_compare_baseline_improved.ipynb` (std + 14 stress splits; ablations on std).
- [ ] Mahd: run notebook 04 on Kaggle (~1.5 h), send the cell 6 tables, download both zips into
  `data/derived/kaggle_runs/04_compare/`
- [ ] Add the two teammates as GitHub collaborators

## Decision log
- 2026-11-29: Scoped project to reconstruction → BIM registration → per-element deviation.
- 2026-11-29: Papers fixed: AMB3R (CVPR'26), RAP (ECCV'26), DA3 (ICLR'26).
- 2026-11-29: Dataset switched from ConSLAM (download broken) to LivingBIM + Pix4D.
- 2026-11-29: Created private GitHub repo; starter structure (README, .gitignore, folder READMEs) written.
- 2026-11-29: Confirmed: use only the 3 panoramas; the improvement is our own designed fix (DA3 may be one part).
- 2026-11-29: Environment: Kaggle T4 for all models; patch RAP's flash-attn and AMB3R's bf16 for Turing.
- 2026-11-29: Checked the plan against the guidelines PDF. Direction is OK. Risk: the improvement must be
  our own fix aimed at the measured failures, not only "swap AMB3R for DA3"; DA3 can be one component.
- 2026-11-29: Both datasets extracted and inspected. Findings: only 3 panoramas in L3_C102; BIM is not
  pre-aligned to the scan; panoramas have ground-truth poses in the scan frame. Work moved to branch `data-inspection`.
