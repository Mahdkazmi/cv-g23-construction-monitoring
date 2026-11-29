# CLAUDE.md — CV Project, Group G-23 (Fall 2026)

Project context for Claude. Update this file whenever a decision is made or a step is completed.
Last updated: 2026-11-29

## Working style
- Guide one step at a time; wait for Mahd to finish before giving the next step.
- Be direct, concise, plain language. Critique ideas with pros/cons and recommend the best option.
- This is the **Computer Vision** course (CS4059), not Computer Networks.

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
| **LivingBIM** (Zenodo 10.5281/zenodo.8084421, CC BY 4.0): as-designed BIM + as-built laser point clouds + 360° panoramas of an academic building | Main quantitative dataset | `L3_C102.zip` (859 MB) downloaded; size matches Zenodo. Not yet extracted or inspected. Other zips: L1_C106 (1.5 GB), L1_CR102 (1.5 GB) |
| **Pix4D construction dataset** (`example_soda_bim.zip`): 197 real eBee drone images of a Swiss construction site, ~8.6 MB each, ~1.7 GB total; no BIM, no ground truth | Real-UAV qualitative demo | First download was truncated (190 MB, only 22 images, broken zip). Re-downloading. |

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

## Open items / next steps
- [ ] Pix4D re-download (target ≈1.7 GB, valid zip)
- [ ] Extract `L3_C102.zip`, check it opens without errors; inspect BIM format, point clouds, panorama count
- [ ] Find out GPU / VRAM (or Colab/Kaggle), which decides model sizes
- [ ] Environment setup for AMB3R, RAP, DA3
- [ ] First push of starter files to GitHub; add the two teammates as collaborators

## Decision log
- 2026-11-29: Scoped project to reconstruction → BIM registration → per-element deviation.
- 2026-11-29: Papers fixed: AMB3R (CVPR'26), RAP (ECCV'26), DA3 (ICLR'26).
- 2026-11-29: Dataset switched from ConSLAM (download broken) to LivingBIM + Pix4D.
- 2026-11-29: Created private GitHub repo; starter structure (README, .gitignore, folder READMEs) written.
