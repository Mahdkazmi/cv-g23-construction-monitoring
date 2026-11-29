# data_prep/ — owner: Person B
Panorama → perspective views, BIM (IFC) → point cloud, simulated progress (hidden elements), stress-test splits (blur, low light, noise, fewer views, occlusion).

Run with the local CPU environment: `python -m venv .venv` then `.venv/Scripts/python -m pip install -r requirements-local.txt`.

| Script | What it does | Output |
|---|---|---|
| `subsample_scan.py` | Every k-th point of the 32.4 M-point LivingBIM scan | `data/derived/scan_sub100.npz` (324k pts, xyz + rgb) |
| `fit_pano_orientation.py` | Finds each panorama's orientation by matching panorama colours to scan colours; confirms the pose-file quaternion is (w, x, y, z) (agreement < 0.1°) | `data/derived/pano_poses.json` |
| `pano_to_views.py` | Cuts each panorama into pinhole views (default 8 horizontal + 4 tilted up 35°, 90° HFOV, 1024×768) with exact ground-truth camera-to-world poses in the scan frame | `data/derived/views_std/` (36 jpg, `poses_c2w.npy`, `intrinsics.npy`, `views.json`) |
| `ifc_to_points.py` | Samples the IFC into a labelled point cloud (2 cm spacing, element index per point) and stores the triangles | `data/derived/bim_points.npz/.json` (109 elements, 1.14 M pts) |
| `align_bim_to_scan.py` | Ground-truth scan→BIM transform: floor match (slab **top**), 180-heading search + ICP, wall-only heading refit, then ray-cast visibility from the scanner positions and a refit on visible faces only | `T_bim_from_scan.npy`, `bim_visible_from_scanners.npy`, report + figure (copies in `data_prep/gt/`) |
| `check_views.py` | Projects the scan into every view with its GT pose; colour correlation per view + overlays + contact sheet | `views_std/_check/` |
| `make_stress_split.py` | Stress-test split: 7 hard conditions × mild/severe built from `views_std` (motion blur 15/35 px, low light ×0.20/×0.06 exposure with sensor noise, Gaussian noise σ 15/35, low resolution ÷4/÷8, JPEG quality 15/5, occlusion 20/40 % of the image, fewer views 12/6). Poses and intrinsics unchanged, so each split is scored like the standard one. Seeded: re-running gives identical files | `data/derived/stress/<condition>_<level>/` (same format as `views_std`), `stress_manifest.json`, `_preview.jpg` |

Commands (from the repo root):
```
.venv/Scripts/python data_prep/subsample_scan.py data/L3_C102/L3_C102.pts data/derived/scan_sub100.npz --every 100
.venv/Scripts/python data_prep/fit_pano_orientation.py data/L3_C102/L3_C102_pano data/derived/scan_sub100.npz data/derived/pano_poses.json
.venv/Scripts/python data_prep/pano_to_views.py data/L3_C102/L3_C102_pano data/derived/views_std
.venv/Scripts/python data_prep/check_views.py data/derived/views_std data/derived/scan_sub100.npz
.venv/Scripts/python data_prep/make_stress_split.py data/derived/views_std data/derived/stress
.venv/Scripts/python data_prep/ifc_to_points.py data/L3_C102/L3_HW_C102.ifc data/derived/bim_points --spacing 0.02
.venv/Scripts/python data_prep/align_bim_to_scan.py data/derived/scan_sub100.npz data/derived/bim_points.npz data/derived
```
Notebook 02 builds the same stress split on Kaggle, so it does not need to be uploaded.

BIM↔scan alignment (29 Nov): heading 180.0°, tilt 0.06°; 76 % of scan points within 2 cm of the BIM, 82 % within 5 cm
(the rest is furniture, window views, clutter). Pitfalls found and fixed: the lowest BIM layer is the slab underside;
ICP on the full clouds biased heading by 2.25°; both faces of a 12 cm wall are sampled, so the fit locked onto the hidden
face until ray-cast visibility was used. Residual: the NW column is ~10 cm off, likely a real as-built deviation.

Views result (29 Nov): 36 views, colour correlation with the scan mean 0.72 (min 0.32 on plain white walls).
