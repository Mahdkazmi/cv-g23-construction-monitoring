# improved/ — owner: Person C
Our fix for the measured baseline failures (see `eval/results/03_rap_std/FINDINGS.md`): RAP cannot register the AMB3R
cloud to the BIM (0/6, also with the GT scale) and AMB3R's metric scale is 13 % off (up to 62 % under stress).

| Script | What it does |
|---|---|
| `register_bim.py` | Scale-aware cloud → BIM registration that replaces RAP. (1) up direction from camera up-vectors + horizontal-surface normals; (2) **scale from room height**: floor/ceiling peaks in the cloud vs slab top / lowest ceiling in the BIM; (3) yaw + x/y by 2D floor-plan matching (FFT correlation, every 1°); (4) trimmed sim3 ICP from the top-6 hypotheses with a ±40 cm start grid, **only against BIM surfaces visible from inside the room** (otherwise ICP locks onto the back face of walls, a wall-thickness offset); (5) ±15 cm multi-start around the winner; best inlier fraction at 5 cm wins. CPU only, ~20-30 s. Same output files as `baseline/rap_register.py`. Ablation flags: `--no_height_scale`, `--icp_rigid`, `--no_room_faces`, `--local_shift 0 --coarse_shift 0`, `--top_k 1`, `--no_icp`. |

Stand-in test (laser scan made into fake reconstructions, `eval/standin_reg_test.py`): 5/5 standard cases within 1 cm
and 0.3 % scale; 5/6 hard cases (25 % of the room cut away, scale ×0.38-1.25, 10 % outliers). Details:
`eval/results/standin_registration/`. Limits: needs a visible floor and ceiling (indoor) and roughly upright cameras.
