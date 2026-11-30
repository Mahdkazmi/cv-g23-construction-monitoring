# Stand-in test of improved/register_bim.py (CPU, 30 Nov 2026)

Fake reconstructions made from the laser scan by `eval/standin_reg_test.py`: random 3D rotation + translation, scale
error, noise, random outliers, optional crop. GT = the view cameras transformed the same way; scored by `eval/reg_eval.py`.

| set | settings | success (RRE<5°, RTE<0.5 m) | RTE | scale error |
|---|---|---|---|---|
| standard (5 cases) | scale x1.131 (AMB3R's error), noise 2 cm, 5 % outliers | **5 / 5** | 0.2-1.0 cm | 0.1-0.3 % |
| hard (6 cases) | scale x1.131 / x2.6 / x0.8, noise 3 cm, 10 % outliers, 25 % of the room cropped | **5 / 6** | 0.4-1.5 cm | 0.0-0.3 % |

Hard case 4 (x2.6 scale + 25 % crop) picks a hypothesis 90° off: the scale is right (0.385 vs 0.3846), but with a quarter
of the room missing the 2D shift for the correct yaw is far off and ICP cannot recover. Known limit.

Development notes (what each part fixed, same 2 standard cases):
| version | camera centre error |
|---|---|
| heights + yaw search + sim3 ICP | 13-15 cm (ICP locks onto the BACK face of walls: offset = wall thickness) |
| + only room-facing BIM surfaces | 1 cm / 12 cm |
| + multi-start (+-15 cm) | 1 cm / 0.3 cm |
| + per-hypothesis +-40 cm starts | standard 0.2-1 cm, hard 5/6 |
Free-scale ICP made the height-based scale slightly worse before the room-facing fix (0.8925 vs 0.8856, true 0.8842).
For comparison RAP: 0 / 6 on the real AMB3R cloud (eval/results/03_rap_std).
