# Notebook 03 (30 Nov 2026): RAP registration + element status on the AMB3R standard-split cloud

Input: AMB3R on the 36 standard views (sim3 scale 0.884, i.e. 13 % too large), BIM samples of L3_C102.

## 1. RAP fails on reconstruction -> BIM (0 / 6 runs succeed)
* Rotation error 85-135 deg, translation error 3.4-7.0 m, in every seed.
* **Fixing the scale does not help** (oracle_scale runs fail just as badly). So the failure is not only scale:
  RAP (trained on scan-to-scan with good overlap) cannot match a noisy, partial photo reconstruction
  (window views of the outside, furniture, scan holes) to a clean, incomplete CAD model (no west/north wall) of a
  nearly symmetric box-shaped room.
* Errors differ per seed (RAP is generative): the output is not stable.

## 2. With the right registration, the AMB3R cloud is good enough
| registration | progress F1 | false "missing" in the finished room |
|---|---|---|
| RAP (baseline) | 0.45 | 22 / 23 (everything looks missing) |
| best rigid fit (AMB3R scale) | 0.53 | 3 / 23 |
| best sim3 fit (scale fixed) | **1.00** | **0 / 23** |

The oracle sim3 result equals the laser-scan upper bound (F1 1.00). The whole loss is in registration + scale,
not in the reconstruction quality. -> The improvement must give a robust, scale-aware cloud -> BIM registration.
