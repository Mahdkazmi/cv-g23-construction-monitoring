# AMB3R baseline: failure analysis (notebook 02, Kaggle T4, 29 Nov 2026)

Full table: `stress_summary.md` / `.csv`. Per split: `<split>/metrics.json` (per-view errors) and `<split>/meta.json`.
Reference = `std` (36 views, F@10cm 0.812, sim3 scale 0.882).

## Failures, ranked
| # | Failure | Evidence |
|---|---|---|
| 1 | **Metric scale is wrong, and gets worse under every degradation** | sim3 scale 0.88 (std) → 0.77 dark, 0.66 JPEG, 0.58/0.38 low-res, 0.004 with 6 views. F@10cm with scale fixed to 1 ("metric") is ≤ 0.32 on **every** split. RAP is rigid, so this error reaches the BIM comparison directly. |
| 2 | **Few views** | 12 views: F@10cm 0.46, one camera flipped (177°). 6 views: total collapse (all cameras > 80° off, F 0.00). |
| 3 | **Severe low resolution** (÷8, 128×96) | F@10cm 0.076, 7/36 cameras > 10° off, scale 0.38. |
| 4 | **Severe occlusion** (40 %) | F@10cm 0.39, max rotation error 114°. |
| 5 | Dark / noise / severe JPEG | F@10cm drops 0.09-0.16; 1-3 cameras > 10° off. |

## Low texture is the trigger for pose outliers
The cameras that break first are always the same: views **4, 16, 28** (`S119/S120/S121_yaw180_pitch00`), which
look at plain white/concrete walls with almost no texture (view 16 also shows panorama stitching seams). They fail
in dark, noise, JPEG, low-res and occlusion splits. Under heavier degradation the next ones are the `yaw225` views
(10, 22, 29, 34), also mostly wall.

## Not a failure
Mild blur, mild JPEG and mild low-res slightly **improve** F@10cm (+0.05 to +0.08). Likely cause: they smooth away
sensor noise / fine high-frequency detail on white walls. Mention in the report; do not over-interpret (one run each).

## Confidence filtering alone does not fix it
Keeping only the top-50 % confidence points (`cloud_conf_top50`) changes F@10cm by -0.05 to +0.09 and does nothing
on the collapsed splits. So the fix must target scale and bad cameras, not just point filtering.

## Implications for the improvement
1. Scale correction that does not trust AMB3R's metric head (e.g. against BIM / DA3 metric depth / known geometry).
2. Detect and drop outlier views (low texture, low confidence) before reconstruction / registration.
