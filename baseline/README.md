# baseline/ — owner: Person A
Reproduction of the selected papers: AMB3R (CVPR'26) reconstruction → RAP (ECCV'26) registration to BIM → cloud-to-BIM deviation.

| Script | What it does |
|---|---|
| `amb3r_infer.py` | Headless AMB3R inference on a folder of images (fp16 on pre-Ampere GPUs, metric scale applied) → `points.ply`, `poses_c2w.npy`, `raw.npz`, `meta.json` |
| `rap_register.py` | RAP registration of a reconstruction to the BIM point cloud: writes `0_bim.ply` (BIM, centroid-shifted) and `1_recon.ply` (optionally rescaled with `--scale`), runs RAP `demo.py` (adaptive parameters, rotation-invariant descriptors since the AMB3R frame is not z-up), and converts RAP's per-cloud transforms into `T_bim_from_recon.npy` (x_bim = T @ x_recon). Tested locally with a fake RAP that encodes a known transform: recovered exactly. |
| `element_status.py` | Per-element status from a cloud in the BIM frame: observability by ray casting from the cameras (image bounds + occlusion), per-element 3D shift by point-to-plane least squares (deviation in metres), coverage from the element's own points, then built / deviated / missing / uncertain (glass = transparent, not judged). Thresholds in `configs/element_status.json` |
