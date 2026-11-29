# third_party_patches/
Minimal patches that let the papers' official code run on pre-Ampere GPUs (Kaggle T4/P100, GTX 16xx).
They change how the computation runs on the GPU, not what the method computes.

| Patch | Repo @ commit | What / why |
|---|---|---|
| `patch_rap.py` | PRBonn/RAP @ 876d48d | (1) flash-attn 2 needs compute capability ≥ 8.0. Falls back to `torch.nn.functional.scaled_dot_product_attention` per variable-length segment (mathematically identical attention; softcap = 0). Uses flash-attn when it is available on an Ampere+ GPU. (2) Preview renderer `mitsuba` → `none` (images only; registration output unchanged). |

RAP note (not a patch): `weights.zip` contains `rap_model_10.ckpt`, `rap_model_12.ckpt` and `mini_spinnet_t.pth`,
but `demo.py` defaults to `weights/rap_model.ckpt`. Always pass `--flow_model_checkpoint ./weights/rap_model_12.ckpt`
(it matches the default config `model: rap_12`).
| (no file) AMB3R | HengyiWang/amb3r @ 92c4081 | AMB3R hard-codes bf16. `baseline/amb3r_infer.py` loads the weights and runs autocast in fp16 on GPUs without native bf16. flash-attn is listed in its install but never imported, so it is skipped. |
