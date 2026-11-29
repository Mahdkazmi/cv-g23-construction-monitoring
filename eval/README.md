# eval/ — owner: Person C
Metrics and scripts comparing baseline vs improved on the standard and stress-test splits, plus ablations.

| Script | What it does |
|---|---|
| `summarize_stress.py` | Collects `recon_eval.py` results of every split (standard + stress) into one failure-analysis table (`stress_summary.csv` / `.md`), including the F@10cm change vs the standard split. Splits where the model or evaluation failed are listed with their status. |
| `recon_eval.py` | Reconstruction vs ground truth: aligns the prediction to the scan frame (rotation from all camera orientations, then scale + translation from centres), reports rotation / centre errors (sim3 and metric se3), the predicted scale (1.0 = truly metric), the spread of centres that should coincide (views cut from one panorama), and cloud accuracy / completeness / F-score at 5 and 10 cm vs the laser scan. Checked on a synthetic transformed copy of the ground truth: it recovers the planted scale exactly with zero error. |
