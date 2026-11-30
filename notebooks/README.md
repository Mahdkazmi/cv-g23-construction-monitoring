# notebooks/
Kaggle/Colab notebooks for GPU runs. Each notebook clones this repo, downloads the data, and calls scripts from the folders above (no core logic inside notebooks).

| Notebook | What it runs | Time on Kaggle T4 |
|---|---|---|
| `00_kaggle_setup_smoketest.ipynb` | Installs AMB3R, RAP, DA3; applies our T4 patches; runs each once on its demo data | ~25 min |
| `01_amb3r_baseline_std.ipynb` | Baseline AMB3R on the 36 standard views + evaluation against the laser scan | ~15 min |
| `02_amb3r_stress.ipynb` | Builds the stress-test split (14 splits), runs baseline AMB3R + evaluation on each, prints the failure-analysis table | ~1 h (resumes if stopped) |
| `03_rap_registration_std.ipynb` | AMB3R on the standard views → RAP registration to the BIM (3 seeds) with AMB3R's own scale (baseline) and with the GT scale (ablation) → `reg_eval.py` table → element status + simulated progress (`progress_eval.py`). Needs `bim_points.npz`, `bim_points.json` + `bim_visible_from_scanners.npy` in the dataset | ~25 min |
| `04_compare_baseline_improved.ipynb` | **Baseline vs improved** on the standard + 14 stress splits: AMB3R → `eval/run_compare.py` (RAP, improved, oracle; on the standard split also oracle_rigid + 6 ablations) → `eval/summarize_compare.py` tables. Outputs `04_compare_results.zip` and `04_std_amb3r_cloud.zip` (cloud for the demo) | ~1.5 h (resumes if stopped) |
