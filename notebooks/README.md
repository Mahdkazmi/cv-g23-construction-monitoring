# notebooks/
Kaggle/Colab notebooks for GPU runs. Each notebook clones this repo, downloads the data, and calls scripts from the folders above (no core logic inside notebooks).

| Notebook | What it runs | Time on Kaggle T4 |
|---|---|---|
| `00_kaggle_setup_smoketest.ipynb` | Installs AMB3R, RAP, DA3; applies our T4 patches; runs each once on its demo data | ~25 min |
| `01_amb3r_baseline_std.ipynb` | Baseline AMB3R on the 36 standard views + evaluation against the laser scan | ~15 min |
| `02_amb3r_stress.ipynb` | Builds the stress-test split (14 splits), runs baseline AMB3R + evaluation on each, prints the failure-analysis table | ~1 h (resumes if stopped) |
