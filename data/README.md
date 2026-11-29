# Data (not stored in Git)

Download into this folder (`data/`). Files here are ignored by Git.

| Dataset | Use | Link | Files |
|---|---|---|---|
| LivingBIM (CC BY 4.0) | Main: as-designed BIM + as-built laser point clouds + 360° panoramas | https://doi.org/10.5281/zenodo.8084421 | `L3_C102.zip` (859 MB) first; optional `L1_C106.zip`, `L1_CR102.zip` (1.5 GB each) |
| Pix4D construction example | Real UAV demo (197 drone images, no BIM) | https://data.pix4d.com/misc/example_datasets/example_soda_bim.zip | `example_soda_bim.zip` (~1.7 GB). Use for training/demo only and credit "Courtesy of Pix4D". |

After downloading, extract each zip in place. Generated data (perspective crops, stress-test splits) goes in `data/processed/`.
