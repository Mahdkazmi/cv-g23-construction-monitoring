# Construction Progress & Deviation Monitoring from Images vs BIM
Computer Vision (Fall 2026) — Group G-23, FAST-NUCES Islamabad

Images of a site → metric 3D point cloud → registration to the BIM model → per-element status (built / missing / deviated) and deviation in metres. A baseline built from three 2026 papers is stress-tested, then improved.

## Papers
- **AMB3R**: Accurate Feed-forward Metric-scale 3D Reconstruction with Backend (CVPR 2026)
- **RAP**: Register Any Point: Scaling 3D Point Cloud Registration by Flow Matching (ECCV 2026)
- **Depth Anything 3**: Recovering the Visual Space from Any Views (ICLR 2026)

## Repository layout
| Folder | Contents | Owner |
|---|---|---|
| `data/` | Datasets (not in Git; see `data/README.md`) | — |
| `data_prep/` | Preprocessing, BIM sampling, stress-test splits | B |
| `baseline/` | Reproduction of the papers' pipeline | A |
| `improved/` | Improved system | C |
| `eval/` | Metrics, baseline vs improved, ablations | C |
| `demo/` | Live demo | All |
| `notebooks/` | Kaggle/Colab GPU runners | All |

## Team workflow
1. Work on your own branch (`<name>-<task>`), never directly on `main`.
2. Commit and push at least daily.
3. Merge through a Pull Request; one teammate reviews.
4. Agree on interfaces: point clouds as `.ply` (metres), poses as 4×4 `.npy`.

## Installation / how to run
To be filled in as the pipeline is built (baseline and improved commands, expected outputs).
