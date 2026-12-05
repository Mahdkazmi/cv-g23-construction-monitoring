"""One place for every path, dataset name and threshold of the G-23 pipeline.

Edit the CAPITALISED values in the "EDIT ME" block if needed; everything else has sensible defaults.
All scripts read this file, so a change here applies to the whole pipeline.
"""
import os

# ----------------------------------------------------------------------------- EDIT ME
# Your private Kaggle dataset that holds the LivingBIM standard views (see README, "Data on Kaggle").
KAGGLE_DATASET = os.environ.get("G23_KAGGLE_DATASET", "YOUR_KAGGLE_USERNAME/g23-views-std")
# Optional second Kaggle dataset with the Pix4D drone images (leave "" to download from Pix4D directly).
KAGGLE_PIX4D_DATASET = os.environ.get("G23_KAGGLE_PIX4D", "")
# Where results are written. On Colab this is on Google Drive, so nothing is lost when the session ends.
OUT_ROOT = os.environ.get("G23_OUT", "/content/drive/MyDrive/G23_outputs")
# ------------------------------------------------------------------------------------

# Working folders on the Colab machine (fast local disk, recreated every session)
WORK = os.environ.get("G23_WORK", "/content/g23")              # third-party repos, venv, weights
DATA = os.environ.get("G23_DATA", "/content/g23_data")         # datasets after download
CODE = os.path.dirname(os.path.abspath(__file__))              # this folder

# Public sources (fallbacks if a file is not in your Kaggle dataset)
LIVINGBIM_ZIP_URL = "https://zenodo.org/records/8084421/files/L3_C102.zip?download=1"   # CC BY 4.0
IFC_NAME = "L3_HW_C102.ifc"
# The BIM file on Google Drive (checked after the Kaggle dataset, before the 859 MB Zenodo download)
IFC_DRIVE_PATH = os.environ.get("G23_IFC_DRIVE", "/content/drive/MyDrive/CV project latest/L3_HW_C102.ifc")
PIX4D_ZIP_URL = "https://data.pix4d.com/misc/example_datasets/example_soda_bim.zip"      # "Courtesy of Pix4D"

# Third-party code, pinned to the commits we read and tested (29 Nov 2026)
REPOS = {
    "amb3r": ("https://github.com/HengyiWang/amb3r.git", "92c4081f910f98e683503092b85301861519175e"),
    "RAP": ("https://github.com/PRBonn/RAP.git", "876d48dda5ea6003911ce4b3ac43b4ac085e9502"),
    "Depth-Anything-3": ("https://github.com/ByteDance-Seed/Depth-Anything-3.git",
                         "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"),
}
AMB3R_GDRIVE_ID = "14x0WW2rUE_he2hUEouP6ywSRnlJDeLel"
RAP_WEIGHTS_URL = "https://www.ipb.uni-bonn.de/html/projects/rap/weights.zip"
DA3_MODEL = "depth-anything/DA3-LARGE-1.1"

# Which stress splits to run (all 14 exist; the severe ones give the clearest failure analysis)
SPLITS_MAIN = ["std", "blur_severe", "dark_severe", "noise_severe", "lowres_severe",
               "jpeg_severe", "occlusion_severe", "views_severe"]
SPLITS_ALL = ["std"] + [f"{c}_{l}" for c in ("blur", "dark", "noise", "lowres", "jpeg", "occlusion", "views")
                        for l in ("mild", "severe")]
SPLITS_ABLATION = ["std", "dark_severe", "blur_severe", "views_severe"]

# Step 1: BIM -> points
BIM_POINTS_PER_M2 = 400          # ~5 cm spacing on every element surface

# Step 4: registration
REG_VOXEL = 0.03                 # m, downsampling before RAP / ICP
ICP_MAX_DIST = [0.30, 0.15, 0.08, 0.05]   # m, coarse-to-fine trimmed ICP schedule
STRUCTURAL_TYPES = ["IfcWall", "IfcWallStandardCase", "IfcSlab", "IfcCovering", "IfcColumn", "IfcCurtainWall",
                    "IfcPlate"]  # large elements the improved method may use for scale (never the small ones)
SCALE_CLAMP = (0.70, 1.30)       # BIM-guided scale correction is not allowed outside this range

# Step 5: per-element status (tuned on the "std" split, setup 1 only; see README "Tuning")
STATUS = dict(
    r_cov=0.10,                  # m, a BIM point counts as "seen" if a reconstructed point is this close
    cov_min=0.30,                # element is "missing" if less than this share of its visible surface is seen
    dev_thr=0.05,                # m, element is "deviated" if its median distance is above this
    min_visible_points=30,       # fewer visible BIM points than this -> "not_visible"
    occlusion_tol=0.15,          # m, a BIM point is hidden if the laser scan is this much closer to the camera
)

# Step 7: simulated progress
SIM_SEED = 23
SIM_FRACTION = 0.25              # share of eligible elements removed (missing) or moved (deviated)
SIM_SHIFT_M = 0.10               # how far moved elements are shifted along their normal
STAGES = [                       # cumulative construction stages (IFC types built so far)
    ("stage1_structure", ["IfcSlab", "IfcColumn"]),
    ("stage2_walls", ["IfcSlab", "IfcColumn", "IfcWall", "IfcWallStandardCase", "IfcPlate", "IfcCurtainWall"]),
    ("stage3_frame", ["IfcSlab", "IfcColumn", "IfcWall", "IfcWallStandardCase", "IfcPlate", "IfcCurtainWall",
                      "IfcBeam", "IfcMember"]),
    ("stage4_complete", None),   # None = everything
]

# Step 8: improved method
IMPROVED = dict(
    conf_keep_percentile=30,     # drop the 30 % least confident AMB3R points
    fuse_conf_percentile=40,     # AMB3R pixels below this confidence percentile take DA3's depth
    sor_k=16, sor_std=2.0,       # statistical outlier removal
    bim_crop_margin=0.5,         # m, drop reconstructed points this far outside the BIM bounding box
)


def out(*parts):
    """Path inside OUT_ROOT (created on demand)."""
    p = os.path.join(OUT_ROOT, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p
