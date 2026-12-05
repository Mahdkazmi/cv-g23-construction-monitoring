#!/usr/bin/env bash
# Colab environment for the whole pipeline (run by notebook cell "Setup"; ~10 min the first time in a session).
#  - clones AMB3R, RAP, Depth Anything 3 at the pinned commits and applies our pre-Ampere (T4) patches
#  - one Python 3.10 venv (uv) with torch 2.5.1 / CUDA 12.4 and prebuilt wheels only (nothing is compiled)
#  - weights: AMB3R (Google Drive), RAP (uni-bonn.de); a copy is kept in G23_WEIGHTS on your Drive so the next
#    session does not download them again
# Same recipe as the Kaggle setup that ran AMB3R, RAP and DA3 successfully on a T4 (29 Nov 2026).
# Needs: CODE (this project folder), WORK (e.g. /content/g23). Produces: $WORK/venv/bin/python
set -euo pipefail
: "${CODE:?set CODE}"; : "${WORK:?set WORK}"
WEIGHTS_DRIVE="${G23_WEIGHTS:-/content/drive/MyDrive/G23_weights}"
mkdir -p "$WORK"; cd "$WORK"
PY="$WORK/venv/bin/python"

pin() {  # name url sha
  [ -d "$1/.git" ] || git clone -q "$2" "$1"
  git -C "$1" checkout -q "$3"
}
pin amb3r https://github.com/HengyiWang/amb3r.git 92c4081f910f98e683503092b85301861519175e
pin RAP https://github.com/PRBonn/RAP.git 876d48dda5ea6003911ce4b3ac43b4ac085e9502
pin Depth-Anything-3 https://github.com/ByteDance-Seed/Depth-Anything-3.git 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python "$CODE/setup/patches/patch_rap.py" "$WORK/RAP"
python "$CODE/setup/patches/patch_amb3r.py" "$WORK/amb3r"

if [ ! -f "$WORK/.env_ok" ]; then
  t0=$(date +%s)
  pip install -q uv
  [ -x "$PY" ] || uv venv -q --python 3.10 venv
  UV="uv pip install -q --python $PY"
  printf "torch==2.5.1\ntorchvision==0.20.1\nxformers==0.0.28.post3\nnumpy==1.26.4\n" > constraints.txt
  $UV torch==2.5.1 torchvision==0.20.1 xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
  $UV -c constraints.txt torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html --only-binary torch-scatter
  $UV -c constraints.txt https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
  $UV -c constraints.txt spconv-cu124==2.3.8 || $UV -c constraints.txt spconv-cu120
  grep -vE '^(xformers|spconv)' amb3r/requirements.txt > amb3r_req.txt
  $UV -c constraints.txt -r amb3r_req.txt
  # RAP inference deps (no training/logging/GUI extras)
  $UV -c constraints.txt diffusers==0.33.0 lightning==2.5.2 torchmetrics==1.6.3 hydra-core==1.3.2 scipy==1.15.2 \
      h5py==3.13.0 tqdm rich addict natsort laspy matplotlib
  $UV -c constraints.txt -e ./Depth-Anything-3
  # our own steps: BIM reading, image processing, downloads
  $UV -c constraints.txt ifcopenshell==0.8.4.post1 opencv-python-headless==4.10.0.84 gdown
  touch "$WORK/.env_ok"
  echo "env install took $(( $(date +%s) - t0 )) s"
fi

# ---- weights (Drive copy first, then the official sources)
mkdir -p amb3r/checkpoints "$WEIGHTS_DRIVE" 2>/dev/null || true
if [ ! -s amb3r/checkpoints/amb3r.pt ]; then
  if [ -s "$WEIGHTS_DRIVE/amb3r.pt" ]; then cp "$WEIGHTS_DRIVE/amb3r.pt" amb3r/checkpoints/amb3r.pt
  else
    "$PY" -m gdown 14x0WW2rUE_he2hUEouP6ywSRnlJDeLel -O amb3r/checkpoints/amb3r.pt
    cp amb3r/checkpoints/amb3r.pt "$WEIGHTS_DRIVE/amb3r.pt" 2>/dev/null || true
  fi
fi
if [ ! -s RAP/weights/rap_model_12.ckpt ]; then
  if [ -s "$WEIGHTS_DRIVE/rap_weights.zip" ]; then cp "$WEIGHTS_DRIVE/rap_weights.zip" RAP/weights.zip
  else
    wget -q -O RAP/weights.zip https://www.ipb.uni-bonn.de/html/projects/rap/weights.zip
    cp RAP/weights.zip "$WEIGHTS_DRIVE/rap_weights.zip" 2>/dev/null || true
  fi
  (cd RAP && unzip -q -o weights.zip && rm weights.zip)
fi
ls -lh amb3r/checkpoints/amb3r.pt RAP/weights
"$PY" -c "import torch, open3d, scipy, ifcopenshell, cv2; print('env ok | torch', torch.__version__, '|', torch.cuda.get_device_name(0))"
