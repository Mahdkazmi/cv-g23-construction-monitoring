#!/usr/bin/env bash
# Shared Kaggle setup for notebooks 01+: pinned paper repos, our T4 patches, Py3.10 venv, weights.
# Same steps as notebook 00 (which documents and smoke-tests them). Idempotent.
# Needs: REPO (our repo clone), G23 (work dir, e.g. /tmp/g23). Produces: $G23/venv/bin/python
set -euo pipefail
: "${REPO:?set REPO}"; : "${G23:?set G23}"
mkdir -p "$G23"; cd "$G23"
PY="$G23/venv/bin/python"

pin() {  # name url sha
  [ -d "$1" ] || git clone -q "$2" "$1"
  git -C "$1" checkout -q "$3"
}
pin amb3r https://github.com/HengyiWang/amb3r.git 92c4081f910f98e683503092b85301861519175e
pin RAP https://github.com/PRBonn/RAP.git 876d48dda5ea6003911ce4b3ac43b4ac085e9502
pin Depth-Anything-3 https://github.com/ByteDance-Seed/Depth-Anything-3.git 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python "$REPO/third_party_patches/patch_rap.py" "$G23/RAP"
python "$REPO/third_party_patches/patch_amb3r.py" "$G23/amb3r"

if [ ! -f "$G23/.env_ok" ]; then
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
  $UV -c constraints.txt diffusers==0.33.0 lightning==2.5.2 torchmetrics==1.6.3 hydra-core==1.3.2 scipy==1.15.2 \
      h5py==3.13.0 tqdm rich addict natsort laspy matplotlib
  $UV -c constraints.txt -e ./Depth-Anything-3
  touch "$G23/.env_ok"
  echo "env install took $(( $(date +%s) - t0 )) s"
fi

mkdir -p amb3r/checkpoints
if [ ! -s amb3r/checkpoints/amb3r.pt ]; then
  found=$(find /kaggle/input -name amb3r.pt 2>/dev/null | head -1 || true)
  if [ -n "$found" ]; then cp "$found" amb3r/checkpoints/amb3r.pt
  else "$PY" -m gdown 14x0WW2rUE_he2hUEouP6ywSRnlJDeLel -O amb3r/checkpoints/amb3r.pt; fi
fi
if [ ! -s RAP/weights/rap_model_12.ckpt ]; then
  (cd RAP && wget -q https://www.ipb.uni-bonn.de/html/projects/rap/weights.zip && unzip -q -o weights.zip && rm weights.zip)
fi
"$PY" -c "import torch, open3d, scipy; print('env ok | torch', torch.__version__, '|', torch.cuda.get_device_name(0))"
