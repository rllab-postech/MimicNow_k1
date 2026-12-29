#!/bin/bash
# Install the video tools: GEM-X 1.1 (person video -> body motion) and ROBOTIS's soma-retargeter (body motion -> K1).
# usage: tools/video/setup.sh [DIRECTORY]   (default ~/k1-motion; about 16 GB, no account needed; can be run again after a failure)
# Needs uv, git, curl, ffmpeg and an NVIDIA GPU. The weights are under the NVIDIA Open Model License.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
home=${1:-$HOME/k1-motion}
uv=${UV:-uv}
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$home"

checkout() { # DIRECTORY REPOSITORY COMMIT
  [ -d "$1/.git" ] || git init -q "$1"
  [ "$(git -C "$1" rev-parse -q --verify HEAD || true)" = "$3" ] && return
  git -C "$1" fetch -q --depth 1 "https://github.com/$2.git" "$3"
  git -C "$1" checkout -q FETCH_HEAD
}
download() { # FILE URL
  [ -s "$1" ] && return
  curl -fL --retry 5 -C - -sS -o "$1.part" "$2" && mv "$1.part" "$1"
}

echo "== GEM-X"
gem=$home/GEM-X-nvlabs
checkout "$gem" NVlabs/GEM-X 4aef1452e5df171deff4f293c08e643eb450981e
mkdir -p "$gem/weights" "$gem/assets/soma"
weights=https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c
jobs=()
for f in body_s240000.ckpt body_config.json motion_native77_e774_s292175.ckpt motion_stats_raw.npz body_video_native77.yaml vitpose.pth LICENSE; do
  download "$gem/weights/$f" "$weights/$f" & jobs+=($!)
done
for f in SOMA_neutral.npz SOMA_template_rig.usda SOMA_procedural_transforms.json correctives_model.pt LICENSE; do
  download "$gem/assets/soma/$f" "https://huggingface.co/nvidia/SOMA-X/resolve/v0.3.3/$f" & jobs+=($!)
done
yolox=https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip
if [ ! -s "$gem/weights/yolox_humanart.onnx" ]; then
  { download "$gem/weights/yolox_humanart.zip" "$yolox" && python3 -I - "$gem/weights" <<'PY'
import shutil, sys, zipfile
with zipfile.ZipFile(f"{sys.argv[1]}/yolox_humanart.zip") as z:
    name = next(n for n in z.namelist() if n.endswith("/end2end.onnx"))
    with z.open(name) as source, open(f"{sys.argv[1]}/yolox_humanart.onnx", "wb") as target:
        shutil.copyfileobj(source, target)
PY
  } & jobs+=($!)
fi
[ -d "$gem/.venv" ] || "$uv" venv -q --python 3.12 "$gem/.venv"
"$uv" pip install -q --python "$gem/.venv/bin/python" --no-deps --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 -r "$here/requirements-gem.txt"
"$uv" pip install -q --python "$gem/.venv/bin/python" --no-deps -e "$gem"
# Person detection on the GPU, kept apart: it would replace the CPU runtime of the environment.
[ -d "$home/ort-gpu/onnxruntime" ] ||
  "$uv" pip install -q --python "$gem/.venv/bin/python" --target "$home/ort-gpu" --no-deps onnxruntime-gpu==1.32.0

echo "== soma-retargeter"
retargeter=$home/GEM-X/third_party/soma-retargeter
checkout "$retargeter" ROBOTIS-GIT/soma-retargeter 8728323fddeff1e2da1dd12dbd2e566ebe5cb3f1
checkout "$retargeter/third_party/ai_sapiens" ROBOTIS-GIT/ai_sapiens 6a2af375bbd763b7ca5f38c87169e7b0247cd753
python3 "$here/fetch_lfs.py" "$retargeter" ROBOTIS-GIT/soma-retargeter soma_retargeter
python3 "$here/fetch_lfs.py" "$retargeter/third_party/ai_sapiens" ROBOTIS-GIT/ai_sapiens \
  ai_sapiens_description/urdf/k1_rev1 ai_sapiens_description/meshes/k1_rev1
[ -d "$retargeter/.venv" ] || "$uv" venv -q --python 3.12 "$retargeter/.venv"
"$uv" pip install -q --python "$retargeter/.venv/bin/python" --no-deps --prerelease allow --index-strategy unsafe-best-match \
  --extra-index-url https://pypi.nvidia.com -r "$here/requirements-retarget.txt"
"$uv" pip install -q --python "$retargeter/.venv/bin/python" --no-deps -e "$retargeter"

echo "== waiting for the downloads"
for job in "${jobs[@]}"; do wait "$job"; done
(cd "$gem" && sha256sum --quiet -c "$here/checksums.txt")
"$gem/.venv/bin/python" -c "import torch, soma, onnxruntime; assert torch.cuda.is_available(), 'no GPU'"
"$retargeter/.venv/bin/python" -c "import newton, warp; from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline" > /dev/null
echo "The video tools are ready in $home"
