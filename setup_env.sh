#!/bin/bash
set -uo pipefail
cd ~/Code/GRAM
echo "[$(date)] creating venv"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools >/dev/null 2>&1
echo "[$(date)] installing torch (nightly cu130 to match box)"
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130
echo "[$(date)] installing TRM requirements"
pip install einops tqdm coolname pydantic argdantic omegaconf hydra-core huggingface_hub packaging ninja numba
echo "[$(date)] attempting adam-atan2 (needs nvcc; best-effort)"
pip install --no-cache-dir --no-build-isolation adam-atan2 || echo "ADAM_ATAN2_FAILED"
echo "[$(date)] verifying torch+cuda"
python -c "import torch,einops;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available(),torch.cuda.get_device_name(0))"
echo "[$(date)] SETUP_DONE"
