#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:20:00 --cpus-per-task=3 --mem=48G
#SBATCH -o /home/psk6950/kitcmp/logs/%x_%j.log
# Diagnosis of the ef2inv kit `fast` segfault (rc=-11) right after "[opt_core] t16 loader": the shipped sm_90a cubin was built with NVRTC 13.0,
# this cluster's driver is 575 (CUDA 12.9). Runs the kit's own check, then loads the cubin through the driver API step by step with faulthandler.
set -u
W=$HOME/kitenv/ef2inv; UPM=$HOME/kitenv/upm/ef2inv; CUDA=/usr/local/cuda-12.9
export PATH=$W/venv/bin:$CUDA/bin:/usr/bin:/bin CUDA_HOME=$CUDA HF_HOME=$W/weights HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$W/cache PYTHONNOUSERSITE=1 TMPDIR=$W/tmp \
  XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 NVTE_FRAMEWORK=pytorch PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd $UPM
echo "=== kit check (fast)"; bash run.sh check --config h100 --mode fast 2>&1 | grep -v "ResourceWarning\|hashlib\|tracemalloc" | tail -25; echo "check rc=${PIPESTATUS[0]}"
K=$UPM/opt/forward/ESMFOLD2_DESIGN_FAST_INFERENCE_KIT_v1/k
echo "=== driver API load of the shipped cubin"
python - <<PY
import faulthandler, sys, hashlib; faulthandler.enable()
from cuda.bindings import driver as cu
import cuda.bindings, torch
print("cuda-bindings", cuda.bindings.__version__, "torch", torch.__version__, torch.version.cuda)
torch.zeros(1, device="cuda")
e, v = cu.cuDriverGetVersion(); print("cuDriverGetVersion", e, v)
data = open("$K/ef2_t16/sm_90a/ef2_transition_cute.cubin", "rb").read()
print("cubin bytes", len(data), hashlib.sha256(data).hexdigest()[:12]); sys.stdout.flush()
err, mod = cu.cuModuleLoadData(data); print("cuModuleLoadData ->", err); sys.stdout.flush()
PY
echo "python rc=$?"
echo "=== kit's own t16 test (faulthandler)"
cd $K && python -X faulthandler run_tests_nopytest.py test_ef2_t16_transition 2>&1 | grep -v "ResourceWarning\|hashlib\|tracemalloc" | tail -40; echo "test rc=${PIPESTATUS[0]}"
