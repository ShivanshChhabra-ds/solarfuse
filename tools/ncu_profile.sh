#!/bin/bash
# Nsight Compute profile of ONE launch of the fused kernel and of the PyTorch eager forward,
# for the write-up (achieved occupancy, DRAM bytes, tensor-core utilisation, stall reasons).
#   bash tools/ncu_profile.sh 64 8192      # hidden, batch
set -euo pipefail
H="${1:-64}"; B="${2:-8192}"
cd "$(dirname "$0")/.."
cat > /tmp/solarfuse_ncu_target.py <<PY
import sys; sys.path.insert(0, "$(pwd)")
import torch, solarfuse as sf
m = sf.randomize_(sf.V3TcnTrf(26, 24, $H)).eval().cuda()
x = torch.randn($B, 24, 26, device="cuda")
f = sf.FusedV3(m, precision="tf32", num_warps=8)
for _ in range(3): f(x); m(x)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
f(x)
with torch.inference_mode(): m(x)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
PY
ncu --profile-from-start off --set full -o "ncu_H${H}_B${B}" python /tmp/solarfuse_ncu_target.py
echo "open ncu_H${H}_B${B}.ncu-rep in Nsight Compute"
