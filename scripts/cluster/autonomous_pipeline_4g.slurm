#!/bin/bash
#SBATCH --job-name=h3_auto_4g
#SBATCH --account=158148576567
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=48:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=/scratch/group/p.cis260466.000/u.sk348235/runs/autonomous_v711/slurm.%j.out
#SBATCH --error=/scratch/group/p.cis260466.000/u.sk348235/runs/autonomous_v711/slurm.%j.err

# Self-contained multi-day autonomous 4x H100 pipeline job on TAMU ACES.
# Receives SIGTERM 300s before wall-clock expiration (--signal=B:TERM@300),
# forwards it to autonomous_pipeline_driver.py -> hydra3 ppo for a clean
# atomic checkpoint + companion commit, then hands off seamlessly to the
# next chained --dependency=afterany job.

set -euo pipefail

module purge
module load GCC/14.3.0 CUDA/13.1.0 Python/3.13.5

NCCL_LIB_DIR="/sw/eb/sw/NCCL/2.29.2-GCCcore-13.3.0-CUDA-13.1.0/lib"
export LD_LIBRARY_PATH="${NCCL_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# Hopper sm_90a + Zero-SM Copy-Engine DMA Ring AllReduce defaults (ADR-018/019/020).
export HYDRA3_DDP_BACKEND="${HYDRA3_DDP_BACKEND:-dma}"
export HYDRA3_DMA_ADD_BLOCKS="${HYDRA3_DMA_ADD_BLOCKS:-64}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export NCCL_CGA_CLUSTER_SIZE="${NCCL_CGA_CLUSTER_SIZE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_P2P_DIRECT_DISABLE="${NCCL_P2P_DIRECT_DISABLE:-0}"
export NCCL_P2P_READ_ENABLE="${NCCL_P2P_READ_ENABLE:-1}"
export NCCL_P2P_USE_CUDA_MEMCPY="${NCCL_P2P_USE_CUDA_MEMCPY:-0}"
export NCCL_NTHREADS="${NCCL_NTHREADS:-512}"
export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-16777216}"
export HYDRA3_NCCL_CTAS="${HYDRA3_NCCL_CTAS:-2}"
export HYDRA3_H100_DDP_RESERVE_SMS="${HYDRA3_H100_DDP_RESERVE_SMS:-0}"
export HYDRA3_H100_FFN_EVT="${HYDRA3_H100_FFN_EVT:-2}"
export HYDRA3_H100_FFN_EVT_RASTER="${HYDRA3_H100_FFN_EVT_RASTER:-1}"
export HYDRA3_H100_SPLITK_WS_PENALTY_GBPS="${HYDRA3_H100_SPLITK_WS_PENALTY_GBPS:-0}"
export HYDRA3_H100_CUBLAS_SM_TARGET="${HYDRA3_H100_CUBLAS_SM_TARGET:-0}"

ROOT="/scratch/group/p.cis260466.000/u.sk348235"
PIPELINE_ROOT="${PIPELINE_ROOT:-${ROOT}/runs/autonomous_v711}"
PLAN_JSON="${PLAN_JSON:-${PIPELINE_ROOT}/pipeline_plan.json}"
DRIVER="${ROOT}/repos/hydra3/scripts/cluster/autonomous_pipeline_driver.py"
WORK="${TMPDIR:-/tmp}/h3_auto_${SLURM_JOB_ID:-manual}"
mkdir -p "${PIPELINE_ROOT}" "${WORK}"

echo "=== HYDRA3 AUTONOMOUS 4x H100 PIPELINE START (job=${SLURM_JOB_ID:-manual} host=$(hostname) $(date -u)) ==="
nvidia-smi --query-gpu=index,name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv

DRIVER_PID=""
forward_term() {
    echo "=== Slurm SIGTERM received ($(date -u)); forwarding to driver PID=${DRIVER_PID} ==="
    if [[ -n "${DRIVER_PID}" ]] && kill -0 "${DRIVER_PID}" 2>/dev/null; then
        kill -TERM "${DRIVER_PID}" 2>/dev/null || true
        wait "${DRIVER_PID}" || true
    fi
    exit 0
}
trap forward_term TERM INT

python3 -u "${DRIVER}" \
    --plan "${PLAN_JSON}" \
    --pipeline-root "${PIPELINE_ROOT}" \
    --work-dir "${WORK}" \
    --job-id "${SLURM_JOB_ID:-manual}" &
DRIVER_PID=$!
wait "${DRIVER_PID}"
RC=$?
echo "=== HYDRA3 AUTONOMOUS 4x H100 PIPELINE EXIT rc=${RC} ($(date -u)) ==="
exit "${RC}"
