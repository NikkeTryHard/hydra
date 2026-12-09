#!/bin/bash
# Pass Slurm account & log paths via CLI, e.g.:
#   sbatch -A <account> --output=<root>/runs/sess_4g.%j.out --error=<root>/runs/sess_4g.%j.err \
#     --export=ALL,HYDRA3_CLUSTER_ROOT=<root> scripts/cluster/session_h100_4g.slurm
#SBATCH --job-name=h3_h100_4g_sess
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=48:00:00

# Unified 4x H100 experiment-into-training session on TAMU ACES.
# Unpacks all 10 Houou years (2017-2026) ONCE into local NVMe $TMPDIR, publishes
# session_4g.env, and keeps the 4x H100 allocation alive so final tuning sweeps
# AND the full Stage-1A v7.1.1 production training run share the exact same
# allocation via `srun --jobid="${SESS_4G_JOBID}" --overlap ...` with zero re-queueing.

set -euo pipefail

ROOT="${HYDRA3_CLUSTER_ROOT:?Set HYDRA3_CLUSTER_ROOT to your cluster scratch root}"
OUT_DIR="${OUT_DIR:-${ROOT}/runs/stage1_bc_v711}"
WORK="${TMPDIR}/h3_sess_4g_${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}" "${WORK}/data" "${WORK}/out"

echo "=== 4x H100 UNIFIED SESSION START (job=${SLURM_JOB_ID} host=$(hostname) $(date -u)) ==="
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
nvidia-smi topo -m

t0=$(date +%s)
printf '%s\n' "${ROOT}"/data_tars/tenhou-20*.tar | xargs -n 1 -P 8 -I {} tar -xf "{}" -C "${WORK}/data"
t1=$(date +%s)
echo "Unpacked all 10 Houou years (2017-2026) into ${WORK}/data in $((t1 - t0))s"

cat > "${OUT_DIR}/session_4g.env" <<EOF
export SESS_4G_JOBID="${SLURM_JOB_ID}"
export SESS_4G_HOST="$(hostname)"
export SESS_4G_WORK="${WORK}"
EOF
echo "SESSION_4G_READY job=${SLURM_JOB_ID} host=$(hostname) work=${WORK}"

trap 'echo "=== 4x H100 SESSION EXIT $(date -u) ==="; exit 0' TERM INT
while true; do
    sleep 30 &
    wait $! || true
done
