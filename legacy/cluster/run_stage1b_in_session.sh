#!/bin/bash
# Run or resume canonical Hydra3 v7.1.1 Stage-1B WSD Cooldown inside an active 4x H100 SSH session.
# Continues in ${RUN_DIR} from Stage-1A final checkpoint (opt_step=586100, 2.0992B decisions)
# through cosine cooldown (586100 -> 761100 = 175000 steps = 716.8M decisions, 2.816B total)
# on modern elite Tenhou Houou 2020..2025 with sharper EB [0.35, 2.5], annealed win-masked
# label smoothing 0.015 -> 0.005, and 12500-step snapshots for the 8-checkpoint FP32 SWA soup.

set -euo pipefail

module purge
module load GCC/14.3.0 CUDA/13.1.0 Python/3.13.5

NCCL_LIB_DIR="${NCCL_LIB_DIR:-}"
if [[ -n "${NCCL_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${NCCL_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

ROOT="${HYDRA3_CLUSTER_ROOT:?Set HYDRA3_CLUSTER_ROOT to your cluster scratch root}"
BIN="${ROOT}/repos/hydra3/build/h100/hydra3_cpp/hydra3"
RUN_DIR="${RUN_DIR:-${ROOT}/runs/stage1_bc_v711}"
CKPT_DIR="${RUN_DIR}/ckpts"
SNAP_DIR="${CKPT_DIR}/snapshots_stage1b"
mkdir -p "${CKPT_DIR}" "${SNAP_DIR}"

NGPUS="${NGPUS:-$(nvidia-smi -L | wc -l)}"
B_EFF="${B_EFF:-4096}"
MB="${MB:-1024}"
if [[ -z "${GA:-}" ]]; then
    GA=$(( B_EFF / (NGPUS * MB) ))
fi
if (( NGPUS * MB * GA != B_EFF )); then
    echo "ERROR: NGPUS(${NGPUS}) * MB(${MB}) * GA(${GA}) != B_EFF(${B_EFF})" >&2
    exit 2
fi
WORKERS="${WORKERS:-$(( NGPUS >= 4 ? 28 : 12 ))}"
TELEMETRY_SECS="${TELEMETRY_SECS:-15}"
JOB_ID="${SLURM_JOB_ID:-${SESS_JOBID:-${SESS_4G_JOBID:-manual}}}"
WORK="${WORK:-${SESS_WORK:-${SESS_4G_WORK:-/tmp/job.${JOB_ID}/h3_s1b_${JOB_ID}}}}"
START_TS="$(date +%s)"

# Canonical Stage-1B WSD Cooldown parameters (ADR-004 + ADR-009 sqrt(2) B_eff=4096 scaling
# + ADR-021 clean pre-B2-echo rollback to opt_step=510071 [1.788B decs] + 175,000 cooldown
# steps = 716.8M modern 2020..2025 decisions -> 685071 [2.505B total decisions]).
export LR="${LR:-5.65685e-4}"
export MIN_LR="${MIN_LR:-2.12132e-5}"
BETA1="${BETA1:-0.9}"
export BETA2="${BETA2:-0.9604}"
export WD="${WD:-0.05657}"
export CRITIC_WD="${CRITIC_WD:-0.11314}"
export NORM_WD="${NORM_WD:-0.01414}"
WARMUP_STEPS="${WARMUP_STEPS:-4000}"
STABLE_STEPS="${STABLE_STEPS:-506071}"
export TOTAL_STEPS="${TOTAL_STEPS:-685071}"
export MAX_STEPS="${MAX_STEPS:-685071}"
SNAPSHOT_EVERY_STEPS="${SNAPSHOT_EVERY_STEPS:-12500}"
EVAL_EVERY_CHUNKS="${EVAL_EVERY_CHUNKS:-80}"
SAVE_EVERY_CHUNKS="${SAVE_EVERY_CHUNKS:-$(( NGPUS >= 4 ? 80 : 40 ))}"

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

echo "=== ACES STAGE-1B WSD COOLDOWN v7.1.1 START (job=${JOB_ID} host=$(hostname) gpus=${NGPUS} mb=${MB} ga=${GA} Beff=${B_EFF} max_steps=${MAX_STEPS} workers=${WORKERS} backend=${HYDRA3_DDP_BACKEND}) ==="
nvidia-smi --query-gpu=index,name,memory.total,power.limit,clocks.max.sm,pcie.link.gen.current,pcie.link.width.current --format=csv

# Ensure modern Houou years (2020-2026) exist in ${WORK}/data.
mkdir -p "${WORK}/data"
need_unpack=0
for yr in 2020 2021 2022 2023 2024 2025 2026; do
    if [[ ! -d "${WORK}/data/tenhou-houou-${yr}" ]]; then
        need_unpack=1
        break
    fi
done
if [[ "${need_unpack}" -eq 1 ]]; then
    t0=$(date +%s)
    for yr in 2020 2021 2022 2023 2024 2025 2026; do
        if [[ ! -d "${WORK}/data/tenhou-houou-${yr}" ]]; then
            echo "${ROOT}/data_tars/tenhou-${yr}.tar"
        fi
    done | xargs -n 1 -P 8 -I {} tar -xf "{}" -C "${WORK}/data"
    t1=$(date +%s)
    echo "Unpacked missing Stage-1B Houou years into ${WORK}/data in $((t1 - t0))s"
else
    echo "All Stage-1B Houou years (2020-2026) already present in ${WORK}/data (0s unpack)"
fi

if [[ ! -f "${CKPT_DIR}/latest.safetensors" ]]; then
    echo "ERROR: Stage-1B requires Stage-1A final checkpoint at ${CKPT_DIR}/latest.safetensors" >&2
    exit 3
fi

# Pass --reset-cursor ONLY on the initial Stage-1A -> Stage-1B dataset transition (2017..2025 -> 2020..2025)
# so epoch/game cursor resets cleanly onto manifest_2020_2026.tsv while preserving AdamW m/v/opt_step.
# Subsequent resumes inside Stage-1B keep their exact 2020..2025 cursor.
STAGE1B_MARKER="${RUN_DIR}/stage1b_started.marker"
RESUME_ARGS=(--resume)
if [[ ! -f "${STAGE1B_MARKER}" ]]; then
    RESUME_ARGS+=(--reset-cursor --eval-at-start)
    date -Is > "${STAGE1B_MARKER}"
    echo "Bootstrapping Stage-1B cooldown from clean Stage-1A checkpoint with --resume --reset-cursor --eval-at-start"
else
    echo "Resuming in-progress Stage-1B cooldown from ${CKPT_DIR}/latest.safetensors (preserving 2020..2025 cursor)"
fi

python3 - "${RUN_DIR}/job_meta.json" "${JOB_ID}" "$(hostname)" "${NGPUS}" "${MB}" "${GA}" "${WORKERS}" "${START_TS}" <<'PY'
import json, os, subprocess, sys
meta_path, job_id, host, ngpus, mb, ga, workers, start_ts = sys.argv[1:9]
topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=False).stdout.strip()
gpus = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader"],
    capture_output=True, text=True, check=False
).stdout.strip().splitlines()
meta = {
    "stage": "stage1b_cooldown",
    "slurm_job_id": job_id,
    "hostname": host,
    "ngpus": int(ngpus),
    "minibatch": int(mb),
    "grad_accum": int(ga),
    "global_batch": int(ngpus) * int(mb) * int(ga),
    "workers": int(workers),
    "start_ts": int(start_ts),
    "ddp_backend": os.environ.get("HYDRA3_DDP_BACKEND", ""),
    "dma_add_blocks": os.environ.get("HYDRA3_DMA_ADD_BLOCKS", ""),
    "h100_ffn_evt": os.environ.get("HYDRA3_H100_FFN_EVT", ""),
    "lr": os.environ.get("LR", ""),
    "min_lr": os.environ.get("MIN_LR", ""),
    "weight_decay": os.environ.get("WD", ""),
    "critic_wd": os.environ.get("CRITIC_WD", ""),
    "norm_wd": os.environ.get("NORM_WD", ""),
    "beta2": os.environ.get("BETA2", ""),
    "max_steps": os.environ.get("MAX_STEPS", ""),
    "total_steps": os.environ.get("TOTAL_STEPS", ""),
    "gpus": gpus,
    "topo": topo,
    "slurm_out": f"{os.path.dirname(meta_path)}/slurm.{job_id}.stage1b.out",
    "slurm_err": f"{os.path.dirname(meta_path)}/slurm.{job_id}.stage1b.err",
}
tmp = meta_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
os.replace(tmp, meta_path)
PY

TELEM_PID=""
TRAIN_PID=""
cleanup() {
    local rc=$?
    if [[ -n "${TRAIN_PID}" ]] && kill -0 "${TRAIN_PID}" 2>/dev/null; then
        kill -TERM "${TRAIN_PID}" 2>/dev/null || true
        wait "${TRAIN_PID}" 2>/dev/null || true
    fi
    if [[ -n "${TELEM_PID}" ]] && kill -0 "${TELEM_PID}" 2>/dev/null; then
        kill "${TELEM_PID}" 2>/dev/null || true
        wait "${TELEM_PID}" 2>/dev/null || true
    fi
    exit "${rc}"
}
trap cleanup EXIT INT TERM

python3 - "${RUN_DIR}/cluster_telemetry.jsonl" "${RUN_DIR}/train.pid" "${WORK}" "${JOB_ID}" "${START_TS}" "${TELEMETRY_SECS}" <<'PY' &
import json, os, shutil, subprocess, sys, time
from pathlib import Path

out_path, pid_path, work_dir, job_id, start_ts_s, interval_s = sys.argv[1:7]
start_ts = float(start_ts_s)
interval = max(5.0, float(interval_s))
host = os.uname().nodename

def _f(x):
    try:
        return float(x)
    except Exception:
        return None

def _read_rss_gib(pid):
    try:
        for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return round(float(ln.split()[1]) / (1024.0 * 1024.0), 3)
    except Exception:
        return None
    return None

def _read_mem_gib():
    try:
        info = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            info[k] = float(v.strip().split()[0])
        tot = info.get("MemTotal", 0.0) / (1024.0 * 1024.0)
        avail = info.get("MemAvailable", 0.0) / (1024.0 * 1024.0)
        return round(max(0.0, tot - avail), 2), round(tot, 2)
    except Exception:
        return None, None

query = (
    "index,utilization.gpu,utilization.memory,memory.used,memory.total,"
    "power.draw,power.limit,temperature.gpu,clocks.current.sm,clocks.current.memory,"
    "pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active"
)
while True:
    now = time.time()
    pid = None
    pid_alive = 0
    try:
        pid = int(Path(pid_path).read_text().strip())
        os.kill(pid, 0)
        pid_alive = 1
    except Exception:
        pass
    gpus = []
    try:
        p = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False
        )
        for ln in p.stdout.strip().splitlines():
            parts = [c.strip() for c in ln.split(",")]
            if len(parts) < 13:
                continue
            th_raw = parts[12]
            try:
                th_bits = int(th_raw, 16) if th_raw.startswith("0x") else int(th_raw)
            except Exception:
                th_bits = 0
            gpus.append({
                "idx": int(parts[0]),
                "util_pct": _f(parts[1]),
                "mem_util_pct": _f(parts[2]),
                "mem_used_mib": _f(parts[3]),
                "mem_total_mib": _f(parts[4]),
                "power_w": _f(parts[5]),
                "power_limit_w": _f(parts[6]),
                "temp_c": _f(parts[7]),
                "sm_clk_mhz": _f(parts[8]),
                "mem_clk_mhz": _f(parts[9]),
                "pcie_gen": _f(parts[10]),
                "pcie_width": _f(parts[11]),
                "throttle_bits": th_bits,
            })
    except Exception:
        pass
    utils = [g["util_pct"] for g in gpus if g["util_pct"] is not None]
    mutils = [g["mem_util_pct"] for g in gpus if g["mem_util_pct"] is not None]
    pwrs = [g["power_w"] for g in gpus if g["power_w"] is not None]
    temps = [g["temp_c"] for g in gpus if g["temp_c"] is not None]
    clks = [g["sm_clk_mhz"] for g in gpus if g["sm_clk_mhz"] is not None]
    vrams = [g["mem_used_mib"] for g in gpus if g["mem_used_mib"] is not None]
    pwr_cap_n = sum(1 for g in gpus if (g["throttle_bits"] & 0x04) != 0)
    therm_n = sum(1 for g in gpus if (g["throttle_bits"] & 0x68) != 0)
    th_any = 1 if any((g["throttle_bits"] & ~0x03) != 0 for g in gpus) else 0
    load1, load5, _ = os.getloadavg()
    ram_used, ram_tot = _read_mem_gib()
    rss_gib = _read_rss_gib(pid) if (pid and pid_alive) else None
    try:
        du = shutil.disk_usage(work_dir)
        nvme_pct = 100.0 * (du.used / max(1, du.total))
    except Exception:
        nvme_pct = None
    rec = {
        "event": "cluster_gpu_stats",
        "ts_unix": round(now, 2),
        "slurm_job_id": job_id,
        "hostname": host,
        "elapsed_s": round(max(0.0, now - start_ts), 1),
        "slurm_elapsed_h": round(max(0.0, now - start_ts) / 3600.0, 4),
        "pid": pid,
        "pid_alive": pid_alive,
        "slurm_running": 1,
        "num_gpus": len(gpus),
        "gpus": gpus,
        "mean_util_pct": round(sum(utils) / len(utils), 2) if utils else None,
        "min_util_pct": round(min(utils), 2) if utils else None,
        "mean_mem_util_pct": round(sum(mutils) / len(mutils), 2) if mutils else None,
        "mean_power_w": round(sum(pwrs) / len(pwrs), 2) if pwrs else None,
        "max_power_w": round(max(pwrs), 2) if pwrs else None,
        "total_power_w": round(sum(pwrs), 2) if pwrs else None,
        "max_temp_c": round(max(temps), 1) if temps else None,
        "mean_sm_clk_mhz": round(sum(clks) / len(clks), 1) if clks else None,
        "min_sm_clk_mhz": round(min(clks), 1) if clks else None,
        "max_vram_mib": round(max(vrams), 1) if vrams else None,
        "throttle_any": th_any,
        "pwr_cap_throttle_gpus": pwr_cap_n,
        "therm_throttle_gpus": therm_n,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "hydra3_rss_gib": round(rss_gib, 3) if rss_gib is not None else None,
        "ram_used_gib": round(ram_used, 2) if ram_used is not None else None,
        "ram_total_gib": round(ram_tot, 2) if ram_tot is not None else None,
        "nvme_used_pct": round(nvme_pct, 2) if nvme_pct is not None else None,
    }
    with open(out_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        fh.flush()
    time.sleep(interval)
PY
TELEM_PID=$!

"${BIN}" bc "${WORK}/data" "${CKPT_DIR}/latest.safetensors" "${CKPT_DIR}/latest.safetensors" \
    --v71 \
    --gpus "${NGPUS}" \
    --best-out "${CKPT_DIR}/best.safetensors" \
    --snapshot-dir "${SNAP_DIR}" \
    --snapshot-every-steps "${SNAPSHOT_EVERY_STEPS}" \
    --dirs tenhou-houou-2020,tenhou-houou-2021,tenhou-houou-2022,tenhou-houou-2023,tenhou-houou-2024,tenhou-houou-2025 \
    --val-dirs tenhou-houou-2026 \
    --tenhou-00a9-only \
    --manifest "${WORK}/manifest_2020_2026.tsv" \
    --assets "${ROOT}/assets/mahcu_assets" \
    --grp-weights "${ROOT}/assets/grp_v71.bin" \
    --player-weights "${ROOT}/assets/player_weights_v71.tsv" \
    --precision bf16_sr \
    --eval-precision fp32 \
    --optimizer adamw \
    --cautious \
    --no-cautious-wd \
    --lr-schedule wsd \
    --lr "${LR}" \
    --min-lr "${MIN_LR}" \
    --beta1 "${BETA1}" \
    --beta2 "${BETA2}" \
    --eps 1e-8 \
    --weight-decay "${WD}" \
    --norm-wd "${NORM_WD}" \
    --critic-lr-scale 0.25 \
    --critic-wd "${CRITIC_WD}" \
    --max-grad-norm 1.0 \
    --warmup-steps "${WARMUP_STEPS}" \
    --stable-steps "${STABLE_STEPS}" \
    --total-steps "${TOTAL_STEPS}" \
    --max-steps "${MAX_STEPS}" \
    --label-smoothing 0.015 \
    --label-smoothing-end 0.005 \
    --value-coef 0.5 \
    --grp-lambda-mc 0.0 \
    --critic-subsample-kyoku \
    --detach-critic-enc \
    --actor-weight-min 0.35 \
    --actor-weight-max 2.5 \
    --w-b1 0.08 \
    --w-b2a 0.025 \
    --w-b2b 0.025 \
    --w-b3-hl 0 \
    --w-b3-cls 0 \
    --augment 2 \
    --seed 1042 \
    --epochs 5 \
    --minibatch "${MB}" \
    --grad-accum "${GA}" \
    --chunk-decisions 65536 \
    --reservoir-decisions 2097152 \
    --workers "${WORKERS}" \
    --val-decisions 262144 \
    --eval-every-chunks "${EVAL_EVERY_CHUNKS}" \
    --save-every-chunks "${SAVE_EVERY_CHUNKS}" \
    "${RESUME_ARGS[@]}" \
    --telemetry \
    >> "${RUN_DIR}/metrics.jsonl" &
TRAIN_PID=$!
echo "${TRAIN_PID}" > "${RUN_DIR}/train.pid"
wait "${TRAIN_PID}"
