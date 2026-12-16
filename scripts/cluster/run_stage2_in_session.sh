#!/bin/bash
# Run or resume canonical Hydra3 v7.1.1 Stage-2 Frontier RL PPO (TF32 + 4x H100 Zero-SM DMA DDP)
# inside an active 4x H100 SSH session.
# Mirrors logs, telemetry, and SHA-256-verified checkpoints live via remote_clearml_bridge.py.

set -euo pipefail

module purge
module load GCC/14.3.0 CUDA/13.1.0 Python/3.13.5

NCCL_LIB_DIR="${NCCL_LIB_DIR:-}"
if [[ -n "${NCCL_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${NCCL_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

ROOT="${HYDRA3_CLUSTER_ROOT:?Set HYDRA3_CLUSTER_ROOT to your cluster scratch root}"
BIN="${BIN:-${ROOT}/repos/hydra3/build/h100/hydra3_cpp/hydra3}"
RUN_DIR="${RUN_DIR:-${ROOT}/runs/stage2_rl_v711}"
CKPT_DIR="${RUN_DIR}/ckpts"
LEAGUE_DIR="${RUN_DIR}/league"
mkdir -p "${CKPT_DIR}" "${LEAGUE_DIR}"

NGPUS="${NGPUS:-$(nvidia-smi -L | wc -l)}"
GAMES="${GAMES:-4096}"
MB="${MB:-1024}"
B_EFF="${B_EFF:-32768}"
if [[ -z "${GA:-}" ]]; then
    GA=$(( B_EFF / (NGPUS * MB) ))
fi
if (( NGPUS * MB * GA != B_EFF )); then
    echo "ERROR: NGPUS(${NGPUS}) * MB(${MB}) * GA(${GA}) != B_EFF(${B_EFF})" >&2
    exit 2
fi
TOTAL_GENS="${TOTAL_GENS:-1000}"
PHASE_A_GENS="${PHASE_A_GENS:-60}"
PHASE_B_GENS="${PHASE_B_GENS:-200}"
LAMBDA_P1="${LAMBDA_P1:-3.0}"
LAMBDA_P2="${LAMBDA_P2:-8.0}"
LAMBDA_P3="${LAMBDA_P3:-8.0}"
LAMBDA_LG_P3="${LAMBDA_LG_P3:-8.0}"
GRP_REFRESH_EVERY="${GRP_REFRESH_EVERY:-0}"
ADAPTIVE_ENTROPY="${ADAPTIVE_ENTROPY:-0}"
ENT_DISC="${ENT_DISC:-0.0004}"
ENT_CALL="${ENT_CALL:-0.0004}"
ENT_RIICHI="${ENT_RIICHI:-0.0006}"
ENT_KAN="${ENT_KAN:-0.0002}"
CRITIC_LR="${CRITIC_LR:-4.0e-5}"
CRITIC_MIN_LR="${CRITIC_MIN_LR:-2.0e-5}"
CRITIC_STEPS="${CRITIC_STEPS:-72}"
CRITIC_REPLAY_GENS="${CRITIC_REPLAY_GENS:-5}"
CRITIC_WD="${CRITIC_WD:-0.03}"
W_HL21="${W_HL21:-0.15}"
export TOTAL_GENS PHASE_A_GENS PHASE_B_GENS LAMBDA_P1 LAMBDA_P2 LAMBDA_P3 LAMBDA_LG_P3 GRP_REFRESH_EVERY ADAPTIVE_ENTROPY ENT_DISC ENT_CALL ENT_RIICHI ENT_KAN CRITIC_LR CRITIC_MIN_LR CRITIC_STEPS CRITIC_REPLAY_GENS CRITIC_WD W_HL21
if [[ -z "${GENS:-}" ]]; then
    if [[ -f "${CKPT_DIR}/latest.safetensors" ]]; then
        DONE_GENS="$(python3 - "${CKPT_DIR}/latest.safetensors" <<'PY'
import json, struct, sys
with open(sys.argv[1], "rb") as fh:
    hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
print(int(hdr.get("__metadata__", {}).get("updates", 0)))
PY
)"
        GENS=$(( TOTAL_GENS - DONE_GENS ))
        if (( GENS < 1 )); then
            echo "Stage-2 RL already reached DONE_GENS=${DONE_GENS} >= TOTAL_GENS=${TOTAL_GENS}"
            exit 0
        fi
    else
        GENS="${TOTAL_GENS}"
    fi
fi
PRECISION="${PRECISION:-tf32}"
EVAL_PRECISION="${EVAL_PRECISION:-fp32}"
LR="${LR:-}"
MIN_LR="${MIN_LR:-}"
KL_BC="${KL_BC:-}"
export PRECISION EVAL_PRECISION LR MIN_LR KL_BC BIN
SEED="${SEED:-42}"
TELEMETRY_SECS="${TELEMETRY_SECS:-15}"
JOB_ID="${SLURM_JOB_ID:-${SESS_JOBID:-${SESS_4G_JOBID:-manual}}}"
WORK="${WORK:-${SESS_WORK:-${SESS_4G_WORK:-/tmp/job.${JOB_ID}/h3_s2_${JOB_ID}}}}"
START_TS="$(date +%s)"

ANCHOR_CKPT="${ANCHOR_CKPT:-${CKPT_DIR}/bc_anchor.safetensors}"
if [[ ! -f "${ANCHOR_CKPT}" ]]; then
    echo "ERROR: Stage-2 RL requires immutable Stage-1B anchor checkpoint at ${ANCHOR_CKPT}" >&2
    exit 3
fi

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

echo "=== STAGE-2 RL PPO v7.1.1 START (job=${JOB_ID} host=$(hostname) gpus=${NGPUS} prec=${PRECISION} games=${GAMES} mb=${MB} ga=${GA} Beff=${B_EFF} gens=${GENS}/${TOTAL_GENS} phaseAB=${PHASE_A_GENS}/${PHASE_B_GENS} lambda=${LAMBDA_P1}->${LAMBDA_P2}->${LAMBDA_P3}/${LAMBDA_LG_P3} grp_refresh=${GRP_REFRESH_EVERY} adapt_ent=${ADAPTIVE_ENTROPY} ent=${ENT_DISC}/${ENT_CALL}/${ENT_RIICHI}/${ENT_KAN} critic=${CRITIC_LR}->${CRITIC_MIN_LR}/${CRITIC_STEPS}st/${CRITIC_REPLAY_GENS}g/wd=${CRITIC_WD}/hl=${W_HL21} backend=${HYDRA3_DDP_BACKEND}) ==="
nvidia-smi --query-gpu=index,name,memory.total,power.limit,clocks.max.sm,pcie.link.gen.current,pcie.link.width.current --format=csv

# Ensure 2026 holdout exists in ${WORK}/data for periodic val_bc drift monitoring.
mkdir -p "${WORK}/data"
if [[ ! -d "${WORK}/data/tenhou-houou-2026" ]]; then
    tar -xf "${ROOT}/data_tars/tenhou-2026.tar" -C "${WORK}/data"
fi

RESUME_ARGS=()
if [[ -f "${CKPT_DIR}/latest.safetensors" ]]; then
    IN_CKPT="${CKPT_DIR}/latest.safetensors"
    echo "Resuming Stage-2 RL PPO from ${IN_CKPT} (preserving actor/critic optimizer + EMA + PFSP state)"
else
    IN_CKPT="${ANCHOR_CKPT}"
    RESUME_ARGS+=(--reset-opt --eval-at-start)
    echo "Launching fresh Stage-2 RL PPO from BC anchor ${IN_CKPT} (--reset-opt --eval-at-start)"
fi

python3 - "${RUN_DIR}/job_meta.json" "${JOB_ID}" "$(hostname)" "${NGPUS}" "${GAMES}" "${MB}" "${GA}" "${START_TS}" <<'PY'
import json, os, subprocess, sys
meta_path, job_id, host, ngpus, games, mb, ga, start_ts = sys.argv[1:9]
topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=False).stdout.strip()
gpus = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader"],
    capture_output=True, text=True, check=False
).stdout.strip().splitlines()
meta = {
    "stage": "stage2_rl_ppo",
    "slurm_job_id": job_id,
    "hostname": host,
    "ngpus": int(ngpus),
    "games": int(games),
    "minibatch": int(mb),
    "grad_accum": int(ga),
    "global_batch": int(ngpus) * int(mb) * int(ga),
    "precision": os.environ.get("PRECISION", "tf32"),
    "eval_precision": os.environ.get("EVAL_PRECISION", "fp32"),
    "lr": os.environ.get("LR", ""),
    "min_lr": os.environ.get("MIN_LR", ""),
    "kl_bc": os.environ.get("KL_BC", ""),
    "hydra_bin": os.environ.get("BIN", ""),
    "start_ts": int(start_ts),
    "ddp_backend": os.environ.get("HYDRA3_DDP_BACKEND", ""),
    "dma_add_blocks": os.environ.get("HYDRA3_DMA_ADD_BLOCKS", ""),
    "total_gens": os.environ.get("TOTAL_GENS", ""),
    "phase_a_gens": os.environ.get("PHASE_A_GENS", "60"),
    "phase_b_gens": os.environ.get("PHASE_B_GENS", "200"),
    "lambda_p1": os.environ.get("LAMBDA_P1", "3.0"),
    "lambda_p2": os.environ.get("LAMBDA_P2", "8.0"),
    "lambda_p3": os.environ.get("LAMBDA_P3", "8.0"),
    "lambda_lg_p3": os.environ.get("LAMBDA_LG_P3", "8.0"),
    "grp_refresh_every": os.environ.get("GRP_REFRESH_EVERY", "0"),
    "adaptive_entropy": os.environ.get("ADAPTIVE_ENTROPY", "0"),
    "ent_disc": os.environ.get("ENT_DISC", "0.0004"),
    "ent_call": os.environ.get("ENT_CALL", "0.0004"),
    "ent_riichi": os.environ.get("ENT_RIICHI", "0.0006"),
    "ent_kan": os.environ.get("ENT_KAN", "0.0002"),
    "critic_lr": os.environ.get("CRITIC_LR", "4.0e-5"),
    "critic_min_lr": os.environ.get("CRITIC_MIN_LR", "2.0e-5"),
    "critic_steps": os.environ.get("CRITIC_STEPS", "72"),
    "critic_replay_gens": os.environ.get("CRITIC_REPLAY_GENS", "5"),
    "critic_wd": os.environ.get("CRITIC_WD", "0.03"),
    "w_hl21": os.environ.get("W_HL21", "0.15"),
    "gpus": gpus,
    "topo": topo,
    "slurm_out": f"{os.path.dirname(meta_path)}/slurm.{job_id}.stage2.out",
    "slurm_err": f"{os.path.dirname(meta_path)}/slurm.{job_id}.stage2.err",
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
                "index": int(parts[0]),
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
                "throttle_hex": hex(th_bits),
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

ENT_ARGS=(
    --ent-disc "${ENT_DISC}"
    --ent-call "${ENT_CALL}"
    --ent-riichi "${ENT_RIICHI}"
    --ent-kan "${ENT_KAN}"
)
if [[ "${ADAPTIVE_ENTROPY}" == "0" ]]; then
    ENT_ARGS+=(--no-adaptive-entropy)
else
    ENT_ARGS+=(--adaptive-entropy)
fi

# Canonical Stage-2 Frontier RL defaults (v71-master-plan.md §4 + ADR-024/025/026):
# TF32 training / FP32 eval, Cautious-AdamW (enc_lr=2.5e-5, scorer_lr=2.0e-5, beta2=0.95, wd=0.005),
# 3-phase lambda curriculum (ADR-024/026: Phase A 0..59 @ 3.0, Phase B 60..259 ramp 3.0->8.0, Phase C 260..1000 @ 8.0),
# 75% 4-cohort PFSP league, Form-B kyoku-truncated doubly-stochastic neural GRP (--grp-refresh-every 0, ADR-025),
# Dual-Anchor reverse KL, DAPO Clip-Higher [0.20, 0.28] + Dual-Clip 2.0, fixed low 4-cat win-masked entropy (ADR-026),
# C1 8-layer Privileged Critic (2-stage warmup, 3-gen FIFO replay, 144 steps/gen, Polyak EMA).
EXTRA_OPT_ARGS=()
if [[ -n "${LR}" ]]; then
    EXTRA_OPT_ARGS+=(--lr "${LR}")
fi
if [[ -n "${MIN_LR}" ]]; then
    EXTRA_OPT_ARGS+=(--min-lr "${MIN_LR}")
fi
if [[ -n "${KL_BC}" ]]; then
    EXTRA_OPT_ARGS+=(--kl-bc "${KL_BC}")
fi

"${BIN}" ppo --v71 "${IN_CKPT}" "${CKPT_DIR}/latest.safetensors" \
    --gpus "${NGPUS}" \
    --anchor-ckpt "${ANCHOR_CKPT}" \
    --best-out "${CKPT_DIR}/best.safetensors" \
    --league-dir "${LEAGUE_DIR}" \
    --tables "${ROOT}/assets/mahcu_assets" \
    --grp "${ROOT}/assets/grp_v71.bin" \
    --val-bc-dir "${WORK}/data" \
    --val-bc-dirs tenhou-houou-2026 \
    --val-bc-manifest "${WORK}/manifest_val2026.tsv" \
    --val-bc-every 25 \
    --precision "${PRECISION}" \
    --eval-precision "${EVAL_PRECISION}" \
    "${EXTRA_OPT_ARGS[@]}" \
    --optimizer cautious_adamw \
    --games "${GAMES}" \
    --generations "${GENS}" \
    --total-generations "${TOTAL_GENS}" \
    --phase-a-gens "${PHASE_A_GENS}" \
    --phase-b-gens "${PHASE_B_GENS}" \
    --lambda-p1 "${LAMBDA_P1}" \
    --lambda-p2 "${LAMBDA_P2}" \
    --lambda-p3 "${LAMBDA_P3}" \
    --lambda-lg-p3 "${LAMBDA_LG_P3}" \
    "${ENT_ARGS[@]}" \
    --epochs 1 \
    --minibatch "${MB}" \
    --grad-accum "${GA}" \
    --warmup-steps 100 \
    --critic-warmup 2 \
    --critic-lr "${CRITIC_LR}" \
    --critic-min-lr "${CRITIC_MIN_LR}" \
    --critic-wd "${CRITIC_WD}" \
    --w-hl21 "${W_HL21}" \
    --critic-replay-gens "${CRITIC_REPLAY_GENS}" \
    --critic-steps "${CRITIC_STEPS}" \
    --crn-group 4 \
    --league-frac 0.75 \
    --league-sub-cohorts 4 \
    --grp-refresh-every "${GRP_REFRESH_EVERY}" \
    --snapshot-every 10 \
    --save-every 5 \
    --eval-every 10 \
    --eval-tier1-blocks 256 \
    --eval-tier2-blocks 1024 \
    --eval-tier2-every 50 \
    --eval-cohort-blocks 64 \
    --seed "${SEED}" \
    "${RESUME_ARGS[@]}" \
    --telemetry \
    >> "${RUN_DIR}/metrics.jsonl" &
TRAIN_PID=$!
echo "${TRAIN_PID}" > "${RUN_DIR}/train.pid"
wait "${TRAIN_PID}"
