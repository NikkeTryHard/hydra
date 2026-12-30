"""Breakthrough #1: Frozen-Trunk 3-Arm Belief Probe (Control vs BCE vs 34-Logit NWM)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CUR = os.environ.get("LIBTPU_INIT_ARGS", "")
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hydra3_tpu.runtime_env import configure_tpu_runtime_env

configure_tpu_runtime_env()

from hydra3_v8.belief.probe_data import (
    _atomic_write_json,
    _BatchBuf,
    _write_safetensors_atomic,
    build_persistent_lane_policy_table,
    extract_opp_meld_and_riichi_np,
    hash_non_belief_params,
    read_safetensors_meta_and_tensors,
    save_probe_checkpoints,
    save_tier_probe_checkpoint,
    validate_probe_seeds,
)
from hydra3_v8.belief.probe_eval import (
    BeliefProbeEvalAccum,
    TierHeadEvalAccum,
    _act_jit,
    _eval_batch,
    _eval_ood_ext,
    _fwd,
    _MultiPolicyStream,
    _stage,
    compute_tenpai_wait_metrics,
    compute_tier_head_metrics,
    format_calibration_summary,
)
from hydra3_v8.belief.probe_model import (
    _ARMS,
    _BELIEF_RANK,
    _OOD_TYPES,
    _TIER_ARM,
    B1_KEYS,
    B2_KEYS,
    BELIEF_KEYS,
    DEFAULT_TIER_MEAN_PTS,
    FORBIDDEN_EVAL_SEEDS,
    TENPAI_STRATA,
    TIER_INIT_BIAS,
    TIER_KEYS,
    ParamsDict,
    _belief_heads_fwd,
    _unpack_bits,
    b1_kl_loss,
    bce_belief_loss,
    bce_tenpai_and_cond_from_logits,
    expected_ron_pts_from_tier_probs,
    init_tier_head_params,
    nwm_loss_from_logits,
    nwm_probs_from_logits,
    nwm_target_from_wait_bits,
    tier_anchored_ce_loss,
    tier_head_forward,
    tier_probs_from_logits,
    u64_to_u32_pair_np,
)
from hydra3_v8.belief.probe_train import (
    ProbeOptState,
    TierStatsAccum,
    build_arg_parser,
    cosine_lr,
    init_probe_opt_state,
    main,
    probe_train_step_on_enc,
    run_belief_probe,
    tier_train_step_on_enc,
)

__all__ = [
    "B1_KEYS",
    "B2_KEYS",
    "BELIEF_KEYS",
    "DEFAULT_TIER_MEAN_PTS",
    "FORBIDDEN_EVAL_SEEDS",
    "TENPAI_STRATA",
    "TIER_INIT_BIAS",
    "TIER_KEYS",
    "_ARMS",
    "_BELIEF_RANK",
    "_CUR",
    "_OOD_TYPES",
    "_TIER_ARM",
    "BeliefProbeEvalAccum",
    "ParamsDict",
    "ProbeOptState",
    "TierHeadEvalAccum",
    "TierStatsAccum",
    "_BatchBuf",
    "_MultiPolicyStream",
    "_act_jit",
    "_atomic_write_json",
    "_belief_heads_fwd",
    "_eval_batch",
    "_eval_ood_ext",
    "_fwd",
    "_stage",
    "_unpack_bits",
    "_write_safetensors_atomic",
    "b1_kl_loss",
    "bce_belief_loss",
    "bce_tenpai_and_cond_from_logits",
    "build_arg_parser",
    "build_persistent_lane_policy_table",
    "compute_tenpai_wait_metrics",
    "compute_tier_head_metrics",
    "cosine_lr",
    "expected_ron_pts_from_tier_probs",
    "extract_opp_meld_and_riichi_np",
    "format_calibration_summary",
    "hash_non_belief_params",
    "init_probe_opt_state",
    "init_tier_head_params",
    "main",
    "nwm_loss_from_logits",
    "nwm_probs_from_logits",
    "nwm_target_from_wait_bits",
    "probe_train_step_on_enc",
    "read_safetensors_meta_and_tensors",
    "run_belief_probe",
    "save_probe_checkpoints",
    "save_tier_probe_checkpoint",
    "tier_anchored_ce_loss",
    "tier_head_forward",
    "tier_probs_from_logits",
    "tier_train_step_on_enc",
    "u64_to_u32_pair_np",
    "validate_probe_seeds",
]

if __name__ == "__main__":
    raise SystemExit(main())
