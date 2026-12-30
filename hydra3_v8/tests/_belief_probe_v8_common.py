"""Pure-CPU unit tests for Breakthrough #1: Frozen-Trunk 3-Arm Belief Probe (34-Logit NWM)."""

from __future__ import annotations

import importlib
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

jax = importlib.import_module("jax")
jnp = importlib.import_module("jax.numpy")
np = importlib.import_module("numpy")
rt = importlib.import_module("hydra3_v8._runtime")
_mod = importlib.import_module("hydra3_v8.train_belief_probe_v8")
B1_KEYS = _mod.B1_KEYS
B2_KEYS = _mod.B2_KEYS
BELIEF_KEYS = _mod.BELIEF_KEYS
TENPAI_STRATA = _mod.TENPAI_STRATA
TIER_INIT_BIAS = _mod.TIER_INIT_BIAS
TIER_KEYS = _mod.TIER_KEYS
BeliefProbeEvalAccum = _mod.BeliefProbeEvalAccum
TierHeadEvalAccum = _mod.TierHeadEvalAccum
TierStatsAccum = _mod.TierStatsAccum
_atomic_write_json = _mod._atomic_write_json
_belief_heads_fwd = _mod._belief_heads_fwd
_MultiPolicyStream = _mod._MultiPolicyStream
b1_kl_loss = _mod.b1_kl_loss
bce_belief_loss = _mod.bce_belief_loss
bce_tenpai_and_cond_from_logits = _mod.bce_tenpai_and_cond_from_logits
build_arg_parser = _mod.build_arg_parser
build_persistent_lane_policy_table = _mod.build_persistent_lane_policy_table
compute_tenpai_wait_metrics = _mod.compute_tenpai_wait_metrics
compute_tier_head_metrics = _mod.compute_tier_head_metrics
cosine_lr = _mod.cosine_lr
expected_ron_pts_from_tier_probs = _mod.expected_ron_pts_from_tier_probs
extract_opp_meld_and_riichi_np = _mod.extract_opp_meld_and_riichi_np
format_calibration_summary = _mod.format_calibration_summary
hash_non_belief_params = _mod.hash_non_belief_params
init_probe_opt_state = _mod.init_probe_opt_state
init_tier_head_params = _mod.init_tier_head_params
nwm_loss_from_logits = _mod.nwm_loss_from_logits
nwm_probs_from_logits = _mod.nwm_probs_from_logits
nwm_target_from_wait_bits = _mod.nwm_target_from_wait_bits
probe_train_step_on_enc = _mod.probe_train_step_on_enc
read_safetensors_meta_and_tensors = _mod.read_safetensors_meta_and_tensors
save_probe_checkpoints = _mod.save_probe_checkpoints
save_tier_probe_checkpoint = _mod.save_tier_probe_checkpoint
tier_anchored_ce_loss = _mod.tier_anchored_ce_loss
tier_head_forward = _mod.tier_head_forward
tier_probs_from_logits = _mod.tier_probs_from_logits
tier_train_step_on_enc = _mod.tier_train_step_on_enc
u64_to_u32_pair_np = _mod.u64_to_u32_pair_np
validate_probe_seeds = _mod.validate_probe_seeds


def _bitmask(*faces: int) -> np.uint64:
    m = np.uint64(0)
    for f in faces:
        m |= np.uint64(1) << np.uint64(f)
    return m


def _assert_raises(exc_type: type[BaseException], match: str, fn, *args, **kw) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _init_5m_or_mock_actor(seed: int = 19) -> tuple[dict[str, jax.Array], object | None, int]:
    """Build real `5m_clean` actor when `safetensors` is installed, else mock `W=256` params."""
    try:
        from hydra3_tpu import config as tcfg
        from hydra3_tpu import safetensors_io as st_io

        cfg = tcfg.V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False, wire_version=6)
        return st_io.init_model_params(cfg, seed=seed), cfg, int(cfg.width)
    except ImportError:
        rng = np.random.default_rng(seed)
        w = 256
        params = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.05, (w, 128)), jnp.float32),
            "stem.gamma": jnp.ones((w,), jnp.float32),
            "layers.0.w_o": jnp.asarray(rng.normal(0.0, 0.05, (w, w)), jnp.float32),
            "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.02, (w,)), jnp.float32),
            "belief.w_b1_seat": jnp.asarray(rng.normal(0.0, 0.05, (128, w)), jnp.float32),
            "belief.w_b1_tile": jnp.asarray(rng.normal(0.0, 0.05, (128, w)), jnp.float32),
            "belief.w_b1_red5": jnp.asarray(rng.normal(0.0, 0.05, (384, w)), jnp.float32),
            "belief.b1_bias": jnp.zeros((4, 37), jnp.float32),
            "belief.w_b2_wait": jnp.asarray(rng.normal(0.0, 0.05, (3, w)), jnp.float32),
            "belief.b_b2_wait": jnp.zeros((3,), jnp.float32),
            "belief.w_b2_danger": jnp.asarray(rng.normal(0.0, 0.05, (3, w)), jnp.float32),
            "belief.b_b2_danger": jnp.zeros((3,), jnp.float32),
        }
        return params, None, w


def _make_synthetic_probe_batch(
    rng: np.random.Generator, batch_size: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic `enc [B, 39, W]` with correlated multi-wait vs single-wait regimes."""
    enc = rng.normal(0.0, 0.05, size=(batch_size, 39, width)).astype(np.float32)
    b2w = np.zeros((batch_size, 3), dtype=np.uint64)
    b2d = np.zeros((batch_size, 3), dtype=np.uint64)
    mc = np.zeros((batch_size, 3), dtype=np.int32)
    rii = np.zeros((batch_size, 3), dtype=np.bool_)
    b1 = np.zeros((batch_size, 4, 37), dtype=np.uint8)
    b1[:, 3, :34] = 2

    # 3 distinct signal prototypes per opponent embedded cleanly in tile tokens 0..33:
    # - Regime 0 (m=2): 25% ready on 4 correlated waits -> BCE noisy-OR overestimates (0.684)!
    # - Regime 1 (m=0, non-riichi): 35% ready on 1 wait, 65% empty.
    # - Regime 2 (m=0, riichi): 100% ready on 2 waits.
    for b in range(batch_size):
        reg = b % 3
        for o in range(3):
            base_c = o * 8
            if reg == 0:
                mc[b, o] = 2
                faces = [o * 4 + j for j in range(4)]
                for f in faces:
                    enc[b, f, base_c + 0] = 2.0
                if rng.random() < 0.25:
                    b2w[b, o] = _bitmask(*faces)
                    b2d[b, o] = _bitmask(faces[0], faces[1])
            elif reg == 1:
                mc[b, o] = 0
                f1 = 16 + o * 2
                enc[b, f1, base_c + 1] = 2.0
                if rng.random() < 0.35:
                    b2w[b, o] = _bitmask(f1)
                    b2d[b, o] = _bitmask(f1)
            else:
                mc[b, o] = 0
                rii[b, o] = True
                f2a, f2b = 24 + o * 3, 25 + o * 3
                enc[b, f2a, base_c + 2] = 2.0
                enc[b, f2b, base_c + 2] = 2.0
                b2w[b, o] = _bitmask(f2a, f2b)
                b2d[b, o] = _bitmask(f2a, f2b)
    return enc, b1, b2w, b2d, mc, rii


def _make_report2_wait_value_batch(
    rng: np.random.Generator, batch_size: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic Report #2 sec.4 wait-value correlation: identical binary danger, 6x opposite payout.

    Faces 3m (2) and 7m (6) have identical conditional binary danger `p_danger = 0.92`, while
    Regime A assigns `3m -> Tier 3 (8,000 pts)` & `7m -> Tier 1 (1,300 pts)` and Regime B flips
    them (`3m -> Tier 1 (1,300 pts)` & `7m -> Tier 3 (8,000 pts)`). Face 3p (11) carries Tier 2
    (`5,200 pts`) at `p = 0.25` so all 4 classes {0, 1, 2, 3} are trained and evaluated.
    """
    enc = rng.normal(0.0, 0.03, size=(batch_size, 39, width)).astype(np.float32)
    ron_tier = np.zeros((batch_size, 3, 34), dtype=np.uint8)
    ron_pts = np.zeros((batch_size, 3, 34), dtype=np.float32)
    b2d = np.zeros((batch_size, 3), dtype=np.uint64)
    true_pd = np.zeros((batch_size, 3, 34), dtype=np.float32)

    f_3m, f_7m, f_3p = 2, 6, 11
    for b in range(batch_size):
        reg_a = (b % 2) == 0
        for o in range(3):
            base_c = o * 8
            hi_f, lo_f = (f_3m, f_7m) if reg_a else (f_7m, f_3m)
            # Tile-specific linear features encoding high-value (8000) vs low-value (1300) wait.
            enc[b, hi_f, base_c + 0] = 2.5
            enc[b, lo_f, base_c + 1] = 2.5
            enc[b, f_3p, base_c + 2] = 2.0
            true_pd[b, o, hi_f] = 0.92
            true_pd[b, o, lo_f] = 0.92
            true_pd[b, o, f_3p] = 0.25

            dmask = np.uint64(0)
            if rng.random() < 0.92:
                ron_tier[b, o, hi_f] = 3
                ron_pts[b, o, hi_f] = 8000.0
                dmask |= _bitmask(hi_f)
            if rng.random() < 0.92:
                ron_tier[b, o, lo_f] = 1
                ron_pts[b, o, lo_f] = 1300.0
                dmask |= _bitmask(lo_f)
            if rng.random() < 0.25:
                ron_tier[b, o, f_3p] = 2
                ron_pts[b, o, f_3p] = 5200.0
                dmask |= _bitmask(f_3p)
            b2d[b, o] = dmask
    return enc, ron_tier, ron_pts, b2d, true_pd


__all__ = [
    "B1_KEYS",
    "B2_KEYS",
    "BELIEF_KEYS",
    "TENPAI_STRATA",
    "TIER_INIT_BIAS",
    "TIER_KEYS",
    "_REPO_ROOT",
    "Any",
    "BeliefProbeEvalAccum",
    "Path",
    "TierHeadEvalAccum",
    "TierStatsAccum",
    "_MultiPolicyStream",
    "_assert_raises",
    "_atomic_write_json",
    "_belief_heads_fwd",
    "_bitmask",
    "_init_5m_or_mock_actor",
    "_make_report2_wait_value_batch",
    "_make_synthetic_probe_batch",
    "_p",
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
    "jax",
    "jnp",
    "math",
    "np",
    "nwm_loss_from_logits",
    "nwm_probs_from_logits",
    "nwm_target_from_wait_bits",
    "os",
    "probe_train_step_on_enc",
    "read_safetensors_meta_and_tensors",
    "rt",
    "save_probe_checkpoints",
    "save_tier_probe_checkpoint",
    "sys",
    "tempfile",
    "tier_anchored_ce_loss",
    "tier_head_forward",
    "tier_probs_from_logits",
    "tier_train_step_on_enc",
    "u64_to_u32_pair_np",
    "validate_probe_seeds",
]
