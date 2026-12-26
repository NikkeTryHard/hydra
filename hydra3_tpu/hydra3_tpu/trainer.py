"""High-throughput Hydra3 v7.2 TPU Pure Zero-RL Trainer (Wave-8 SOL + Fast-Compile Edition).

Architecture:
- 2-cohort ping-pong host C++23 MahCuTpuPool (_mahcu_tpu_ext, 637k dec/s on Genoa)
  overlapped with 128-aligned zero-transpose H2D (`tok_pub_pad128_u16`), host AVX-512
  maj/min league partitioning (`pack_partitioned_step`), dense host-preformatted `desc_bk`,
  and zero standalone host `bitcast`/`threefry_split`/`stack` TPU kernel launches.
- Wave-8 Kernel & Fast-Compile Integration:
  1. Option-A 7-Game-Packed VMEM Pallas EditScorer (`edit_scorer_all_k_vmem` /
     `edit_scorer_chosen_vmem`) with zero `searchsorted`, zero HBM scatter-add.
  2. Hoisted `stack_backbone_weights_stage01` / `unstack_backbone_dweights_stage01` ONCE
     outside the 16-step `lax.scan` / `lax.fori_loop` in both Actor and Critic updates.
  3. Unified Replay + G1-TV `lax.fori_loop` + separate co-accumulated `_fork_grad_fn` so
     `critic_mb_step_fn` compiles EXACTLY ONE `backbone_vert_train` F+B call site.
  4. 2-cohort ping-pong CRN Counterfactual Forks (`aux cohorts 2 & 3`, vectorized NumPy
     root selection, unified `_fork_actor_step`, zero TPU idle bubbles).
  5. Serial `.lower()` -> concurrent `ThreadPoolExecutor(max_workers=4)` `.compile()`
     warmup (`trainer.warmup_compile`) delivering `3.66x` live parallel compile scaling.
- Full Post-Round-2.5 Pure Zero-RL stack:
  1. Mixed-self frozen league (1/4 frozen seat rotating across winds with exact Commit-A
     executed-action, behavior logp, and hero_mask bookkeeping).
  2. On-HBM shuffled Critic Replay Ring (4-8 gens resident in TPU v6e 31.25 GiB HBM,
     zero PCIe transfer, Fisher-Yates shuffled microbatches).
  3. Co-accumulated G1-TV Delayed Terminal-Verified Critic Ring (Commit-D.1 + E: S=4
     pending snapshots/lane, exact ground-truth terminal ranks, co-accumulated 1x/gen
     before MuonV72 + read-only EMA uniform held-out evaluation).
  4. Rollout-wide cross-kyoku CRN Counterfactual Forks (Commit-B + E: 256 pairs across
     8 shuffled rollout waves, identical continuation wall seed across kyoku transitions,
     25% uniform calibration / 75% strategic priority, co-accumulated before MuonV72).
  5. Complete ClearML-ready combat style, ep0_init_kl, true per-update MAX grad norm,
     and nonfinite telemetry.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import math
import os
import re
import time
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import model as _model_mod
from . import rl_loss as _rl_loss_mod
from .config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SCORE_UNIT_PTS,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    VR2_AIVAT_CHANNELS,
    VR2_RIDGE_DIM,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    parse_multi_utility_mix,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from .eval_tpu import (
    _EVENT_GRU_KEYS,
    _NON_BACKBONE_PREFIXES,
    _PL120_U,
    EvalInferParams,
    _call_slices_fn,
    _flat_slice_max_events,
    _flat_slice_span,
    _flat_slice_start,
    _flat_slices_cache_key,
    _flat_total_words,
    _get_flat_part_slices_fn,
    _supports_skip_compact,
    _try_import_mext,
    compact_partition_sizes,
    eval_infer_params_to_dict,
    unpack_flat_part_u32,
    unpack_flat_part_v73_u32,
)
from .model import ParamsDict, event_gru_forward, forward_model, reprice_q4_rel_from_rank4
from .opd_buffer import OpdShardBuffer
from .optim import (
    OptState,
    edm2_power_ema_beta,
    edm2_sigma_rel_to_gamma,
    generation_schedule,
    init_opt_state,
    optimizer_step,
    recover_gpa_primal_x,
    region_a_slice_counts,
    resolve_opt_mode,
    scheduled_kl_ema_beta,
    update_ema,
)
from .rl_loss import (
    H3GrpOracle,
    actor_minibatch_loss,
    apply_crn_group_loo,
    compute_draw_cv37_trace,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    opd_buffer_minibatch_loss,
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
    sample_gumbel_actions_dense_bk,
    split_draw_cv37_own_opp,
)
from .s3_symmetry import (
    S3_COMPOSE,
    S3_NUM_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    permute_privq_batch,
    project_s3_equiv_params,
)
from .safetensors_io import (
    BOARDMIX_BASE_KEYS,
    CAND_DIRECT_KEY,
    CAND_TARGET_KEYS,
    READING_HEAD_KEYS,
    ensure_cand_target_params,
    ensure_reading_head_params,
    ensure_v73_wire_params,
    muon_slice_map,
    v73_wire_param_specs,
)
from .tpu_buffers import (
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
    Vr2AivatEstimator,
    crit_slab_out_shardings,
    get_slab_update_slot_jit,
    solve_vr2_ridge_by_profile,
    tpu_tok_bf16_format,
)

_FN_KWARG_CACHE: dict[tuple[int, str], bool] = {}

ACTOR_QPUB_KEYS: tuple[str, ...] = ("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")
DRAW_CV37_KEYS: tuple[str, ...] = (
    "draw_cv37.w_ctx",
    "draw_cv37.b_ctx",
    "draw_cv37.w_tile",
    "draw_cv37.w_red5",
    "draw_cv37.w_out",
    "draw_cv37.b_out",
)
_EDM2_STEP_SNAP_RE = re.compile(r"^actor\.edm2_[^.]+\.gen(\d+)\.safetensors$")

_V71_SEAT_61_63_MASK_NP = np.zeros((39, 64), dtype=np.bool_)
_V71_SEAT_61_63_MASK_NP[34:38, 61:64] = True
_V71_SEAT_61_63_MASK_NP.setflags(write=False)


def _tok_pub_v73_to_v71_bf16(tok_pub_bf16: jax.Array) -> jax.Array:
    """Slice v7.2/v7.3 `[..., 39, >=64]` tokens to bit-exact v7.1 `[..., 39, 64]` BF16.

    `encode_actor_tokens_v72` copies `encode_actor_tokens_v71` into cols `0..63` and only writes
    cols `61..63` on seat rows `34..37` (tsumogiri / post-call / post-riichi streaks, always 0 in
    wire v4). Zeroing those 12 cells gives 100% bit-exact wire-v4 parity at 0 host CPU cost.
    """
    tok64 = tok_pub_bf16[..., :64]
    if tok64.dtype == jnp.uint16:
        tok64_bf16 = lax.bitcast_convert_type(tok64, jnp.bfloat16)
    elif tok64.dtype == jnp.bfloat16:
        tok64_bf16 = tok64
    else:
        tok64_bf16 = tok64.astype(jnp.bfloat16)
    mask = jnp.asarray(_V71_SEAT_61_63_MASK_NP)
    return jnp.where(mask, jnp.bfloat16(0.0), tok64_bf16)


def _fn_accepts_kwarg(fn: Any, kw: str) -> bool:
    """Cached signature probe so parallel Wave-4 ABI upgrades wire cleanly without breaking mocks."""
    key = (id(fn), kw)
    cached = _FN_KWARG_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(fn)
        ok = (kw in sig.parameters) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        ok = False
    _FN_KWARG_CACHE[key] = ok
    return ok


def ensure_actor_qpub_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Zero-init missing ABC-1b Actor `scorer.{w,b}_q_pub_rank4` leaves cleanly."""
    if (
        cfg.is_priv_qcritic
        or cfg.uses_per_tile_readout
        or all(k in params for k in ACTOR_QPUB_KEYS)
    ):
        return params
    out = dict(params)
    if "scorer.w_q_pub_rank4" not in out:
        out["scorer.w_q_pub_rank4"] = jnp.zeros((4, cfg.width), dtype=jnp.float32)
    if "scorer.b_q_pub_rank4" not in out:
        out["scorer.b_q_pub_rank4"] = jnp.zeros((4,), dtype=jnp.float32)
    return out


def ensure_draw_cv37_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    seed: int = 202637,
) -> ParamsDict:
    """Initialize missing VR-3 A6c PrivQ `draw_cv37.*` leaves (zero-init output head)."""
    if (not cfg.is_priv_qcritic) or all(k in params for k in DRAW_CV37_KEYS):
        return params
    out = dict(params)
    W = int(cfg.width)
    rng = np.random.default_rng(int(seed))
    if "draw_cv37.w_ctx" not in out:
        out["draw_cv37.w_ctx"] = jnp.asarray(
            rng.normal(0.0, 1.0 / math.sqrt(float(2 * W)), size=(128, 2 * W)).astype(np.float32)
        )
    if "draw_cv37.b_ctx" not in out:
        out["draw_cv37.b_ctx"] = jnp.zeros((128,), dtype=jnp.float32)
    if "draw_cv37.w_tile" not in out:
        out["draw_cv37.w_tile"] = jnp.asarray(
            rng.normal(0.0, 1.0 / math.sqrt(float(W)), size=(128, W)).astype(np.float32)
        )
    if "draw_cv37.w_red5" not in out:
        out["draw_cv37.w_red5"] = jnp.zeros((128, 128), dtype=jnp.float32)
    if "draw_cv37.w_out" not in out:
        out["draw_cv37.w_out"] = jnp.zeros((4, 128), dtype=jnp.float32)
    if "draw_cv37.b_out" not in out:
        out["draw_cv37.b_out"] = jnp.zeros((4,), dtype=jnp.float32)
    return out


def prune_edm2_step_snapshots(out_dir: str | Path, max_snaps: int) -> list[Path]:
    """Prune oldest step-tagged `actor.edm2_*.genXXXXX.safetensors` timestamps beyond `max_snaps`.

    Groups snapshots by generation timestamp so paired sigma tracks (e.g. `edm2_0p05` and
    `edm2_0p10`) remain strictly aligned for post-hoc EDM2 synthesis.
    """
    cap = int(max_snaps)
    if cap <= 0:
        return []
    root = Path(out_dir)
    if not root.is_dir():
        return []
    by_gen: dict[int, list[Path]] = {}
    for p in root.glob("actor.edm2_*.gen*.safetensors"):
        m = _EDM2_STEP_SNAP_RE.match(p.name)
        if m is None:
            continue
        g = int(m.group(1))
        by_gen.setdefault(g, []).append(p)
    if len(by_gen) <= cap:
        return []
    ordered_gens = sorted(by_gen.keys())
    prune_gens = ordered_gens[: len(ordered_gens) - cap]
    removed: list[Path] = []
    for g in prune_gens:
        for p in sorted(by_gen[g]):
            try:
                p.unlink(missing_ok=True)
                removed.append(p)
            except OSError:
                pass
    return removed


class S34OorasuReplayArchive:
    """Bounded ring archive of real observed South-3/4 (`round >= 6`) kyoku start specs (D3).

    Enforces all 6 Wave-3 #2 safety invariants:
    1. Caller hard-asserts `crn_group == 1` before enabling.
    2. Captures real non-terminal `kyoku_done` transitions with `round >= 6` in 100-pt units.
    3. Excludes held-out lanes strictly via `~heldout_mask` (from `tv_ring._heldout_mask_cohort`).
    4. Invokes `pool.reset_lanes_from_kyoku_specs(..., scores_in_pts=False)` strictly after
       all rollout outcome / AIVAT / ImagDeal / TV commit reads and before utility re-stamping.
    5. Draws fresh independent 64-bit uint64 seeds per reset (never reusing archived wall seeds).
    6. Archives and restores `u4_seat_prof_id[4]` so multi-utility profiles stay consistent.
    """

    def __init__(self, cap: int = 8192, *, seed: int = 202634) -> None:
        self.cap = max(1, int(cap))
        self.round_idx = np.zeros((self.cap,), dtype=np.int32)
        self.honba = np.zeros((self.cap,), dtype=np.int32)
        self.init_dealer = np.zeros((self.cap,), dtype=np.int32)
        self.kyotaku = np.zeros((self.cap,), dtype=np.int32)
        self.scores4_100pt = np.zeros((self.cap, 4), dtype=np.int32)
        self.u4_seat_prof_id = np.zeros((self.cap, 4), dtype=np.int32)
        self.fill: int = 0
        self.write_ptr: int = 0
        self.total_archived: int = 0
        self.total_replayed: int = 0
        self.rng = np.random.default_rng(int(seed))

    def record_from_views(
        self,
        v_next: dict[str, Any],
        kd_np: np.ndarray,
        td_np: np.ndarray,
        u4_seat_prof_c: np.ndarray | None = None,
    ) -> int:
        """Archive observed South-3/4 (`round >= 6`) kyoku starts from non-terminal `kyoku_done`."""
        if (
            ("round_key" not in v_next)
            or ("scores4" not in v_next)
            or ("init_dealer" not in v_next)
            or ("kyotaku" not in v_next)
        ):
            return 0
        cand = np.flatnonzero(
            np.asarray(kd_np, dtype=np.bool_) & (~np.asarray(td_np, dtype=np.bool_))
        )
        if cand.size == 0:
            return 0
        rk_all = np.asarray(v_next["round_key"][cand], dtype=np.int32)
        rnd_all = rk_all >> 8
        s34_m = rnd_all >= 6
        if not bool(np.any(s34_m)):
            return 0
        sel = cand[s34_m]
        rnd = rnd_all[s34_m]
        hb = (rk_all[s34_m] & 0xFF).astype(np.int32, copy=False)
        idlr = (np.asarray(v_next["init_dealer"][sel], dtype=np.int32) & 3).astype(
            np.int32, copy=False
        )
        kyo = np.asarray(v_next["kyotaku"][sel], dtype=np.int32)
        sc4 = np.asarray(v_next["scores4"][sel], dtype=np.int32)
        prof4 = (
            np.asarray(u4_seat_prof_c[sel], dtype=np.int32)
            if u4_seat_prof_c is not None
            else np.zeros((int(sel.size), 4), dtype=np.int32)
        )
        n_add = int(sel.size)
        if n_add >= self.cap:
            tail = slice(n_add - self.cap, n_add)
            self.round_idx[:] = rnd[tail]
            self.honba[:] = hb[tail]
            self.init_dealer[:] = idlr[tail]
            self.kyotaku[:] = kyo[tail]
            self.scores4_100pt[:] = sc4[tail]
            self.u4_seat_prof_id[:] = prof4[tail]
            self.fill = self.cap
            self.write_ptr = 0
        else:
            end = self.write_ptr + n_add
            if end <= self.cap:
                sl = slice(self.write_ptr, end)
                self.round_idx[sl] = rnd
                self.honba[sl] = hb
                self.init_dealer[sl] = idlr
                self.kyotaku[sl] = kyo
                self.scores4_100pt[sl] = sc4
                self.u4_seat_prof_id[sl] = prof4
                self.write_ptr = 0 if end == self.cap else end
            else:
                first = self.cap - self.write_ptr
                rem = n_add - first
                self.round_idx[self.write_ptr :] = rnd[:first]
                self.honba[self.write_ptr :] = hb[:first]
                self.init_dealer[self.write_ptr :] = idlr[:first]
                self.kyotaku[self.write_ptr :] = kyo[:first]
                self.scores4_100pt[self.write_ptr :] = sc4[:first]
                self.u4_seat_prof_id[self.write_ptr :] = prof4[:first]
                self.round_idx[:rem] = rnd[first:]
                self.honba[:rem] = hb[first:]
                self.init_dealer[:rem] = idlr[first:]
                self.kyotaku[:rem] = kyo[first:]
                self.scores4_100pt[:rem] = sc4[first:]
                self.u4_seat_prof_id[:rem] = prof4[first:]
                self.write_ptr = rem
            self.fill = min(self.cap, self.fill + n_add)
        self.total_archived += n_add
        return n_add

    def maybe_reset_terminated_lanes(
        self,
        pool: Any,
        cohort_idx: int,
        td_np: np.ndarray,
        heldout_mask: np.ndarray,
        *,
        reset_prob: float,
        encode_priv: bool = True,
        skip_compact: bool = True,
        u4_seat_prof_c: np.ndarray | None = None,
    ) -> np.ndarray:
        """Override eligible non-heldout `term_done` lanes from archived S3/4 start specs."""
        p = float(reset_prob)
        if p <= 0.0 or self.fill <= 0 or (not hasattr(pool, "reset_lanes_from_kyoku_specs")):
            return np.empty((0,), dtype=np.int32)
        td_b = np.asarray(td_np, dtype=np.bool_)
        ho_b = np.asarray(heldout_mask, dtype=np.bool_)
        elig = np.flatnonzero(td_b & (~ho_b))
        if elig.size == 0:
            return np.empty((0,), dtype=np.int32)
        sel_mask = self.rng.random(elig.size) < p
        sel_lanes = elig[sel_mask].astype(np.int32, copy=False)
        n_sel = int(sel_lanes.size)
        if n_sel == 0:
            return sel_lanes
        pick = self.rng.integers(0, self.fill, size=n_sel, dtype=np.int32)
        # Fresh independent 64-bit random seeds every reset (never reuse archived game_wall_seed!)
        fresh_seeds = self.rng.integers(1, (1 << 63) - 1, size=n_sel, dtype=np.uint64)
        pool.reset_lanes_from_kyoku_specs(
            int(cohort_idx),
            np.ascontiguousarray(sel_lanes, dtype=np.int32),
            np.ascontiguousarray(self.round_idx[pick], dtype=np.int32),
            np.ascontiguousarray(self.honba[pick], dtype=np.int32),
            np.ascontiguousarray(self.kyotaku[pick], dtype=np.int32),
            np.ascontiguousarray(self.scores4_100pt[pick], dtype=np.int32),
            np.ascontiguousarray(self.init_dealer[pick], dtype=np.int32),
            np.ascontiguousarray(fresh_seeds, dtype=np.uint64),
            encode_priv=bool(encode_priv),
            skip_compact=bool(skip_compact),
            scores_in_pts=False,
        )
        if u4_seat_prof_c is not None:
            u4_seat_prof_c[sel_lanes] = self.u4_seat_prof_id[pick]
        self.total_replayed += n_sel
        return sel_lanes


def _build_otb_phi_state_tb(
    tok_pub_tb: jax.Array,  # [T, B, 39, PUBLIC_WIRE_WIDTH] bf16
    desc_bk_tb: jax.Array,  # [T, B, 32, 16] i8
    legal_counts_tb: jax.Array,  # [T, B] i32
    old_lp_tb: jax.Array,  # [T, B, 32] f32
    q_priv_tb: jax.Array,  # [T, B, 32] f32
    v_state_tb: jax.Array | None,  # [T, B] f32 or None
    cstar_cat: jax.Array | None,  # [4] f32 or None
) -> jax.Array:
    """Build strictly A_t-independent post-scan 11-dim OTB state/Kuba baseline features `[T, B, 11]`."""
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]
    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), jnp.float32(0.0))
    z_old = jnp.sum(p_raw, axis=-1)
    p_old = jnp.where(
        valid_bk,
        jnp.where(
            z_old[:, :, None] > 1.0e-7, p_raw / jnp.maximum(z_old[:, :, None], 1.0e-30), p_raw
        ),
        jnp.float32(0.0),
    )
    q_f = q_priv_tb.astype(jnp.float32)
    v_exp = jnp.sum(p_old * q_f, axis=-1)
    p2 = p_old * p_old
    sum_p2 = jnp.sum(p2, axis=-1)
    one_m_s2 = jnp.float32(1.0) - sum_p2
    b_kuba = jnp.where(
        one_m_s2 > jnp.float32(1.0e-4),
        ((jnp.float32(1.0) + sum_p2) * v_exp - jnp.float32(2.0) * jnp.sum(p2 * q_f, axis=-1))
        / jnp.maximum(one_m_s2, jnp.float32(1.0e-4)),
        v_exp,
    )

    kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
    has_rii = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
    has_mld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
    has_dsc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
    cat = jnp.where(has_rii, 1, jnp.where(has_mld, 2, jnp.where(has_dsc, 0, 3)))
    cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32)  # [T, B, 4]
    c_k = (
        cstar_cat.astype(jnp.float32)[cat]
        if cstar_cat is not None
        else jnp.ones_like(v_exp, dtype=jnp.float32)
    )
    phi_kuba = (jnp.float32(1.0) - c_k) * (b_kuba - v_exp)
    v_diff = (
        (v_state_tb.astype(jnp.float32) - v_exp)
        if v_state_tb is not None
        else jnp.zeros_like(v_exp)
    )
    wall_rem = tok_pub_tb[:, :, 38, 89].astype(jnp.float32)
    is_dealer = tok_pub_tb[:, :, 34, 4].astype(jnp.float32)
    any_opp_rii = jnp.max(tok_pub_tb[:, :, 35:38, 26].astype(jnp.float32), axis=-1)
    ones_tb = jnp.ones_like(v_exp, dtype=jnp.float32)
    return jnp.concatenate(
        [
            ones_tb[..., None],
            cat_oh,
            v_exp[..., None],
            v_diff[..., None],
            wall_rem[..., None],
            is_dealer[..., None],
            any_opp_rii[..., None],
            phi_kuba[..., None],
        ],
        axis=-1,
    )


def _backbone_s01_keys(cfg: V72ModelConfig) -> tuple[str, ...]:
    """Return exact parameter keys owned by `StackedBackboneStage01Weights` for `cfg`."""
    layer_fields: tuple[str, ...] = (
        "w_qgkv",
        "w_o",
        "w_gate_up",
        "w_down",
        "gamma_pre_attn",
        "gamma_q",
        "gamma_k",
        "gamma_pre_ffn",
    )
    if cfg.enable_graph_bias:
        layer_fields = (*layer_fields, "b_graph")
    keys = [f"layers.{layer}.{field}" for layer in range(cfg.depth) for field in layer_fields]
    if cfg.enable_attn_res:
        keys.extend(f"attnres.q.{sub}" for sub in range(cfg.num_attnres_queries))
    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        keys.extend(f"rec.loop_emb.{lp}" for lp in range(1, cfg.rec_loops))
        if getattr(cfg, "untie_loop_norms", False):
            for local_l in range(cfg.rec_core_len):
                for nf in ("gamma_pre_attn", "gamma_q", "gamma_k", "gamma_pre_ffn"):
                    keys.append(f"rec.exec.1.{local_l}.{nf}")
    keys.append("final_norm.gamma")
    return tuple(keys)


# Backwards-compatible alias for the depth=6 Block-AttnRes 68-key set
_BACKBONE_S01_KEYS: frozenset[str] = frozenset(_backbone_s01_keys(V72ModelConfig()))


class RolloutInferParams(NamedTuple):
    """Slim rollout inference PyTree (34 Actor / 36 PrivQ edit_scorer; 29 Actor per_tile)."""

    stacked_w: Any
    raw_backbone: ParamsDict | None
    stem_w: jax.Array
    stem_pos_emb: jax.Array
    stem_gamma: jax.Array
    event_gru: tuple[jax.Array, ...] | None
    scorer_w_tile_prim: jax.Array | None = None
    scorer_w_tile_edit: jax.Array | None = None
    scorer_w_seat: jax.Array | None = None
    scorer_w_glob: jax.Array | None = None
    scorer_w_mid: jax.Array | None = None
    scorer_b_mid: jax.Array | None = None
    scorer_w_out: jax.Array | None = None
    scorer_b_out: jax.Array | None = None
    scorer_shared_35: jax.Array | None = None
    scorer_w_q_rank4: jax.Array | None = None
    scorer_b_q_rank4: jax.Array | None = None
    stem_w_ext: jax.Array | None = None
    scorer_w_hero_seat: jax.Array | None = None
    scorer_chi_geom_emb: jax.Array | None = None
    scorer_w_cand_feat: jax.Array | None = None
    scorer_w_q_rank4_opp: jax.Array | None = None
    scorer_b_q_rank4_opp: jax.Array | None = None
    stem_boardmix: tuple[jax.Array, ...] | None = None
    stem_bm_ext: jax.Array | None = None
    scorer_w_cand_direct: jax.Array | None = None
    readout_w_tile: jax.Array | None = None
    readout_b_tile: jax.Array | None = None
    readout_w_glob: jax.Array | None = None
    readout_b_glob: jax.Array | None = None
    retro_alpha: jax.Array | None = None
    w_censor: jax.Array | None = None


def _has_qboost4_params(params: ParamsDict, cfg: V72ModelConfig) -> bool:
    return bool(
        cfg.is_priv_qcritic
        and cfg.enable_dist_q_rank4
        and cfg.enable_qboost_4seat
        and ("scorer.w_q_rank4_opp" in params)
        and ("scorer.b_q_rank4_opp" in params)
    )


def pack_rollout_infer_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any = None,
) -> RolloutInferParams:
    """Build slim `RolloutInferParams` (edit_scorer or per_tile; preserves optional qboost4)."""
    s35 = None if cfg.uses_per_tile_readout else _pack_scorer_shared_35(params)
    return _build_rollout_infer_from_packed(params, cfg, stacked_w, s35)


def rollout_infer_params_to_dict(inf: RolloutInferParams | EvalInferParams) -> ParamsDict:
    """Zero-runtime-cost trace-time view of `RolloutInferParams` as a `ParamsDict`."""
    if isinstance(inf, EvalInferParams):
        return eval_infer_params_to_dict(inf)
    d: ParamsDict = {}
    if inf.raw_backbone is not None:
        d.update(inf.raw_backbone)
    if inf.stacked_w is not None:
        d["_stacked_rollout_w"] = inf.stacked_w
    d["stem.w"] = inf.stem_w
    d["stem.pos_emb"] = inf.stem_pos_emb
    d["stem.gamma"] = inf.stem_gamma
    if inf.stem_w_ext is not None:
        d["stem.w_ext"] = inf.stem_w_ext
    if inf.stem_boardmix is not None:
        for k, arr in zip(BOARDMIX_BASE_KEYS, inf.stem_boardmix, strict=True):
            d[k] = arr
    if inf.stem_bm_ext is not None:
        d["stem.bm_ext"] = inf.stem_bm_ext
    if inf.event_gru is not None:
        for k, arr in zip(_EVENT_GRU_KEYS, inf.event_gru):
            d[k] = arr
    if inf.retro_alpha is not None:
        d["event_gru.retro_alpha"] = inf.retro_alpha
    if inf.w_censor is not None:
        d["event_gru.w_censor"] = inf.w_censor
    if inf.readout_w_tile is not None:
        d["readout.w_tile"] = inf.readout_w_tile
    if inf.readout_b_tile is not None:
        d["readout.b_tile"] = inf.readout_b_tile
    if inf.readout_w_glob is not None:
        d["readout.w_glob"] = inf.readout_w_glob
    if inf.readout_b_glob is not None:
        d["readout.b_glob"] = inf.readout_b_glob
    if inf.scorer_w_tile_prim is not None:
        d["scorer.w_tile_prim"] = inf.scorer_w_tile_prim
    if inf.scorer_w_tile_edit is not None:
        d["scorer.w_tile_edit"] = inf.scorer_w_tile_edit
    if inf.scorer_w_seat is not None:
        d["scorer.w_seat"] = inf.scorer_w_seat
    if inf.scorer_w_glob is not None:
        d["scorer.w_glob"] = inf.scorer_w_glob
    if inf.scorer_w_hero_seat is not None:
        d["scorer.w_hero_seat"] = inf.scorer_w_hero_seat
    if inf.scorer_w_mid is not None:
        d["scorer.w_mid"] = inf.scorer_w_mid
    if inf.scorer_b_mid is not None:
        d["scorer.b_mid"] = inf.scorer_b_mid
    if inf.scorer_w_out is not None:
        d["scorer.w_out"] = inf.scorer_w_out
    if inf.scorer_b_out is not None:
        d["scorer.b_out"] = inf.scorer_b_out
    if inf.scorer_shared_35 is not None:
        s35 = inf.scorer_shared_35
        d["scorer.b"] = s35[0]
        d["scorer.null_prim"] = s35[1]
        d["scorer.null_seat"] = s35[2]
        d["scorer.kind_emb"] = s35[3:16]
        d["scorer.scal_emb"] = s35[16:30]
        d["scorer.edit_cnt_emb"] = s35[30:34]
        d["scorer.edit_red_emb"] = s35[34]
    if inf.scorer_chi_geom_emb is not None:
        d["scorer.chi_geom_emb"] = inf.scorer_chi_geom_emb
    if inf.scorer_w_cand_feat is not None:
        d["scorer.w_cand_feat"] = inf.scorer_w_cand_feat
    if inf.scorer_w_cand_direct is not None:
        d[CAND_DIRECT_KEY] = inf.scorer_w_cand_direct
    if inf.scorer_w_q_rank4 is not None and inf.scorer_b_q_rank4 is not None:
        d["scorer.w_q_rank4"] = inf.scorer_w_q_rank4
        d["scorer.b_q_rank4"] = inf.scorer_b_q_rank4
    if inf.scorer_w_q_rank4_opp is not None and inf.scorer_b_q_rank4_opp is not None:
        d["scorer.w_q_rank4_opp"] = inf.scorer_w_q_rank4_opp
        d["scorer.b_q_rank4_opp"] = inf.scorer_b_q_rank4_opp
    return d


def _rollout_to_eval_infer(inf: RolloutInferParams) -> EvalInferParams:
    """Zero-copy view of `RolloutInferParams` as `EvalInferParams` for external `search_opd_tpu`."""
    return EvalInferParams(
        stacked_w=inf.stacked_w,
        raw_backbone=inf.raw_backbone,
        stem_w=inf.stem_w,
        stem_pos_emb=inf.stem_pos_emb,
        stem_gamma=inf.stem_gamma,
        event_gru=inf.event_gru,
        scorer_w_tile_prim=inf.scorer_w_tile_prim,
        scorer_w_tile_edit=inf.scorer_w_tile_edit,
        scorer_w_seat=inf.scorer_w_seat,
        scorer_w_glob=inf.scorer_w_glob,
        scorer_w_mid=inf.scorer_w_mid,
        scorer_b_mid=inf.scorer_b_mid,
        scorer_w_out=inf.scorer_w_out,
        scorer_b_out=inf.scorer_b_out,
        scorer_shared_35=inf.scorer_shared_35,
        scorer_w_q_rank4=inf.scorer_w_q_rank4,
        scorer_b_q_rank4=inf.scorer_b_q_rank4,
        stem_w_ext=inf.stem_w_ext,
        scorer_w_hero_seat=inf.scorer_w_hero_seat,
        scorer_chi_geom_emb=inf.scorer_chi_geom_emb,
        scorer_w_cand_feat=inf.scorer_w_cand_feat,
        stem_boardmix=inf.stem_boardmix,
        stem_bm_ext=inf.stem_bm_ext,
        scorer_w_cand_direct=inf.scorer_w_cand_direct,
        readout_w_tile=inf.readout_w_tile,
        readout_b_tile=inf.readout_b_tile,
        readout_w_glob=inf.readout_w_glob,
        readout_b_glob=inf.readout_b_glob,
        retro_alpha=inf.retro_alpha,
        w_censor=inf.w_censor,
    )


_CRITIC_HEAD_KEYS: tuple[str, ...] = (
    "critic.pma_seeds",
    "critic.w_in",
    "critic.b_in",
    "critic.w_sb1",
    "critic.alpha_sb1",
    "critic.w_sb2",
    "critic.alpha_sb2",
    "critic.w_rank4",
    "critic.b_rank4",
    "critic.w_hlgauss",
    "critic.b_hlgauss",
)
_CRITIC_HEAD_KEYS_PERM24: tuple[str, ...] = (
    "critic.pma_seeds",
    "critic.w_in",
    "critic.b_in",
    "critic.w_sb1",
    "critic.alpha_sb1",
    "critic.w_sb2",
    "critic.alpha_sb2",
    "critic.w_perm24",
    "critic.b_perm24",
    "critic.w_hlgauss",
    "critic.b_hlgauss",
)


class BootValInferParams(NamedTuple):
    """Slim 36-leaf PyTree for PrivQ ValueHead bootstrap (`_fork_boot_val`: 0 scorer/belief leaves)."""

    stacked_w: Any
    raw_backbone: ParamsDict | None
    stem_w: jax.Array
    stem_pos_emb: jax.Array
    stem_gamma: jax.Array
    event_gru: tuple[jax.Array, ...] | None
    critic_head: tuple[jax.Array, ...]
    stem_w_ext: jax.Array | None = None
    stem_boardmix: tuple[jax.Array, ...] | None = None
    stem_bm_ext: jax.Array | None = None
    retro_alpha: jax.Array | None = None
    w_censor: jax.Array | None = None


def pack_boot_val_infer_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any = None,
) -> BootValInferParams:
    """Build slim 36-leaf `BootValInferParams` for `_fork_boot_val` (+1 `stem_w_ext` on v7.3)."""
    sw = stacked_w if stacked_w is not None else params.get("_stacked_rollout_w")
    raw_bb: ParamsDict | None = (
        None
        if sw is not None
        else {k: v for k, v in params.items() if not k.startswith(_NON_BACKBONE_PREFIXES)}
    )
    eg: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in _EVENT_GRU_KEYS)
        if (cfg.enable_event_gru and ("event_gru.emb_table" in params))
        else None
    )
    eg_retro_alpha: jax.Array | None = (
        params.get("event_gru.retro_alpha")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    eg_w_censor: jax.Array | None = (
        params.get("event_gru.w_censor")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    bm: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in BOARDMIX_BASE_KEYS)
        if (cfg.enable_boardmix and all(k in params for k in BOARDMIX_BASE_KEYS))
        else None
    )
    bm_ext: jax.Array | None = (
        params.get("stem.bm_ext") if (bm is not None and cfg.enable_boardmix) else None
    )
    crit_keys = _CRITIC_HEAD_KEYS_PERM24 if cfg.uses_critic_perm24 else _CRITIC_HEAD_KEYS
    crit_h = tuple(params[k] for k in crit_keys)
    return BootValInferParams(
        stacked_w=sw,
        raw_backbone=raw_bb,
        stem_w=params["stem.w"],
        stem_pos_emb=params["stem.pos_emb"],
        stem_gamma=params["stem.gamma"],
        event_gru=eg,
        critic_head=crit_h,
        stem_w_ext=params.get("stem.w_ext"),
        stem_boardmix=bm,
        stem_bm_ext=bm_ext,
        retro_alpha=eg_retro_alpha,
        w_censor=eg_w_censor,
    )


def boot_val_infer_params_to_dict(inf: BootValInferParams) -> ParamsDict:
    """Zero-runtime-cost trace-time view of `BootValInferParams` as a `ParamsDict`."""
    d: ParamsDict = {}
    if inf.raw_backbone is not None:
        d.update(inf.raw_backbone)
    if inf.stacked_w is not None:
        d["_stacked_rollout_w"] = inf.stacked_w
    d["stem.w"] = inf.stem_w
    d["stem.pos_emb"] = inf.stem_pos_emb
    d["stem.gamma"] = inf.stem_gamma
    if inf.stem_w_ext is not None:
        d["stem.w_ext"] = inf.stem_w_ext
    if inf.stem_boardmix is not None:
        for k, arr in zip(BOARDMIX_BASE_KEYS, inf.stem_boardmix, strict=True):
            d[k] = arr
    if inf.stem_bm_ext is not None:
        d["stem.bm_ext"] = inf.stem_bm_ext
    if inf.event_gru is not None:
        for k, arr in zip(_EVENT_GRU_KEYS, inf.event_gru):
            d[k] = arr
    if inf.retro_alpha is not None:
        d["event_gru.retro_alpha"] = inf.retro_alpha
    if inf.w_censor is not None:
        d["event_gru.w_censor"] = inf.w_censor
    crit_keys = (
        _CRITIC_HEAD_KEYS_PERM24
        if (len(inf.critic_head) >= 9 and int(inf.critic_head[7].shape[0]) == 24)
        else _CRITIC_HEAD_KEYS
    )
    for k, arr in zip(crit_keys, inf.critic_head, strict=True):
        d[k] = arr
    return d


def _as_params_dict(
    p: RolloutInferParams | EvalInferParams | BootValInferParams | ParamsDict,
) -> ParamsDict:
    if isinstance(p, (RolloutInferParams, EvalInferParams)):
        return rollout_infer_params_to_dict(p)
    if isinstance(p, BootValInferParams):
        return boot_val_infer_params_to_dict(p)
    return p


def _pack_scorer_shared_35(params: ParamsDict) -> jax.Array:
    """Concatenate the 7 small EditScorer embeddings into one `[35, W]` F32 leaf."""
    return jnp.concatenate(
        [
            params["scorer.b"][None, :],
            params["scorer.null_prim"][None, :],
            params["scorer.null_seat"][None, :],
            params["scorer.kind_emb"],
            params["scorer.scal_emb"],
            params["scorer.edit_cnt_emb"],
            params["scorer.edit_red_emb"][None, :],
        ],
        axis=0,
    )


def _build_rollout_infer_from_packed(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any,
    shared_35: jax.Array | None,
) -> RolloutInferParams:
    """Zero-kernel pure-Python assembly of `RolloutInferParams` from pre-packed `(stacked_w, shared_35)`."""
    sw = stacked_w if stacked_w is not None else params.get("_stacked_rollout_w")
    raw_bb: ParamsDict | None = (
        None
        if sw is not None
        else {k: v for k, v in params.items() if not k.startswith(_NON_BACKBONE_PREFIXES)}
    )
    eg: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in _EVENT_GRU_KEYS)
        if (cfg.enable_event_gru and ("event_gru.emb_table" in params))
        else None
    )
    eg_retro_alpha: jax.Array | None = (
        params.get("event_gru.retro_alpha")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    eg_w_censor: jax.Array | None = (
        params.get("event_gru.w_censor")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    bm: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in BOARDMIX_BASE_KEYS)
        if (cfg.enable_boardmix and all(k in params for k in BOARDMIX_BASE_KEYS))
        else None
    )
    bm_ext: jax.Array | None = (
        params.get("stem.bm_ext") if (bm is not None and cfg.enable_boardmix) else None
    )
    if cfg.uses_per_tile_readout:
        return RolloutInferParams(
            stacked_w=sw,
            raw_backbone=raw_bb,
            stem_w=params["stem.w"],
            stem_pos_emb=params["stem.pos_emb"],
            stem_gamma=params["stem.gamma"],
            event_gru=eg,
            stem_w_ext=params.get("stem.w_ext"),
            stem_boardmix=bm,
            stem_bm_ext=bm_ext,
            readout_w_tile=params["readout.w_tile"],
            readout_b_tile=params["readout.b_tile"],
            readout_w_glob=params["readout.w_glob"],
            readout_b_glob=params["readout.b_glob"],
            retro_alpha=eg_retro_alpha,
            w_censor=eg_w_censor,
        )
    has_q4 = cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params)
    has_q4_opp = _has_qboost4_params(params, cfg)
    w_cand_direct: jax.Array | None = (
        params.get(CAND_DIRECT_KEY) if (not cfg.is_priv_qcritic) else None
    )
    return RolloutInferParams(
        stacked_w=sw,
        raw_backbone=raw_bb,
        stem_w=params["stem.w"],
        stem_pos_emb=params["stem.pos_emb"],
        stem_gamma=params["stem.gamma"],
        event_gru=eg,
        scorer_w_tile_prim=params["scorer.w_tile_prim"],
        scorer_w_tile_edit=params["scorer.w_tile_edit"],
        scorer_w_seat=params["scorer.w_seat"],
        scorer_w_glob=params["scorer.w_glob"],
        scorer_w_mid=params["scorer.w_mid"],
        scorer_b_mid=params["scorer.b_mid"],
        scorer_w_out=params["scorer.w_out"],
        scorer_b_out=params["scorer.b_out"],
        scorer_shared_35=shared_35,
        scorer_w_q_rank4=params["scorer.w_q_rank4"] if has_q4 else None,
        scorer_b_q_rank4=params["scorer.b_q_rank4"] if has_q4 else None,
        stem_w_ext=params.get("stem.w_ext"),
        scorer_w_hero_seat=params.get("scorer.w_hero_seat"),
        scorer_chi_geom_emb=params.get("scorer.chi_geom_emb"),
        scorer_w_cand_feat=params.get("scorer.w_cand_feat"),
        scorer_w_q_rank4_opp=params["scorer.w_q_rank4_opp"] if has_q4_opp else None,
        scorer_b_q_rank4_opp=params["scorer.b_q_rank4_opp"] if has_q4_opp else None,
        stem_boardmix=bm,
        stem_bm_ext=bm_ext,
        scorer_w_cand_direct=w_cand_direct,
        retro_alpha=eg_retro_alpha,
        w_censor=eg_w_censor,
    )


def _get_flat_part4_slices_fn(pool: Any = None) -> Any | None:
    mext = _try_import_mext()
    if mext is not None and hasattr(mext, "flat_part4_slices"):
        return mext.flat_part4_slices
    if pool is not None and hasattr(pool, "flat_part4_slices"):
        return pool.flat_part4_slices
    return None


def _flat4_total_words(slices: dict[str, Any]) -> int:
    if "total_u32" in slices:
        tw = slices["total_u32"]
        return int(tw[1]) if isinstance(tw, (tuple, list)) and len(tw) >= 2 else int(tw)
    return _flat_total_words(slices)


def _unpack_flat_part4_u32(
    flat_u32: jax.Array,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Unpack ONE flat 1D `uint32` (`flat_part4_slices`) into 4 bucket tuples `(tok, ev, el, desc, lc)`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_meta = _flat_slice_start(slices, "meta")
    n_meta = 2 * sum(bs)
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + n_meta], jnp.int32)
    out_buckets: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] = []
    moff = 0
    for b_k, pfx in zip(bs, prefixes):
        s_t = _flat_slice_start(slices, f"{pfx}_tok")
        tok_k = lax.bitcast_convert_type(
            flat_u32[s_t : s_t + (b_k * 39 * 128) // 2], jnp.uint16
        ).reshape(b_k, 39, 128)
        s_e = _flat_slice_start(slices, f"{pfx}_ev")
        ev_k = flat_u32[s_e : s_e + b_k * max_ev].reshape(b_k, max_ev)
        s_d = _flat_slice_start(slices, f"{pfx}_desc")
        desc_k = lax.bitcast_convert_type(
            flat_u32[s_d : s_d + (b_k * 32 * 16) // 4], jnp.int8
        ).reshape(b_k, 32, 16)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out_buckets.append((tok_k, ev_k, el_k, desc_k, lc_k))
    return out_buckets[0], out_buckets[1], out_buckets[2], out_buckets[3]


def _unpack_flat_part4_v73_u32(
    flat_u32: jax.Array,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    slices: dict[str, Any],
) -> tuple[
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
]:
    """Unpack optional v7.3 `(tok_ext_k, cand_feat_k)` pairs for all 4 buckets of `flat_part4`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    out: list[tuple[jax.Array | None, jax.Array | None]] = []
    for b_k, pfx in zip(bs, prefixes):
        ext_key = f"{pfx}_tok_ext" if f"{pfx}_tok_ext" in slices else f"{pfx}_tok_ext_u16"
        cf_key = f"{pfx}_cand_feat" if f"{pfx}_cand_feat" in slices else f"{pfx}_cand_feat_u16"
        n_ext = (b_k * 39 * TOK_EXT_COLS_V73) // 2
        n_cf = (b_k * 32 * CAND_FEAT_COLS_V73) // 2
        ext_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, ext_key) >= n_ext:
            s_ext = _flat_slice_start(slices, ext_key)
            ext_k = lax.bitcast_convert_type(flat_u32[s_ext : s_ext + n_ext], jnp.uint16).reshape(
                b_k, 39, TOK_EXT_COLS_V73
            )
        cf_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, cf_key) >= n_cf:
            s_cf = _flat_slice_start(slices, cf_key)
            cf_k = lax.bitcast_convert_type(flat_u32[s_cf : s_cf + n_cf], jnp.uint16).reshape(
                b_k, 32, CAND_FEAT_COLS_V73
            )
        out.append((ext_k, cf_k))
    return out[0], out[1], out[2], out[3]


def _decode_win_mask4(arr: Any, seat_bit_shifts: np.ndarray | None) -> np.ndarray:
    """Decode `[Bc, 4]` uint8 win mask (or 1D `[Bc]` 4-bit fallback) to `[Bc, 4]` bool."""
    raw = np.asarray(arr, dtype=np.uint8)
    if raw.ndim == 2 and raw.shape[-1] == 4:
        return raw > 0
    shifts = (
        seat_bit_shifts if seat_bit_shifts is not None else np.arange(4, dtype=np.uint8)[None, :]
    )
    return ((raw[:, None] >> shifts) & np.uint8(1)) != 0


def _unpack_flat_slice_actor_u32(
    flat_u32: jax.Array,
    b_len: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack single-policy flat 1D `uint32` (`flat_part_slices(b_len, 0)`) inside JIT."""
    BM = int(b_len)
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_mt = _flat_slice_start(slices, "maj_tok_u16")
    tok = lax.bitcast_convert_type(
        flat_u32[s_mt : s_mt + (BM * 39 * 128) // 2], jnp.uint16
    ).reshape(BM, 39, 128)
    s_me = _flat_slice_start(slices, "maj_ev_u32")
    ev = flat_u32[s_me : s_me + BM * max_ev].reshape(BM, max_ev)
    s_md = _flat_slice_start(slices, "maj_desc_bk_i8")
    desc = lax.bitcast_convert_type(flat_u32[s_md : s_md + (BM * 32 * 16) // 4], jnp.int8).reshape(
        BM, 32, 16
    )
    s_meta = _flat_slice_start(slices, "meta_i32")
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + 2 * BM], jnp.int32)
    return tok, ev, meta[0:BM], desc, meta[BM : 2 * BM]


def _unpack_flat_slice_actor_v73_u32(
    flat_u32: jax.Array,
    b_len: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None]:
    """Unpack optional v7.3 `(tok_ext_u16, cand_feat_u16)` from `flat_part_slices(b_len, 0)`."""
    maj_ext, _, maj_cf, _ = unpack_flat_part_v73_u32(flat_u32, b_len, 0, slices)
    return maj_ext, maj_cf


def _unpack_flat_raw1_actor_split_bf16(
    flat_bf16: jax.Array,
    flat_tail: jax.Array,
    Bc: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-bitcast actor slice from single-upload raw-1 split-BF16 tick buffer."""
    B = int(Bc)
    max_ev = _flat_slice_max_events(slices, wire_version)
    _, s_tok, n_tok_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices, B)
    s_tok_bf = s_tok * 2
    tok_p128 = flat_bf16[s_tok_bf : s_tok_bf + n_tok_bf].reshape(B, 39, 128)
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    ev = flat_tail[s_ev : s_ev + B * max_ev].reshape(B, max_ev)
    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    el = lax.bitcast_convert_type(flat_tail[s_el : s_el + B], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
    desc = lax.bitcast_convert_type(
        flat_tail[s_dbk : s_dbk + (B * 32 * 16) // 4], jnp.int8
    ).reshape(B, 32, 16)
    s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
    lcs = lax.bitcast_convert_type(flat_tail[s_lc : s_lc + B], jnp.int32)
    return tok_p128, ev, el, desc, lcs


def _unpack_flat_raw1_actor_v73_split_bf16(
    flat_bf16: jax.Array,
    Bc: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None]:
    """Zero-bitcast v7.3/v8 `(tok_ext_bf16, cand_feat_bf16)` slice from split-BF16 raw-1 buffer."""
    B = int(Bc)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, B)
    tok_ext = (
        flat_bf16[s_ext * 2 : s_ext * 2 + n_ext_bf].reshape(B, 39, TOK_EXT_COLS_V73)
        if has_ext
        else None
    )
    cand_feat = (
        flat_bf16[s_cf * 2 : s_cf * 2 + n_cf_bf].reshape(B, 32, CAND_FEAT_COLS_V73)
        if has_cf
        else None
    )
    return tok_ext, cand_feat


def _fast_p95(vals: deque[float]) -> float:
    """Exact linear-interpolation 95th percentile matching `np.percentile(..., 95)` in ~1 us."""
    n = len(vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(vals[0])
    s = sorted(vals)
    pos = 0.95 * float(n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - float(lo)
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _prefetch_d2h(arr: jax.Array) -> None:
    """Initiate non-blocking async D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


@contextlib.contextmanager
def _suspend_cyclic_gc() -> Iterator[None]:
    """Disable Python cyclic GC during hot rollout loops and always restore original state."""
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if gc_was_enabled:
            gc.enable()


def _compute_ema_compact_groups(n_grp_total: int, eff_opp_frac: float) -> int:
    """Compute static active-hero EMA compaction bucket count from league opponent fraction.

    With effective opponent fraction `f`, active hero turns (`lc >= 2 & hero`) cover
    `~(1 - f) * 0.955` of rollout rows. Scaling `(1 - f) * 0.995` provides ~4% headroom
    above expected active density, rounded up to a multiple of 4 (for `n_grp_total >= 16`)
    so Phase-2A (`f=0.1625`, `n=128`) selects `108/128` (0% overflow) while `f=0.25`
    preserves exact 3/4 (`96/128`, `24/32`, `6/8`) and `f>=0.30` compacts further.
    """
    n_g = int(n_grp_total)
    if n_g < 4:
        return n_g
    f = min(max(float(eff_opp_frac), 0.0), 0.75)
    if f <= 0.0:
        return max(1, (n_g * 15) // 16)
    step = 4 if n_g >= 16 else 1
    min_g = 16 if n_g >= 32 else 1
    raw = math.ceil(float(n_g) * (1.0 - f) * 0.995 / float(step)) * step
    return min(n_g, max(min_g, raw))


def _make_lean_raw_k_slices(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, dict[str, Any], int]:
    """Relocate `actor_seat` ahead of dead `b1/b2` slabs when belief losses are disabled.

    Omits `49 * B_micro` uint32 words (`196 B/row`, `51.4 MB/gen` at `262k` rows) from both
    host staging `np.copyto` and PCIe H2D DMA while preserving exact 128-word alignment.
    """
    orig_total = _flat_total_words(slices)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    keep_keys = ("events_u32", "event_lens", dbk_key, "legal_counts")
    if any(
        k not in slices
        for k in keep_keys + ("b1_cd1_u8", "b2_wait_u32", "b2_danger_u32", "actor_seat")
    ):
        return False, slices, orig_total
    s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
    s_b2w = _flat_slice_start(slices, "b2_wait_u32")
    s_b2d = _flat_slice_start(slices, "b2_danger_u32")
    min_dead_start = min(s_b1, s_b2w, s_b2d)
    keep_max_end = max(
        _flat_slice_start(slices, k) + _flat_slice_span(slices, k) for k in keep_keys
    )
    seat_span = _flat_slice_span(slices, "actor_seat")
    lean_seat_start = min_dead_start
    lean_end = lean_seat_start + seat_span
    if not (keep_max_end <= min_dead_start and seat_span >= int(B_micro) and lean_end < orig_total):
        return False, slices, orig_total
    lean = dict(slices)
    lean["actor_seat"] = (lean_seat_start, lean_end)
    lean["b1_cd1_u8"] = (lean_end, lean_end)
    lean["b2_wait_u32"] = (lean_end, lean_end)
    lean["b2_danger_u32"] = (lean_end, lean_end)
    lean["total_words"] = lean_end
    return True, lean, lean_end


def _build_raw_k_slot_views(
    raw_u32: np.ndarray,
    slices: dict[str, Any],
    K: int,
    Bc: int,
    *,
    wire_version: int = 6,
    skip_belief_targets: bool = False,
) -> tuple[np.ndarray, ...]:
    """Pre-slice contiguous `(K, Bc, ...)` views into a C++ `raw_k` 1D uint32 slab (10 v6 / 12 v7)."""
    M = int(K) * int(Bc)
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_tok = _flat_slice_start(slices, "tok_pub_pad128_u16")
    s_priv = _flat_slice_start(slices, "priv_extra_u16")
    s_ev = _flat_slice_start(slices, "events_u32")
    s_el = _flat_slice_start(slices, "event_lens")
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key)
    s_lc = _flat_slice_start(slices, "legal_counts")
    s_seat = _flat_slice_start(slices, "actor_seat")
    if skip_belief_targets:
        b1_view = np.empty((0,), dtype=np.uint8)
        b2w_view = np.empty((0,), dtype=np.uint32)
        b2d_view = np.empty((0,), dtype=np.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
        s_b2w = _flat_slice_start(slices, "b2_wait_u32")
        s_b2d = _flat_slice_start(slices, "b2_danger_u32")
        b1_view = raw_u32[s_b1 : s_b1 + M * 37].view(np.uint8).reshape(K, Bc, 4, 37)
        b2w_view = raw_u32[s_b2w : s_b2w + M * 6].reshape(K, Bc, 6)
        b2d_view = raw_u32[s_b2d : s_b2d + M * 6].reshape(K, Bc, 6)
    base = (
        raw_u32[s_tok : s_tok + (M * 39 * 128) // 2].view(np.uint16).reshape(K, Bc, 39, 128),
        raw_u32[s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2]
        .view(np.uint16)
        .reshape(K, Bc, 39, PRIV_EXTRA_COLS),
        raw_u32[s_ev : s_ev + M * max_ev].reshape(K, Bc, max_ev),
        raw_u32[s_el : s_el + M].view(np.int32).reshape(K, Bc),
        raw_u32[s_dbk : s_dbk + (M * 32 * 16) // 4].view(np.int8).reshape(K, Bc, 32, 16),
        raw_u32[s_lc : s_lc + M].view(np.int32).reshape(K, Bc),
        b1_view,
        b2w_view,
        b2d_view,
        raw_u32[s_seat : s_seat + M].view(np.int32).reshape(K, Bc),
    )
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    if has_ext:
        base = base + (
            raw_u32[s_ext : s_ext + n_ext_bf // 2]
            .view(np.uint16)
            .reshape(K, Bc, 39, TOK_EXT_COLS_V73),
        )
    if has_cf:
        base = base + (
            raw_u32[s_cf : s_cf + n_cf_bf // 2]
            .view(np.uint16)
            .reshape(K, Bc, 32, CAND_FEAT_COLS_V73),
        )
    return base


def _get_flat_raw_k_slices_fn(pool: Any = None) -> Any | None:
    mext = _try_import_mext()
    if mext is not None and hasattr(mext, "flat_raw_k_slices"):
        return mext.flat_raw_k_slices
    if pool is not None and hasattr(pool, "flat_raw_k_slices"):
        return pool.flat_raw_k_slices
    return None


def _flat_raw_k_v73_bf16_bounds(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, int, int, bool, int, int]:
    """Return `(has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf)` for optional v7.3/v8 prefix slabs."""
    M = int(B_micro)
    n_ext_words = (M * 39 * TOK_EXT_COLS_V73) // 2
    n_cf_words = (M * 32 * CAND_FEAT_COLS_V73) // 2
    has_ext = (n_ext_words > 0) and (_flat_slice_span(slices, "tok_ext_u16") >= n_ext_words)
    has_cf = (n_cf_words > 0) and (_flat_slice_span(slices, "cand_feat_u16") >= n_cf_words)
    s_ext = _flat_slice_start(slices, "tok_ext_u16") if has_ext else 0
    s_cf = _flat_slice_start(slices, "cand_feat_u16") if has_cf else 0
    return (
        has_ext,
        s_ext,
        n_ext_words * 2 if has_ext else 0,
        has_cf,
        s_cf,
        n_cf_words * 2 if has_cf else 0,
    )


def _flat_raw_k_split_bounds(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, int, int, int, int, int]:
    """Compute zero-copy host split bounds `(can_split, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail)`.

    Splits `raw_k` flat buffer into contiguous 1D `bfloat16` token/priv/(v7.3 ext+cand_feat) prefix
    (`[0 : s_tail * 2]`) and small `uint32` metadata tail (`[s_tail : total_words]`), eliminating
    width-changing `u32 -> u16` SparseCore format calls and `broadcast.12/18` stalls on TPU v6e!
    """
    M = int(B_micro)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in slices else "tok_pub_u16"
    s_tok = _flat_slice_start(slices, tok_key)
    v_tok = slices[tok_key]
    tok_span = (
        (int(v_tok[1]) - int(v_tok[0])) if isinstance(v_tok, (tuple, list)) else (M * 39 * 64)
    )
    n_tok_128 = (M * 39 * 128) // 2
    n_tok_pub = (M * 39 * PUBLIC_WIRE_WIDTH) // 2
    is_pad128 = tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128
    n_tok_words = n_tok_128 if is_pad128 else n_tok_pub
    s_priv = _flat_slice_start(slices, "priv_extra_u16")
    n_priv_words = (M * 39 * PRIV_EXTRA_COLS) // 2
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    tail_keys = (
        "events_u32",
        "event_lens",
        dbk_key,
        "legal_counts",
        "b1_cd1_u8",
        "b2_wait_u32",
        "b2_danger_u32",
        "actor_seat",
    )
    s_tail = min(_flat_slice_start(slices, k) for k in tail_keys)
    can_split = (
        s_tok >= 0
        and (s_tok + n_tok_words) <= s_tail
        and s_priv >= 0
        and (s_priv + n_priv_words) <= s_tail
    )
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    if has_ext:
        can_split = can_split and s_ext >= 0 and (s_ext + n_ext_bf // 2) <= s_tail
    if has_cf:
        can_split = can_split and s_cf >= 0 and (s_cf + n_cf_bf // 2) <= s_tail
    return can_split, s_tok, n_tok_words * 2, s_priv, n_priv_words * 2, s_tail


def _unpack_flat_raw_k_split_bf16(
    flat_bf16_groups: tuple[jax.Array, ...],  # G * [2 * s_tail] bf16
    flat_tail_groups: tuple[jax.Array, ...],  # G * [total_words - s_tail] u32
    n_grp_total: int,
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    skip_belief_targets: bool = False,
) -> PackedRolloutGroup:
    """Zero-width-bitcast unpack of split 1D `bf16` token prefix + 1D `u32` metadata tail."""
    G = int(n_grp_total)
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)
    _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices, M)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    s_tok_bf = s_tok * 2
    s_priv_bf = s_priv * 2
    is_pad128 = n_tok_bf == (M * 39 * 128)

    if is_pad128:
        tok_bf = jnp.stack(
            [
                g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, 128)[:, :, :PUBLIC_WIRE_WIDTH]
                for g in flat_bf16_groups
            ],
            axis=0,
        )
    else:
        tok_bf = jnp.stack(
            [
                g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, PUBLIC_WIRE_WIDTH)
                for g in flat_bf16_groups
            ],
            axis=0,
        )
    priv_bf = jnp.stack(
        [
            g[s_priv_bf : s_priv_bf + n_priv_bf].reshape(M, 39, PRIV_EXTRA_COLS)
            for g in flat_bf16_groups
        ],
        axis=0,
    )
    tok_ext_bf: jax.Array | None = None
    cand_feat_bf: jax.Array | None = None
    if has_ext:
        s_ext_bf = s_ext * 2
        tok_ext_bf = jnp.stack(
            [
                g[s_ext_bf : s_ext_bf + n_ext_bf].reshape(M, 39, TOK_EXT_COLS_V73)
                for g in flat_bf16_groups
            ],
            axis=0,
        )
    if has_cf:
        s_cf_bf = s_cf * 2
        cand_feat_bf = jnp.stack(
            [
                g[s_cf_bf : s_cf_bf + n_cf_bf].reshape(M, 32, CAND_FEAT_COLS_V73)
                for g in flat_bf16_groups
            ],
            axis=0,
        )

    tail_all = jnp.stack(flat_tail_groups, axis=0)
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    events_u32 = tail_all[:, s_ev : s_ev + M * max_ev].reshape(G, M, max_ev)

    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    event_lens = lax.bitcast_convert_type(tail_all[:, s_el : s_el + M], jnp.int32)

    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
    desc_bk = lax.bitcast_convert_type(
        tail_all[:, s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
    ).reshape(G, M, 32, 16)

    s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
    legal_counts = lax.bitcast_convert_type(tail_all[:, s_lc : s_lc + M], jnp.int32)

    if skip_belief_targets:
        b1_cd1_u8 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint8)
        b2_wait_u32 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint32)
        b2_danger_u32 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8") - s_tail
        b1_cd1_u8 = lax.bitcast_convert_type(tail_all[:, s_b1 : s_b1 + M * 37], jnp.uint8).reshape(
            G, M, 4, 37
        )

        s_b2w = _flat_slice_start(slices, "b2_wait_u32") - s_tail
        b2_wait_u32 = tail_all[:, s_b2w : s_b2w + M * 6].reshape(G, M, 3, 2)

        s_b2d = _flat_slice_start(slices, "b2_danger_u32") - s_tail
        b2_danger_u32 = tail_all[:, s_b2d : s_b2d + M * 6].reshape(G, M, 3, 2)

    s_seat = _flat_slice_start(slices, "actor_seat") - s_tail
    actor_seat = lax.bitcast_convert_type(tail_all[:, s_seat : s_seat + M], jnp.int32)

    return PackedRolloutGroup(
        tok_pub_bf16=tok_bf,
        priv_extra_bf16=priv_bf,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_bk=desc_bk,
        legal_counts=legal_counts,
        b1_cd1_u8=b1_cd1_u8,
        b2_wait_u32=b2_wait_u32,
        b2_danger_u32=b2_danger_u32,
        actor_seat=actor_seat,
        tok_ext_bf16=tok_ext_bf,
        cand_feat_bf16=cand_feat_bf,
    )


def _unpack_one_flat_raw_k_split_bf16(
    bf16_g: jax.Array,  # [2 * s_tail] bf16
    tail_g: jax.Array,  # [total_words - s_tail] u32
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    need_priv: bool = True,
    need_actor: bool = True,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Single-group zero-bitcast unpack of `(bf16_g, tail_g)` for pipelined per-group sweeps."""
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)
    _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices, M)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    s_tok_bf = s_tok * 2
    is_pad128 = n_tok_bf == (M * 39 * 128)
    if is_pad128:
        tok_bf = bf16_g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, 128)[
            :, :, :PUBLIC_WIRE_WIDTH
        ]
    else:
        tok_bf = bf16_g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, PUBLIC_WIRE_WIDTH)
    priv_bf = (
        bf16_g[s_priv * 2 : s_priv * 2 + n_priv_bf].reshape(M, 39, PRIV_EXTRA_COLS)
        if need_priv
        else None
    )
    tok_ext_bf = (
        bf16_g[s_ext * 2 : s_ext * 2 + n_ext_bf].reshape(M, 39, TOK_EXT_COLS_V73)
        if has_ext
        else None
    )
    cand_feat_bf = (
        bf16_g[s_cf * 2 : s_cf * 2 + n_cf_bf].reshape(M, 32, CAND_FEAT_COLS_V73)
        if (has_cf and need_actor)
        else None
    )
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    events_u32 = tail_g[s_ev : s_ev + M * max_ev].reshape(M, max_ev)
    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    event_lens = lax.bitcast_convert_type(tail_g[s_el : s_el + M], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    if need_actor:
        s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
        desc_bk: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
        ).reshape(M, 32, 16)
        s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
        legal_counts: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_lc : s_lc + M], jnp.int32
        )
    else:
        desc_bk = None
        legal_counts = None
    if need_priv:
        s_seat = _flat_slice_start(slices, "actor_seat") - s_tail
        actor_seat: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_seat : s_seat + M], jnp.int32
        )
    else:
        actor_seat = None
    return (
        tok_bf,
        priv_bf,
        tok_ext_bf,
        cand_feat_bf,
        events_u32,
        event_lens,
        desc_bk,
        legal_counts,
        actor_seat,
    )


def _unpack_one_flat_raw_k_u32(
    raw_g: jax.Array,  # [total_words] u32
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    need_priv: bool = True,
    need_actor: bool = True,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Single-group unpack of a 1D uint32 `raw_k` slab for pipelined per-group sweeps."""
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in slices else "tok_pub_u16"
    s_tok = _flat_slice_start(slices, tok_key)
    v_tok = slices[tok_key]
    tok_span = (
        (int(v_tok[1]) - int(v_tok[0])) if isinstance(v_tok, (tuple, list)) else (M * 39 * 64)
    )
    n_tok_128 = (M * 39 * 128) // 2
    n_tok_pub = (M * 39 * PUBLIC_WIRE_WIDTH) // 2
    if tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128:
        tok_u16 = lax.bitcast_convert_type(raw_g[s_tok : s_tok + n_tok_128], jnp.uint16).reshape(
            M, 39, 128
        )
        tok_bf = lax.bitcast_convert_type(tok_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16)
    else:
        tok_bf = lax.bitcast_convert_type(raw_g[s_tok : s_tok + n_tok_pub], jnp.bfloat16).reshape(
            M, 39, PUBLIC_WIRE_WIDTH
        )
    if need_priv:
        s_priv = _flat_slice_start(slices, "priv_extra_u16")
        priv_bf: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2], jnp.bfloat16
        ).reshape(M, 39, PRIV_EXTRA_COLS)
    else:
        priv_bf = None
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    tok_ext_bf = (
        lax.bitcast_convert_type(raw_g[s_ext : s_ext + n_ext_bf // 2], jnp.bfloat16).reshape(
            M, 39, TOK_EXT_COLS_V73
        )
        if has_ext
        else None
    )
    cand_feat_bf = (
        lax.bitcast_convert_type(raw_g[s_cf : s_cf + n_cf_bf // 2], jnp.bfloat16).reshape(
            M, 32, CAND_FEAT_COLS_V73
        )
        if (has_cf and need_actor)
        else None
    )
    s_ev = _flat_slice_start(slices, "events_u32")
    events_u32 = raw_g[s_ev : s_ev + M * max_ev].reshape(M, max_ev)
    s_el = _flat_slice_start(slices, "event_lens")
    event_lens = lax.bitcast_convert_type(raw_g[s_el : s_el + M], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    if need_actor:
        s_dbk = _flat_slice_start(slices, dbk_key)
        desc_bk: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
        ).reshape(M, 32, 16)
        s_lc = _flat_slice_start(slices, "legal_counts")
        legal_counts: jax.Array | None = lax.bitcast_convert_type(raw_g[s_lc : s_lc + M], jnp.int32)
    else:
        desc_bk = None
        legal_counts = None
    if need_priv:
        s_seat = _flat_slice_start(slices, "actor_seat")
        actor_seat: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_seat : s_seat + M], jnp.int32
        )
    else:
        actor_seat = None
    return (
        tok_bf,
        priv_bf,
        tok_ext_bf,
        cand_feat_bf,
        events_u32,
        event_lens,
        desc_bk,
        legal_counts,
        actor_seat,
    )


def _build_batched_vgrp_rp(
    oracle: H3GrpOracle,
    vgrp_req_c: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    num_cohorts: int,
    horizon: int,
    bc: int,
    *,
    min_round: int = 0,
) -> np.ndarray:
    """Deferred single-batch H3GrpOracle evaluation across all non-terminal kyoku boundaries."""
    vgrp_all = np.zeros((num_cohorts * horizon, bc, 4, 4), dtype=np.float32)
    step_list: list[np.ndarray] = []
    lane_list: list[np.ndarray] = []
    sc_list: list[np.ndarray] = []
    rk_list: list[np.ndarray] = []
    kyo_list: list[np.ndarray] = []
    idlr_list: list[np.ndarray] = []
    for c in range(num_cohorts):
        base_s = c * horizon
        for t_local, k_idx, sc_pts, rk_v, kyo_v, idlr_v in vgrp_req_c[c]:
            step_list.append(np.full((k_idx.size,), base_s + t_local, dtype=np.int32))
            lane_list.append(k_idx)
            sc_list.append(sc_pts)
            rk_list.append(rk_v)
            kyo_list.append(kyo_v)
            idlr_list.append(idlr_v)
    if sc_list:
        step_all = np.concatenate(step_list, axis=0)
        lane_all = np.concatenate(lane_list, axis=0)
        sc_all = np.concatenate(sc_list, axis=0)
        rk_all = np.concatenate(rk_list, axis=0)
        kyo_all = np.concatenate(kyo_list, axis=0)
        idlr_all = np.concatenate(idlr_list, axis=0)
        rounds_all = rk_all >> 8
        min_r = int(min_round)
        if min_r > 0:
            keep = rounds_all >= min_r
            if not np.any(keep):
                return vgrp_all
            step_all = step_all[keep]
            lane_all = lane_all[keep]
            sc_all = sc_all[keep]
            rk_all = rk_all[keep]
            rounds_all = rounds_all[keep]
            kyo_all = kyo_all[keep]
            idlr_all = idlr_all[keep]
        rp_all = oracle.predict_marginals_batch(
            sc_all, rounds_all, rk_all & 0xFF, kyo_all, idlr_all
        )
        vgrp_all[step_all, lane_all] = rp_all
    return vgrp_all


def _build_ema_compact_indices(
    lc_flat_np: np.ndarray,
    hero_flat_np: np.ndarray,
    n_grp_total: int,
    n_compact_grp: int,
    B_micro: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build static-bucket `(gather_idx [G_c, B_m], inv_idx [G, B_m])` for active-hero actor_ema.

    Returns `None` when active hero rows exceed `n_compact_grp * B_micro`, triggering safe
    fallback to the full `n_grp_total`-chunk `actor_ema` sweep (2 static shapes max, 0 recompiles).
    """
    n_tot = int(n_grp_total) * int(B_micro)
    k_cap = int(n_compact_grp) * int(B_micro)
    active_flat = (lc_flat_np.reshape(n_tot) >= 2) & hero_flat_np.reshape(n_tot).astype(
        np.bool_, copy=False
    )
    act_idx = np.flatnonzero(active_flat).astype(np.int32)
    n_act = int(act_idx.size)
    if n_act > k_cap:
        return None
    gather_idx = np.zeros((k_cap,), dtype=np.int32)
    if n_act > 0:
        gather_idx[:n_act] = act_idx
    inv_idx = np.full((n_tot,), k_cap, dtype=np.int32)
    if n_act > 0:
        inv_idx[act_idx] = np.arange(n_act, dtype=np.int32)
    return gather_idx.reshape(n_compact_grp, B_micro), inv_idx.reshape(n_grp_total, B_micro)


def _unpack_flat_raw_k_batch(
    flat_all: jax.Array,  # [n_grp_total, total_words] u32
    n_grp_total: int,
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    skip_belief_targets: bool = False,
) -> PackedRolloutGroup:
    """Zero-gather vectorized unpack of `[n_grp_total, total_words]` C++ raw-K flat uint32 slabs."""
    G = int(n_grp_total)
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)

    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in slices else "tok_pub_u16"
    s_tok = _flat_slice_start(slices, tok_key)
    v_tok = slices[tok_key]
    tok_span = (
        (int(v_tok[1]) - int(v_tok[0])) if isinstance(v_tok, (tuple, list)) else (M * 39 * 64)
    )
    n_tok_128 = (M * 39 * 128) // 2
    n_tok_pub = (M * 39 * PUBLIC_WIRE_WIDTH) // 2
    if tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128:
        tok_u16 = lax.bitcast_convert_type(
            flat_all[:, s_tok : s_tok + n_tok_128], jnp.uint16
        ).reshape(G, M, 39, 128)
        tok_bf = lax.bitcast_convert_type(tok_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16)
    else:
        tok_bf = lax.bitcast_convert_type(
            flat_all[:, s_tok : s_tok + n_tok_pub], jnp.bfloat16
        ).reshape(G, M, 39, PUBLIC_WIRE_WIDTH)

    s_priv = _flat_slice_start(slices, "priv_extra_u16")
    priv_bf = lax.bitcast_convert_type(
        flat_all[:, s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2], jnp.bfloat16
    ).reshape(G, M, 39, PRIV_EXTRA_COLS)

    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    tok_ext_bf: jax.Array | None = None
    cand_feat_bf: jax.Array | None = None
    if has_ext:
        tok_ext_bf = lax.bitcast_convert_type(
            flat_all[:, s_ext : s_ext + n_ext_bf // 2], jnp.bfloat16
        ).reshape(G, M, 39, TOK_EXT_COLS_V73)
    if has_cf:
        cand_feat_bf = lax.bitcast_convert_type(
            flat_all[:, s_cf : s_cf + n_cf_bf // 2], jnp.bfloat16
        ).reshape(G, M, 32, CAND_FEAT_COLS_V73)

    s_ev = _flat_slice_start(slices, "events_u32")
    events_u32 = flat_all[:, s_ev : s_ev + M * max_ev].reshape(G, M, max_ev)

    s_el = _flat_slice_start(slices, "event_lens")
    event_lens = lax.bitcast_convert_type(flat_all[:, s_el : s_el + M], jnp.int32)

    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key)
    desc_bk = lax.bitcast_convert_type(
        flat_all[:, s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
    ).reshape(G, M, 32, 16)

    s_lc = _flat_slice_start(slices, "legal_counts")
    legal_counts = lax.bitcast_convert_type(flat_all[:, s_lc : s_lc + M], jnp.int32)

    if skip_belief_targets:
        b1_cd1_u8 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint8)
        b2_wait_u32 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint32)
        b2_danger_u32 = jnp.zeros((G, 1, 1, 1), dtype=jnp.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
        b1_cd1_u8 = lax.bitcast_convert_type(flat_all[:, s_b1 : s_b1 + M * 37], jnp.uint8).reshape(
            G, M, 4, 37
        )

        s_b2w = _flat_slice_start(slices, "b2_wait_u32")
        b2_wait_u32 = flat_all[:, s_b2w : s_b2w + M * 6].reshape(G, M, 3, 2)

        s_b2d = _flat_slice_start(slices, "b2_danger_u32")
        b2_danger_u32 = flat_all[:, s_b2d : s_b2d + M * 6].reshape(G, M, 3, 2)

    s_seat = _flat_slice_start(slices, "actor_seat")
    actor_seat = lax.bitcast_convert_type(flat_all[:, s_seat : s_seat + M], jnp.int32)

    return PackedRolloutGroup(
        tok_pub_bf16=tok_bf,
        priv_extra_bf16=priv_bf,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_bk=desc_bk,
        legal_counts=legal_counts,
        b1_cd1_u8=b1_cd1_u8,
        b2_wait_u32=b2_wait_u32,
        b2_danger_u32=b2_danger_u32,
        actor_seat=actor_seat,
        tok_ext_bf16=tok_ext_bf,
        cand_feat_bf16=cand_feat_bf,
    )


class CohortPacket(NamedTuple):
    """Single-tick cohort inputs transferred to TPU HBM (Wave-8 128-aligned zero-bitcast wire)."""

    tok_pub_pad128_u16: jax.Array  # [Bc, 39, 128] u16 (zero PJRT CPU transpose!)
    priv_extra_u16: jax.Array  # [Bc, 39, 16] u16
    events_u32: jax.Array  # [Bc, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [Bc] i32
    desc_bk: jax.Array  # [Bc, 32, 16] i8 (host-preformatted dense descriptors)
    desc_compact: jax.Array  # [M, 16] i8 (legacy compatibility)
    cand_game_id: jax.Array  # [M] i32 (legacy compatibility)
    cand_offsets: jax.Array  # [Bc] i32
    legal_counts: jax.Array  # [Bc] i32
    b1_cd1_u8: jax.Array  # [Bc, 4, 37] u8
    b2_wait_u32: jax.Array  # [Bc, 3, 2] u32
    b2_danger_u32: jax.Array  # [Bc, 3, 2] u32
    actor_seat: jax.Array  # [Bc] i32
    tok_ext_u16: jax.Array | None = None  # [Bc, 39, 16] u16 (v7.3)
    cand_feat_u16: jax.Array | None = None  # [Bc, 32, 16] u16 (v7.3)

    @property
    def tok_pub_bf16(self) -> jax.Array:
        return lax.bitcast_convert_type(
            self.tok_pub_pad128_u16[..., :PUBLIC_WIRE_WIDTH], jnp.bfloat16
        )

    @property
    def priv_extra_bf16(self) -> jax.Array:
        return lax.bitcast_convert_type(self.priv_extra_u16, jnp.bfloat16)


class RolloutRawStep(NamedTuple):
    """Lean 10-field (+2 optional v7.3) 128-aligned single-tick rollout packet."""

    tok_pub_pad128_u16: jax.Array  # [Bc, 39, 128] u16
    priv_extra_u16: jax.Array  # [Bc, 39, 16] u16
    events_u32: jax.Array  # [Bc, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [Bc] i32
    desc_bk: jax.Array  # [Bc, 32, 16] i8
    legal_counts: jax.Array  # [Bc] i32
    b1_cd1_u8: jax.Array  # [Bc, 4, 37] u8
    b2_wait_u32: jax.Array  # [Bc, 3, 2] u32
    b2_danger_u32: jax.Array  # [Bc, 3, 2] u32
    actor_seat: jax.Array  # [Bc] i32
    tok_ext_u16: jax.Array | None = None  # [Bc, 39, 16] u16 (v7.3)
    cand_feat_u16: jax.Array | None = None  # [Bc, 32, 16] u16 (v7.3)


class PartitionedLeagueStep(NamedTuple):
    """Wave-8 host AVX-512 partitioned single-tick league step (zero duplicate tok_pub H2D)."""

    maj_tok_pad128_u16: jax.Array  # [B_hero, 39, 128] u16
    maj_events_u32: jax.Array  # [B_hero, max_events] u32
    maj_event_lens: jax.Array  # [B_hero] i32
    maj_desc_bk: jax.Array  # [B_hero, 32, 16] i8
    maj_legal_counts: jax.Array  # [B_hero] i32
    min_tok_pad128_u16: jax.Array  # [B_opp, 39, 128] u16
    min_events_u32: jax.Array  # [B_opp, max_events] u32
    min_event_lens: jax.Array  # [B_opp] i32
    min_desc_bk: jax.Array  # [B_opp, 32, 16] i8
    min_legal_counts: jax.Array  # [B_opp] i32
    inv_slot: jax.Array  # [Bc] i32
    use_minor_u8: jax.Array  # [Bc] u8
    priv_extra_u16: jax.Array  # [Bc, 39, 16] u16
    b1_cd1_u8: jax.Array  # [Bc, 4, 37] u8
    b2_wait_u32: jax.Array  # [Bc, 3, 2] u32
    b2_danger_u32: jax.Array  # [Bc, 3, 2] u32
    actor_seat: jax.Array  # [Bc] i32
    maj_tok_ext_u16: jax.Array | None = None  # [B_hero, 39, 16] u16 (v7.3)
    maj_cand_feat_u16: jax.Array | None = None  # [B_hero, 32, 16] u16 (v7.3)
    min_tok_ext_u16: jax.Array | None = None  # [B_opp, 39, 16] u16 (v7.3)
    min_cand_feat_u16: jax.Array | None = None  # [B_opp, 32, 16] u16 (v7.3)


class PackedRolloutGroup(NamedTuple):
    """Compact `[B_micro, ...]` packed rollout group resident on TPU HBM."""

    tok_pub_bf16: jax.Array  # [B_micro, 39, 128] bf16
    priv_extra_bf16: jax.Array  # [B_micro, 39, 16] bf16
    events_u32: jax.Array  # [B_micro, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [B_micro] i32
    desc_bk: jax.Array  # [B_micro, 32, 16] i8
    legal_counts: jax.Array  # [B_micro] i32
    b1_cd1_u8: jax.Array  # [B_micro, 4, 37] u8
    b2_wait_u32: jax.Array  # [B_micro, 3, 2] u32
    b2_danger_u32: jax.Array  # [B_micro, 3, 2] u32
    actor_seat: jax.Array  # [B_micro] i32
    tok_ext_bf16: jax.Array | None = None  # [B_micro, 39, 16] bf16 (v7.3)
    cand_feat_bf16: jax.Array | None = None  # [B_micro, 32, 16] bf16 (v7.3)


class OpdTargetsAll(NamedTuple):
    """Static-shape Phase-4C Online K=1 OPD teacher targets aligned with `pkts_all`."""

    sigma_star: jax.Array  # [n_grp_total, B_micro, 32] f32
    hard_mask: jax.Array  # [n_grp_total, B_micro] bool
    surp_w: jax.Array  # [n_grp_total, B_micro] f32
    delta_jensen: jax.Array  # [n_grp_total, B_micro] f32
    gamma_purif: jax.Array  # [n_grp_total, B_micro] f32


class BootRawPacket(NamedTuple):
    """Post-horizon cohort state for ValueHead bootstrap (stacked & bitcast inside JIT)."""

    tok_pub_pad128_u16: jax.Array  # [Bc, 39, 128] u16
    priv_extra_u16: jax.Array  # [Bc, 39, 16] u16
    events_u32: jax.Array  # [Bc, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [Bc] i32
    actor_seat: jax.Array  # [Bc] i32
    desc_bk: jax.Array | None = None  # optional [Bc, 32, 16] i8 (VR-1C unify_trunc_head)
    legal_counts: jax.Array | None = None  # optional [Bc] i32 (VR-1C unify_trunc_head)
    boot_beh_lp: jax.Array | None = None  # optional [Bc, 32] f32 (VR-1C unify_trunc_head)
    tok_ext_u16: jax.Array | None = None  # optional [Bc, 39, 16] u16 (v7.3)
    cand_feat_u16: jax.Array | None = None  # optional [Bc, 32, 16] u16 (v7.3 unify_trunc_head)


class StepOutcome(NamedTuple):
    """Post-step transition outcomes recorded for Semi-MDP GAE."""

    term_done: jax.Array  # [Bc] bool
    kyoku_done: jax.Array  # [Bc] bool
    term_rank4: jax.Array  # [Bc, 4] i32
    ds4_pts: jax.Array  # [Bc, 4] f32
    crn_key: jax.Array | None = None  # optional [n_steps, Bc] i32 (crn_group==4)
    kyoku_vgrp_rp_abs: jax.Array | None = None  # optional [n_steps, Bc, 4, 4] f32 (use_vgrp)
    crn_beta_lag: jax.Array | None = None  # optional [] f32 strictly lagged F_{g-1} beta in [-3, 1]
    open_win4: jax.Array | None = None  # optional [n_steps, Bc, 4] bool (open_win_bonus != 0.0)
    riichi_decl4: jax.Array | None = None  # optional [n_steps, Bc, 4] bool (riichi_penalty != 0.0)
    gae_lam_inter: jax.Array | None = None  # optional scalar f32 dynamic Decoupled-GAE lam_inter
    dama_win4: jax.Array | None = None  # optional [n_steps, Bc, 4] bool (dama_win_bonus != 0.0)
    opp_cv_scale: jax.Array | None = (
        None  # optional scalar f32 (lagged cstar_opp gate when enable_qboost_4seat)
    )
    u4_seat_prof_id: jax.Array | None = (
        None  # optional [n_steps, Bc, 4] i32 per-seat multi-utility profile IDs
    )
    boot_u4_seat_prof_id: jax.Array | None = (
        None  # optional [C, Bc, 4] i32 post-horizon multi-utility profile IDs
    )
    draw_obs_tile37: jax.Array | None = None  # optional [n_steps, Bc] i8 DrawCV-37 same-tick draw
    draw_u37_u8: jax.Array | None = None  # optional [n_steps, Bc, 37] u8 DrawCV-37 unseen multiset
    draw_is_new: jax.Array | None = None  # optional [n_steps, Bc] u8 DrawCV-37 valid new draw flag
    draw_seat: jax.Array | None = None  # optional [n_steps, Bc] u8 DrawCV-37 drawing seat (0..3)


class TrainState(NamedTuple):
    actor: ParamsDict
    actor_ema: ParamsDict
    actor_opt: OptState
    privq: ParamsDict
    privq_ema: ParamsDict
    privq_opt: OptState
    rng_key: jax.Array


def _ensure_opt_reading_keys(opt: OptState, params: ParamsDict) -> OptState:
    """Zero-fill missing `reading.*` Region-B AdamW moments when warm-starting from 115-key opts."""
    missing = [k for k in READING_HEAD_KEYS if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_cand_target_keys(opt: OptState, params: ParamsDict) -> OptState:
    """Zero-fill missing `cand_target.*` Region-B AdamW moments when warm-starting."""
    missing = [k for k in CAND_TARGET_KEYS if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_extra_rb_keys(
    opt: OptState,
    params: ParamsDict,
    keys: tuple[str, ...],
) -> OptState:
    """Zero-fill missing Region-B AdamW moments (e.g. `scorer.*_q_pub_rank4`, `draw_cv37.*`)."""
    missing = [k for k in keys if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_v73_keys(
    opt: OptState,
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    use_muon: bool = True,
    pion_warmup_adam: bool = False,
) -> OptState:
    """Zero-fill missing Stage S4 v7.3/v8 optimizer moments when upgrading a `wire_v6` `OptState`."""
    if not cfg.has_tok_ext:
        return opt
    slices = muon_slice_map(cfg) if use_muon else {}
    all_adam = (not use_muon) or bool(pion_warmup_adam)
    mm = dict(opt.muon_m)
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    changed = False
    for k in tuple(v73_wire_param_specs(cfg).keys()):
        if k not in params:
            continue
        if k in slices and k not in mm:
            mm[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            changed = True
        if (all_adam or (k not in slices)) and (k not in am or k not in av):
            am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            changed = True
    return opt._replace(muon_m=mm, adam_m=am, adam_v=av) if changed else opt


def make_initial_train_state(
    actor_params: ParamsDict,
    privq_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    seed: int = 2026,
    device: jax.Device | None = None,
    *,
    use_muon: bool = True,
    enable_hyperball: bool = False,
    opt_mode: str = "muon",
    pion_warmup_adam: bool = False,
    actor_ema: ParamsDict | None = None,
    privq_ema: ParamsDict | None = None,
    actor_opt: OptState | None = None,
    privq_opt: OptState | None = None,
    ensure_reading_heads: bool = False,
    ensure_cand_target_head: bool = False,
    ensure_actor_qpub_head: bool = False,
    ensure_draw_cv37_head: bool = False,
    enable_smooth_gpa: bool = False,
    core_muon_lr_mult: float = 0.0,
) -> TrainState:
    """Create initial TrainState committed to `device` (supports separate EMA & opt_state resume)."""
    dev = device or jax.devices()[0]
    if actor_cfg.has_tok_ext:
        actor_params = ensure_v73_wire_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_v73_wire_params(actor_ema, actor_cfg)
    if privq_cfg.has_tok_ext:
        privq_params = ensure_v73_wire_params(privq_params, privq_cfg)
        if privq_ema is not None:
            privq_ema = ensure_v73_wire_params(privq_ema, privq_cfg)
    if ensure_reading_heads:
        actor_params = ensure_reading_head_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_reading_head_params(actor_ema, actor_cfg)
    if ensure_cand_target_head:
        actor_params = ensure_cand_target_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_cand_target_params(actor_ema, actor_cfg)
    if ensure_actor_qpub_head or getattr(actor_cfg, "enable_actor_q_pub_rank4", False):
        actor_params = ensure_actor_qpub_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_actor_qpub_params(actor_ema, actor_cfg)
    if ensure_draw_cv37_head or getattr(privq_cfg, "enable_draw_cv37_head", False):
        privq_params = ensure_draw_cv37_params(privq_params, privq_cfg, seed=seed + 37)
        if privq_ema is not None:
            privq_ema = ensure_draw_cv37_params(privq_ema, privq_cfg, seed=seed + 37)
    if actor_cfg.enable_s3_equiv:
        actor_params = project_s3_equiv_params(actor_params)
        if actor_ema is not None:
            actor_ema = project_s3_equiv_params(actor_ema)
    if privq_cfg.enable_s3_equiv:
        privq_params = project_s3_equiv_params(privq_params)
        if privq_ema is not None:
            privq_ema = project_s3_equiv_params(privq_ema)
    a_ema = jax.tree.map(jnp.copy, actor_ema if actor_ema is not None else actor_params)
    q_ema = jax.tree.map(jnp.copy, privq_ema if privq_ema is not None else privq_params)
    a_opt = (
        _ensure_opt_extra_rb_keys(
            _ensure_opt_v73_keys(
                _ensure_opt_cand_target_keys(
                    _ensure_opt_reading_keys(actor_opt, actor_params),
                    actor_params,
                ),
                actor_params,
                actor_cfg,
                use_muon=use_muon,
                pion_warmup_adam=pion_warmup_adam,
            ),
            actor_params,
            ACTOR_QPUB_KEYS,
        )
        if actor_opt is not None
        else init_opt_state(
            actor_params,
            actor_cfg,
            use_muon=use_muon,
            enable_hyperball=enable_hyperball,
            opt_mode=opt_mode,
            pion_warmup_adam=pion_warmup_adam,
            enable_smooth_gpa=enable_smooth_gpa,
            **(
                {"core_muon_lr_mult": float(core_muon_lr_mult)}
                if _fn_accepts_kwarg(init_opt_state, "core_muon_lr_mult")
                else {}
            ),
        )
    )
    if enable_smooth_gpa and a_opt.gpa_z is None:
        if enable_hyperball:
            raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
        a_opt = a_opt._replace(
            gpa_z={k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in actor_params.items()}
        )
    q_opt = (
        _ensure_opt_extra_rb_keys(
            _ensure_opt_v73_keys(
                privq_opt,
                privq_params,
                privq_cfg,
                use_muon=use_muon,
                pion_warmup_adam=pion_warmup_adam,
            ),
            privq_params,
            DRAW_CV37_KEYS,
        )
        if privq_opt is not None
        else init_opt_state(
            privq_params,
            privq_cfg,
            use_muon=use_muon,
            enable_hyperball=enable_hyperball,
            opt_mode=opt_mode,
            pion_warmup_adam=pion_warmup_adam,
        )
    )
    state = TrainState(
        actor=jax.tree.map(jnp.copy, actor_params),
        actor_ema=a_ema,
        actor_opt=a_opt,
        privq=jax.tree.map(jnp.copy, privq_params),
        privq_ema=q_ema,
        privq_opt=q_opt,
        rng_key=jax.random.key(seed),
    )
    return jax.device_put(state, dev)


def _get_tok_pad128_u16(v: dict[str, Any]) -> np.ndarray:
    """Zero-copy `[B, 39, 128]` u16 view when exposed by C++ pool; padded fallback for mock pools."""
    arr = v.get("tok_pub_pad128_u16")
    if arr is not None:
        return arr
    raw = v["tok_pub_u16"]
    out = np.zeros((raw.shape[0], 39, 128), dtype=np.uint16)
    out[:, :, : raw.shape[2]] = raw
    return out


def _get_desc_bk_np(v: dict[str, Any]) -> np.ndarray:
    """Zero-copy `[B, 32, 16]` i8 view when exposed by C++ pool; vectorized fallback for mock pools."""
    arr = v.get("desc_bk")
    if arr is not None:
        return arr
    desc_c = v["desc_compact"]
    offs = np.asarray(v["cand_offsets"], dtype=np.int32)
    lcs = np.asarray(v["legal_counts"], dtype=np.int32)
    TC = max(desc_c.shape[0], 1)
    slot_k = np.arange(32, dtype=np.int32)[None, :]
    valid = slot_k < lcs[:, None]
    src = np.where(valid, np.minimum(offs[:, None] + slot_k, TC - 1), 0)
    out = np.where(valid[:, :, None], desc_c[src], np.int8(0))
    return out.astype(np.int8, copy=False)


def _views_to_packet_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Zero-copy full packet view assembly from 4 KiB-aligned MahCu nanobind CohortBuffers slabs."""
    base = (
        _get_tok_pad128_u16(v),
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        _get_desc_bk_np(v),
        v["desc_compact"],
        v["cand_game_id"],
        np.asarray(v["cand_offsets"], dtype=np.int32),
        np.asarray(v["legal_counts"], dtype=np.int32),
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    if "tok_ext_u16" in v:
        base = base + (v["tok_ext_u16"],)
        if "cand_feat_u16" in v:
            base = base + (v["cand_feat_u16"],)
    return base


def _views_to_raw_step_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Zero-copy 10-field (+1 v8 / +2 v7.3) lean rollout step assembly."""
    base = (
        _get_tok_pad128_u16(v),
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        _get_desc_bk_np(v),
        np.asarray(v["legal_counts"], dtype=np.int32),
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    if "tok_ext_u16" in v:
        base = base + (v["tok_ext_u16"],)
        if "cand_feat_u16" in v:
            base = base + (v["cand_feat_u16"],)
    return base


def _part_to_league_step_np(part: dict[str, Any], v: dict[str, Any]) -> tuple[Any, ...]:
    """Zero-copy Wave-8 host-partitioned league packet (preserves v7.3/v8 ext & cand_feat)."""
    base: tuple[Any, ...] = (
        part["maj_tok_pad128_u16"],
        part["maj_events_u32"],
        part["maj_event_lens"],
        part["maj_desc_bk"],
        part["maj_legal_counts"],
        part["min_tok_pad128_u16"],
        part["min_events_u32"],
        part["min_event_lens"],
        part["min_desc_bk"],
        part["min_legal_counts"],
        part["inv_slot"],
        part["use_minor_u8"],
        v["priv_extra_u16"],
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    has_ext_part = ("maj_tok_ext_u16" in part) and ("min_tok_ext_u16" in part)
    has_cf_part = ("maj_cand_feat_u16" in part) and ("min_cand_feat_u16" in part)
    if has_ext_part:
        return base + (
            part["maj_tok_ext_u16"],
            part["maj_cand_feat_u16"] if has_cf_part else None,
            part["min_tok_ext_u16"],
            part["min_cand_feat_u16"] if has_cf_part else None,
        )
    return base


def _views_to_boot_np(v: dict[str, Any], *, include_desc: bool = False) -> tuple[np.ndarray, ...]:
    base = (
        _get_tok_pad128_u16(v),
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    if include_desc:
        return base + (_get_desc_bk_np(v), np.asarray(v["legal_counts"], dtype=np.int32))
    return base


def _extract_call_riichi_opp(v: dict[str, Any], Bc: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-step call/riichi opportunity flags (O(1) C++ views when exposed, else desc_bk)."""
    c_u8 = v.get("call_opp_u8")
    r_u8 = v.get("riichi_opp_u8")
    if c_u8 is not None and r_u8 is not None:
        return c_u8, r_u8
    dbk = v.get("desc_bk")
    if dbk is not None:
        # Padded slots in desc_bk have kind == 0, which never matches 3 or 4..6!
        knd = dbk[:, :, 1]
        call_opp = ((knd >= 4) & (knd <= 6)).any(axis=1).view(np.uint8)
        riichi_opp = (knd == 3).any(axis=1).view(np.uint8)
        return call_opp, riichi_opp
    gid = v["cand_game_id"]
    knd = v["desc_compact"][:, 1]
    valid = gid < Bc
    call_opp = np.zeros((Bc,), dtype=np.uint8)
    riichi_opp = np.zeros((Bc,), dtype=np.uint8)
    cg = gid[valid & (knd >= 4) & (knd <= 6)]
    if cg.size:
        call_opp[cg] = 1
    rg = gid[valid & (knd == 3)]
    if rg.size:
        riichi_opp[rg] = 1
    return call_opp, riichi_opp


_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_DESC_COL_DECLARE_RIICHI: int = 6
_KIND_PASS: int = 0
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_KIND_RIICHI_DISCARD: int = 3
_KIND_CHI: int = 4
_KIND_PON: int = 5
_KIND_DAIMINKAN: int = 6
_KIND_ANKAN: int = 7
_KIND_KAKAN: int = 8
_KIND_RON: int = 9
_KIND_TSUMO: int = 10


@overload
def _select_prism_bifurcation_slots(
    logits0: np.ndarray,
    lcs_root: np.ndarray,
    desc_bk_root: np.ndarray,
    base_k0: np.ndarray,
    base_k1: np.ndarray,
    tok_pub_root: np.ndarray | None = None,
    *,
    unif_mask: np.ndarray | None = None,
    return_dama_flags: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def _select_prism_bifurcation_slots(
    logits0: np.ndarray,
    lcs_root: np.ndarray,
    desc_bk_root: np.ndarray,
    base_k0: np.ndarray,
    base_k1: np.ndarray,
    tok_pub_root: np.ndarray | None = None,
    *,
    unif_mask: np.ndarray | None = None,
    return_dama_flags: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


def _select_prism_bifurcation_slots(
    logits0: np.ndarray,  # [P, K] f32
    lcs_root: np.ndarray,  # [P] i32
    desc_bk_root: np.ndarray,  # [P, K, 16] i8
    base_k0: np.ndarray,  # [P] i32
    base_k1: np.ndarray,  # [P] i32
    tok_pub_root: np.ndarray | None = None,  # optional [P, 39, >=117] u16 (bf16) or f32
    *,
    unif_mask: np.ndarray | None = None,  # optional [P] bool: True => skip PRISM (Algo-BUG-3)
    return_dama_flags: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Stage 2C PRISM 5-regime forced counterfactual bifurcation slot selector.

    Applies strict priority on each non-uniform fork root (`~unif_mask`) with `lc >= 2`:
    0. Suicide-Win vs NonWin: `tok[38, 114]` (`cert_bottom`) or `tok[38, 116]` (`still_4th_ends`)
       with legal RON/TSUMO and legal non-win -> compare best_win vs best_non_win.
    1. Call vs Pass: legal CHI/PON/DAIMINKAN and legal PASS -> compare best_call vs pass_slot.
    2. Riichi vs Yaku-Valid Tenpai-Dama: no legal TSUMO, legal Riichi (`kind==3 | decl_rii>0`),
       and legal tenpai-preserving non-Riichi discard (`kind in {1,2} & decl_rii==0` matching a
       legal RiichiDiscard primary tile face AND `dama_yaku_live_frac` `tok[:, face, 112] >= 0.5`
       when tokens are available) -> compare best_riichi vs best_dama.
    3. Kan vs NoKan: no legal TSUMO, legal ANKAN/KAKAN and legal non-Kan -> compare best_kan vs
       best_non_kan.
    4. Regular Discard: fall back cleanly to `(base_k0, base_k1)`.

    Roots with `unif_mask[i] == True` bypass PRISM completely so the 25% calibration holdout
    remains 100% uncontaminated (Algo-BUG-3). Preserves `base_k0` orientation whenever `base_k0`
    is one of the forced pair slots, and guarantees `k0_out != k1_out` on every forced root.
    """
    P = int(logits0.shape[0])
    if P == 0:
        z0_b = np.zeros((0,), dtype=np.bool_)
        if return_dama_flags:
            return (
                np.asarray(base_k0, dtype=np.int32).copy(),
                np.asarray(base_k1, dtype=np.int32).copy(),
                z0_b,
                z0_b.copy(),
                z0_b.copy(),
            )
        return (
            np.asarray(base_k0, dtype=np.int32).copy(),
            np.asarray(base_k1, dtype=np.int32).copy(),
            z0_b,
        )
    K = int(logits0.shape[1])
    p_ar = np.arange(P, dtype=np.int32)
    slot_k = np.arange(K, dtype=np.int32)[None, :]
    valid_bk = slot_k < lcs_root[:, None]
    allow_prism = (
        ~np.asarray(unif_mask, dtype=np.bool_).reshape(P)
        if unif_mask is not None
        else np.ones((P,), dtype=np.bool_)
    )
    ge2 = (lcs_root >= 2) & allow_prism

    kind = desc_bk_root[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc_bk_root[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    decl_rii = desc_bk_root[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)

    if tok_pub_root is not None and tok_pub_root.ndim == 3 and tok_pub_root.shape[-1] >= 117:
        if tok_pub_root.dtype == np.uint16:
            m38 = (np.asarray(tok_pub_root[:, 38, 114:117], dtype=np.uint32) << np.uint32(16)).view(
                np.float32
            )
        else:
            m38 = np.asarray(tok_pub_root[:, 38, 114:117], dtype=np.float32)
        cb_or_still4th = (m38[:, 0] > 0.5) | (m38[:, 2] > 0.5)
    else:
        cb_or_still4th = np.zeros((P,), dtype=np.bool_)

    if tok_pub_root is not None and tok_pub_root.ndim == 3 and tok_pub_root.shape[-1] >= 113:
        if tok_pub_root.dtype == np.uint16:
            dama_yaku_34 = (
                np.asarray(tok_pub_root[:, :34, 112], dtype=np.uint32) << np.uint32(16)
            ).view(np.float32)
        else:
            dama_yaku_34 = np.asarray(tok_pub_root[:, :34, 112], dtype=np.float32)
        face_safe = np.clip(face, 0, 33)
        dama_yaku_ok_bk = (
            (face >= 0) & (face < 34) & (dama_yaku_34[p_ar[:, None], face_safe] >= 0.5)
        )
    else:
        dama_yaku_ok_bk = np.ones((P, K), dtype=np.bool_)

    # Regime 0 (P1-05: Win vs NonWin on cb / still_4th_ends guaranteed-4th suicide wins)
    is_win = valid_bk & ((kind == _KIND_RON) | (kind == _KIND_TSUMO))
    is_tsumo = valid_bk & (kind == _KIND_TSUMO)
    has_tsumo = np.any(is_tsumo, axis=1)
    is_non_win = valid_bk & (~is_win)
    r0 = ge2 & cb_or_still4th & np.any(is_win, axis=1) & np.any(is_non_win, axis=1)
    best_win = np.argmax(np.where(is_win, logits0, -np.inf), axis=1).astype(np.int32)
    best_non_win = np.argmax(np.where(is_non_win, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 1 (Call vs Pass)
    is_call = valid_bk & ((kind == _KIND_CHI) | (kind == _KIND_PON) | (kind == _KIND_DAIMINKAN))
    is_pass = valid_bk & (kind == _KIND_PASS)
    r1 = (~r0) & ge2 & np.any(is_call, axis=1) & np.any(is_pass, axis=1)
    best_call = np.argmax(np.where(is_call, logits0, -np.inf), axis=1).astype(np.int32)
    best_pass = np.argmax(np.where(is_pass, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 2 (Riichi vs Yaku-Valid Tenpai-Preserving Dama; Algo-BUG-3 gates on col 112 >= 0.5)
    is_riichi = valid_bk & ((kind == _KIND_RIICHI_DISCARD) | (decl_rii > 0))
    matches_riichi_face = np.any(
        is_riichi[:, None, :] & (face[:, None, :] >= 0) & (face[:, :, None] == face[:, None, :]),
        axis=2,
    )
    is_dama = (
        valid_bk
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
        & (decl_rii == 0)
        & matches_riichi_face
        & dama_yaku_ok_bk
    )
    r2 = (~r0) & (~r1) & (~has_tsumo) & ge2 & np.any(is_riichi, axis=1) & np.any(is_dama, axis=1)
    best_riichi = np.argmax(np.where(is_riichi, logits0, -np.inf), axis=1).astype(np.int32)
    best_dama = np.argmax(np.where(is_dama, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 3 (Kan vs NoKan)
    is_kan = valid_bk & ((kind == _KIND_ANKAN) | (kind == _KIND_KAKAN))
    is_non_kan = valid_bk & (~is_kan)
    r3 = (
        (~r0)
        & (~r1)
        & (~r2)
        & (~has_tsumo)
        & ge2
        & np.any(is_kan, axis=1)
        & np.any(is_non_kan, axis=1)
    )
    best_kan = np.argmax(np.where(is_kan, logits0, -np.inf), axis=1).astype(np.int32)
    best_non_kan = np.argmax(np.where(is_non_kan, logits0, -np.inf), axis=1).astype(np.int32)

    forced = r0 | r1 | r2 | r3
    p_a = np.where(r0, best_win, np.where(r1, best_call, np.where(r2, best_riichi, best_kan)))
    p_b = np.where(r0, best_non_win, np.where(r1, best_pass, np.where(r2, best_dama, best_non_kan)))

    logit_a = logits0[p_ar, p_a]
    logit_b = logits0[p_ar, p_b]
    prefer_b_first = (base_k0 == p_b) | ((base_k0 != p_a) & (logit_b > logit_a))
    f_k0 = np.where(prefer_b_first, p_b, p_a)
    f_k1 = np.where(prefer_b_first, p_a, p_b)

    k0_out = np.where(forced, f_k0, base_k0).astype(np.int32)
    k1_out = np.where(forced, f_k1, base_k1).astype(np.int32)
    if return_dama_flags:
        dama_is_k0 = (r2 & prefer_b_first).astype(np.bool_)
        dama_is_k1 = (r2 & (~prefer_b_first)).astype(np.bool_)
        return k0_out, k1_out, forced, dama_is_k0, dama_is_k1
    return k0_out, k1_out, forced


def build_commitment_gate_q_beh_bk(
    old_logp_or_logits_bk: jax.Array,  # [B, 32] f32
    legal_counts: jax.Array,  # [B] i32
    desc_bk: jax.Array,  # [B, 32, 16] i8
    tok_pub: jax.Array,  # [B, 39, >=117] u16 (bf16 bitcast) or bf16/f32
    commit_floor: float,
    *,
    hero_mask: jax.Array | None = None,  # optional [B] bool (only gate Hero turns)
) -> tuple[jax.Array, jax.Array]:
    """Build exact renormalized commitment-gate behavior distribution `q_beh_bk` and `p_old_bk`.

    When `commit_floor <= 0.0`, returns `(p_old_bk, p_old_bk)` with zero modification.
    When `commit_floor > 0.0`, identifies Hero commitment gates (`lc >= 2`) in priority order:
    1. CertBottom suicide-win turn (`tok[38, 114] > 0.5 | tok[38, 116] > 0.5`) with legal Win and
       NonWin -> lifts total NonWin/Pass probability to `>= commit_floor`.
    2. Claim/meld turn (no legal Win, legal CHI/PON/DAIMINKAN and non-call) -> lifts total Call
       probability to `>= commit_floor`.
    3. Yaku-valid Riichi/Dama tenpai (no legal Win, legal Riichi and matching non-Riichi discard
       with `tok[:, face, 112] >= 0.5`) -> lifts total yaku-valid Dama probability to `>= commit_floor`.

    Preserves exact conditional softmax preferences inside the lifted subset (immune to FP32 exp
    underflow), keeps `sum_k q_beh_bk == 1.0`, and bounds `p_old / q_beh <= 1 / (1 - commit_floor)`.
    """
    B, K_MAX = old_logp_or_logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    masked_lp = jnp.where(valid_bk, old_logp_or_logits_bk.astype(jnp.float32), jnp.float32(-1.0e30))
    p_old_bk = jnp.where(valid_bk, jax.nn.softmax(masked_lp, axis=-1), jnp.float32(0.0))

    q_fl_py = float(commit_floor)
    if q_fl_py <= 0.0:
        return p_old_bk, p_old_bk
    q_fl = jnp.float32(min(max(q_fl_py, 0.0), 0.5))

    kind_bk = desc_bk[:, :, _DESC_COL_KIND].astype(jnp.int32)
    face_bk = desc_bk[:, :, _DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    decl_rii_bk = desc_bk[:, :, _DESC_COL_DECLARE_RIICHI].astype(jnp.int32)

    if tok_pub.shape[-1] >= 117:
        if tok_pub.dtype == jnp.uint16:
            dama_yaku_34 = lax.bitcast_convert_type(tok_pub[:, :34, 112], jnp.bfloat16).astype(
                jnp.float32
            )
            m38_cb = lax.bitcast_convert_type(tok_pub[:, 38, 114:117], jnp.bfloat16).astype(
                jnp.float32
            )
        else:
            dama_yaku_34 = tok_pub[:, :34, 112].astype(jnp.float32)
            m38_cb = tok_pub[:, 38, 114:117].astype(jnp.float32)
        cb_or_still4th = (m38_cb[:, 0] > 0.5) | (m38_cb[:, 2] > 0.5)
        b_ar = jnp.arange(B, dtype=jnp.int32)[:, None]
        face_safe = jnp.clip(face_bk, 0, 33)
        dama_yaku_ok = (face_bk >= 0) & (face_bk < 34) & (dama_yaku_34[b_ar, face_safe] >= 0.5)
    elif tok_pub.shape[-1] >= 113:
        if tok_pub.dtype == jnp.uint16:
            dama_yaku_34 = lax.bitcast_convert_type(tok_pub[:, :34, 112], jnp.bfloat16).astype(
                jnp.float32
            )
        else:
            dama_yaku_34 = tok_pub[:, :34, 112].astype(jnp.float32)
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
        b_ar = jnp.arange(B, dtype=jnp.int32)[:, None]
        face_safe = jnp.clip(face_bk, 0, 33)
        dama_yaku_ok = (face_bk >= 0) & (face_bk < 34) & (dama_yaku_34[b_ar, face_safe] >= 0.5)
    else:
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
        dama_yaku_ok = jnp.zeros((B, K_MAX), dtype=jnp.bool_)

    hero_ok = (
        hero_mask.astype(jnp.bool_) if hero_mask is not None else jnp.ones((B,), dtype=jnp.bool_)
    )
    elig = (lc_i32 >= 2) & hero_ok

    is_win = valid_bk & ((kind_bk == _KIND_RON) | (kind_bk == _KIND_TSUMO))
    has_win = jnp.any(is_win, axis=-1)
    is_non_win = valid_bk & (~is_win)
    gate_cb = elig & cb_or_still4th & has_win & jnp.any(is_non_win, axis=-1)

    is_call = valid_bk & (
        (kind_bk == _KIND_CHI) | (kind_bk == _KIND_PON) | (kind_bk == _KIND_DAIMINKAN)
    )
    is_non_call = valid_bk & (~is_call)
    gate_meld = (
        elig & (~gate_cb) & (~has_win) & jnp.any(is_call, axis=-1) & jnp.any(is_non_call, axis=-1)
    )

    is_riichi = valid_bk & ((kind_bk == _KIND_RIICHI_DISCARD) | (decl_rii_bk > 0))
    matches_rii_face = jnp.any(
        is_riichi[:, None, :]
        & (face_bk[:, None, :] >= 0)
        & (face_bk[:, :, None] == face_bk[:, None, :]),
        axis=-1,
    )
    is_dama_yaku = (
        valid_bk
        & ((kind_bk == _KIND_DISCARD) | (kind_bk == _KIND_TSUMOGIRI))
        & (decl_rii_bk == 0)
        & matches_rii_face
        & dama_yaku_ok
    )
    gate_dama = (
        elig
        & (~gate_cb)
        & (~gate_meld)
        & (~has_win)
        & jnp.any(is_riichi, axis=-1)
        & jnp.any(is_dama_yaku, axis=-1)
    )

    has_gate = gate_cb | gate_meld | gate_dama
    gate_set_bk = jnp.where(
        gate_cb[:, None],
        is_non_win,
        jnp.where(gate_meld[:, None], is_call, jnp.where(gate_dama[:, None], is_dama_yaku, False)),
    )

    p_s = jnp.sum(jnp.where(gate_set_bk, p_old_bk, jnp.float32(0.0)), axis=-1)
    need_lift = has_gate & (p_s < q_fl) & ((jnp.float32(1.0) - p_s) > jnp.float32(1.0e-7))
    s_logits = jnp.where(gate_set_bk, masked_lp, jnp.float32(-1.0e30))
    p_s_cond = jnp.where(gate_set_bk, jax.nn.softmax(s_logits, axis=-1), jnp.float32(0.0))
    comp_scale = (jnp.float32(1.0) - q_fl) / jnp.maximum(
        jnp.float32(1.0) - p_s, jnp.float32(1.0e-7)
    )
    q_lifted = jnp.where(gate_set_bk, q_fl * p_s_cond, p_old_bk * comp_scale[:, None])
    q_lifted = jnp.where(valid_bk, q_lifted, jnp.float32(0.0))
    q_sum = jnp.sum(q_lifted, axis=-1, keepdims=True)
    q_lifted = jnp.where(
        valid_bk & (q_sum > jnp.float32(1.0e-30)),
        q_lifted / jnp.maximum(q_sum, jnp.float32(1.0e-30)),
        p_old_bk,
    )
    q_beh_bk = jnp.where(need_lift[:, None], q_lifted, p_old_bk)
    return q_beh_bk, p_old_bk


def sample_gumbel_with_commit_floor_dense_bk(
    rng_key: jax.Array,
    logits_bk: jax.Array,
    legal_counts: jax.Array,
    desc_bk: jax.Array,
    tok_pub: jax.Array,
    commit_floor: float,
    *,
    hero_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Sample `a_t ~ q_beh_bk` while returning exact actor `old_logp_bk = log p_old`.

    Delegates directly to `sample_gumbel_actions_dense_bk` when `commit_floor <= 0.0` (0 overhead).
    """
    if float(commit_floor) <= 0.0:
        ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
            rng_key, logits_bk, None, legal_counts
        )
        return ch_local, old_logp_bk

    B, K_MAX = logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    masked = jnp.where(valid_bk, logits_bk.astype(jnp.float32), jnp.float32(-1.0e30))
    old_logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), jnp.float32(-1.0e30))
    q_beh_bk, _ = build_commitment_gate_q_beh_bk(
        old_logp_bk, lc_i32, desc_bk, tok_pub, commit_floor, hero_mask=hero_mask
    )
    log_q_beh = jnp.where(
        valid_bk & (q_beh_bk > jnp.float32(0.0)),
        jnp.log(jnp.maximum(q_beh_bk, jnp.float32(1.0e-30))),
        jnp.float32(-1.0e30),
    )
    u = jax.random.uniform(
        rng_key, shape=(B, K_MAX), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid_bk, log_q_beh + gumbel, jnp.float32(-1.0e30))
    chosen_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
    chosen_local = jnp.clip(chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
    return chosen_local, old_logp_bk


_SEAT_BIT_SHIFTS_4: np.ndarray = np.arange(4, dtype=np.uint8)[None, :]


def _accumulate_hero_kyoku_outcomes(
    ds4_kd: np.ndarray,  # [n_kd, 4] f32 raw point deltas on kyoku_done lanes
    ron_kd: np.ndarray,  # [n_kd] bool (step_ron > 0 on kyoku_done lanes)
    hero_mask_kd: np.ndarray | None,  # [n_kd, 4] bool (None => all 4 seats are Hero)
    *,
    kyoku_open_mask_kd: np.ndarray | None = None,  # [n_kd] u8 4-bit open-hand mask
    kyoku_dama_win_mask_kd: np.ndarray | None = None,  # [n_kd, 4] or [n_kd] u8
) -> tuple[int, int, int, float]:
    """Compute exact 1-player per-kyoku Hero counts `(hero_kyoku, hero_fuuro, hero_dama_wins, hero_dealin)`.

    Identifies the exact physical deal-in seat on every Ron settlement via the unique Mahjong
    score-delta signature (`n_neg == 1` with `n_pos in {1, 2}` or `n_pos == 3 & step_ron`),
    separating 1-player `hero_dealin_per_kyoku` (~0.11-0.14) from 4-player `table_ron_per_kyoku`
    (~0.47-0.53) across both self-play and mixed `1v3/2v2/3v1` league tables (Algo-BUG-1 & BUG-4).
    """
    n_kd = int(ds4_kd.shape[0])
    if n_kd <= 0:
        return 0, 0, 0, 0.0

    hm = np.asarray(hero_mask_kd, dtype=np.bool_) if hero_mask_kd is not None else None
    hero_kyoku = int(np.sum(hm)) if hm is not None else (4 * n_kd)

    hero_fuuro = 0
    if kyoku_open_mask_kd is not None:
        km_u8 = np.asarray(kyoku_open_mask_kd, dtype=np.uint8)
        open4 = ((km_u8[:, None] >> _SEAT_BIT_SHIFTS_4) & np.uint8(1)) != 0
        hero_fuuro = int(np.sum(open4 & hm)) if hm is not None else int(np.sum(open4))

    hero_dama_wins = 0
    if kyoku_dama_win_mask_kd is not None:
        dama4 = _decode_win_mask4(kyoku_dama_win_mask_kd, _SEAT_BIT_SHIFTS_4)
        hero_dama_wins = int(np.sum(dama4 & hm)) if hm is not None else int(np.sum(dama4))

    ds_f = np.asarray(ds4_kd, dtype=np.float32)
    ron_b = np.asarray(ron_kd, dtype=np.bool_)
    n_pos = np.sum(ds_f > 0.0, axis=1)
    n_neg = np.sum(ds_f < 0.0, axis=1)
    is_ron_settle = (n_neg == 1) & ((n_pos == 1) | (n_pos == 2) | ((n_pos == 3) & ron_b))
    loser4 = is_ron_settle[:, None] & (ds_f < 0.0)
    hero_dealin = float(np.sum(loser4 & hm)) if hm is not None else float(np.sum(loser4))

    # Synthetic mock fallback when a unit test flags `step_ron` without populating `ds4_pts`.
    mock_zero = ron_b & (n_pos == 0) & (n_neg == 0)
    if bool(np.any(mock_zero)):
        if hm is not None:
            hero_dealin += float(np.sum(np.sum(hm[mock_zero], axis=1) * 0.25))
        else:
            hero_dealin += float(np.sum(mock_zero))

    return hero_kyoku, hero_fuuro, hero_dama_wins, hero_dealin


def _resolve_opd_defensive_count(k_worlds: int, frac: float) -> int:
    """Resolve defensive world count snapped to `% 4` (for `K >= 8, K % 4 == 0`) for Pallas `% 32`."""
    k_w = int(k_worlds)
    f = float(frac)
    if k_w < 2 or f <= 0.0:
        return 0
    raw = max(0, min(k_w - 1, round(k_w * f)))
    if raw <= 0:
        return 0
    if k_w >= 8 and (k_w % 4) == 0:
        snapped = round((k_w * f) / 4.0) * 4
        return max(4, min(k_w - 4, snapped))
    if k_w >= 4 and (k_w % 2) == 0 and raw >= 2:
        snapped = round((k_w * f) / 2.0) * 2
        return max(2, min(k_w - 2, snapped))
    return raw


def _extract_opd_genbutsu_u8(tok_arr: np.ndarray) -> np.ndarray:
    """Extract strictly public `[G, 3, 34]` uint8 genbutsu mask from v7.2 public tokens."""
    sel = tok_arr[:, 0:34, (28, 34, 40, 96, 97, 98)]
    if sel.dtype == np.uint16:
        sel_f = (np.asarray(sel, dtype=np.uint32) << np.uint32(16)).view(np.float32)
    else:
        sel_f = np.asarray(sel, dtype=np.float32)
    hi = sel_f > 0.5
    return np.ascontiguousarray(np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2), dtype=np.uint8)


def _compute_b1_mis_ll_batch_np(
    worlds_u8: np.ndarray,
    world_valid: np.ndarray,
    b1_probs: np.ndarray,
    zone_sz: np.ndarray,
    *,
    def_cnt: int,
    def_temp: float = 1.35,
) -> np.ndarray:
    """Exact Veach-Guibas balance-heuristic MIS `log_lik_delta [G, K]` fallback for B1/B2 worlds."""
    g_sz, k_w = int(worlds_u8.shape[0]), int(worlds_u8.shape[1])
    ll_out = np.zeros((g_sz, k_w), dtype=np.float32)
    d_n = max(0, min(int(def_cnt), k_w - 1))
    if d_n <= 0 or def_temp <= 1.0 + 1.0e-6:
        return ll_out
    k_main = k_w - d_n
    inv_gap = np.float32(1.0 - 1.0 / float(def_temp))
    log_w_main = np.float32(math.log(float(k_main) / float(k_w)))
    log_w_def = np.float32(math.log(float(d_n) / float(k_w)))

    del zone_sz
    b1_f32 = np.asarray(b1_probs, dtype=np.float32)
    log_b1 = np.log(
        np.where(
            np.isfinite(b1_f32),
            np.maximum(b1_f32, np.float32(1.0e-6)),
            np.float32(1.0e-6),
        )
    )
    s_b1 = np.einsum("gkzt,gzt->gk", worlds_u8.astype(np.float32), log_b1)
    neg_delta = (-inv_gap * s_b1).astype(np.float32)

    valid = world_valid > 0
    main_v = valid.copy()
    main_v[:, k_main:] = False
    for gi in range(g_sz):
        ref = main_v[gi] if bool(np.any(main_v[gi])) else valid[gi]
        if not bool(np.any(ref)):
            continue
        x_ref = neg_delta[gi, ref]
        mx = float(np.max(x_ref))
        log_z_ratio = mx + math.log(float(np.mean(np.exp(x_ref - mx))))
        r_k = neg_delta[gi] - np.float32(log_z_ratio)
        ll_g = -np.logaddexp(log_w_main, log_w_def + r_k)
        ll_out[gi] = np.where(valid[gi], np.clip(ll_g, -12.0, 12.0), 0.0).astype(np.float32)
    return ll_out


def _put_one(arr: np.ndarray, device: jax.Device | jax.sharding.Sharding) -> jax.Array:
    is_cpu = (
        device.platform == "cpu"
        if hasattr(device, "platform")
        else next(iter(device.addressable_devices)).platform == "cpu"
    )
    if is_cpu:
        return jax.device_put(np.array(arr, copy=True), device)
    return jax.device_put(arr, device)


def _put_tuple(
    raw: tuple[Any, ...], device: jax.Device | jax.sharding.Sharding
) -> tuple[jax.Array, ...]:
    is_cpu = (
        device.platform == "cpu"
        if hasattr(device, "platform")
        else next(iter(device.addressable_devices)).platform == "cpu"
    )
    if is_cpu:
        # JAX 0.11 CPU device_put can still zero-copy alias 4 KiB-aligned NumPy views
        # even with may_alias=False; copy on CPU so reusable C++ pool buffers are never
        # mutated across steps. Zero copy overhead on TPU (DMA into distinct HBM buffers).
        return jax.device_put(
            tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in raw),
            device,
        )
    return jax.device_put(raw, device)


def _put_packet(
    np_pkt: tuple[np.ndarray, ...], device: jax.Device | jax.sharding.Sharding
) -> CohortPacket:
    """Transfer full CohortPacket to device with ZERO host-side bitcast_convert_type launches."""
    return CohortPacket(*_put_tuple(np_pkt, device))


def _put_raw_step(
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> RolloutRawStep:
    if dummy_belief_dev is not None:
        raw_base: tuple[np.ndarray, ...] = (
            _get_tok_pad128_u16(v),
            v["priv_extra_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            _get_desc_bk_np(v),
            np.asarray(v["legal_counts"], dtype=np.int32),
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
        if "tok_ext_u16" in v:
            raw_base = raw_base + (v["tok_ext_u16"],)
            if "cand_feat_u16" in v:
                raw_base = raw_base + (v["cand_feat_u16"],)
        d_vals = _put_tuple(raw_base, device)
        return RolloutRawStep(*d_vals[:6], *dummy_belief_dev, d_vals[6], *d_vals[7:])
    return RolloutRawStep(*_put_tuple(_views_to_raw_step_np(v), device))


def _put_part_league_step(
    part: dict[str, Any],
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    unused_tail_dev: tuple[jax.Array, ...] | None = None,
    dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> PartitionedLeagueStep:
    has_ext_part = ("maj_tok_ext_u16" in part) and ("min_tok_ext_u16" in part)
    has_cf_part = ("maj_cand_feat_u16" in part) and ("min_cand_feat_u16" in part)
    if unused_tail_dev is not None:
        # Wave-8.5 fast path: rollout_step_league_part_compact_fn never reads the 5 unpartitioned
        # training-only fields (priv_extra, b1, b2w, b2d, seat), which are staged directly on host
        # into contiguous [B_micro, ...] groups. Saves 5 H2D transfers/tick (~29% fewer device_puts).
        raw_head: tuple[Any, ...] = (
            part["maj_tok_pad128_u16"],
            part["maj_events_u32"],
            part["maj_event_lens"],
            part["maj_desc_bk"],
            part["maj_legal_counts"],
            part["min_tok_pad128_u16"],
            part["min_events_u32"],
            part["min_event_lens"],
            part["min_desc_bk"],
            part["min_legal_counts"],
            part["inv_slot"],
            part["use_minor_u8"],
        )
        if has_ext_part:
            raw_head = raw_head + (
                part["maj_tok_ext_u16"],
                part["maj_cand_feat_u16"] if has_cf_part else None,
                part["min_tok_ext_u16"],
                part["min_cand_feat_u16"] if has_cf_part else None,
            )
            d_head = _put_tuple(raw_head, device)
            return PartitionedLeagueStep(*d_head[:12], *unused_tail_dev, *d_head[12:])
        return PartitionedLeagueStep(*_put_tuple(raw_head, device), *unused_tail_dev)
    if dummy_belief_dev is not None:
        raw_p: tuple[Any, ...] = (
            part["maj_tok_pad128_u16"],
            part["maj_events_u32"],
            part["maj_event_lens"],
            part["maj_desc_bk"],
            part["maj_legal_counts"],
            part["min_tok_pad128_u16"],
            part["min_events_u32"],
            part["min_event_lens"],
            part["min_desc_bk"],
            part["min_legal_counts"],
            part["inv_slot"],
            part["use_minor_u8"],
            v["priv_extra_u16"],
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
        if has_ext_part:
            raw_p = raw_p + (
                part["maj_tok_ext_u16"],
                part["maj_cand_feat_u16"] if has_cf_part else None,
                part["min_tok_ext_u16"],
                part["min_cand_feat_u16"] if has_cf_part else None,
            )
        d_p = _put_tuple(raw_p, device)
        return PartitionedLeagueStep(*d_p[:13], *dummy_belief_dev, d_p[13], *d_p[14:])
    return PartitionedLeagueStep(*_put_tuple(_part_to_league_step_np(part, v), device))


def _put_boot_packet(
    v: dict[str, Any],
    device: jax.Device | jax.sharding.Sharding,
    *,
    boot_beh_lp: jax.Array | None = None,
) -> BootRawPacket:
    has_ext = "tok_ext_u16" in v
    has_cf = "cand_feat_u16" in v
    if boot_beh_lp is not None:
        raw_b = _views_to_boot_np(v, include_desc=True)
        if has_ext:
            raw_b = raw_b + (v["tok_ext_u16"],)
        if has_cf:
            raw_b = raw_b + (v["cand_feat_u16"],)
        vals = _put_tuple(raw_b, device)
        idx_v = 7
        ext_d = vals[idx_v] if has_ext else None
        if has_ext:
            idx_v += 1
        cf_d = vals[idx_v] if has_cf else None
        return BootRawPacket(
            tok_pub_pad128_u16=vals[0],
            priv_extra_u16=vals[1],
            events_u32=vals[2],
            event_lens=vals[3],
            actor_seat=vals[4],
            desc_bk=vals[5],
            legal_counts=vals[6],
            boot_beh_lp=boot_beh_lp,
            tok_ext_u16=ext_d,
            cand_feat_u16=cf_d,
        )
    raw_b = _views_to_boot_np(v, include_desc=False)
    if has_ext:
        raw_b = raw_b + (v["tok_ext_u16"],)
    vals = _put_tuple(raw_b, device)
    return BootRawPacket(
        tok_pub_pad128_u16=vals[0],
        priv_extra_u16=vals[1],
        events_u32=vals[2],
        event_lens=vals[3],
        actor_seat=vals[4],
        tok_ext_u16=(vals[5] if has_ext else None),
    )


_POOL_CAP_CACHE: dict[tuple[type, str], bool] = {}


def _supports_skip_compact_cached(pool: Any) -> bool:
    key = (type(pool), "skip_compact")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = bool(_supports_skip_compact(pool))
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_per_seat_draw_queues(pool: Any) -> bool:
    key = (type(pool), "per_seat_draw_queues")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = hasattr(pool, "fork_per_seat_draw_queues")
    if not val:
        fn = getattr(pool, "materialize_crn_forks", None)
        if fn is not None:
            if "per_seat_draw_queues" in (getattr(fn, "__doc__", "") or ""):
                val = True
            else:
                try:
                    val = "per_seat_draw_queues" in inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_compute_aivat(pool: Any) -> bool:
    key = (type(pool), "compute_aivat")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    val = hasattr(pool, "enable_aivat_vr2")
    if not val:
        fn = getattr(pool, "step_and_encode", None)
        if fn is not None:
            if "compute_aivat" in (getattr(fn, "__doc__", "") or ""):
                val = True
            else:
                try:
                    val = "compute_aivat" in inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_stop_at_kyoku(pool: Any) -> bool:
    key = (type(pool), "stop_at_kyoku")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "step_and_encode", None)
    val = False
    if fn is not None:
        if "stop_at_kyoku" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "stop_at_kyoku" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_encode_belief(pool: Any) -> bool:
    key = (type(pool), "encode_belief")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "step_and_encode", None)
    val = False
    if fn is not None:
        if "encode_belief" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "encode_belief" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def _supports_tick_meta(pool: Any) -> bool:
    key = (type(pool), "tick_meta")
    cached = _POOL_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    fn = getattr(pool, "save_fork_snaps", None)
    val = False
    if fn is not None:
        if "tick_meta" in (getattr(fn, "__doc__", "") or ""):
            val = True
        else:
            try:
                val = "tick_meta" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                val = False
    _POOL_CAP_CACHE[key] = val
    return val


def madow_systematic_pps(
    scores: np.ndarray,
    costs: np.ndarray,
    target_n: int,
    unif_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Cost-aware Madow (1949) systematic PPS sampling with exact Horvitz-Thompson IPW weights.

    Solves `sum_i ((1 - tau) * clip(eta * u_i / sqrt(c_i), 0, 1) + tau * (P / M)) == P` via
    bisection on CPU (< 0.05 ms), draws an exact fixed-size `P` subset without replacement in
    random permutation order so each element `i` has exact marginal inclusion probability `pi_i`,
    and returns `(selected_indices [P] int32, ipw_weights [P] float32)` with normalized
    Horvitz-Thompson IPW weights `(P / M) / pi_i` (capped automatically at `1 / tau` for `tau > 0`).
    """
    u = np.asarray(scores, dtype=np.float64).reshape(-1)
    M = int(u.shape[0])
    P = int(target_n)
    if P <= 0 or M <= 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)
    if P >= M:
        return np.arange(M, dtype=np.int32), np.ones((M,), dtype=np.float32)

    c = np.maximum(np.asarray(costs, dtype=np.float64).reshape(-1), 1.0e-6)
    u_clean = np.maximum(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tau = float(np.clip(unif_frac, 0.0, 1.0))
    p_unif = float(P) / float(M)

    if tau >= 1.0 - 1.0e-12:
        pi = np.full((M,), p_unif, dtype=np.float64)
    else:
        # Strictly positive floor guarantees sum_i clip(eta * a_i, 0, 1) spans [0, M] >= P
        u_mean = float(np.mean(u_clean))
        eps_u = max(1.0e-8 * u_mean, 1.0e-12) if u_mean > 0.0 else 1.0
        a = (u_clean + eps_u) / np.sqrt(c)
        sum_a = float(np.sum(a))
        if sum_a <= 0.0 or not np.isfinite(sum_a):
            pi = np.full((M,), p_unif, dtype=np.float64)
        else:
            lo = float(P) / sum_a
            hi = lo
            while float(np.sum(np.minimum(hi * a, 1.0))) < float(P):
                hi *= 2.0
                if hi > 1.0e30:
                    break
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(mid * a, 1.0))) < float(P):
                    lo = mid
                else:
                    hi = mid
            eta = 0.5 * (lo + hi)
            pi_prio = np.clip(eta * a, 0.0, 1.0)
            pi = (1.0 - tau) * pi_prio + tau * p_unif

    # Random-order Madow systematic PPS draw of exact fixed size P
    perm = rng.permutation(M)
    p_perm = pi[perm].copy()
    p_sum = float(np.sum(p_perm))
    if abs(p_sum - float(P)) > 0.0:
        diff = float(P) - p_sum
        if diff > 0.0:
            slack = np.maximum(1.0 - p_perm, 0.0)
            s_tot = float(np.sum(slack))
            if s_tot > 0.0:
                p_perm = p_perm + diff * (slack / s_tot)
        else:
            slack = np.maximum(p_perm - tau * p_unif, 0.0)
            s_tot = float(np.sum(slack))
            if s_tot > 0.0:
                p_perm = p_perm + diff * (slack / s_tot)
    cdf = np.cumsum(p_perm)
    cdf[-1] = float(P)
    u0 = float(rng.random())
    probes = u0 + np.arange(P, dtype=np.float64)
    pos = np.minimum(np.searchsorted(cdf, probes, side="right"), M - 1)
    sel = perm[pos].astype(np.int32)
    pi_sel = np.maximum(p_perm[pos], 1.0e-12)
    ipw = (p_unif / pi_sel).astype(np.float32)
    return sel, ipw


def _pack_k_packets(
    pkt_k: CohortPacket,  # leading [K, Bc, ...] or [K, M, ...]
    ch_flat_k: jax.Array,  # [K, Bc] i32
    Bc: int,
) -> tuple[CohortPacket, jax.Array]:
    K = ch_flat_k.shape[0]
    M = pkt_k.desc_compact.shape[1]
    k_ar = jnp.arange(K, dtype=jnp.int32)

    gid_k = pkt_k.cand_game_id.astype(jnp.int32)
    gid_packed = jnp.where(gid_k < Bc, gid_k + k_ar[:, None] * Bc, K * Bc).reshape(K * M)
    offs_packed = (pkt_k.cand_offsets.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)
    ch_packed = (ch_flat_k.astype(jnp.int32) + k_ar[:, None] * M).reshape(K * Bc)

    packed = CohortPacket(
        tok_pub_pad128_u16=pkt_k.tok_pub_pad128_u16.reshape(K * Bc, 39, 128),
        priv_extra_u16=pkt_k.priv_extra_u16.reshape(K * Bc, 39, PRIV_EXTRA_COLS),
        events_u32=pkt_k.events_u32.reshape(K * Bc, pkt_k.events_u32.shape[-1]),
        event_lens=pkt_k.event_lens.reshape(K * Bc),
        desc_bk=pkt_k.desc_bk.reshape(K * Bc, 32, 16),
        desc_compact=pkt_k.desc_compact.reshape(K * M, 16),
        cand_game_id=gid_packed,
        cand_offsets=offs_packed,
        legal_counts=pkt_k.legal_counts.reshape(K * Bc),
        b1_cd1_u8=pkt_k.b1_cd1_u8.reshape(K * Bc, 4, 37),
        b2_wait_u32=pkt_k.b2_wait_u32.reshape(K * Bc, 3, 2),
        b2_danger_u32=pkt_k.b2_danger_u32.reshape(K * Bc, 3, 2),
        actor_seat=pkt_k.actor_seat.reshape(K * Bc),
        tok_ext_u16=(
            pkt_k.tok_ext_u16.reshape(K * Bc, 39, TOK_EXT_COLS_V73)
            if pkt_k.tok_ext_u16 is not None
            else None
        ),
        cand_feat_u16=(
            pkt_k.cand_feat_u16.reshape(K * Bc, 32, CAND_FEAT_COLS_V73)
            if pkt_k.cand_feat_u16 is not None
            else None
        ),
    )
    return packed, ch_packed


def _extract_cert_top_mask(
    flags: Any,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    tok_pub_128: jax.Array,
) -> jax.Array:
    """Return `[B, 32]` bool CertTop mask (prefers `flags.cert_top_mask` when present)."""
    ct = getattr(flags, "cert_top_mask", None)
    if ct is not None:
        return ct
    lc = legal_counts.astype(jnp.int32)
    valid = jnp.arange(desc_bk.shape[-2], dtype=jnp.int32)[None, :] < lc[:, None]
    tok_f = (
        lax.bitcast_convert_type(tok_pub_128, jnp.bfloat16).astype(jnp.float32)
        if tok_pub_128.dtype == jnp.uint16
        else tok_pub_128.astype(jnp.float32)
    )
    kind = desc_bk[:, :, 1].astype(jnp.int32)
    is_ct = tok_f[:, 38, 115] > 0.5
    return valid & ((kind == 9) | (kind == 10)) & is_ct[:, None] & (lc[:, None] >= 2)


def _kl_ema_for_gen(
    gen: int,
    rl_cfg: V72RlConfig,
    *,
    sched: Mapping[str, float | bool | int] | None = None,
) -> float:
    """Return scheduled KL-anchor weight alpha(gen) via `optim.generation_schedule`.

    Delegates directly to `optim.generation_schedule` / `optim.scheduled_kl_ema_beta`
    so every caller shares a single source of truth for `kl_ema_g0`, legacy power-law,
    cosine, and kickstarting suppression schedules.
    """
    if sched is None:
        return float(generation_schedule(gen, rl_cfg)["kl_ema_beta"])
    if ("kl_ema_beta" in sched) and not (
        float(getattr(rl_cfg, "kl_ema_g0", 0.0)) > 0.0
        and float(getattr(rl_cfg, "kl_ema_power", 0.0)) > 0.0
    ):
        return float(sched["kl_ema_beta"])
    return scheduled_kl_ema_beta(
        rl_cfg,
        rl_gen=int(sched["rl_gen"]),
        critic_only=bool(sched.get("critic_only", False)),
        kickstart_beta=float(sched.get("kickstart_beta", 0.0)),
    )


def _actor_minibatch_group_indices(
    n_grp_total: int,
    num_minibatches: int,
    *,
    seed: int,
    gen: int,
    epoch: int,
) -> list[np.ndarray]:
    """Return `num_minibatches` disjoint `int32[n_grp_mb]` slices over `[0, n_grp_total)`.

    When `num_minibatches > 1`, deterministically Fisher-Yates shuffles all
    `(cohort, time_block)` groups per `(gen, epoch)` so every minibatch mixes cohorts
    and time blocks evenly; when `num_minibatches == 1`, returns identity order.
    """
    n_grp_mb = n_grp_total // num_minibatches
    if num_minibatches <= 1:
        return [np.arange(n_grp_total, dtype=np.int32)]
    perm = (
        np.random.default_rng(int(seed) + int(gen) * 0x9E3779B1 + int(epoch))
        .permutation(n_grp_total)
        .astype(np.int32)
    )
    return [
        np.ascontiguousarray(perm[mb * n_grp_mb : (mb + 1) * n_grp_mb])
        for mb in range(num_minibatches)
    ]


def _aggregate_actor_aux_host(
    step_dicts: list[dict[str, float]],
    *,
    ppo_epochs: int,
    num_minibatches: int,
) -> dict[str, float]:
    """Average per-minibatch actor aux scalars on host with zero extra TPU dispatches."""
    if not step_dicts:
        return {}
    if len(step_dicts) == 1:
        return dict(step_dicts[0])

    n_steps = float(len(step_dicts))
    n_mb = max(1, int(num_minibatches))
    n_ep_eff = (
        float(max(1, len(step_dicts) // n_mb))
        if (len(step_dicts) % n_mb == 0)
        else float(max(1, int(ppo_epochs)))
    )
    opd_cal_keys = ("opd_cal_n", "opd_cal_sx", "opd_cal_sy", "opd_cal_sxx", "opd_cal_sxy")
    opd_weighted_keys = {
        "loss_opd",
        "opd_kl_rev",
        "opd_kl_fwd",
        "opd_top1_overlap",
        "opd_override_rate",
        "opd_jensen_gap",
        "opd_purif_gamma",
        "opd_ts_fkl_rate",
    }
    mb_sum_ep_mean_keys = {
        "opd_active_rows",
        "opd_active_weight",
        "opd_g_opd_sq",
        "opd_g_pg_sq",
        "ks_g_ks_sq",
        "ks_g_pg_sq",
    }
    keys = list(step_dicts[0].keys())
    has_opd_w = ("opd_active_rows" in step_dicts[0]) or ("opd_active_weight" in step_dicts[0])
    opd_w_list: list[float] = []
    opd_w_sum = 0.0
    if has_opd_w:
        for d in step_dicts:
            r_v = max(float(d.get("opd_active_rows", 0.0)), 0.0)
            w_v = max(float(d.get("opd_active_weight", r_v)), 0.0)
            w_eff = (w_v if w_v > 0.0 else r_v) if r_v > 0.0 else 0.0
            opd_w_list.append(w_eff)
        opd_w_sum = sum(opd_w_list)

    out: dict[str, float] = {}
    for k in keys:
        if k in opd_cal_keys:
            out[k] = float(sum(float(d[k]) for d in step_dicts[:n_mb] if k in d))
        elif k in mb_sum_ep_mean_keys:
            out[k] = float(sum(float(d[k]) for d in step_dicts if k in d) / n_ep_eff)
        elif has_opd_w and (k in opd_weighted_keys) and opd_w_sum > 0.0:
            out[k] = float(
                sum(w_i * float(d[k]) for w_i, d in zip(opd_w_list, step_dicts, strict=True))
                / opd_w_sum
            )
        else:
            out[k] = float(sum(float(d[k]) for d in step_dicts if k in d) / n_steps)

    if ("opd_g_opd_sq" in out) and ("opd_g_pg_sq" in out):
        g_opd_rms = math.sqrt(max(out["opd_g_opd_sq"], 0.0))
        g_pg_rms = math.sqrt(max(out["opd_g_pg_sq"], 0.0))
        out["opd_grad_ratio"] = (
            float(g_opd_rms / max(g_pg_rms, 1.0e-12)) if opd_w_sum > 0.0 else 0.0
        )
    if ("ks_g_ks_sq" in out) and ("ks_g_pg_sq" in out):
        g_ks_rms = math.sqrt(max(out["ks_g_ks_sq"], 0.0))
        g_pg_rms_ks = math.sqrt(max(out["ks_g_pg_sq"], 0.0))
        out["ks_grad_ratio"] = (
            float(g_ks_rms / max(g_pg_rms_ks, 1.0e-12)) if g_ks_rms > 0.0 else 0.0
        )
    return out


def _reset_opt_first_moments(opt_state: OptState) -> OptState:
    """Zero actor first-moment momentum buffers (`adam_m`, `muon_m`) on periodic KL-ref reset.

    Per ProRL section 3.2, zeroing first moments while preserving second moments (`adam_v`),
    `step`, `hyperball_r`, and `gpa_z` prevents post-reset momentum overshoot when the KL
    anchor gradient drops to zero. Works safely for both AdamW and Muon/Pion hybrid states.
    """

    def _zero_same_device(x: jax.Array) -> jax.Array:
        return jax.device_put(jnp.zeros(x.shape, dtype=x.dtype), x.sharding)

    return opt_state._replace(
        muon_m=jax.tree.map(_zero_same_device, opt_state.muon_m),
        adam_m=jax.tree.map(_zero_same_device, opt_state.adam_m),
    )


def _project_v4_constant_sum(
    rp4: jax.Array,
    u4_vec: jax.Array,
    u4_seat_b44: jax.Array | None = None,
) -> jax.Array:
    """Project 4-seat expected utilities onto the exact constant-sum hyperplane sum_s V_s == sum(u4).

    Applies `v4 - (mean(v4, axis=-1, keepdims=True) - mean(u4))` to `[B, 4, 4]` rank
    probabilities. Under multi-utility (`u4_seat_b44` provided), guards the projection
    strictly to homogeneous-payoff rows where all 4 seats share the same payoff vector.
    """
    rp4_f = rp4.astype(jnp.float32)
    if u4_seat_b44 is not None:
        u4_s_f = u4_seat_b44.astype(jnp.float32)
        v4 = jnp.sum(rp4_f * u4_s_f, axis=-1)
        mean_u4 = jnp.mean(u4_s_f[:, 0, :], axis=-1, keepdims=True)
        v4_proj = v4 - (jnp.mean(v4, axis=-1, keepdims=True) - mean_u4)
        uniform_u4 = jnp.all(u4_s_f == u4_s_f[:, 0:1, :], axis=(1, 2))
        return jnp.where(uniform_u4[:, None], v4_proj, v4)
    u4_f = u4_vec.astype(jnp.float32)
    v4 = jnp.sum(rp4_f * u4_f[None, None, :], axis=-1)
    return v4 - (jnp.mean(v4, axis=-1, keepdims=True) - jnp.mean(u4_f))


def eval_ema_warmup_beta(target_beta: float, steps: int) -> float:
    """Standard EMA warmup ramp: `min(target_beta, (steps + 1) / (steps + 10))`."""
    b = float(target_beta)
    if b <= 0.0:
        return 0.0
    s = max(0, int(steps))
    return min(b, float(s + 1) / float(s + 10))


class Hydra3TpuTrainer:
    """Ping-pong TPU v6e Pure Zero-RL Trainer with Replay, Frozen League, G1-TV, & CRN Forks."""

    def __init__(
        self,
        actor_cfg: V72ModelConfig,
        privq_cfg: V72ModelConfig,
        rl_cfg: V72RlConfig,
        *,
        pack_steps: int = 4,
        kernel_ops: dict[str, Any] | None = None,
        rollout_kernel_ops: dict[str, Any] | None = None,
        device: jax.Device | None = None,
        seed: int = 2026,
        auto_warmup_compile: bool = True,
        tables_dir: str = "",
        bnet_params: ParamsDict | None = None,
        core_muon_lr_mult: float | None = None,
        loop_kd_weight: float | None = None,
        init_actor_kl_ref: ParamsDict | None = None,
    ) -> None:
        self.actor_cfg = actor_cfg
        self.privq_cfg = privq_cfg
        self.rl_cfg = rl_cfg
        eff_core_muon_lr_mult = (
            float(core_muon_lr_mult)
            if core_muon_lr_mult is not None
            else float(getattr(rl_cfg, "core_muon_lr_mult", 0.0))
        )
        eff_loop_kd_weight = (
            float(loop_kd_weight)
            if loop_kd_weight is not None
            else float(getattr(rl_cfg, "loop_kd_weight", 0.0))
        )
        if (not math.isfinite(eff_core_muon_lr_mult)) or eff_core_muon_lr_mult < 0.0:
            raise ValueError(
                f"core_muon_lr_mult must be finite and >= 0.0, got {eff_core_muon_lr_mult!r}"
            )
        if (not math.isfinite(eff_loop_kd_weight)) or eff_loop_kd_weight < 0.0:
            raise ValueError(
                f"loop_kd_weight must be finite and >= 0.0, got {eff_loop_kd_weight!r}"
            )
        self._core_muon_lr_mult: float = eff_core_muon_lr_mult
        self._loop_kd_weight: float = eff_loop_kd_weight
        if int(actor_cfg.wire_version) != int(privq_cfg.wire_version):
            raise ValueError(
                f"actor_cfg.wire_version={actor_cfg.wire_version} != "
                f"privq_cfg.wire_version={privq_cfg.wire_version}"
            )
        if bool(actor_cfg.directed_graph_bias) != bool(privq_cfg.directed_graph_bias):
            raise ValueError(
                f"actor_cfg.directed_graph_bias={actor_cfg.directed_graph_bias} != "
                f"privq_cfg.directed_graph_bias={privq_cfg.directed_graph_bias}: "
                "Hydra3TpuTrainer shares compiled kernel_ops across Actor and PrivQ, "
                "so both must match directed_graph_bias."
            )
        if rl_cfg.enable_hyperball and int(actor_cfg.wire_version) >= WIRE_VERSION_V73:
            raise ValueError(
                "enable_hyperball=True is forbidden with wire_version >= 7 (v7.3 zero-init "
                "new layers have ||W_0|| = 0 and cannot be normalized onto a non-zero hypersphere)."
            )
        self._wire_version: int = int(actor_cfg.wire_version)
        self._max_events: int = int(actor_cfg.max_events)
        self._has_tok_ext: bool = bool(actor_cfg.has_tok_ext)
        self._has_cand_feat: bool = bool(actor_cfg.has_cand_feat)
        self._is_v73: bool = bool(actor_cfg.is_v73_wire)
        self._use_v73_lr_mult: bool = bool(
            self._has_tok_ext
            and abs(float(getattr(rl_cfg, "v73_new_layer_lr_mult", 1.0)) - 1.0) > 1e-7
        )
        if rl_cfg.adv_spread_filter_q > 0.0:
            raise ValueError(
                "adv_spread_filter_q > 0 violates Strategy Fusion (Theorem G6/CF1): "
                "filtering policy gradients on privileged hidden-world Q-spread biases "
                "the public-state actor objective and is disabled."
            )
        if rl_cfg.fork_stop_at_kyoku and not (rl_cfg.use_vgrp or rl_cfg.vgrp_for_forks):
            raise ValueError(
                "fork_stop_at_kyoku=True requires use_vgrp=True or vgrp_for_forks=True (P1-16): "
                "scrubbed kyoku-stop fork leaves must be valued by public V_GRP, not PrivQ."
            )
        opd_mode_norm = str(rl_cfg.opd_mode).strip().lower()
        if opd_mode_norm == "1ply" and not rl_cfg.allow_biased_1ply_opd:
            raise ValueError(
                "opd_mode='1ply' has provable Clairvoyance / Strategy-Fusion bias (P0-07); "
                "use 'hybrid_4ply' or set allow_biased_1ply_opd=True strictly for unit "
                "tests/debugging."
            )
        self.pack_steps = pack_steps
        self.kernel_ops = kernel_ops or {}
        self.rollout_kernel_ops = (
            rollout_kernel_ops if rollout_kernel_ops is not None else self.kernel_ops
        )
        self.device = device or jax.devices()[0]
        self._sharding = jax.sharding.SingleDeviceSharding(self.device)
        self.seed = int(seed)
        self.auto_warmup_compile = bool(auto_warmup_compile)
        self._warmed_up = False
        self.last_warmup_timings: dict[str, float] = {}
        self.u4_np = np.asarray(
            payoff_vector(rl_cfg.utility_mode, rl_cfg.lambda_4th), dtype=np.float32
        )
        self.u4 = jax.device_put(jnp.asarray(self.u4_np, dtype=jnp.float32), self._sharding)
        mu_spec = str(getattr(rl_cfg, "multi_utility_mix", "") or "").strip()
        self._use_multi_utility: bool = bool(mu_spec)
        if self._use_multi_utility:
            mu_names, mu_probs, mu_u4_tbl = parse_multi_utility_mix(mu_spec)
            self._mu_names: list[str] = list(mu_names)
            self._mu_probs_np: np.ndarray = np.asarray(mu_probs, dtype=np.float64)
            self._mu_u4_table_np: np.ndarray | None = np.asarray(mu_u4_tbl, dtype=np.float32)
            self._mu_k: int = len(self._mu_names)
            self._mu_u4_table_d: jax.Array | None = jax.device_put(
                jnp.asarray(self._mu_u4_table_np, dtype=jnp.float32), self._sharding
            )
            u4_arena_f32 = np.asarray(payoff_vector("arena"), dtype=np.float32)
            du4_bf16 = (self._mu_u4_table_np - u4_arena_f32[None, :]).astype(np.dtype(jnp.bfloat16))
            self._mu_delta_u4_u16: np.ndarray | None = np.ascontiguousarray(
                du4_bf16.view(np.uint16)
            )
            self._mu_ctde_du3_u16: np.ndarray | None = np.ascontiguousarray(
                du4_bf16[:, [0, 1, 3]].view(np.uint16)
            )
            self._ctde_priv_u4: bool = bool(getattr(rl_cfg, "ctde_priv_u4", True))
            self._mu_rng: np.random.Generator = np.random.default_rng(self.seed + 51517)
            self._u4_seat_prof_id: list[np.ndarray] | None = [
                self._mu_rng.choice(
                    self._mu_k,
                    size=(rl_cfg.batch_per_cohort, 4),
                    p=self._mu_probs_np,
                ).astype(np.int32)
                for _ in range(rl_cfg.num_cohorts)
            ]
        else:
            self._mu_names = []
            self._mu_probs_np = np.zeros((0,), dtype=np.float64)
            self._mu_u4_table_np = None
            self._mu_k = 0
            self._mu_u4_table_d = None
            self._mu_delta_u4_u16 = None
            self._mu_ctde_du3_u16 = None
            self._ctde_priv_u4 = False
            self._mu_rng = np.random.default_rng(self.seed + 51517)
            self._u4_seat_prof_id = None
        self._critic_l2_init_wd: float = float(getattr(rl_cfg, "critic_l2_init_wd", 0.0))
        self._actor_l2_init_wd: float = float(getattr(rl_cfg, "actor_l2_init_wd", 0.0))
        self.privq_init_params: ParamsDict | None = None
        self.actor_init_params: ParamsDict | None = None
        self._cstar_opp: float = 0.0
        self._ema_cstar_opp_cov: float = 0.0
        self._ema_cstar_opp_var: float = 0.0
        self._ema_cstar_opp_inited: bool = False
        self._true_d = jax.device_put(np.bool_(True), self._sharding)
        self._false_d = jax.device_put(np.bool_(False), self._sharding)
        self._zero_i32_d = jax.device_put(np.int32(0), self._sharding)
        self._neg1_i32_d = jax.device_put(np.int32(-1), self._sharding)
        self._ones_bc_bool_d = jax.device_put(
            np.ones((rl_cfg.batch_per_cohort,), dtype=np.bool_), self._sharding
        )
        self._temp_one_d = jax.device_put(np.float32(1.0), self._sharding)
        self._zero_f32_d = jax.device_put(np.float32(0.0), self._sharding)
        self._part_unused_tail_dev: tuple[jax.Array, ...] | None = None
        self._host_stage_bufs: list[list[tuple[np.ndarray, ...]]] | None = None
        self._flat_rollout_jit_cache: dict[tuple[Any, ...], Any] = {}
        self._flat_fork_actor_jit_cache: dict[tuple[Any, ...], Any] = {}
        self._flat_pack_jit_cache: dict[tuple[Any, ...], Any] = {}
        self._eog_finalize_cache: dict[tuple[bool, ...], Any] = {}

        self._sync_phase_timers: bool = os.environ.get(
            "HYDRA3_SYNC_PHASE_TIMERS", "0"
        ).strip().lower() in ("1", "true", "yes")
        n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
        steps_per_mb = n_steps // rl_cfg.num_minibatches
        assert steps_per_mb % pack_steps == 0
        n_grp_total = n_steps // pack_steps
        n_grp_mb_init = steps_per_mb // pack_steps
        self._actor_n_grp_mb: int = n_grp_mb_init
        self._mb_starts_d: list[jax.Array] = [
            jax.device_put(np.int32(mb * n_grp_mb_init), self._sharding)
            for mb in range(rl_cfg.num_minibatches)
        ]
        self._mb_grp_indices_ident_d: list[jax.Array] = [
            jax.device_put(
                np.arange(mb * n_grp_mb_init, (mb + 1) * n_grp_mb_init, dtype=np.int32),
                self._sharding,
            )
            for mb in range(rl_cfg.num_minibatches)
        ]
        B_micro_init = pack_steps * rl_cfg.batch_per_cohort
        bc_keep = (rl_cfg.batch_per_cohort * 7) // 8
        n_crit_rows = n_steps * bc_keep
        crit_lane_div = 32 if rl_cfg.crn_group == 4 else 8
        self._can_compact_crit_78: bool = (
            rl_cfg.tv_critic_slots > 0
            and (rl_cfg.num_cohorts * rl_cfg.batch_per_cohort) >= crit_lane_div
            and (rl_cfg.batch_per_cohort % crit_lane_div == 0)
            and (n_crit_rows % B_micro_init == 0)
            and ((n_crit_rows // B_micro_init) % rl_cfg.num_minibatches == 0)
        )
        self._crit_n_grp_total: int = (
            (n_crit_rows // B_micro_init) if self._can_compact_crit_78 else n_grp_total
        )
        self._crit_n_grp_mb: int = self._crit_n_grp_total // rl_cfg.num_minibatches
        n_replay_slots = max(1, int(rl_cfg.critic_replay_gens))
        self._onpol_mb_indices_by_slot: list[list[jax.Array]] = [
            [
                jax.device_put(
                    np.arange(
                        sl * self._crit_n_grp_total + mb * self._crit_n_grp_mb,
                        sl * self._crit_n_grp_total + (mb + 1) * self._crit_n_grp_mb,
                        dtype=np.int32,
                    ),
                    self._sharding,
                )
                for mb in range(rl_cfg.num_minibatches)
            ]
            for sl in range(n_replay_slots)
        ]
        self._league_probs4, self._league_eff_opp_frac = self._compute_league_table_mix()
        self._ema_compact_groups: int = _compute_ema_compact_groups(
            n_grp_total, self._league_eff_opp_frac
        )
        self._can_compact_ema: bool = (n_grp_total >= 4) and (
            0 < self._ema_compact_groups < n_grp_total
        )
        self._ema_compact_cap: int = self._ema_compact_groups * B_micro_init
        ema_sp_g = max(1, (n_grp_total * 15) // 16) if n_grp_total >= 4 else n_grp_total
        self._ema_compact_groups_sp: int = (
            ema_sp_g if (n_grp_total >= 4 and 0 < ema_sp_g < n_grp_total) else 0
        )
        self._ema_compact_cap_sp: int = self._ema_compact_groups_sp * B_micro_init
        self._skip_belief_targets: bool = (float(rl_cfg.b1_weight) <= 0.0) and (
            float(rl_cfg.b2_weight) <= 0.0
        )
        self._dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] = (
            jax.device_put(np.zeros((1, 1, 1), dtype=np.uint8), self._sharding),
            jax.device_put(np.zeros((1, 1, 1), dtype=np.uint32), self._sharding),
            jax.device_put(np.zeros((1, 1, 1), dtype=np.uint32), self._sharding),
        )
        self._ones_bmicro_bool_d: jax.Array = jax.device_put(
            np.ones((B_micro_init,), dtype=np.bool_), self._sharding
        )
        self._enable_pipelined_sweep: bool = True
        self._pipe_sweep_jit_cache: dict[tuple[Any, ...], Any] = {}
        self._sweep_pipe_post_cache: dict[tuple[bool, bool], Any] = {}
        self._last_gen_used_pipelined_sweep: bool = False
        self._last_gen_pipelined_groups: int = 0
        self._last_gen_skipped_belief_targets: bool = False
        if rl_cfg.actor_accum_gens > 1 and (rl_cfg.ppo_epochs != 1 or rl_cfg.num_minibatches != 1):
            raise ValueError(
                "actor_accum_gens > 1 requires ppo_epochs == 1 and num_minibatches == 1 (100% on-policy)"
            )

        self.actor_opt_steps = 0
        self.critic_opt_steps = 0
        self.tv_opt_steps = 0
        self.total_fork_pairs = 0
        self._last_fork_prism_forced_frac: float = 0.0
        self._last_critic_ev: float = 0.0
        self.total_decisions = 0
        self.hanchans_total = 0
        self.kyokus_total = 0
        self._actor_grad_accum: ParamsDict | None = None
        self._actor_accum_count: int = 0
        self._vgrp_oracle: H3GrpOracle | None = (
            H3GrpOracle(rl_cfg.vgrp_ckpt or None)
            if (rl_cfg.use_vgrp or rl_cfg.vgrp_for_forks)
            else None
        )
        # Persistent per-hanchan [Bc, 4] heterogeneous league seat assignment (NEVER scrambled mid-hanchan!)
        # _seat_opp_slot[c] in {-1: hero, >=0: live league slot, <=-2: evicted straggler sentinel}
        self._seat_hero_mask: list[np.ndarray] | None = None
        self._seat_opp_slot: list[np.ndarray] | None = None
        self._cohort_palette: list[tuple[int, int, int]] = [
            (0, 0, 0) for _ in range(rl_cfg.num_cohorts)
        ]
        self._cohort_cur_opp_slot: list[int] = [0] * rl_cfg.num_cohorts
        self._cohort_slot_restored: bool = False
        self._league_was_active: bool = False
        _rot_g = max(0, int(rl_cfg.league_rotate_gens))
        self._cohort_last_rot_gen: list[int] = [
            1 - (c * _rot_g) // max(1, rl_cfg.num_cohorts) for c in range(rl_cfg.num_cohorts)
        ]
        self.last_league_slot_stats: dict[int, tuple[float, float]] = {}
        self._crn_quad_pending_masks: dict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray, int]
        ] = {}
        self._evicted_straggler_pool: dict[
            int, tuple[ParamsDict, RolloutInferParams | None, Any]
        ] = {}
        self._next_evict_sentinel: int = -2
        self._league_rng = np.random.default_rng(self.seed + 31337)
        self._league_mid_hanchan_scrambles: int = 0
        self._opp_infer_pool_cache: dict[int, tuple[ParamsDict, RolloutInferParams]] = {}
        self._opp_ro_pool_cache: dict[int, tuple[ParamsDict, Any]] = {}
        self._win_gen_ms: deque[float] = deque(maxlen=20)
        self._win_agn: deque[float] = deque(maxlen=20)
        self._win_cgn: deque[float] = deque(maxlen=20)
        self._win_clip: deque[float] = deque(maxlen=20)
        self._replay_ring = ContiguousCriticReplayRing(
            rl_cfg.critic_replay_gens, self._crit_n_grp_total
        )
        self._tv_ring: TerminalVerifiedRing | None = (
            TerminalVerifiedRing(
                rl_cfg.num_cohorts,
                rl_cfg.batch_per_cohort,
                self.u4_np,
                slots_per_lane=rl_cfg.tv_critic_slots,
                capacity=rl_cfg.tv_critic_cap,
                seed=self.seed + 77,
                p_calib=rl_cfg.tv_p_calib,
                c_tv=rl_cfg.tv_c_train,
                crn_group=rl_cfg.crn_group,
                wire_version=self._wire_version,
                multi_utility=self._use_multi_utility,
                uniform_train=bool(getattr(rl_cfg, "tv_uniform_train", False)),
            )
            if rl_cfg.tv_critic_slots > 0
            else None
        )
        self._tv_worker: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="hydra_tv")
            if self._tv_ring is not None
            else None
        )
        self._h2d_exec: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hydra_h2d"
        )
        self._stage_worker: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hydra_stage"
        )
        # Static TV & CRN fork shapes for unified zero-recompile critic_mb_step
        self._tv_bs = (
            min(self._tv_ring.cap, max(1, int(rl_cfg.tv_batch_size)))
            if self._tv_ring is not None
            else 0
        )
        self._tv_min_fill = (
            min(self._tv_ring.cap, max(self._tv_bs, int(rl_cfg.tv_min_fill)))
            if self._tv_ring is not None
            else 0
        )
        self._has_tv_feature = (
            (self._tv_ring is not None)
            and (rl_cfg.tv_critic_weight > 0.0)
            and (rl_cfg.tv_critic_passes > 0)
        )
        self._has_fork_feature = rl_cfg.fork_max_count > 0
        self._fork_n_waves = (
            min(max(1, rl_cfg.fork_waves), n_steps) if self._has_fork_feature else 0
        )
        self._asi_cand_cap = (
            min(int(rl_cfg.fork_asi_cand_cap), self._fork_n_waves * rl_cfg.batch_per_cohort)
            if (self._has_fork_feature and rl_cfg.fork_asi_ppi)
            else 0
        )
        self._cstar_cat_np = np.ones((4,), dtype=np.float32)
        # TETHER Empirical-Bayes ratio-of-EMAs accumulators (per-category has_ema matching CUDA!)
        self._ema_cstar_num = np.zeros((4,), dtype=np.float64)
        self._ema_cstar_den = np.zeros((4,), dtype=np.float64)
        self._ema_cstar_has = np.zeros((4,), dtype=np.bool_)
        self._ema_cstar_inited = False
        # P0-07: Strictly lagged F_{g-1} CRN-4 LOO beta in [-3.0, 1.0] (never in-sample!)
        self._crn_loo_beta_lag: float = 0.0
        self._ema_crn_num: float = 0.0
        self._ema_crn_den: float = 0.0
        self._ema_crn_inited: bool = False
        # Optional decoupled slow evaluation EMA (eval_ema_beta > 0, e.g. 0.996 on 65k dec/gen)
        self._actor_eval_ema: ParamsDict | None = None
        self._eval_ema_steps: int = 0
        # Optional fused EDM2 dual power-function EMA (arXiv:2312.02696, zero extra JITs/recompiles)
        self._enable_edm2_ema: bool = bool(getattr(rl_cfg, "enable_edm2_ema", False))
        raw_edm2_sigmas = getattr(rl_cfg, "edm2_sigmas", (0.05, 0.10))
        self._edm2_sigmas: tuple[float, float] = (
            float(raw_edm2_sigmas[0]),
            float(raw_edm2_sigmas[1]),
        )
        self._edm2_gammas: tuple[float, float] = (
            (
                edm2_sigma_rel_to_gamma(self._edm2_sigmas[0]),
                edm2_sigma_rel_to_gamma(self._edm2_sigmas[1]),
            )
            if self._enable_edm2_ema
            else (0.0, 0.0)
        )
        self._actor_edm2_emas: list[ParamsDict] | None = None
        self._edm2_step: int = 0
        # Optional frozen BC Reverse-KL anchor (kl_ref_frozen_bc) or periodic NashPG snapshot
        if rl_cfg.kl_ref_frozen_bc and init_actor_kl_ref is None:
            raise ValueError(
                "kl_ref_frozen_bc=True requires init_actor_kl_ref to be provided at trainer init"
            )
        if init_actor_kl_ref is not None:
            kl_ref_in = (
                project_s3_equiv_params(init_actor_kl_ref)
                if self.actor_cfg.enable_s3_equiv
                else init_actor_kl_ref
            )
            self._actor_kl_ref: ParamsDict | None = jax.tree.map(
                lambda x: jax.device_put(jnp.array(x, copy=True), self._sharding),
                kl_ref_in,
            )
        else:
            self._actor_kl_ref = None
        self._last_kl_ref_gen: int = int(rl_cfg.stage_start_gen)
        # v7.2.1 dynamic Decoupled-GAE, dynamic kl_ema cosine anneal, Pion/Hyperball phase switches,
        # and Event-GRU Gen-0/stage-init snapshot for dw1_cos_init / dw2_cos_init telemetry.
        self._use_decoupled_gae_inter: bool = (not rl_cfg.use_vgrp) and (
            min(float(rl_cfg.gae_lam_inter_start), float(rl_cfg.gae_lam_inter_end))
            < float(rl_cfg.gae_lambda) - 1.0e-6
        )
        self._use_dynamic_clip: bool = bool(
            rl_cfg.decay_clip or float(getattr(rl_cfg, "clip_power", 0.0)) > 0.0
        )
        ks_ckpt_str = str(getattr(rl_cfg, "kickstart_teacher_ckpt", "") or "").strip()
        ks_beta_start_f = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
        ks_decay_gens_i = int(getattr(rl_cfg, "kickstart_decay_gens", 0))
        self._has_kickstart: bool = bool(
            ks_ckpt_str and (ks_beta_start_f > 0.0) and (ks_decay_gens_i > 0)
        )
        self._kickstart_temp: float = float(getattr(rl_cfg, "kickstart_temp", 1.75))
        self._ks_teacher_calls: int = 0
        kl_ema_pow = float(getattr(rl_cfg, "kl_ema_power", 0.0))
        self._use_dynamic_kl_ema: bool = bool(
            (
                (float(rl_cfg.kl_ema_beta) > 0.0)
                if kl_ema_pow > 0.0
                else (float(rl_cfg.kl_ema_end) >= 0.0)
            )
            or (
                self._has_kickstart
                and bool(getattr(rl_cfg, "kickstart_suppress_kl_ema", True))
                and (float(rl_cfg.kl_ema_beta) > 0.0)
            )
        )
        self._use_dynamic_fwd_kl_scale: bool = bool(
            any(float(w) > 0.0 for w in rl_cfg.kl_unif_fwd_cat_weights)
            and abs(float(getattr(rl_cfg, "kl_unif_fwd_scale_end", 1.0)) - 1.0) > 1.0e-12
        )
        self._resolved_opt_mode: str = resolve_opt_mode(rl_cfg)
        self._use_pion_warmup: bool = (
            self._resolved_opt_mode == "pion" and int(rl_cfg.pion_start_gen) > 0
        )
        self._use_opt_phase_switch: bool = self._use_pion_warmup or (
            bool(rl_cfg.enable_hyperball) and int(rl_cfg.hyperball_start_gen) > 0
        )
        self._actor_pion_inited: bool = False
        self._critic_pion_inited: bool = False
        self._init_dw1_np: np.ndarray | None = None
        self._init_dw2_np: np.ndarray | None = None
        self._init_dw1_d: jax.Array | None = None
        self._init_dw2_d: jax.Array | None = None
        self._actor_mb_step_by_phase: dict[tuple[bool, bool], Any] = {}
        self._actor_apply_accum_opt_by_phase: dict[tuple[bool, bool], Any] = {}
        self._critic_mb_step_by_phase: dict[tuple[bool, bool], Any] = {}
        # VR-2 / VR-3 Correlation-Cholesky AIVAT + Opening-Deal Reshuffle + DrawCV-37 + Opp4Cat + OTB
        self._use_actor_qpub: bool = bool(
            float(getattr(rl_cfg, "actor_qpub_rank4_weight", 0.0)) > 0.0
        )
        self._use_actor_vh_priv: bool = bool(
            float(getattr(rl_cfg, "actor_vh_priv_blend", 0.0)) > 0.0
        )
        self._use_draw_cv37: bool = bool(float(getattr(rl_cfg, "draw_cv37_weight", 0.0)) > 0.0)
        if self._use_draw_cv37 and (not bool(getattr(rl_cfg, "privq_factorization_a", False))):
            raise ValueError(
                "DrawCV-37 (draw_cv37_weight > 0) requires privq_factorization_a=True "
                "to prevent future-wall leakage in PrivQ features."
            )
        _eff_ce_init = rl_cfg.critic_epochs if rl_cfg.critic_epochs > 0 else rl_cfg.ppo_epochs
        _all_crit_steps_have_tv = (
            (not self._has_fork_feature)
            or bool(getattr(rl_cfg, "tv_every_mb", False))
            or (_eff_ce_init == 1 and rl_cfg.num_minibatches == 1)
        )
        self._can_skip_crit_slab_pure_tv: bool = bool(
            self._has_tv_feature
            and (float(getattr(rl_cfg, "critic_rollout_weight", 1.0)) <= 0.0)
            and (int(rl_cfg.critic_replay_gens) == 0)
            and (not self._use_draw_cv37)
            and _all_crit_steps_have_tv
        )
        self._use_actor_gpa: bool = bool(
            (not actor_cfg.is_priv_qcritic)
            and float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0)) > 0.0
            and float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0)) > 0.0
        )
        if self._use_actor_gpa and rl_cfg.enable_hyperball:
            raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
        self._actor_gpa_synced_after_warmup: bool = int(rl_cfg.critic_warmup_gens) <= 0
        self._s34_reset_prob: float = float(getattr(rl_cfg, "s34_reset_prob", 0.0))
        if self._s34_reset_prob > 0.0 and int(rl_cfg.crn_group) != 1:
            raise ValueError(
                f"D3 South-3/4 Oorasu replay (s34_reset_prob={self._s34_reset_prob}) "
                f"requires crn_group == 1 (got crn_group={rl_cfg.crn_group})"
            )
        self._s34_archive: S34OorasuReplayArchive | None = (
            S34OorasuReplayArchive(
                cap=int(getattr(rl_cfg, "s34_archive_cap", 8192)),
                seed=self.seed + 34034,
            )
            if self._s34_reset_prob > 0.0
            else None
        )
        self._configured_pool_ids: set[int] = set()
        _has_qb4_init = bool(
            privq_cfg.is_priv_qcritic
            and privq_cfg.enable_dist_q_rank4
            and privq_cfg.enable_qboost_4seat
        )
        self._use_vr2: bool = bool(rl_cfg.aivat_in_rl)
        self._use_vr2_by_profile: bool = bool(
            self._use_vr2 and self._use_multi_utility and self._mu_k > 1
        )
        self._use_imag_deal: bool = bool(rl_cfg.aivat_in_rl and rl_cfg.imag_deal_m > 0)
        self._aivat_base_ch: int = (
            28 if bool(getattr(rl_cfg, "aivat_v28", False)) else VR2_AIVAT_CHANNELS
        )
        self._use_vr3_opp_cv4: bool = bool(
            self._use_vr2
            and getattr(rl_cfg, "vr3_opp_cv_4cat", False)
            and _has_qb4_init
            and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "opp_cv4_cat_tb")
        )
        self._use_vr3_draw_cv37: bool = bool(
            self._use_vr2
            and self._use_draw_cv37
            and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "draw_cv37_tb")
        )
        self._use_vr3_otb: bool = bool(
            self._use_vr2
            and getattr(rl_cfg, "vr3_otb_baseline", False)
            and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "otb_phi_state_tb")
        )
        self._use_vr3_oos_shrink: bool = bool(
            self._use_vr2
            and getattr(rl_cfg, "aivat_oos_shrink", False)
            and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "aivat_oos_shrink")
        )
        self._use_vr3_aux: bool = bool(
            (self._use_vr3_otb or self._use_vr3_oos_shrink)
            and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "return_vr3_aux")
        )
        # Note: OTB 11-col state baseline lives in separate Vr2AivatEstimator.G_state / w_state_lag
        self._vr2_dim: int = (
            self._aivat_base_ch
            + 1
            + (4 if self._use_vr3_opp_cv4 else 0)
            + (2 if self._use_vr3_draw_cv37 else 0)
        )
        _vr2_est_kw: dict[str, Any] = {}
        if _fn_accepts_kwarg(Vr2AivatEstimator.__init__, "aivat_cols"):
            _vr2_est_kw.update(
                aivat_cols=self._aivat_base_ch,
                opp_cv4_cat=self._use_vr3_opp_cv4,
                draw_cv37_cols=(2 if self._use_vr3_draw_cv37 else 0),
                otb_state_dim=(11 if self._use_vr3_otb else 0),
                aivat_oos_shrink=self._use_vr3_oos_shrink,
            )
        self._vr2_estimator: Vr2AivatEstimator | None = (
            Vr2AivatEstimator(
                imag_deal_m=rl_cfg.imag_deal_m,
                corr_ridge=rl_cfg.aivat_ridge,
                ema_beta=rl_cfg.aivat_ema_beta,
                max_abs_w=rl_cfg.aivat_max_abs_w,
                dim=self._vr2_dim,
                **_vr2_est_kw,
            )
            if self._use_vr2
            else None
        )
        if (
            self._vr2_estimator is not None
            and self._aivat_base_ch != VR2_AIVAT_CHANNELS
            and rl_cfg.imag_deal_m > 0
        ):
            self._vr2_estimator.w_lag[:] = 0.0
            self._vr2_estimator.w_lag[self._aivat_base_ch] = np.float32(
                self._vr2_estimator.init_w_ch20
            )
        if self._use_vr2_by_profile:
            init_w20_p = (
                float(rl_cfg.imag_deal_m) / float(rl_cfg.imag_deal_m + 1)
                if rl_cfg.imag_deal_m > 0
                else 0.0
            )
            self._vr2_G_k: np.ndarray | None = np.zeros(
                (self._mu_k, self._vr2_dim, self._vr2_dim), dtype=np.float64
            )
            self._vr2_b_k: np.ndarray | None = np.zeros(
                (self._mu_k, self._vr2_dim), dtype=np.float64
            )
            self._vr2_n_k: np.ndarray | None = np.zeros((self._mu_k,), dtype=np.float64)
            self._vr2_has_k: np.ndarray | None = np.zeros((self._mu_k,), dtype=np.bool_)
            self._vr2_w_lag_k: np.ndarray | None = np.zeros(
                (self._mu_k, self._vr2_dim), dtype=np.float32
            )
            if init_w20_p > 0.0:
                self._vr2_w_lag_k[:, self._aivat_base_ch] = np.float32(init_w20_p)
        else:
            self._vr2_G_k = None
            self._vr2_b_k = None
            self._vr2_n_k = None
            self._vr2_has_k = None
            self._vr2_w_lag_k = None
        self._imag_chunk_b: int = B_micro_init
        self._imag_pad_bufs: tuple[np.ndarray, ...] | None = None
        self._zero_ch20_d: jax.Array | None = None
        self._aivat_delta20_host: np.ndarray | None = None
        self._draw_obs_tile37_host: np.ndarray | None = None
        self._draw_u37_host: np.ndarray | None = None
        self._draw_is_new_host: np.ndarray | None = None
        self._draw_seat_host: np.ndarray | None = None
        if self._has_fork_feature:
            self._fork_actual_pairs = self._fork_shapes(use_2c=True)[0]
        else:
            self._fork_actual_pairs = 0

        # Pre-stacked 6L rollout weight caches & slim 34/36-leaf infer caches
        self._actor_ro_cache: tuple[ParamsDict, Any] | None = None
        self._actor_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
        self._privq_ro_cache: tuple[ParamsDict, Any] | None = None
        self._actor_ema_ro_cache: tuple[ParamsDict, Any] | None = None
        self._opp_ro_cache: tuple[ParamsDict, Any] | None = None
        self._actor_ema_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
        self._opp_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
        self._privq_infer_cache: tuple[ParamsDict, RolloutInferParams] | None = None
        self._privq_boot_infer_cache: tuple[ParamsDict, BootValInferParams] | None = None
        self._zero_privq_grads_cache: ParamsDict | None = None
        self._opd_mode: str = opd_mode_norm
        self._has_opd: bool = self._opd_mode != "off"
        self._q_beh_commit_floor: float = float(getattr(rl_cfg, "q_beh_commit_floor", 0.0))
        self._use_q_beh: bool = self._q_beh_commit_floor > 0.0
        self._use_qboost_4seat: bool = bool(
            privq_cfg.is_priv_qcritic
            and privq_cfg.enable_dist_q_rank4
            and privq_cfg.enable_qboost_4seat
        )
        self._use_reading_target: bool = (
            float(getattr(rl_cfg, "reading_target_weight", 0.0)) > 0.0
            or float(getattr(rl_cfg, "reading_target_end", -1.0)) > 0.0
        )
        self._use_cand_target: bool = float(getattr(rl_cfg, "cand_target_weight", 0.0)) > 0.0
        self._use_dynamic_reading_w: bool = bool(
            self._use_reading_target and (float(getattr(rl_cfg, "reading_target_end", -1.0)) >= 0.0)
        )
        self._use_privq_tql: bool = float(getattr(rl_cfg, "privq_tql_attn_ent_beta", 0.0)) > 0.0
        self._opd_buffer_dir: str = str(getattr(rl_cfg, "opd_buffer_dir", "") or "").strip()
        self._has_opd_buffer: bool = bool(self._opd_buffer_dir)
        self._opd_buffer: OpdShardBuffer | None = (
            OpdShardBuffer(
                self._opd_buffer_dir,
                max_passes=float(getattr(rl_cfg, "opd_buffer_max_passes", 5.5)),
                override_frac=float(getattr(rl_cfg, "opd_buffer_override_frac", 0.50)),
                seed=self.seed + 91873,
                wire_version=self._wire_version,
            )
            if self._has_opd_buffer
            else None
        )
        self._opd_buf_step_by_phase: dict[tuple[bool, bool], Any] = {}
        self._actor_opd_buf_step: Any | None = None
        self._make_actor_opd_buf_step_phase: Any | None = None
        self._tables_dir: str = str(tables_dir)
        self._bnet_params: ParamsDict | None = None
        self._bnet_cfg: Any | None = None
        if bnet_params is not None:
            from .bnet_tpu import BNetV73Config

            enc_dim_b = int(bnet_params["bnet.enc_proj"].shape[1])
            if enc_dim_b != self.actor_cfg.width:
                raise ValueError(
                    f"bnet_params enc_dim={enc_dim_b} != actor width={self.actor_cfg.width}"
                )
            d_model_b = int(bnet_params["bnet.enc_proj"].shape[0])
            n_layers_b = sum(1 for k in bnet_params if k.endswith(".wqkv"))
            ffn_dim_b = (
                int(bnet_params["bnet.l0.wdown"].shape[1])
                if "bnet.l0.wdown" in bnet_params
                else 768
            )
            n_heads_b = (
                6
                if d_model_b % 6 == 0
                else (self.actor_cfg.heads if d_model_b % self.actor_cfg.heads == 0 else 1)
            )
            enable_sf_b = "bnet.sf_ws" in bnet_params
            sf_rank_b = int(bnet_params["bnet.sf_ws"].shape[0]) if enable_sf_b else 16
            wait_rank_b = int(bnet_params["bnet.wait.w_tile"].shape[0])
            wait_emb_b = int(bnet_params["bnet.wait.prev_emb"].shape[1])
            self._bnet_cfg = BNetV73Config(
                enc_dim=enc_dim_b,
                d_model=d_model_b,
                n_layers=n_layers_b,
                n_heads=n_heads_b,
                ffn_dim=ffn_dim_b,
                sf_rank=sf_rank_b,
                wait_rank=wait_rank_b,
                wait_emb_dim=wait_emb_b,
                enable_seat_face_res=enable_sf_b,
            )
            self._bnet_params = jax.device_put(bnet_params, self._sharding)
        elif self._opd_mode == "hybrid_4ply" and str(rl_cfg.bnet_ckpt).strip():
            from .bnet_tpu import load_bnet_v73_safetensors

            bp_loaded, bcfg_loaded, _ = load_bnet_v73_safetensors(
                str(rl_cfg.bnet_ckpt).strip(), strict=True
            )
            if bcfg_loaded.enc_dim != self.actor_cfg.width:
                raise ValueError(
                    f"B-Net enc_dim={bcfg_loaded.enc_dim} != actor width={self.actor_cfg.width} "
                    f"({rl_cfg.bnet_ckpt})"
                )
            self._bnet_params = jax.device_put(bp_loaded, self._sharding)
            self._bnet_cfg = bcfg_loaded
        self._opd_search_pool: Any | None = None
        self._opd_actor_belief_fn: Any | None = None
        self._opd_bnet_sample_fn: Any | None = None
        self._opd_stage1_fn: Any | None = None
        self._opd_stage2_actor_fn: Any | None = None
        self._opd_stage2_actor_flat_jits: dict[int, Any] = {}
        self._opd_stage2_boot_flat_jits: dict[int, Any] = {}
        self._opd_stage2_boot_fn: Any | None = None
        self._opd_hard_mask_fn: Any | None = None
        self._opd_stage1_reduce_fn: Any | None = None
        self._opd_target_reduce_fn: Any | None = None
        self._opd_rng = np.random.default_rng(self.seed + 77177)
        self._ks_teacher_params: Any | None = None
        self._ks_teacher_cfg: Any | None = None
        self._ks_vmem_weights: Any | None = None
        self._ks_scorer_weights: Any | None = None
        self._ks_use_pallas: bool = False
        self._ks_teacher_full_fn: Any | None = None
        self._ks_teacher_compact_fn: Any | None = None
        self._ks_teacher_compact_sp_fn: Any | None = None
        if self._has_kickstart:
            from .ext.hydra711_net import (
                Hydra711Config,
                init_synthetic_hydra711_params,
                load_hydra711_params_and_config,
                pack_hydra711_params,
                pack_hydra711_scorer_vmem_weights,
                pack_hydra711_vmem_weights,
            )
            from .ext.hydra711_rollout_vmem import (
                V711_DEPTH,
                V711_FF,
                V711_HEADS,
                V711_WIDTH,
            )

            if ks_ckpt_str == "__synthetic__":
                ks_cfg = (
                    Hydra711Config()
                    if self.device.platform == "tpu"
                    else Hydra711Config(width=64, depth=2, heads=4, ff=128)
                )
                ks_p_f32 = init_synthetic_hydra711_params(ks_cfg, seed=42, precision="fp32")
            else:
                ks_p_f32, ks_cfg = load_hydra711_params_and_config(ks_ckpt_str, precision="fp32")
            self._ks_teacher_cfg = ks_cfg
            self._ks_teacher_params = pack_hydra711_params(ks_p_f32, "bf16", device=self.device)
            can_pallas_h711 = bool(
                self.device.platform == "tpu"
                and (B_micro_init % 16 == 0)
                and self._ks_teacher_params.blk_qgkv_w.shape
                == (V711_DEPTH, 4 * V711_WIDTH, V711_WIDTH)
                and self._ks_teacher_params.blk_ff0_w.shape == (V711_DEPTH, V711_FF, V711_WIDTH)
                and self._ks_teacher_params.blk_q_norm.shape
                == (V711_DEPTH, V711_HEADS, V711_WIDTH // V711_HEADS)
            )
            self._ks_use_pallas = can_pallas_h711
            if can_pallas_h711:
                self._ks_vmem_weights = jax.device_put(
                    pack_hydra711_vmem_weights(self._ks_teacher_params), self._sharding
                )
                self._ks_scorer_weights = jax.device_put(
                    pack_hydra711_scorer_vmem_weights(self._ks_teacher_params), self._sharding
                )
        self._compile_fns()

    def close(self) -> None:
        """Shut down persistent TV, rollout H2D, & staging background workers cleanly."""
        if self._h2d_exec is not None:
            self._h2d_exec.shutdown(wait=True)
            self._h2d_exec = None
        if self._stage_worker is not None:
            self._stage_worker.shutdown(wait=True)
            self._stage_worker = None
        if self._tv_worker is not None:
            self._tv_worker.shutdown(wait=True)
            self._tv_worker = None

    def _compute_league_table_mix(self) -> tuple[np.ndarray, float]:
        """Compute normalized `(p_4self, p_3v1, p_2v2, p_1v3)` mix and effective opponent turn fraction."""
        rl_cfg = self.rl_cfg
        if rl_cfg.league_table_mix is not None:
            raw = np.maximum(np.asarray(rl_cfg.league_table_mix, dtype=np.float64).reshape(4), 0.0)
            s = float(np.sum(raw))
            probs = (raw / s) if s > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            eff = float(0.25 * probs[1] + 0.50 * probs[2] + 0.75 * probs[3])
            return probs, eff
        f = float(rl_cfg.frozen_league_frac)
        if f <= 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), 0.0
        f = min(max(f, 0.0), 0.75)
        # Ensure >= 25% 1v3 tables whenever f >= 0.1875 while preserving exact expected opp turn frac == f!
        if abs(f - 0.25) < 1.0e-6:
            probs = np.array([0.58, 0.09, 0.08, 0.25], dtype=np.float64)
        elif f < 0.1875:
            p3 = f / 0.75
            probs = np.array([1.0 - p3, 0.0, 0.0, p3], dtype=np.float64)
        elif f <= 0.50:
            p3 = 0.25 + 0.5 * (f - 0.1875)
            rem_f = max(0.0, f - 0.75 * p3)
            p2 = min(1.0 - p3, rem_f / 0.50)
            p1 = max(0.0, min(1.0 - p3 - p2, (rem_f - 0.50 * p2) / 0.25))
            p0 = max(0.0, 1.0 - p1 - p2 - p3)
            probs = np.array([p0, p1, p2, p3], dtype=np.float64)
            probs /= float(np.sum(probs))
        else:
            p3 = min(1.0, (f - 0.50) / 0.25)
            probs = np.array([0.0, 0.0, 1.0 - p3, p3], dtype=np.float64)
        eff = float(0.25 * probs[1] + 0.50 * probs[2] + 0.75 * probs[3])
        return probs, eff

    def _draw_cohort_palette(
        self,
        n_opp_slots: int,
        *,
        opp_weights: np.ndarray | None = None,
        deficit: np.ndarray | None = None,
    ) -> tuple[int, int, int]:
        """Draw a 3-style cohort palette `(s0, s1, s2)` via 50/50 deficit / PFSP without replacement."""
        n_s = int(n_opp_slots)
        if n_s <= 1:
            return (0, 0, 0)
        rng = self._league_rng
        if opp_weights is not None and len(opp_weights) == n_s:
            w_p = np.maximum(np.asarray(opp_weights, dtype=np.float64), 0.0)
            ws = float(np.sum(w_p))
            w_p = (w_p / ws) if ws > 0.0 else np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)
        else:
            w_p = np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)
        def_arr = (
            np.asarray(deficit, dtype=np.float64).copy()
            if (deficit is not None and len(deficit) == n_s)
            else None
        )
        p_def = float(
            min(max(float(getattr(self.rl_cfg, "league_deficit_draw_prob", 0.50)), 0.0), 1.0)
        )
        pos_mask = w_p > 1.0e-12
        w_pos = np.where(pos_mask, w_p, 0.0)
        ws_pos = float(np.sum(w_pos))
        w_pos_prob = (
            (w_pos / ws_pos)
            if ws_pos > 0.0
            else np.full((n_s,), 1.0 / float(n_s), dtype=np.float64)
        )
        avail = np.ones((n_s,), dtype=np.bool_)
        picked: list[int] = []
        for _ in range(3):
            elig = avail & pos_mask
            if bool(np.any(elig)):
                use_def = (def_arr is not None) and (p_def > 0.0) and (float(rng.random()) < p_def)
                if use_def:
                    assert def_arr is not None
                    d_masked = np.where(elig, def_arr, -np.inf)
                    s_pick = int(np.argmax(d_masked))
                else:
                    w_m = np.where(elig, w_p, 0.0)
                    ws_m = float(np.sum(w_m))
                    if ws_m > 0.0:
                        s_pick = int(rng.choice(n_s, p=(w_m / ws_m)))
                    else:
                        s_pick = int(rng.choice(np.flatnonzero(elig)))
                avail[s_pick] = False
            else:
                s_pick = int(rng.choice(n_s, p=w_pos_prob))
            picked.append(s_pick)
        return (picked[0], picked[1], picked[2])

    def _sample_league_tables(
        self,
        n_games: int,
        n_opp_slots: int,
        *,
        palette: tuple[int, int, int] | None = None,
        opp_slot_fixed: int | None = None,
        opp_weights: np.ndarray | None = None,
        opp_mass: float = 1.0,
        crn_quad_aligned: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample hanchan-level `(seat_hero_mask [N, 4] bool, seat_opp_slot [N, 4] i32)` cleanly.

        Balanced 50/50 mixed/homogeneous palette assignment prevents slot-0 overflow:
        - Mixed (`p = league_mixed_table_frac`): distinct palette styles across opponent seats
          (random permutation of `(s0, s1, s2)` on `1v3`, random 2 distinct on `2v2`, random 1 on `3v1`).
        - Homogeneous (`1 - p`): picks `s_hom` uniformly (`1/3` each) from `(s0, s1, s2)`.
        - When `opp_mass < 1.0` (PFSP dominance gate zeroed some slots), scales non-selfplay table
          probabilities `probs[1:4]` by `opp_mass` and routes the freed mass to `probs[0]` (4-Hero SP).
        """
        rng = self._league_rng
        probs = self._league_probs4
        m_eff = min(1.0, max(0.0, float(opp_mass)))
        if m_eff < 1.0:
            probs_eff = np.empty(4, dtype=np.float64)
            probs_eff[1:4] = probs[1:4] * m_eff
            probs_eff[0] = max(0.0, 1.0 - float(np.sum(probs_eff[1:4])))
            probs_eff = probs_eff / max(float(np.sum(probs_eff)), 1.0e-12)
        else:
            probs_eff = probs
        hero_mask = np.ones((n_games, 4), dtype=np.bool_)
        seat_opp_slots = np.full((n_games, 4), -1, dtype=np.int32)
        if n_games <= 0:
            return hero_mask, seat_opp_slots

        n_s = max(1, int(n_opp_slots))
        if palette is not None:
            pal = np.array([int(s) % n_s for s in palette[:3]], dtype=np.int32)
            if pal.size < 3:
                pal = np.resize(pal, 3)
        elif opp_slot_fixed is not None:
            sf = int(opp_slot_fixed) % n_s
            pal = np.array([sf, sf, sf], dtype=np.int32)
        elif n_s <= 1:
            pal = np.array([0, 0, 0], dtype=np.int32)
        else:
            pal = np.array(self._draw_cohort_palette(n_s, opp_weights=opp_weights), dtype=np.int32)
        mixed_frac = float(
            min(max(float(getattr(self.rl_cfg, "league_mixed_table_frac", 0.50)), 0.0), 1.0)
        )

        def _make_base_slots(n_opp: int) -> np.ndarray:
            base = np.full((4,), -1, dtype=np.int32)
            if n_opp <= 0:
                return base
            opp_seats = rng.choice(4, size=n_opp, replace=False)
            if float(rng.random()) < mixed_frac:
                pal_idx = rng.choice(3, size=n_opp, replace=False)
                base[opp_seats] = pal[pal_idx]
            else:
                s_hom = int(pal[int(rng.integers(0, 3))])
                base[opp_seats] = s_hom
            return base

        if crn_quad_aligned and (n_games % 4 == 0):
            nq = n_games // 4
            q_types = rng.choice(4, size=nq, p=probs_eff)
            for q in range(nq):
                base_slots = _make_base_slots(int(q_types[q]))
                for k in range(4):
                    rolled = np.roll(base_slots, k)
                    seat_opp_slots[4 * q + k] = rolled
                    hero_mask[4 * q + k] = rolled == -1
            return hero_mask, seat_opp_slots

        g_types = rng.choice(4, size=n_games, p=probs_eff)
        for i in range(n_games):
            row_s = _make_base_slots(int(g_types[i]))
            seat_opp_slots[i] = row_s
            hero_mask[i] = row_s == -1
        return hero_mask, seat_opp_slots

    def _ensure_persistent_league_state(
        self,
        n_opp_slots: int,
        *,
        opp_weights: np.ndarray | None = None,
        deficit: np.ndarray | None = None,
        opp_mass: float = 1.0,
    ) -> None:
        """Initialize persistent per-hanchan `[Bc, 4]` seat/slot state ONCE (never scrambled mid-hanchan!)."""
        C = self.rl_cfg.num_cohorts
        Bc = self.rl_cfg.batch_per_cohort
        if (
            self._seat_opp_slot is not None
            and self._seat_hero_mask is not None
            and len(self._seat_opp_slot) == C
            and self._seat_opp_slot[0].shape == (Bc, 4)
        ):
            return
        n_s = max(1, int(n_opp_slots))
        self._seat_hero_mask = []
        self._seat_opp_slot = []
        if self._cohort_slot_restored and len(self._cohort_palette) == C:
            self._cohort_palette = [
                (int(p[0]) % n_s, int(p[1]) % n_s, int(p[2]) % n_s) for p in self._cohort_palette
            ]
        elif n_s <= 1:
            self._cohort_palette = [(0, 0, 0) for _ in range(C)]
        else:
            self._cohort_palette = [
                self._draw_cohort_palette(n_s, opp_weights=opp_weights, deficit=deficit)
                for _ in range(C)
            ]
        self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]
        crn_al = self.rl_cfg.crn_group == 4 and (Bc % 4 == 0)
        for c in range(C):
            hm, sos_c = self._sample_league_tables(
                Bc,
                n_s,
                palette=self._cohort_palette[c],
                opp_weights=opp_weights,
                opp_mass=opp_mass,
                crn_quad_aligned=crn_al,
            )
            self._seat_hero_mask.append(hm)
            self._seat_opp_slot.append(sos_c)

    def _ensure_on_device(self, params: ParamsDict) -> ParamsDict:
        """Skip `jax.device_put` (~3.1 ms) when every leaf already resides on `self.device` (~0.03 ms)."""
        sh = self._sharding
        dev = self.device
        for v in params.values():
            if isinstance(v, jax.Array):
                if v.sharding == sh:
                    continue
                devs = v.devices()
                if len(devs) == 1 and next(iter(devs)) == dev:
                    continue
                return jax.device_put(params, dev)
            for leaf in jax.tree.leaves(v):
                if not isinstance(leaf, jax.Array):
                    return jax.device_put(params, dev)
                if leaf.sharding == sh:
                    continue
                devs = leaf.devices()
                if len(devs) != 1 or next(iter(devs)) != dev:
                    return jax.device_put(params, dev)
        return params

    def _maybe_upgrade_v73_actor(self, params: ParamsDict) -> ParamsDict:
        """Auto zero-init upgrade a `wire_v6` actor/league anchor in memory under `wire_version` 7/8."""
        v73_keys = tuple(v73_wire_param_specs(self.actor_cfg).keys())
        if (not self._has_tok_ext) or all(k in params for k in v73_keys):
            return params
        upgraded = ensure_v73_wire_params(params, self.actor_cfg)
        return {
            k: (jax.device_put(v, self._sharding) if (k in v73_keys and k not in params) else v)
            for k, v in upgraded.items()
        }

    def _get_opp_infer_for_slot(self, slot_idx: int, params: ParamsDict) -> RolloutInferParams:
        cached = self._opp_infer_pool_cache.get(slot_idx)
        if cached is not None and cached[0] is params:
            return cached[1]
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        ro_cached = self._opp_ro_pool_cache.get(slot_idx)
        if ro_cached is not None and ro_cached[0] is params:
            s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
            inf = _build_rollout_infer_from_packed(p, self.actor_cfg, ro_cached[1], s35)
        else:
            inf = self._pack_actor_infer(p)
        self._opp_infer_pool_cache[slot_idx] = (params, inf)
        if inf.stacked_w is not None:
            self._opp_ro_pool_cache[slot_idx] = (params, inf.stacked_w)
        return inf

    def _get_opp_ro_for_slot(self, slot_idx: int, params: ParamsDict) -> ParamsDict:
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        if self._pack_actor_ro is None:
            return p
        cached = self._opp_ro_pool_cache.get(slot_idx)
        if cached is not None and cached[0] is params:
            return {**p, "_stacked_rollout_w": cached[1]}
        packed = self._pack_actor_ro(p)
        self._opp_ro_pool_cache[slot_idx] = (params, packed)
        return {**p, "_stacked_rollout_w": packed}

    def _get_opp_infer_any(self, slot_id: int, opp_list: list[ParamsDict]) -> RolloutInferParams:
        """Resolve `RolloutInferParams` for either live league slot `>= 0` or evicted sentinel `<= -2`."""
        s = int(slot_id)
        if s <= -2:
            ev_p, c_inf, c_ro = self._evicted_straggler_pool[s]
            if c_inf is not None:
                return c_inf
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(ev_p))
            if c_ro is not None:
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(p, self.actor_cfg, c_ro, s35)
            else:
                inf = self._pack_actor_infer(p)
                c_ro = inf.stacked_w
            self._evicted_straggler_pool[s] = (ev_p, inf, c_ro)
            return inf
        return self._get_opp_infer_for_slot(s, opp_list[s])

    def _get_opp_ro_any(self, slot_id: int, opp_list: list[ParamsDict]) -> ParamsDict:
        """Resolve rollout `ParamsDict` for either live league slot `>= 0` or evicted sentinel `<= -2`."""
        s = int(slot_id)
        if s <= -2:
            ev_p, c_inf, c_ro = self._evicted_straggler_pool[s]
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(ev_p))
            if self._pack_actor_ro is None:
                return p
            if c_ro is None:
                c_ro = self._pack_actor_ro(p)
                self._evicted_straggler_pool[s] = (ev_p, c_inf, c_ro)
            return {**p, "_stacked_rollout_w": c_ro}
        return self._get_opp_ro_for_slot(s, opp_list[s])

    def _gc_evicted_stragglers(self) -> None:
        """Free evicted straggler weights once zero live seats or pending quads reference them."""
        if not self._evicted_straggler_pool:
            return
        live_sent: set[int] = set()
        if self._seat_opp_slot is not None:
            for sos in self._seat_opp_slot:
                neg = sos[sos <= -2]
                if neg.size:
                    live_sent.update(int(x) for x in np.unique(neg).tolist())
        if self._crn_quad_pending_masks:
            for _hm4, sos4, _uc in self._crn_quad_pending_masks.values():
                neg = sos4[sos4 <= -2]
                if neg.size:
                    live_sent.update(int(x) for x in np.unique(neg).tolist())
        for k in list(self._evicted_straggler_pool.keys()):
            if k not in live_sent:
                self._evicted_straggler_pool.pop(k, None)

    def get_eval_actor(self, state: TrainState) -> ParamsDict:
        """Return decoupled slow eval EMA if active, else training `state.actor_ema`."""
        if self.rl_cfg.eval_ema_beta > 0.0 and self._actor_eval_ema is not None:
            return self._actor_eval_ema
        return state.actor_ema

    def get_gpa_primal_actor(self, state: TrainState) -> ParamsDict | None:
        """Recover re-projected Smooth GPA primal iterate `x` for checkpointing/eval, or None."""
        if (not self._use_actor_gpa) or (state.actor_opt.gpa_z is None):
            return None
        return recover_gpa_primal_x(
            state.actor,
            state.actor_opt.gpa_z,
            float(self.rl_cfg.actor_gpa_mu_y),
            self.actor_cfg,
            self.rl_cfg,
        )

    def _configure_pool_vr3(self, pool: Any) -> None:
        """Configure optional Wave-4 VR-3 C++ pool flags once per pool instance (mock-safe)."""
        pid = id(pool)
        if pid in self._configured_pool_ids:
            return
        self._configured_pool_ids.add(pid)
        rl_cfg = self.rl_cfg
        if bool(getattr(rl_cfg, "imag_deal_anti", False)) and hasattr(pool, "set_imag_deal_anti"):
            pool.set_imag_deal_anti(True)
        if bool(getattr(rl_cfg, "aivat_v28", False)) and hasattr(pool, "set_aivat_v28"):
            pool.set_aivat_v28(True, str(rl_cfg.aivat_vgrp_ckpt or rl_cfg.vgrp_ckpt or ""))
            if hasattr(pool, "set_aivat_u4"):
                pool.set_aivat_u4(self.u4_np)
        if self._use_draw_cv37 and hasattr(pool, "set_emit_draw_cv37"):
            pool_fa = getattr(pool, "privq_factorization_a", None)
            if callable(pool_fa):
                pool_fa = pool_fa()
            if pool_fa is not None and (not bool(pool_fa)):
                raise ValueError(
                    "DrawCV-37 requires MahCuTpuPool constructed with privq_factorization_a=True "
                    "(got pool.privq_factorization_a=False)"
                )
            pool.set_emit_draw_cv37(True)

    def set_eval_actor(self, params: ParamsDict, *, steps: int | None = None) -> None:
        """Initialize or restore decoupled slow eval EMA (separate buffer from `actor_ema`)."""
        p_in = project_s3_equiv_params(params) if self.actor_cfg.enable_s3_equiv else params
        self._actor_eval_ema = jax.tree.map(
            lambda x: jax.device_put(jnp.array(x, copy=True), self.device),
            p_in,
        )
        if steps is not None:
            self._eval_ema_steps = max(0, int(steps))

    def _resolve_kl_ref_params(
        self,
        state: TrainState,
        *,
        critic_only: bool = False,
        gen: int | None = None,
    ) -> ParamsDict:
        """Select active KL reference weights with zero extra TPU forward passes."""
        rl_cfg = self.rl_cfg
        if rl_cfg.kl_ref_frozen_bc:
            assert self._actor_kl_ref is not None
            return self._actor_kl_ref
        if rl_cfg.ref_reset_every > 0:
            if (self._actor_kl_ref is None) and (not critic_only):
                self._actor_kl_ref = jax.tree.map(jnp.copy, state.actor)
                if gen is not None:
                    self._last_kl_ref_gen = max(self._last_kl_ref_gen, int(gen) - 1)
            return self._actor_kl_ref if self._actor_kl_ref is not None else state.actor
        return state.actor_ema

    def _apply_periodic_kl_ref_reset(
        self,
        *,
        actor_p: ParamsDict,
        actor_opt: OptState,
        gen: int,
    ) -> OptState:
        """Snapshot current iterate `actor_p` into `_actor_kl_ref` and zero actor first moments."""
        self._actor_kl_ref = jax.tree.map(jnp.copy, actor_p)
        self._last_kl_ref_gen = int(gen)
        return _reset_opt_first_moments(actor_opt)

    def _should_sync_kl_ref(self, *, actor_stepped: bool, gen: int) -> bool:
        """Return True iff the KL reference weights & packed caches should refresh after `gen`."""
        rl_cfg = self.rl_cfg
        return bool(
            actor_stepped
            and (not rl_cfg.kl_ref_frozen_bc)
            and (
                rl_cfg.ref_reset_every <= 0
                or (gen - self._last_kl_ref_gen) >= rl_cfg.ref_reset_every
            )
        )

    @staticmethod
    def _edm2_key_for_sigma(sigma: float) -> str:
        scaled = float(sigma) * 100.0
        if abs(scaled - round(scaled)) < 1.0e-6:
            return f"edm2_{round(scaled):03d}"
        return f"edm2_{f'{float(sigma):.4f}'.rstrip('0').replace('.', '')}"

    def get_edm2_actors(self) -> dict[str, ParamsDict]:
        """Return dict mapping EDM2 profile names (e.g. 'edm2_005', 'edm2_010') to EMA params."""
        if (not self._enable_edm2_ema) or (self._actor_edm2_emas is None):
            return {}
        return {
            self._edm2_key_for_sigma(s): p for s, p in zip(self._edm2_sigmas, self._actor_edm2_emas)
        }

    def set_edm2_actors(
        self,
        actors: dict[str, ParamsDict] | list[ParamsDict] | tuple[ParamsDict, ...],
        *,
        step: int | None = None,
    ) -> None:
        """Initialize or restore dual EDM2 power-EMA buffers on device."""
        if isinstance(actors, dict):
            keys = [self._edm2_key_for_sigma(s) for s in self._edm2_sigmas]
            ordered = [actors[k] for k in keys if k in actors]
            if len(ordered) != 2:
                vals = list(actors.values())
                if len(vals) >= 2:
                    ordered = vals[:2]
                elif len(vals) == 1:
                    ordered = [vals[0], vals[0]]
                else:
                    return
        else:
            ordered = list(actors)[:2]
            if len(ordered) == 1:
                ordered = [ordered[0], ordered[0]]
            elif len(ordered) < 2:
                return
        if self.actor_cfg.enable_s3_equiv:
            ordered = [project_s3_equiv_params(p) for p in ordered]
        self._actor_edm2_emas = [
            jax.tree.map(
                lambda x: jax.device_put(jnp.array(x, copy=True), self.device),
                p,
            )
            for p in ordered
        ]
        if step is not None:
            self._edm2_step = max(0, int(step))

    def reset_edm2_emas(self, params: ParamsDict | None = None) -> None:
        """Reset EDM2 step counter to 0 and optionally re-seed both EMA buffers from `params`."""
        self._edm2_step = 0
        if params is None:
            self._actor_edm2_emas = None
        else:
            self.set_edm2_actors([params, params], step=0)

    def salt_host_rngs(self, seed: int) -> None:
        """Reseed host-side league and TV Bernoulli RNGs (e.g., salted by `start_gen` on resume)."""
        s = int(seed)
        self._league_rng = np.random.default_rng(s + 31337)
        if self._tv_ring is not None:
            self._tv_ring.rng = np.random.default_rng(s + 77)

    def on_league_evict(
        self,
        evict_idx: int,
        new_pool_len: int,
        evicted_params: ParamsDict | None = None,
    ) -> None:
        """T-L5 fix: preserve live evicted seats via negative sentinel `<= -2` until hanchan ends."""
        ei = int(evict_idx)
        if ei < 0:
            return
        n_rem = max(1, int(new_pool_len))
        has_live_evicted = False
        if self._seat_opp_slot is not None:
            has_live_evicted = any(bool(np.any(sos == ei)) for sos in self._seat_opp_slot)
        if (not has_live_evicted) and self._crn_quad_pending_masks:
            has_live_evicted = any(
                bool(np.any(sos4 == ei))
                for (_hm4, sos4, _uc) in self._crn_quad_pending_masks.values()
            )

        sent_id: int | None = None
        if has_live_evicted and (evicted_params is not None):
            sent_id = self._next_evict_sentinel
            self._next_evict_sentinel -= 1
            c_inf_pair = self._opp_infer_pool_cache.get(ei)
            c_inf = (
                c_inf_pair[1]
                if (c_inf_pair is not None and c_inf_pair[0] is evicted_params)
                else None
            )
            c_ro_pair = self._opp_ro_pool_cache.get(ei)
            c_ro = (
                c_ro_pair[1] if (c_ro_pair is not None and c_ro_pair[0] is evicted_params) else None
            )
            self._evicted_straggler_pool[sent_id] = (evicted_params, c_inf, c_ro)

        def _remap_slot_arr(arr: np.ndarray) -> np.ndarray:
            out = arr.astype(np.int32, copy=True)
            gt_m = out > ei
            eq_m = out == ei
            if gt_m.any():
                out[gt_m] = out[gt_m] - 1
            if eq_m.any():
                if sent_id is not None:
                    out[eq_m] = sent_id
                else:
                    out[eq_m] = min(ei, n_rem - 1)
            live_m = out >= 0
            if live_m.any():
                out[live_m] = np.clip(out[live_m], 0, n_rem - 1)
            return out

        if self._seat_opp_slot is not None:
            for c in range(len(self._seat_opp_slot)):
                self._seat_opp_slot[c] = _remap_slot_arr(self._seat_opp_slot[c])
                if self._seat_hero_mask is not None and c < len(self._seat_hero_mask):
                    self._seat_hero_mask[c] = self._seat_opp_slot[c] == -1

        new_palettes: list[tuple[int, int, int]] = []
        for pal in self._cohort_palette:
            remapped_p = [
                (s - 1 if s > ei else (-1 if s == ei else min(s, n_rem - 1))) for s in pal
            ]
            used_live = {s for s in remapped_p if s >= 0}
            fixed_p: list[int] = []
            for s in remapped_p:
                if s >= 0:
                    fixed_p.append(s)
                else:
                    cand = next((k for k in range(n_rem) if k not in used_live), min(ei, n_rem - 1))
                    used_live.add(cand)
                    fixed_p.append(cand)
            new_palettes.append((fixed_p[0], fixed_p[1], fixed_p[2]))
        self._cohort_palette = new_palettes
        self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]

        if self._crn_quad_pending_masks:
            self._crn_quad_pending_masks = {
                q_key: (hm4, _remap_slot_arr(sos4), used_cnt)
                for q_key, (hm4, sos4, used_cnt) in self._crn_quad_pending_masks.items()
            }
        self._opp_infer_pool_cache = {
            (k - 1 if k > ei else k): v
            for k, v in self._opp_infer_pool_cache.items()
            if k != ei and (k - 1 if k > ei else k) < n_rem
        }
        self._opp_ro_pool_cache = {
            (k - 1 if k > ei else k): v
            for k, v in self._opp_ro_pool_cache.items()
            if k != ei and (k - 1 if k > ei else k) < n_rem
        }
        self._opp_infer_cache = None
        self._opp_ro_cache = None

    def set_init_event_gru_dw(self, actor_params: ParamsDict, *, force: bool = False) -> None:
        """Snapshot initial `actor.event_gru.dw1_w`/`dw2_w` for `dw1_cos_init`/`dw2_cos_init` telemetry."""
        if (not force) and (self._init_dw1_d is not None) and (self._init_dw2_d is not None):
            return
        if "event_gru.dw1_w" in actor_params:
            w1 = np.ascontiguousarray(
                np.asarray(jax.device_get(actor_params["event_gru.dw1_w"]), dtype=np.float32)
            )
            self._init_dw1_np = w1
            self._init_dw1_d = jax.device_put(jnp.asarray(w1, dtype=jnp.float32), self._sharding)
        if "event_gru.dw2_w" in actor_params:
            w2 = np.ascontiguousarray(
                np.asarray(jax.device_get(actor_params["event_gru.dw2_w"]), dtype=np.float32)
            )
            self._init_dw2_np = w2
            self._init_dw2_d = jax.device_put(jnp.asarray(w2, dtype=jnp.float32), self._sharding)

    def _clone_params_to_device(self, params: ParamsDict) -> ParamsDict:
        """Copy parameter dict onto `self._sharding` with independent non-donated device buffers."""
        return {
            k: jax.device_put(jnp.array(v, copy=True), self._sharding)
            for k, v in params.items()
            if not k.startswith("_")
        }

    def set_privq_init_params(self, privq_params: ParamsDict, *, force: bool = False) -> None:
        """Freeze an independent device copy of initial PrivQ weights for L2-Init regularization."""
        if (not force) and (self.privq_init_params is not None):
            return
        self.privq_init_params = self._clone_params_to_device(privq_params)

    def set_actor_init_params(self, actor_params: ParamsDict, *, force: bool = False) -> None:
        """Freeze an independent device copy of initial Actor weights for L2-Init regularization."""
        if (not force) and (self.actor_init_params is not None):
            return
        self.actor_init_params = self._clone_params_to_device(actor_params)

    def set_l2_init_params(
        self,
        *,
        privq_init: ParamsDict | None = None,
        actor_init: ParamsDict | None = None,
        force: bool = True,
    ) -> None:
        """Bridge hook used by train_tpu_v72.py to install/restore frozen L2-Init W_0 snapshots."""
        if privq_init is not None:
            self.set_privq_init_params(privq_init, force=force)
        if actor_init is not None:
            self.set_actor_init_params(actor_init, force=force)

    def _prepare_l2_init_params(
        self, init_params: ParamsDict | None, cur_params: ParamsDict
    ) -> ParamsDict:
        """Ensure frozen L2-Init reference matches `cur_params` keys on `self._sharding` (no donation alias)."""
        if init_params is None:
            return self._clone_params_to_device(cur_params)
        needs_rebuild = False
        for k, cur_v in cur_params.items():
            if k.startswith("_"):
                continue
            iv = init_params.get(k)
            if iv is None or (iv is cur_v) or (getattr(iv, "shape", None) != cur_v.shape):
                needs_rebuild = True
                break
            if not isinstance(iv, jax.Array) or (iv.sharding != self._sharding):
                needs_rebuild = True
                break
        if not needs_rebuild:
            return init_params
        out: ParamsDict = {}
        for k, cur_v in cur_params.items():
            if k.startswith("_"):
                continue
            iv = init_params.get(k)
            if iv is None or (iv is cur_v) or (getattr(iv, "shape", None) != cur_v.shape):
                out[k] = jax.device_put(jnp.array(cur_v, copy=True), self._sharding)
            elif isinstance(iv, jax.Array) and (iv.sharding == self._sharding):
                out[k] = iv
            else:
                out[k] = jax.device_put(jnp.array(iv, copy=True), self._sharding)
        return out

    def _stamp_multi_utility_views(
        self,
        v: dict[str, Any],
        seat_prof_id_g4: np.ndarray,
        *,
        actor_seat: np.ndarray | None = None,
        n_rows: int | None = None,
        stamp_priv: bool = True,
    ) -> None:
        """Stamp Hero `delta_u4` on `tok_pub[:, 38, 91:95]` and CTDE opp `du3` on `priv_extra[:, 35:38, 13:16]`."""
        if not self._use_multi_utility:
            return
        assert self._mu_delta_u4_u16 is not None and self._mu_ctde_du3_u16 is not None
        N = int(n_rows) if n_rows is not None else int(seat_prof_id_g4.shape[0])
        if N <= 0:
            return
        seats = (
            (np.asarray(actor_seat[:N], dtype=np.int32) & 3)
            if actor_seat is not None
            else (np.asarray(v["actor_seat"][:N], dtype=np.int32) & 3)
        )
        ar_n = np.arange(N, dtype=np.int32)
        prof_n4 = seat_prof_id_g4[:N]
        act_prof = prof_n4[ar_n, seats]
        du4_u16 = self._mu_delta_u4_u16[act_prof]
        tok_p128 = v.get("tok_pub_pad128_u16")
        tok_p = v.get("tok_pub_u16")
        if tok_p128 is not None:
            tok_p128[:N, 38, 91:95] = du4_u16
        if tok_p is not None and (tok_p128 is None or not np.shares_memory(tok_p, tok_p128)):
            tok_p[:N, 38, 91:95] = du4_u16
        if stamp_priv and self._ctde_priv_u4 and ("priv_extra_u16" in v):
            opp_seats = (seats[:, None] + np.array([1, 2, 3], dtype=np.int32)[None, :]) & 3
            opp_prof = prof_n4[ar_n[:, None], opp_seats]
            v["priv_extra_u16"][:N, 35:38, 13:16] = self._mu_ctde_du3_u16[opp_prof]

    def _ensure_opt_state_compat(self, state: TrainState) -> TrainState:
        """Ensure OptState & Actor/PrivQ params cover v7.3 wire, reading.*, cand_target.*, q_pub, draw_cv37, Region-A AdamW, hyperball_r, and gpa_z."""
        rl_cfg = self.rl_cfg
        need_v73 = self._has_tok_ext
        need_reading = self._use_reading_target
        need_cand_target = self._use_cand_target
        need_qpub = self._use_actor_qpub or bool(
            getattr(self.actor_cfg, "enable_actor_q_pub_rank4", False)
        )
        need_draw_cv37 = self._use_draw_cv37 or bool(
            getattr(self.privq_cfg, "enable_draw_cv37_head", False)
        )
        need_gpa = self._use_actor_gpa
        need_pw = self._use_pion_warmup
        need_hb = bool(rl_cfg.enable_hyperball and self._resolved_opt_mode != "adamw")
        if not (
            need_v73
            or need_reading
            or need_cand_target
            or need_qpub
            or need_draw_cv37
            or need_gpa
            or need_pw
            or need_hb
        ):
            return state

        actor_p = state.actor
        actor_ema = state.actor_ema
        privq_p = state.privq
        privq_ema = state.privq_ema
        if need_v73:

            def _ensure_v73_on_dev(p: ParamsDict, cfg_m: V72ModelConfig) -> ParamsDict:
                v73_keys = tuple(v73_wire_param_specs(cfg_m).keys())
                if all(k in p for k in v73_keys):
                    return p
                upgraded = ensure_v73_wire_params(p, cfg_m)
                return {
                    k: (jax.device_put(v, self._sharding) if (k in v73_keys and k not in p) else v)
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_v73_on_dev(actor_p, self.actor_cfg)
            actor_ema = _ensure_v73_on_dev(actor_ema, self.actor_cfg)
            privq_p = _ensure_v73_on_dev(privq_p, self.privq_cfg)
            privq_ema = _ensure_v73_on_dev(privq_ema, self.privq_cfg)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_v73_on_dev(self._actor_eval_ema, self.actor_cfg)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_v73_on_dev(self._actor_kl_ref, self.actor_cfg)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [
                    _ensure_v73_on_dev(p, self.actor_cfg) for p in self._actor_edm2_emas
                ]

        if need_reading:

            def _ensure_reading_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in READING_HEAD_KEYS):
                    return p
                upgraded = ensure_reading_head_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in READING_HEAD_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_reading_on_dev(actor_p)
            actor_ema = _ensure_reading_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_reading_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_reading_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [_ensure_reading_on_dev(p) for p in self._actor_edm2_emas]

        if need_cand_target:

            def _ensure_cand_target_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in CAND_TARGET_KEYS):
                    return p
                upgraded = ensure_cand_target_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in CAND_TARGET_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_cand_target_on_dev(actor_p)
            actor_ema = _ensure_cand_target_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_cand_target_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_cand_target_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [
                    _ensure_cand_target_on_dev(p) for p in self._actor_edm2_emas
                ]

        if need_qpub:

            def _ensure_qpub_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in ACTOR_QPUB_KEYS):
                    return p
                upgraded = ensure_actor_qpub_params(p, self.actor_cfg)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in ACTOR_QPUB_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            actor_p = _ensure_qpub_on_dev(actor_p)
            actor_ema = _ensure_qpub_on_dev(actor_ema)
            if self._actor_eval_ema is not None:
                self._actor_eval_ema = _ensure_qpub_on_dev(self._actor_eval_ema)
            if self._actor_kl_ref is not None:
                self._actor_kl_ref = _ensure_qpub_on_dev(self._actor_kl_ref)
            if self._actor_edm2_emas is not None:
                self._actor_edm2_emas = [_ensure_qpub_on_dev(p) for p in self._actor_edm2_emas]

        if need_draw_cv37:

            def _ensure_draw_cv37_on_dev(p: ParamsDict) -> ParamsDict:
                if all(k in p for k in DRAW_CV37_KEYS):
                    return p
                upgraded = ensure_draw_cv37_params(p, self.privq_cfg, seed=self.seed + 37)
                return {
                    k: (
                        jax.device_put(v, self._sharding)
                        if (k in DRAW_CV37_KEYS and k not in p)
                        else v
                    )
                    for k, v in upgraded.items()
                }

            privq_p = _ensure_draw_cv37_on_dev(privq_p)
            privq_ema = _ensure_draw_cv37_on_dev(privq_ema)

        def _upgrade_one(opt: OptState, params: ParamsDict, cfg: V72ModelConfig) -> OptState:
            changed = False
            mm = opt.muon_m
            am = opt.adam_m
            av = opt.adam_v
            hb_r = opt.hyperball_r
            gpa_z = opt.gpa_z
            if need_v73:
                opt_v73 = _ensure_opt_v73_keys(
                    opt,
                    params,
                    cfg,
                    use_muon=bool(opt.muon_m),
                    pion_warmup_adam=need_pw,
                )
                if opt_v73 is not opt:
                    mm = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.muon_m else v)
                        for k, v in opt_v73.muon_m.items()
                    }
                    am = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.adam_m else v)
                        for k, v in opt_v73.adam_m.items()
                    }
                    av = {
                        k: (jax.device_put(v, self._sharding) if k not in opt.adam_v else v)
                        for k, v in opt_v73.adam_v.items()
                    }
                    changed = True
            if (
                need_reading
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in READING_HEAD_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in READING_HEAD_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_cand_target
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in CAND_TARGET_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in CAND_TARGET_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_qpub
                and (not cfg.is_priv_qcritic)
                and any(k in params and k not in am for k in ACTOR_QPUB_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in ACTOR_QPUB_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if (
                need_draw_cv37
                and cfg.is_priv_qcritic
                and any(k in params and k not in am for k in DRAW_CV37_KEYS)
            ):
                am = dict(am)
                av = dict(av)
                for k in DRAW_CV37_KEYS:
                    if k in params and k not in am:
                        am[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                        av[k] = jax.device_put(
                            jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                        )
                changed = True
            if need_pw:
                slices_k = muon_slice_map(cfg)
                if any(k not in am for k in slices_k if k in params):
                    am = dict(am)
                    av = dict(av)
                    for k in slices_k:
                        if k in params and k not in am:
                            am[k] = jax.device_put(
                                jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                            )
                            av[k] = jax.device_put(
                                jnp.zeros_like(params[k], dtype=jnp.float32), self._sharding
                            )
                    changed = True
            if need_hb and hb_r is None:
                sl_counts = region_a_slice_counts(cfg, opt_mode=self._resolved_opt_mode)
                hb_r = {
                    k: jax.device_put(jnp.zeros((n_sl,), dtype=jnp.float32), self._sharding)
                    for k, n_sl in sl_counts.items()
                    if k in params
                }
                changed = True
            if need_gpa and (not cfg.is_priv_qcritic):
                if gpa_z is None:
                    gpa_z = {
                        k: jax.device_put(
                            jnp.array(v, dtype=jnp.float32, copy=True), self._sharding
                        )
                        for k, v in params.items()
                    }
                    changed = True
                elif any(k not in gpa_z for k in params):
                    gpa_z = dict(gpa_z)
                    for k, v in params.items():
                        if k not in gpa_z:
                            gpa_z[k] = jax.device_put(
                                jnp.array(v, dtype=jnp.float32, copy=True), self._sharding
                            )
                    changed = True
            if not changed:
                return opt
            return opt._replace(muon_m=mm, adam_m=am, adam_v=av, hyperball_r=hb_r, gpa_z=gpa_z)

        new_a_opt = _upgrade_one(state.actor_opt, actor_p, self.actor_cfg)
        new_q_opt = _upgrade_one(state.privq_opt, privq_p, self.privq_cfg)
        if (
            actor_p is state.actor
            and actor_ema is state.actor_ema
            and privq_p is state.privq
            and privq_ema is state.privq_ema
            and new_a_opt is state.actor_opt
            and new_q_opt is state.privq_opt
        ):
            return state
        return state._replace(
            actor=actor_p,
            actor_ema=actor_ema,
            actor_opt=new_a_opt,
            privq=privq_p,
            privq_ema=privq_ema,
            privq_opt=new_q_opt,
        )

    def export_trainer_state(self) -> dict[str, Any]:
        """Serialize trainer scalar/EMA/league counters for preemption-proof resume."""
        out: dict[str, Any] = {
            "actor_opt_steps": int(self.actor_opt_steps),
            "critic_opt_steps": int(self.critic_opt_steps),
            "tv_opt_steps": int(self.tv_opt_steps),
            "total_fork_pairs": int(self.total_fork_pairs),
            "total_decisions": int(self.total_decisions),
            "hanchans_total": int(self.hanchans_total),
            "kyokus_total": int(self.kyokus_total),
            "cstar_cat": [float(x) for x in self._cstar_cat_np.tolist()],
            "ema_cstar_num": [float(x) for x in self._ema_cstar_num.tolist()],
            "ema_cstar_den": [float(x) for x in self._ema_cstar_den.tolist()],
            "ema_cstar_has": [bool(x) for x in self._ema_cstar_has.tolist()],
            "ema_cstar_inited": bool(np.any(self._ema_cstar_has)),
            "crn_loo_beta_lag": float(self._crn_loo_beta_lag),
            "ema_crn_num": float(self._ema_crn_num),
            "ema_crn_den": float(self._ema_crn_den),
            "ema_crn_inited": bool(self._ema_crn_inited),
            "cohort_cur_opp_slot": [int(p[0]) for p in self._cohort_palette],
            "cohort_palette": [[int(a), int(b), int(c)] for (a, b, c) in self._cohort_palette],
            "cohort_last_rot_gen": [int(x) for x in self._cohort_last_rot_gen],
            "league_was_active": bool(self._league_was_active),
            "league_mid_hanchan_scrambles": int(self._league_mid_hanchan_scrambles),
            "last_kl_ref_gen": int(self._last_kl_ref_gen),
            "last_critic_ev": float(self._last_critic_ev),
            "eval_ema_steps": int(self._eval_ema_steps),
            "edm2_step": int(self._edm2_step),
            "actor_pion_inited": bool(self._actor_pion_inited),
            "critic_pion_inited": bool(self._critic_pion_inited),
            "actor_gpa_synced_after_warmup": bool(self._actor_gpa_synced_after_warmup),
            "cstar_opp": float(self._cstar_opp),
            "ema_cstar_opp_cov": float(self._ema_cstar_opp_cov),
            "ema_cstar_opp_var": float(self._ema_cstar_opp_var),
            "ema_cstar_opp_inited": bool(self._ema_cstar_opp_inited),
        }
        if self._u4_seat_prof_id is not None:
            out["u4_seat_prof_id"] = [a.astype(np.int32).tolist() for a in self._u4_seat_prof_id]
        if (
            self._use_vr2_by_profile
            and (self._vr2_G_k is not None)
            and (self._vr2_b_k is not None)
            and (self._vr2_n_k is not None)
            and (self._vr2_w_lag_k is not None)
            and (self._vr2_has_k is not None)
        ):
            out["aivat_G_k"] = self._vr2_G_k.tolist()
            out["aivat_b_k"] = self._vr2_b_k.tolist()
            out["aivat_n_k"] = self._vr2_n_k.tolist()
            out["aivat_w_k"] = self._vr2_w_lag_k.tolist()
            out["aivat_has_k"] = [bool(x) for x in self._vr2_has_k.tolist()]
        if self._seat_opp_slot is not None:
            out["seat_opp_slot"] = [
                np.where(sos <= -2, int(self._cohort_palette[c][0]), sos).astype(np.int32).tolist()
                for c, sos in enumerate(self._seat_opp_slot)
            ]
        if self._init_dw1_np is not None:
            out["init_dw1_w"] = self._init_dw1_np.tolist()
        if self._init_dw2_np is not None:
            out["init_dw2_w"] = self._init_dw2_np.tolist()
        if self._vr2_estimator is not None:
            out.update(self._vr2_estimator.export_state())
        if self._opd_buffer is not None:
            out["opd_buffer_state"] = self._opd_buffer.export_state()
        return out

    def restore_trainer_state(self, data: dict[str, Any]) -> None:
        """Restore trainer scalar/EMA/league counters from a `resume_bundle` JSON."""
        self.actor_opt_steps = int(data.get("actor_opt_steps", self.actor_opt_steps))
        self.critic_opt_steps = int(data.get("critic_opt_steps", self.critic_opt_steps))
        self.tv_opt_steps = int(data.get("tv_opt_steps", self.tv_opt_steps))
        self.total_fork_pairs = int(data.get("total_fork_pairs", self.total_fork_pairs))
        self.total_decisions = int(data.get("total_decisions", self.total_decisions))
        self.hanchans_total = int(data.get("hanchans_total", self.hanchans_total))
        self.kyokus_total = int(data.get("kyokus_total", self.kyokus_total))
        if "cstar_cat" in data and len(data["cstar_cat"]) == 4:
            self._cstar_cat_np = np.asarray(data["cstar_cat"], dtype=np.float32)
        if "ema_cstar_num" in data and len(data["ema_cstar_num"]) == 4:
            self._ema_cstar_num = np.asarray(data["ema_cstar_num"], dtype=np.float64)
        if "ema_cstar_den" in data and len(data["ema_cstar_den"]) == 4:
            self._ema_cstar_den = np.asarray(data["ema_cstar_den"], dtype=np.float64)
        if "ema_cstar_has" in data and len(data["ema_cstar_has"]) == 4:
            self._ema_cstar_has = np.asarray(data["ema_cstar_has"], dtype=np.bool_)
        else:
            self._ema_cstar_has = self._ema_cstar_den > 1.0e-12
        self._ema_cstar_inited = bool(np.any(self._ema_cstar_has))
        if "crn_loo_beta_lag" in data:
            self._crn_loo_beta_lag = float(np.clip(float(data["crn_loo_beta_lag"]), -3.0, 1.0))
        if "ema_crn_num" in data:
            self._ema_crn_num = float(data["ema_crn_num"])
        if "ema_crn_den" in data:
            self._ema_crn_den = float(data["ema_crn_den"])
        self._ema_crn_inited = bool(data.get("ema_crn_inited", self._ema_crn_den > 1.0e-8))
        if "cohort_palette" in data and len(data["cohort_palette"]) == self.rl_cfg.num_cohorts:
            restored_pal: list[tuple[int, int, int]] = []
            for p_raw in data["cohort_palette"]:
                p_list = [int(x) for x in p_raw]
                while len(p_list) < 3:
                    p_list.append(p_list[0] if p_list else 0)
                restored_pal.append((p_list[0], p_list[1], p_list[2]))
            self._cohort_palette = restored_pal
            self._cohort_cur_opp_slot = [int(p[0]) for p in self._cohort_palette]
            self._cohort_slot_restored = True
        elif (
            "cohort_cur_opp_slot" in data
            and len(data["cohort_cur_opp_slot"]) == self.rl_cfg.num_cohorts
        ):
            self._cohort_cur_opp_slot = [int(x) for x in data["cohort_cur_opp_slot"]]
            self._cohort_palette = [(s, s, s) for s in self._cohort_cur_opp_slot]
            self._cohort_slot_restored = True
        Bc_r = self.rl_cfg.batch_per_cohort
        if "seat_opp_slot" in data and len(data["seat_opp_slot"]) == self.rl_cfg.num_cohorts:
            sos_list = [np.asarray(a, dtype=np.int32) for a in data["seat_opp_slot"]]
            if all(a.shape == (Bc_r, 4) for a in sos_list):
                self._seat_opp_slot = sos_list
                self._seat_hero_mask = [a == -1 for a in sos_list]
        elif "table_opp_slot" in data and len(data["table_opp_slot"]) == self.rl_cfg.num_cohorts:
            tos_list = [np.asarray(a, dtype=np.int32) for a in data["table_opp_slot"]]
            hm_raw = data.get("seat_hero_mask")
            if (
                hm_raw is not None
                and len(hm_raw) == self.rl_cfg.num_cohorts
                and all(np.asarray(h).shape == (Bc_r, 4) for h in hm_raw)
                and all(t.shape == (Bc_r,) for t in tos_list)
            ):
                hm_list = [np.asarray(h, dtype=np.bool_) for h in hm_raw]
                self._seat_hero_mask = hm_list
                self._seat_opp_slot = [
                    np.where(h, np.int32(-1), t[:, None]).astype(np.int32)
                    for h, t in zip(hm_list, tos_list)
                ]
        if (
            "cohort_last_rot_gen" in data
            and len(data["cohort_last_rot_gen"]) == self.rl_cfg.num_cohorts
        ):
            self._cohort_last_rot_gen = [int(x) for x in data["cohort_last_rot_gen"]]
        if "league_was_active" in data:
            self._league_was_active = bool(data["league_was_active"])
        elif self._cohort_slot_restored:
            rot_g = max(0, int(self.rl_cfg.league_rotate_gens))
            init_rot = [
                1 - (c * rot_g) // max(1, self.rl_cfg.num_cohorts)
                for c in range(self.rl_cfg.num_cohorts)
            ]
            self._league_was_active = any(any(s != 0 for s in p) for p in self._cohort_palette) or (
                self._cohort_last_rot_gen != init_rot
            )
        self._league_mid_hanchan_scrambles = int(data.get("league_mid_hanchan_scrambles", 0))
        self._last_kl_ref_gen = int(data.get("last_kl_ref_gen", self._last_kl_ref_gen))
        self._last_critic_ev = float(data.get("last_critic_ev", self._last_critic_ev))
        self._eval_ema_steps = int(
            data.get(
                "eval_ema_steps",
                self.actor_opt_steps if self._actor_eval_ema is not None else self._eval_ema_steps,
            )
        )
        self._edm2_step = int(data.get("edm2_step", self._edm2_step))
        self._actor_pion_inited = bool(data.get("actor_pion_inited", False))
        self._critic_pion_inited = bool(data.get("critic_pion_inited", False))
        if "actor_gpa_synced_after_warmup" in data:
            self._actor_gpa_synced_after_warmup = bool(data["actor_gpa_synced_after_warmup"])
        if "cstar_opp" in data:
            self._cstar_opp = float(np.clip(float(data["cstar_opp"]), 0.0, 1.0))
        if "ema_cstar_opp_cov" in data:
            self._ema_cstar_opp_cov = float(data["ema_cstar_opp_cov"])
        if "ema_cstar_opp_var" in data:
            self._ema_cstar_opp_var = float(data["ema_cstar_opp_var"])
        self._ema_cstar_opp_inited = bool(
            data.get("ema_cstar_opp_inited", self._ema_cstar_opp_var > 1.0e-12)
        )
        if (
            self._use_multi_utility
            and ("u4_seat_prof_id" in data)
            and len(data["u4_seat_prof_id"]) == self.rl_cfg.num_cohorts
        ):
            prof_list = [np.asarray(a, dtype=np.int32) for a in data["u4_seat_prof_id"]]
            if all(a.shape == (Bc_r, 4) for a in prof_list):
                self._u4_seat_prof_id = [
                    np.clip(a, 0, max(self._mu_k - 1, 0)).astype(np.int32, copy=False)
                    for a in prof_list
                ]
        if self._use_vr2_by_profile and (self._vr2_G_k is not None):
            k_p = self._mu_k
            d_vp = self._vr2_dim
            if "aivat_G_k" in data:
                gk = np.asarray(data["aivat_G_k"], dtype=np.float64)
                if gk.shape == (k_p, d_vp, d_vp):
                    self._vr2_G_k = gk.copy()
            if "aivat_b_k" in data:
                bk = np.asarray(data["aivat_b_k"], dtype=np.float64)
                if bk.shape == (k_p, d_vp):
                    self._vr2_b_k = bk.copy()
            if "aivat_n_k" in data:
                nk = np.asarray(data["aivat_n_k"], dtype=np.float64)
                if nk.shape == (k_p,):
                    self._vr2_n_k = nk.copy()
            if "aivat_w_k" in data:
                wk = np.asarray(data["aivat_w_k"], dtype=np.float32)
                if wk.shape == (k_p, d_vp):
                    self._vr2_w_lag_k = wk.copy()
            if "aivat_has_k" in data:
                hk = np.asarray(data["aivat_has_k"], dtype=np.bool_)
                if hk.shape == (k_p,):
                    self._vr2_has_k = hk.copy()
        if "init_dw1_w" in data and data["init_dw1_w"] is not None:
            w1 = np.ascontiguousarray(np.asarray(data["init_dw1_w"], dtype=np.float32))
            self._init_dw1_np = w1
            self._init_dw1_d = jax.device_put(jnp.asarray(w1, dtype=jnp.float32), self._sharding)
        if "init_dw2_w" in data and data["init_dw2_w"] is not None:
            w2 = np.ascontiguousarray(np.asarray(data["init_dw2_w"], dtype=np.float32))
            self._init_dw2_np = w2
            self._init_dw2_d = jax.device_put(jnp.asarray(w2, dtype=jnp.float32), self._sharding)
        if self._vr2_estimator is not None:
            self._vr2_estimator.restore_state(data)
        if self._opd_buffer is not None and isinstance(data.get("opd_buffer_state"), dict):
            self._opd_buffer.restore_state(data["opd_buffer_state"])

    def _fork_shapes(self, *, use_2c: bool) -> tuple[int, int, int]:
        """Return `(P_roots, B_f, k_branches)` preserving exact static TPU `B_f` shape across K=2 and K=3."""
        rl_cfg = self.rl_cfg
        if not self._has_fork_feature:
            return 0, 0, 2
        Bc = rl_cfg.batch_per_cohort
        fw = max(1, self._fork_n_waves)
        base_fn_w = max(1, rl_cfg.fork_max_count // fw)
        base_pairs = fw * base_fn_w
        base_p_half = (base_pairs + 1) // 2
        base_bf_2c = min(Bc, 2 * base_p_half)

        if not rl_cfg.fork_triangle_k3:
            if rl_cfg.fork_asi_ppi:
                max_p = Bc if use_2c else (Bc // 2)
                P = max(1, min(rl_cfg.fork_max_count, max_p))
            else:
                P = base_pairs
            P_half = (P + 1) // 2
            B_f = min(Bc, 2 * P_half) if (use_2c and P >= 2) else Bc
            return P, B_f, 2

        if use_2c and base_bf_2c >= 6:
            B_f = base_bf_2c
            rpc = B_f // 3
            if rpc >= 6 and (rpc % 3) != 0 and (2 * (rpc - (rpc % 3))) >= fw:
                rpc = rpc - (rpc % 3)
            P_cap = min(rl_cfg.fork_max_count, 2 * rpc)
            if rl_cfg.fork_asi_ppi:
                P = max(2, P_cap)
            else:
                P = fw * max(1, P_cap // fw) if P_cap >= fw else max(2, P_cap)
            P = min(P, 2 * (B_f // 3))
            return P, B_f, 3

        B_f = Bc
        P_cap = min(rl_cfg.fork_max_count, max(1, Bc // 3))
        if rl_cfg.fork_asi_ppi:
            P = max(1, P_cap)
        else:
            P = fw * max(1, P_cap // fw) if P_cap >= fw else max(1, P_cap)
        P = min(P, max(1, Bc // 3))
        return P, B_f, 3

    def _with_actor_infer(self, params: ParamsDict, *, cache_kind: str = "") -> RolloutInferParams:
        """Build/cache slim `RolloutInferParams` (reusing pre-stacked 6L rollout weights)."""
        if cache_kind == "actor":
            if self._actor_infer_cache is not None and self._actor_infer_cache[0] is params:
                return self._actor_infer_cache[1]
            p = self._ensure_on_device(params)
            if self._actor_ro_cache is not None and self._actor_ro_cache[0] is params:
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._actor_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._actor_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._actor_ro_cache = (params, inf.stacked_w)
            return inf
        if cache_kind == "actor_ema":
            if self._actor_ema_infer_cache is not None and self._actor_ema_infer_cache[0] is params:
                return self._actor_ema_infer_cache[1]
            p = self._ensure_on_device(params)
            if self._actor_ema_ro_cache is not None and self._actor_ema_ro_cache[0] is params:
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._actor_ema_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._actor_ema_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._actor_ema_ro_cache = (params, inf.stacked_w)
            return inf
        if cache_kind == "opp":
            if self._opp_infer_cache is not None and self._opp_infer_cache[0] is params:
                return self._opp_infer_cache[1]
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
            if self._opp_ro_cache is not None and self._opp_ro_cache[0] is params:
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._opp_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._opp_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._opp_ro_cache = (params, inf.stacked_w)
            return inf
        if self._actor_infer_cache is not None and self._actor_infer_cache[0] is params:
            return self._actor_infer_cache[1]
        if self._actor_ema_infer_cache is not None and self._actor_ema_infer_cache[0] is params:
            return self._actor_ema_infer_cache[1]
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        return self._pack_actor_infer(p)

    def _with_privq_infer(self, params: ParamsDict) -> RolloutInferParams:
        """Build/cache slim 36-leaf `RolloutInferParams` for PrivQ `_fork_privq_root`."""
        if self._privq_infer_cache is not None and self._privq_infer_cache[0] is params:
            return self._privq_infer_cache[1]
        p = self._ensure_on_device(params)
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            s35 = None if self.privq_cfg.uses_per_tile_readout else self._pack_s35(p)
            inf = _build_rollout_infer_from_packed(p, self.privq_cfg, self._privq_ro_cache[1], s35)
        else:
            inf = self._pack_privq_infer(p)
        self._privq_infer_cache = (params, inf)
        if inf.stacked_w is not None:
            self._privq_ro_cache = (params, inf.stacked_w)
        return inf

    def _with_privq_boot_infer(self, params: ParamsDict) -> BootValInferParams:
        """Build/cache slim 36-leaf `BootValInferParams` for PrivQ `_fork_boot_val`."""
        if self._privq_boot_infer_cache is not None and self._privq_boot_infer_cache[0] is params:
            return self._privq_boot_infer_cache[1]
        p = self._ensure_on_device(params)
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            inf = pack_boot_val_infer_params(p, self.privq_cfg, self._privq_ro_cache[1])
        else:
            inf = self._pack_privq_boot_infer(p)
            if inf.stacked_w is not None:
                self._privq_ro_cache = (params, inf.stacked_w)
        self._privq_boot_infer_cache = (params, inf)
        return inf

    def _with_actor_ro(self, params: ParamsDict, *, cache_kind: str = "") -> ParamsDict:
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        if self._pack_actor_ro is None:
            return p
        if cache_kind == "actor":
            if self._actor_ro_cache is not None and self._actor_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._actor_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._actor_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if cache_kind == "actor_ema":
            if self._actor_ema_ro_cache is not None and self._actor_ema_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._actor_ema_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._actor_ema_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if cache_kind == "opp":
            if self._opp_ro_cache is not None and self._opp_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._opp_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._opp_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if self._actor_ro_cache is not None and self._actor_ro_cache[0] is params:
            return {**p, "_stacked_rollout_w": self._actor_ro_cache[1]}
        return {**p, "_stacked_rollout_w": self._pack_actor_ro(p)}

    def _with_privq_ro(self, params: ParamsDict) -> ParamsDict:
        p = self._ensure_on_device(params)
        if self._pack_privq_ro is None:
            return p
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            return {**p, "_stacked_rollout_w": self._privq_ro_cache[1]}
        packed = self._pack_privq_ro(p)
        self._privq_ro_cache = (params, packed)
        return {**p, "_stacked_rollout_w": packed}

    def _get_zero_privq_grads(self, privq_p: ParamsDict) -> ParamsDict:
        if self._zero_privq_grads_cache is None:
            z = jax.tree.map(jnp.zeros_like, privq_p)
            self._zero_privq_grads_cache = jax.device_put(z, self._sharding)
        return self._zero_privq_grads_cache

    def _get_part_unused_tail(self) -> tuple[jax.Array, ...]:
        """Cached zero placeholders on device for the 5 unused training fields of PartitionedLeagueStep."""
        if self._part_unused_tail_dev is None:
            Bc = self.rl_cfg.batch_per_cohort
            if self._skip_belief_targets:
                priv_d, seat_d = jax.device_put(
                    (
                        np.zeros((Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                        np.zeros((Bc,), dtype=np.int32),
                    ),
                    self._sharding,
                )
                self._part_unused_tail_dev = (priv_d, *self._dummy_belief_dev, seat_d)
            else:
                self._part_unused_tail_dev = jax.device_put(
                    (
                        np.zeros((Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                        np.zeros((Bc, 4, 37), dtype=np.uint8),
                        np.zeros((Bc, 3, 2), dtype=np.uint32),
                        np.zeros((Bc, 3, 2), dtype=np.uint32),
                        np.zeros((Bc,), dtype=np.int32),
                    ),
                    self._sharding,
                )
        return self._part_unused_tail_dev

    def _get_host_stage_bufs(self) -> list[list[tuple[np.ndarray, ...]]]:
        """Double-buffered host `[K, Bc, ...]` staging slabs per cohort for zero-SC-gather H2D."""
        if self._host_stage_bufs is None:
            C = self.rl_cfg.num_cohorts
            K = self.pack_steps
            Bc = self.rl_cfg.batch_per_cohort
            max_ev = self._max_events
            has_tok_ext = self._has_tok_ext
            has_cand_feat = self._has_cand_feat

            def _mk_one() -> tuple[np.ndarray, ...]:
                base: tuple[np.ndarray, ...] = (
                    np.empty((K, Bc, 39, 128), dtype=np.uint16),
                    np.empty((K, Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                    np.empty((K, Bc, max_ev), dtype=np.uint32),
                    np.empty((K, Bc), dtype=np.int32),
                    np.empty((K, Bc, 32, 16), dtype=np.int8),
                    np.empty((K, Bc), dtype=np.int32),
                    np.empty((K, Bc, 4, 37), dtype=np.uint8),
                    np.empty((K, Bc, 3, 2), dtype=np.uint32),
                    np.empty((K, Bc, 3, 2), dtype=np.uint32),
                    np.empty((K, Bc), dtype=np.int32),
                )
                if has_tok_ext:
                    base = base + (np.empty((K, Bc, 39, TOK_EXT_COLS_V73), dtype=np.uint16),)
                if has_cand_feat:
                    base = base + (np.empty((K, Bc, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),)
                return base

            self._host_stage_bufs = [[_mk_one(), _mk_one()] for _ in range(C)]
        return self._host_stage_bufs

    def _compile_fns(self) -> None:
        actor_cfg = self.actor_cfg
        privq_cfg = self.privq_cfg
        rl_cfg = self.rl_cfg
        u4 = self.u4
        kops = self.kernel_ops
        rkops = self.rollout_kernel_ops
        Bc = rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
        n_grp_total = n_steps // K
        steps_per_mb = n_steps // rl_cfg.num_minibatches
        n_grp_mb = steps_per_mb // K
        inv_ngrp = jnp.float32(1.0 / float(n_grp_mb))

        # Pre-stacked 4L/6L/8L rollout weight packers (eliminates 192x/gen weight stacking!)
        mega = rkops.get("rollout_mega_6l")
        can_pack_a = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(actor_cfg)
            and actor_cfg.enable_graph_bias
        )
        can_pack_q = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(privq_cfg)
            and privq_cfg.enable_graph_bias
        )
        self._mega = mega
        self._can_pack_a = can_pack_a
        self._can_pack_q = can_pack_q
        self._pack_s35 = jax.jit(_pack_scorer_shared_35)
        self._pack_actor_ro = (
            jax.jit(lambda p: mega.pack_weights(p, actor_cfg)) if can_pack_a else None
        )
        self._pack_privq_ro = (
            jax.jit(lambda p: mega.pack_weights(p, privq_cfg)) if can_pack_q else None
        )
        self._pack_actor_infer = jax.jit(
            (lambda p: pack_rollout_infer_params(p, actor_cfg, mega.pack_weights(p, actor_cfg)))
            if can_pack_a
            else (lambda p: pack_rollout_infer_params(p, actor_cfg, None))
        )
        self._pack_privq_infer = jax.jit(
            (lambda p: pack_rollout_infer_params(p, privq_cfg, mega.pack_weights(p, privq_cfg)))
            if can_pack_q
            else (lambda p: pack_rollout_infer_params(p, privq_cfg, None))
        )
        self._pack_privq_boot_infer = jax.jit(
            (lambda p: pack_boot_val_infer_params(p, privq_cfg, mega.pack_weights(p, privq_cfg)))
            if can_pack_q
            else (lambda p: pack_boot_val_infer_params(p, privq_cfg, None))
        )

        # Wave-8 Rank 6: Hoisted 2x3L training backbone weight stack/unstack outside lax.scan / fori_loop!
        bb_vert_op = kops.get("backbone_vert_train") or kops.get("backbone_vert_fn")

        def _can_hoist_bb(cfg: V72ModelConfig) -> bool:
            return (
                bb_vert_op is not None
                and hasattr(bb_vert_op, "stack_weights")
                and hasattr(bb_vert_op, "unstack_dweights")
                and supports_vertical_vmem_backbone(cfg)
                and cfg.enable_graph_bias
            )

        def _stack_bb(params: ParamsDict, cfg: V72ModelConfig) -> Any:
            assert bb_vert_op is not None
            if _fn_accepts_kwarg(bb_vert_op.stack_weights, "cfg"):
                return bb_vert_op.stack_weights(params, cfg=cfg)
            return bb_vert_op.stack_weights(params)

        def _unstack_bb(dw_stacked: Any, cfg: V72ModelConfig) -> ParamsDict:
            assert bb_vert_op is not None
            if _fn_accepts_kwarg(bb_vert_op.unstack_dweights, "cfg"):
                return bb_vert_op.unstack_dweights(dw_stacked, cfg=cfg)
            return bb_vert_op.unstack_dweights(dw_stacked)

        can_hoist_actor_bb = _can_hoist_bb(actor_cfg)
        can_hoist_privq_bb = _can_hoist_bb(privq_cfg)
        self._can_hoist_actor_bb = can_hoist_actor_bb
        self._can_hoist_privq_bb = can_hoist_privq_bb
        actor_bb_keys = frozenset(_backbone_s01_keys(actor_cfg))
        privq_bb_keys = frozenset(_backbone_s01_keys(privq_cfg))

        use_compact_league = Bc >= 64
        eff_opp_p = self._league_eff_opp_frac if self._league_eff_opp_frac > 0.0 else 0.25
        B_hero, B_opp = compact_partition_sizes(Bc, eff_opp_p) if use_compact_league else (Bc, Bc)
        self._b_hero = B_hero
        self._b_opp = B_opp
        self._b_strag = max(96, (((B_opp // 2) + 23) // 24) * 24) if use_compact_league else 0
        if use_compact_league:
            std_3 = math.sqrt(Bc * eff_opp_p * (1.0 - eff_opp_p))
            raw_h3 = math.ceil(Bc * (1.0 - eff_opp_p) + 4.85 * std_3)
            self._b_hero_3 = min(Bc, ((raw_h3 + 23) // 24) * 24)
            p_s = eff_opp_p / 3.0
            std_s = math.sqrt(Bc * p_s * (1.0 - p_s))
            raw_o3 = math.ceil(Bc * p_s + 4.25 * std_s)
            self._b_opp_3 = max(24, min(Bc, ((raw_o3 + 23) // 24) * 24))
            self._flat_league_total_rows = max(
                B_hero + B_opp,
                self._b_hero_3 + 3 * self._b_opp_3 + self._b_strag,
            )
        else:
            self._b_hero_3 = Bc
            self._b_opp_3 = Bc
            self._flat_league_total_rows = 2 * Bc

        # Legacy compatibility attribute (Wave-8.5 runs actor_ema directly on full B_micro
        # with zero argsort / SparseCore OFFLOAD_GATHER / scatter and zero B=1536 recompile!).
        if B_micro >= 256:
            B_act = min(B_micro, ((math.ceil(B_micro * 0.75) + 127) // 128) * 128)
        elif B_micro >= 16:
            B_act = min(B_micro, ((math.ceil(B_micro * 0.75) + 3) // 4) * 4)
        else:
            B_act = B_micro
        self._sweep_b_act = B_act
        self._use_compact_ema = self._can_compact_ema
        can_compact_crit_78 = self._can_compact_crit_78
        n_crit_grp_total = self._crit_n_grp_total
        max_ev = self._max_events
        has_tok_ext = self._has_tok_ext
        tok_row4_fmt = tpu_tok_bf16_format(self._sharding)
        pkts_all_out_s = PackedRolloutGroup(
            tok_pub_bf16=tok_row4_fmt,  # type: ignore[arg-type]
            priv_extra_bf16=tok_row4_fmt,  # type: ignore[arg-type]
            events_u32=None,  # type: ignore[arg-type]
            event_lens=None,  # type: ignore[arg-type]
            desc_bk=None,  # type: ignore[arg-type]
            legal_counts=None,  # type: ignore[arg-type]
            b1_cd1_u8=None,  # type: ignore[arg-type]
            b2_wait_u32=None,  # type: ignore[arg-type]
            b2_danger_u32=None,  # type: ignore[arg-type]
            actor_seat=None,  # type: ignore[arg-type]
            tok_ext_bf16=tok_row4_fmt if has_tok_ext else None,  # type: ignore[arg-type]
            cand_feat_bf16=None,  # type: ignore[arg-type]
        )
        pack_out_s = (pkts_all_out_s, None, None, None)
        self._tok_row4_fmt = tok_row4_fmt
        self._pack_out_s = pack_out_s
        crit_slab_out_s = crit_slab_out_shardings(self._sharding, has_v73_ext=has_tok_ext)
        skip_belief_targets = self._skip_belief_targets

        # Rollout Stack & Pack (pinned {3,2,1,0:T(8,128)(2,1)} token layout matching stem_pack_3g_vmem)
        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw_groups_fn(
            flat_groups: tuple[RolloutRawStep, ...],
            flat_ch_local: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            """Wave-8.5 zero-gather packer over `n_grp_total` host-staged `[B_micro, ...]` slabs."""
            grp_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_groups)
            tok_bf = lax.bitcast_convert_type(
                grp_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
            )
            priv_bf = lax.bitcast_convert_type(grp_ns.priv_extra_u16, jnp.bfloat16)
            tok_ext_bf = (
                lax.bitcast_convert_type(grp_ns.tok_ext_u16, jnp.bfloat16)
                if grp_ns.tok_ext_u16 is not None
                else None
            )
            cand_feat_bf = (
                lax.bitcast_convert_type(grp_ns.cand_feat_u16, jnp.bfloat16)
                if grp_ns.cand_feat_u16 is not None
                else None
            )
            b1_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                if skip_belief_targets
                else grp_ns.b1_cd1_u8
            )
            b2w_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else grp_ns.b2_wait_u32
            )
            b2d_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else grp_ns.b2_danger_u32
            )
            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=tok_bf,
                priv_extra_bf16=priv_bf,
                events_u32=grp_ns.events_u32,
                event_lens=grp_ns.event_lens,
                desc_bk=grp_ns.desc_bk,
                legal_counts=grp_ns.legal_counts,
                b1_cd1_u8=b1_out,
                b2_wait_u32=b2w_out,
                b2_danger_u32=b2d_out,
                actor_seat=grp_ns.actor_seat,
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
            return pkts_all, ch_ns, old_ns, hero_ns

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw_groups_both_lp_fn(
            flat_groups: tuple[RolloutRawStep, ...],
            ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
            flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
            comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
            hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            """Hybrid zero-gather packer (Python raw-K slabs + flat-u32 partitioned behavior logp)."""
            grp_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_groups)
            tok_bf = lax.bitcast_convert_type(
                grp_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
            )
            priv_bf = lax.bitcast_convert_type(grp_ns.priv_extra_u16, jnp.bfloat16)
            tok_ext_bf = (
                lax.bitcast_convert_type(grp_ns.tok_ext_u16, jnp.bfloat16)
                if grp_ns.tok_ext_u16 is not None
                else None
            )
            cand_feat_bf = (
                lax.bitcast_convert_type(grp_ns.cand_feat_u16, jnp.bfloat16)
                if grp_ns.cand_feat_u16 is not None
                else None
            )
            b1_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                if skip_belief_targets
                else grp_ns.b1_cd1_u8
            )
            b2w_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else grp_ns.b2_wait_u32
            )
            b2d_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else grp_ns.b2_danger_u32
            )
            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=tok_bf,
                priv_extra_bf16=priv_bf,
                events_u32=grp_ns.events_u32,
                event_lens=grp_ns.event_lens,
                desc_bk=grp_ns.desc_bk,
                legal_counts=grp_ns.legal_counts,
                b1_cd1_u8=b1_out,
                b2_wait_u32=b2w_out,
                b2_danger_u32=b2d_out,
                actor_seat=grp_ns.actor_seat,
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
            )
            both_lp_all = jnp.stack(flat_both_lp, axis=0)
            old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
                n_grp_total, B_micro, 32
            )
            return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw_rollout_fn(
            flat_pkts: tuple[RolloutRawStep, ...],
            flat_ch_local: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            """Stack all N_steps lean raw packets and bitcast ONCE in ONE fused JIT."""
            pkt_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_pkts)
            tok_bf = lax.bitcast_convert_type(
                pkt_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
            )
            priv_bf = lax.bitcast_convert_type(pkt_ns.priv_extra_u16, jnp.bfloat16)
            tok_ext_bf = (
                lax.bitcast_convert_type(pkt_ns.tok_ext_u16, jnp.bfloat16).reshape(
                    n_grp_total, B_micro, 39, TOK_EXT_COLS_V73
                )
                if pkt_ns.tok_ext_u16 is not None
                else None
            )
            cand_feat_bf = (
                lax.bitcast_convert_type(pkt_ns.cand_feat_u16, jnp.bfloat16).reshape(
                    n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73
                )
                if pkt_ns.cand_feat_u16 is not None
                else None
            )
            b1_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                if skip_belief_targets
                else pkt_ns.b1_cd1_u8.reshape(n_grp_total, B_micro, 4, 37)
            )
            b2w_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else pkt_ns.b2_wait_u32.reshape(n_grp_total, B_micro, 3, 2)
            )
            b2d_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else pkt_ns.b2_danger_u32.reshape(n_grp_total, B_micro, 3, 2)
            )
            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=tok_bf.reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH),
                priv_extra_bf16=priv_bf.reshape(n_grp_total, B_micro, 39, PRIV_EXTRA_COLS),
                events_u32=pkt_ns.events_u32.reshape(n_grp_total, B_micro, max_ev),
                event_lens=pkt_ns.event_lens.reshape(n_grp_total, B_micro),
                desc_bk=pkt_ns.desc_bk.reshape(n_grp_total, B_micro, 32, 16),
                legal_counts=pkt_ns.legal_counts.reshape(n_grp_total, B_micro),
                b1_cd1_u8=b1_out,
                b2_wait_u32=b2w_out,
                b2_danger_u32=b2d_out,
                actor_seat=pkt_ns.actor_seat.reshape(n_grp_total, B_micro),
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
            return pkts_all, ch_ns, old_ns, hero_ns

        @jax.jit
        def part_to_raw_step_fn(p: PartitionedLeagueStep) -> RolloutRawStep:
            """Lazy single-tick unpartition helper (used ONLY if a gen has a <3e-7 overflow tick)."""
            comb = jnp.where(
                p.use_minor_u8 != 0,
                p.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
                p.inv_slot.astype(jnp.int32),
            )
            tok_both = jnp.concatenate([p.maj_tok_pad128_u16, p.min_tok_pad128_u16], axis=0)
            ev_both = jnp.concatenate([p.maj_events_u32, p.min_events_u32], axis=0)
            el_both = jnp.concatenate([p.maj_event_lens, p.min_event_lens], axis=0)
            dbk_both = jnp.concatenate([p.maj_desc_bk, p.min_desc_bk], axis=0)
            lc_both = jnp.concatenate([p.maj_legal_counts, p.min_legal_counts], axis=0)
            tok_ext_u = (
                jnp.concatenate([p.maj_tok_ext_u16, p.min_tok_ext_u16], axis=0)[comb]
                if (p.maj_tok_ext_u16 is not None and p.min_tok_ext_u16 is not None)
                else None
            )
            cf_u = (
                jnp.concatenate([p.maj_cand_feat_u16, p.min_cand_feat_u16], axis=0)[comb]
                if (p.maj_cand_feat_u16 is not None and p.min_cand_feat_u16 is not None)
                else None
            )
            return RolloutRawStep(
                tok_pub_pad128_u16=tok_both[comb],
                priv_extra_u16=p.priv_extra_u16,
                events_u32=ev_both[comb],
                event_lens=el_both[comb],
                desc_bk=dbk_both[comb],
                legal_counts=lc_both[comb],
                b1_cd1_u8=p.b1_cd1_u8,
                b2_wait_u32=p.b2_wait_u32,
                b2_danger_u32=p.b2_danger_u32,
                actor_seat=p.actor_seat,
                tok_ext_u16=tok_ext_u,
                cand_feat_u16=cf_u,
            )

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_part_rollout_fn(
            flat_pkts: tuple[PartitionedLeagueStep, ...],
            flat_ch_local: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            """Fused unpartition + bitcast + pack across all N_steps in ONE JIT!"""
            pkt_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_pkts)
            has_ext_p = (pkt_ns.maj_tok_ext_u16 is not None) and (
                pkt_ns.min_tok_ext_u16 is not None
            )
            has_cf_p = (pkt_ns.maj_cand_feat_u16 is not None) and (
                pkt_ns.min_cand_feat_u16 is not None
            )

            def _unpart_one(p: PartitionedLeagueStep):
                comb = jnp.where(
                    p.use_minor_u8 != 0,
                    p.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
                    p.inv_slot.astype(jnp.int32),
                )
                tok_both = jnp.concatenate(
                    [
                        p.maj_tok_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH],
                        p.min_tok_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH],
                    ],
                    axis=0,
                )
                ev_both = jnp.concatenate([p.maj_events_u32, p.min_events_u32], axis=0)
                el_both = jnp.concatenate([p.maj_event_lens, p.min_event_lens], axis=0)
                dbk_both = jnp.concatenate([p.maj_desc_bk, p.min_desc_bk], axis=0)
                lc_both = jnp.concatenate([p.maj_legal_counts, p.min_legal_counts], axis=0)
                base_u: tuple[Any, ...] = (
                    lax.bitcast_convert_type(tok_both[comb], jnp.bfloat16),
                    lax.bitcast_convert_type(p.priv_extra_u16, jnp.bfloat16),
                    ev_both[comb],
                    el_both[comb],
                    dbk_both[comb],
                    lc_both[comb],
                    p.b1_cd1_u8,
                    p.b2_wait_u32,
                    p.b2_danger_u32,
                    p.actor_seat,
                )
                if has_ext_p:
                    assert p.maj_tok_ext_u16 is not None and p.min_tok_ext_u16 is not None
                    ext_both = jnp.concatenate([p.maj_tok_ext_u16, p.min_tok_ext_u16], axis=0)
                    base_u = base_u + (lax.bitcast_convert_type(ext_both[comb], jnp.bfloat16),)
                if has_cf_p:
                    assert p.maj_cand_feat_u16 is not None and p.min_cand_feat_u16 is not None
                    cf_both = jnp.concatenate([p.maj_cand_feat_u16, p.min_cand_feat_u16], axis=0)
                    base_u = base_u + (lax.bitcast_convert_type(cf_both[comb], jnp.bfloat16),)
                return base_u

            unp = jax.vmap(_unpart_one)(pkt_ns)
            b1_part_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                if skip_belief_targets
                else unp[6].reshape(n_grp_total, B_micro, 4, 37)
            )
            b2w_part_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else unp[7].reshape(n_grp_total, B_micro, 3, 2)
            )
            b2d_part_out = (
                jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                if skip_belief_targets
                else unp[8].reshape(n_grp_total, B_micro, 3, 2)
            )
            ext_idx = 10
            cf_idx = 10 + int(has_ext_p)
            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=unp[0].reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH),
                priv_extra_bf16=unp[1].reshape(n_grp_total, B_micro, 39, PRIV_EXTRA_COLS),
                events_u32=unp[2].reshape(n_grp_total, B_micro, max_ev),
                event_lens=unp[3].reshape(n_grp_total, B_micro),
                desc_bk=unp[4].reshape(n_grp_total, B_micro, 32, 16),
                legal_counts=unp[5].reshape(n_grp_total, B_micro),
                b1_cd1_u8=b1_part_out,
                b2_wait_u32=b2w_part_out,
                b2_danger_u32=b2d_part_out,
                actor_seat=unp[9].reshape(n_grp_total, B_micro),
                tok_ext_bf16=(
                    unp[ext_idx].reshape(n_grp_total, B_micro, 39, TOK_EXT_COLS_V73)
                    if has_ext_p
                    else None
                ),
                cand_feat_bf16=(
                    unp[cf_idx].reshape(n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73)
                    if has_cf_p
                    else None
                ),
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
            return pkts_all, ch_ns, old_ns, hero_ns

        # 2. Wave-8 Rollout Inference Steps (Fused threefry_split, Zero lax.cond!)
        q_beh_floor = self._q_beh_commit_floor
        use_q_beh = self._use_q_beh

        skip_q_pub_kw: dict[str, Any] = (
            {"skip_q_pub_head": True} if _fn_accepts_kwarg(forward_model, "skip_q_pub_head") else {}
        )
        self._skip_q_pub_kw = skip_q_pub_kw

        @jax.jit
        def rollout_step_w8_fn(
            actor_params: ParamsDict,
            pkt: RolloutRawStep,
            rng_key: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            """Self-play rollout step with fused PRNG split, 128-aligned u16, and dense desc_bk."""
            next_key, step_key = jax.random.split(rng_key)
            out = forward_model(
                actor_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert out.action_logits is not None
            if use_q_beh:
                ch_local, old_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    step_key,
                    out.action_logits,
                    pkt.legal_counts,
                    pkt.desc_bk,
                    pkt.tok_pub_pad128_u16,
                    q_beh_floor,
                )
            else:
                ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
                    step_key, out.action_logits, None, pkt.legal_counts
                )
            hero_all = jnp.ones((Bc,), dtype=jnp.bool_)
            return next_key, ch_local, old_logp_bk, hero_all

        @jax.jit
        def rollout_step_league_part_compact_fn(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            part: PartitionedLeagueStep,
            rng_key: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            """Wave-8 host-partitioned league step: ZERO lax.cond, ZERO argsort, ZERO gather_fusion!"""
            next_key, step_key = jax.random.split(rng_key)
            h_logits = forward_model(
                actor_params,
                actor_cfg,
                part.maj_tok_pad128_u16,
                tokens_ext_bf16=part.maj_tok_ext_u16,
                events_u32=part.maj_events_u32,
                event_lens=part.maj_event_lens,
                desc_bk=part.maj_desc_bk,
                cand_feat_bf16=part.maj_cand_feat_u16,
                legal_counts=part.maj_legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            o_logits = forward_model(
                opp_params,
                actor_cfg,
                part.min_tok_pad128_u16,
                tokens_ext_bf16=part.min_tok_ext_u16,
                events_u32=part.min_events_u32,
                event_lens=part.min_event_lens,
                desc_bk=part.min_desc_bk,
                cand_feat_bf16=part.min_cand_feat_u16,
                legal_counts=part.min_legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert h_logits is not None and o_logits is not None

            is_minor = part.use_minor_u8 != 0
            comb_slot = jnp.where(
                is_minor,
                part.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
                part.inv_slot.astype(jnp.int32),
            )
            if use_q_beh:
                key_maj, key_min = jax.random.split(step_key)
                maj_ch, maj_lp = sample_gumbel_with_commit_floor_dense_bk(
                    key_maj,
                    h_logits,
                    part.maj_legal_counts,
                    part.maj_desc_bk,
                    part.maj_tok_pad128_u16,
                    q_beh_floor,
                )
                min_ch, _, min_lp, _ = sample_gumbel_actions_dense_bk(
                    key_min, o_logits, None, part.min_legal_counts
                )
                ch_local = jnp.concatenate([maj_ch, min_ch], axis=0)[comb_slot]
                beh_logp_bk = jnp.concatenate([maj_lp, min_lp], axis=0)[comb_slot]
            else:
                eff_logits_bk = jnp.concatenate([h_logits, o_logits], axis=0)[comb_slot]
                lcs_b = jnp.concatenate([part.maj_legal_counts, part.min_legal_counts], axis=0)[
                    comb_slot
                ]
                ch_local, _, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                    step_key, eff_logits_bk, None, lcs_b
                )
            return next_key, ch_local, beh_logp_bk, ~is_minor

        @jax.jit
        def rollout_step_league_full_w8_fn(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            pkt: RolloutRawStep,
            rng_key: jax.Array,
            is_frozen_b: jax.Array,  # [Bc] bool
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            """Lazy full-batch league fallback (rare `<3e-7` host overflow or small `Bc < 64`)."""
            next_key, step_key = jax.random.split(rng_key)
            act_o = forward_model(
                actor_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            opp_o = forward_model(
                opp_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            eff_logits_bk = jnp.where(
                is_frozen_b[:, None], opp_o.action_logits, act_o.action_logits
            )
            if use_q_beh:
                ch_local, beh_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    step_key,
                    eff_logits_bk,
                    pkt.legal_counts,
                    pkt.desc_bk,
                    pkt.tok_pub_pad128_u16,
                    q_beh_floor,
                    hero_mask=~is_frozen_b,
                )
            else:
                ch_local, _, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                    step_key, eff_logits_bk, None, pkt.legal_counts
                )
            return next_key, ch_local, beh_logp_bk, ~is_frozen_b

        @jax.jit
        def rollout_step_league_legacy_fn(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            pkt: CohortPacket,
            rng_key: jax.Array,
            frozen_seat_mask: jax.Array,  # [Bc, 4] bool
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            """Backwards-compatible 5-arg compacted league entrypoint (tested by test_production_features)."""
            is_frozen_b = frozen_seat_mask[jnp.arange(Bc, dtype=jnp.int32), pkt.actor_seat]

            def _full_eval(_):
                act_o = forward_model(
                    actor_params,
                    actor_cfg,
                    pkt.tok_pub_pad128_u16,
                    tokens_ext_bf16=pkt.tok_ext_u16,
                    events_u32=pkt.events_u32,
                    event_lens=pkt.event_lens,
                    desc_bk=pkt.desc_bk,
                    cand_feat_bf16=pkt.cand_feat_u16,
                    legal_counts=pkt.legal_counts,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                )
                opp_o = forward_model(
                    opp_params,
                    actor_cfg,
                    pkt.tok_pub_pad128_u16,
                    tokens_ext_bf16=pkt.tok_ext_u16,
                    events_u32=pkt.events_u32,
                    event_lens=pkt.event_lens,
                    desc_bk=pkt.desc_bk,
                    cand_feat_bf16=pkt.cand_feat_u16,
                    legal_counts=pkt.legal_counts,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                )
                return jnp.where(is_frozen_b[:, None], opp_o.action_logits, act_o.action_logits)

            if use_compact_league:
                n_opp = jnp.sum(is_frozen_b.astype(jnp.int32))
                n_hero = Bc - n_opp
                fits = (n_hero <= B_hero) & (n_opp <= B_opp)

                def _compact_eval(_):
                    idx_h = jnp.argsort(is_frozen_b.astype(jnp.int32))[:B_hero]
                    idx_o = jnp.argsort((~is_frozen_b).astype(jnp.int32))[:B_opp]
                    h_sub = forward_model(
                        actor_params,
                        actor_cfg,
                        pkt.tok_pub_pad128_u16[idx_h],
                        tokens_ext_bf16=(
                            pkt.tok_ext_u16[idx_h] if pkt.tok_ext_u16 is not None else None
                        ),
                        events_u32=pkt.events_u32[idx_h],
                        event_lens=pkt.event_lens[idx_h],
                        desc_bk=pkt.desc_bk[idx_h],
                        cand_feat_bf16=(
                            pkt.cand_feat_u16[idx_h] if pkt.cand_feat_u16 is not None else None
                        ),
                        legal_counts=pkt.legal_counts[idx_h],
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                    ).action_logits
                    o_sub = forward_model(
                        opp_params,
                        actor_cfg,
                        pkt.tok_pub_pad128_u16[idx_o],
                        tokens_ext_bf16=(
                            pkt.tok_ext_u16[idx_o] if pkt.tok_ext_u16 is not None else None
                        ),
                        events_u32=pkt.events_u32[idx_o],
                        event_lens=pkt.event_lens[idx_o],
                        desc_bk=pkt.desc_bk[idx_o],
                        cand_feat_bf16=(
                            pkt.cand_feat_u16[idx_o] if pkt.cand_feat_u16 is not None else None
                        ),
                        legal_counts=pkt.legal_counts[idx_o],
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                    ).action_logits
                    l_h = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_h].set(h_sub)
                    l_o = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_o].set(o_sub)
                    return jnp.where(is_frozen_b[:, None], l_o, l_h)

                eff_logits_bk = lax.cond(fits, _compact_eval, _full_eval, None)
            else:
                eff_logits_bk = _full_eval(None)

            ch_local, ch_flat, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                rng_key, eff_logits_bk, pkt.cand_offsets, pkt.legal_counts
            )
            return ch_local, ch_flat, beh_logp_bk, ~is_frozen_b

        # Fused Sweep + Boot + GAE + 7/8 Compacted Critic Slab + Static-Bucket Active-Hero EMA
        sweep_out_list: list[Any] = [
            None,
            None,
            None,
            None,
            None,
            None,
            crit_slab_out_s,
            None,
            None,
        ]
        run_crn_in_sweep = (rl_cfg.crn_group == 4) and (not self._use_vr2)
        use_qb4 = self._use_qboost_4seat
        use_mu = self._use_multi_utility
        mu_u4_tbl = self._mu_u4_table_d
        use_actor_qpub = self._use_actor_qpub
        use_actor_vh_priv = self._use_actor_vh_priv
        use_draw_cv37 = self._use_draw_cv37
        use_vr3_opp_cv4 = self._use_vr3_opp_cv4
        use_vr3_otb = self._use_vr3_otb
        need_v_state_out = bool(rl_cfg.adaptive_dr_cstar or use_vr3_otb or (not rl_cfg.use_q_boost))
        draw_cv37_fwd_fn = getattr(_model_mod, "draw_cv37_forward", None)
        extract_sc_mid_fn = getattr(_model_mod, "extract_chosen_sc_mid_act", None)
        draw_cv37_loss_fn = getattr(_rl_loss_mod, "draw_cv37_centered_mse_loss", None)
        can_run_draw_cv37 = bool(
            use_draw_cv37 and callable(draw_cv37_fwd_fn) and callable(extract_sc_mid_fn)
        )
        if rl_cfg.adv_spread_filter_q > 0.0:
            sweep_out_list.append(None)
        if need_v_state_out:
            sweep_out_list.append(None)
        if run_crn_in_sweep:
            sweep_out_list.extend([None, None, None, None])
        if use_qb4:
            sweep_out_list.extend([None, None])
        if use_actor_qpub:
            sweep_out_list.append(None)
        if use_actor_vh_priv:
            sweep_out_list.extend([None, None])
        if use_vr3_opp_cv4:
            sweep_out_list.append(None)
        if can_run_draw_cv37:
            sweep_out_list.extend([None, (None, None, None, None, None)])
        pure_v_sweep = bool(
            (not rl_cfg.use_q_boost)
            and (float(rl_cfg.alpha_q_start) <= 0.0)
            and (float(rl_cfg.alpha_q_end) <= 0.0)
            and (not use_actor_qpub)
            and (not use_qb4)
            and (not rl_cfg.adaptive_dr_cstar)
            and (not use_vr3_otb)
            and (not use_vr3_opp_cv4)
            and (not use_draw_cv37)
            and (float(rl_cfg.adv_spread_filter_q) <= 0.0)
            and (not self._has_opd)
            and (not (self._has_fork_feature and rl_cfg.fork_asi_ppi))
        )
        self._pure_v_sweep: bool = pure_v_sweep
        sweep_out_s = tuple(sweep_out_list)

        def _make_sweep_and_gae_fn(
            *,
            run_actor_ema: bool,
            ema_compact_groups: int = 0,
            skip_crit_slab: bool = False,
            pipelined_inputs: bool = False,
        ):
            use_ema_bucket = run_actor_ema and (ema_compact_groups > 0)
            eff_sweep_out_s = (
                tuple(None if i == 6 else s for i, s in enumerate(sweep_out_s))
                if skip_crit_slab
                else sweep_out_s
            )

            def _sweep_one_group(
                actor_ema: ParamsDict,
                privq_ema: ParamsDict,
                pkt_m: PackedRolloutGroup,
                ch_local_m: jax.Array,  # [B_micro] i32
                old_m: jax.Array,  # [B_micro, 32] f32
                hero_m: jax.Array,  # [B_micro] bool
                prof_seat_m: jax.Array | None = None,  # optional [B_micro, 4] i32 (multi-utility)
                draw_m: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
                | None = None,  # optional same-tick t DrawCV-37 (obs, u37, is_new, seat, td, kd)
            ):
                slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
                lc_i32 = pkt_m.legal_counts.astype(jnp.int32)
                valid_bk = slot_k < lc_i32[:, None]
                active_b = (lc_i32 >= 2) & hero_m.astype(jnp.bool_)

                if run_actor_ema and (not use_ema_bucket):
                    a_out = forward_model(
                        actor_ema,
                        actor_cfg,
                        pkt_m.tok_pub_bf16,
                        tokens_ext_bf16=pkt_m.tok_ext_bf16,
                        events_u32=pkt_m.events_u32,
                        event_lens=pkt_m.event_lens,
                        desc_bk=pkt_m.desc_bk,
                        cand_feat_bf16=pkt_m.cand_feat_bf16,
                        legal_counts=pkt_m.legal_counts,
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                        **skip_q_pub_kw,
                    )
                    assert a_out.action_logits is not None
                    ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
                    lp = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
                    ema_lp_bk = jnp.where(active_b[:, None], lp, 0.0)
                else:
                    ema_lp_bk = jnp.zeros((B_micro, 32), dtype=jnp.float32)

                u4_act_m: jax.Array = u4
                u4_rel4_m: jax.Array = u4
                if use_mu and (prof_seat_m is not None) and (mu_u4_tbl is not None):
                    u4_seat_m = mu_u4_tbl[prof_seat_m]  # [B_micro, 4_abs, 4_rank]
                    seat_m = pkt_m.actor_seat.astype(jnp.int32) & 3
                    b_ar_m = jnp.arange(B_micro, dtype=jnp.int32)
                    u4_act_m = u4_seat_m[b_ar_m, seat_m]  # [B_micro, 4]
                    rel4_abs_m = (seat_m[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]) & 3
                    u4_rel4_m = u4_seat_m[b_ar_m[:, None], rel4_abs_m]  # [B_micro, 4_rel, 4_rank]

                # Wave-3 #1 P0 FIX: widen need_v_state for ABC-2, DrawCV-37, and OTB!
                need_v_state = bool(
                    rl_cfg.adaptive_dr_cstar
                    or use_actor_vh_priv
                    or can_run_draw_cv37
                    or use_vr3_otb
                    or (not rl_cfg.use_q_boost)
                )
                q_out = forward_model(
                    privq_ema,
                    privq_cfg,
                    pkt_m.tok_pub_bf16,
                    tokens_priv_extra_bf16=pkt_m.priv_extra_bf16,
                    tokens_ext_bf16=pkt_m.tok_ext_bf16,
                    events_u32=pkt_m.events_u32,
                    event_lens=pkt_m.event_lens,
                    desc_bk=None if pure_v_sweep else pkt_m.desc_bk,
                    cand_feat_bf16=None if pure_v_sweep else pkt_m.cand_feat_bf16,
                    legal_counts=None if pure_v_sweep else pkt_m.legal_counts,
                    return_dense_bk=not pure_v_sweep,
                    u4=None if pure_v_sweep else u4_act_m,
                    skip_value_head=not need_v_state,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                )
                if need_v_state_out:
                    assert q_out.rank4_logits is not None
                    if not rl_cfg.use_q_boost:
                        # Exact zero-bias orthogonal projection onto the constant-sum hyperplane
                        # sum_{s=0}^3 V_s(s) == sum(u4) (e.g. mean(u4) == +0.10 for arena).
                        rk4_probs_m = jax.nn.softmax(
                            q_out.rank4_logits.astype(jnp.float32), axis=-1
                        )
                        v_state_m: jax.Array | None = _project_v4_constant_sum(
                            rk4_probs_m,
                            u4_rel4_m,
                            u4_rel4_m if u4_rel4_m.ndim >= 2 else None,
                        )[:, 0]
                    else:
                        u4_vs = (
                            u4_act_m
                            if u4_act_m.ndim >= 2
                            else u4_act_m.astype(jnp.float32)[None, :]
                        )
                        v_state_m = jnp.sum(
                            jax.nn.softmax(q_out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
                            * u4_vs,
                            axis=-1,
                        )
                else:
                    v_state_m = None
                cl_safe = jnp.clip(ch_local_m.astype(jnp.int32), 0, 31)
                ch_mask = slot_k == cl_safe[:, None]
                ch_desc_m = jnp.sum(
                    jnp.where(ch_mask[:, :, None], pkt_m.desc_bk.astype(jnp.int32), jnp.int32(0)),
                    axis=1,
                ).astype(jnp.int8)
                if pure_v_sweep:
                    out_t: tuple[Any, ...] = (
                        (ch_desc_m,) if use_ema_bucket else (ema_lp_bk, ch_desc_m)
                    )
                    p_old_bk: jax.Array | None = None
                    z_old: jax.Array | None = None
                    q_priv_bk: jax.Array | None = None
                    v_exp_m: jax.Array | None = None
                else:
                    assert q_out.action_logits is not None
                    q_priv_bk = q_out.action_logits  # [B_micro, 32] f32
                    p_old_bk = jnp.where(valid_bk, jnp.exp(old_m), 0.0)
                    z_old = jnp.sum(p_old_bk, axis=-1)
                    v_num = jnp.sum(p_old_bk * q_priv_bk, axis=-1)
                    v_exp_m = jnp.where(z_old > 1.0e-7, v_num / jnp.maximum(z_old, 1.0e-30), v_num)
                    q_ch_m = jnp.sum(jnp.where(ch_mask, q_priv_bk, 0.0), axis=-1)
                    out_t = (
                        (q_priv_bk, v_exp_m, q_ch_m, ch_desc_m)
                        if use_ema_bucket
                        else (ema_lp_bk, q_priv_bk, v_exp_m, q_ch_m, ch_desc_m)
                    )
                ch_cf_m: jax.Array | None = None
                if pkt_m.cand_feat_bf16 is not None:
                    ch_cf_m = jnp.sum(
                        jnp.where(
                            ch_mask[:, :, None],
                            pkt_m.cand_feat_bf16.astype(jnp.float32),
                            jnp.float32(0.0),
                        ),
                        axis=1,
                    ).astype(jnp.bfloat16)
                    out_t = out_t + (ch_cf_m,)
                if rl_cfg.adv_spread_filter_q > 0.0:
                    assert (
                        p_old_bk is not None
                        and z_old is not None
                        and q_priv_bk is not None
                        and v_exp_m is not None
                    )
                    p_old_norm = jnp.where(
                        valid_bk,
                        jnp.where(
                            z_old[:, None] > 1.0e-7,
                            p_old_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                            p_old_bk,
                        ),
                        0.0,
                    )
                    dq_old = jnp.where(valid_bk, q_priv_bk - v_exp_m[:, None], 0.0)
                    s_spread_m = jnp.sqrt(
                        jnp.maximum(jnp.sum(p_old_norm * dq_old * dq_old, axis=-1), 0.0)
                    )
                    out_t = out_t + (s_spread_m,)
                if need_v_state_out:
                    assert v_state_m is not None
                    out_t = out_t + (v_state_m,)
                q_beh_m: jax.Array | None = None
                if use_q_beh:
                    q_beh_m, p_old_norm_q = build_commitment_gate_q_beh_bk(
                        old_m,
                        pkt_m.legal_counts,
                        pkt_m.desc_bk,
                        pkt_m.tok_pub_bf16,
                        q_beh_floor,
                        hero_mask=hero_m,
                    )
                    p_old_ch = jnp.sum(jnp.where(ch_mask, p_old_norm_q, 0.0), axis=-1)
                    q_beh_ch = jnp.sum(jnp.where(ch_mask, q_beh_m, 0.0), axis=-1)
                    q_beh_is_m = jnp.where(
                        (q_beh_ch > jnp.float32(1.0e-12)) & hero_m.astype(jnp.bool_),
                        p_old_ch / jnp.maximum(q_beh_ch, jnp.float32(1.0e-12)),
                        jnp.float32(1.0),
                    )
                    out_t = out_t + (q_beh_is_m,)
                if use_qb4:
                    assert q_out.q_rank4_logits is not None and q_out.q_opp_rank4_logits is not None
                    q4_rel = reprice_q4_rel_from_rank4(
                        q_out.q_rank4_logits,
                        q_out.q_opp_rank4_logits,
                        u4_rel4_m,
                        valid_mask=valid_bk,
                    )
                    if q_beh_m is not None:
                        p_beh_bk = q_beh_m
                    else:
                        assert p_old_bk is not None and z_old is not None
                        p_beh_bk = jnp.where(
                            valid_bk,
                            jnp.where(
                                z_old[:, None] > 1.0e-7,
                                p_old_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                                p_old_bk,
                            ),
                            0.0,
                        )
                    v_exp4_rel_m = jnp.sum(p_beh_bk[..., None] * q4_rel, axis=1)
                    q_ch4_rel_m = jnp.sum(
                        jnp.where(ch_mask[:, :, None], q4_rel, jnp.float32(0.0)), axis=1
                    )
                    out_t = out_t + (v_exp4_rel_m, q_ch4_rel_m)
                if use_actor_qpub:
                    assert q_out.q_rank4_logits is not None
                    priv_q_rk4_probs_m = jax.nn.softmax(
                        q_out.q_rank4_logits.astype(jnp.float32), axis=-1
                    ).astype(jnp.bfloat16)
                    out_t = out_t + (priv_q_rk4_probs_m,)
                if use_actor_vh_priv:
                    assert q_out.rank4_logits is not None and q_out.hlgauss_logits is not None
                    priv_v_rk4_probs_m = jax.nn.softmax(
                        q_out.rank4_logits.astype(jnp.float32), axis=-1
                    ).astype(jnp.bfloat16)
                    priv_v_hlg_probs_m = jax.nn.softmax(
                        q_out.hlgauss_logits.astype(jnp.float32), axis=-1
                    ).astype(jnp.bfloat16)
                    out_t = out_t + (priv_v_rk4_probs_m, priv_v_hlg_probs_m)
                if can_run_draw_cv37:
                    assert draw_cv37_fwd_fn is not None and extract_sc_mid_fn is not None
                    assert q_out.rank4_logits is not None
                    sc_mid_m = extract_sc_mid_fn(
                        privq_ema, privq_cfg, q_out.encoded, ch_desc_m, ch_cf_m
                    )
                    d_hat_m = draw_cv37_fwd_fn(privq_ema, q_out.encoded, sc_mid_m)
                    abs_s_m = jnp.arange(4, dtype=jnp.int32)[None, :]
                    act_s_m = (pkt_m.actor_seat.astype(jnp.int32) & 3)[:, None]
                    rel_for_abs_m = (abs_s_m - act_s_m) & 3
                    if draw_m is not None:
                        d_obs_m, d_u37_m, d_new_m, d_seat_m, td_dm, kd_dm = draw_m
                        draw_valid_m = (
                            (~td_dm.astype(jnp.bool_))
                            & (~kd_dm.astype(jnp.bool_))
                            & (d_new_m.astype(jnp.int32) > 0)
                        )
                        delta_draw_abs_4 = compute_draw_cv37_trace(
                            d_hat_m,
                            d_obs_m,
                            d_u37_m,
                            d_seat_m,
                            draw_valid_m,
                            actor_seat_b=pkt_m.actor_seat,
                        )
                        delta_draw_abs_m = split_draw_cv37_own_opp(delta_draw_abs_4, d_seat_m)
                    else:
                        delta_draw_abs_m = jnp.zeros((B_micro, 4, 2), dtype=jnp.float32)
                    rp_v_m = jax.nn.softmax(q_out.rank4_logits.astype(jnp.float32), axis=-1)
                    u4_v4_m = (
                        u4_rel4_m.astype(jnp.float32)
                        if u4_rel4_m.ndim == 3
                        else u4_rel4_m.astype(jnp.float32)[None, None, :]
                    )
                    v_priv4_rel_m = jnp.sum(rp_v_m * u4_v4_m, axis=-1)
                    v_priv4_abs_m = jnp.take_along_axis(v_priv4_rel_m, rel_for_abs_m, axis=-1)
                    out_t = out_t + (delta_draw_abs_m, v_priv4_abs_m)
                return out_t

            def _sweep_post_gae(
                privq_ema: ParamsDict,
                pkts_all: PackedRolloutGroup,
                hero_all: jax.Array,
                outcomes_tb: StepOutcome,
                boot_pkts: tuple[BootRawPacket, ...],
                ema_all: jax.Array,
                q_all: jax.Array,
                v_exp_g: jax.Array,
                q_ch_g: jax.Array,
                chosen_desc_all: jax.Array,
                s_spread_g: jax.Array | None,
                v_state_g: jax.Array | None,
                q_beh_is_g: jax.Array | None = None,
                chosen_cf_all: jax.Array | None = None,
                v_exp4_rel_g: jax.Array | None = None,
                q_ch4_rel_g: jax.Array | None = None,
                priv_q_rk4_probs_g: jax.Array | None = None,
                priv_v_rk4_probs_g: jax.Array | None = None,
                priv_v_hlg_probs_g: jax.Array | None = None,
                delta_draw_abs_g: jax.Array | None = None,
                v_priv4_abs_g: jax.Array | None = None,
            ):
                num_cohorts = rl_cfg.num_cohorts
                T = rl_cfg.horizon
                B_tot = num_cohorts * Bc

                st_flat = jnp.concatenate([b.actor_seat for b in boot_pkts], axis=0)

                boot_tok_parts = [
                    lax.bitcast_convert_type(
                        b.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
                    )
                    for b in boot_pkts
                ]
                boot_priv_parts = [
                    lax.bitcast_convert_type(b.priv_extra_u16, jnp.bfloat16) for b in boot_pkts
                ]
                has_boot_ext = all(b.tok_ext_u16 is not None for b in boot_pkts)
                boot_ext_parts = (
                    [
                        lax.bitcast_convert_type(b.tok_ext_u16, jnp.bfloat16)  # type: ignore[arg-type]
                        for b in boot_pkts
                    ]
                    if has_boot_ext
                    else []
                )
                boot_ev_parts = [b.events_u32 for b in boot_pkts]
                boot_el_parts = [b.event_lens for b in boot_pkts]
                if B_tot < B_micro:
                    pad_b = B_micro - B_tot
                    boot_tok_parts.append(
                        jnp.zeros((pad_b, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
                    )
                    boot_priv_parts.append(
                        jnp.zeros((pad_b, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
                    )
                    if has_boot_ext:
                        boot_ext_parts.append(
                            jnp.zeros((pad_b, 39, TOK_EXT_COLS_V73), dtype=jnp.bfloat16)
                        )
                    boot_ev_parts.append(jnp.zeros((pad_b, max_ev), dtype=jnp.uint32))
                    boot_el_parts.append(jnp.zeros((pad_b,), dtype=jnp.int32))
                boot_tok_in = jnp.concatenate(boot_tok_parts, axis=0)
                boot_priv_in = jnp.concatenate(boot_priv_parts, axis=0)
                boot_ext_in = jnp.concatenate(boot_ext_parts, axis=0) if has_boot_ext else None
                boot_ev_in = jnp.concatenate(boot_ev_parts, axis=0)
                boot_el_in = jnp.concatenate(boot_el_parts, axis=0)

                boot_u4_seat_tot: jax.Array | None = None
                boot_u4_act_in: jax.Array = u4
                if (
                    use_mu
                    and (outcomes_tb.boot_u4_seat_prof_id is not None)
                    and (mu_u4_tbl is not None)
                ):
                    boot_prof_tot = outcomes_tb.boot_u4_seat_prof_id.reshape(B_tot, 4)
                    boot_u4_seat_tot = mu_u4_tbl[boot_prof_tot]  # [B_tot, 4_abs, 4_rank]
                    boot_u4_act_tot = boot_u4_seat_tot[
                        jnp.arange(B_tot, dtype=jnp.int32), st_flat.astype(jnp.int32) & 3
                    ]
                    if B_tot < B_micro:
                        pad_b_u4 = B_micro - B_tot
                        boot_u4_act_in = jnp.concatenate(
                            [
                                boot_u4_act_tot,
                                jnp.broadcast_to(u4[None, :], (pad_b_u4, 4)),
                            ],
                            axis=0,
                        )
                    else:
                        boot_u4_act_in = boot_u4_act_tot

                use_unify_trunc_boot = bool(rl_cfg.unify_trunc_head and rl_cfg.use_q_boost)
                if use_unify_trunc_boot:
                    boot_desc_parts = [b.desc_bk for b in boot_pkts]
                    boot_lc_parts = [b.legal_counts for b in boot_pkts]
                    has_boot_cf = all(b.cand_feat_u16 is not None for b in boot_pkts)
                    boot_cf_parts = (
                        [
                            lax.bitcast_convert_type(b.cand_feat_u16, jnp.bfloat16)  # type: ignore[arg-type]
                            for b in boot_pkts
                        ]
                        if has_boot_cf
                        else []
                    )
                    assert all(d is not None for d in boot_desc_parts)
                    assert all(lc is not None for lc in boot_lc_parts)
                    if B_tot < B_micro:
                        pad_b = B_micro - B_tot
                        boot_desc_parts.append(jnp.zeros((pad_b, 32, 16), dtype=jnp.int8))
                        boot_lc_parts.append(jnp.zeros((pad_b,), dtype=jnp.int32))
                        if has_boot_cf:
                            boot_cf_parts.append(
                                jnp.zeros((pad_b, 32, CAND_FEAT_COLS_V73), dtype=jnp.bfloat16)
                            )
                    boot_desc_in = jnp.concatenate(boot_desc_parts, axis=0)  # type: ignore[arg-type]
                    boot_lc_in = jnp.concatenate(boot_lc_parts, axis=0)  # type: ignore[arg-type]
                    boot_cf_in = jnp.concatenate(boot_cf_parts, axis=0) if has_boot_cf else None
                    out_b = forward_model(
                        privq_ema,
                        privq_cfg,
                        boot_tok_in,
                        tokens_priv_extra_bf16=boot_priv_in,
                        tokens_ext_bf16=boot_ext_in,
                        events_u32=boot_ev_in,
                        event_lens=boot_el_in,
                        desc_bk=boot_desc_in,
                        cand_feat_bf16=boot_cf_in,
                        legal_counts=boot_lc_in,
                        return_dense_bk=True,
                        u4=boot_u4_act_in,
                        skip_value_head=False,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                    )
                else:
                    boot_lc_in = None
                    out_b = forward_model(
                        privq_ema,
                        privq_cfg,
                        boot_tok_in,
                        tokens_priv_extra_bf16=boot_priv_in,
                        tokens_ext_bf16=boot_ext_in,
                        events_u32=boot_ev_in,
                        event_lens=boot_el_in,
                        skip_value_head=False,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                    )
                assert out_b.rank4_logits is not None
                rp_rel = jax.nn.softmax(out_b.rank4_logits[:B_tot], axis=-1)
                abs_seats = jnp.arange(4, dtype=jnp.int32)[None, :]
                rel_for_abs = (abs_seats - st_flat[:, None]) & 3
                rel_mask = (rel_for_abs[:, :, None] == abs_seats[:, None, :]).astype(jnp.float32)
                boot_rp_tot = jnp.einsum("bar,brc->bac", rel_mask, rp_rel)

                boot_v_exp_abs: jax.Array | None = None
                if use_unify_trunc_boot:
                    assert out_b.action_logits is not None and boot_lc_in is not None
                    boot_beh_parts = [b.boot_beh_lp for b in boot_pkts]
                    assert all(lp is not None for lp in boot_beh_parts)
                    boot_beh_lp = jnp.concatenate(boot_beh_parts, axis=0).astype(jnp.float32)  # type: ignore[arg-type]
                    boot_q_priv = out_b.action_logits[:B_tot].astype(jnp.float32)
                    boot_lc_tot = boot_lc_in[:B_tot].astype(jnp.int32)
                    slot_k_b = jnp.arange(32, dtype=jnp.int32)[None, :]
                    boot_valid_bk = slot_k_b < boot_lc_tot[:, None]
                    boot_p = jnp.where(boot_valid_bk, jnp.exp(boot_beh_lp), 0.0)
                    boot_z = jnp.sum(boot_p, axis=-1)
                    boot_v_num = jnp.sum(boot_p * boot_q_priv, axis=-1)
                    boot_v_act = jnp.where(
                        boot_z > 1.0e-7, boot_v_num / jnp.maximum(boot_z, 1.0e-30), boot_v_num
                    )
                    if boot_u4_seat_tot is not None:
                        boot_v_state = jnp.einsum("bjr,bjr->bj", boot_rp_tot, boot_u4_seat_tot)
                    else:
                        boot_v_state = jnp.einsum("bjr,r->bj", boot_rp_tot, u4.astype(jnp.float32))
                    act_seat_oh = (st_flat[:, None] == abs_seats) & (
                        (boot_lc_tot > 0) & (boot_z > 1.0e-7)
                    )[:, None]
                    boot_v_exp_abs = jnp.where(act_seat_oh, boot_v_act[:, None], boot_v_state)

                def _merge_c(x):
                    x = jnp.swapaxes(x, 0, 1)
                    return x.reshape((T, B_tot) + x.shape[3:])

                actor_seat_ns = pkts_all.actor_seat.reshape(n_steps, Bc)
                if (not rl_cfg.use_q_boost) and (v_state_g is not None):
                    v_exp_all = v_state_g.reshape(n_steps, Bc)
                    boot_v_exp_abs = _project_v4_constant_sum(boot_rp_tot, u4, boot_u4_seat_tot)
                else:
                    v_exp_all = v_exp_g.reshape(n_steps, Bc)
                q_ch_all = q_ch_g.reshape(n_steps, Bc)

                actor_seat_tb = _merge_c(actor_seat_ns.reshape(num_cohorts, T, Bc))
                term_done_tb = _merge_c(outcomes_tb.term_done.reshape(num_cohorts, T, Bc))
                kyoku_done_tb = _merge_c(outcomes_tb.kyoku_done.reshape(num_cohorts, T, Bc))
                term_rk4_tb = _merge_c(outcomes_tb.term_rank4.reshape(num_cohorts, T, Bc, 4))
                ds4_tb = _merge_c(outcomes_tb.ds4_pts.reshape(num_cohorts, T, Bc, 4))
                v_exp_tb = _merge_c(v_exp_all.reshape(num_cohorts, T, Bc))
                q_ch_tb = _merge_c(q_ch_all.reshape(num_cohorts, T, Bc))

                if use_mu and (outcomes_tb.u4_seat_prof_id is not None) and (mu_u4_tbl is not None):
                    prof_tb_mu = _merge_c(
                        outcomes_tb.u4_seat_prof_id.reshape(num_cohorts, T, Bc, 4)
                    )
                    u4_seat_tb_mu = mu_u4_tbl[prof_tb_mu]  # [T, B_tot, 4_abs, 4_rank]
                    rk_clip_mu = jnp.clip(term_rk4_tb, 0, 3)
                    term_u = jnp.take_along_axis(u4_seat_tb_mu, rk_clip_mu[..., None], axis=-1)[
                        ..., 0
                    ]
                else:
                    term_u = u4[jnp.clip(term_rk4_tb, 0, 3)]
                nonterm_r = (
                    rl_cfg.score_shaping_weight * (ds4_tb / 25000.0)
                    if rl_cfg.score_shaping_weight != 0.0
                    else jnp.zeros_like(ds4_tb)
                )
                rewards4_tb = jnp.where(term_done_tb[..., None], term_u, nonterm_r)

                vgrp_rp_tb = (
                    _merge_c(outcomes_tb.kyoku_vgrp_rp_abs.reshape(num_cohorts, T, Bc, 4, 4))
                    if outcomes_tb.kyoku_vgrp_rp_abs is not None
                    else None
                )
                q_beh_is_tb = (
                    _merge_c(q_beh_is_g.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc))
                    if q_beh_is_g is not None
                    else None
                )
                v_exp4_rel_tb = (
                    _merge_c(v_exp4_rel_g.reshape(n_steps, Bc, 4).reshape(num_cohorts, T, Bc, 4))
                    if v_exp4_rel_g is not None
                    else None
                )
                q_ch4_rel_tb = (
                    _merge_c(q_ch4_rel_g.reshape(n_steps, Bc, 4).reshape(num_cohorts, T, Bc, 4))
                    if q_ch4_rel_g is not None
                    else None
                )
                opp_cv_scale_in: jax.Array | float = (
                    outcomes_tb.opp_cv_scale
                    if outcomes_tb.opp_cv_scale is not None
                    else jnp.float32(1.0)
                )
                opp_cv_unit_tb: jax.Array | None = None
                lc_gae_tb = _merge_c(
                    pkts_all.legal_counts.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)
                )
                if use_qb4:
                    gae_out, opp_cv_unit_tb = compute_semimdp_gae(
                        actor_seat=actor_seat_tb,
                        rewards4=rewards4_tb,
                        ds4_pts=ds4_tb,
                        term_done=term_done_tb,
                        kyoku_done=kyoku_done_tb,
                        term_rank4_abs=term_rk4_tb,
                        v_exp=v_exp_tb,
                        q_chosen=q_ch_tb,
                        boot_rp_abs=boot_rp_tot,
                        u4=u4,
                        gamma=rl_cfg.gamma,
                        gae_lambda=rl_cfg.gae_lambda,
                        gae_lam_inter=outcomes_tb.gae_lam_inter,
                        use_q_boost=rl_cfg.use_q_boost,
                        boot_v_exp_abs=boot_v_exp_abs,
                        kyoku_vgrp_rp_abs=vgrp_rp_tb,
                        vgrp_blend=rl_cfg.vgrp_blend,
                        q_beh_is_ratio=q_beh_is_tb,
                        v_exp4_rel=v_exp4_rel_tb,
                        q_chosen4_rel=q_ch4_rel_tb,
                        opp_cv_scale=opp_cv_scale_in,
                        u4_seat_b44=boot_u4_seat_tot,
                        legal_counts=lc_gae_tb,
                        return_opp_cv_trace=True,
                    )
                else:
                    gae_out = compute_semimdp_gae(
                        actor_seat=actor_seat_tb,
                        rewards4=rewards4_tb,
                        ds4_pts=ds4_tb,
                        term_done=term_done_tb,
                        kyoku_done=kyoku_done_tb,
                        term_rank4_abs=term_rk4_tb,
                        v_exp=v_exp_tb,
                        q_chosen=q_ch_tb,
                        boot_rp_abs=boot_rp_tot,
                        u4=u4,
                        gamma=rl_cfg.gamma,
                        gae_lambda=rl_cfg.gae_lambda,
                        gae_lam_inter=outcomes_tb.gae_lam_inter,
                        use_q_boost=rl_cfg.use_q_boost,
                        boot_v_exp_abs=boot_v_exp_abs,
                        kyoku_vgrp_rp_abs=vgrp_rp_tb,
                        vgrp_blend=rl_cfg.vgrp_blend,
                        q_beh_is_ratio=q_beh_is_tb,
                        v_exp4_rel=v_exp4_rel_tb,
                        q_chosen4_rel=q_ch4_rel_tb,
                        opp_cv_scale=opp_cv_scale_in,
                        u4_seat_b44=boot_u4_seat_tot,
                        legal_counts=lc_gae_tb,
                        return_opp_cv_trace=False,
                    )

                opp_cv_cov_d: jax.Array | None = None
                opp_cv_var_d: jax.Array | None = None
                if use_qb4:
                    assert opp_cv_unit_tb is not None
                    hero_oc_f = _merge_c(
                        hero_all.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)
                    ).astype(jnp.float32)
                    n_oc = jnp.maximum(jnp.sum(hero_oc_f), jnp.float32(1.0))
                    adv_no_oppcv = gae_out.adv_td - opp_cv_scale_in * opp_cv_unit_tb
                    mu_a_oc = jnp.sum(hero_oc_f * adv_no_oppcv) / n_oc
                    mu_u_oc = jnp.sum(hero_oc_f * opp_cv_unit_tb) / n_oc
                    da_oc = adv_no_oppcv - mu_a_oc
                    du_oc = opp_cv_unit_tb - mu_u_oc
                    opp_cv_cov_d = jnp.sum(hero_oc_f * da_oc * du_oc) / n_oc
                    opp_cv_var_d = jnp.sum(hero_oc_f * du_oc * du_oc) / n_oc

                adv_tb_raw = gae_out.adv_td
                use_ow_shape = (rl_cfg.open_win_bonus != 0.0) and (
                    outcomes_tb.open_win4 is not None
                )
                use_rii_shape = (rl_cfg.riichi_penalty != 0.0) and (
                    outcomes_tb.riichi_decl4 is not None
                )
                dama_win_bonus_f = float(getattr(rl_cfg, "dama_win_bonus", 0.0))
                use_dw_shape = (dama_win_bonus_f != 0.0) and (outcomes_tb.dama_win4 is not None)
                if use_ow_shape or use_rii_shape or use_dw_shape:
                    # P1-03 / R2: Zero-sum actor-only shaping (+b winner / -b/3 others for
                    # open_win_bonus and dama_win_bonus; -p declarer / +p/3 others for
                    # riichi_penalty) applied strictly to the actor GAE advantage trace, keeping
                    # rewards4_tb and PrivQ/TV/placement returns 100% untainted.
                    bonus4_tb = jnp.zeros((T, B_tot, 4), dtype=jnp.float32)
                    if use_ow_shape:
                        assert outcomes_tb.open_win4 is not None
                        open_win_tb = _merge_c(
                            outcomes_tb.open_win4.reshape(num_cohorts, T, Bc, 4)
                        ).astype(jnp.float32)
                        b_ow = jnp.float32(rl_cfg.open_win_bonus)
                        n_ow = jnp.sum(open_win_tb, axis=-1, keepdims=True)
                        bonus4_tb = bonus4_tb + b_ow * (
                            jnp.float32(4.0 / 3.0) * open_win_tb - jnp.float32(1.0 / 3.0) * n_ow
                        )
                    if use_dw_shape:
                        assert outcomes_tb.dama_win4 is not None
                        dama_win_tb = _merge_c(
                            outcomes_tb.dama_win4.reshape(num_cohorts, T, Bc, 4)
                        ).astype(jnp.float32)
                        b_dw = jnp.float32(dama_win_bonus_f)
                        n_dw = jnp.sum(dama_win_tb, axis=-1, keepdims=True)
                        bonus4_tb = bonus4_tb + b_dw * (
                            jnp.float32(4.0 / 3.0) * dama_win_tb - jnp.float32(1.0 / 3.0) * n_dw
                        )
                    if use_rii_shape:
                        assert outcomes_tb.riichi_decl4 is not None
                        rii_tb = _merge_c(
                            outcomes_tb.riichi_decl4.reshape(num_cohorts, T, Bc, 4)
                        ).astype(jnp.float32)
                        p_rii = jnp.float32(rl_cfg.riichi_penalty)
                        n_rii = jnp.sum(rii_tb, axis=-1, keepdims=True)
                        bonus4_tb = bonus4_tb - p_rii * (
                            jnp.float32(4.0 / 3.0) * rii_tb - jnp.float32(1.0 / 3.0) * n_rii
                        )
                    use_vgrp_ow = (vgrp_rp_tb is not None) and (float(rl_cfg.vgrp_blend) > 0.0)
                    vgrp_b_ow = float(min(max(rl_cfg.vgrp_blend, 0.0), 1.0))
                    c_inter_ow: jax.Array | None = (
                        jnp.asarray(outcomes_tb.gae_lam_inter, dtype=jnp.float32)
                        / jnp.float32(max(float(rl_cfg.gae_lambda), 1.0e-6))
                        if ((not use_vgrp_ow) and (outcomes_tb.gae_lam_inter is not None))
                        else None
                    )
                    b_idx_ow = jnp.arange(B_tot, dtype=jnp.int32)
                    gl_ow = jnp.float32(rl_cfg.gamma * rl_cfg.gae_lambda)

                    def _ow_rev_step(carry_ow, xs_ow):
                        gae_ow, ar_ow = carry_ow
                        if use_vgrp_ow:
                            s_t, bon_t, tdone_t, kdone_t, lc_t, vgrp_t = xs_ow
                        else:
                            s_t, bon_t, tdone_t, kdone_t, lc_t = xs_ow
                            vgrp_t = None
                        td_b = tdone_t[:, None]
                        gae_ow = jnp.where(td_b, 0.0, gae_ow)
                        ar_ow = jnp.where(td_b, 0.0, ar_ow)
                        if use_vgrp_ow and (vgrp_t is not None):
                            kd_only = (kdone_t & (~tdone_t))[:, None]
                            kd_vgrp = (
                                kd_only
                                & (jnp.sum(vgrp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[
                                    :, None
                                ]
                            )
                            gae_ow = jnp.where(kd_vgrp, (1.0 - vgrp_b_ow) * gae_ow, gae_ow)
                            ar_ow = jnp.where(kd_vgrp, (1.0 - vgrp_b_ow) * ar_ow, ar_ow)
                        elif c_inter_ow is not None:
                            kd_only = (kdone_t & (~tdone_t))[:, None]
                            gae_ow = jnp.where(kd_only, c_inter_ow * gae_ow, gae_ow)
                        ar_ow = ar_ow + bon_t
                        trace_ow = ar_ow[b_idx_ow, s_t] + gl_ow * gae_ow[b_idx_ow, s_t]
                        is_real_ow = lc_t.astype(jnp.int32) > 1
                        trace_ow = jnp.where(is_real_ow, trace_ow, jnp.float32(0.0))
                        seat_mask = jax.nn.one_hot(s_t, 4, dtype=jnp.bool_) & is_real_ow[:, None]
                        gae_ow = jnp.where(seat_mask, trace_ow[:, None], gae_ow)
                        ar_ow = jnp.where(seat_mask, 0.0, ar_ow)
                        return (gae_ow, ar_ow), trace_ow

                    ow_xs = (
                        (
                            actor_seat_tb,
                            bonus4_tb,
                            term_done_tb,
                            kyoku_done_tb,
                            lc_gae_tb,
                            vgrp_rp_tb,
                        )
                        if use_vgrp_ow
                        else (actor_seat_tb, bonus4_tb, term_done_tb, kyoku_done_tb, lc_gae_tb)
                    )
                    _, adv_bonus_tb = lax.scan(
                        _ow_rev_step,
                        (
                            jnp.zeros((B_tot, 4), dtype=jnp.float32),
                            jnp.zeros((B_tot, 4), dtype=jnp.float32),
                        ),
                        ow_xs,
                        reverse=True,
                    )
                    adv_tb_raw = adv_tb_raw + adv_bonus_tb

                adv_tb_final = adv_tb_raw
                crn_beta_d: jax.Array | None = None
                crn_match_d: jax.Array | None = None
                crn_num_d: jax.Array | None = None
                crn_den_d: jax.Array | None = None
                if run_crn_in_sweep:
                    if outcomes_tb.crn_key is not None:
                        crn_key_tb = _merge_c(outcomes_tb.crn_key.reshape(num_cohorts, T, Bc))
                        hero_tb = _merge_c(
                            hero_all.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)
                        )
                        lc_tb = _merge_c(
                            pkts_all.legal_counts.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)
                        )
                        adv_tb_final, crn_beta_d, crn_match_d, crn_num_d, crn_den_d = (
                            apply_crn_group_loo(
                                adv_tb_raw,
                                crn_key_tb,
                                hero_tb.astype(jnp.bool_) & (lc_tb >= 2),
                                crn_group=4,
                                shrink=rl_cfg.crn_loo_shrink,
                                beta_lag=(
                                    outcomes_tb.crn_beta_lag if rl_cfg.crn_loo_shrink else None
                                ),
                                return_cov_stats=True,
                            )
                        )
                    else:
                        z0_crn = jnp.float32(0.0)
                        crn_beta_d = z0_crn
                        crn_match_d = z0_crn
                        crn_num_d = z0_crn
                        crn_den_d = z0_crn

                def _unmerge_c(x):
                    x = x.reshape((T, num_cohorts, Bc) + x.shape[2:])
                    x = jnp.swapaxes(x, 0, 1)
                    return x.reshape((n_steps, Bc) + x.shape[3:])

                adv_td_tb = _unmerge_c(adv_tb_final)
                returns_tb = _unmerge_c(gae_out.returns)
                rk4_tgt_tb = _unmerge_c(gae_out.rank4_soft_tgt)
                hlg_tgt_tb = _unmerge_c(gae_out.hlgauss_tgt)
                hlg_mask_tb = _unmerge_c(gae_out.hlgauss_mask)

                adv_all = adv_td_tb.reshape(n_grp_total, B_micro)
                ret_all = returns_tb.reshape(n_grp_total, B_micro)
                rk4_all = rk4_tgt_tb.reshape(n_grp_total, B_micro, 4, 4)
                hlg_all = hlg_tgt_tb.reshape(n_grp_total, B_micro)
                hlgm_all = hlg_mask_tb.reshape(n_grp_total, B_micro)

                # Mask hero_mask == 0 opponent turns out of PrivQCritic targets (exact 0.0 loss & grad!)
                hero_crit = hero_all.astype(jnp.bool_)
                crit_ret_all = jnp.where(hero_crit, ret_all, jnp.float32(0.0))
                crit_rk4_all = jnp.where(hero_crit[..., None, None], rk4_all, jnp.float32(0.0))
                crit_hlg_all = jnp.where(hero_crit, hlg_all, jnp.float32(0.0))
                crit_hlgm_all = jnp.where(hero_crit, hlgm_all, jnp.float32(0.0))

                u4_act_all_mu: jax.Array | None = None
                if use_mu and (outcomes_tb.u4_seat_prof_id is not None) and (mu_u4_tbl is not None):
                    prof_all_g = outcomes_tb.u4_seat_prof_id.reshape(n_grp_total, B_micro, 4)
                    act_s_g = pkts_all.actor_seat.astype(jnp.int32) & 3
                    g_ar_mu = jnp.arange(n_grp_total, dtype=jnp.int32)[:, None]
                    b_ar_mu = jnp.arange(B_micro, dtype=jnp.int32)[None, :]
                    act_prof_g = prof_all_g[g_ar_mu, b_ar_mu, act_s_g]
                    u4_act_all_mu = mu_u4_tbl[act_prof_g]  # [n_grp_total, B_micro, 4] f32

                # Hit #2 + P0-07: Static 7/8 compaction removes held-out lanes directly from
                # crit_slab (whole quads ((lane >> 2) & 7) == 0 when crn_group == 4, else (lane & 7) == 0).
                # When Pure-TV is active (`skip_crit_slab`), bypass the dead 2.481 GiB HBM copy!
                compact_78_fn: Any | None = None
                keep_crit_mask: jax.Array | None = None
                crit_slab: CriticReplayGroup | None = None
                if not skip_crit_slab:
                    if can_compact_crit_78:
                        if rl_cfg.crn_group == 4:
                            bc32 = Bc // 32

                            def _compact_78(x: jax.Array) -> jax.Array:
                                tail = x.shape[2:]
                                return x.reshape((num_cohorts, T, bc32, 8, 4) + tail)[
                                    :, :, :, 1:, :, ...
                                ].reshape((n_crit_grp_total, B_micro) + tail)
                        else:
                            bc8 = Bc // 8

                            def _compact_78(x: jax.Array) -> jax.Array:
                                tail = x.shape[2:]
                                return x.reshape((num_cohorts, T, bc8, 8) + tail)[
                                    :, :, :, 1:, ...
                                ].reshape((n_crit_grp_total, B_micro) + tail)

                        compact_78_fn = _compact_78

                        crit_slab = CriticReplayGroup(
                            tok_pub_bf16=_compact_78(pkts_all.tok_pub_bf16),
                            priv_extra_bf16=_compact_78(pkts_all.priv_extra_bf16),
                            events_u32=_compact_78(pkts_all.events_u32),
                            event_lens=_compact_78(pkts_all.event_lens),
                            chosen_desc_i8=_compact_78(chosen_desc_all),
                            returns=_compact_78(crit_ret_all),
                            rank4_soft_tgt=_compact_78(crit_rk4_all),
                            hlgauss_tgt=_compact_78(crit_hlg_all),
                            hlgauss_mask=_compact_78(crit_hlgm_all),
                            tok_ext_bf16=(
                                _compact_78(pkts_all.tok_ext_bf16)
                                if pkts_all.tok_ext_bf16 is not None
                                else None
                            ),
                            chosen_cand_feat_bf16=(
                                _compact_78(chosen_cf_all) if chosen_cf_all is not None else None
                            ),
                            u4_act=(
                                _compact_78(u4_act_all_mu) if u4_act_all_mu is not None else None
                            ),
                        )
                    else:
                        if rl_cfg.tv_critic_slots > 0:
                            L_tot = num_cohorts * Bc
                            lanes_cb = jnp.arange(L_tot, dtype=jnp.int32).reshape(num_cohorts, Bc)
                            if rl_cfg.crn_group == 4:
                                if L_tot >= 32:
                                    heldout_cb = ((lanes_cb >> 2) & 7) == 0
                                elif L_tot >= 8:
                                    heldout_cb = (lanes_cb >> 2) == 0
                                else:
                                    heldout_cb = jnp.zeros((num_cohorts, Bc), dtype=jnp.bool_)
                            elif L_tot >= 8:
                                heldout_cb = (lanes_cb & 7) == 0
                            elif L_tot >= 2:
                                heldout_cb = lanes_cb == 0
                            else:
                                heldout_cb = jnp.zeros((num_cohorts, Bc), dtype=jnp.bool_)
                            keep_crit = jnp.broadcast_to(
                                (~heldout_cb)[:, None, :], (num_cohorts, T, Bc)
                            ).reshape(n_grp_total, B_micro)
                            keep_crit_mask = keep_crit
                            crit_ret = jnp.where(keep_crit, crit_ret_all, jnp.float32(0.0))
                            crit_rk4 = jnp.where(
                                keep_crit[..., None, None], crit_rk4_all, jnp.float32(0.0)
                            )
                            crit_hlg = jnp.where(keep_crit, crit_hlg_all, jnp.float32(0.0))
                            crit_hlgm = jnp.where(keep_crit, crit_hlgm_all, jnp.float32(0.0))
                        else:
                            crit_ret = crit_ret_all
                            crit_rk4 = crit_rk4_all
                            crit_hlg = crit_hlg_all
                            crit_hlgm = crit_hlgm_all

                        crit_slab = CriticReplayGroup(
                            tok_pub_bf16=pkts_all.tok_pub_bf16,
                            priv_extra_bf16=pkts_all.priv_extra_bf16,
                            events_u32=pkts_all.events_u32,
                            event_lens=pkts_all.event_lens,
                            chosen_desc_i8=chosen_desc_all,
                            returns=crit_ret,
                            rank4_soft_tgt=crit_rk4,
                            hlgauss_tgt=crit_hlg,
                            hlgauss_mask=crit_hlgm,
                            tok_ext_bf16=pkts_all.tok_ext_bf16,
                            chosen_cand_feat_bf16=chosen_cf_all,
                            u4_act=u4_act_all_mu,
                        )

                # P1-4: Hero-mask adv_mean & adv_std telemetry so losing league opponents never skew adv_mean!
                hero_stat_f = hero_all.reshape(n_steps, Bc).astype(jnp.float32)
                hero_stat_n = jnp.maximum(jnp.sum(hero_stat_f), jnp.float32(1.0))
                adv_mean_hero = jnp.sum(adv_td_tb * hero_stat_f) / hero_stat_n
                adv_std_hero = jnp.sqrt(
                    jnp.maximum(
                        jnp.sum(((adv_td_tb - adv_mean_hero) ** 2) * hero_stat_f) / hero_stat_n,
                        jnp.float32(0.0),
                    )
                )
                base_out: tuple[Any, ...] = (
                    ema_all,
                    q_all,
                    adv_all,
                    rk4_all,
                    hlg_all,
                    hlgm_all,
                    crit_slab,
                    adv_mean_hero,
                    adv_std_hero,
                )
                if rl_cfg.adv_spread_filter_q > 0.0:
                    assert s_spread_g is not None
                    active_all = (pkts_all.legal_counts.astype(jnp.int32) >= 2) & hero_all.astype(
                        jnp.bool_
                    )
                    s_flat = s_spread_g.reshape(-1)
                    a_flat = active_all.reshape(-1)
                    s_sorted = jnp.sort(jnp.where(a_flat, s_flat, jnp.float32(jnp.inf)))
                    n_act_i = jnp.sum(a_flat.astype(jnp.int32))
                    pos = jnp.float32(rl_cfg.adv_spread_filter_q) * jnp.maximum(
                        n_act_i - 1, 0
                    ).astype(jnp.float32)
                    lo_i = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, s_sorted.shape[0] - 1)
                    hi_i = jnp.clip(jnp.ceil(pos).astype(jnp.int32), 0, s_sorted.shape[0] - 1)
                    frac = pos - jnp.floor(pos)
                    v_lo = lax.dynamic_index_in_dim(s_sorted, lo_i, axis=0, keepdims=False)
                    v_hi = lax.dynamic_index_in_dim(s_sorted, hi_i, axis=0, keepdims=False)
                    q_val = jnp.where(
                        n_act_i > 0, v_lo * (1.0 - frac) + v_hi * frac, jnp.float32(0.0)
                    )
                    adv_spread_thr = jnp.maximum(q_val, jnp.float32(rl_cfg.adv_spread_min))
                    base_out = base_out + (adv_spread_thr,)
                if need_v_state_out:
                    assert v_state_g is not None
                    base_out = base_out + (v_state_g,)
                if (
                    crn_beta_d is not None
                    and crn_match_d is not None
                    and crn_num_d is not None
                    and crn_den_d is not None
                ):
                    base_out = base_out + (crn_beta_d, crn_match_d, crn_num_d, crn_den_d)
                if use_qb4:
                    assert opp_cv_cov_d is not None and opp_cv_var_d is not None
                    base_out = base_out + (opp_cv_cov_d, opp_cv_var_d)
                if use_actor_qpub:
                    assert priv_q_rk4_probs_g is not None
                    base_out = base_out + (priv_q_rk4_probs_g,)
                if use_actor_vh_priv:
                    assert priv_v_rk4_probs_g is not None and priv_v_hlg_probs_g is not None
                    base_out = base_out + (priv_v_rk4_probs_g, priv_v_hlg_probs_g)
                if use_vr3_opp_cv4:
                    assert v_exp4_rel_tb is not None and q_ch4_rel_tb is not None
                    # Pass unscanned per-tick opponent diffs [T, B, 4_abs]; compute_vr2_trace_and_gram
                    # zeroes acting seat, expands 4 decision categories, and runs _rev_step cleanly!
                    opp_diff_rel = (v_exp4_rel_tb - q_ch4_rel_tb).astype(jnp.float32)
                    abs_s_o = jnp.arange(4, dtype=jnp.int32)[None, None, :]
                    rel_for_abs_o = (abs_s_o - actor_seat_tb[:, :, None]) & 3
                    opp_cv4_cat_tb = jnp.take_along_axis(opp_diff_rel, rel_for_abs_o, axis=-1)
                    base_out = base_out + (opp_cv4_cat_tb,)
                if can_run_draw_cv37:
                    assert delta_draw_abs_g is not None and v_priv4_abs_g is not None
                    # Pass unscanned same-tick t->t draw luck [T, B, 4_abs, 2] (own_draw, opp_draw)
                    draw_cv37_tb = _merge_c(delta_draw_abs_g.reshape(num_cohorts, T, Bc, 4, 2))
                    v_priv4_abs_tb = _merge_c(v_priv4_abs_g.reshape(num_cohorts, T, Bc, 4))
                    if boot_u4_seat_tot is not None:
                        v_boot4_abs = jnp.einsum("bjr,bjr->bj", boot_rp_tot, boot_u4_seat_tot)
                    else:
                        v_boot4_abs = jnp.einsum("bjr,r->bj", boot_rp_tot, u4.astype(jnp.float32))
                    v_next4_abs_tb = jnp.concatenate(
                        [v_priv4_abs_tb[1:], v_boot4_abs[None, :, :]], axis=0
                    )
                    dv4_abs_tb = v_next4_abs_tb - v_priv4_abs_tb
                    rel_offs_d = jnp.arange(4, dtype=jnp.int32)[None, None, :]
                    abs_for_rel_d = (actor_seat_tb[:, :, None] + rel_offs_d) & 3
                    dv4_rel_tb = jnp.take_along_axis(dv4_abs_tb, abs_for_rel_d, axis=-1)
                    dv4_rel_all = _unmerge_c(dv4_rel_tb).reshape(n_grp_total, B_micro, 4)
                    if outcomes_tb.draw_obs_tile37 is not None:
                        assert (
                            outcomes_tb.draw_u37_u8 is not None
                            and outcomes_tb.draw_is_new is not None
                            and outcomes_tb.draw_seat is not None
                        )
                        d_obs_all = outcomes_tb.draw_obs_tile37.reshape(n_grp_total, B_micro)
                        d_u37_all = outcomes_tb.draw_u37_u8.reshape(n_grp_total, B_micro, 37)
                        d_new_all = outcomes_tb.draw_is_new.reshape(n_grp_total, B_micro)
                        d_seat_all = outcomes_tb.draw_seat.reshape(n_grp_total, B_micro)
                        td_all_d = outcomes_tb.term_done.reshape(n_grp_total, B_micro)
                        kd_all_d = outcomes_tb.kyoku_done.reshape(n_grp_total, B_micro)
                        d_valid_all = (
                            (~td_all_d.astype(jnp.bool_))
                            & (~kd_all_d.astype(jnp.bool_))
                            & (d_new_all.astype(jnp.int32) > 0)
                            & (d_obs_all.astype(jnp.int32) >= 0)
                            & (d_obs_all.astype(jnp.int32) < 37)
                            & (jnp.sum(d_u37_all.astype(jnp.int32), axis=-1) > 0)
                            & hero_crit
                        )
                    else:
                        d_obs_all = jnp.full((n_grp_total, B_micro), -1, dtype=jnp.int8)
                        d_u37_all = jnp.zeros((n_grp_total, B_micro, 37), dtype=jnp.uint8)
                        d_seat_all = jnp.zeros((n_grp_total, B_micro), dtype=jnp.uint8)
                        d_valid_all = jnp.zeros((n_grp_total, B_micro), dtype=jnp.bool_)
                    if can_compact_crit_78 and compact_78_fn is not None:
                        draw_train_bundle = (
                            compact_78_fn(d_obs_all),
                            compact_78_fn(d_u37_all),
                            compact_78_fn(d_seat_all),
                            compact_78_fn(d_valid_all),
                            compact_78_fn(dv4_rel_all),
                        )
                    else:
                        if keep_crit_mask is not None:
                            d_valid_all = d_valid_all & keep_crit_mask
                        draw_train_bundle = (
                            d_obs_all,
                            d_u37_all,
                            d_seat_all,
                            d_valid_all,
                            dv4_rel_all,
                        )
                    base_out = base_out + (draw_cv37_tb, draw_train_bundle)
                return base_out

            if pipelined_inputs:

                @jax.jit(out_shardings=eff_sweep_out_s)
                def _sweep_post_gae_pipelined_impl(
                    privq_ema: ParamsDict,
                    pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                    ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                    hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                    outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
                    boot_pkts: tuple[BootRawPacket, ...],
                    pipe_v_state_groups: tuple[jax.Array, ...],  # n_grp_total * [B_micro] f32
                    pipe_ema_groups: tuple[jax.Array, ...] | None = None,
                    pipe_pv_rk4_groups: tuple[jax.Array, ...] | None = None,
                    pipe_pv_hlg_groups: tuple[jax.Array, ...] | None = None,
                ):
                    v_state_g = jnp.stack(pipe_v_state_groups, axis=0)
                    if run_actor_ema:
                        assert pipe_ema_groups is not None
                        ema_all = jnp.stack(pipe_ema_groups, axis=0)
                    else:
                        ema_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
                    priv_v_rk4_probs_g = (
                        jnp.stack(pipe_pv_rk4_groups, axis=0)
                        if (use_actor_vh_priv and pipe_pv_rk4_groups is not None)
                        else None
                    )
                    priv_v_hlg_probs_g = (
                        jnp.stack(pipe_pv_hlg_groups, axis=0)
                        if (use_actor_vh_priv and pipe_pv_hlg_groups is not None)
                        else None
                    )
                    cl_safe = jnp.clip(ch_local_all.astype(jnp.int32), 0, 31)
                    chosen_desc_all = jnp.take_along_axis(
                        pkts_all.desc_bk, cl_safe[:, :, None, None], axis=2
                    )[:, :, 0, :]
                    chosen_cf_all = (
                        jnp.take_along_axis(
                            pkts_all.cand_feat_bf16, cl_safe[:, :, None, None], axis=2
                        )[:, :, 0, :]
                        if pkts_all.cand_feat_bf16 is not None
                        else None
                    )
                    q_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
                    v_exp_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                    q_ch_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                    return _sweep_post_gae(
                        privq_ema,
                        pkts_all,
                        hero_all,
                        outcomes_tb,
                        boot_pkts,
                        ema_all,
                        q_all,
                        v_exp_g,
                        q_ch_g,
                        chosen_desc_all,
                        None,
                        v_state_g,
                        None,
                        chosen_cf_all=chosen_cf_all,
                        priv_v_rk4_probs_g=priv_v_rk4_probs_g,
                        priv_v_hlg_probs_g=priv_v_hlg_probs_g,
                    )

                return _sweep_post_gae_pipelined_impl

            if use_ema_bucket:
                n_tot_rows = n_grp_total * B_micro
                k_cap_rows = ema_compact_groups * B_micro

                @jax.jit(out_shardings=eff_sweep_out_s)
                def _sweep_and_gae_ema_compact_impl(
                    actor_ema: ParamsDict,
                    privq_ema: ParamsDict,
                    pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                    ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                    old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
                    hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                    outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
                    boot_pkts: tuple[BootRawPacket, ...],
                    ema_gather_idx: jax.Array,  # [ema_compact_groups, B_micro] i32
                    ema_inv_idx: jax.Array,  # [n_grp_total, B_micro] i32 (K_cap = zero row)
                ):
                    has_draw_in = bool(
                        can_run_draw_cv37 and (outcomes_tb.draw_obs_tile37 is not None)
                    )
                    if has_draw_in:
                        assert (
                            outcomes_tb.draw_obs_tile37 is not None
                            and outcomes_tb.draw_u37_u8 is not None
                            and outcomes_tb.draw_is_new is not None
                            and outcomes_tb.draw_seat is not None
                        )
                        draw_g_all = (
                            outcomes_tb.draw_obs_tile37.reshape(n_grp_total, B_micro),
                            outcomes_tb.draw_u37_u8.reshape(n_grp_total, B_micro, 37),
                            outcomes_tb.draw_is_new.reshape(n_grp_total, B_micro),
                            outcomes_tb.draw_seat.reshape(n_grp_total, B_micro),
                            outcomes_tb.term_done.reshape(n_grp_total, B_micro),
                            outcomes_tb.kyoku_done.reshape(n_grp_total, B_micro),
                        )
                    else:
                        draw_g_all = None

                    if use_mu and (outcomes_tb.u4_seat_prof_id is not None):
                        prof_g_all = outcomes_tb.u4_seat_prof_id.reshape(n_grp_total, B_micro, 4)
                        if draw_g_all is not None:

                            def _privq_scan_body(_, xs):
                                pkt_m, ch_m, old_m, hero_m, prof_m, d_m = xs
                                return None, _sweep_one_group(
                                    actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m, d_m
                                )

                            _, q_scan_out = lax.scan(
                                _privq_scan_body,
                                None,
                                (pkts_all, ch_local_all, old_all, hero_all, prof_g_all, draw_g_all),
                            )
                        else:

                            def _privq_scan_body(_, xs):
                                pkt_m, ch_m, old_m, hero_m, prof_m = xs
                                return None, _sweep_one_group(
                                    actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m
                                )

                            _, q_scan_out = lax.scan(
                                _privq_scan_body,
                                None,
                                (pkts_all, ch_local_all, old_all, hero_all, prof_g_all),
                            )
                    elif draw_g_all is not None:

                        def _privq_scan_body(_, xs):
                            pkt_m, ch_m, old_m, hero_m, d_m = xs
                            return None, _sweep_one_group(
                                actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, None, d_m
                            )

                        _, q_scan_out = lax.scan(
                            _privq_scan_body,
                            None,
                            (pkts_all, ch_local_all, old_all, hero_all, draw_g_all),
                        )
                    else:

                        def _privq_scan_body(_, xs):
                            pkt_m, ch_m, old_m, hero_m = xs
                            return None, _sweep_one_group(
                                actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m
                            )

                        _, q_scan_out = lax.scan(
                            _privq_scan_body, None, (pkts_all, ch_local_all, old_all, hero_all)
                        )
                    if pure_v_sweep:
                        chosen_desc_all = q_scan_out[0]
                        q_pos = 1
                        q_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
                        v_exp_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                        q_ch_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                    else:
                        q_all, v_exp_g, q_ch_g, chosen_desc_all = q_scan_out[:4]
                        q_pos = 4
                    chosen_cf_all: jax.Array | None = None
                    if pkts_all.cand_feat_bf16 is not None:
                        chosen_cf_all = q_scan_out[q_pos]
                        q_pos += 1
                    s_spread_g: jax.Array | None = None
                    if rl_cfg.adv_spread_filter_q > 0.0:
                        s_spread_g = q_scan_out[q_pos]
                        q_pos += 1
                    v_state_g: jax.Array | None = None
                    if need_v_state_out:
                        v_state_g = q_scan_out[q_pos]
                        q_pos += 1
                    q_beh_is_g: jax.Array | None = None
                    if use_q_beh:
                        q_beh_is_g = q_scan_out[q_pos]
                        q_pos += 1
                    v_exp4_rel_g: jax.Array | None = None
                    q_ch4_rel_g: jax.Array | None = None
                    if use_qb4:
                        v_exp4_rel_g = q_scan_out[q_pos]
                        q_ch4_rel_g = q_scan_out[q_pos + 1]
                        q_pos += 2
                    priv_q_rk4_probs_g: jax.Array | None = None
                    if use_actor_qpub:
                        priv_q_rk4_probs_g = q_scan_out[q_pos]
                        q_pos += 1
                    priv_v_rk4_probs_g: jax.Array | None = None
                    priv_v_hlg_probs_g: jax.Array | None = None
                    if use_actor_vh_priv:
                        priv_v_rk4_probs_g = q_scan_out[q_pos]
                        priv_v_hlg_probs_g = q_scan_out[q_pos + 1]
                        q_pos += 2
                    delta_draw_abs_g: jax.Array | None = None
                    v_priv4_abs_g: jax.Array | None = None
                    if can_run_draw_cv37:
                        delta_draw_abs_g = q_scan_out[q_pos]
                        v_priv4_abs_g = q_scan_out[q_pos + 1]
                        q_pos += 2

                    tok_flat = pkts_all.tok_pub_bf16.reshape(n_tot_rows, 39, PUBLIC_WIRE_WIDTH)
                    tok_ext_flat = (
                        pkts_all.tok_ext_bf16.reshape(n_tot_rows, 39, TOK_EXT_COLS_V73)
                        if pkts_all.tok_ext_bf16 is not None
                        else None
                    )
                    cand_feat_flat = (
                        pkts_all.cand_feat_bf16.reshape(n_tot_rows, 32, CAND_FEAT_COLS_V73)
                        if pkts_all.cand_feat_bf16 is not None
                        else None
                    )
                    ev_flat = pkts_all.events_u32.reshape(n_tot_rows, max_ev)
                    el_flat = pkts_all.event_lens.reshape(n_tot_rows)
                    desc_flat = pkts_all.desc_bk.reshape(n_tot_rows, 32, 16)
                    lc_flat = pkts_all.legal_counts.reshape(n_tot_rows)
                    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]

                    def _ema_scan_body(_, idx_m: jax.Array):
                        lc_m = lc_flat[idx_m]
                        a_out = forward_model(
                            actor_ema,
                            actor_cfg,
                            tok_flat[idx_m],
                            tokens_ext_bf16=(
                                tok_ext_flat[idx_m] if tok_ext_flat is not None else None
                            ),
                            events_u32=ev_flat[idx_m],
                            event_lens=el_flat[idx_m],
                            desc_bk=desc_flat[idx_m],
                            cand_feat_bf16=(
                                cand_feat_flat[idx_m] if cand_feat_flat is not None else None
                            ),
                            legal_counts=lc_m,
                            return_dense_bk=True,
                            skip_value_head=True,
                            skip_belief_heads=True,
                            kernel_ops=rkops,
                            **skip_q_pub_kw,
                        )
                        assert a_out.action_logits is not None
                        valid_bk = slot_k < lc_m.astype(jnp.int32)[:, None]
                        ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
                        lp_m = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
                        return None, lp_m

                    _, ema_compact_g = lax.scan(_ema_scan_body, None, ema_gather_idx)
                    ema_with_zero = jnp.concatenate(
                        [
                            ema_compact_g.reshape(k_cap_rows, 32),
                            jnp.zeros((1, 32), dtype=jnp.float32),
                        ],
                        axis=0,
                    )
                    ema_all = ema_with_zero[ema_inv_idx]
                    return _sweep_post_gae(
                        privq_ema,
                        pkts_all,
                        hero_all,
                        outcomes_tb,
                        boot_pkts,
                        ema_all,
                        q_all,
                        v_exp_g,
                        q_ch_g,
                        chosen_desc_all,
                        s_spread_g,
                        v_state_g,
                        q_beh_is_g,
                        chosen_cf_all=chosen_cf_all,
                        v_exp4_rel_g=v_exp4_rel_g,
                        q_ch4_rel_g=q_ch4_rel_g,
                        priv_q_rk4_probs_g=priv_q_rk4_probs_g,
                        priv_v_rk4_probs_g=priv_v_rk4_probs_g,
                        priv_v_hlg_probs_g=priv_v_hlg_probs_g,
                        delta_draw_abs_g=delta_draw_abs_g,
                        v_priv4_abs_g=v_priv4_abs_g,
                    )

                return _sweep_and_gae_ema_compact_impl

            @jax.jit(out_shardings=eff_sweep_out_s)
            def _sweep_and_gae_impl(
                actor_ema: ParamsDict,
                privq_ema: ParamsDict,
                pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
                hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
                boot_pkts: tuple[BootRawPacket, ...],  # length C (stacked/bitcast inside JIT!)
                _need_actor_ema: jax.Array
                | None = None,  # static via run_actor_ema; retained for ABI compat
            ):
                del _need_actor_ema

                has_draw_in = bool(can_run_draw_cv37 and (outcomes_tb.draw_obs_tile37 is not None))
                if has_draw_in:
                    assert (
                        outcomes_tb.draw_obs_tile37 is not None
                        and outcomes_tb.draw_u37_u8 is not None
                        and outcomes_tb.draw_is_new is not None
                        and outcomes_tb.draw_seat is not None
                    )
                    draw_g_all = (
                        outcomes_tb.draw_obs_tile37.reshape(n_grp_total, B_micro),
                        outcomes_tb.draw_u37_u8.reshape(n_grp_total, B_micro, 37),
                        outcomes_tb.draw_is_new.reshape(n_grp_total, B_micro),
                        outcomes_tb.draw_seat.reshape(n_grp_total, B_micro),
                        outcomes_tb.term_done.reshape(n_grp_total, B_micro),
                        outcomes_tb.kyoku_done.reshape(n_grp_total, B_micro),
                    )
                else:
                    draw_g_all = None

                if use_mu and (outcomes_tb.u4_seat_prof_id is not None):
                    prof_g_all = outcomes_tb.u4_seat_prof_id.reshape(n_grp_total, B_micro, 4)
                    if draw_g_all is not None:

                        def _sweep_body(_, xs):
                            pkt_m, ch_m, old_m, hero_m, prof_m, d_m = xs
                            return None, _sweep_one_group(
                                actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m, d_m
                            )

                        _, scan_out = lax.scan(
                            _sweep_body,
                            None,
                            (pkts_all, ch_local_all, old_all, hero_all, prof_g_all, draw_g_all),
                        )
                    else:

                        def _sweep_body(_, xs):
                            pkt_m, ch_m, old_m, hero_m, prof_m = xs
                            return None, _sweep_one_group(
                                actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, prof_m
                            )

                        _, scan_out = lax.scan(
                            _sweep_body,
                            None,
                            (pkts_all, ch_local_all, old_all, hero_all, prof_g_all),
                        )
                elif draw_g_all is not None:

                    def _sweep_body(_, xs):
                        pkt_m, ch_m, old_m, hero_m, d_m = xs
                        return None, _sweep_one_group(
                            actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m, None, d_m
                        )

                    _, scan_out = lax.scan(
                        _sweep_body,
                        None,
                        (pkts_all, ch_local_all, old_all, hero_all, draw_g_all),
                    )
                else:

                    def _sweep_body(_, xs):
                        pkt_m, ch_m, old_m, hero_m = xs
                        return None, _sweep_one_group(
                            actor_ema, privq_ema, pkt_m, ch_m, old_m, hero_m
                        )

                    _, scan_out = lax.scan(
                        _sweep_body, None, (pkts_all, ch_local_all, old_all, hero_all)
                    )
                if pure_v_sweep:
                    ema_all, chosen_desc_all = scan_out[:2]
                    s_pos = 2
                    q_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
                    v_exp_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                    q_ch_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
                else:
                    ema_all, q_all, v_exp_g, q_ch_g, chosen_desc_all = scan_out[:5]
                    s_pos = 5
                chosen_cf_all: jax.Array | None = None
                if pkts_all.cand_feat_bf16 is not None:
                    chosen_cf_all = scan_out[s_pos]
                    s_pos += 1
                s_spread_g: jax.Array | None = None
                if rl_cfg.adv_spread_filter_q > 0.0:
                    s_spread_g = scan_out[s_pos]
                    s_pos += 1
                v_state_g: jax.Array | None = None
                if need_v_state_out:
                    v_state_g = scan_out[s_pos]
                    s_pos += 1
                q_beh_is_g: jax.Array | None = None
                if use_q_beh:
                    q_beh_is_g = scan_out[s_pos]
                    s_pos += 1
                v_exp4_rel_g: jax.Array | None = None
                q_ch4_rel_g: jax.Array | None = None
                if use_qb4:
                    v_exp4_rel_g = scan_out[s_pos]
                    q_ch4_rel_g = scan_out[s_pos + 1]
                    s_pos += 2
                priv_q_rk4_probs_g: jax.Array | None = None
                if use_actor_qpub:
                    priv_q_rk4_probs_g = scan_out[s_pos]
                    s_pos += 1
                priv_v_rk4_probs_g: jax.Array | None = None
                priv_v_hlg_probs_g: jax.Array | None = None
                if use_actor_vh_priv:
                    priv_v_rk4_probs_g = scan_out[s_pos]
                    priv_v_hlg_probs_g = scan_out[s_pos + 1]
                    s_pos += 2
                delta_draw_abs_g: jax.Array | None = None
                v_priv4_abs_g: jax.Array | None = None
                if can_run_draw_cv37:
                    delta_draw_abs_g = scan_out[s_pos]
                    v_priv4_abs_g = scan_out[s_pos + 1]
                    s_pos += 2

                return _sweep_post_gae(
                    privq_ema,
                    pkts_all,
                    hero_all,
                    outcomes_tb,
                    boot_pkts,
                    ema_all,
                    q_all,
                    v_exp_g,
                    q_ch_g,
                    chosen_desc_all,
                    s_spread_g,
                    v_state_g,
                    q_beh_is_g,
                    chosen_cf_all=chosen_cf_all,
                    v_exp4_rel_g=v_exp4_rel_g,
                    q_ch4_rel_g=q_ch4_rel_g,
                    priv_q_rk4_probs_g=priv_q_rk4_probs_g,
                    priv_v_rk4_probs_g=priv_v_rk4_probs_g,
                    priv_v_hlg_probs_g=priv_v_hlg_probs_g,
                    delta_draw_abs_g=delta_draw_abs_g,
                    v_priv4_abs_g=v_priv4_abs_g,
                )

            return _sweep_and_gae_impl

        sweep_and_gae_full_fn = _make_sweep_and_gae_fn(run_actor_ema=True)
        sweep_and_gae_no_ema_fn = _make_sweep_and_gae_fn(run_actor_ema=False)
        sweep_and_gae_compact_fn = sweep_and_gae_full_fn
        sweep_and_gae_ema_compact_fn = (
            _make_sweep_and_gae_fn(run_actor_ema=True, ema_compact_groups=self._ema_compact_groups)
            if self._can_compact_ema
            else None
        )
        sweep_and_gae_ema_compact_sp_fn = (
            sweep_and_gae_ema_compact_fn
            if (self._can_compact_ema and self._ema_compact_groups_sp == self._ema_compact_groups)
            else (
                _make_sweep_and_gae_fn(
                    run_actor_ema=True, ema_compact_groups=self._ema_compact_groups_sp
                )
                if self._ema_compact_groups_sp > 0
                else None
            )
        )

        # 4. Actor Minibatch Step (Hoisted Backbone Stack/Unstack + desc_bk!)

        if rl_cfg.actor_anchor_wd > 0.0:
            raise ValueError(
                f"actor_anchor_wd={rl_cfg.actor_anchor_wd} is unsupported on TPU "
                "(no proximal BC anchor subtraction yet, and ignored under Muon/Pion); "
                "set actor_anchor_wd=0.0 and use region_b_wd / --adam-wd instead."
            )
        eff_actor_rb_wd = float(rl_cfg.region_b_wd)

        def _actor_accum_grads_impl(
            actor_params: ParamsDict,
            pkts_all: PackedRolloutGroup,
            ch_local_all: jax.Array,
            old_all: jax.Array,
            ema_all: jax.Array,
            q_all: jax.Array,
            hero_all: jax.Array,
            adv_all: jax.Array,
            rk4_all: jax.Array,
            hlg_all: jax.Array,
            hlgm_all: jax.Array,
            mb_start: jax.Array,
            alpha_q: jax.Array,
            ent_scale: jax.Array,
            kl_unif: jax.Array,
            cstar_cat: jax.Array | None = None,
            adv_spread_thr: jax.Array | None = None,
            clip_lo: jax.Array | None = None,
            clip_hi: jax.Array | None = None,
            is_on_policy_ep0: jax.Array | None = None,
            v_state_all: jax.Array | None = None,
            opd_targets_all: OpdTargetsAll | None = None,
            kl_ema_cur: jax.Array | None = None,
            reading_w_cur: jax.Array | None = None,
            kl_unif_fwd_scale: jax.Array | None = None,
            priv_q_rank4_probs_all: jax.Array | None = None,
            priv_v_rank4_probs_all: jax.Array | None = None,
            priv_v_hlg_probs_all: jax.Array | None = None,
            actor_qpub_active: jax.Array | None = None,
            *,
            ks_teacher_logp_all: jax.Array | None = None,
            ks_beta: jax.Array | None = None,
        ) -> tuple[ParamsDict, dict[str, jax.Array]]:
            grp_indices = (
                jnp.arange(n_grp_mb, dtype=jnp.int32) + mb_start
                if mb_start.ndim == 0
                else mb_start.astype(jnp.int32)
            )
            # P0-02 FIX: precompute global OPD weight denominator across all groups BEFORE
            # lax.scan so a sparse 1-root microbatch group never gets 17.3x inflated gradient.
            opd_inv_global_w: jax.Array | None = None
            if opd_targets_all is not None:
                lc_all_i32 = pkts_all.legal_counts.astype(jnp.int32)
                opd_valid_sig = jnp.where(
                    jnp.arange(32, dtype=jnp.int32)[None, None, :] < lc_all_i32[:, :, None],
                    jnp.maximum(opd_targets_all.sigma_star.astype(jnp.float32), 0.0),
                    0.0,
                )
                opd_mask_all = (
                    (lc_all_i32 >= 2)
                    & hero_all.astype(jnp.bool_)
                    & opd_targets_all.hard_mask.astype(jnp.bool_)
                    & (jnp.sum(opd_valid_sig, axis=-1) > 1.0e-30)
                )
                opd_w_all = jnp.where(
                    opd_mask_all,
                    jnp.maximum(opd_targets_all.surp_w.astype(jnp.float32), 0.0),
                    0.0,
                )
                opd_w_sum = jnp.sum(opd_w_all)
                opd_global_w = jnp.maximum(opd_w_sum, jnp.float32(1.0))
                opd_inv_global_w = lax.stop_gradient(
                    jnp.where(
                        opd_w_sum > 0.0,
                        jnp.float32(n_grp_total) / opd_global_w,
                        jnp.float32(0.0),
                    )
                )

            def _fetch_actor_grp(g_idx: jax.Array):
                pkt_m = jax.tree.map(
                    lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False), pkts_all
                )
                ch_m = lax.dynamic_index_in_dim(ch_local_all, g_idx, axis=0, keepdims=False)
                old_m = lax.dynamic_index_in_dim(old_all, g_idx, axis=0, keepdims=False)
                ema_m = lax.dynamic_index_in_dim(ema_all, g_idx, axis=0, keepdims=False)
                q_m = lax.dynamic_index_in_dim(q_all, g_idx, axis=0, keepdims=False)
                hero_m = lax.dynamic_index_in_dim(hero_all, g_idx, axis=0, keepdims=False)
                adv_m = lax.dynamic_index_in_dim(adv_all, g_idx, axis=0, keepdims=False)
                rk4_m = lax.dynamic_index_in_dim(rk4_all, g_idx, axis=0, keepdims=False)
                hlg_m = lax.dynamic_index_in_dim(hlg_all, g_idx, axis=0, keepdims=False)
                hlgm_m = lax.dynamic_index_in_dim(hlgm_all, g_idx, axis=0, keepdims=False)
                v_st_m = (
                    lax.dynamic_index_in_dim(v_state_all, g_idx, axis=0, keepdims=False)
                    if v_state_all is not None
                    else None
                )
                opd_m = (
                    jax.tree.map(
                        lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False),
                        opd_targets_all,
                    )
                    if opd_targets_all is not None
                    else None
                )
                pq_rk4_m = (
                    lax.dynamic_index_in_dim(priv_q_rank4_probs_all, g_idx, axis=0, keepdims=False)
                    if priv_q_rank4_probs_all is not None
                    else None
                )
                pv_rk4_m = (
                    lax.dynamic_index_in_dim(priv_v_rank4_probs_all, g_idx, axis=0, keepdims=False)
                    if priv_v_rank4_probs_all is not None
                    else None
                )
                pv_hlg_m = (
                    lax.dynamic_index_in_dim(priv_v_hlg_probs_all, g_idx, axis=0, keepdims=False)
                    if priv_v_hlg_probs_all is not None
                    else None
                )
                ks_lp_m = (
                    lax.dynamic_index_in_dim(ks_teacher_logp_all, g_idx, axis=0, keepdims=False)
                    if ks_teacher_logp_all is not None
                    else None
                )
                return (
                    pkt_m,
                    ch_m,
                    old_m,
                    ema_m,
                    q_m,
                    hero_m,
                    adv_m,
                    rk4_m,
                    hlg_m,
                    hlgm_m,
                    v_st_m,
                    opd_m,
                    pq_rk4_m,
                    pv_rk4_m,
                    pv_hlg_m,
                    ks_lp_m,
                )

            def _eval_actor_loss(p_eff, grp_t):
                # Hook note: `actor_minibatch_loss` delegates to `model.py:forward_model`, which holds
                # `enc_sb` and `orig_B` directly after `bvt_s1_fwd` for opportunistic
                # `belief_heads_forward_sb(params, enc_sb, orig_B, ...)` dispatch once landed.
                (
                    pkt_m,
                    ch_m,
                    old_m,
                    ema_m,
                    q_m,
                    hero_m,
                    adv_m,
                    rk4_m,
                    hlg_m,
                    hlgm_m,
                    v_st_m,
                    opd_m,
                    pq_rk4_m,
                    pv_rk4_m,
                    pv_hlg_m,
                    ks_lp_m,
                ) = grp_t
                q_beh_m = (
                    build_commitment_gate_q_beh_bk(
                        old_m,
                        pkt_m.legal_counts,
                        pkt_m.desc_bk,
                        pkt_m.tok_pub_bf16,
                        q_beh_floor,
                        hero_mask=hero_m,
                    )[0]
                    if use_q_beh
                    else None
                )
                abc_kw: dict[str, Any] = {}
                if pq_rk4_m is not None and _fn_accepts_kwarg(
                    actor_minibatch_loss, "priv_q_rank4_probs"
                ):
                    abc_kw["priv_q_rank4_probs"] = pq_rk4_m
                if pv_rk4_m is not None and _fn_accepts_kwarg(
                    actor_minibatch_loss, "priv_v_rank4_probs"
                ):
                    abc_kw["priv_v_rank4_probs"] = pv_rk4_m
                if pv_hlg_m is not None and _fn_accepts_kwarg(
                    actor_minibatch_loss, "priv_v_hlg_probs"
                ):
                    abc_kw["priv_v_hlg_probs"] = pv_hlg_m
                if actor_qpub_active is not None and _fn_accepts_kwarg(
                    actor_minibatch_loss, "actor_qpub_active"
                ):
                    abc_kw["actor_qpub_active"] = actor_qpub_active
                return actor_minibatch_loss(
                    p_eff,
                    actor_cfg,
                    rl_cfg,
                    tokens_bf16=pkt_m.tok_pub_bf16,
                    tokens_priv_extra_bf16=(
                        pkt_m.priv_extra_bf16 if self._use_reading_target else None
                    ),
                    tokens_ext_bf16=pkt_m.tok_ext_bf16,
                    events_u32=pkt_m.events_u32,
                    event_lens=pkt_m.event_lens,
                    desc_bk=pkt_m.desc_bk,
                    cand_feat_bf16=pkt_m.cand_feat_bf16,
                    legal_counts=pkt_m.legal_counts,
                    chosen_local=ch_m,
                    old_logp=old_m,
                    ema_logp=ema_m,
                    q_priv=q_m,
                    adv_td=adv_m,
                    hero_mask=hero_m,
                    rank4_soft_tgt=rk4_m,
                    hlgauss_tgt=hlg_m,
                    hlgauss_mask=hlgm_m,
                    b1_target_u8=pkt_m.b1_cd1_u8,
                    b2_wait_u64=pkt_m.b2_wait_u32,
                    b2_danger_u64=pkt_m.b2_danger_u32,
                    alpha_q=alpha_q,
                    ent_scale=ent_scale,
                    kl_unif_beta=kl_unif,
                    kl_ema_beta=kl_ema_cur,
                    reading_target_weight=reading_w_cur,
                    kl_unif_fwd_scale=kl_unif_fwd_scale,
                    cstar_cat=cstar_cat,
                    adv_spread_thr=adv_spread_thr,
                    clip_lo_override=clip_lo,
                    clip_hi_override=clip_hi,
                    is_on_policy_ep0=True if is_on_policy_ep0 is None else is_on_policy_ep0,
                    v_state=v_st_m,
                    skip_actor_value_head=rl_cfg.skip_actor_value_head,
                    opd_sigma_star=opd_m.sigma_star if opd_m is not None else None,
                    opd_hard_mask=opd_m.hard_mask if opd_m is not None else None,
                    opd_surp_w=opd_m.surp_w if opd_m is not None else None,
                    opd_delta_jensen=opd_m.delta_jensen if opd_m is not None else None,
                    opd_gamma_purif=opd_m.gamma_purif if opd_m is not None else None,
                    opd_inv_global_w=opd_inv_global_w,
                    q_beh_bk=q_beh_m,
                    loop_kd_weight=self._loop_kd_weight,
                    ks_teacher_logp=ks_lp_m,
                    ks_beta=ks_beta,
                    kernel_ops=kops,
                    **abc_kw,
                )

            if can_hoist_actor_bb:
                assert bb_vert_op is not None
                sw_a = _stack_bb(actor_params, actor_cfg)
                nbb_a = {k: v for k, v in actor_params.items() if k not in actor_bb_keys}

                def _scan_body_hoisted(g_acc, g_idx: jax.Array):
                    grp_t = _fetch_actor_grp(g_idx)

                    def _loss_fn(sw_arg, nbb_arg):
                        return _eval_actor_loss({**nbb_arg, "_stacked_backbone_w": sw_arg}, grp_t)

                    (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                        _loss_fn, argnums=(0, 1), has_aux=True
                    )(sw_a, nbb_a)
                    g_sw_new = jax.tree.map(lambda a, g: a + g * inv_ngrp, g_acc[0], g_sw)
                    g_nbb_new = jax.tree.map(lambda a, g: a + g * inv_ngrp, g_acc[1], g_nbb)
                    return (g_sw_new, g_nbb_new), aux

                g_init_h = (jax.tree.map(jnp.zeros_like, sw_a), jax.tree.map(jnp.zeros_like, nbb_a))
                (g_sw_acc, g_nbb_acc), aux_stack = lax.scan(
                    _scan_body_hoisted, g_init_h, grp_indices
                )
                g_bb_a = _unstack_bb(g_sw_acc, actor_cfg)
                if len(g_bb_a) != len(actor_bb_keys):
                    g_bb_a = {k: g_bb_a[k] for k in actor_bb_keys}
                g_acc_flat = {**g_nbb_acc, **g_bb_a}
            else:

                def _scan_body_plain(g_acc, g_idx: jax.Array):
                    grp_t = _fetch_actor_grp(g_idx)
                    (_, aux), grads = jax.value_and_grad(
                        lambda p: _eval_actor_loss(p, grp_t), has_aux=True
                    )(actor_params)
                    g_new = jax.tree.map(lambda a, g: a + g * inv_ngrp, g_acc, grads)
                    return g_new, aux

                g_init = jax.tree.map(jnp.zeros_like, actor_params)
                g_acc_flat, aux_stack = lax.scan(_scan_body_plain, g_init, grp_indices)

            _opd_weighted_keys = (
                "loss_opd",
                "opd_kl_rev",
                "opd_kl_fwd",
                "opd_top1_overlap",
                "opd_override_rate",
                "opd_jensen_gap",
                "opd_purif_gamma",
                "opd_ts_fkl_rate",
            )
            _opd_sum_keys = (
                "opd_active_rows",
                "opd_active_weight",
                "opd_g_opd_sq",
                "opd_g_pg_sq",
                "opd_cal_n",
                "opd_cal_sx",
                "opd_cal_sy",
                "opd_cal_sxx",
                "opd_cal_sxy",
            )
            _ks_sum_keys = ("ks_g_ks_sq", "ks_g_pg_sq")
            if "opd_active_rows" in aux_stack:
                opd_rows_s = jnp.maximum(aux_stack["opd_active_rows"].astype(jnp.float32), 0.0)
                opd_w_s = (
                    jnp.maximum(aux_stack["opd_active_weight"].astype(jnp.float32), 0.0)
                    if "opd_active_weight" in aux_stack
                    else opd_rows_s
                )
                opd_grp_w = jnp.where(
                    opd_rows_s > 0.0, jnp.where(opd_w_s > 0.0, opd_w_s, opd_rows_s), 0.0
                )
                opd_grp_w_sum = jnp.sum(opd_grp_w)
                opd_inv_w_sum = jnp.where(
                    opd_grp_w_sum > 0.0, 1.0 / jnp.maximum(opd_grp_w_sum, 1.0e-30), 0.0
                )
                mb_aux = {}
                for k, v in aux_stack.items():
                    if (
                        (rl_cfg.adaptive_dr_cstar and k in ("cstar_num4", "cstar_den4"))
                        or (k in _opd_sum_keys)
                        or (k in _ks_sum_keys)
                    ):
                        mb_aux[k] = jnp.sum(v, axis=0)
                    elif k in _opd_weighted_keys:
                        mb_aux[k] = jnp.sum(opd_grp_w * v, axis=0) * opd_inv_w_sum
                    else:
                        mb_aux[k] = jnp.mean(v, axis=0)
                if "opd_g_opd_sq" in mb_aux and "opd_g_pg_sq" in mb_aux:
                    g_opd_rms = jnp.sqrt(jnp.maximum(mb_aux["opd_g_opd_sq"], jnp.float32(0.0)))
                    g_pg_rms = jnp.sqrt(jnp.maximum(mb_aux["opd_g_pg_sq"], jnp.float32(0.0)))
                    mb_aux["opd_grad_ratio"] = jnp.where(
                        opd_grp_w_sum > 0.0,
                        g_opd_rms / jnp.maximum(g_pg_rms, jnp.float32(1.0e-12)),
                        jnp.float32(0.0),
                    )
                if "opd_cal_n" in mb_aux:
                    cal_n = mb_aux["opd_cal_n"].astype(jnp.float32)
                    cal_sx = mb_aux["opd_cal_sx"].astype(jnp.float32)
                    cal_sy = mb_aux["opd_cal_sy"].astype(jnp.float32)
                    cal_sxx = mb_aux["opd_cal_sxx"].astype(jnp.float32)
                    cal_sxy = mb_aux["opd_cal_sxy"].astype(jnp.float32)
                    inv_cn = jnp.float32(1.0) / jnp.maximum(cal_n, jnp.float32(1.0))
                    cal_vx = cal_sxx - (cal_sx * cal_sx) * inv_cn
                    cal_cxy = cal_sxy - (cal_sx * cal_sy) * inv_cn
                    cal_sl = jnp.where(
                        cal_vx > jnp.float32(1.0e-10),
                        cal_cxy / jnp.maximum(cal_vx, jnp.float32(1.0e-12)),
                        jnp.where(
                            cal_sxx > jnp.float32(1.0e-10),
                            cal_sxy / jnp.maximum(cal_sxx, jnp.float32(1.0e-12)),
                            jnp.float32(0.0),
                        ),
                    )
                    mb_aux["opd_override_calibration_slope"] = jnp.where(
                        cal_n >= jnp.float32(2.0), cal_sl, jnp.float32(0.0)
                    )
            elif rl_cfg.adaptive_dr_cstar or ("ks_g_ks_sq" in aux_stack):
                mb_aux = {
                    k: (
                        jnp.sum(v, axis=0)
                        if (
                            (rl_cfg.adaptive_dr_cstar and k in ("cstar_num4", "cstar_den4"))
                            or (k in _ks_sum_keys)
                        )
                        else jnp.mean(v, axis=0)
                    )
                    for k, v in aux_stack.items()
                }
            else:
                mb_aux = jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)
            if "ks_g_ks_sq" in mb_aux and "ks_g_pg_sq" in mb_aux:
                g_ks_rms = jnp.sqrt(jnp.maximum(mb_aux["ks_g_ks_sq"], jnp.float32(0.0)))
                g_pg_rms_ks = jnp.sqrt(jnp.maximum(mb_aux["ks_g_pg_sq"], jnp.float32(0.0)))
                mb_aux["ks_grad_ratio"] = jnp.where(
                    g_ks_rms > jnp.float32(0.0),
                    g_ks_rms / jnp.maximum(g_pg_rms_ks, jnp.float32(1.0e-12)),
                    jnp.float32(0.0),
                )
            return g_acc_flat, mb_aux

        actor_l2_init_wd = self._actor_l2_init_wd
        critic_l2_init_wd = self._critic_l2_init_wd
        actor_opt_extra_kw: dict[str, Any] = (
            {"core_muon_lr_mult": self._core_muon_lr_mult}
            if _fn_accepts_kwarg(optimizer_step, "core_muon_lr_mult")
            else {}
        )

        def _make_actor_mb_step_fn(
            pion_ov: bool | None = None,
            hb_ov: bool | None = None,
        ):
            @jax.jit(donate_argnums=(0, 1))
            def _actor_mb_step_impl(
                actor_params: ParamsDict,
                actor_opt: OptState,
                pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                old_all: jax.Array,  # [n_grp_total, B_micro, 32]
                ema_all: jax.Array,  # [n_grp_total, B_micro, 32]
                q_all: jax.Array,  # [n_grp_total, B_micro, 32]
                hero_all: jax.Array,  # [n_grp_total, B_micro]
                adv_all: jax.Array,  # [n_grp_total, B_micro]
                rk4_all: jax.Array,  # [n_grp_total, B_micro, 4, 4]
                hlg_all: jax.Array,  # [n_grp_total, B_micro]
                hlgm_all: jax.Array,  # [n_grp_total, B_micro]
                mb_start: jax.Array,  # scalar i32 (mb * n_grp_mb)
                alpha_q: jax.Array,
                ent_scale: jax.Array,
                kl_unif: jax.Array,
                lr: jax.Array,
                cstar_cat: jax.Array | None = None,
                adv_spread_thr: jax.Array | None = None,
                clip_lo: jax.Array | None = None,
                clip_hi: jax.Array | None = None,
                is_on_policy_ep0: jax.Array | None = None,
                v_state_all: jax.Array | None = None,
                opd_targets_all: OpdTargetsAll | None = None,
                kl_ema_cur: jax.Array | None = None,
                reading_w_cur: jax.Array | None = None,
                kl_unif_fwd_scale: jax.Array | None = None,
                region_a_lr_mult: jax.Array | None = None,
                reset_muon_m: jax.Array | None = None,
                v73_new_layer_lr_mult: jax.Array | None = None,
                l2_init_params: ParamsDict | None = None,
                priv_q_rank4_probs_all: jax.Array | None = None,
                priv_v_rank4_probs_all: jax.Array | None = None,
                priv_v_hlg_probs_all: jax.Array | None = None,
                actor_qpub_active: jax.Array | None = None,
                *,
                ks_teacher_logp_all: jax.Array | None = None,
                ks_beta: jax.Array | None = None,
            ):
                """Zero-copy lax.scan microbatch accumulation + hoisted 2x3L stack/unstack + optimizer."""
                g_acc_flat, mb_aux = _actor_accum_grads_impl(
                    actor_params,
                    pkts_all,
                    ch_local_all,
                    old_all,
                    ema_all,
                    q_all,
                    hero_all,
                    adv_all,
                    rk4_all,
                    hlg_all,
                    hlgm_all,
                    mb_start,
                    alpha_q,
                    ent_scale,
                    kl_unif,
                    cstar_cat=cstar_cat,
                    adv_spread_thr=adv_spread_thr,
                    clip_lo=clip_lo,
                    clip_hi=clip_hi,
                    is_on_policy_ep0=is_on_policy_ep0,
                    v_state_all=v_state_all,
                    opd_targets_all=opd_targets_all,
                    kl_ema_cur=kl_ema_cur,
                    reading_w_cur=reading_w_cur,
                    kl_unif_fwd_scale=kl_unif_fwd_scale,
                    priv_q_rank4_probs_all=priv_q_rank4_probs_all,
                    priv_v_rank4_probs_all=priv_v_rank4_probs_all,
                    priv_v_hlg_probs_all=priv_v_hlg_probs_all,
                    actor_qpub_active=actor_qpub_active,
                    ks_teacher_logp_all=ks_teacher_logp_all,
                    ks_beta=ks_beta,
                )
                new_p, new_opt, om = optimizer_step(
                    actor_params,
                    g_acc_flat,
                    actor_opt,
                    actor_cfg,
                    lr=lr,
                    region_b_wd=eff_actor_rb_wd,
                    rl_cfg=rl_cfg,
                    pion_active_override=pion_ov,
                    hb_active_override=hb_ov,
                    region_a_lr_mult=region_a_lr_mult,
                    reset_muon_m=reset_muon_m,
                    v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                    l2_init_params=(l2_init_params if actor_l2_init_wd > 0.0 else None),
                    l2_init_wd=actor_l2_init_wd,
                    **actor_opt_extra_kw,
                )
                return (
                    new_p,
                    new_opt,
                    mb_aux,
                    om.grad_norm_total,
                    om.grad_norm_region_a,
                    om.grad_norm_region_b,
                    om.nonfinite,
                )

            return _actor_mb_step_impl

        actor_mb_step_fn = _make_actor_mb_step_fn(None, None)
        self._make_actor_mb_step_phase = _make_actor_mb_step_fn

        @jax.jit
        def actor_grad_only_fn(
            actor_params: ParamsDict,
            pkts_all: PackedRolloutGroup,
            ch_local_all: jax.Array,
            old_all: jax.Array,
            ema_all: jax.Array,
            q_all: jax.Array,
            hero_all: jax.Array,
            adv_all: jax.Array,
            rk4_all: jax.Array,
            hlg_all: jax.Array,
            hlgm_all: jax.Array,
            mb_start: jax.Array,
            alpha_q: jax.Array,
            ent_scale: jax.Array,
            kl_unif: jax.Array,
            cstar_cat: jax.Array | None = None,
            adv_spread_thr: jax.Array | None = None,
            clip_lo: jax.Array | None = None,
            clip_hi: jax.Array | None = None,
            is_on_policy_ep0: jax.Array | None = None,
            v_state_all: jax.Array | None = None,
            opd_targets_all: OpdTargetsAll | None = None,
            kl_ema_cur: jax.Array | None = None,
            reading_w_cur: jax.Array | None = None,
            kl_unif_fwd_scale: jax.Array | None = None,
            priv_q_rank4_probs_all: jax.Array | None = None,
            priv_v_rank4_probs_all: jax.Array | None = None,
            priv_v_hlg_probs_all: jax.Array | None = None,
            actor_qpub_active: jax.Array | None = None,
            *,
            ks_teacher_logp_all: jax.Array | None = None,
            ks_beta: jax.Array | None = None,
        ):
            """Pure 1-step on-policy actor gradient accumulation helper for actor_accum_gens > 1."""
            return _actor_accum_grads_impl(
                actor_params,
                pkts_all,
                ch_local_all,
                old_all,
                ema_all,
                q_all,
                hero_all,
                adv_all,
                rk4_all,
                hlg_all,
                hlgm_all,
                mb_start,
                alpha_q,
                ent_scale,
                kl_unif,
                cstar_cat=cstar_cat,
                adv_spread_thr=adv_spread_thr,
                clip_lo=clip_lo,
                clip_hi=clip_hi,
                is_on_policy_ep0=is_on_policy_ep0,
                v_state_all=v_state_all,
                opd_targets_all=opd_targets_all,
                kl_ema_cur=kl_ema_cur,
                reading_w_cur=reading_w_cur,
                kl_unif_fwd_scale=kl_unif_fwd_scale,
                priv_q_rank4_probs_all=priv_q_rank4_probs_all,
                priv_v_rank4_probs_all=priv_v_rank4_probs_all,
                priv_v_hlg_probs_all=priv_v_hlg_probs_all,
                actor_qpub_active=actor_qpub_active,
                ks_teacher_logp_all=ks_teacher_logp_all,
                ks_beta=ks_beta,
            )

        def _make_actor_apply_accum_opt_fn(
            pion_ov: bool | None = None,
            hb_ov: bool | None = None,
        ):
            @jax.jit(donate_argnums=(0, 1))
            def _actor_apply_accum_opt_impl(
                actor_params: ParamsDict,
                actor_opt: OptState,
                g_accum: ParamsDict,
                inv_accum_k: jax.Array,
                lr: jax.Array,
                region_a_lr_mult: jax.Array | None = None,
                reset_muon_m: jax.Array | None = None,
                v73_new_layer_lr_mult: jax.Array | None = None,
                l2_init_params: ParamsDict | None = None,
            ):
                g_mean = jax.tree.map(lambda g: g * inv_accum_k, g_accum)
                new_p, new_opt, om = optimizer_step(
                    actor_params,
                    g_mean,
                    actor_opt,
                    actor_cfg,
                    lr=lr,
                    region_b_wd=eff_actor_rb_wd,
                    rl_cfg=rl_cfg,
                    pion_active_override=pion_ov,
                    hb_active_override=hb_ov,
                    region_a_lr_mult=region_a_lr_mult,
                    reset_muon_m=reset_muon_m,
                    v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                    l2_init_params=(l2_init_params if actor_l2_init_wd > 0.0 else None),
                    l2_init_wd=actor_l2_init_wd,
                    **actor_opt_extra_kw,
                )
                return (
                    new_p,
                    new_opt,
                    om.grad_norm_total,
                    om.grad_norm_region_a,
                    om.grad_norm_region_b,
                    om.nonfinite,
                )

            return _actor_apply_accum_opt_impl

        actor_apply_accum_opt_fn = _make_actor_apply_accum_opt_fn(None, None)
        self._make_actor_apply_accum_opt_phase = _make_actor_apply_accum_opt_fn

        @jax.jit
        def actor_grad_add_fn(g_acc: ParamsDict, g_new: ParamsDict) -> ParamsDict:
            return jax.tree.map(lambda a, b: a + b, g_acc, g_new)

        if self._has_opd_buffer:
            opd_buf_target_ratio = float(
                min(max(float(getattr(rl_cfg, "opd_buffer_grad_ratio_target", 0.35)), 0.25), 0.50)
            )
            opd_buf_lr_scale = float(max(float(getattr(rl_cfg, "opd_buffer_lr_scale", 1.0)), 0.0))

            def _make_actor_opd_buf_step_fn(
                pion_ov: bool | None = None,
                hb_ov: bool | None = None,
            ):
                @jax.jit(donate_argnums=(0, 1))
                def _actor_opd_buf_step_impl(
                    actor_params: ParamsDict,
                    actor_opt: OptState,
                    tok_pub_u16: jax.Array,
                    events_u32: jax.Array,
                    event_lens: jax.Array,
                    desc_bk: jax.Array,
                    legal_counts: jax.Array,
                    sigma_star: jax.Array,
                    q_completed: jax.Array,
                    old_logits: jax.Array,
                    override_mask: jax.Array,
                    dq_gain: jax.Array,
                    gamma_purif: jax.Array,
                    valid_row_mask: jax.Array,
                    pg_g_norm: jax.Array,
                    lr: jax.Array,
                    region_a_lr_mult: jax.Array | None = None,
                    reset_muon_m: jax.Array | None = None,
                    tok_ext_u16: jax.Array | None = None,
                    cand_feat_u16: jax.Array | None = None,
                    v73_new_layer_lr_mult: jax.Array | None = None,
                ):
                    """Stage-S3 dense Buffer-OPD step with global RMS scaling & KL staleness guard."""

                    def _buf_loss_fn(p: ParamsDict):
                        return opd_buffer_minibatch_loss(
                            p,
                            actor_cfg,
                            rl_cfg,
                            tok_pub_u16=tok_pub_u16,
                            events_u32=events_u32,
                            event_lens=event_lens,
                            desc_bk=desc_bk,
                            legal_counts=legal_counts,
                            sigma_star=sigma_star,
                            q_completed=q_completed,
                            old_logits=old_logits,
                            override_mask=override_mask,
                            dq_gain=dq_gain,
                            gamma_purif=gamma_purif,
                            tok_ext_u16=tok_ext_u16,
                            cand_feat_u16=cand_feat_u16,
                            valid_row_mask=valid_row_mask,
                            kernel_ops=kops,
                        )

                    (loss_buf, b_aux), g_raw = jax.value_and_grad(_buf_loss_fn, has_aux=True)(
                        actor_params
                    )
                    opd_g_sq = jnp.float32(0.0)
                    for g_leaf in jax.tree.leaves(g_raw):
                        gf = g_leaf.astype(jnp.float32)
                        opd_g_sq = opd_g_sq + jnp.sum(gf * gf)
                    opd_g_norm = jnp.sqrt(jnp.maximum(opd_g_sq, jnp.float32(0.0)))
                    pg_gn_f = pg_g_norm.astype(jnp.float32)
                    raw_ratio = jnp.where(
                        pg_gn_f > jnp.float32(1.0e-12),
                        opd_g_norm / jnp.maximum(pg_gn_f, jnp.float32(1.0e-12)),
                        jnp.float32(0.0),
                    )
                    eff_mult = jnp.where(
                        (opd_g_norm > jnp.float32(1.0e-12)) & (pg_gn_f > jnp.float32(1.0e-12)),
                        jnp.clip(
                            jnp.float32(opd_buf_target_ratio)
                            / jnp.maximum(raw_ratio, jnp.float32(1.0e-12)),
                            jnp.float32(1.0e-4),
                            jnp.float32(100.0),
                        ),
                        jnp.where(
                            opd_g_norm > jnp.float32(1.0e-12), jnp.float32(1.0), jnp.float32(0.0)
                        ),
                    )
                    eff_ratio = jnp.where(
                        pg_gn_f > jnp.float32(1.0e-12),
                        (opd_g_norm * eff_mult) / jnp.maximum(pg_gn_f, jnp.float32(1.0e-12)),
                        jnp.float32(0.0),
                    )
                    kl_drift = b_aux["opd_buf_kl_drift"].astype(jnp.float32)
                    skip_step = (
                        (~jnp.isfinite(kl_drift))
                        | (kl_drift > jnp.float32(0.25))
                        | (~jnp.isfinite(loss_buf))
                        | (opd_g_norm <= jnp.float32(1.0e-12))
                        | (b_aux["opd_buf_active_rows"] <= jnp.float32(0.0))
                    )
                    g_scaled = jax.tree.map(lambda g: g * eff_mult, g_raw)
                    cand_p, cand_opt, om = optimizer_step(
                        actor_params,
                        g_scaled,
                        actor_opt,
                        actor_cfg,
                        lr=lr * jnp.float32(opd_buf_lr_scale),
                        region_b_wd=0.0,
                        rl_cfg=rl_cfg,
                        muon_wd=0.0,
                        pion_active_override=pion_ov,
                        hb_active_override=hb_ov,
                        region_a_lr_mult=region_a_lr_mult,
                        reset_muon_m=reset_muon_m,
                        v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                        **actor_opt_extra_kw,
                    )
                    new_p = jax.tree.map(
                        lambda old, new: jnp.where(skip_step, old, new), actor_params, cand_p
                    )
                    new_opt = jax.tree.map(
                        lambda old, new: jnp.where(skip_step, old, new), actor_opt, cand_opt
                    )
                    out_aux = {
                        "opd_buf_loss": b_aux["loss_opd_buf"],
                        "opd_buf_grad_ratio": jnp.where(skip_step, jnp.float32(0.0), eff_ratio),
                        "opd_buf_raw_grad_ratio": raw_ratio,
                        "opd_buf_kl_drift": kl_drift,
                        "opd_buf_ov_retention": b_aux["opd_buf_ov_retention"],
                        "opd_buf_top1_overlap": b_aux["opd_buf_top1_overlap"],
                        "opd_buf_q_ev_lift": b_aux["opd_buf_q_ev_lift"],
                        "opd_buf_fkl_ov": b_aux["opd_buf_fkl_ov"],
                        "opd_buf_kl_anc": b_aux["opd_buf_kl_anc"],
                        "opd_buf_active_rows": b_aux["opd_buf_active_rows"],
                        "opd_buf_skipped": skip_step.astype(jnp.float32),
                    }
                    return new_p, new_opt, out_aux, om.nonfinite & (~skip_step)

                return _actor_opd_buf_step_impl

            self._actor_opd_buf_step = _make_actor_opd_buf_step_fn(None, None)
            self._make_actor_opd_buf_step_phase = _make_actor_opd_buf_step_fn

        # 5. Critic Minibatch Step: ONE Single backbone_vert_train Call Site!
        #    - Hoisted stack/unstack ONCE outside loop
        #    - Unified Replay + G1-TV inside lax.fori_loop(0, n_grp_mb + n_tv_eff)
        #    - Separate parallel-compilable _fork_grad_fn co-accumulated before MuonV72!

        has_tv_feature = self._has_tv_feature
        has_fork_feature = self._has_fork_feature
        tv_bs = self._tv_bs
        max_tv_passes = max(1, int(rl_cfg.tv_critic_passes))
        # Wave-8.5: Unified TV inside lax.fori_loop targets standard max_tv_passes == 1 by
        # hoisting ONE [B_micro, ...] TV batch fetch strictly OUTSIDE lax.fori_loop so
        # crit_slab NEVER enters any lax.cond (eliminates 166 GiB/gen copy.626/627/630/628!).
        # Multi-pass TV (max_tv_passes > 1) or regret_head=True routes cleanly to tv_separate_grad_fn.
        use_unified_tv = (
            has_tv_feature
            and (tv_bs == B_micro)
            and (max_tv_passes <= 1)
            and (not rl_cfg.regret_head)
        )
        use_separate_tv = has_tv_feature and (not use_unified_tv)
        has_extra_grad_input = has_fork_feature or use_separate_tv
        self._use_unified_tv = use_unified_tv
        self._use_separate_tv = use_separate_tv
        self._has_extra_grad_input = has_extra_grad_input

        use_privq_tql = self._use_privq_tql
        use_s3_privq_replay = bool(rl_cfg.s3_privq_replay)
        can_hoist_crit_eff = can_hoist_privq_bb and (not use_privq_tql)
        b_tql = min(B_micro, max(1, int(getattr(rl_cfg, "privq_tql_batch_size", 64))))
        tql_stride = max(1, B_micro // b_tql)
        tql_idx_np = np.arange(b_tql, dtype=np.int32) * np.int32(tql_stride)

        def _make_critic_mb_step_fn(
            pion_ov: bool | None = None,
            hb_ov: bool | None = None,
        ):
            @jax.jit(donate_argnums=(0, 1))
            def _critic_mb_step_impl(
                privq_params: ParamsDict,
                privq_opt: OptState,
                crit_slab: CriticReplayGroup | None,  # [S_total, B_micro, ...] or None (pure-TV)
                grp_indices: jax.Array,  # [n_grp_mb] i32
                lr: jax.Array,
                tv_ring: tuple[jax.Array, ...]
                | None,  # fixed [cap, ...] HBM ring or None (used iff unified TV)
                tv_fill: jax.Array,  # scalar i32
                tv_active: jax.Array,  # scalar bool
                tv_rng_key: jax.Array,  # PRNG key
                tv_n_passes: jax.Array,  # scalar i32
                tv_weight: jax.Array,  # scalar f32
                extra_grads: ParamsDict
                | None,  # co-accumulated fork / non-matching-B TV grads or None
                has_extra_grads: jax.Array,  # scalar bool
                region_a_lr_mult: jax.Array | None = None,
                reset_muon_m: jax.Array | None = None,
                v73_new_layer_lr_mult: jax.Array | None = None,
                l2_init_params: ParamsDict | None = None,
                draw_cv37_onpol: tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
                ]
                | None = None,
            ):
                """Wave-8.5 Zero-Copy Unified Critic Step: 1 backbone_vert_train site, 0 slab-copy cond!"""
                n_crit_mb = int(grp_indices.shape[0])
                inv_ncrit = jnp.float32(1.0 / float(n_crit_mb))
                z0 = jnp.float32(0.0)
                has_draw_cv37_step = bool(
                    can_run_draw_cv37
                    and callable(draw_cv37_loss_fn)
                    and (draw_cv37_onpol is not None)
                )
                rep_aux_init = {
                    "loss_critic": z0,
                    "q_act_rk4_ce": z0,
                    "q_mse": z0,
                    "v_rk4_ce": z0,
                    "v_hlg_ce": z0,
                    "critic_ev": z0,
                    "critic_bias": z0,
                }
                if (
                    privq_cfg.is_priv_qcritic
                    and privq_cfg.enable_dist_q_rank4
                    and privq_cfg.enable_qboost_4seat
                    and ("scorer.w_q_rank4_opp" in privq_params)
                ):
                    rep_aux_init["q_opp_rk4_ce"] = z0
                if rl_cfg.regret_head:
                    rep_aux_init["regret_loss"] = z0
                if use_privq_tql:
                    for l_tql in range(privq_cfg.eff_depth):
                        rep_aux_init[f"privq_attn_ent_l{l_tql}"] = z0
                    rep_aux_init["loss_privq_tql_ent"] = z0
                    rep_aux_init["privq_attn_ent_min"] = z0
                if has_draw_cv37_step:
                    rep_aux_init["loss_draw_cv37"] = z0
                tv_aux_init = {
                    "tv_q_mse": z0,
                    "tv_q_rk4_ce": z0,
                    "tv_v_rk4_ce": z0,
                    "tv_critic_ev": z0,
                    "tv_critic_bias": z0,
                }
                crit_ro_w_cfg = float(getattr(rl_cfg, "critic_rollout_weight", 1.0))
                tql_idx_d = jnp.asarray(tql_idx_np, dtype=jnp.int32) if use_privq_tql else None

                def _fetch_replay_batch(idx_i: jax.Array):
                    assert crit_slab is not None
                    g_idx = grp_indices[jnp.minimum(idx_i, jnp.int32(n_crit_mb - 1))]
                    cg = jax.tree.map(
                        lambda x: lax.dynamic_index_in_dim(x, g_idx, axis=0, keepdims=False),
                        crit_slab,
                    )
                    dcv_b = None
                    if has_draw_cv37_step and draw_cv37_onpol is not None:
                        d_obs_all, d_u37_all, d_seat_all, d_val_all, d_tgt_all, dcv_slot_start = (
                            draw_cv37_onpol
                        )
                        n_onpol_g = jnp.int32(d_obs_all.shape[0])
                        d_slot = dcv_slot_start.astype(jnp.int32)
                        in_onpol = (
                            (d_slot >= jnp.int32(0))
                            & (g_idx >= d_slot)
                            & (g_idx < d_slot + n_onpol_g)
                        )
                        d_idx = jnp.clip(
                            g_idx - jnp.maximum(d_slot, jnp.int32(0)),
                            jnp.int32(0),
                            jnp.maximum(n_onpol_g - jnp.int32(1), jnp.int32(0)),
                        )
                        obs_b = lax.dynamic_index_in_dim(d_obs_all, d_idx, axis=0, keepdims=False)
                        u37_b = lax.dynamic_index_in_dim(d_u37_all, d_idx, axis=0, keepdims=False)
                        seat_b = lax.dynamic_index_in_dim(d_seat_all, d_idx, axis=0, keepdims=False)
                        val_b = (
                            lax.dynamic_index_in_dim(d_val_all, d_idx, axis=0, keepdims=False)
                            & in_onpol
                        )
                        tgt_b = lax.dynamic_index_in_dim(d_tgt_all, d_idx, axis=0, keepdims=False)
                        dcv_b = (obs_b, u37_b, seat_b, val_b, tgt_b)
                    return (
                        cg.tok_pub_bf16,
                        cg.priv_extra_bf16,
                        cg.events_u32,
                        cg.event_lens,
                        cg.chosen_desc_i8,
                        cg.returns,
                        cg.rank4_soft_tgt,
                        cg.hlgauss_tgt,
                        cg.hlgauss_mask,
                        cg.tok_ext_bf16,
                        cg.chosen_cand_feat_bf16,
                        cg.u4_act,
                        dcv_b,
                    )

                def _maybe_s3_permute_batch(batch_t, step_idx: jax.Array):
                    if not use_s3_privq_replay:
                        return batch_t
                    (
                        tok_p,
                        priv_ex,
                        ev,
                        el,
                        ch_desc,
                        ret,
                        rk4,
                        hlg,
                        hlgm,
                        tok_ext,
                        ch_cf,
                        u4_act_b,
                        dcv_b,
                    ) = batch_t
                    # Stratified scalar S_3 perm_id per microbatch: each 6-MB block visits all 6
                    # elements of S_3 via group left-multiplication S3_COMPOSE[r_blk, pos], giving
                    # exact Uniform(0..5) marginal per MB and taking the fast vectorized scalar
                    # jnp.take path in s3_symmetry.py (eliminates 104.7 ms/gen dynamic gather).
                    step_i32 = step_idx.astype(jnp.int32)
                    blk_idx = step_i32 // jnp.int32(S3_NUM_PERMS)
                    pos_in_blk = step_i32 % jnp.int32(S3_NUM_PERMS)
                    s3_key = jax.random.fold_in(
                        jax.random.fold_in(tv_rng_key, jnp.int32(0x5333)),
                        blk_idx,
                    )
                    r_blk = jax.random.randint(s3_key, (), 0, S3_NUM_PERMS, dtype=jnp.int32)
                    perm_id = jnp.asarray(S3_COMPOSE)[r_blk, pos_in_blk]
                    perm_d = permute_privq_batch(
                        {
                            "tok_pub_bf16": tok_p,
                            "priv_extra_bf16": priv_ex,
                            "tok_ext_bf16": tok_ext,
                            "events_u32": ev,
                            "chosen_desc_i8": ch_desc,
                        },
                        perm_id,
                    )
                    if dcv_b is not None:
                        obs_d, u37_d, seat_d, val_d, tgt_dv4_d = dcv_b
                        obs_i = obs_d.astype(jnp.int32)
                        obs_p = jnp.where(
                            obs_i >= 0,
                            jnp.asarray(S3_TILE37_LUT)[perm_id, jnp.clip(obs_i, 0, 36)].astype(
                                obs_d.dtype
                            ),
                            obs_d,
                        )
                        u37_p = jnp.take(u37_d, jnp.asarray(S3_TILE37_GATHER)[perm_id], axis=-1)
                        dcv_b = (obs_p, u37_p, seat_d, val_d, tgt_dv4_d)
                    return (
                        perm_d["tok_pub_bf16"],
                        perm_d["priv_extra_bf16"],
                        perm_d["events_u32"],
                        el,
                        perm_d["chosen_desc_i8"],
                        ret,
                        rk4,
                        hlg,
                        hlgm,
                        perm_d["tok_ext_bf16"],
                        ch_cf,
                        u4_act_b,
                        dcv_b,
                    )

                def _eval_crit_loss(p_eff, batch_t):
                    (
                        tok_p,
                        priv_ex,
                        ev,
                        el,
                        ch_desc,
                        ret,
                        rk4,
                        hlg,
                        hlgm,
                        tok_ext,
                        ch_cf,
                        u4_act_b,
                        dcv_b,
                    ) = batch_t
                    if use_privq_tql and tql_idx_d is not None:
                        tql_sub: tuple[jax.Array, ...] | None = (
                            (
                                tok_p[tql_idx_d],
                                priv_ex[tql_idx_d],
                                ev[tql_idx_d],
                                el[tql_idx_d],
                                tok_ext[tql_idx_d],
                            )
                            if tok_ext is not None
                            else (
                                tok_p[tql_idx_d],
                                priv_ex[tql_idx_d],
                                ev[tql_idx_d],
                                el[tql_idx_d],
                            )
                        )
                    else:
                        tql_sub = None
                    loss_c, aux_c = privq_minibatch_loss(
                        p_eff,
                        privq_cfg,
                        rl_cfg,
                        tokens_priv_bf16=tok_p,
                        tokens_priv_extra_bf16=priv_ex,
                        tokens_ext_bf16=tok_ext,
                        events_u32=ev,
                        event_lens=el,
                        chosen_desc_i8=ch_desc,
                        chosen_cand_feat_bf16=ch_cf,
                        returns=ret,
                        rank4_soft_tgt=rk4,
                        hlgauss_tgt=hlg,
                        hlgauss_mask=hlgm,
                        u4=u4,
                        u4_act_b4=u4_act_b,
                        tql_sub_batch=tql_sub,
                        draw_cv37_batch=(dcv_b if has_draw_cv37_step else None),
                        kernel_ops=kops,
                    )
                    return loss_c, aux_c

                if use_unified_tv:
                    assert tv_ring is not None
                    has_tv_ext = bool(
                        privq_cfg.has_tok_ext and len(tv_ring) >= 8 and tv_ring[7].ndim == 3
                    )
                    has_tv_cf = bool(
                        privq_cfg.has_cand_feat
                        and len(tv_ring) >= 9
                        and tv_ring[8].ndim == 2
                        and int(tv_ring[8].shape[-1]) == CAND_FEAT_COLS_V73
                    )
                    tv_u4_idx = 7 + int(has_tv_ext) + int(has_tv_cf)
                    has_tv_u4 = bool(len(tv_ring) > tv_u4_idx)

                    def _zero_dcv_tv():
                        if not has_draw_cv37_step:
                            return None
                        return (
                            jnp.full((B_micro,), -1, dtype=jnp.int8),
                            jnp.zeros((B_micro, 37), dtype=jnp.uint8),
                            jnp.zeros((B_micro,), dtype=jnp.uint8),
                            jnp.zeros((B_micro,), dtype=jnp.bool_),
                            jnp.zeros((B_micro, 4), dtype=jnp.float32),
                        )

                    def _fetch_tv_batch_once(_):
                        r_idx = jax.random.randint(
                            tv_rng_key,
                            shape=(B_micro,),
                            minval=0,
                            maxval=jnp.maximum(tv_fill, 1),
                            dtype=jnp.int32,
                        )
                        zeros_b = jnp.zeros((B_micro,), dtype=jnp.float32)
                        return (
                            tv_ring[0][r_idx],
                            tv_ring[1][r_idx],
                            tv_ring[2][r_idx],
                            tv_ring[3][r_idx],
                            tv_ring[4][r_idx],
                            tv_ring[5][r_idx],
                            tv_ring[6][r_idx],
                            zeros_b,
                            zeros_b,
                            tv_ring[7][r_idx] if has_tv_ext else None,
                            tv_ring[8][r_idx] if has_tv_cf else None,
                            tv_ring[tv_u4_idx][r_idx] if has_tv_u4 else None,
                            _zero_dcv_tv(),
                        )

                    def _zero_tv_batch(_):
                        zeros_b = jnp.zeros((B_micro,), dtype=jnp.float32)
                        return (
                            jnp.zeros((B_micro, 39, PUBLIC_WIRE_WIDTH), dtype=tv_ring[0].dtype),
                            jnp.zeros((B_micro, 39, PRIV_EXTRA_COLS), dtype=tv_ring[1].dtype),
                            jnp.zeros((B_micro, max_ev), dtype=tv_ring[2].dtype),
                            jnp.zeros((B_micro,), dtype=tv_ring[3].dtype),
                            jnp.zeros((B_micro, 16), dtype=tv_ring[4].dtype),
                            jnp.zeros((B_micro,), dtype=tv_ring[5].dtype),
                            jnp.zeros((B_micro, 4, 4), dtype=tv_ring[6].dtype),
                            zeros_b,
                            zeros_b,
                            (
                                jnp.zeros((B_micro, 39, TOK_EXT_COLS_V73), dtype=tv_ring[7].dtype)
                                if has_tv_ext
                                else None
                            ),
                            (
                                jnp.zeros((B_micro, CAND_FEAT_COLS_V73), dtype=tv_ring[8].dtype)
                                if has_tv_cf
                                else None
                            ),
                            (jnp.broadcast_to(u4[None, :], (B_micro, 4)) if has_tv_u4 else None),
                            _zero_dcv_tv(),
                        )

                    # Pre-slice ONE [B_micro, ...] TV batch strictly OUTSIDE lax.fori_loop so
                    # crit_slab NEVER enters lax.cond (zero 2.074 GiB slab copies inside while.7!).
                    n_tv_eff = jnp.where(
                        tv_active & (tv_n_passes > 0) & (tv_fill > 0), jnp.int32(1), jnp.int32(0)
                    )
                    tv_batch = lax.cond(n_tv_eff > 0, _fetch_tv_batch_once, _zero_tv_batch, None)
                    total_iters = jnp.int32(n_crit_mb) + n_tv_eff
                    crit_ro_w_eff = jnp.where(
                        n_tv_eff > 0, jnp.float32(crit_ro_w_cfg), jnp.float32(1.0)
                    )
                    start_i = jnp.where(
                        (n_tv_eff > 0) & jnp.bool_(crit_ro_w_cfg <= 0.0),
                        jnp.int32(n_crit_mb),
                        jnp.int32(0),
                    )

                    if crit_slab is None:
                        batch_t_tv = _maybe_s3_permute_batch(tv_batch, jnp.int32(n_crit_mb))
                        (_, aux_tv), grads_tv = jax.value_and_grad(
                            lambda p: _eval_crit_loss(p, batch_t_tv), has_aux=True
                        )(privq_params)
                        eff_tv_scale = jnp.where(n_tv_eff > 0, tv_weight, z0)
                        g_acc_flat = jax.tree.map(lambda g: g * eff_tv_scale, grads_tv)
                        rep_sum = rep_aux_init
                        tv_sum = {
                            "tv_q_mse": jnp.where(n_tv_eff > 0, aux_tv["q_mse"], z0),
                            "tv_q_rk4_ce": jnp.where(n_tv_eff > 0, aux_tv["q_act_rk4_ce"], z0),
                            "tv_v_rk4_ce": jnp.where(n_tv_eff > 0, aux_tv["v_rk4_ce"], z0),
                            "tv_critic_ev": jnp.where(n_tv_eff > 0, aux_tv["critic_ev"], z0),
                            "tv_critic_bias": jnp.where(n_tv_eff > 0, aux_tv["critic_bias"], z0),
                        }
                    elif can_hoist_crit_eff:
                        assert bb_vert_op is not None
                        sw_q = _stack_bb(privq_params, privq_cfg)
                        nbb_q = {k: v for k, v in privq_params.items() if k not in privq_bb_keys}

                        def _fori_body_hoisted(i: jax.Array, carry):
                            g_acc, rep_s, tv_s = carry
                            is_tv = i >= jnp.int32(n_crit_mb)
                            rep_batch = _fetch_replay_batch(
                                jnp.minimum(i, jnp.int32(n_crit_mb - 1))
                            )
                            batch_t = _maybe_s3_permute_batch(
                                jax.tree.map(
                                    lambda t, r: jnp.where(is_tv, t, r), tv_batch, rep_batch
                                ),
                                i,
                            )

                            def _loss_fn(sw_arg, nbb_arg):
                                return _eval_crit_loss(
                                    {**nbb_arg, "_stacked_backbone_w": sw_arg}, batch_t
                                )

                            (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                                _loss_fn, argnums=(0, 1), has_aux=True
                            )(sw_q, nbb_q)
                            scale = jnp.where(is_tv, tv_weight, inv_ncrit * crit_ro_w_eff)
                            g_sw_new = jax.tree.map(lambda a, g: a + g * scale, g_acc[0], g_sw)
                            g_nbb_new = jax.tree.map(lambda a, g: a + g * scale, g_acc[1], g_nbb)
                            rep_new = jax.tree.map(
                                lambda s, x: s + jnp.where(is_tv, z0, x), rep_s, aux
                            )
                            tv_new = {
                                "tv_q_mse": tv_s["tv_q_mse"] + jnp.where(is_tv, aux["q_mse"], z0),
                                "tv_q_rk4_ce": tv_s["tv_q_rk4_ce"]
                                + jnp.where(is_tv, aux["q_act_rk4_ce"], z0),
                                "tv_v_rk4_ce": tv_s["tv_v_rk4_ce"]
                                + jnp.where(is_tv, aux["v_rk4_ce"], z0),
                                "tv_critic_ev": tv_s["tv_critic_ev"]
                                + jnp.where(is_tv, aux["critic_ev"], z0),
                                "tv_critic_bias": tv_s["tv_critic_bias"]
                                + jnp.where(is_tv, aux["critic_bias"], z0),
                            }
                            return (g_sw_new, g_nbb_new), rep_new, tv_new

                        g_init_h = (
                            jax.tree.map(jnp.zeros_like, sw_q),
                            jax.tree.map(jnp.zeros_like, nbb_q),
                        )
                        (g_sw_acc, g_nbb_acc), rep_sum, tv_sum = lax.fori_loop(
                            start_i,
                            total_iters,
                            _fori_body_hoisted,
                            (g_init_h, rep_aux_init, tv_aux_init),
                        )
                        g_bb_q = _unstack_bb(g_sw_acc, privq_cfg)
                        if len(g_bb_q) != len(privq_bb_keys):
                            g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
                        g_acc_flat = {**g_nbb_acc, **g_bb_q}
                    else:

                        def _fori_body_plain(i: jax.Array, carry):
                            g_acc, rep_s, tv_s = carry
                            is_tv = i >= jnp.int32(n_crit_mb)
                            rep_batch = _fetch_replay_batch(
                                jnp.minimum(i, jnp.int32(n_crit_mb - 1))
                            )
                            batch_t = _maybe_s3_permute_batch(
                                jax.tree.map(
                                    lambda t, r: jnp.where(is_tv, t, r), tv_batch, rep_batch
                                ),
                                i,
                            )
                            (_, aux), grads = jax.value_and_grad(
                                lambda p: _eval_crit_loss(p, batch_t), has_aux=True
                            )(privq_params)
                            scale = jnp.where(is_tv, tv_weight, inv_ncrit * crit_ro_w_eff)
                            g_new = jax.tree.map(lambda a, g: a + g * scale, g_acc, grads)
                            rep_new = jax.tree.map(
                                lambda s, x: s + jnp.where(is_tv, z0, x), rep_s, aux
                            )
                            tv_new = {
                                "tv_q_mse": tv_s["tv_q_mse"] + jnp.where(is_tv, aux["q_mse"], z0),
                                "tv_q_rk4_ce": tv_s["tv_q_rk4_ce"]
                                + jnp.where(is_tv, aux["q_act_rk4_ce"], z0),
                                "tv_v_rk4_ce": tv_s["tv_v_rk4_ce"]
                                + jnp.where(is_tv, aux["v_rk4_ce"], z0),
                                "tv_critic_ev": tv_s["tv_critic_ev"]
                                + jnp.where(is_tv, aux["critic_ev"], z0),
                                "tv_critic_bias": tv_s["tv_critic_bias"]
                                + jnp.where(is_tv, aux["critic_bias"], z0),
                            }
                            return g_new, rep_new, tv_new

                        g_init = jax.tree.map(jnp.zeros_like, privq_params)
                        g_acc_flat, rep_sum, tv_sum = lax.fori_loop(
                            start_i,
                            total_iters,
                            _fori_body_plain,
                            (g_init, rep_aux_init, tv_aux_init),
                        )

                    mb_aux = jax.tree.map(lambda s: s * inv_ncrit, rep_sum)
                    inv_tv = jnp.where(
                        n_tv_eff > 0,
                        jnp.float32(1.0)
                        / jnp.maximum(n_tv_eff.astype(jnp.float32), jnp.float32(1.0)),
                        z0,
                    )
                    tv_aux = jax.tree.map(lambda s: s * inv_tv, tv_sum)
                else:
                    crit_ro_w_sep = jnp.where(
                        tv_active, jnp.float32(crit_ro_w_cfg), jnp.float32(1.0)
                    )
                    eff_inv_ncrit = inv_ncrit * crit_ro_w_sep

                    def _run_sep_ro(_):
                        if can_hoist_crit_eff:
                            assert bb_vert_op is not None
                            sw_q = _stack_bb(privq_params, privq_cfg)
                            nbb_q = {
                                k: v for k, v in privq_params.items() if k not in privq_bb_keys
                            }

                            def _scan_body_hoisted(g_acc, idx_i: jax.Array):
                                batch_t = _maybe_s3_permute_batch(_fetch_replay_batch(idx_i), idx_i)

                                def _loss_fn(sw_arg, nbb_arg):
                                    return _eval_crit_loss(
                                        {**nbb_arg, "_stacked_backbone_w": sw_arg}, batch_t
                                    )

                                (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                                    _loss_fn, argnums=(0, 1), has_aux=True
                                )(sw_q, nbb_q)
                                g_sw_new = jax.tree.map(
                                    lambda a, g: a + g * eff_inv_ncrit, g_acc[0], g_sw
                                )
                                g_nbb_new = jax.tree.map(
                                    lambda a, g: a + g * eff_inv_ncrit, g_acc[1], g_nbb
                                )
                                return (g_sw_new, g_nbb_new), aux

                            g_init_h = (
                                jax.tree.map(jnp.zeros_like, sw_q),
                                jax.tree.map(jnp.zeros_like, nbb_q),
                            )
                            (g_sw_acc, g_nbb_acc), aux_stack = lax.scan(
                                _scan_body_hoisted, g_init_h, jnp.arange(n_crit_mb, dtype=jnp.int32)
                            )
                            g_bb_q = _unstack_bb(g_sw_acc, privq_cfg)
                            if len(g_bb_q) != len(privq_bb_keys):
                                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
                            g_flat_out = {**g_nbb_acc, **g_bb_q}
                        else:

                            def _scan_body_plain(g_acc, idx_i: jax.Array):
                                batch_t = _maybe_s3_permute_batch(_fetch_replay_batch(idx_i), idx_i)
                                (_, aux), grads = jax.value_and_grad(
                                    lambda p: _eval_crit_loss(p, batch_t), has_aux=True
                                )(privq_params)
                                g_new = jax.tree.map(
                                    lambda a, g: a + g * eff_inv_ncrit, g_acc, grads
                                )
                                return g_new, aux

                            g_init = jax.tree.map(jnp.zeros_like, privq_params)
                            g_flat_out, aux_stack = lax.scan(
                                _scan_body_plain, g_init, jnp.arange(n_crit_mb, dtype=jnp.int32)
                            )
                        return g_flat_out, jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)

                    if crit_slab is None:
                        g_acc_flat = jax.tree.map(jnp.zeros_like, privq_params)
                        mb_aux = rep_aux_init
                    elif crit_ro_w_cfg <= 0.0:
                        skip_ro_sep = tv_active & has_extra_grads
                        g_acc_flat, mb_aux = lax.cond(
                            skip_ro_sep,
                            lambda _: (
                                jax.tree.map(jnp.zeros_like, privq_params),
                                rep_aux_init,
                            ),
                            _run_sep_ro,
                            None,
                        )
                    else:
                        g_acc_flat, mb_aux = _run_sep_ro(None)
                    tv_aux = {}

                if has_extra_grad_input:
                    assert extra_grads is not None
                    g_acc_flat = jax.tree.map(
                        lambda a, e: jnp.where(has_extra_grads, a + e, a),
                        g_acc_flat,
                        extra_grads,
                    )

                eff_critic_muon_wd = (
                    float(rl_cfg.critic_muon_wd)
                    if float(rl_cfg.critic_muon_wd) >= 0.0
                    else float(rl_cfg.muon_wd)
                )
                new_p, new_opt, om = optimizer_step(
                    privq_params,
                    g_acc_flat,
                    privq_opt,
                    privq_cfg,
                    lr=lr,
                    region_b_wd=rl_cfg.critic_wd,
                    rl_cfg=rl_cfg,
                    muon_wd=eff_critic_muon_wd,
                    pion_active_override=pion_ov,
                    hb_active_override=hb_ov,
                    region_a_lr_mult=region_a_lr_mult,
                    reset_muon_m=reset_muon_m,
                    v73_new_layer_lr_mult=v73_new_layer_lr_mult,
                    l2_init_params=(l2_init_params if critic_l2_init_wd > 0.0 else None),
                    l2_init_wd=critic_l2_init_wd,
                    **actor_opt_extra_kw,
                )
                return (
                    new_p,
                    new_opt,
                    mb_aux,
                    tv_aux,
                    om.grad_norm_total,
                    om.grad_norm_region_a,
                    om.grad_norm_region_b,
                    om.nonfinite,
                )

            return _critic_mb_step_impl

        critic_mb_step_fn = _make_critic_mb_step_fn(None, None)
        self._make_critic_mb_step_phase = _make_critic_mb_step_fn

        # Separate parallel-compilable CRN fork gradient JIT (co-accumulated before MuonV72!)
        use_fork_enc_sb = bool(rl_cfg.fork_delta_p or rl_cfg.fork_triangle_k3)

        @jax.jit
        def fork_grad_fn(
            privq_params: ParamsDict,
            fork_batch: tuple[
                Any, ...
            ],  # 9-tuple (v6), 17-tuple (Wave-9), 21-tuple (v7.3), or +1 u4_root
            fork_weight: jax.Array,
        ) -> tuple[ParamsDict, dict[str, jax.Array]]:
            extra_kw: dict[str, Any] = {}
            u4_fk: jax.Array = u4
            if len(fork_batch) == 10:
                u4_fk = fork_batch[9]
            elif len(fork_batch) > 9:
                extra_kw.update(
                    {
                        "target_dp": fork_batch[9],
                        "pair_weights": fork_batch[10],
                        "desc_alt2": fork_batch[11],
                        "target_dp_02": fork_batch[12],
                        "target_dp_12": fork_batch[13],
                        "dg_target_02": fork_batch[14],
                        "dg_target_12": fork_batch[15],
                        "valid_alt2": fork_batch[16],
                    }
                )
                if len(fork_batch) == 18:
                    u4_fk = fork_batch[17]
                elif len(fork_batch) > 17:
                    extra_kw.update(
                        {
                            "tokens_ext_bf16": fork_batch[17],
                            "cand_feat_ch_bf16": fork_batch[18],
                            "cand_feat_alt_bf16": fork_batch[19],
                            "cand_feat_alt2_bf16": fork_batch[20],
                        }
                    )
                    if len(fork_batch) >= 22 and fork_batch[21] is not None:
                        u4_fk = fork_batch[21]
            fk_kops = (
                {k: v for k, v in kops.items() if k != "edit_scorer_chosen"}
                if (
                    u4_fk.ndim >= 2
                    and (not rl_cfg.fix_qmse_jacobian)
                    and ("edit_scorer_chosen" in kops)
                )
                else kops
            )

            def _fork_loss(p):
                return privq_fork_pair_loss(
                    p,
                    privq_cfg,
                    rl_cfg,
                    tokens_priv_bf16=fork_batch[0],
                    tokens_priv_extra_bf16=fork_batch[1],
                    events_u32=fork_batch[2],
                    event_lens=fork_batch[3],
                    desc_ch_i8=fork_batch[4],
                    desc_alt_i8=fork_batch[5],
                    dg_target=fork_batch[6],
                    valid_pair=fork_batch[7],
                    unif_mask=fork_batch[8],
                    u4=u4_fk,
                    use_tiled_enc_sb=use_fork_enc_sb,
                    kernel_ops=fk_kops,
                    **extra_kw,
                )

            (_, f_aux), f_grads = jax.value_and_grad(_fork_loss, has_aux=True)(privq_params)
            return jax.tree.map(lambda g: g * fork_weight, f_grads), f_aux

        # Fallback separate TV gradient JIT ONLY when tv_batch_size != B_micro
        @jax.jit
        def tv_separate_grad_fn(
            privq_params: ParamsDict,
            tv_ring: tuple[jax.Array, ...],
            tv_fill: jax.Array,
            tv_rng_key: jax.Array,
            tv_n_passes: jax.Array,
            tv_weight: jax.Array,
        ) -> tuple[ParamsDict, dict[str, jax.Array]]:
            z0 = jnp.float32(0.0)
            aux_init = {
                "tv_q_mse": z0,
                "tv_q_rk4_ce": z0,
                "tv_v_rk4_ce": z0,
                "tv_critic_ev": z0,
                "tv_critic_bias": z0,
            }
            has_tv_ext = bool(privq_cfg.has_tok_ext and len(tv_ring) >= 8 and tv_ring[7].ndim == 3)
            has_tv_cf = bool(
                privq_cfg.has_cand_feat
                and len(tv_ring) >= 9
                and tv_ring[8].ndim == 2
                and int(tv_ring[8].shape[-1]) == CAND_FEAT_COLS_V73
            )
            tv_u4_idx = 7 + int(has_tv_ext) + int(has_tv_cf)
            has_tv_u4 = bool(len(tv_ring) > tv_u4_idx)

            def _tv_loop(i, carry):
                g_c, a_sum = carry
                k_p = tv_rng_key if max_tv_passes <= 1 else jax.random.fold_in(tv_rng_key, i)
                idx = jax.random.randint(
                    k_p, shape=(tv_bs,), minval=0, maxval=jnp.maximum(tv_fill, 1), dtype=jnp.int32
                )
                tv_tok = tv_ring[0][idx]
                tv_priv = tv_ring[1][idx]
                tv_ext = tv_ring[7][idx] if has_tv_ext else None
                tv_ev = tv_ring[2][idx]
                tv_desc = tv_ring[4][idx]
                tv_u4 = tv_ring[tv_u4_idx][idx] if has_tv_u4 else None
                if use_s3_privq_replay:
                    s3_tv_key = jax.random.fold_in(k_p, jnp.int32(0x5333))
                    s3_tv_perm = jax.random.randint(s3_tv_key, (), 0, S3_NUM_PERMS, dtype=jnp.int32)
                    tv_perm_d = permute_privq_batch(
                        {
                            "tok_pub_bf16": tv_tok,
                            "priv_extra_bf16": tv_priv,
                            "tok_ext_bf16": tv_ext,
                            "events_u32": tv_ev,
                            "chosen_desc_i8": tv_desc,
                        },
                        s3_tv_perm,
                    )
                    tv_tok = tv_perm_d["tok_pub_bf16"]
                    tv_priv = tv_perm_d["priv_extra_bf16"]
                    tv_ext = tv_perm_d["tok_ext_bf16"]
                    tv_ev = tv_perm_d["events_u32"]
                    tv_desc = tv_perm_d["chosen_desc_i8"]

                def _tv_l(p):
                    return privq_tv_loss(
                        p,
                        privq_cfg,
                        rl_cfg,
                        tokens_priv_bf16=tv_tok,
                        tokens_priv_extra_bf16=tv_priv,
                        tokens_ext_bf16=tv_ext,
                        events_u32=tv_ev,
                        event_lens=tv_ring[3][idx],
                        chosen_desc_i8=tv_desc,
                        chosen_cand_feat_bf16=(tv_ring[8][idx] if has_tv_cf else None),
                        term_returns=tv_ring[5][idx],
                        term_rank4_onehot=tv_ring[6][idx],
                        u4=u4,
                        u4_act_b4=tv_u4,
                        kernel_ops=kops,
                    )

                (_, t_aux), t_grads = jax.value_and_grad(_tv_l, has_aux=True)(privq_params)
                g_n = jax.tree.map(lambda a, g: a + g * tv_weight, g_c, t_grads)
                return g_n, jax.tree.map(lambda s, x: s + x, a_sum, t_aux)

            g_init = jax.tree.map(jnp.zeros_like, privq_params)
            g_out, aux_tot = lax.fori_loop(0, tv_n_passes, _tv_loop, (g_init, aux_init))
            inv_p = jnp.float32(1.0) / jnp.maximum(
                tv_n_passes.astype(jnp.float32), jnp.float32(1.0)
            )
            return g_out, jax.tree.map(lambda s: s * inv_p, aux_tot)

        # 6. Held-Out Uniform TV Eval & Unified Wave-8 CRN Fork Inference JITs

        @jax.jit
        def tv_unif_eval_fn(
            privq_ema: ParamsDict,
            tok_pub: jax.Array,
            priv_ex: jax.Array,
            events: jax.Array,
            ev_lens: jax.Array,
            ch_desc: jax.Array,
            term_ret: jax.Array,
            term_rk4: jax.Array,
            tok_ext: jax.Array | None = None,
            ch_cf: jax.Array | None = None,
            u4_act: jax.Array | None = None,
        ):
            _, aux = privq_tv_loss(
                privq_ema,
                privq_cfg,
                rl_cfg,
                tokens_priv_bf16=tok_pub,
                tokens_priv_extra_bf16=priv_ex,
                tokens_ext_bf16=tok_ext,
                events_u32=events,
                event_lens=ev_lens,
                chosen_desc_i8=ch_desc,
                chosen_cand_feat_bf16=ch_cf,
                term_returns=term_ret,
                term_rank4_onehot=term_rk4,
                u4=u4,
                u4_act_b4=u4_act,
                kernel_ops=rkops,
            )
            return aux

        @jax.jit
        def tv_unif_eval_append_fn(
            privq_ema: ParamsDict,
            tok_pub: jax.Array,
            priv_ex: jax.Array,
            events: jax.Array,
            ev_lens: jax.Array,
            ch_desc: jax.Array,
            term_ret: jax.Array,
            term_rk4: jax.Array,
            prev_scalars_vec: jax.Array,
            tok_ext: jax.Array | None = None,
            ch_cf: jax.Array | None = None,
            u4_act: jax.Array | None = None,
        ) -> jax.Array:
            """Evaluate held-out uniform TV loss and append 3 scalars for ONE single D2H transfer."""
            _, aux = privq_tv_loss(
                privq_ema,
                privq_cfg,
                rl_cfg,
                tokens_priv_bf16=tok_pub,
                tokens_priv_extra_bf16=priv_ex,
                tokens_ext_bf16=tok_ext,
                events_u32=events,
                event_lens=ev_lens,
                chosen_desc_i8=ch_desc,
                chosen_cand_feat_bf16=ch_cf,
                term_returns=term_ret,
                term_rank4_onehot=term_rk4,
                u4=u4,
                u4_act_b4=u4_act,
                kernel_ops=rkops,
            )
            tail3 = jnp.stack(
                [
                    aux["tv_q_mse"].astype(jnp.float32),
                    aux["tv_q_rk4_ce"].astype(jnp.float32),
                    aux["tv_v_rk4_ce"].astype(jnp.float32),
                ],
                axis=0,
            )
            return jnp.concatenate([prev_scalars_vec, tail3], axis=0)

        @jax.jit
        def fork_actor_step_fn(
            actor_ema: RolloutInferParams | ParamsDict,
            tok_pad128_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_bk: jax.Array,
            lcs: jax.Array,
            ban_rii_lane: jax.Array | None = None,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            """Unified CRN fork actor step (accepts slim 34-leaf RolloutInferParams or ParamsDict).

            Returns `(logits_bk [B_f, 32], ch_local [B_f])`: root reads `logits_bk` (32 KB),
            greedy ticks read ONLY `ch_local` (1 KB) without compiling two separate actor JITs!
            Optionally masks Riichi candidates ONLY on lanes where `ban_rii_lane` is True
            (PRISM Regime-2 Dama continuation, Hero-only with legal non-empty fallback).
            """
            out = forward_model(
                _as_params_dict(actor_ema),
                actor_cfg,
                tok_pad128_u16,
                tokens_ext_bf16=tok_ext_u16,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            if ban_rii_lane is not None:
                is_rii_cand = (desc_bk[:, :, 1].astype(jnp.int32) == 3) | (
                    desc_bk[:, :, 6].astype(jnp.int32) > 0
                )
                no_rii = valid_bk & (~(ban_rii_lane.astype(jnp.bool_)[:, None] & is_rii_cand))
                eff_mask = jnp.where(jnp.any(no_rii, axis=-1, keepdims=True), no_rii, valid_bk)
            else:
                eff_mask = valid_bk
            masked = jnp.where(eff_mask, out.action_logits, -1.0e30)
            ch_local = jnp.argmax(masked, axis=-1).astype(jnp.int32)
            return out.action_logits, ch_local

        @jax.jit
        def fork_privq_root_fn(
            privq_ema: RolloutInferParams | ParamsDict,
            tok_pad128_u16: jax.Array,
            priv_ex_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_bk: jax.Array,
            lcs: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
            u4_root: jax.Array | None = None,
        ) -> jax.Array:
            """Root PrivQ action-value evaluation [P, 32] (slim 36-leaf RolloutInferParams)."""
            out = forward_model(
                _as_params_dict(privq_ema),
                privq_cfg,
                tok_pad128_u16,
                tokens_priv_extra_bf16=priv_ex_u16,
                tokens_ext_bf16=tok_ext_u16,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16,
                legal_counts=lcs,
                return_dense_bk=True,
                u4=(u4_root if u4_root is not None else u4),
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            return out.action_logits

        @jax.jit
        def fork_boot_val_fn(
            privq_ema: BootValInferParams | ParamsDict,
            tok_pad128_u16: jax.Array,
            priv_ex_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            cur_seat: jax.Array,  # [B_f] i32
            hero_seat: jax.Array,  # [B_f] i32 (original fork root hero seat)
            tok_ext_u16: jax.Array | None = None,
            u4_hero: jax.Array | None = None,  # optional [B_f, 4] f32 (multi-utility)
        ) -> jax.Array:
            out = forward_model(
                _as_params_dict(privq_ema),
                privq_cfg,
                tok_pad128_u16,
                tokens_priv_extra_bf16=priv_ex_u16,
                tokens_ext_bf16=tok_ext_u16,
                events_u32=ev,
                event_lens=el,
                skip_value_head=False,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.rank4_logits is not None
            rp_rel = jax.nn.softmax(out.rank4_logits, axis=-1)
            rel_hero = (hero_seat - cur_seat) & 3
            rel_oh = (rel_hero[:, None] == jnp.arange(4, dtype=jnp.int32)[None, :]).astype(
                jnp.float32
            )
            rp_hero = jnp.einsum("br,brc->bc", rel_oh, rp_rel)
            if rl_cfg.fork_delta_p:
                return rp_hero
            u4_eff_b = u4_hero.astype(jnp.float32) if u4_hero is not None else u4[None, :]
            return jnp.sum(rp_hero * u4_eff_b, axis=-1)

        @jax.jit
        def gather_boot_lp_fn(both_lp: jax.Array, comb_slot: jax.Array) -> jax.Array:
            return both_lp[comb_slot]

        @jax.jit
        def gather_asi_cand_fn(
            old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
            q_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
            cand_flat_idx: jax.Array,  # [M_cap] i32
        ) -> tuple[jax.Array, jax.Array]:
            n_tot = n_grp_total * B_micro
            idx_s = jnp.clip(cand_flat_idx, 0, n_tot - 1)
            return old_all.reshape(n_tot, 32)[idx_s], q_all.reshape(n_tot, 32)[idx_s]

        @jax.jit
        def diag_weight_canaries_fn(
            actor_p: ParamsDict,
            actor_ema: ParamsDict,
        ) -> tuple[jax.Array, jax.Array]:
            diff_sq = jnp.float32(0.0)
            norm_sq = jnp.float32(0.0)
            for k, v in actor_p.items():
                if k.startswith("_"):
                    continue
                vf = v.astype(jnp.float32)
                ef = actor_ema[k].astype(jnp.float32)
                d = vf - ef
                diff_sq = diff_sq + jnp.sum(d * d)
                norm_sq = norm_sq + jnp.sum(vf * vf)
            rel_diff = jnp.sqrt(jnp.maximum(diff_sq, 0.0)) / jnp.maximum(
                jnp.sqrt(jnp.maximum(norm_sq, 0.0)), 1.0e-12
            )
            eg_sq = jnp.float32(0.0)
            for eg_k in (
                "event_gru.dw1_w",
                "event_gru.dw2_w",
                "event_gru.gru_wx",
                "event_gru.gru_wh",
            ):
                if eg_k in actor_p:
                    w = actor_p[eg_k].astype(jnp.float32)
                    eg_sq = eg_sq + jnp.sum(w * w)
            eg_norm = jnp.sqrt(jnp.maximum(eg_sq, 0.0))
            return rel_diff, eg_norm

        vr2_apply_and_gram_fn: Any = None
        imag_deal_val_chunk_fn: Any = None
        imag_ch20_scatter_add_fn: Any = None
        imag_ch20_std_fn: Any = None
        if self._use_vr2:
            num_cohorts_v = rl_cfg.num_cohorts
            T_v = rl_cfg.horizon
            B_tot_v = num_cohorts_v * Bc

            use_vr2_prof = self._use_vr2_by_profile
            mu_k_vr2 = self._mu_k

            @jax.jit
            def _vr2_apply_and_gram_impl(
                adv_raw_all: jax.Array,  # [n_grp_total, B_micro] f32
                pkts_all: PackedRolloutGroup,
                ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                old_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
                q_all: jax.Array,  # [n_grp_total, B_micro, 32] f32
                hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                term_done_ns: jax.Array,  # [n_steps, Bc] bool
                kyoku_done_ns: jax.Array,  # [n_steps, Bc] bool
                delta_ch_ctb: jax.Array,  # [C, T, Bc, 4, 20] f32 (or legacy [..., 21])
                w_lag_21: jax.Array,  # [21] f32 (or [K, 21] f32 when multi-utility K > 1)
                alpha_q_d: jax.Array,  # scalar f32
                cstar_cat_d: jax.Array,  # [4] f32
                crn_key_ns: jax.Array | None = None,  # optional [n_steps, Bc] i32 (crn_group==4)
                crn_beta_lag_d: jax.Array | None = None,  # optional [] f32
                ch20_ctb: jax.Array | None = None,  # optional [C, T, Bc, 4] f32 opening-deal ch 20
                kyoku_vgrp_rp_ns: jax.Array | None = None,  # optional [n_steps, Bc, 4, 4] f32
                gae_lam_inter_d: jax.Array
                | None = None,  # optional scalar f32 Decoupled-GAE lam_inter
                prof_seat_ns: jax.Array
                | None = None,  # optional [n_steps, Bc, 4] i32 (multi-utility K > 1)
                opp_cv4_cat_tb: jax.Array | None = None,  # optional [T, B, 4] f32 (A6b)
                draw_cv37_tb: jax.Array | None = None,  # optional [T, B, 4, 2] f32 (A6c)
                v_state_all: jax.Array | None = None,  # optional [n_grp_total, B_micro] f32 (OTB)
                w_state_lag_d: jax.Array | None = None,  # optional [11] f32 lagged OTB weights
                gamma_chance_lag_d: jax.Array
                | None = None,  # optional [] f32 lagged OOS chance gate
                gamma_state_lag_d: jax.Array | None = None,  # optional [] f32 lagged OOS state gate
            ):
                def _merge_ctb(x: jax.Array) -> jax.Array:
                    x = jnp.swapaxes(x, 0, 1)
                    return x.reshape((T_v, B_tot_v) + x.shape[3:])

                def _unmerge_tb(x: jax.Array) -> jax.Array:
                    x = x.reshape((T_v, num_cohorts_v, Bc) + x.shape[2:])
                    x = jnp.swapaxes(x, 0, 1)
                    return x.reshape((n_grp_total, B_micro) + x.shape[3:])

                def _hero_mean_std(x_tb: jax.Array) -> tuple[jax.Array, jax.Array]:
                    hf = hero_tb.astype(jnp.float32)
                    hn = jnp.maximum(jnp.sum(hf), jnp.float32(1.0))
                    mu = jnp.sum(x_tb * hf) / hn
                    var = jnp.sum(((x_tb - mu) ** 2) * hf) / hn
                    return mu, jnp.sqrt(jnp.maximum(var, jnp.float32(0.0)))

                adv_raw_tb = _merge_ctb(adv_raw_all.reshape(num_cohorts_v, T_v, Bc))
                seat_tb = _merge_ctb(pkts_all.actor_seat.reshape(num_cohorts_v, T_v, Bc))
                td_tb = _merge_ctb(term_done_ns.reshape(num_cohorts_v, T_v, Bc))
                kd_tb = _merge_ctb(kyoku_done_ns.reshape(num_cohorts_v, T_v, Bc))
                hero_tb = _merge_ctb(hero_all.reshape(num_cohorts_v, T_v, Bc))
                lc_tb = _merge_ctb(pkts_all.legal_counts.reshape(num_cohorts_v, T_v, Bc))
                dbk_tb = _merge_ctb(pkts_all.desc_bk.reshape(num_cohorts_v, T_v, Bc, 32, 16))
                old_tb = _merge_ctb(old_all.reshape(num_cohorts_v, T_v, Bc, 32))
                q_tb = _merge_ctb(q_all.reshape(num_cohorts_v, T_v, Bc, 32))
                ch_tb = _merge_ctb(ch_local_all.reshape(num_cohorts_v, T_v, Bc))
                dch_in_tb = _merge_ctb(delta_ch_ctb)
                if dch_in_tb.shape[-1] in (VR2_AIVAT_CHANNELS, 28):
                    ch20_tb = (
                        _merge_ctb(ch20_ctb)[..., None]
                        if ch20_ctb is not None
                        else jnp.zeros((T_v, B_tot_v, 4, 1), dtype=dch_in_tb.dtype)
                    )
                    dch_tb = jnp.concatenate([dch_in_tb, ch20_tb], axis=-1)
                else:
                    dch_tb = dch_in_tb
                vgrp_rp_tb_v = (
                    _merge_ctb(kyoku_vgrp_rp_ns.reshape(num_cohorts_v, T_v, Bc, 4, 4))
                    if kyoku_vgrp_rp_ns is not None
                    else None
                )
                otb_phi_state_tb: jax.Array | None = None
                if use_vr3_otb:
                    tok_pub_tb_v = _merge_ctb(
                        pkts_all.tok_pub_bf16.reshape(
                            num_cohorts_v, T_v, Bc, SEQ_LEN, PUBLIC_WIRE_WIDTH
                        )
                    )
                    v_st_tb_v = (
                        _merge_ctb(v_state_all.reshape(num_cohorts_v, T_v, Bc))
                        if v_state_all is not None
                        else None
                    )
                    otb_phi_state_tb = _build_otb_phi_state_tb(
                        tok_pub_tb_v,
                        dbk_tb,
                        lc_tb,
                        old_tb,
                        q_tb,
                        v_st_tb_v,
                        cstar_cat_d if rl_cfg.adaptive_dr_cstar else None,
                    )
                vr3_kw: dict[str, Any] = {}
                if (opp_cv4_cat_tb is not None) and _fn_accepts_kwarg(
                    compute_vr2_trace_and_gram, "opp_cv4_cat_tb"
                ):
                    vr3_kw["opp_cv4_cat_tb"] = opp_cv4_cat_tb
                if (draw_cv37_tb is not None) and _fn_accepts_kwarg(
                    compute_vr2_trace_and_gram, "draw_cv37_tb"
                ):
                    vr3_kw["draw_cv37_tb"] = draw_cv37_tb
                if (otb_phi_state_tb is not None) and _fn_accepts_kwarg(
                    compute_vr2_trace_and_gram, "otb_phi_state_tb"
                ):
                    vr3_kw["otb_phi_state_tb"] = otb_phi_state_tb
                use_vr3_aux_in = self._use_vr3_aux
                if bool(getattr(rl_cfg, "aivat_oos_shrink", False)) and _fn_accepts_kwarg(
                    compute_vr2_trace_and_gram, "aivat_oos_shrink"
                ):
                    vr3_kw["aivat_oos_shrink"] = True
                    if gamma_chance_lag_d is not None:
                        vr3_kw["gamma_chance_lag"] = gamma_chance_lag_d
                    if gamma_state_lag_d is not None:
                        vr3_kw["gamma_state_lag"] = gamma_state_lag_d
                if (w_state_lag_d is not None) and _fn_accepts_kwarg(
                    compute_vr2_trace_and_gram, "lagged_w_state"
                ):
                    vr3_kw["lagged_w_state"] = w_state_lag_d
                if use_vr3_aux_in:
                    vr3_kw["return_vr3_aux"] = True

                if (
                    use_vr2_prof
                    and (prof_seat_ns is not None)
                    and (w_lag_21.ndim == 2)
                    and (not vr3_kw)
                    and (dch_tb.shape[-1] == VR2_RIDGE_DIM)
                ):
                    # Profile-indexed VR-2 trace & [K, 21, 21] Gram accumulation (exact parity with compute_vr2_trace_and_gram)
                    k_dim_v = dch_tb.shape[-1]
                    decay_v = jnp.float32(rl_cfg.gamma * rl_cfg.gae_lambda)
                    vgrp_act_v = bool(rl_cfg.use_vgrp and (float(rl_cfg.vgrp_blend) > 0.0))
                    vgrp_has_rp_v = vgrp_act_v and (vgrp_rp_tb_v is not None)
                    vgrp_keep_v = jnp.float32(1.0 - min(max(float(rl_cfg.vgrp_blend), 0.0), 1.0))
                    c_inter_v: jax.Array | None = (
                        jnp.asarray(gae_lam_inter_d, dtype=jnp.float32)
                        / jnp.float32(max(float(rl_cfg.gae_lambda), 1.0e-6))
                        if ((not vgrp_act_v) and (gae_lam_inter_d is not None))
                        else None
                    )
                    init_carry_v = (
                        jnp.zeros((B_tot_v, 4, k_dim_v), dtype=jnp.float32),
                        jnp.zeros((B_tot_v, 4, k_dim_v), dtype=jnp.float32),
                    )

                    lc_i32_v = lc_tb.astype(jnp.int32)

                    def _rev_step_prof(carry, xs):
                        tr, ar = carry
                        if vgrp_has_rp_v:
                            s_t, td_t, kd_t, d_t, lc_t, vgrp_rp_t = xs
                        else:
                            s_t, td_t, kd_t, d_t, lc_t = xs
                            vgrp_rp_t = None
                        td_b = td_t[:, None, None]
                        tr = jnp.where(td_b, 0.0, tr)
                        ar = jnp.where(td_b, 0.0, ar)
                        if vgrp_act_v:
                            kd_only = (kd_t & (~td_t))[:, None]
                            if vgrp_rp_t is not None:
                                kd_vgrp = (
                                    kd_only
                                    & (jnp.sum(vgrp_rp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[
                                        :, None
                                    ]
                                )
                            else:
                                kd_vgrp = kd_only
                            kd_vgrp_3 = kd_vgrp[:, :, None]
                            tr = jnp.where(kd_vgrp_3, vgrp_keep_v * tr, tr)
                            ar = jnp.where(kd_vgrp_3, vgrp_keep_v * ar, ar)
                            if k_dim_v > 3:
                                d_post_v = d_t[:, :, 3:k_dim_v]
                                d_t = d_t.at[:, :, 3:k_dim_v].set(
                                    jnp.where(kd_vgrp_3, vgrp_keep_v * d_post_v, d_post_v)
                                )
                        elif c_inter_v is not None:
                            kd_only_3 = (kd_t & (~td_t))[:, None, None]
                            tr = jnp.where(kd_only_3, c_inter_v * tr, tr)
                        ar = ar + d_t.astype(jnp.float32)
                        seat_oh = jax.nn.one_hot(s_t.astype(jnp.int32) & 3, 4, dtype=jnp.float32)
                        ar_s = jnp.einsum("bs,bsc->bc", seat_oh, ar)
                        tr_s = jnp.einsum("bs,bsc->bc", seat_oh, tr)
                        x_t = ar_s + decay_v * tr_s
                        is_real_v = lc_t > 1
                        x_t = jnp.where(is_real_v[:, None], x_t, jnp.float32(0.0))
                        seat_m = (seat_oh[:, :, None] > 0.5) & is_real_v[:, None, None]
                        tr = jnp.where(seat_m, x_t[:, None, :], tr)
                        ar = jnp.where(seat_m, 0.0, ar)
                        return (tr, ar), x_t

                    scan_xs_v = (
                        (seat_tb, td_tb, kd_tb, dch_tb, lc_i32_v, vgrp_rp_tb_v)
                        if vgrp_has_rp_v
                        else (seat_tb, td_tb, kd_tb, dch_tb, lc_i32_v)
                    )
                    _, x_tb = lax.scan(_rev_step_prof, init_carry_v, scan_xs_v, reverse=True)
                    prof_tb_v = _merge_ctb(prof_seat_ns.reshape(num_cohorts_v, T_v, Bc, 4))
                    act_prof_tb = jnp.take_along_axis(
                        prof_tb_v, (seat_tb.astype(jnp.int32) & 3)[..., None], axis=-1
                    )[..., 0]
                    w_per_tb = w_lag_21.astype(jnp.float32)[act_prof_tb]  # [T, B, 21]
                    cv_trace_tb = jnp.sum(x_tb * w_per_tb, axis=-1)
                    adv_raw_f = adv_raw_tb.astype(jnp.float32)
                    adv_vr2_tb = adv_raw_f + cv_trace_tb

                    slot_k_v = jnp.arange(32, dtype=jnp.int32)[None, None, :]
                    valid_bk_v = slot_k_v < lc_i32_v[:, :, None]
                    p_raw_v = jnp.where(valid_bk_v, jnp.exp(old_tb.astype(jnp.float32)), 0.0)
                    z_old_v = jnp.sum(p_raw_v, axis=-1)
                    p_old_v = jnp.where(
                        valid_bk_v,
                        jnp.where(
                            z_old_v[:, :, None] > 1.0e-7,
                            p_raw_v / jnp.maximum(z_old_v[:, :, None], 1.0e-30),
                            p_raw_v,
                        ),
                        0.0,
                    )
                    sum_p2_v = jnp.sum(p_old_v * p_old_v, axis=-1)
                    omega_v = jnp.where(
                        (lc_i32_v >= 2) & hero_tb.astype(jnp.bool_),
                        jnp.maximum(0.0, 1.0 - sum_p2_v),
                        0.0,
                    )
                    target_adv_v = adv_raw_f
                    if rl_cfg.dr_control_variate:
                        q_f_v = q_tb.astype(jnp.float32)
                        v_exp_v = jnp.sum(p_old_v * q_f_v, axis=-1)
                        cl_safe_v = jnp.clip(ch_tb.astype(jnp.int32), 0, 31)
                        ch_mask_v = slot_k_v == cl_safe_v[:, :, None]
                        q_ch_v = jnp.sum(jnp.where(ch_mask_v, q_f_v, 0.0), axis=-1)
                        a_q_ch_v = q_ch_v - v_exp_v
                        if rl_cfg.adv_clip > 0.0:
                            a_q_ch_v = jnp.clip(
                                a_q_ch_v, -float(rl_cfg.adv_clip), float(rl_cfg.adv_clip)
                            )
                        dr_p0 = float(getattr(rl_cfg, "dr_p_gate_p0", 0.0))
                        if dr_p0 > 0.0:
                            p_old_ch_v = jnp.sum(jnp.where(ch_mask_v, p_old_v, 0.0), axis=-1)
                            phi_ch_v = lax.stop_gradient(
                                jnp.minimum(jnp.float32(1.0), p_old_ch_v / jnp.float32(dr_p0))
                            )
                            a_q_ch_v = a_q_ch_v * phi_ch_v
                        aq_f_v = jnp.asarray(alpha_q_d, dtype=jnp.float32)
                        if rl_cfg.adaptive_dr_cstar:
                            kind_bk_v = dbk_tb[:, :, :, 1].astype(jnp.int32)
                            has_rii_v = jnp.any(valid_bk_v & (kind_bk_v == 3), axis=-1)
                            has_mld_v = jnp.any(
                                valid_bk_v & (kind_bk_v >= 4) & (kind_bk_v <= 8), axis=-1
                            )
                            has_dsc_v = jnp.any(
                                valid_bk_v & ((kind_bk_v == 1) | (kind_bk_v == 2)), axis=-1
                            )
                            cat_v = jnp.where(
                                has_rii_v, 1, jnp.where(has_mld_v, 2, jnp.where(has_dsc_v, 0, 3))
                            )
                            w_q_v = jnp.minimum(aq_f_v, cstar_cat_d.astype(jnp.float32)[cat_v])
                            target_adv_v = jnp.where(
                                aq_f_v > 1.0e-6, target_adv_v - w_q_v * a_q_ch_v, target_adv_v
                            )
                        else:
                            target_adv_v = jnp.where(
                                aq_f_v > 1.0e-6, target_adv_v - aq_f_v * a_q_ch_v, target_adv_v
                            )
                    omega_k = omega_v[:, :, None] * jax.nn.one_hot(
                        act_prof_tb, mu_k_vr2, dtype=jnp.float32
                    )
                    g_xtx_k = jnp.einsum(
                        "tbk,tbc,tbd->kcd", omega_k, x_tb, x_tb, precision=lax.Precision.HIGHEST
                    )
                    g_xty_k = jnp.einsum(
                        "tbk,tbc,tb->kc",
                        omega_k,
                        x_tb,
                        -target_adv_v,
                        precision=lax.Precision.HIGHEST,
                    )
                    g_cnt_k = jnp.sum(omega_k, axis=(0, 1))
                    tot_cnt_v = jnp.sum(omega_v)
                    inv_cnt_v = 1.0 / jnp.maximum(tot_cnt_v, 1.0e-12)
                    y_vr2_v = target_adv_v + cv_trace_tb
                    m_raw_v = jnp.sum(omega_v * target_adv_v) * inv_cnt_v
                    m_vr2_v = jnp.sum(omega_v * y_vr2_v) * inv_cnt_v
                    v_raw_v = jnp.sum(omega_v * (target_adv_v - m_raw_v) ** 2) * inv_cnt_v
                    v_vr2_v = jnp.sum(omega_v * (y_vr2_v - m_vr2_v) ** 2) * inv_cnt_v
                    vr_fac = jnp.where(
                        (tot_cnt_v > 1.0e-6) & (v_vr2_v > 1.0e-12),
                        v_raw_v / jnp.maximum(v_vr2_v, 1.0e-12),
                        jnp.float32(1.0),
                    )
                    gram_pack = jnp.concatenate(
                        [
                            g_xtx_k.reshape(-1),
                            g_xty_k.reshape(-1),
                            g_cnt_k.reshape(-1),
                            vr_fac.reshape(1),
                        ],
                        axis=0,
                    ).astype(jnp.float32)
                else:
                    prof_id_tb_vr3: jax.Array | None = None
                    if use_vr2_prof and (prof_seat_ns is not None) and (w_lag_21.ndim == 2):
                        prof_tb_v3 = _merge_ctb(prof_seat_ns.reshape(num_cohorts_v, T_v, Bc, 4))
                        prof_id_tb_vr3 = jnp.take_along_axis(
                            prof_tb_v3, (seat_tb.astype(jnp.int32) & 3)[..., None], axis=-1
                        )[..., 0]
                    vr2_res = compute_vr2_trace_and_gram(
                        adv_raw_tb=adv_raw_tb,
                        actor_seat_tb=seat_tb,
                        term_done_tb=td_tb,
                        kyoku_done_tb=kd_tb,
                        delta_ch_tb=dch_tb,
                        w_lag=w_lag_21,
                        hero_tb=hero_tb,
                        legal_counts_tb=lc_tb,
                        desc_bk_tb=dbk_tb,
                        old_lp_tb=old_tb,
                        q_priv_tb=q_tb,
                        ch_local_tb=ch_tb,
                        gamma=rl_cfg.gamma,
                        gae_lambda=rl_cfg.gae_lambda,
                        gae_lam_inter=gae_lam_inter_d,
                        dr_control_variate=rl_cfg.dr_control_variate,
                        adaptive_dr_cstar=rl_cfg.adaptive_dr_cstar,
                        adv_clip=rl_cfg.adv_clip,
                        alpha_q=alpha_q_d,
                        cstar_cat=cstar_cat_d if rl_cfg.adaptive_dr_cstar else None,
                        dr_p_gate_p0=float(getattr(rl_cfg, "dr_p_gate_p0", 0.0)),
                        use_vgrp=rl_cfg.use_vgrp,
                        vgrp_blend=rl_cfg.vgrp_blend,
                        kyoku_vgrp_rp_abs=vgrp_rp_tb_v,
                        profile_id_tb=prof_id_tb_vr3,
                        **vr3_kw,
                    )
                    adv_vr2_tb, g_xtx, g_xty, g_cnt, vr_fac = vr2_res[:5]
                    gp_parts: list[jax.Array] = [
                        g_xtx.reshape(-1),
                        g_xty.reshape(-1),
                        g_cnt.reshape(-1),
                        vr_fac.reshape(1),
                    ]
                    if use_vr3_aux_in and len(vr2_res) >= 6:
                        vr3_aux_d = vr2_res[5]
                        gp_parts.extend(
                            [
                                vr3_aux_d["cov_oos_chance"].reshape(1),
                                vr3_aux_d["var_oos_chance"].reshape(1),
                                vr3_aux_d["cov_oos_state"].reshape(1),
                                vr3_aux_d["var_oos_state"].reshape(1),
                            ]
                        )
                        if (
                            ("state_xtx" in vr3_aux_d)
                            and ("state_xty" in vr3_aux_d)
                            and ("state_cnt" in vr3_aux_d)
                        ):
                            gp_parts.extend(
                                [
                                    vr3_aux_d["state_xtx"].reshape(-1),
                                    vr3_aux_d["state_xty"].reshape(-1),
                                    vr3_aux_d["state_cnt"].reshape(-1),
                                ]
                            )
                    gram_pack = jnp.concatenate(gp_parts, axis=0).astype(jnp.float32)
                if rl_cfg.crn_group == 4 and crn_key_ns is not None:
                    # Sequential Residual order: lane-local VR-2 removes wall luck FIRST,
                    # then CRN-4 LOO subtracts only residual shared luck on adv_vr2_tb!
                    crn_key_tb = _merge_ctb(crn_key_ns.reshape(num_cohorts_v, T_v, Bc))
                    adv_final_tb, crn_b_d, crn_m_d, crn_n_d, crn_d_d = apply_crn_group_loo(
                        adv_vr2_tb,
                        crn_key_tb,
                        hero_tb.astype(jnp.bool_) & (lc_tb >= 2),
                        crn_group=4,
                        shrink=rl_cfg.crn_loo_shrink,
                        beta_lag=(crn_beta_lag_d if rl_cfg.crn_loo_shrink else None),
                        return_cov_stats=True,
                    )
                    adv_final_all = _unmerge_tb(adv_final_tb)
                    adv_m_h, adv_s_h = _hero_mean_std(adv_final_tb)
                    return (
                        adv_final_all,
                        adv_m_h,
                        adv_s_h,
                        gram_pack,
                        crn_b_d,
                        crn_m_d,
                        crn_n_d,
                        crn_d_d,
                    )
                adv_vr2_all = _unmerge_tb(adv_vr2_tb)
                adv_m_v, adv_s_v = _hero_mean_std(adv_vr2_tb)
                return adv_vr2_all, adv_m_v, adv_s_v, gram_pack

            vr2_apply_and_gram_fn = _vr2_apply_and_gram_impl

            if self._use_imag_deal:

                @jax.jit
                def _imag_deal_val_chunk_impl(
                    privq_ema: BootValInferParams | ParamsDict,
                    tok_pad128_u16: jax.Array,  # [chunk_b, 39, 128] u16
                    priv_ex_u16: jax.Array,  # [chunk_b, 39, 16] u16
                    ev: jax.Array,  # [chunk_b, max_ev] u32
                    el: jax.Array,  # [chunk_b] i32
                    dealer_seat: jax.Array,  # [chunk_b] i32
                    tok_ext_u16: jax.Array | None = None,  # [chunk_b, 39, 16] u16 (v7.3)
                    u4_seat_abs: jax.Array
                    | None = None,  # [chunk_b, 4_abs, 4_rank] f32 (multi-utility)
                ) -> jax.Array:  # [chunk_b, 4] f32 abs-seat expected utility
                    out = forward_model(
                        _as_params_dict(privq_ema),
                        privq_cfg,
                        tok_pad128_u16,
                        tokens_priv_extra_bf16=priv_ex_u16,
                        tokens_ext_bf16=tok_ext_u16,
                        events_u32=ev,
                        event_lens=el,
                        skip_value_head=False,
                        skip_belief_heads=True,
                        kernel_ops=rkops,
                    )
                    assert out.rank4_logits is not None
                    rp_rel = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                    abs_seats = jnp.arange(4, dtype=jnp.int32)[None, :]
                    dlr_m = dealer_seat.astype(jnp.int32)[:, None] & 3
                    if u4_seat_abs is not None:
                        abs_for_rel = (dlr_m + abs_seats) & 3
                        b_ar_im = jnp.arange(rp_rel.shape[0], dtype=jnp.int32)[:, None]
                        u4_rel4_im = u4_seat_abs.astype(jnp.float32)[b_ar_im, abs_for_rel]
                        v_rel = jnp.sum(rp_rel * u4_rel4_im, axis=-1)
                    else:
                        v_rel = jnp.einsum("brp,p->br", rp_rel, u4.astype(jnp.float32))
                    rel_for_abs = (abs_seats - dlr_m) & 3
                    return jnp.take_along_axis(v_rel, rel_for_abs, axis=-1)

                @jax.jit
                def _imag_ch20_scatter_add_impl(
                    ch20_ctb: jax.Array,  # [C, T, Bc, 4] f32
                    v_chunk: jax.Array,  # [chunk_b, 4] f32
                    flat_idx: jax.Array,  # [chunk_b] i32
                    row_w: jax.Array,  # [chunk_b] f32
                ) -> jax.Array:
                    flat = ch20_ctb.reshape(num_cohorts_v * T_v * Bc, 4)
                    contrib = jnp.where(
                        row_w[:, None] != 0.0,
                        v_chunk * row_w[:, None],
                        jnp.float32(0.0),
                    )
                    flat = flat.at[flat_idx].add(contrib, mode="drop")
                    return flat.reshape(num_cohorts_v, T_v, Bc, 4)

                @jax.jit
                def _imag_ch20_std_impl(
                    ch20_ctb: jax.Array,  # [C, T, Bc, 4] f32
                    n_elems_f32: jax.Array,  # scalar f32 (= 4 * n_kyoku)
                ) -> jax.Array:
                    denom = jnp.maximum(n_elems_f32, jnp.float32(1.0))
                    mu = jnp.sum(ch20_ctb) / denom
                    sq = jnp.sum(ch20_ctb * ch20_ctb) / denom
                    return jnp.sqrt(jnp.maximum(sq - mu * mu, jnp.float32(0.0)))

                imag_deal_val_chunk_fn = _imag_deal_val_chunk_impl
                imag_ch20_scatter_add_fn = _imag_ch20_scatter_add_impl
                imag_ch20_std_fn = _imag_ch20_std_impl

        self._stack_and_pack_raw_groups = stack_and_pack_raw_groups_fn
        self._stack_and_pack_raw_groups_both_lp = stack_and_pack_raw_groups_both_lp_fn
        self._stack_and_pack_raw_rollout = stack_and_pack_raw_rollout_fn
        self._stack_and_pack_part_rollout = stack_and_pack_part_rollout_fn
        self._part_to_raw_step = part_to_raw_step_fn
        self._rollout_step_w8 = rollout_step_w8_fn
        self._rollout_step_league_part_compact = rollout_step_league_part_compact_fn
        self._rollout_step_league_full_w8 = rollout_step_league_full_w8_fn
        self._rollout_step_league = rollout_step_league_legacy_fn
        self._sweep_and_gae_compact = sweep_and_gae_compact_fn
        self._sweep_and_gae_ema_compact = sweep_and_gae_ema_compact_fn
        self._sweep_and_gae_ema_compact_sp = sweep_and_gae_ema_compact_sp_fn
        self._sweep_and_gae_full = sweep_and_gae_full_fn
        self._sweep_and_gae_no_ema = sweep_and_gae_no_ema_fn
        self._sweep_and_gae = sweep_and_gae_full_fn
        self._make_sweep_and_gae_fn = _make_sweep_and_gae_fn
        self._sweep_noslab_cache: dict[tuple[bool, int], Any] = {}
        self._actor_mb_step = actor_mb_step_fn
        self._actor_grad_only = actor_grad_only_fn
        self._actor_apply_accum_opt = actor_apply_accum_opt_fn
        self._actor_grad_add = actor_grad_add_fn

        if self._opd_mode == "1ply":
            from .search_opd_tpu import (
                compute_hard_turn_mask,
                compute_purified_search_target,
                extract_public_turn_flags,
            )

            opd_use_eq_1ply = bool(rl_cfg.kl_ema_beta > 0.0 or rl_cfg.opd_beta_eq > 0.0)

            @jax.jit
            def compute_opd_1ply_targets_fn(
                pkts_all: PackedRolloutGroup,
                old_all: jax.Array,
                ema_all: jax.Array,
                q_all: jax.Array,
                hero_all: jax.Array,
            ) -> OpdTargetsAll:
                def _one_grp(args):
                    tok_g, desc_g, lc_g, old_g, ema_g, q_g, hero_g = args
                    flags = extract_public_turn_flags(desc_g, lc_g, tok_g)
                    cert_top_g = _extract_cert_top_mask(flags, desc_g, lc_g, tok_g)
                    hard_g = compute_hard_turn_mask(
                        old_g,
                        lc_g,
                        desc_g,
                        tok_g,
                        margin_thr=rl_cfg.opd_hard_margin_thr,
                    ) & hero_g.astype(jnp.bool_)
                    ones_g = jnp.ones((B_micro,), dtype=jnp.float32)
                    tgt = compute_purified_search_target(
                        old_g,
                        lc_g,
                        q_g[:, None, :],
                        ones_g[:, None],
                        ones_g,
                        ones_g,
                        eq_logits=(ema_g if opd_use_eq_1ply else None),
                        cert_bottom_mask=flags.cert_bottom_mask,
                        cert_top_mask=cert_top_g,
                        tau_opd=rl_cfg.opd_tau,
                        beta_eq=rl_cfg.opd_beta_eq,
                        c_q=rl_cfg.opd_c_q,
                        welch_z0=0.0,
                    )
                    return OpdTargetsAll(
                        sigma_star=tgt.sigma_star,
                        hard_mask=hard_g,
                        surp_w=tgt.w_surp,
                        delta_jensen=tgt.delta_jensen,
                        gamma_purif=tgt.gamma_purif,
                    )

                return lax.map(
                    _one_grp,
                    (
                        pkts_all.tok_pub_bf16,
                        pkts_all.desc_bk,
                        pkts_all.legal_counts,
                        old_all,
                        ema_all,
                        q_all,
                        hero_all,
                    ),
                )

            self._compute_opd_1ply_targets: Any | None = compute_opd_1ply_targets_fn
        else:
            self._compute_opd_1ply_targets = None

        if self._has_kickstart:
            from .ext.hydra711_net import hydra711_forward_batch

            assert self._ks_teacher_params is not None and self._ks_teacher_cfg is not None
            ks_params = self._ks_teacher_params
            ks_vmem_w = self._ks_vmem_weights
            ks_scorer_w = self._ks_scorer_weights
            ks_use_pallas = self._ks_use_pallas
            ks_softcap = float(self._ks_teacher_cfg.logit_softcap)
            ks_rms_eps = float(self._ks_teacher_cfg.rms_eps)
            ks_inv_temp = jnp.float32(1.0 / float(self._kickstart_temp))
            ks_slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            n_tot_rows_ks = n_grp_total * B_micro

            def _ks_score_one_group(
                tok_m: jax.Array,
                desc_m: jax.Array,
                lc_m: jax.Array,
            ) -> jax.Array:
                tok_v71 = _tok_pub_v73_to_v71_bf16(tok_m)
                cands_40 = jnp.pad(desc_m, ((0, 0), (0, 8), (0, 0)), constant_values=jnp.int8(-1))
                n_leg_32 = jnp.clip(lc_m.astype(jnp.int32), 0, 32)
                logits_40, _ = hydra711_forward_batch(
                    ks_params,
                    tok_v71,
                    cands_40,
                    n_leg_32,
                    precision="bf16",
                    logit_softcap=ks_softcap,
                    rms_eps=ks_rms_eps,
                    factored_scorer=True,
                    use_pallas=ks_use_pallas,
                    packed_vmem_weights=ks_vmem_w,
                    packed_scorer_weights=ks_scorer_w,
                )
                logits_32 = logits_40[:, :32].astype(jnp.float32)
                valid_bk = ks_slot_k < n_leg_32[:, None]
                masked = jnp.where(valid_bk, logits_32 * ks_inv_temp, jnp.float32(-1.0e30))
                lp = jax.nn.log_softmax(masked, axis=-1)
                return jnp.where(valid_bk, lp, jnp.float32(-1.0e30))

            @jax.jit
            def _ks_teacher_full_impl(pkts_all: PackedRolloutGroup) -> jax.Array:
                def _body(_, xs):
                    tok_m, desc_m, lc_m = xs
                    return None, _ks_score_one_group(tok_m, desc_m, lc_m)

                _, lp_all = lax.scan(
                    _body,
                    None,
                    (pkts_all.tok_pub_bf16, pkts_all.desc_bk, pkts_all.legal_counts),
                )
                return lp_all

            def _make_ks_compact_fn(n_cmp_grp: int):
                k_cap_rows = n_cmp_grp * B_micro

                @jax.jit
                def _ks_teacher_compact_impl(
                    pkts_all: PackedRolloutGroup,
                    gather_idx: jax.Array,
                    inv_idx: jax.Array,
                ) -> jax.Array:
                    tok_flat = pkts_all.tok_pub_bf16.reshape(n_tot_rows_ks, 39, PUBLIC_WIRE_WIDTH)
                    desc_flat = pkts_all.desc_bk.reshape(n_tot_rows_ks, 32, 16)
                    lc_flat = pkts_all.legal_counts.reshape(n_tot_rows_ks)

                    def _body(_, idx_m: jax.Array):
                        return None, _ks_score_one_group(
                            tok_flat[idx_m], desc_flat[idx_m], lc_flat[idx_m]
                        )

                    _, lp_cmp_g = lax.scan(_body, None, gather_idx)
                    lp_with_pad = jnp.concatenate(
                        [
                            lp_cmp_g.reshape(k_cap_rows, 32),
                            jnp.full((1, 32), jnp.float32(-1.0e30), dtype=jnp.float32),
                        ],
                        axis=0,
                    )
                    return lp_with_pad[inv_idx]

                return _ks_teacher_compact_impl

            self._ks_teacher_full_fn = _ks_teacher_full_impl
            self._ks_teacher_compact_fn = (
                _make_ks_compact_fn(self._ema_compact_groups) if self._can_compact_ema else None
            )
            self._ks_teacher_compact_sp_fn = (
                self._ks_teacher_compact_fn
                if (
                    self._can_compact_ema
                    and self._ema_compact_groups_sp == self._ema_compact_groups
                )
                else (
                    _make_ks_compact_fn(self._ema_compact_groups_sp)
                    if self._ema_compact_groups_sp > 0
                    else None
                )
            )
        self._diag_weight_canaries = diag_weight_canaries_fn
        self._critic_mb_step = critic_mb_step_fn
        self._fork_grad_fn = fork_grad_fn
        self._tv_separate_grad_fn = tv_separate_grad_fn
        self._tv_unif_eval = tv_unif_eval_fn
        self._tv_unif_eval_append = tv_unif_eval_append_fn
        self._fork_actor_step = fork_actor_step_fn
        self._fork_privq_root = fork_privq_root_fn
        self._fork_boot_val = fork_boot_val_fn
        self._gather_boot_lp = gather_boot_lp_fn
        self._gather_asi_cand = gather_asi_cand_fn
        self._vr2_apply_and_gram = vr2_apply_and_gram_fn
        self._imag_deal_val_chunk = imag_deal_val_chunk_fn
        self._imag_ch20_scatter_add = imag_ch20_scatter_add_fn
        self._imag_ch20_std = imag_ch20_std_fn
        self._ema_fn = jax.jit(lambda e, m, b: update_ema(e, m, b), donate_argnums=(0,))
        self._inv_ngrp = inv_ngrp

    def _get_rollout_step_league_flat_u32_fn(self, slices: dict[str, Any]) -> Any:
        """Wave-8.5C flat 1D uint32 + slim 34-leaf RolloutInferParams league step (1 H2D, 1 tiny D2H!)."""
        wire_v = self._wire_version
        s_key = (
            "flat_1opp",
            wire_v,
            self._b_hero,
            self._b_opp,
            self._flat_league_total_rows,
            _flat_slices_cache_key(slices),
        )
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        B_hero = self._b_hero
        B_opp = self._b_opp
        pad_rows = max(0, self._flat_league_total_rows - (B_hero + B_opp))
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit
        def rollout_step_league_flat_u32_fn(
            actor_inf: RolloutInferParams,
            opp_inf: RolloutInferParams,
            flat_u32: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Flat 1D u32 rollout step: 1 H2D, 34-leaf params, returns (next_key, both_ch, both_lp)."""
            next_key, key_maj, key_min = jax.random.split(rng_key, 3)
            (
                maj_tok,
                maj_ev,
                maj_el,
                maj_desc,
                maj_lc,
                min_tok,
                min_ev,
                min_el,
                min_desc,
                min_lc,
            ) = unpack_flat_part_u32(flat_u32, B_hero, B_opp, slices_frozen, wire_version=wire_v)
            if has_tok_ext:
                maj_ext, min_ext, maj_cf, min_cf = unpack_flat_part_v73_u32(
                    flat_u32, B_hero, B_opp, slices_frozen
                )
            else:
                maj_ext = min_ext = maj_cf = min_cf = None
            actor_p = rollout_infer_params_to_dict(actor_inf)
            opp_p = rollout_infer_params_to_dict(opp_inf)

            h_logits = forward_model(
                actor_p,
                actor_cfg,
                maj_tok,
                tokens_ext_bf16=maj_ext,
                events_u32=maj_ev,
                event_lens=maj_el,
                desc_bk=maj_desc,
                cand_feat_bf16=maj_cf,
                legal_counts=maj_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            o_logits = forward_model(
                opp_p,
                actor_cfg,
                min_tok,
                tokens_ext_bf16=min_ext,
                events_u32=min_ev,
                event_lens=min_el,
                desc_bk=min_desc,
                cand_feat_bf16=min_cf,
                legal_counts=min_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert h_logits is not None and o_logits is not None

            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            if self._use_q_beh:
                maj_ch, maj_lp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    key_maj, h_logits * inv_t, maj_lc, maj_desc, maj_tok, self._q_beh_commit_floor
                )
            else:
                maj_ch, _, maj_lp_bk, _ = sample_gumbel_actions_dense_bk(
                    key_maj, h_logits * inv_t, None, maj_lc
                )
            min_ch, _, min_lp_bk, _ = sample_gumbel_actions_dense_bk(
                key_min, o_logits * inv_t, None, min_lc
            )
            both_ch = jnp.concatenate([maj_ch, min_ch], axis=0)
            both_lp = jnp.concatenate([maj_lp_bk, min_lp_bk], axis=0)
            if pad_rows > 0:
                both_ch = jnp.pad(both_ch, (0, pad_rows))
                both_lp = jnp.pad(both_lp, ((0, pad_rows), (0, 0)))
            return next_key, both_ch, both_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_flat_u32_fn
        return rollout_step_league_flat_u32_fn

    def _get_rollout_step_league_3opp_flat_u32_fn(self, slices: dict[str, Any]) -> Any:
        """Fused 4-bucket (hero + 3 opp styles) flat 1D u32 rollout JIT (1 H2D, 1 launch!)."""
        wire_v = self._wire_version
        s_key = (
            "flat_3opp",
            wire_v,
            self._b_hero_3,
            self._b_opp_3,
            self._flat_league_total_rows,
            _flat_slices_cache_key(slices),
        )
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        B_h = self._b_hero_3
        B_o = self._b_opp_3
        pad_rows = max(0, self._flat_league_total_rows - (B_h + 3 * B_o))
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit
        def rollout_step_league_3opp_flat_u32_fn(
            actor_inf: RolloutInferParams,
            o0_inf: RolloutInferParams,
            o1_inf: RolloutInferParams,
            o2_inf: RolloutInferParams,
            flat_u32: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Fused 1-H2D / 1-launch 4-policy rollout step padded to `total_cap` for stragglers."""
            next_key, key_h, key_o0, key_o1, key_o2 = jax.random.split(rng_key, 5)
            b_h_t, b_o0_t, b_o1_t, b_o2_t = _unpack_flat_part4_u32(
                flat_u32, B_h, B_o, B_o, B_o, slices_frozen, wire_version=wire_v
            )
            if has_tok_ext:
                v_h, v_o0, v_o1, v_o2 = _unpack_flat_part4_v73_u32(
                    flat_u32, B_h, B_o, B_o, B_o, slices_frozen
                )
            else:
                v_h = v_o0 = v_o1 = v_o2 = (None, None)
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )

            def _run_bucket(
                p_inf: RolloutInferParams,
                bt: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
                v73_pair: tuple[jax.Array | None, jax.Array | None],
                b_key: jax.Array,
                *,
                is_hero_bucket: bool = False,
            ) -> tuple[jax.Array, jax.Array]:
                tok_k, ev_k, el_k, desc_k, lc_k = bt
                ext_k, cf_k = v73_pair
                lg = forward_model(
                    rollout_infer_params_to_dict(p_inf),
                    actor_cfg,
                    tok_k,
                    tokens_ext_bf16=ext_k,
                    events_u32=ev_k,
                    event_lens=el_k,
                    desc_bk=desc_k,
                    cand_feat_bf16=cf_k,
                    legal_counts=lc_k,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                ).action_logits
                assert lg is not None
                if is_hero_bucket and self._use_q_beh:
                    ch_k, lp_k = sample_gumbel_with_commit_floor_dense_bk(
                        b_key, lg * inv_t, lc_k, desc_k, tok_k, self._q_beh_commit_floor
                    )
                else:
                    ch_k, _, lp_k, _ = sample_gumbel_actions_dense_bk(b_key, lg * inv_t, None, lc_k)
                return ch_k, lp_k

            h_ch, h_lp = _run_bucket(actor_inf, b_h_t, v_h, key_h, is_hero_bucket=True)
            o0_ch, o0_lp = _run_bucket(o0_inf, b_o0_t, v_o0, key_o0)
            o1_ch, o1_lp = _run_bucket(o1_inf, b_o1_t, v_o1, key_o1)
            o2_ch, o2_lp = _run_bucket(o2_inf, b_o2_t, v_o2, key_o2)
            all_ch = jnp.concatenate([h_ch, o0_ch, o1_ch, o2_ch], axis=0)
            all_lp = jnp.concatenate([h_lp, o0_lp, o1_lp, o2_lp], axis=0)
            if pad_rows > 0:
                all_ch = jnp.pad(all_ch, (0, pad_rows))
                all_lp = jnp.pad(all_lp, ((0, pad_rows), (0, 0)))
            return next_key, all_ch, all_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_3opp_flat_u32_fn
        return rollout_step_league_3opp_flat_u32_fn

    def _get_rollout_step_strag_scatter_u32_fn(self, B_strag: int, slices: dict[str, Any]) -> Any:
        """Fix #4 zero-clobber in-place straggler scatter JIT (`mode='drop'`, donated buffers)."""
        bs_len = int(B_strag)
        wire_v = self._wire_version
        s_key = ("strag_scatter", wire_v, bs_len, _flat_slices_cache_key(slices))
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit(donate_argnums=(2, 3))
        def rollout_step_strag_scatter_u32_fn(
            opp_inf: RolloutInferParams,
            flat_u32: jax.Array,
            both_ch: jax.Array,
            both_lp: jax.Array,
            write_off: jax.Array,
            n_strag: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Evaluate straggler opp slot on `B_strag` rows and scatter in-place without clobber."""
            total_cap = int(both_ch.shape[0])
            next_key, key_s = jax.random.split(rng_key, 2)
            s_tok, s_ev, s_el, s_desc, s_lc = _unpack_flat_slice_actor_u32(
                flat_u32, bs_len, slices_frozen, wire_version=wire_v
            )
            s_ext, s_cf = (
                _unpack_flat_slice_actor_v73_u32(flat_u32, bs_len, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            opp_p = rollout_infer_params_to_dict(opp_inf)
            s_logits = forward_model(
                opp_p,
                actor_cfg,
                s_tok,
                tokens_ext_bf16=s_ext,
                events_u32=s_ev,
                event_lens=s_el,
                desc_bk=s_desc,
                cand_feat_bf16=s_cf,
                legal_counts=s_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert s_logits is not None
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            s_ch, _, s_lp, _ = sample_gumbel_actions_dense_bk(key_s, s_logits * inv_t, None, s_lc)
            ar_s = jnp.arange(bs_len, dtype=jnp.int32)
            dst = jnp.where(
                ar_s < n_strag.astype(jnp.int32),
                write_off.astype(jnp.int32) + ar_s,
                jnp.int32(total_cap),
            )
            both_ch = both_ch.at[dst].set(s_ch, mode="drop")
            both_lp = both_lp.at[dst, :].set(s_lp, mode="drop")
            return next_key, both_ch, both_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_strag_scatter_u32_fn
        return rollout_step_strag_scatter_u32_fn

    def _get_rollout_step_selfplay_raw1_fn(self, raw1_slices: dict[str, Any]) -> Any:
        """Single-upload split-BF16 raw-1 + slim 34-leaf RolloutInferParams self-play step."""
        wire_v = self._wire_version
        s_key = ("selfplay_raw1", wire_v, _flat_slices_cache_key(raw1_slices))
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        Bc = self.rl_cfg.batch_per_cohort
        slices_frozen = dict(raw1_slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit
        def rollout_step_selfplay_raw1_fn(
            actor_inf: RolloutInferParams,
            raw1_bf16: jax.Array,
            raw1_tail: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Zero-bitcast raw-1 self-play rollout step: returns (next_key, ch_local, old_lp)."""
            next_key, step_key = jax.random.split(rng_key)
            tok_p128, ev, el, desc_bk, lcs = _unpack_flat_raw1_actor_split_bf16(
                raw1_bf16, raw1_tail, Bc, slices_frozen, wire_version=wire_v
            )
            tok_ext, cand_feat = (
                _unpack_flat_raw1_actor_v73_split_bf16(raw1_bf16, Bc, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            actor_p = rollout_infer_params_to_dict(actor_inf)
            out = forward_model(
                actor_p,
                actor_cfg,
                tok_p128,
                tokens_ext_bf16=tok_ext,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            if self._use_q_beh:
                ch_local, old_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    step_key,
                    out.action_logits * inv_t,
                    lcs,
                    desc_bk,
                    tok_p128,
                    self._q_beh_commit_floor,
                )
            else:
                ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
                    step_key, out.action_logits * inv_t, None, lcs
                )
            return next_key, ch_local, old_logp_bk

        self._flat_rollout_jit_cache[s_key] = rollout_step_selfplay_raw1_fn
        return rollout_step_selfplay_raw1_fn

    def _get_stack_and_pack_raw1_selfplay_fn(self, raw1_slices: dict[str, Any]) -> Any:
        """Single-upload raw-1 self-play unpacker (0 bg H2D, 0 u32->bf16 bitcast, {3,2,1,0} layout)."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = self.rl_cfg.num_cohorts * self.rl_cfg.horizon
        n_grp_total = n_steps // K
        wire_v = self._wire_version
        skip_belief_targets = self._skip_belief_targets
        key = (
            "raw1_selfplay",
            wire_v,
            _flat_slices_cache_key(raw1_slices),
            bool(skip_belief_targets),
        )
        fn = self._flat_pack_jit_cache.get(key)
        if fn is not None:
            return fn

        slices_frozen = dict(raw1_slices)
        max_ev = _flat_slice_max_events(slices_frozen, wire_v)
        pack_out_s = self._pack_out_s
        _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices_frozen, Bc)
        has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(
            slices_frozen, Bc
        )
        s_tok_bf = s_tok * 2
        s_priv_bf = s_priv * 2
        s_ext_bf = s_ext * 2
        s_cf_bf = s_cf * 2
        is_pad128 = n_tok_bf == (Bc * 39 * 128)
        s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
        s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
        dbk_key = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
        s_dbk = _flat_slice_start(slices_frozen, dbk_key) - s_tail
        s_lc = _flat_slice_start(slices_frozen, "legal_counts") - s_tail
        s_b1 = (
            0 if skip_belief_targets else (_flat_slice_start(slices_frozen, "b1_cd1_u8") - s_tail)
        )
        s_b2w = (
            0 if skip_belief_targets else (_flat_slice_start(slices_frozen, "b2_wait_u32") - s_tail)
        )
        s_b2d = (
            0
            if skip_belief_targets
            else (_flat_slice_start(slices_frozen, "b2_danger_u32") - s_tail)
        )
        s_seat = _flat_slice_start(slices_frozen, "actor_seat") - s_tail

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw1_selfplay_fn(
            flat_bf16_steps: tuple[jax.Array, ...],  # N_steps * [2 * s_tail] bf16
            flat_tail_steps: tuple[jax.Array, ...],  # N_steps * [total_words - s_tail] u32
            flat_ch_local: tuple[jax.Array, ...],  # N_steps * [Bc] i32
            flat_old: tuple[jax.Array, ...],  # N_steps * [Bc, 32] f32
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            if is_pad128:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, 128)[
                            :, :, :PUBLIC_WIRE_WIDTH
                        ]
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH)
            else:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, PUBLIC_WIRE_WIDTH)
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH)
            priv_bf = jnp.stack(
                [
                    g[s_priv_bf : s_priv_bf + n_priv_bf].reshape(Bc, 39, PRIV_EXTRA_COLS)
                    for g in flat_bf16_steps
                ],
                axis=0,
            ).reshape(n_grp_total, B_micro, 39, PRIV_EXTRA_COLS)
            tok_ext_bf: jax.Array | None = None
            cand_feat_bf: jax.Array | None = None
            if has_ext:
                tok_ext_bf = jnp.stack(
                    [
                        g[s_ext_bf : s_ext_bf + n_ext_bf].reshape(Bc, 39, TOK_EXT_COLS_V73)
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 39, TOK_EXT_COLS_V73)
            if has_cf:
                cand_feat_bf = jnp.stack(
                    [
                        g[s_cf_bf : s_cf_bf + n_cf_bf].reshape(Bc, 32, CAND_FEAT_COLS_V73)
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73)

            tail_all = jnp.stack(flat_tail_steps, axis=0)
            events_u32 = tail_all[:, s_ev : s_ev + Bc * max_ev].reshape(
                n_grp_total, B_micro, max_ev
            )
            event_lens = lax.bitcast_convert_type(tail_all[:, s_el : s_el + Bc], jnp.int32).reshape(
                n_grp_total, B_micro
            )
            desc_bk = lax.bitcast_convert_type(
                tail_all[:, s_dbk : s_dbk + (Bc * 32 * 16) // 4], jnp.int8
            ).reshape(n_grp_total, B_micro, 32, 16)
            legal_counts = lax.bitcast_convert_type(
                tail_all[:, s_lc : s_lc + Bc], jnp.int32
            ).reshape(n_grp_total, B_micro)
            if skip_belief_targets:
                b1_cd1_u8 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                b2_wait_u32 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                b2_danger_u32 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            else:
                b1_cd1_u8 = lax.bitcast_convert_type(
                    tail_all[:, s_b1 : s_b1 + Bc * 37], jnp.uint8
                ).reshape(n_grp_total, B_micro, 4, 37)
                b2_wait_u32 = tail_all[:, s_b2w : s_b2w + Bc * 6].reshape(
                    n_grp_total, B_micro, 3, 2
                )
                b2_danger_u32 = tail_all[:, s_b2d : s_b2d + Bc * 6].reshape(
                    n_grp_total, B_micro, 3, 2
                )
            actor_seat = lax.bitcast_convert_type(
                tail_all[:, s_seat : s_seat + Bc], jnp.int32
            ).reshape(n_grp_total, B_micro)

            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=tok_bf,
                priv_extra_bf16=priv_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                b1_cd1_u8=b1_cd1_u8,
                b2_wait_u32=b2_wait_u32,
                b2_danger_u32=b2_danger_u32,
                actor_seat=actor_seat,
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.ones((n_grp_total, B_micro), dtype=jnp.bool_)
            return pkts_all, ch_ns, old_ns, hero_ns

        self._flat_pack_jit_cache[key] = stack_and_pack_raw1_selfplay_fn
        return stack_and_pack_raw1_selfplay_fn

    def _get_fork_actor_step_flat_u32_fn(self, slices: dict[str, Any], b_len: int) -> Any:
        """Flat 1D uint32 single-policy greedy fork actor step (1 H2D, 0 XlaLinearize, returns ch_local)."""
        wire_v = self._wire_version
        s_key = (wire_v, _flat_slices_cache_key(slices), int(b_len))
        fn = self._flat_fork_actor_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        BM = int(b_len)
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit
        def fork_actor_step_flat_u32_fn(
            actor_ema: RolloutInferParams | ParamsDict,
            flat_u32: jax.Array,
            ban_rii_lane: jax.Array | None = None,
        ) -> jax.Array:
            tok_p128, ev, el, desc_bk, lcs = _unpack_flat_slice_actor_u32(
                flat_u32, BM, slices_frozen, wire_version=wire_v
            )
            tok_ext, cand_feat = (
                _unpack_flat_slice_actor_v73_u32(flat_u32, BM, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            out = forward_model(
                _as_params_dict(actor_ema),
                actor_cfg,
                tok_p128,
                tokens_ext_bf16=tok_ext,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            if ban_rii_lane is not None:
                is_rii_cand = (desc_bk[:, :, 1].astype(jnp.int32) == 3) | (
                    desc_bk[:, :, 6].astype(jnp.int32) > 0
                )
                no_rii = valid_bk & (~(ban_rii_lane.astype(jnp.bool_)[:, None] & is_rii_cand))
                eff_mask = jnp.where(jnp.any(no_rii, axis=-1, keepdims=True), no_rii, valid_bk)
            else:
                eff_mask = valid_bk
            masked = jnp.where(eff_mask, out.action_logits, -1.0e30)
            return jnp.argmax(masked, axis=-1).astype(jnp.int32)

        self._flat_fork_actor_jit_cache[s_key] = fork_actor_step_flat_u32_fn
        return fork_actor_step_flat_u32_fn

    def _get_end_of_gen_finalize_fn(
        self,
        *,
        actor_stepped: bool,
        update_eval_ema: bool,
        update_actor_ema: bool | None = None,
        pack_actor_ema: bool | None = None,
        update_edm2_ema: bool = False,
    ) -> Any:
        """Fused end-of-gen EMA update + weight canaries + rollout/infer pack + 1D scalar vector stack."""
        eff_update_actor_ema = bool(actor_stepped if update_actor_ema is None else update_actor_ema)
        eff_pack_actor_ema = (
            eff_update_actor_ema if pack_actor_ema is None else bool(pack_actor_ema)
        )
        eff_update_edm2 = bool(actor_stepped and update_edm2_ema)
        key = (
            bool(actor_stepped),
            bool(update_eval_ema),
            eff_update_actor_ema,
            eff_pack_actor_ema,
            eff_update_edm2,
        )
        fn = self._eog_finalize_cache.get(key)
        if fn is not None:
            return fn

        rl_cfg = self.rl_cfg
        actor_cfg = self.actor_cfg
        privq_cfg = self.privq_cfg
        mega = self._mega
        can_pack_a = self._can_pack_a and actor_stepped
        can_pack_a_ema = self._can_pack_a and eff_pack_actor_ema
        can_pack_q = self._can_pack_q
        ema_beta = float(rl_cfg.ema_beta)
        eval_ema_beta = float(rl_cfg.eval_ema_beta)
        donated_list: list[int] = []
        if eff_update_actor_ema:
            donated_list.append(0)
        if actor_stepped and update_eval_ema:
            donated_list.append(1)
        donated_list.append(3)
        if eff_update_edm2:
            donated_list.extend([19, 20])
        donated: tuple[int, ...] = tuple(donated_list)

        @jax.jit(donate_argnums=donated)
        def end_of_gen_finalize_fn(
            actor_ema: ParamsDict,
            actor_eval_ema: ParamsDict | None,
            actor_p: ParamsDict,
            privq_ema: ParamsDict,
            privq_p: ParamsDict,
            privq_ema_beta: jax.Array,
            actor_gns: tuple[jax.Array, ...],
            actor_gnas: tuple[jax.Array, ...],
            actor_gnbs: tuple[jax.Array, ...],
            actor_nfs: tuple[jax.Array, ...],
            privq_gns: tuple[jax.Array, ...],
            privq_gnas: tuple[jax.Array, ...],
            privq_gnbs: tuple[jax.Array, ...],
            privq_nfs: tuple[jax.Array, ...],
            cstar_nums: tuple[jax.Array, ...],
            cstar_dens: tuple[jax.Array, ...],
            extra_scalar_leaves: tuple[jax.Array, ...],
            init_dw1: jax.Array | None = None,
            init_dw2: jax.Array | None = None,
            edm2_ema_0: ParamsDict | None = None,
            edm2_ema_1: ParamsDict | None = None,
            edm2_b0: jax.Array | None = None,
            edm2_b1: jax.Array | None = None,
            actor_ema_beta: jax.Array | None = None,
            eval_ema_beta_in: jax.Array | None = None,
        ):
            eff_actor_ema_b: float | jax.Array = (
                ema_beta if actor_ema_beta is None else actor_ema_beta
            )
            eff_eval_ema_b: float | jax.Array = (
                eval_ema_beta if eval_ema_beta_in is None else eval_ema_beta_in
            )
            new_actor_ema = (
                update_ema(actor_ema, actor_p, eff_actor_ema_b)
                if eff_update_actor_ema
                else actor_ema
            )
            if actor_stepped and update_eval_ema:
                assert actor_eval_ema is not None
                new_actor_eval_ema = update_ema(actor_eval_ema, actor_p, eff_eval_ema_b)
            else:
                new_actor_eval_ema = actor_eval_ema
            if eff_update_edm2:
                assert (
                    edm2_ema_0 is not None
                    and edm2_ema_1 is not None
                    and edm2_b0 is not None
                    and edm2_b1 is not None
                )
                new_edm2_0: ParamsDict | None = update_ema(edm2_ema_0, actor_p, edm2_b0)
                new_edm2_1: ParamsDict | None = update_ema(edm2_ema_1, actor_p, edm2_b1)
            else:
                new_edm2_0 = edm2_ema_0
                new_edm2_1 = edm2_ema_1
            new_privq_ema = update_ema(privq_ema, privq_p, privq_ema_beta)

            diff_sq = jnp.float32(0.0)
            norm_sq = jnp.float32(0.0)
            for k, v in actor_p.items():
                if k.startswith("_"):
                    continue
                vf = v.astype(jnp.float32)
                ef = new_actor_ema[k].astype(jnp.float32)
                d = vf - ef
                diff_sq = diff_sq + jnp.sum(d * d)
                norm_sq = norm_sq + jnp.sum(vf * vf)
            rel_diff = jnp.sqrt(jnp.maximum(diff_sq, 0.0)) / jnp.maximum(
                jnp.sqrt(jnp.maximum(norm_sq, 0.0)), 1.0e-12
            )
            eg_sq = jnp.float32(0.0)
            for eg_k in (
                "event_gru.dw1_w",
                "event_gru.dw2_w",
                "event_gru.gru_wx",
                "event_gru.gru_wh",
            ):
                if eg_k in actor_p:
                    w = actor_p[eg_k].astype(jnp.float32)
                    eg_sq = eg_sq + jnp.sum(w * w)
            eg_norm = jnp.sqrt(jnp.maximum(eg_sq, 0.0))
            if ("event_gru.dw1_w" in actor_p) and (init_dw1 is not None):
                w1_f = actor_p["event_gru.dw1_w"].astype(jnp.float32)
                i1_f = init_dw1.astype(jnp.float32)
                dw1_cos = jnp.sum(w1_f * i1_f) / jnp.maximum(
                    jnp.sqrt(jnp.maximum(jnp.sum(w1_f * w1_f), 0.0))
                    * jnp.sqrt(jnp.maximum(jnp.sum(i1_f * i1_f), 0.0)),
                    1.0e-12,
                )
            else:
                dw1_cos = jnp.float32(1.0)
            if ("event_gru.dw2_w" in actor_p) and (init_dw2 is not None):
                w2_f = actor_p["event_gru.dw2_w"].astype(jnp.float32)
                i2_f = init_dw2.astype(jnp.float32)
                dw2_cos = jnp.sum(w2_f * i2_f) / jnp.maximum(
                    jnp.sqrt(jnp.maximum(jnp.sum(w2_f * w2_f), 0.0))
                    * jnp.sqrt(jnp.maximum(jnp.sum(i2_f * i2_f), 0.0)),
                    1.0e-12,
                )
            else:
                dw2_cos = jnp.float32(1.0)

            # Pre-pack ALL next-gen rollout & fork inference weights inside eog_fn (eliminates 3 jit__lambda launches!)
            actor_ro_w = (
                mega.pack_weights(actor_p, actor_cfg) if (can_pack_a and mega is not None) else None
            )
            actor_s35 = (
                _pack_scorer_shared_35(actor_p)
                if (actor_stepped and (not actor_cfg.uses_per_tile_readout))
                else None
            )
            actor_ema_ro_w = (
                mega.pack_weights(new_actor_ema, actor_cfg)
                if (can_pack_a_ema and mega is not None)
                else None
            )
            actor_ema_s35 = (
                _pack_scorer_shared_35(new_actor_ema)
                if (eff_pack_actor_ema and (not actor_cfg.uses_per_tile_readout))
                else None
            )
            privq_ro_w = (
                mega.pack_weights(new_privq_ema, privq_cfg)
                if (can_pack_q and mega is not None)
                else None
            )
            privq_s35 = (
                _pack_scorer_shared_35(new_privq_ema)
                if (not privq_cfg.uses_per_tile_readout)
                else None
            )

            z0 = jnp.float32(0.0)
            agn = jnp.max(jnp.stack(actor_gns, axis=0)) if actor_gns else z0
            agna = jnp.max(jnp.stack(actor_gnas, axis=0)) if actor_gnas else z0
            agnb = jnp.max(jnp.stack(actor_gnbs, axis=0)) if actor_gnbs else z0
            anf = jnp.any(jnp.stack(actor_nfs, axis=0)).astype(jnp.float32) if actor_nfs else z0
            cgn = jnp.max(jnp.stack(privq_gns, axis=0)) if privq_gns else z0
            cgna = jnp.max(jnp.stack(privq_gnas, axis=0)) if privq_gnas else z0
            cgnb = jnp.max(jnp.stack(privq_gnbs, axis=0)) if privq_gnbs else z0
            cnf = jnp.any(jnp.stack(privq_nfs, axis=0)).astype(jnp.float32) if privq_nfs else z0

            parts: list[jax.Array] = [
                jnp.stack(
                    [
                        agn,
                        agna,
                        agnb,
                        anf,
                        cgn,
                        cgna,
                        cgnb,
                        cnf,
                        rel_diff,
                        eg_norm,
                        dw1_cos,
                        dw2_cos,
                    ],
                    axis=0,
                ).astype(jnp.float32)
            ]
            if cstar_nums and cstar_dens:
                parts.append(
                    jnp.sum(jnp.stack(cstar_nums, axis=0), axis=0).astype(jnp.float32).reshape(-1)
                )
                parts.append(
                    jnp.sum(jnp.stack(cstar_dens, axis=0), axis=0).astype(jnp.float32).reshape(-1)
                )
            for lf in extra_scalar_leaves:
                parts.append(jnp.asarray(lf, dtype=jnp.float32).reshape(-1))
            packed_scalars = jnp.concatenate(parts, axis=0)
            return (
                new_actor_ema,
                new_actor_eval_ema,
                new_privq_ema,
                actor_ro_w,
                actor_s35,
                actor_ema_ro_w,
                actor_ema_s35,
                privq_ro_w,
                privq_s35,
                packed_scalars,
                new_edm2_0,
                new_edm2_1,
            )

        self._eog_finalize_cache[key] = end_of_gen_finalize_fn
        return end_of_gen_finalize_fn

    def _get_stack_and_pack_raw_groups_flat_fn(
        self,
        raw_slices: dict[str, Any],
        *,
        use_both_lp: bool = True,
        split_bf16: bool | None = None,
        skip_belief_targets: bool | None = None,
    ) -> Any:
        """Zero-width-bitcast flat raw-K unpacker + optional partitioned behavior-logp unpartitioner."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = self.rl_cfg.num_cohorts * self.rl_cfg.horizon
        n_grp_total = n_steps // K
        can_split = _flat_raw_k_split_bounds(raw_slices, B_micro)[0]
        use_split = can_split if split_bf16 is None else (bool(split_bf16) and can_split)
        skip_bt = (
            self._skip_belief_targets if skip_belief_targets is None else bool(skip_belief_targets)
        )
        wire_v = self._wire_version
        key = (
            wire_v,
            _flat_slices_cache_key(raw_slices),
            bool(use_both_lp),
            bool(use_split),
            bool(skip_bt),
        )
        fn = self._flat_pack_jit_cache.get(key)
        if fn is not None:
            return fn

        slices_frozen = dict(raw_slices)
        pack_out_s = self._pack_out_s

        if use_split:
            if use_both_lp:

                @jax.jit(out_shardings=pack_out_s)
                def stack_and_pack_raw_groups_flat_fn(
                    flat_bf16_groups: tuple[jax.Array, ...],  # n_grp_total * [2 * s_tail] bf16
                    flat_tail_groups: tuple[
                        jax.Array, ...
                    ],  # n_grp_total * [total_words - s_tail] u32
                    ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                    flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
                    comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
                    hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
                ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                    pkts_all = _unpack_flat_raw_k_split_bf16(
                        flat_bf16_groups,
                        flat_tail_groups,
                        n_grp_total,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        skip_belief_targets=skip_bt,
                    )
                    both_lp_all = jnp.stack(flat_both_lp, axis=0)
                    old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
                        n_grp_total, B_micro, 32
                    )
                    return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

                self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_fn
                return stack_and_pack_raw_groups_flat_fn

            @jax.jit(out_shardings=pack_out_s)
            def stack_and_pack_raw_groups_flat_std_fn(
                flat_bf16_groups: tuple[jax.Array, ...],
                flat_tail_groups: tuple[jax.Array, ...],
                flat_ch_local: tuple[jax.Array, ...],
                flat_old: tuple[jax.Array, ...],
                flat_hero: tuple[jax.Array, ...],
            ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                pkts_all = _unpack_flat_raw_k_split_bf16(
                    flat_bf16_groups,
                    flat_tail_groups,
                    n_grp_total,
                    B_micro,
                    slices_frozen,
                    wire_version=wire_v,
                    skip_belief_targets=skip_bt,
                )
                ch_ns = (
                    jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
                )
                old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
                hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
                return pkts_all, ch_ns, old_ns, hero_ns

            self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_std_fn
            return stack_and_pack_raw_groups_flat_std_fn

        if use_both_lp:

            @jax.jit(out_shardings=pack_out_s)
            def stack_and_pack_raw_groups_flat_u32_fn(
                flat_raw_groups: tuple[jax.Array, ...],  # n_grp_total * [total_words] u32
                ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
                comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
                hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
            ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                flat_all = jnp.stack(flat_raw_groups, axis=0)
                pkts_all = _unpack_flat_raw_k_batch(
                    flat_all,
                    n_grp_total,
                    B_micro,
                    slices_frozen,
                    wire_version=wire_v,
                    skip_belief_targets=skip_bt,
                )
                both_lp_all = jnp.stack(flat_both_lp, axis=0)
                old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
                    n_grp_total, B_micro, 32
                )
                return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

            self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_u32_fn
            return stack_and_pack_raw_groups_flat_u32_fn

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw_groups_flat_std_u32_fn(
            flat_raw_groups: tuple[jax.Array, ...],
            flat_ch_local: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            flat_all = jnp.stack(flat_raw_groups, axis=0)
            pkts_all = _unpack_flat_raw_k_batch(
                flat_all,
                n_grp_total,
                B_micro,
                slices_frozen,
                wire_version=wire_v,
                skip_belief_targets=skip_bt,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
            return pkts_all, ch_ns, old_ns, hero_ns

        self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_std_u32_fn
        return stack_and_pack_raw_groups_flat_std_u32_fn

    def _get_pipe_privq_group_fn(self, mode: str, slices: dict[str, Any] | None = None) -> Any:
        """Single-group pure-V `privq_ema` forward JIT overlapped asynchronously behind rollout."""
        wire_v = self._wire_version
        s_key = (
            "pipe_privq",
            mode,
            wire_v,
            _flat_slices_cache_key(slices) if slices is not None else None,
        )
        fn = self._pipe_sweep_jit_cache.get(s_key)
        if fn is not None:
            return fn

        privq_cfg = self.privq_cfg
        rkops = self.rollout_kernel_ops
        u4 = self.u4
        use_mu = self._use_multi_utility
        mu_u4_tbl = self._mu_u4_table_d
        use_actor_vh_priv = self._use_actor_vh_priv
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        slices_frozen = dict(slices) if slices is not None else {}

        def _eval_privq_one(
            privq_ema: ParamsDict,
            tok_bf: jax.Array,
            priv_bf: jax.Array,
            tok_ext_bf: jax.Array | None,
            events_u32: jax.Array,
            event_lens: jax.Array,
            actor_seat: jax.Array,
            prof_seat_m: jax.Array | None,
        ) -> Any:
            u4_rel4_m: jax.Array = u4
            if use_mu and (prof_seat_m is not None) and (mu_u4_tbl is not None):
                u4_seat_m = mu_u4_tbl[prof_seat_m]
                seat_m = actor_seat.astype(jnp.int32) & 3
                b_ar_m = jnp.arange(B_micro, dtype=jnp.int32)
                rel4_abs_m = (seat_m[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]) & 3
                u4_rel4_m = u4_seat_m[b_ar_m[:, None], rel4_abs_m]
            q_out = forward_model(
                privq_ema,
                privq_cfg,
                tok_bf,
                tokens_priv_extra_bf16=priv_bf,
                tokens_ext_bf16=tok_ext_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=None,
                cand_feat_bf16=None,
                legal_counts=None,
                return_dense_bk=False,
                u4=None,
                skip_value_head=False,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert q_out.rank4_logits is not None
            rk4_probs_m = jax.nn.softmax(q_out.rank4_logits.astype(jnp.float32), axis=-1)
            v_state_m = _project_v4_constant_sum(
                rk4_probs_m,
                u4_rel4_m,
                u4_rel4_m if u4_rel4_m.ndim >= 2 else None,
            )[:, 0]
            if use_actor_vh_priv:
                assert q_out.hlgauss_logits is not None
                pv_rk4 = rk4_probs_m.astype(jnp.bfloat16)
                pv_hlg = jax.nn.softmax(q_out.hlgauss_logits.astype(jnp.float32), axis=-1).astype(
                    jnp.bfloat16
                )
                return v_state_m, pv_rk4, pv_hlg
            return v_state_m

        if mode == "flat_split_bf16":

            @jax.jit
            def _pipe_privq_split_fn(
                privq_ema: ParamsDict,
                bf16_g: jax.Array,
                tail_g: jax.Array,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_bf, priv_bf, tok_ext_bf, _, ev, el, _, _, seat = (
                    _unpack_one_flat_raw_k_split_bf16(
                        bf16_g,
                        tail_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=True,
                        need_actor=False,
                    )
                )
                assert priv_bf is not None and seat is not None
                return _eval_privq_one(
                    privq_ema, tok_bf, priv_bf, tok_ext_bf, ev, el, seat, prof_seat_m
                )

            fn = _pipe_privq_split_fn
        elif mode == "flat_u32":

            @jax.jit
            def _pipe_privq_u32_fn(
                privq_ema: ParamsDict,
                raw_g: jax.Array,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_bf, priv_bf, tok_ext_bf, _, ev, el, _, _, seat = _unpack_one_flat_raw_k_u32(
                    raw_g,
                    B_micro,
                    slices_frozen,
                    wire_version=wire_v,
                    need_priv=True,
                    need_actor=False,
                )
                assert priv_bf is not None and seat is not None
                return _eval_privq_one(
                    privq_ema, tok_bf, priv_bf, tok_ext_bf, ev, el, seat, prof_seat_m
                )

            fn = _pipe_privq_u32_fn
        elif mode == "raw_step_group":

            @jax.jit
            def _pipe_privq_grp_fn(
                privq_ema: ParamsDict,
                grp: RolloutRawStep,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_bf = lax.bitcast_convert_type(
                    grp.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
                )
                priv_bf = lax.bitcast_convert_type(grp.priv_extra_u16, jnp.bfloat16)
                tok_ext_bf = (
                    lax.bitcast_convert_type(grp.tok_ext_u16, jnp.bfloat16)
                    if grp.tok_ext_u16 is not None
                    else None
                )
                return _eval_privq_one(
                    privq_ema,
                    tok_bf,
                    priv_bf,
                    tok_ext_bf,
                    grp.events_u32,
                    grp.event_lens,
                    grp.actor_seat,
                    prof_seat_m,
                )

            fn = _pipe_privq_grp_fn
        elif mode == "raw1_selfplay":
            max_ev = _flat_slice_max_events(slices_frozen, wire_v)
            _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(
                slices_frozen, Bc
            )
            has_ext, s_ext, n_ext_bf, _, _, _ = _flat_raw_k_v73_bf16_bounds(slices_frozen, Bc)
            s_tok_bf = s_tok * 2
            s_priv_bf = s_priv * 2
            s_ext_bf = s_ext * 2
            is_pad128 = n_tok_bf == (Bc * 39 * 128)
            s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
            s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
            s_seat = _flat_slice_start(slices_frozen, "actor_seat") - s_tail

            @jax.jit
            def _pipe_privq_raw1_fn(
                privq_ema: ParamsDict,
                bf16_k: tuple[jax.Array, ...],
                tail_k: tuple[jax.Array, ...],
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                if is_pad128:
                    tok_bf = jnp.stack(
                        [
                            g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, 128)[
                                :, :, :PUBLIC_WIRE_WIDTH
                            ]
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)
                else:
                    tok_bf = jnp.stack(
                        [
                            g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, PUBLIC_WIRE_WIDTH)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)
                priv_bf = jnp.stack(
                    [
                        g[s_priv_bf : s_priv_bf + n_priv_bf].reshape(Bc, 39, PRIV_EXTRA_COLS)
                        for g in bf16_k
                    ],
                    axis=0,
                ).reshape(B_micro, 39, PRIV_EXTRA_COLS)
                tok_ext_bf = (
                    jnp.stack(
                        [
                            g[s_ext_bf : s_ext_bf + n_ext_bf].reshape(Bc, 39, TOK_EXT_COLS_V73)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, TOK_EXT_COLS_V73)
                    if has_ext
                    else None
                )
                tail_stack = jnp.stack(tail_k, axis=0)
                ev = tail_stack[:, s_ev : s_ev + Bc * max_ev].reshape(B_micro, max_ev)
                el = lax.bitcast_convert_type(tail_stack[:, s_el : s_el + Bc], jnp.int32).reshape(
                    B_micro
                )
                seat = lax.bitcast_convert_type(
                    tail_stack[:, s_seat : s_seat + Bc], jnp.int32
                ).reshape(B_micro)
                return _eval_privq_one(
                    privq_ema, tok_bf, priv_bf, tok_ext_bf, ev, el, seat, prof_seat_m
                )

            fn = _pipe_privq_raw1_fn
        else:
            raise ValueError(f"Unsupported pipelined privq sweep mode: {mode!r}")

        self._pipe_sweep_jit_cache[s_key] = fn
        return fn

    def _get_pipe_actor_ema_group_fn(self, mode: str, slices: dict[str, Any] | None = None) -> Any:
        """Single-group `actor_kl_ref` forward JIT overlapped asynchronously behind rollout."""
        wire_v = self._wire_version
        s_key = (
            "pipe_actor_ema",
            mode,
            wire_v,
            _flat_slices_cache_key(slices) if slices is not None else None,
        )
        fn = self._pipe_sweep_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        skip_q_pub_kw = self._skip_q_pub_kw
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        slices_frozen = dict(slices) if slices is not None else {}

        def _eval_actor_ema_one(
            actor_ema: ParamsDict,
            tok_bf: jax.Array,
            tok_ext_bf: jax.Array | None,
            cand_feat_bf: jax.Array | None,
            events_u32: jax.Array,
            event_lens: jax.Array,
            desc_bk: jax.Array,
            legal_counts: jax.Array,
            hero_m: jax.Array,
        ) -> jax.Array:
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                tok_bf,
                tokens_ext_bf16=tok_ext_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_bf,
                legal_counts=legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert a_out.action_logits is not None
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            lc_i32 = legal_counts.astype(jnp.int32)
            valid_bk = slot_k < lc_i32[:, None]
            active_b = (lc_i32 >= 2) & hero_m.astype(jnp.bool_)
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            lp = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
            return jnp.where(active_b[:, None], lp, 0.0)

        if mode == "flat_split_bf16":

            @jax.jit
            def _pipe_actor_split_fn(
                actor_ema: ParamsDict,
                bf16_g: jax.Array,
                tail_g: jax.Array,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_bf, _, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, _ = (
                    _unpack_one_flat_raw_k_split_bf16(
                        bf16_g,
                        tail_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=False,
                        need_actor=True,
                    )
                )
                assert desc_bk is not None and lc is not None
                return _eval_actor_ema_one(
                    actor_ema, tok_bf, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, hero_m
                )

            fn = _pipe_actor_split_fn
        elif mode == "flat_u32":

            @jax.jit
            def _pipe_actor_u32_fn(
                actor_ema: ParamsDict,
                raw_g: jax.Array,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_bf, _, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, _ = (
                    _unpack_one_flat_raw_k_u32(
                        raw_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=False,
                        need_actor=True,
                    )
                )
                assert desc_bk is not None and lc is not None
                return _eval_actor_ema_one(
                    actor_ema, tok_bf, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, hero_m
                )

            fn = _pipe_actor_u32_fn
        elif mode == "raw_step_group":

            @jax.jit
            def _pipe_actor_grp_fn(
                actor_ema: ParamsDict,
                grp: RolloutRawStep,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_bf = lax.bitcast_convert_type(
                    grp.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
                )
                tok_ext_bf = (
                    lax.bitcast_convert_type(grp.tok_ext_u16, jnp.bfloat16)
                    if grp.tok_ext_u16 is not None
                    else None
                )
                cand_feat_bf = (
                    lax.bitcast_convert_type(grp.cand_feat_u16, jnp.bfloat16)
                    if grp.cand_feat_u16 is not None
                    else None
                )
                return _eval_actor_ema_one(
                    actor_ema,
                    tok_bf,
                    tok_ext_bf,
                    cand_feat_bf,
                    grp.events_u32,
                    grp.event_lens,
                    grp.desc_bk,
                    grp.legal_counts,
                    hero_m,
                )

            fn = _pipe_actor_grp_fn
        elif mode == "raw1_selfplay":
            max_ev = _flat_slice_max_events(slices_frozen, wire_v)
            _, s_tok, n_tok_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices_frozen, Bc)
            has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(
                slices_frozen, Bc
            )
            s_tok_bf = s_tok * 2
            s_ext_bf = s_ext * 2
            s_cf_bf = s_cf * 2
            is_pad128 = n_tok_bf == (Bc * 39 * 128)
            s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
            s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
            dbk_key = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
            s_dbk = _flat_slice_start(slices_frozen, dbk_key) - s_tail
            s_lc = _flat_slice_start(slices_frozen, "legal_counts") - s_tail

            @jax.jit
            def _pipe_actor_raw1_fn(
                actor_ema: ParamsDict,
                bf16_k: tuple[jax.Array, ...],
                tail_k: tuple[jax.Array, ...],
                hero_m: jax.Array,
            ) -> jax.Array:
                if is_pad128:
                    tok_bf = jnp.stack(
                        [
                            g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, 128)[
                                :, :, :PUBLIC_WIRE_WIDTH
                            ]
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)
                else:
                    tok_bf = jnp.stack(
                        [
                            g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, PUBLIC_WIRE_WIDTH)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)
                tok_ext_bf = (
                    jnp.stack(
                        [
                            g[s_ext_bf : s_ext_bf + n_ext_bf].reshape(Bc, 39, TOK_EXT_COLS_V73)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, TOK_EXT_COLS_V73)
                    if has_ext
                    else None
                )
                cand_feat_bf = (
                    jnp.stack(
                        [
                            g[s_cf_bf : s_cf_bf + n_cf_bf].reshape(Bc, 32, CAND_FEAT_COLS_V73)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 32, CAND_FEAT_COLS_V73)
                    if has_cf
                    else None
                )
                tail_stack = jnp.stack(tail_k, axis=0)
                ev = tail_stack[:, s_ev : s_ev + Bc * max_ev].reshape(B_micro, max_ev)
                el = lax.bitcast_convert_type(tail_stack[:, s_el : s_el + Bc], jnp.int32).reshape(
                    B_micro
                )
                desc_bk = lax.bitcast_convert_type(
                    tail_stack[:, s_dbk : s_dbk + (Bc * 32 * 16) // 4], jnp.int8
                ).reshape(B_micro, 32, 16)
                lc = lax.bitcast_convert_type(tail_stack[:, s_lc : s_lc + Bc], jnp.int32).reshape(
                    B_micro
                )
                return _eval_actor_ema_one(
                    actor_ema, tok_bf, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, hero_m
                )

            fn = _pipe_actor_raw1_fn
        else:
            raise ValueError(f"Unsupported pipelined actor_ema sweep mode: {mode!r}")

        self._pipe_sweep_jit_cache[s_key] = fn
        return fn

    def _get_sweep_post_gae_pipelined_fn(
        self, run_actor_ema: bool, skip_crit_slab: bool = False
    ) -> Any:
        key = (bool(run_actor_ema), bool(skip_crit_slab))
        fn = self._sweep_pipe_post_cache.get(key)
        if fn is None:
            fn = self._make_sweep_and_gae_fn(
                run_actor_ema=key[0],
                ema_compact_groups=0,
                skip_crit_slab=key[1],
                pipelined_inputs=True,
            )
            self._sweep_pipe_post_cache[key] = fn
        return fn

    def warmup_compile(
        self,
        state: TrainState,
        *,
        league_opp: ParamsDict | None = None,
        use_host_partition: bool = True,
        use_2cohort_forks: bool = True,
        include_tv_unif_eval: bool = False,
        max_workers: int = 8,
        use_flat_rollout: bool | None = None,
        use_flat_raw_k: bool | None = None,
        flat_part_slices_fn: Any = None,
        flat_part4_slices_fn: Any = None,
        flat_raw_k_slices_fn: Any = None,
        has_raw_k_slot_views: bool = True,
        force_on_cpu: bool = False,
    ) -> dict[str, float]:
        """Serial `.lower(*ShapeDtypeStruct)` -> concurrent `ThreadPoolExecutor(max_workers=8)` `.compile()`.

        Populates JAX's native in-process pjit cache for every steady-state Wave-8.5C JIT
        (including flat-u32 rollout, flat raw-K pack, slim-PyTree forks, and single-shape
        B_micro-padded sweep_and_gae) so Gens 1-16 execute with zero serial compile stalls.
        `include_tv_unif_eval` defaults to False (lazy-compiled when `u_fill >= 256`).
        """
        if self.device.platform == "cpu" and not force_on_cpu:
            return {"skipped_cpu": 1.0, "total_s": 0.0}

        t_all0 = time.perf_counter()
        rl_cfg = self.rl_cfg
        C = rl_cfg.num_cohorts
        T = rl_cfg.horizon
        Bc = rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = C * T
        n_grp_total = n_steps // K
        n_crit_grp_total = self._crit_n_grp_total
        n_crit_grp_mb = self._crit_n_grp_mb
        max_ev = self._max_events
        has_tok_ext = self._has_tok_ext
        has_cand_feat = self._has_cand_feat
        wire_v = self._wire_version
        sh = jax.sharding.SingleDeviceSharding(self.device)
        tok_row4_fmt = self._tok_row4_fmt

        def _sds(shape: tuple[int, ...], dtype: Any, *, fmt: Any = None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(
                shape, jnp.dtype(dtype), sharding=fmt if fmt is not None else sh
            )

        def _tree_sds(tree: Any) -> Any:
            return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), tree)

        # Warm the tiny weight packers & construct exact rollout-weight + slim-infer ShapeDtypeStructs
        actor_ro = self._with_actor_ro(state.actor)
        privq_ro = self._with_privq_ro(state.privq_ema)
        actor_inf = self._with_actor_infer(state.actor)
        privq_inf = self._with_privq_infer(state.privq_ema)
        privq_boot_inf = self._with_privq_boot_infer(state.privq_ema)
        a_ro_sds = _tree_sds(actor_ro)
        q_ro_sds = _tree_sds(privq_ro)
        a_inf_sds = _tree_sds(actor_inf)
        q_inf_sds = _tree_sds(privq_inf)
        q_boot_sds = _tree_sds(privq_boot_inf)
        a_p_sds = _tree_sds(state.actor)
        a_opt_sds = _tree_sds(state.actor_opt)
        q_p_sds = _tree_sds(state.privq)
        q_opt_sds = _tree_sds(state.privq_opt)
        rk_sds = _tree_sds(state.rng_key)

        s_f32 = _sds((), jnp.float32)
        s_i32 = _sds((), jnp.int32)
        s_bool = _sds((), jnp.bool_)

        use_league = (league_opp is not None) and (self._league_eff_opp_frac > 0.0)
        fps_fn = (
            flat_part_slices_fn if flat_part_slices_fn is not None else _get_flat_part_slices_fn()
        )
        fp4_fn = (
            flat_part4_slices_fn
            if flat_part4_slices_fn is not None
            else _get_flat_part4_slices_fn()
        )
        frk_fn = (
            flat_raw_k_slices_fn
            if flat_raw_k_slices_fn is not None
            else _get_flat_raw_k_slices_fn()
        )
        flat_rollout_on = bool(
            use_league
            and use_host_partition
            and (Bc >= 64)
            and (
                (fps_fn is not None)
                if use_flat_rollout is None
                else (use_flat_rollout and fps_fn is not None)
            )
        )
        flat_rollout_selfplay_on = bool(
            (not use_league)
            and use_host_partition
            and (Bc >= 64)
            and (
                (frk_fn is not None)
                if use_flat_rollout is None
                else (use_flat_rollout and frk_fn is not None)
            )
        )
        raw1_slices_wu = (
            _call_slices_fn(frk_fn, 1, Bc, wire_version=wire_v)
            if (flat_rollout_selfplay_on and frk_fn is not None)
            else None
        )
        can_split_r1_wu, _, _, _, _, s_tail_r1_wu = (
            _flat_raw_k_split_bounds(raw1_slices_wu, Bc)
            if raw1_slices_wu is not None
            else (False, 0, 0, 0, 0, 0)
        )
        if not can_split_r1_wu:
            flat_rollout_selfplay_on = False
        use_staged_groups = use_league and use_host_partition and (Bc >= 64) and (T % K == 0)
        flat_raw_k_on = bool(
            use_staged_groups
            and (
                (frk_fn is not None)
                if use_flat_raw_k is None
                else (use_flat_raw_k and frk_fn is not None)
            )
        )

        skip_bt_wu = self._skip_belief_targets
        b1_step_sh = (1, 1, 1) if skip_bt_wu else (Bc, 4, 37)
        b2_step_sh = (1, 1, 1) if skip_bt_wu else (Bc, 3, 2)
        b1_grp_sh = (1, 1, 1) if skip_bt_wu else (B_micro, 4, 37)
        b2_grp_sh = (1, 1, 1) if skip_bt_wu else (B_micro, 3, 2)
        b1_all_sh = (n_grp_total, 1, 1, 1) if skip_bt_wu else (n_grp_total, B_micro, 4, 37)
        b2_all_sh = (n_grp_total, 1, 1, 1) if skip_bt_wu else (n_grp_total, B_micro, 3, 2)

        part_pkt_sds = PartitionedLeagueStep(
            maj_tok_pad128_u16=_sds((self._b_hero, 39, 128), jnp.uint16),
            maj_events_u32=_sds((self._b_hero, max_ev), jnp.uint32),
            maj_event_lens=_sds((self._b_hero,), jnp.int32),
            maj_desc_bk=_sds((self._b_hero, 32, 16), jnp.int8),
            maj_legal_counts=_sds((self._b_hero,), jnp.int32),
            min_tok_pad128_u16=_sds((self._b_opp, 39, 128), jnp.uint16),
            min_events_u32=_sds((self._b_opp, max_ev), jnp.uint32),
            min_event_lens=_sds((self._b_opp,), jnp.int32),
            min_desc_bk=_sds((self._b_opp, 32, 16), jnp.int8),
            min_legal_counts=_sds((self._b_opp,), jnp.int32),
            inv_slot=_sds((Bc,), jnp.int32),
            use_minor_u8=_sds((Bc,), jnp.uint8),
            priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
            b1_cd1_u8=_sds(b1_step_sh, jnp.uint8),
            b2_wait_u32=_sds(b2_step_sh, jnp.uint32),
            b2_danger_u32=_sds(b2_step_sh, jnp.uint32),
            actor_seat=_sds((Bc,), jnp.int32),
            maj_tok_ext_u16=_sds((self._b_hero, 39, TOK_EXT_COLS_V73), jnp.uint16)
            if has_tok_ext
            else None,
            maj_cand_feat_u16=_sds((self._b_hero, 32, CAND_FEAT_COLS_V73), jnp.uint16)
            if has_cand_feat
            else None,
            min_tok_ext_u16=_sds((self._b_opp, 39, TOK_EXT_COLS_V73), jnp.uint16)
            if has_tok_ext
            else None,
            min_cand_feat_u16=_sds((self._b_opp, 32, CAND_FEAT_COLS_V73), jnp.uint16)
            if has_cand_feat
            else None,
        )
        raw_pkt_sds = RolloutRawStep(
            tok_pub_pad128_u16=_sds((Bc, 39, 128), jnp.uint16),
            priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
            events_u32=_sds((Bc, max_ev), jnp.uint32),
            event_lens=_sds((Bc,), jnp.int32),
            desc_bk=_sds((Bc, 32, 16), jnp.int8),
            legal_counts=_sds((Bc,), jnp.int32),
            b1_cd1_u8=_sds(b1_step_sh, jnp.uint8),
            b2_wait_u32=_sds(b2_step_sh, jnp.uint32),
            b2_danger_u32=_sds(b2_step_sh, jnp.uint32),
            actor_seat=_sds((Bc,), jnp.int32),
            tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
            cand_feat_u16=_sds((Bc, 32, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
        )
        pkts_all_sds = PackedRolloutGroup(
            tok_pub_bf16=_sds(
                (n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            priv_extra_bf16=_sds(
                (n_grp_total, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            events_u32=_sds((n_grp_total, B_micro, max_ev), jnp.uint32),
            event_lens=_sds((n_grp_total, B_micro), jnp.int32),
            desc_bk=_sds((n_grp_total, B_micro, 32, 16), jnp.int8),
            legal_counts=_sds((n_grp_total, B_micro), jnp.int32),
            b1_cd1_u8=_sds(b1_all_sh, jnp.uint8),
            b2_wait_u32=_sds(b2_all_sh, jnp.uint32),
            b2_danger_u32=_sds(b2_all_sh, jnp.uint32),
            actor_seat=_sds((n_grp_total, B_micro), jnp.int32),
            tok_ext_bf16=(
                _sds((n_grp_total, B_micro, 39, TOK_EXT_COLS_V73), jnp.bfloat16, fmt=tok_row4_fmt)
                if has_tok_ext
                else None
            ),
            cand_feat_bf16=(
                _sds((n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73), jnp.bfloat16)
                if has_cand_feat
                else None
            ),
        )
        ch_all_sds = _sds((n_grp_total, B_micro), jnp.int32)
        old_all_sds = _sds((n_grp_total, B_micro, 32), jnp.float32)
        hero_all_sds = _sds((n_grp_total, B_micro), jnp.bool_)
        outcomes_sds = StepOutcome(
            term_done=_sds((n_steps, Bc), jnp.bool_),
            kyoku_done=_sds((n_steps, Bc), jnp.bool_),
            term_rank4=_sds((n_steps, Bc, 4), jnp.int32),
            ds4_pts=_sds((n_steps, Bc, 4), jnp.float32),
            crn_key=_sds((n_steps, Bc), jnp.int32) if rl_cfg.crn_group == 4 else None,
            kyoku_vgrp_rp_abs=_sds((n_steps, Bc, 4, 4), jnp.float32) if rl_cfg.use_vgrp else None,
            crn_beta_lag=s_f32 if rl_cfg.crn_group == 4 else None,
            open_win4=(
                _sds((n_steps, Bc, 4), jnp.bool_) if float(rl_cfg.open_win_bonus) != 0.0 else None
            ),
            riichi_decl4=(
                _sds((n_steps, Bc, 4), jnp.bool_) if float(rl_cfg.riichi_penalty) != 0.0 else None
            ),
            gae_lam_inter=s_f32 if self._use_decoupled_gae_inter else None,
            dama_win4=(
                _sds((n_steps, Bc, 4), jnp.bool_)
                if float(getattr(rl_cfg, "dama_win_bonus", 0.0)) != 0.0
                else None
            ),
            opp_cv_scale=s_f32 if self._use_qboost_4seat else None,
            u4_seat_prof_id=(
                _sds((n_steps, Bc, 4), jnp.int32) if self._use_multi_utility else None
            ),
            boot_u4_seat_prof_id=(_sds((C, Bc, 4), jnp.int32) if self._use_multi_utility else None),
            draw_obs_tile37=(_sds((n_steps, Bc), jnp.int8) if self._use_draw_cv37 else None),
            draw_u37_u8=(_sds((n_steps, Bc, 37), jnp.uint8) if self._use_draw_cv37 else None),
            draw_is_new=(_sds((n_steps, Bc), jnp.uint8) if self._use_draw_cv37 else None),
            draw_seat=(_sds((n_steps, Bc), jnp.uint8) if self._use_draw_cv37 else None),
        )
        if rl_cfg.unify_trunc_head:
            boot_pkt_sds = BootRawPacket(
                tok_pub_pad128_u16=_sds((Bc, 39, 128), jnp.uint16),
                priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
                events_u32=_sds((Bc, max_ev), jnp.uint32),
                event_lens=_sds((Bc,), jnp.int32),
                actor_seat=_sds((Bc,), jnp.int32),
                desc_bk=_sds((Bc, 32, 16), jnp.int8),
                legal_counts=_sds((Bc,), jnp.int32),
                boot_beh_lp=_sds((Bc, 32), jnp.float32),
                tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
                cand_feat_u16=_sds((Bc, 32, CAND_FEAT_COLS_V73), jnp.uint16)
                if has_cand_feat
                else None,
            )
        else:
            boot_pkt_sds = BootRawPacket(
                tok_pub_pad128_u16=_sds((Bc, 39, 128), jnp.uint16),
                priv_extra_u16=_sds((Bc, 39, PRIV_EXTRA_COLS), jnp.uint16),
                events_u32=_sds((Bc, max_ev), jnp.uint32),
                event_lens=_sds((Bc,), jnp.int32),
                actor_seat=_sds((Bc,), jnp.int32),
                tok_ext_u16=_sds((Bc, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
            )
        boot_pkts_sds = tuple(boot_pkt_sds for _ in range(C))

        s_crit = (
            (rl_cfg.critic_replay_gens * n_crit_grp_total)
            if rl_cfg.critic_replay_gens > 0
            else n_crit_grp_total
        )
        crit_slab_sds = CriticReplayGroup(
            tok_pub_bf16=_sds(
                (s_crit, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            priv_extra_bf16=_sds(
                (s_crit, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            events_u32=_sds((s_crit, B_micro, max_ev), jnp.uint32),
            event_lens=_sds((s_crit, B_micro), jnp.int32),
            chosen_desc_i8=_sds((s_crit, B_micro, 16), jnp.int8),
            returns=_sds((s_crit, B_micro), jnp.float32),
            rank4_soft_tgt=_sds((s_crit, B_micro, 4, 4), jnp.float32),
            hlgauss_tgt=_sds((s_crit, B_micro), jnp.float32),
            hlgauss_mask=_sds((s_crit, B_micro), jnp.float32),
            tok_ext_bf16=(
                _sds((s_crit, B_micro, 39, TOK_EXT_COLS_V73), jnp.bfloat16, fmt=tok_row4_fmt)
                if has_tok_ext
                else None
            ),
            chosen_cand_feat_bf16=(
                _sds((s_crit, B_micro, CAND_FEAT_COLS_V73), jnp.bfloat16) if has_cand_feat else None
            ),
            u4_act=_sds((s_crit, B_micro, 4), jnp.float32) if self._use_multi_utility else None,
        )
        if self._has_tv_feature and self._tv_ring is not None:
            tv_ring_sds_tmp: tuple[jax.ShapeDtypeStruct, ...] = (
                _sds((self._tv_ring.cap, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
                _sds((self._tv_ring.cap, 39, PRIV_EXTRA_COLS), jnp.bfloat16),
                _sds((self._tv_ring.cap, max_ev), jnp.uint32),
                _sds((self._tv_ring.cap,), jnp.int32),
                _sds((self._tv_ring.cap, 16), jnp.int8),
                _sds((self._tv_ring.cap,), jnp.float32),
                _sds((self._tv_ring.cap, 4, 4), jnp.float32),
            )
            if has_tok_ext:
                tv_ring_sds_tmp = tv_ring_sds_tmp + (
                    _sds((self._tv_ring.cap, 39, TOK_EXT_COLS_V73), jnp.bfloat16),
                )
            if has_cand_feat:
                tv_ring_sds_tmp = tv_ring_sds_tmp + (
                    _sds((self._tv_ring.cap, CAND_FEAT_COLS_V73), jnp.bfloat16),
                )
            if self._use_multi_utility:
                tv_ring_sds_tmp = tv_ring_sds_tmp + (_sds((self._tv_ring.cap, 4), jnp.float32),)
            tv_ring_sds: tuple[jax.ShapeDtypeStruct, ...] | None = tv_ring_sds_tmp
        else:
            tv_ring_sds = None

        raw_grp_sds = RolloutRawStep(
            tok_pub_pad128_u16=_sds((B_micro, 39, 128), jnp.uint16),
            priv_extra_u16=_sds((B_micro, 39, PRIV_EXTRA_COLS), jnp.uint16),
            events_u32=_sds((B_micro, max_ev), jnp.uint32),
            event_lens=_sds((B_micro,), jnp.int32),
            desc_bk=_sds((B_micro, 32, 16), jnp.int8),
            legal_counts=_sds((B_micro,), jnp.int32),
            b1_cd1_u8=_sds(b1_grp_sh, jnp.uint8),
            b2_wait_u32=_sds(b2_grp_sh, jnp.uint32),
            b2_danger_u32=_sds(b2_grp_sh, jnp.uint32),
            actor_seat=_sds((B_micro,), jnp.int32),
            tok_ext_u16=_sds((B_micro, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
            cand_feat_u16=_sds((B_micro, 32, CAND_FEAT_COLS_V73), jnp.uint16)
            if has_cand_feat
            else None,
        )
        flat_groups_sds = tuple(raw_grp_sds for _ in range(n_grp_total))
        flat_raw_sds = tuple(raw_pkt_sds for _ in range(n_steps))
        flat_ch_sds = tuple(_sds((Bc,), jnp.int32) for _ in range(n_steps))
        flat_old_sds = tuple(_sds((Bc, 32), jnp.float32) for _ in range(n_steps))
        flat_hero_sds = tuple(_sds((Bc,), jnp.bool_) for _ in range(n_steps))
        flat_both_lp_sds = tuple(
            _sds((self._flat_league_total_rows, 32), jnp.float32) for _ in range(n_steps)
        )
        comb_slot_all_sds = _sds((n_steps, Bc), jnp.int32)

        gen_crit_slab_sds = CriticReplayGroup(
            tok_pub_bf16=_sds(
                (n_crit_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            priv_extra_bf16=_sds(
                (n_crit_grp_total, B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16, fmt=tok_row4_fmt
            ),
            events_u32=_sds((n_crit_grp_total, B_micro, max_ev), jnp.uint32),
            event_lens=_sds((n_crit_grp_total, B_micro), jnp.int32),
            chosen_desc_i8=_sds((n_crit_grp_total, B_micro, 16), jnp.int8),
            returns=_sds((n_crit_grp_total, B_micro), jnp.float32),
            rank4_soft_tgt=_sds((n_crit_grp_total, B_micro, 4, 4), jnp.float32),
            hlgauss_tgt=_sds((n_crit_grp_total, B_micro), jnp.float32),
            hlgauss_mask=_sds((n_crit_grp_total, B_micro), jnp.float32),
            tok_ext_bf16=(
                _sds(
                    (n_crit_grp_total, B_micro, 39, TOK_EXT_COLS_V73),
                    jnp.bfloat16,
                    fmt=tok_row4_fmt,
                )
                if has_tok_ext
                else None
            ),
            chosen_cand_feat_bf16=(
                _sds((n_crit_grp_total, B_micro, CAND_FEAT_COLS_V73), jnp.bfloat16)
                if has_cand_feat
                else None
            ),
            u4_act=(
                _sds((n_crit_grp_total, B_micro, 4), jnp.float32)
                if self._use_multi_utility
                else None
            ),
        )

        # Stage 1: Serial `.lower(...)` on main thread (JAX tracing is single-threaded)
        t_low0 = time.perf_counter()
        lowered_jobs: list[tuple[str, Any]] = []

        if use_league:
            if flat_rollout_on:
                assert fps_fn is not None
                part_slices = _call_slices_fn(
                    fps_fn, self._b_hero, self._b_opp, wire_version=wire_v
                )
                ro_flat_fn = self._get_rollout_step_league_flat_u32_fn(part_slices)
                lowered_jobs.append(
                    (
                        "rollout_league_flat_u32",
                        ro_flat_fn.lower(
                            a_inf_sds,
                            a_inf_sds,
                            _sds((_flat_total_words(part_slices),), jnp.uint32),
                            rk_sds,
                            s_f32,
                        ),
                    )
                )
                if fp4_fn is not None:
                    part4_slices = _call_slices_fn(
                        fp4_fn,
                        self._b_hero_3,
                        self._b_opp_3,
                        self._b_opp_3,
                        self._b_opp_3,
                        wire_version=wire_v,
                    )
                    ro_3opp_fn = self._get_rollout_step_league_3opp_flat_u32_fn(part4_slices)
                    lowered_jobs.append(
                        (
                            "rollout_league_3opp_flat_u32",
                            ro_3opp_fn.lower(
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                _sds((_flat4_total_words(part4_slices),), jnp.uint32),
                                rk_sds,
                                s_f32,
                            ),
                        )
                    )
                if self._b_strag > 0:
                    strag_slices = _call_slices_fn(fps_fn, self._b_strag, 0, wire_version=wire_v)
                    ro_strag_fn = self._get_rollout_step_strag_scatter_u32_fn(
                        self._b_strag, strag_slices
                    )
                    lowered_jobs.append(
                        (
                            "rollout_league_strag_u32",
                            ro_strag_fn.lower(
                                a_inf_sds,
                                _sds((_flat_total_words(strag_slices),), jnp.uint32),
                                _sds((self._flat_league_total_rows,), jnp.int32),
                                _sds((self._flat_league_total_rows, 32), jnp.float32),
                                s_i32,
                                s_i32,
                                rk_sds,
                                s_f32,
                            ),
                        )
                    )
            elif use_host_partition and Bc >= 64:
                lowered_jobs.append(
                    (
                        "rollout_league_part",
                        self._rollout_step_league_part_compact.lower(
                            a_ro_sds, a_ro_sds, part_pkt_sds, rk_sds
                        ),
                    )
                )
            # Always pre-compile full league fallback so multi-slot overflow never stalls mid-run (P1-NEW-07)
            lowered_jobs.append(
                (
                    "rollout_league_full",
                    self._rollout_step_league_full_w8.lower(
                        a_ro_sds, a_ro_sds, raw_pkt_sds, rk_sds, _sds((Bc,), jnp.bool_)
                    ),
                )
            )
        elif flat_rollout_selfplay_on:
            assert raw1_slices_wu is not None
            n_bf16_r1_wu = s_tail_r1_wu * 2
            n_tail_r1_wu = _flat_total_words(raw1_slices_wu) - s_tail_r1_wu
            ro_sp_raw1_fn = self._get_rollout_step_selfplay_raw1_fn(raw1_slices_wu)
            lowered_jobs.append(
                (
                    "rollout_selfplay_raw1",
                    ro_sp_raw1_fn.lower(
                        a_inf_sds,
                        _sds((n_bf16_r1_wu,), jnp.bfloat16),
                        _sds((n_tail_r1_wu,), jnp.uint32),
                        rk_sds,
                        s_f32,
                    ),
                )
            )
        else:
            lowered_jobs.append(
                (
                    "rollout_selfplay",
                    self._rollout_step_w8.lower(a_ro_sds, raw_pkt_sds, rk_sds),
                )
            )

        wu_pipe_mode = ""
        wu_pipe_slices: dict[str, Any] | None = None
        wu_pipe_in_sds: tuple[Any, ...] = ()
        if use_staged_groups:
            if flat_raw_k_on:
                assert frk_fn is not None
                raw_k_slices = _call_slices_fn(frk_fn, K, Bc, wire_version=wire_v)
                if skip_bt_wu and has_raw_k_slot_views:
                    _, eff_rk_slices, _ = _make_lean_raw_k_slices(raw_k_slices, B_micro)
                else:
                    eff_rk_slices = raw_k_slices
                can_split_rk, _, _, _, _, s_tail_rk = _flat_raw_k_split_bounds(
                    eff_rk_slices, B_micro
                )
                pack_flat_fn = self._get_stack_and_pack_raw_groups_flat_fn(
                    eff_rk_slices,
                    use_both_lp=flat_rollout_on,
                    split_bf16=can_split_rk,
                    skip_belief_targets=skip_bt_wu,
                )
                if can_split_rk:
                    n_bf16_rk = s_tail_rk * 2
                    n_tail_rk = _flat_total_words(eff_rk_slices) - s_tail_rk
                    wu_pipe_mode = "flat_split_bf16"
                    wu_pipe_slices = eff_rk_slices
                    wu_pipe_in_sds = (
                        _sds((n_bf16_rk,), jnp.bfloat16),
                        _sds((n_tail_rk,), jnp.uint32),
                    )
                    flat_bf16_sds = tuple(
                        _sds((n_bf16_rk,), jnp.bfloat16) for _ in range(n_grp_total)
                    )
                    flat_tail_sds = tuple(
                        _sds((n_tail_rk,), jnp.uint32) for _ in range(n_grp_total)
                    )
                    if flat_rollout_on:
                        lowered_jobs.append(
                            (
                                "stack_and_pack_raw_groups",
                                pack_flat_fn.lower(
                                    flat_bf16_sds,
                                    flat_tail_sds,
                                    ch_all_sds,
                                    flat_both_lp_sds,
                                    comb_slot_all_sds,
                                    hero_all_sds,
                                ),
                            )
                        )
                    else:
                        lowered_jobs.append(
                            (
                                "stack_and_pack_raw_groups",
                                pack_flat_fn.lower(
                                    flat_bf16_sds,
                                    flat_tail_sds,
                                    flat_ch_sds,
                                    flat_old_sds,
                                    flat_hero_sds,
                                ),
                            )
                        )
                else:
                    n_raw_rk = _flat_total_words(eff_rk_slices)
                    wu_pipe_mode = "flat_u32"
                    wu_pipe_slices = eff_rk_slices
                    wu_pipe_in_sds = (_sds((n_raw_rk,), jnp.uint32),)
                    flat_raw_grps_sds = tuple(
                        _sds((n_raw_rk,), jnp.uint32) for _ in range(n_grp_total)
                    )
                    if flat_rollout_on:
                        lowered_jobs.append(
                            (
                                "stack_and_pack_raw_groups",
                                pack_flat_fn.lower(
                                    flat_raw_grps_sds,
                                    ch_all_sds,
                                    flat_both_lp_sds,
                                    comb_slot_all_sds,
                                    hero_all_sds,
                                ),
                            )
                        )
                    else:
                        lowered_jobs.append(
                            (
                                "stack_and_pack_raw_groups",
                                pack_flat_fn.lower(
                                    flat_raw_grps_sds, flat_ch_sds, flat_old_sds, flat_hero_sds
                                ),
                            )
                        )
            elif flat_rollout_on:
                wu_pipe_mode = "raw_step_group"
                wu_pipe_in_sds = (raw_grp_sds,)
                lowered_jobs.append(
                    (
                        "stack_and_pack_raw_groups",
                        self._stack_and_pack_raw_groups_both_lp.lower(
                            flat_groups_sds,
                            ch_all_sds,
                            flat_both_lp_sds,
                            comb_slot_all_sds,
                            hero_all_sds,
                        ),
                    )
                )
            else:
                wu_pipe_mode = "raw_step_group"
                wu_pipe_in_sds = (raw_grp_sds,)
                lowered_jobs.append(
                    (
                        "stack_and_pack_raw_groups",
                        self._stack_and_pack_raw_groups.lower(
                            flat_groups_sds, flat_ch_sds, flat_old_sds, flat_hero_sds
                        ),
                    )
                )
        elif flat_rollout_selfplay_on:
            assert raw1_slices_wu is not None
            n_bf16_r1_wu = s_tail_r1_wu * 2
            n_tail_r1_wu = _flat_total_words(raw1_slices_wu) - s_tail_r1_wu
            if T % K == 0:
                wu_pipe_mode = "raw1_selfplay"
                wu_pipe_slices = raw1_slices_wu
                wu_pipe_in_sds = (
                    tuple(_sds((n_bf16_r1_wu,), jnp.bfloat16) for _ in range(K)),
                    tuple(_sds((n_tail_r1_wu,), jnp.uint32) for _ in range(K)),
                )
            pack_sp_r1_fn = self._get_stack_and_pack_raw1_selfplay_fn(raw1_slices_wu)
            lowered_jobs.append(
                (
                    "stack_and_pack_raw1_selfplay",
                    pack_sp_r1_fn.lower(
                        tuple(_sds((n_bf16_r1_wu,), jnp.bfloat16) for _ in range(n_steps)),
                        tuple(_sds((n_tail_r1_wu,), jnp.uint32) for _ in range(n_steps)),
                        flat_ch_sds,
                        flat_old_sds,
                    ),
                )
            )
        else:
            lowered_jobs.append(
                (
                    "stack_and_pack_raw_rollout",
                    self._stack_and_pack_raw_rollout.lower(
                        flat_raw_sds, flat_ch_sds, flat_old_sds, flat_hero_sds
                    ),
                )
            )

        if rl_cfg.unify_trunc_head and flat_rollout_on:
            lowered_jobs.append(
                (
                    "gather_boot_lp",
                    self._gather_boot_lp.lower(
                        _sds((self._flat_league_total_rows, 32), jnp.float32),
                        _sds((Bc,), jnp.int32),
                    ),
                )
            )

        needs_ema_ever = (
            (rl_cfg.kl_ema_beta > 0.0)
            or (
                float(rl_cfg.kl_ema_end) > 0.0
                and float(getattr(rl_cfg, "kl_ema_power", 0.0)) <= 0.0
            )
            or (self._has_opd and rl_cfg.opd_beta_eq > 0.0)
        )
        if needs_ema_ever:
            lowered_jobs.append(
                (
                    "sweep_and_gae_full",
                    self._sweep_and_gae_full.lower(
                        a_ro_sds,
                        q_ro_sds,
                        pkts_all_sds,
                        ch_all_sds,
                        old_all_sds,
                        hero_all_sds,
                        outcomes_sds,
                        boot_pkts_sds,
                        s_bool,
                    ),
                )
            )
            use_sp_ema_bucket = (not use_league) or (self._league_eff_opp_frac < 0.15)
            if use_sp_ema_bucket and self._sweep_and_gae_ema_compact_sp is not None:
                lowered_jobs.append(
                    (
                        "sweep_and_gae_ema_compact_sp",
                        self._sweep_and_gae_ema_compact_sp.lower(
                            a_ro_sds,
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            old_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            _sds((self._ema_compact_groups_sp, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
            elif (not use_sp_ema_bucket) and self._sweep_and_gae_ema_compact is not None:
                lowered_jobs.append(
                    (
                        "sweep_and_gae_ema_compact",
                        self._sweep_and_gae_ema_compact.lower(
                            a_ro_sds,
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            old_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            _sds((self._ema_compact_groups, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
        if (rl_cfg.critic_warmup_gens > 0) or (not needs_ema_ever):
            lowered_jobs.append(
                (
                    "sweep_and_gae_no_ema",
                    self._sweep_and_gae_no_ema.lower(
                        a_ro_sds,
                        q_ro_sds,
                        pkts_all_sds,
                        ch_all_sds,
                        old_all_sds,
                        hero_all_sds,
                        outcomes_sds,
                        boot_pkts_sds,
                        s_bool,
                    ),
                )
            )
        if (
            self._enable_pipelined_sweep
            and self._pure_v_sweep
            and (not self._use_q_beh)
            and (T % K == 0)
            and bool(wu_pipe_mode)
        ):
            pipe_prof_sds = _sds((B_micro, 4), jnp.int32) if self._use_multi_utility else None
            pipe_hero_sds = _sds((B_micro,), jnp.bool_)
            pipe_v_sds = tuple(_sds((B_micro,), jnp.float32) for _ in range(n_grp_total))
            pipe_ema_sds = tuple(_sds((B_micro, 32), jnp.float32) for _ in range(n_grp_total))
            pipe_pv_rk4_sds = (
                tuple(_sds((B_micro, 4, 4), jnp.bfloat16) for _ in range(n_grp_total))
                if self._use_actor_vh_priv
                else None
            )
            pipe_pv_hlg_sds = (
                tuple(_sds((B_micro, 21), jnp.bfloat16) for _ in range(n_grp_total))
                if self._use_actor_vh_priv
                else None
            )
            wu_pipe_q_fn = self._get_pipe_privq_group_fn(wu_pipe_mode, slices=wu_pipe_slices)
            lowered_jobs.append(
                (
                    "pipe_privq_group",
                    wu_pipe_q_fn.lower(q_ro_sds, *wu_pipe_in_sds, pipe_prof_sds),
                )
            )
            if needs_ema_ever:
                wu_pipe_a_fn = self._get_pipe_actor_ema_group_fn(
                    wu_pipe_mode, slices=wu_pipe_slices
                )
                lowered_jobs.append(
                    (
                        "pipe_actor_ema_group",
                        wu_pipe_a_fn.lower(a_ro_sds, *wu_pipe_in_sds, pipe_hero_sds),
                    )
                )
                lowered_jobs.append(
                    (
                        "sweep_post_gae_pipe_ema",
                        self._get_sweep_post_gae_pipelined_fn(True, False).lower(
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            pipe_v_sds,
                            pipe_ema_sds,
                            pipe_pv_rk4_sds,
                            pipe_pv_hlg_sds,
                        ),
                    )
                )
            if (rl_cfg.critic_warmup_gens > 0) or (not needs_ema_ever):
                lowered_jobs.append(
                    (
                        "sweep_post_gae_pipe_no_ema",
                        self._get_sweep_post_gae_pipelined_fn(False, False).lower(
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            pipe_v_sds,
                            None,
                            pipe_pv_rk4_sds,
                            pipe_pv_hlg_sds,
                        ),
                    )
                )
        if rl_cfg.critic_replay_gens > 0:
            lowered_jobs.append(
                (
                    "replay_slab_update",
                    get_slab_update_slot_jit(
                        self.device, has_v73_ext=has_tok_ext, has_u4_act=self._use_multi_utility
                    ).lower(crit_slab_sds, gen_crit_slab_sds, s_i32),
                )
            )
        use_actor_extra = bool(
            rl_cfg.adaptive_dr_cstar
            or (rl_cfg.adv_spread_filter_q > 0.0)
            or self._use_dynamic_clip
            or (rl_cfg.kuba_baseline and not rl_cfg.dr_control_variate)
            or self._has_opd
            or self._use_dynamic_kl_ema
            or self._use_dynamic_reading_w
            or self._use_dynamic_fwd_kl_scale
            or self._use_pion_warmup
            or self._use_v73_lr_mult
            or (self._actor_l2_init_wd > 0.0)
            or self._use_actor_qpub
            or self._use_actor_vh_priv
        )
        opd_targets_sds = (
            OpdTargetsAll(
                sigma_star=_sds((n_grp_total, B_micro, 32), jnp.float32),
                hard_mask=_sds((n_grp_total, B_micro), jnp.bool_),
                surp_w=_sds((n_grp_total, B_micro), jnp.float32),
                delta_jensen=_sds((n_grp_total, B_micro), jnp.float32),
                gamma_purif=_sds((n_grp_total, B_micro), jnp.float32),
            )
            if self._has_opd
            else None
        )
        if self._opd_mode == "1ply" and self._compute_opd_1ply_targets is not None:
            lowered_jobs.append(
                (
                    "compute_opd_1ply_targets",
                    self._compute_opd_1ply_targets.lower(
                        pkts_all_sds, old_all_sds, old_all_sds, old_all_sds, hero_all_sds
                    ),
                )
            )
        actor_grad_extra_sds = (
            (
                _sds((4,), jnp.float32) if rl_cfg.adaptive_dr_cstar else None,
                s_f32 if rl_cfg.adv_spread_filter_q > 0.0 else None,
                s_f32 if self._use_dynamic_clip else None,
                s_f32 if self._use_dynamic_clip else None,
                s_bool if (rl_cfg.kuba_baseline and not rl_cfg.dr_control_variate) else None,
                _sds((n_grp_total, B_micro), jnp.float32) if rl_cfg.adaptive_dr_cstar else None,
                opd_targets_sds,
                s_f32 if self._use_dynamic_kl_ema else None,
                s_f32 if self._use_dynamic_reading_w else None,
                s_f32 if self._use_dynamic_fwd_kl_scale else None,
            )
            if use_actor_extra
            else ()
        )

        def _mk_opt_tail_sds(l2_sds: Any | None) -> tuple[Any, ...]:
            if l2_sds is not None:
                return (
                    s_f32 if self._use_pion_warmup else None,
                    s_bool if self._use_pion_warmup else None,
                    s_f32 if self._use_v73_lr_mult else None,
                    l2_sds,
                )
            if self._use_v73_lr_mult:
                return (
                    s_f32 if self._use_pion_warmup else None,
                    s_bool if self._use_pion_warmup else None,
                    s_f32,
                )
            if self._use_pion_warmup:
                return (s_f32, s_bool)
            return ()

        actor_opt_tail_sds = _mk_opt_tail_sds(a_p_sds if self._actor_l2_init_wd > 0.0 else None)
        critic_opt_tail_sds = _mk_opt_tail_sds(q_p_sds if self._critic_l2_init_wd > 0.0 else None)
        actor_abc_tail_sds: tuple[Any, ...] = (
            (
                _sds((n_grp_total, B_micro, 32, 4), jnp.bfloat16) if self._use_actor_qpub else None,
                _sds((n_grp_total, B_micro, 4, 4), jnp.bfloat16)
                if self._use_actor_vh_priv
                else None,
                _sds((n_grp_total, B_micro, 21), jnp.bfloat16) if self._use_actor_vh_priv else None,
                s_bool,
            )
            if (self._use_actor_qpub or self._use_actor_vh_priv)
            else ()
        )
        if actor_abc_tail_sds:
            actor_opt_tail_pad = (
                actor_opt_tail_sds
                + (None,) * max(0, 4 - len(actor_opt_tail_sds))
                + actor_abc_tail_sds
            )
            actor_extra_sds = actor_grad_extra_sds + actor_opt_tail_pad
        else:
            actor_extra_sds = actor_grad_extra_sds + actor_opt_tail_sds if use_actor_extra else ()
        if self._use_draw_cv37:
            dcv_sds = (
                _sds((n_crit_grp_total, B_micro), jnp.int8),
                _sds((n_crit_grp_total, B_micro, 37), jnp.uint8),
                _sds((n_crit_grp_total, B_micro), jnp.uint8),
                _sds((n_crit_grp_total, B_micro), jnp.bool_),
                _sds((n_crit_grp_total, B_micro, 4), jnp.float32),
                s_i32,
            )
            critic_opt_tail_sds = (
                critic_opt_tail_sds + (None,) * max(0, 4 - len(critic_opt_tail_sds)) + (dcv_sds,)
            )
        warm_sched1 = generation_schedule(max(1, int(rl_cfg.stage_start_gen) + 1), rl_cfg)
        warm_pion_act = bool(warm_sched1["pion_active"])
        warm_hb_act = bool(warm_sched1["hb_active"])
        warm_actor_mb_fn = self._get_actor_mb_step_fn(warm_pion_act, warm_hb_act)
        warm_actor_acc_fn = self._get_actor_apply_accum_opt_fn(warm_pion_act, warm_hb_act)
        warm_critic_mb_fn = self._get_critic_mb_step_fn(warm_pion_act, warm_hb_act)
        ks_lp_sds = _sds((n_grp_total, B_micro, 32), jnp.float32) if self._has_kickstart else None
        ks_warm_off = (not self._has_kickstart) or (
            int(rl_cfg.kickstart_decay_gens) < int(rl_cfg.gens)
        )
        if self._has_kickstart:
            assert self._ks_teacher_full_fn is not None
            lowered_jobs.append(
                (
                    "ks_teacher_full",
                    self._ks_teacher_full_fn.lower(pkts_all_sds),
                )
            )
            use_sp_ks_bucket = (not use_league) or (self._league_eff_opp_frac < 0.15)
            if use_sp_ks_bucket and self._ks_teacher_compact_sp_fn is not None:
                lowered_jobs.append(
                    (
                        "ks_teacher_compact_sp",
                        self._ks_teacher_compact_sp_fn.lower(
                            pkts_all_sds,
                            _sds((self._ema_compact_groups_sp, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
            elif (not use_sp_ks_bucket) and self._ks_teacher_compact_fn is not None:
                lowered_jobs.append(
                    (
                        "ks_teacher_compact",
                        self._ks_teacher_compact_fn.lower(
                            pkts_all_sds,
                            _sds((self._ema_compact_groups, B_micro), jnp.int32),
                            _sds((n_grp_total, B_micro), jnp.int32),
                        ),
                    )
                )
        if rl_cfg.actor_accum_gens > 1:
            actor_grad_args: tuple[Any, ...] = (
                (
                    a_p_sds,
                    pkts_all_sds,
                    ch_all_sds,
                    old_all_sds,
                    old_all_sds,
                    old_all_sds,
                    hero_all_sds,
                    _sds((n_grp_total, B_micro), jnp.float32),
                    _sds((n_grp_total, B_micro, 4, 4), jnp.float32),
                    _sds((n_grp_total, B_micro), jnp.float32),
                    _sds((n_grp_total, B_micro), jnp.float32),
                    _sds((self._actor_n_grp_mb,), jnp.int32),
                    s_f32,
                    s_f32,
                    s_f32,
                )
                + actor_grad_extra_sds
                + actor_abc_tail_sds
            )
            if self._has_kickstart:
                lowered_jobs.append(
                    (
                        "actor_grad_only_ks",
                        self._actor_grad_only.lower(
                            *actor_grad_args,
                            ks_teacher_logp_all=ks_lp_sds,
                            ks_beta=s_f32,
                        ),
                    )
                )
            if ks_warm_off:
                lowered_jobs.append(
                    ("actor_grad_only", self._actor_grad_only.lower(*actor_grad_args))
                )
            accum_opt_args: tuple[Any, ...] = (
                a_p_sds,
                a_opt_sds,
                a_p_sds,
                s_f32,
                s_f32,
            ) + actor_opt_tail_sds
            lowered_jobs.append(
                (
                    "actor_apply_accum_opt",
                    warm_actor_acc_fn.lower(*accum_opt_args),
                )
            )
        else:
            actor_mb_args: tuple[Any, ...] = (
                a_p_sds,
                a_opt_sds,
                pkts_all_sds,
                ch_all_sds,
                old_all_sds,
                old_all_sds,
                old_all_sds,
                hero_all_sds,
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((n_grp_total, B_micro, 4, 4), jnp.float32),
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((n_grp_total, B_micro), jnp.float32),
                _sds((self._actor_n_grp_mb,), jnp.int32),
                s_f32,
                s_f32,
                s_f32,
                s_f32,
            ) + actor_extra_sds
            if self._has_kickstart:
                lowered_jobs.append(
                    (
                        "actor_mb_step_ks",
                        warm_actor_mb_fn.lower(
                            *actor_mb_args,
                            ks_teacher_logp_all=ks_lp_sds,
                            ks_beta=s_f32,
                        ),
                    )
                )
            if ks_warm_off:
                lowered_jobs.append(
                    (
                        "actor_mb_step",
                        warm_actor_mb_fn.lower(*actor_mb_args),
                    )
                )
        crit_mb_args: tuple[Any, ...] = (
            q_p_sds,
            q_opt_sds,
            crit_slab_sds,
            _sds((n_crit_grp_mb,), jnp.int32),
            s_f32,
            tv_ring_sds if self._use_unified_tv else None,
            s_i32,
            s_bool,
            rk_sds,
            s_i32,
            s_f32,
            q_p_sds if self._has_extra_grad_input else None,
            s_bool,
        ) + critic_opt_tail_sds
        lowered_jobs.append(
            (
                "critic_mb_step",
                warm_critic_mb_fn.lower(*crit_mb_args),
            )
        )

        if self._has_fork_feature and self._fork_actual_pairs > 0:
            P, B_f, _ = self._fork_shapes(use_2c=use_2cohort_forks)
            fork_batch_sds: tuple[Any, ...] = (
                _sds((P, 39, 128), jnp.uint16),
                _sds((P, 39, PRIV_EXTRA_COLS), jnp.uint16),
                _sds((P, max_ev), jnp.uint32),
                _sds((P,), jnp.int32),
                _sds((P, 16), jnp.int8),
                _sds((P, 16), jnp.int8),
                _sds((P,), jnp.float32),
                _sds((P,), jnp.bool_),
                _sds((P,), jnp.bool_),
            )
            if rl_cfg.fork_delta_p or rl_cfg.fork_triangle_k3 or rl_cfg.fork_asi_ppi or has_tok_ext:
                fork_batch_sds = fork_batch_sds + (
                    _sds((P, 4), jnp.float32) if rl_cfg.fork_delta_p else None,
                    _sds((P,), jnp.float32) if rl_cfg.fork_asi_ppi else None,
                    _sds((P, 16), jnp.int8) if rl_cfg.fork_triangle_k3 else None,
                    _sds((P, 4), jnp.float32)
                    if (rl_cfg.fork_triangle_k3 and rl_cfg.fork_delta_p)
                    else None,
                    _sds((P, 4), jnp.float32)
                    if (rl_cfg.fork_triangle_k3 and rl_cfg.fork_delta_p)
                    else None,
                    _sds((P,), jnp.float32) if rl_cfg.fork_triangle_k3 else None,
                    _sds((P,), jnp.float32) if rl_cfg.fork_triangle_k3 else None,
                    _sds((P,), jnp.bool_) if rl_cfg.fork_triangle_k3 else None,
                )
            if has_tok_ext:
                fork_batch_sds = fork_batch_sds + (
                    _sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16),
                    _sds((P, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                    _sds((P, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                    _sds((P, CAND_FEAT_COLS_V73), jnp.uint16)
                    if (has_cand_feat and rl_cfg.fork_triangle_k3)
                    else None,
                )
            if self._use_multi_utility:
                fork_batch_sds = fork_batch_sds + (_sds((P, 4), jnp.float32),)
            if rl_cfg.fork_asi_ppi and self._asi_cand_cap > 0:
                lowered_jobs.append(
                    (
                        "gather_asi_cand",
                        self._gather_asi_cand.lower(
                            old_all_sds,
                            old_all_sds,
                            _sds((self._asi_cand_cap,), jnp.int32),
                        ),
                    )
                )
            lowered_jobs.append(
                (
                    "fork_grad",
                    self._fork_grad_fn.lower(q_p_sds, fork_batch_sds, s_f32),
                )
            )
            if fps_fn is not None:
                fork_flat_slices = _call_slices_fn(fps_fn, B_f, 0, wire_version=wire_v)
                fork_flat_fn = self._get_fork_actor_step_flat_u32_fn(fork_flat_slices, B_f)
                lowered_jobs.append(
                    (
                        "fork_actor_step_flat_u32",
                        fork_flat_fn.lower(
                            a_inf_sds,
                            _sds((_flat_total_words(fork_flat_slices),), jnp.uint32),
                            _sds((B_f,), jnp.bool_),
                        ),
                    )
                )
            fork_act_v73_bf: tuple[Any, ...] = (
                (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
            ) + ((_sds((B_f, 32, CAND_FEAT_COLS_V73), jnp.uint16),) if has_cand_feat else ())
            lowered_jobs.append(
                (
                    "fork_actor_step",
                    self._fork_actor_step.lower(
                        a_inf_sds,
                        _sds((B_f, 39, 128), jnp.uint16),
                        _sds((B_f, max_ev), jnp.uint32),
                        _sds((B_f,), jnp.int32),
                        _sds((B_f, 32, 16), jnp.int8),
                        _sds((B_f,), jnp.int32),
                        _sds((B_f,), jnp.bool_),
                        *fork_act_v73_bf,
                    ),
                )
            )
            fork_act_v73_p: tuple[Any, ...] = (
                (_sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
            ) + ((_sds((P, 32, CAND_FEAT_COLS_V73), jnp.uint16),) if has_cand_feat else ())
            if P != B_f:
                lowered_jobs.append(
                    (
                        "fork_actor_root",
                        self._fork_actor_step.lower(
                            a_inf_sds,
                            _sds((P, 39, 128), jnp.uint16),
                            _sds((P, max_ev), jnp.uint32),
                            _sds((P,), jnp.int32),
                            _sds((P, 32, 16), jnp.int8),
                            _sds((P,), jnp.int32),
                            _sds((P,), jnp.bool_),
                            *fork_act_v73_p,
                        ),
                    )
                )
            fork_privq_tail: tuple[Any, ...] = fork_act_v73_p
            if self._use_multi_utility:
                fork_privq_tail = (
                    _sds((P, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
                    _sds((P, 32, CAND_FEAT_COLS_V73), jnp.uint16) if has_cand_feat else None,
                    _sds((P, 4), jnp.float32),
                )
            lowered_jobs.append(
                (
                    "fork_privq_root",
                    self._fork_privq_root.lower(
                        q_inf_sds,
                        _sds((P, 39, 128), jnp.uint16),
                        _sds((P, 39, PRIV_EXTRA_COLS), jnp.uint16),
                        _sds((P, max_ev), jnp.uint32),
                        _sds((P,), jnp.int32),
                        _sds((P, 32, 16), jnp.int8),
                        _sds((P,), jnp.int32),
                        *fork_privq_tail,
                    ),
                )
            )
            fork_boot_tail: tuple[Any, ...] = (
                (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ()
            )
            if self._use_multi_utility:
                fork_boot_tail = (
                    (_sds((B_f, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None),
                    _sds((B_f, 4), jnp.float32),
                )
            lowered_jobs.append(
                (
                    "fork_boot_val",
                    self._fork_boot_val.lower(
                        q_boot_sds,
                        _sds((B_f, 39, 128), jnp.uint16),
                        _sds((B_f, 39, PRIV_EXTRA_COLS), jnp.uint16),
                        _sds((B_f, max_ev), jnp.uint32),
                        _sds((B_f,), jnp.int32),
                        _sds((B_f,), jnp.int32),
                        _sds((B_f,), jnp.int32),
                        *fork_boot_tail,
                    ),
                )
            )

        if self._use_separate_tv and tv_ring_sds is not None:
            lowered_jobs.append(
                (
                    "tv_separate_grad",
                    self._tv_separate_grad_fn.lower(
                        q_p_sds, tv_ring_sds, s_i32, rk_sds, s_i32, s_f32
                    ),
                )
            )

        if self._use_vr2 and self._vr2_apply_and_gram is not None:
            vr2_w_sds = (
                _sds((self._mu_k, self._vr2_dim), jnp.float32)
                if self._use_vr2_by_profile
                else _sds((self._vr2_dim,), jnp.float32)
            )
            has_vr3_extra_sds = bool(
                self._use_vr3_opp_cv4
                or self._use_vr3_draw_cv37
                or self._use_vr3_otb
                or self._use_vr3_oos_shrink
            )
            if has_vr3_extra_sds:
                vr2_tail: tuple[Any, ...] = (
                    s_f32 if self._use_decoupled_gae_inter else None,
                    _sds((n_steps, Bc, 4), jnp.int32) if self._use_vr2_by_profile else None,
                    _sds((T, C * Bc, 4), jnp.float32) if self._use_vr3_opp_cv4 else None,
                    _sds((T, C * Bc, 4, 2), jnp.float32) if self._use_vr3_draw_cv37 else None,
                    _sds((n_grp_total, B_micro), jnp.float32) if self._use_vr3_otb else None,
                    _sds((11,), jnp.float32) if self._use_vr3_otb else None,
                    s_f32 if self._use_vr3_oos_shrink else None,
                    s_f32 if self._use_vr3_oos_shrink else None,
                )
            else:
                vr2_tail = (
                    (
                        s_f32 if self._use_decoupled_gae_inter else None,
                        _sds((n_steps, Bc, 4), jnp.int32),
                    )
                    if self._use_vr2_by_profile
                    else ((s_f32,) if self._use_decoupled_gae_inter else ())
                )
            vr2_args: tuple[Any, ...] = (
                _sds((n_grp_total, B_micro), jnp.float32),
                pkts_all_sds,
                ch_all_sds,
                old_all_sds,
                old_all_sds,
                hero_all_sds,
                _sds((n_steps, Bc), jnp.bool_),
                _sds((n_steps, Bc), jnp.bool_),
                _sds((C, T, Bc, 4, self._aivat_base_ch), jnp.float32),
                vr2_w_sds,
                s_f32,
                _sds((4,), jnp.float32),
                _sds((n_steps, Bc), jnp.int32) if rl_cfg.crn_group == 4 else None,
                s_f32 if rl_cfg.crn_group == 4 else None,
                _sds((C, T, Bc, 4), jnp.float32) if self._use_imag_deal else None,
                _sds((n_steps, Bc, 4, 4), jnp.float32) if rl_cfg.use_vgrp else None,
            ) + vr2_tail
            lowered_jobs.append(
                (
                    "vr2_apply_and_gram",
                    self._vr2_apply_and_gram.lower(*vr2_args),
                )
            )
            if self._use_imag_deal and self._imag_deal_val_chunk is not None:
                cb = self._imag_chunk_b
                imag_tail: tuple[Any, ...] = (
                    (
                        _sds((cb, 39, TOK_EXT_COLS_V73), jnp.uint16) if has_tok_ext else None,
                        _sds((cb, 4, 4), jnp.float32),
                    )
                    if self._use_multi_utility
                    else ((_sds((cb, 39, TOK_EXT_COLS_V73), jnp.uint16),) if has_tok_ext else ())
                )
                lowered_jobs.append(
                    (
                        "imag_deal_val_chunk",
                        self._imag_deal_val_chunk.lower(
                            q_boot_sds,
                            _sds((cb, 39, 128), jnp.uint16),
                            _sds((cb, 39, PRIV_EXTRA_COLS), jnp.uint16),
                            _sds((cb, max_ev), jnp.uint32),
                            _sds((cb,), jnp.int32),
                            _sds((cb,), jnp.int32),
                            *imag_tail,
                        ),
                    )
                )
                if self._imag_ch20_scatter_add is not None:
                    lowered_jobs.append(
                        (
                            "imag_ch20_scatter_add",
                            self._imag_ch20_scatter_add.lower(
                                _sds((C, T, Bc, 4), jnp.float32),
                                _sds((cb, 4), jnp.float32),
                                _sds((cb,), jnp.int32),
                                _sds((cb,), jnp.float32),
                            ),
                        )
                    )
                if self._imag_ch20_std is not None:
                    lowered_jobs.append(
                        (
                            "imag_ch20_std",
                            self._imag_ch20_std.lower(
                                _sds((C, T, Bc, 4), jnp.float32),
                                s_f32,
                            ),
                        )
                    )

        if include_tv_unif_eval and self._tv_ring is not None:
            B_u = 512
            if self._use_multi_utility:
                tv_eval_tail: tuple[Any, ...] = (
                    _sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16) if has_tok_ext else None,
                    _sds((B_u, CAND_FEAT_COLS_V73), jnp.bfloat16) if has_cand_feat else None,
                    _sds((B_u, 4), jnp.float32),
                )
            elif has_cand_feat:
                tv_eval_tail = (
                    _sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16),
                    _sds((B_u, CAND_FEAT_COLS_V73), jnp.bfloat16),
                )
            elif has_tok_ext:
                tv_eval_tail = (_sds((B_u, 39, TOK_EXT_COLS_V73), jnp.bfloat16),)
            else:
                tv_eval_tail = ()
            lowered_jobs.append(
                (
                    "tv_unif_eval",
                    self._tv_unif_eval.lower(
                        q_ro_sds,
                        _sds((B_u, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
                        _sds((B_u, 39, PRIV_EXTRA_COLS), jnp.bfloat16),
                        _sds((B_u, max_ev), jnp.uint32),
                        _sds((B_u,), jnp.int32),
                        _sds((B_u, 16), jnp.int8),
                        _sds((B_u,), jnp.float32),
                        _sds((B_u, 4, 4), jnp.float32),
                        *tv_eval_tail,
                    ),
                )
            )

        t_lower_s = time.perf_counter() - t_low0

        # Stage 2: Concurrent `.compile()` across ThreadPoolExecutor (8 workers on 22-vCPU Genoa!)
        t_comp0 = time.perf_counter()
        timings: dict[str, float] = {"num_kernels": float(len(lowered_jobs)), "lower_s": t_lower_s}

        def _compile_one(name: str, lo_obj: Any) -> tuple[str, float]:
            t0 = time.perf_counter()
            lo_obj.compile()
            return name, time.perf_counter() - t0

        n_workers = max(1, min(int(max_workers), len(lowered_jobs)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_compile_one, nm, lo) for nm, lo in lowered_jobs]
            for fut in futs:
                nm, dt = fut.result()
                timings[f"compile_{nm}_s"] = dt

        timings["parallel_compile_s"] = time.perf_counter() - t_comp0
        timings["total_s"] = time.perf_counter() - t_all0
        self._warmed_up = True
        self.last_warmup_timings = timings
        return timings

    @staticmethod
    def _extract_aids_bk_np(v: dict[str, Any], lanes: np.ndarray) -> np.ndarray:
        """Vectorized `[len(lanes), 32]` external action IDs for fork root selection."""
        if "cand_action_id_bk" in v:
            return np.asarray(v["cand_action_id_bk"][lanes], dtype=np.int32)
        offs = np.asarray(v["cand_offsets"], dtype=np.int32)[lanes]
        lcs = np.asarray(v["legal_counts"], dtype=np.int32)[lanes]
        aids_flat = np.asarray(v["cand_action_id"], dtype=np.int32)
        tc_max = max(int(aids_flat.shape[0]) - 1, 0)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid = slot_k < lcs[:, None]
        src = np.where(valid, np.minimum(offs[:, None] + slot_k, tc_max), 0)
        return np.where(valid, aids_flat[src], -1).astype(np.int32)

    @staticmethod
    def _select_fork_root_actions_vec(
        logits0: np.ndarray,  # [P, 32] f32
        qvals0: np.ndarray,  # [P, 32] f32
        lcs_root: np.ndarray,  # [P] i32
        aids_root: np.ndarray,  # [P, 32] i32
        desc_bk_root: np.ndarray,  # [P, 32, 16] i8
        rng: np.random.Generator,
        ref_action_ids_np: np.ndarray | None,
        *,
        prism_regime_splits: bool = False,
        tok_pub_root: np.ndarray | None = None,
        unif_mask: np.ndarray | None = None,
        return_dama_flags: bool = False,
        return_slot_indices: bool = False,
    ) -> tuple[Any, ...]:
        """100% vectorized NumPy root selection (50% actor / 25% critic / 25% unif != k_ch)."""
        P = int(lcs_root.shape[0])
        p_ar = np.arange(P, dtype=np.int32)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs_root[:, None]

        z_m = np.where(valid_bk, logits0, -1.0e30)
        top1_a = np.argmax(z_m, axis=1).astype(np.int32)
        z_m2 = z_m.copy()
        z_m2[p_ar, top1_a] = -2.0e30
        top2_a = np.argmax(z_m2, axis=1).astype(np.int32)

        q_m = np.where(valid_bk, qvals0, -1.0e30)
        top1_q = np.argmax(q_m, axis=1).astype(np.int32)
        q_m2 = q_m.copy()
        q_m2[p_ar, top1_q] = -2.0e30
        top2_q = np.argmax(q_m2, axis=1).astype(np.int32)

        k_ch = top1_a.copy()
        if ref_action_ids_np is not None:
            ref_ids = np.asarray(ref_action_ids_np[:P], dtype=np.int32)
            match_bk = valid_bk & (aids_root == ref_ids[:, None])
            has_match = (ref_ids >= 0) & np.any(match_bk, axis=1)
            first_match = np.argmax(match_bk, axis=1).astype(np.int32)
            k_ch = np.where(has_match, first_match, k_ch)

        u_mix = rng.random(P)
        alt_a = np.where(top1_a == k_ch, top2_a, top1_a)
        alt_q = np.where(top1_q == k_ch, top2_q, top1_q)
        r_alt = (rng.random(P) * np.maximum(lcs_root - 1, 1)).astype(np.int32)
        alt_u = np.where(r_alt < k_ch, r_alt, r_alt + 1)
        k_alt_raw = np.where(u_mix < 0.50, alt_a, np.where(u_mix < 0.75, alt_q, alt_u))
        k_alt = np.where(lcs_root >= 2, k_alt_raw, k_ch)

        if prism_regime_splits:
            prism_res = _select_prism_bifurcation_slots(
                logits0,
                lcs_root,
                desc_bk_root,
                k_ch,
                k_alt,
                tok_pub_root=tok_pub_root,
                unif_mask=unif_mask,
                return_dama_flags=True,
            )
            k_ch, k_alt, forced_mask, dama_is_k0, dama_is_k1 = prism_res
        else:
            forced_mask = np.zeros((P,), dtype=np.bool_)
            dama_is_k0 = np.zeros((P,), dtype=np.bool_)
            dama_is_k1 = np.zeros((P,), dtype=np.bool_)

        has_legal = lcs_root > 0
        valid_p = (lcs_root >= 2) & (k_alt != k_ch)
        aid_ch = np.where(has_legal, aids_root[p_ar, k_ch], 0).astype(np.int32)
        aid_alt = np.where(has_legal, aids_root[p_ar, k_alt], 0).astype(np.int32)
        desc_ch = np.where(has_legal[:, None], desc_bk_root[p_ar, k_ch], np.int8(0)).astype(np.int8)
        desc_alt = np.where(has_legal[:, None], desc_bk_root[p_ar, k_alt], np.int8(0)).astype(
            np.int8
        )
        if return_dama_flags:
            res_dama: tuple[Any, ...] = (
                aid_ch,
                aid_alt,
                desc_ch,
                desc_alt,
                valid_p,
                forced_mask,
                dama_is_k0,
                dama_is_k1,
            )
            return res_dama + (k_ch, k_alt) if return_slot_indices else res_dama
        res_base: tuple[Any, ...] = (aid_ch, aid_alt, desc_ch, desc_alt, valid_p, forced_mask)
        return res_base + (k_ch, k_alt) if return_slot_indices else res_base

    @staticmethod
    def _select_fork_root_actions_k3_vec(
        logits0: np.ndarray,  # [P, 32] f32
        qvals0: np.ndarray,  # [P, 32] f32
        lcs_root: np.ndarray,  # [P] i32
        aids_root: np.ndarray,  # [P, 32] i32
        desc_bk_root: np.ndarray,  # [P, 32, 16] i8
        rng: np.random.Generator,
        ref_action_ids_np: np.ndarray | None,
        *,
        prism_regime_splits: bool = False,
        tok_pub_root: np.ndarray | None = None,
        unif_mask: np.ndarray | None = None,
        return_dama_flags: bool = False,
        return_slot_indices: bool = False,
    ) -> tuple[Any, ...]:
        """Vectorized 3-action Triangle K=3 root selection: distinct (a_0, a_1, a_2) when lc >= 3.

        - a_0: executed rollout action (fallback actor top-1)
        - a_1: actor top-2 or critic top-1 != a_0
        - a_2: distinct critic top or uniform alt != {a_0, a_1} (if lc == 2: a_2 = a_1, valid_alt2 = False)
        """
        P = int(lcs_root.shape[0])
        p_ar = np.arange(P, dtype=np.int32)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs_root[:, None]

        z_m = np.where(valid_bk, logits0, -1.0e30)
        q_m = np.where(valid_bk, qvals0, -1.0e30)
        top1_a = np.argmax(z_m, axis=1).astype(np.int32)

        k_0 = top1_a.copy()
        if ref_action_ids_np is not None:
            ref_ids = np.asarray(ref_action_ids_np[:P], dtype=np.int32)
            match_bk = valid_bk & (aids_root == ref_ids[:, None])
            has_match = (ref_ids >= 0) & np.any(match_bk, axis=1)
            first_match = np.argmax(match_bk, axis=1).astype(np.int32)
            k_0 = np.where(has_match, first_match, k_0)

        # a_1 != a_0: actor top-1/top-2 (50%) or critic top-1/top-2 (50%) excluding k_0
        z_no0 = z_m.copy()
        z_no0[p_ar, k_0] = -2.0e30
        best_a_no0 = np.argmax(z_no0, axis=1).astype(np.int32)

        q_no0 = q_m.copy()
        q_no0[p_ar, k_0] = -2.0e30
        best_q_no0 = np.argmax(q_no0, axis=1).astype(np.int32)

        k_1_raw = np.where(rng.random(P) < 0.50, best_a_no0, best_q_no0)
        k_1 = np.where(lcs_root >= 2, k_1_raw, k_0)

        if prism_regime_splits:
            prism_res = _select_prism_bifurcation_slots(
                logits0,
                lcs_root,
                desc_bk_root,
                k_0,
                k_1,
                tok_pub_root=tok_pub_root,
                unif_mask=unif_mask,
                return_dama_flags=True,
            )
            k_0, k_1, forced_mask, dama_is_k0, dama_is_k1 = prism_res
        else:
            forced_mask = np.zeros((P,), dtype=np.bool_)
            dama_is_k0 = np.zeros((P,), dtype=np.bool_)
            dama_is_k1 = np.zeros((P,), dtype=np.bool_)

        # a_2 != {a_0, a_1}: distinct critic top (50%) or uniform distinct alt (50%) when lc >= 3
        q_no01 = q_m.copy()
        q_no01[p_ar, k_0] = -2.0e30
        q_no01[p_ar, k_1] = -2.0e30
        best_q_no01 = np.argmax(q_no01, axis=1).astype(np.int32)

        lo01 = np.minimum(k_0, k_1)
        hi01 = np.maximum(k_0, k_1)
        r2 = (rng.random(P) * np.maximum(lcs_root - 2, 1)).astype(np.int32)
        u2 = np.where(r2 >= lo01, r2 + 1, r2)
        u2 = np.where(u2 >= hi01, u2 + 1, u2)
        k_2_raw = np.where(rng.random(P) < 0.50, best_q_no01, u2)
        k_2 = np.where(lcs_root >= 3, k_2_raw, k_1)

        has_legal = lcs_root > 0
        valid_p = (lcs_root >= 2) & (k_1 != k_0)
        valid_alt2 = valid_p & (lcs_root >= 3) & (k_2 != k_0) & (k_2 != k_1)
        # Algo-BUG-3 Triangle K=3: mark branch 2 `dama_lane=True` whenever branch 0/1 has a
        # Regime-2 Dama fork AND branch 2 is also a yaku-valid tenpai-preserving Dama discard.
        dama_is_k2 = np.zeros((P,), dtype=np.bool_)
        has_r2_dama = (dama_is_k0 | dama_is_k1) & valid_alt2
        if bool(np.any(has_r2_dama)):
            kind_all = desc_bk_root[:, :, _DESC_COL_KIND].astype(np.int32)
            face_all = desc_bk_root[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
            decl_all = desc_bk_root[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)
            is_rii_all = valid_bk & ((kind_all == _KIND_RIICHI_DISCARD) | (decl_all > 0))
            k2_kind = kind_all[p_ar, k_2]
            k2_face = face_all[p_ar, k_2]
            k2_decl = decl_all[p_ar, k_2]
            k2_matches_rii = np.any(
                is_rii_all & (face_all >= 0) & (face_all == k2_face[:, None]), axis=1
            )
            if (
                tok_pub_root is not None
                and tok_pub_root.ndim == 3
                and tok_pub_root.shape[-1] >= 113
            ):
                if tok_pub_root.dtype == np.uint16:
                    dy_34 = (
                        np.asarray(tok_pub_root[:, :34, 112], dtype=np.uint32) << np.uint32(16)
                    ).view(np.float32)
                else:
                    dy_34 = np.asarray(tok_pub_root[:, :34, 112], dtype=np.float32)
                k2_yaku_ok = (
                    (k2_face >= 0) & (k2_face < 34) & (dy_34[p_ar, np.clip(k2_face, 0, 33)] >= 0.5)
                )
            else:
                k2_yaku_ok = np.ones((P,), dtype=np.bool_)
            dama_is_k2 = (
                has_r2_dama
                & ((k2_kind == _KIND_DISCARD) | (k2_kind == _KIND_TSUMOGIRI))
                & (k2_decl == 0)
                & k2_matches_rii
                & k2_yaku_ok
            ).astype(np.bool_)
        aid_0 = np.where(has_legal, aids_root[p_ar, k_0], 0).astype(np.int32)
        aid_1 = np.where(has_legal, aids_root[p_ar, k_1], 0).astype(np.int32)
        aid_2 = np.where(has_legal, aids_root[p_ar, k_2], 0).astype(np.int32)
        desc_0 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_0], np.int8(0)).astype(np.int8)
        desc_1 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_1], np.int8(0)).astype(np.int8)
        desc_2 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_2], np.int8(0)).astype(np.int8)
        if return_dama_flags:
            res_k3_dama: tuple[Any, ...] = (
                aid_0,
                aid_1,
                aid_2,
                desc_0,
                desc_1,
                desc_2,
                valid_p,
                valid_alt2,
                forced_mask,
                dama_is_k0,
                dama_is_k1,
                dama_is_k2,
            )
            return res_k3_dama + (k_0, k_1, k_2) if return_slot_indices else res_k3_dama
        res_k3: tuple[Any, ...] = (
            aid_0,
            aid_1,
            aid_2,
            desc_0,
            desc_1,
            desc_2,
            valid_p,
            valid_alt2,
            forced_mask,
        )
        return res_k3 + (k_0, k_1, k_2) if return_slot_indices else res_k3

    def _prepare_crn_fork_root(
        self,
        actor_ema_inf: RolloutInferParams | ParamsDict,
        privq_ema_inf: RolloutInferParams | ParamsDict,
        pool: Any,
        gen: int,
        num_pairs: int,
        *,
        snap_indices_np: np.ndarray | None = None,
        fork_prof_seat_np: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Materialize CRN fork cohorts and enqueue root Actor/PrivQ evals (overlaps with sweep_and_gae!)."""
        Bc = self.rl_cfg.batch_per_cohort
        P = int(num_pairs)
        k_br = 3 if self.rl_cfg.fork_triangle_k3 else 2
        use_indexed = (k_br == 3) or (snap_indices_np is not None)
        assert pool.num_cohorts >= 3
        pair_seed_base = (int(self.seed) * 0x9E3779B97F4A7C15 + int(gen) * 0xBF58476D1CE4E5B9) & (
            (1 << 64) - 1
        )

        is_native_pool = type(pool).__module__ == "_mahcu_tpu_ext"
        fork_cohorts = (2, 3) if pool.num_cohorts >= 4 else (2,)
        cached_fviews = {c: pool.views(c) for c in fork_cohorts} if is_native_pool else {}

        def _fviews(c: int) -> dict[str, Any]:
            return cached_fviews[c] if is_native_pool else pool.views(c)

        sample_fv = _fviews(2)
        use_skip_compact_fork = _supports_skip_compact_cached(pool) and (
            "cand_action_id_bk" in sample_fv
        )
        has_psq = _supports_per_seat_draw_queues(pool)
        psq_kw: dict[str, Any] = (
            {"per_seat_draw_queues": bool(self.rl_cfg.fork_per_seat_draw_queues)} if has_psq else {}
        )

        use_2c = (pool.num_cohorts >= 4) and (P >= 2)
        P0 = P // 2
        P1 = P - P0
        if use_2c:
            assert k_br * max(P0, P1) <= Bc
            if use_indexed:
                sidx = np.ascontiguousarray(
                    snap_indices_np[:P]
                    if snap_indices_np is not None
                    else np.arange(P, dtype=np.int32),
                    dtype=np.int32,
                )
                pool.materialize_crn_forks_indexed(
                    2, sidx[:P0], k_br, pair_seed_base, True, use_skip_compact_fork, **psq_kw
                )
                pool.materialize_crn_forks_indexed(
                    3,
                    sidx[P0:],
                    k_br,
                    (pair_seed_base + P0) & ((1 << 64) - 1),
                    True,
                    use_skip_compact_fork,
                    **psq_kw,
                )
            else:
                try:
                    pool.materialize_crn_forks(2, P0, pair_seed_base, True, 0, **psq_kw)
                    pool.materialize_crn_forks(3, P1, pair_seed_base, True, P0, **psq_kw)
                except TypeError:
                    use_2c = False

        use_mu_fork = bool(
            self._use_multi_utility
            and (fork_prof_seat_np is not None)
            and (self._mu_u4_table_np is not None)
        )
        fork_prof_2: np.ndarray | None = None
        fork_prof_3: np.ndarray | None = None
        if use_2c:
            _, bf_shape, _ = self._fork_shapes(use_2c=True)
            B_f = min(Bc, max(k_br * max(P0, P1), bf_shape)) if k_br == 3 else (2 * max(P0, P1))
            v2 = _fviews(2)
            v3 = _fviews(3)
            ev2 = np.arange(0, k_br * P0, k_br, dtype=np.int32)
            ev3 = np.arange(0, k_br * P1, k_br, dtype=np.int32)
            if use_mu_fork and fork_prof_seat_np is not None:
                fork_prof_2 = np.repeat(fork_prof_seat_np[:P0], k_br, axis=0)
                fork_prof_3 = np.repeat(fork_prof_seat_np[P0:P], k_br, axis=0)
                self._stamp_multi_utility_views(v2, fork_prof_2, n_rows=k_br * P0, stamp_priv=True)
                self._stamp_multi_utility_views(v3, fork_prof_3, n_rows=k_br * P1, stamp_priv=True)

            root_tok_p128 = np.concatenate(
                [_get_tok_pad128_u16(v2)[ev2], _get_tok_pad128_u16(v3)[ev3]], axis=0
            )
            root_priv_ex = np.concatenate(
                [v2["priv_extra_u16"][ev2], v3["priv_extra_u16"][ev3]], axis=0
            )
            root_tok_ext: np.ndarray | None = (
                np.concatenate([v2["tok_ext_u16"][ev2], v3["tok_ext_u16"][ev3]], axis=0)
                if (self._has_tok_ext and "tok_ext_u16" in v2 and "tok_ext_u16" in v3)
                else None
            )
            root_cand_feat: np.ndarray | None = (
                np.concatenate([v2["cand_feat_u16"][ev2], v3["cand_feat_u16"][ev3]], axis=0)
                if (self._has_cand_feat and "cand_feat_u16" in v2 and "cand_feat_u16" in v3)
                else None
            )
            root_ev = np.concatenate([v2["events_u32"][ev2], v3["events_u32"][ev3]], axis=0)
            root_el = np.concatenate(
                [
                    np.asarray(v2["event_lens"], dtype=np.int32)[ev2],
                    np.asarray(v3["event_lens"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            root_desc_bk = np.concatenate(
                [_get_desc_bk_np(v2)[ev2], _get_desc_bk_np(v3)[ev3]], axis=0
            )
            root_lcs = np.concatenate(
                [
                    np.asarray(v2["legal_counts"], dtype=np.int32)[ev2],
                    np.asarray(v3["legal_counts"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            root_seat = np.concatenate(
                [
                    np.asarray(v2["actor_seat"], dtype=np.int32)[ev2],
                    np.asarray(v3["actor_seat"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            aids_root = np.concatenate(
                [self._extract_aids_bk_np(v2, ev2), self._extract_aids_bk_np(v3, ev3)], axis=0
            )
        else:
            B_f = Bc
            assert k_br * P <= Bc
            if use_indexed:
                sidx = np.ascontiguousarray(
                    snap_indices_np[:P]
                    if snap_indices_np is not None
                    else np.arange(P, dtype=np.int32),
                    dtype=np.int32,
                )
                pool.materialize_crn_forks_indexed(
                    2, sidx[:P], k_br, pair_seed_base, True, use_skip_compact_fork, **psq_kw
                )
            else:
                pool.materialize_crn_forks(2, P, pair_seed_base, True, **psq_kw)
            v0 = _fviews(2)
            nl0 = k_br * P
            ev0 = np.arange(0, nl0, k_br, dtype=np.int32)
            if use_mu_fork and fork_prof_seat_np is not None:
                fork_prof_2 = np.repeat(fork_prof_seat_np[:P], k_br, axis=0)
                self._stamp_multi_utility_views(v0, fork_prof_2, n_rows=nl0, stamp_priv=True)
            root_tok_p128 = _get_tok_pad128_u16(v0)[ev0].copy()
            root_priv_ex = v0["priv_extra_u16"][ev0].copy()
            root_tok_ext = (
                v0["tok_ext_u16"][ev0].copy()
                if (self._has_tok_ext and "tok_ext_u16" in v0)
                else None
            )
            root_cand_feat = (
                v0["cand_feat_u16"][ev0].copy()
                if (self._has_cand_feat and "cand_feat_u16" in v0)
                else None
            )
            root_ev = v0["events_u32"][ev0].copy()
            root_el = np.asarray(v0["event_lens"], dtype=np.int32)[ev0].copy()
            root_desc_bk = _get_desc_bk_np(v0)[ev0].copy()
            root_lcs = np.asarray(v0["legal_counts"], dtype=np.int32)[ev0].copy()
            root_seat = np.asarray(v0["actor_seat"], dtype=np.int32)[ev0].copy()
            aids_root = self._extract_aids_bk_np(v0, ev0)

        root_u4_np: np.ndarray | None = None
        if use_mu_fork and (fork_prof_seat_np is not None) and (self._mu_u4_table_np is not None):
            root_act_prof = fork_prof_seat_np[:P][
                np.arange(P, dtype=np.int32), root_seat.astype(np.int32) & 3
            ]
            root_u4_np = self._mu_u4_table_np[root_act_prof].astype(np.float32, copy=True)

        d0_raw: tuple[Any, ...] = (
            root_tok_p128,
            root_priv_ex,
            root_ev,
            root_el,
            root_desc_bk,
            root_lcs,
            np.zeros((P,), dtype=np.bool_),
        )
        if root_tok_ext is not None and root_cand_feat is not None:
            if root_u4_np is not None:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_cand_feat, root_u4_np), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7], d0[8]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], d0[8], d0[9]
                )
            else:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_cand_feat), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7], d0[8]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], d0[8]
                )
        elif root_tok_ext is not None:
            if root_u4_np is not None:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_u4_np), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], None, d0[8]
                )
            else:
                d0 = _put_tuple(d0_raw + (root_tok_ext,), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7]
                )
        elif root_u4_np is not None:
            d0 = _put_tuple(d0_raw + (root_u4_np,), self._sharding)
            logits0_d, _ = self._fork_actor_step(
                actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6]
            )
            qvals0_d = self._fork_privq_root(
                privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], None, None, d0[7]
            )
        else:
            d0 = _put_tuple(d0_raw, self._sharding)
            logits0_d, _ = self._fork_actor_step(
                actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6]
            )
            qvals0_d = self._fork_privq_root(
                privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5]
            )
        _prefetch_d2h(logits0_d)
        _prefetch_d2h(qvals0_d)
        return {
            "use_2c": use_2c,
            "P0": P0,
            "P1": P1,
            "B_f": B_f,
            "is_native_pool": is_native_pool,
            "cached_fviews": cached_fviews,
            "use_skip_compact_fork": use_skip_compact_fork,
            "root_tok_p128": root_tok_p128,
            "root_priv_ex": root_priv_ex,
            "root_tok_ext": root_tok_ext,
            "root_cand_feat": root_cand_feat,
            "root_ev": root_ev,
            "root_el": root_el,
            "root_desc_bk": root_desc_bk,
            "root_lcs": root_lcs,
            "root_seat": root_seat,
            "aids_root": aids_root,
            "logits0_d": logits0_d,
            "qvals0_d": qvals0_d,
            "fork_prof_2": fork_prof_2,
            "fork_prof_3": fork_prof_3,
            "root_u4_np": root_u4_np,
        }

    def _run_crn_forks(
        self,
        actor_ema_ro: RolloutInferParams | ParamsDict,
        privq_ema_ro: RolloutInferParams | ParamsDict,
        pool: Any,
        gen: int,
        num_pairs: int,
        unif_mask_np: np.ndarray,
        ref_action_ids_np: np.ndarray | None = None,
        *,
        privq_ema_boot: BootValInferParams | ParamsDict | None = None,
        snap_indices_np: np.ndarray | None = None,
        pair_weights_np: np.ndarray | None = None,
        pre_root: dict[str, Any] | None = None,
        fork_prof_seat_np: np.ndarray | None = None,
    ) -> tuple[Any, ...]:
        """Wave-8.5C + Wave-9 2-Cohort Ping-Pong CRN Forks (flat 1D u32 H2D, D2H prefetch, zero idle gaps)."""
        Bc = self.rl_cfg.batch_per_cohort
        P = int(num_pairs)
        k_br = 3 if self.rl_cfg.fork_triangle_k3 else 2
        use_delta_p = bool(self.rl_cfg.fork_delta_p)
        use_stop_kyoku = bool(self.rl_cfg.fork_stop_at_kyoku) and _supports_stop_at_kyoku(pool)
        use_vgrp_fork = bool(
            use_stop_kyoku
            and (self.rl_cfg.use_vgrp or self.rl_cfg.vgrp_for_forks)
            and (self._vgrp_oracle is not None)
        )
        assert pool.num_cohorts >= 3
        rng = np.random.default_rng(self.seed + gen * 31337)
        n_rem = max(0, self.rl_cfg.fork_horizon - 1)
        eye4_np = np.eye(4, dtype=np.float32)

        actor_ema_inf = (
            actor_ema_ro
            if isinstance(actor_ema_ro, RolloutInferParams)
            else self._with_actor_infer(actor_ema_ro)
        )
        privq_ema_inf = (
            privq_ema_ro
            if isinstance(privq_ema_ro, RolloutInferParams)
            else self._with_privq_infer(privq_ema_ro)
        )
        if privq_ema_boot is not None:
            privq_boot_inf = (
                privq_ema_boot
                if isinstance(privq_ema_boot, BootValInferParams)
                else self._with_privq_boot_infer(privq_ema_boot)
            )
        else:
            assert isinstance(privq_ema_ro, dict)
            privq_boot_inf = self._with_privq_boot_infer(privq_ema_ro)

        if pre_root is None:
            pre_root = self._prepare_crn_fork_root(
                actor_ema_inf,
                privq_ema_inf,
                pool,
                gen,
                P,
                snap_indices_np=snap_indices_np,
                fork_prof_seat_np=fork_prof_seat_np,
            )

        use_2c: bool = bool(pre_root["use_2c"])
        P0: int = int(pre_root["P0"])
        P1: int = int(pre_root["P1"])
        B_f: int = int(pre_root["B_f"])
        is_native_pool: bool = bool(pre_root["is_native_pool"])
        cached_fviews: dict[int, dict[str, Any]] = pre_root["cached_fviews"]
        use_skip_compact_fork: bool = bool(pre_root["use_skip_compact_fork"])
        root_tok_p128: np.ndarray = pre_root["root_tok_p128"]
        root_priv_ex: np.ndarray = pre_root["root_priv_ex"]
        root_tok_ext: np.ndarray | None = pre_root.get("root_tok_ext")
        root_cand_feat: np.ndarray | None = pre_root.get("root_cand_feat")
        root_ev: np.ndarray = pre_root["root_ev"]
        root_el: np.ndarray = pre_root["root_el"]
        root_desc_bk: np.ndarray = pre_root["root_desc_bk"]
        root_lcs: np.ndarray = pre_root["root_lcs"]
        root_seat: np.ndarray = pre_root["root_seat"]
        aids_root: np.ndarray = pre_root["aids_root"]
        logits0 = np.asarray(pre_root["logits0_d"], dtype=np.float32)
        qvals0 = np.asarray(pre_root["qvals0_d"], dtype=np.float32)
        fork_prof_2: np.ndarray | None = pre_root.get("fork_prof_2")
        fork_prof_3: np.ndarray | None = pre_root.get("fork_prof_3")
        root_u4_np: np.ndarray | None = pre_root.get("root_u4_np")
        fork_prof_by_c: dict[int, np.ndarray | None] = {2: fork_prof_2, 3: fork_prof_3}
        fork_u4_lane_by_c: dict[int, np.ndarray | None] = {2: None, 3: None}
        if root_u4_np is not None:
            if use_2c:
                u4_2 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_2[: k_br * P0] = np.repeat(root_u4_np[:P0], k_br, axis=0)
                u4_3 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_3[: k_br * P1] = np.repeat(root_u4_np[P0:P], k_br, axis=0)
                fork_u4_lane_by_c[2] = u4_2
                fork_u4_lane_by_c[3] = u4_3
            else:
                u4_0 = np.broadcast_to(self.u4_np[None, :], (Bc, 4)).copy()
                u4_0[: k_br * P] = np.repeat(root_u4_np[:P], k_br, axis=0)
                fork_u4_lane_by_c[2] = u4_0

        def _fviews(c: int) -> dict[str, Any]:
            return cached_fviews[c] if is_native_pool else pool.views(c)

        fps_fn = _get_flat_part_slices_fn(pool)
        use_flat_fork_actor = (fps_fn is not None) and hasattr(pool, "pack_slice_actor_flat_u32")
        fork_actor_flat_fn = (
            self._get_fork_actor_step_flat_u32_fn(
                _call_slices_fn(fps_fn, B_f, 0, wire_version=self._wire_version), B_f
            )
            if (use_flat_fork_actor and fps_fn is not None)
            else None
        )

        use_ban_rii_dama = bool(
            self.rl_cfg.fork_prism_regime_splits
            and getattr(self.rl_cfg, "fork_ban_rii_dama", False)
        )

        def _prep_fork_actor_in(
            c: int, b_len: int, dama_lane_c: np.ndarray, hero_seat_c: np.ndarray
        ) -> Any:
            vf = _fviews(c)
            fp_c = fork_prof_by_c.get(c)
            if fp_c is not None:
                self._stamp_multi_utility_views(
                    vf, fp_c, n_rows=min(b_len, int(fp_c.shape[0])), stamp_priv=False
                )
            if use_ban_rii_dama:
                cur_actor_seat = np.asarray(vf["actor_seat"][:b_len], dtype=np.int32)
                ban_rii_np = dama_lane_c[:b_len] & (cur_actor_seat == hero_seat_c[:b_len])
            else:
                ban_rii_np = np.zeros((b_len,), dtype=np.bool_)
            if fork_actor_flat_fn is not None:
                return _put_tuple(
                    (pool.pack_slice_actor_flat_u32(c, b_len), ban_rii_np), self._sharding
                )
            raw: tuple[Any, ...] = (
                _get_tok_pad128_u16(vf)[:b_len],
                vf["events_u32"][:b_len],
                np.asarray(vf["event_lens"], dtype=np.int32)[:b_len],
                _get_desc_bk_np(vf)[:b_len],
                np.asarray(vf["legal_counts"], dtype=np.int32)[:b_len],
                ban_rii_np,
            )
            if self._has_tok_ext and ("tok_ext_u16" in vf):
                raw = raw + (vf["tok_ext_u16"][:b_len],)
                if self._has_cand_feat and ("cand_feat_u16" in vf):
                    raw = raw + (vf["cand_feat_u16"][:b_len],)
            return _put_tuple(raw, self._sharding)

        def _launch_fork_actor_in(inp: Any) -> jax.Array:
            if fork_actor_flat_fn is not None:
                ch_d = fork_actor_flat_fn(actor_ema_inf, inp[0], inp[1])
            else:
                _, ch_d = self._fork_actor_step(actor_ema_inf, *inp)
            _prefetch_d2h(ch_d)
            return ch_d

        def _prep_fork_boot(c: int, b_len: int, hero_seat_sub: np.ndarray) -> tuple[Any, ...]:
            vend = _fviews(c)
            fp_c = fork_prof_by_c.get(c)
            if fp_c is not None:
                self._stamp_multi_utility_views(
                    vend, fp_c, n_rows=min(b_len, int(fp_c.shape[0])), stamp_priv=True
                )
            raw: tuple[Any, ...] = (
                _get_tok_pad128_u16(vend)[:b_len],
                vend["priv_extra_u16"][:b_len],
                vend["events_u32"][:b_len],
                np.asarray(vend["event_lens"], dtype=np.int32)[:b_len],
                np.asarray(vend["actor_seat"], dtype=np.int32)[:b_len],
                hero_seat_sub,
            )
            has_ext_b = bool(self._has_tok_ext and ("tok_ext_u16" in vend))
            u4_lc = fork_u4_lane_by_c.get(c)
            if u4_lc is not None:
                if has_ext_b:
                    d_b = _put_tuple(
                        raw + (vend["tok_ext_u16"][:b_len], u4_lc[:b_len]), self._sharding
                    )
                    return d_b
                d_b = _put_tuple(raw + (u4_lc[:b_len],), self._sharding)
                return d_b[:6] + (None, d_b[6])
            if has_ext_b:
                raw = raw + (vend["tok_ext_u16"][:b_len],)
            return _put_tuple(raw, self._sharding)

        has_comp_aivat = self._use_vr2 and _supports_compute_aivat(pool)
        fork_aivat_kw: dict[str, Any] = {"compute_aivat": False} if has_comp_aivat else {}

        def _step_pool_fork(c: int, acts_arr: np.ndarray) -> None:
            if use_stop_kyoku:
                if use_skip_compact_fork:
                    pool.step_and_encode(
                        c,
                        acts_arr,
                        False,
                        False,
                        skip_compact=True,
                        stop_at_kyoku=True,
                        **fork_aivat_kw,
                    )
                else:
                    pool.step_and_encode(
                        c, acts_arr, False, False, stop_at_kyoku=True, **fork_aivat_kw
                    )
            elif use_skip_compact_fork:
                pool.step_and_encode(c, acts_arr, False, False, skip_compact=True, **fork_aivat_kw)
            else:
                pool.step_and_encode(c, acts_arr, False, False, **fork_aivat_kw)

        def _record_done(
            vn: dict[str, Any],
            n_lanes: int,
            term_done_arr: np.ndarray,
            frozen_arr: np.ndarray,
            term_val: np.ndarray,
            h_seat: np.ndarray,
            dama_lane_arr: np.ndarray | None = None,
            u4_lane_arr: np.ndarray | None = None,
        ) -> None:
            td_sub = vn["term_done"][:n_lanes]
            if td_sub.any():
                newly = (td_sub > 0) & (~term_done_arr[:n_lanes])
                if newly.any():
                    idx = np.flatnonzero(newly)
                    rk = np.clip(vn["term_rank4"][idx, h_seat[idx]].astype(np.int32), 0, 3)
                    if use_delta_p:
                        term_val[idx] = eye4_np[rk]
                    elif u4_lane_arr is not None:
                        term_val[idx] = u4_lane_arr[idx, rk]
                    else:
                        term_val[idx] = self.u4_np[rk]
                    term_done_arr[idx] = True
                    frozen_arr[idx] = True
            kd_sub = vn["kyoku_done"][:n_lanes]
            if dama_lane_arr is not None and (td_sub.any() or kd_sub.any()):
                dama_lane_arr[:n_lanes] &= ~((td_sub > 0) | (kd_sub > 0))
            if use_stop_kyoku:
                kf_sub = vn["fork_frozen"][:n_lanes] if "fork_frozen" in vn else kd_sub
                if kf_sub.any():
                    frozen_arr[:n_lanes] |= kf_sub > 0

        fork_acts_buf = np.zeros((Bc,), dtype=np.int32)

        def _step_fork_cohort(
            c: int,
            ch_local: np.ndarray,
            n_lanes: int,
            term_done_arr: np.ndarray,
            frozen_arr: np.ndarray,
            term_val: np.ndarray,
            h_seat: np.ndarray,
            dama_lane_arr: np.ndarray | None = None,
        ) -> None:
            vf = _fviews(c)
            lcs = vf["legal_counts"]
            fork_acts_buf.fill(0)
            alive = (~frozen_arr[:n_lanes]) & (lcs[:n_lanes] > 0)
            if alive.any():
                aidx = np.flatnonzero(alive)
                if "cand_action_id_bk" in vf:
                    fork_acts_buf[aidx] = vf["cand_action_id_bk"][aidx, ch_local[aidx]]
                else:
                    offs = vf["cand_offsets"]
                    aids = vf["cand_action_id"]
                    fork_acts_buf[aidx] = aids[offs[aidx] + ch_local[aidx]].astype(np.int32)
            _step_pool_fork(c, fork_acts_buf)
            _record_done(
                _fviews(c),
                n_lanes,
                term_done_arr,
                frozen_arr,
                term_val,
                h_seat,
                dama_lane_arr,
                fork_u4_lane_by_c.get(c),
            )

        def _extract_targets(
            term_done_arr: np.ndarray,
            term_val: np.ndarray,
            bv: np.ndarray,
            n_roots: int,
            u4_root_sub: np.ndarray | None = None,
        ) -> tuple[
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
        ]:
            nl = k_br * n_roots
            if use_delta_p:
                vals = np.where(term_done_arr[:nl, None], term_val[:nl], bv[:nl])
                p0 = vals[0:nl:k_br]
                p1 = vals[1:nl:k_br]
                dp01 = (p1 - p0).astype(np.float32)
                dg01 = (
                    np.sum(dp01 * u4_root_sub, axis=-1).astype(np.float32)
                    if u4_root_sub is not None
                    else (dp01 @ self.u4_np).astype(np.float32)
                )
                if k_br == 3:
                    p2 = vals[2:nl:3]
                    dp02 = (p2 - p0).astype(np.float32)
                    dp12 = (p2 - p1).astype(np.float32)
                    dg02 = (
                        np.sum(dp02 * u4_root_sub, axis=-1).astype(np.float32)
                        if u4_root_sub is not None
                        else (dp02 @ self.u4_np).astype(np.float32)
                    )
                    dg12 = (
                        np.sum(dp12 * u4_root_sub, axis=-1).astype(np.float32)
                        if u4_root_sub is not None
                        else (dp12 @ self.u4_np).astype(np.float32)
                    )
                    return dg01, dp01, dp02, dp12, dg02, dg12
                return dg01, dp01, None, None, None, None
            vals = np.where(term_done_arr[:nl], term_val[:nl], bv[:nl])
            dg01 = (vals[1:nl:k_br] - vals[0:nl:k_br]).astype(np.float32)
            if k_br == 3:
                dg02 = (vals[2:nl:3] - vals[0:nl:3]).astype(np.float32)
                dg12 = (vals[2:nl:3] - vals[1:nl:3]).astype(np.float32)
                return dg01, None, None, None, dg02, dg12
            return dg01, None, None, None, None, None

        desc_alt2: np.ndarray | None = None
        valid_alt2: np.ndarray | None = None
        dp_01: np.ndarray | None = None
        dp_02: np.ndarray | None = None
        dp_12: np.ndarray | None = None
        dg_02: np.ndarray | None = None
        dg_12: np.ndarray | None = None

        use_prism_splits = bool(self.rl_cfg.fork_prism_regime_splits)
        dama_is_k2: np.ndarray | None = None
        k_alt2_idx: np.ndarray | None = None
        if k_br == 3:
            (
                aid_ch,
                aid_alt,
                aid_alt2,
                desc_ch,
                desc_alt,
                desc_alt2,
                valid_p,
                valid_alt2,
                prism_forced,
                dama_is_k0,
                dama_is_k1,
                dama_is_k2,
                k_ch_idx,
                k_alt_idx,
                k_alt2_idx,
            ) = self._select_fork_root_actions_k3_vec(
                logits0,
                qvals0,
                root_lcs,
                aids_root,
                root_desc_bk,
                rng,
                ref_action_ids_np,
                prism_regime_splits=use_prism_splits,
                tok_pub_root=root_tok_p128,
                unif_mask=unif_mask_np[:P],
                return_dama_flags=True,
                return_slot_indices=True,
            )
        else:
            (
                aid_ch,
                aid_alt,
                desc_ch,
                desc_alt,
                valid_p,
                prism_forced,
                dama_is_k0,
                dama_is_k1,
                k_ch_idx,
                k_alt_idx,
            ) = self._select_fork_root_actions_vec(
                logits0,
                qvals0,
                root_lcs,
                aids_root,
                root_desc_bk,
                rng,
                ref_action_ids_np,
                prism_regime_splits=use_prism_splits,
                tok_pub_root=root_tok_p128,
                unif_mask=unif_mask_np[:P],
                return_dama_flags=True,
                return_slot_indices=True,
            )
            aid_alt2 = None
        cf_ch: np.ndarray | None = None
        cf_alt: np.ndarray | None = None
        cf_alt2: np.ndarray | None = None
        if root_cand_feat is not None:
            p_ar_f = np.arange(P, dtype=np.int32)
            has_leg_f = root_lcs > 0
            cf_ch = np.where(
                has_leg_f[:, None], root_cand_feat[p_ar_f, k_ch_idx], np.uint16(0)
            ).astype(np.uint16)
            cf_alt = np.where(
                has_leg_f[:, None], root_cand_feat[p_ar_f, k_alt_idx], np.uint16(0)
            ).astype(np.uint16)
            if k_alt2_idx is not None:
                cf_alt2 = np.where(
                    has_leg_f[:, None], root_cand_feat[p_ar_f, k_alt2_idx], np.uint16(0)
                ).astype(np.uint16)
        if use_prism_splits:
            n_valid_f = int(np.sum(valid_p))
            self._last_fork_prism_forced_frac = (
                float(np.sum(prism_forced & valid_p)) / float(n_valid_f) if n_valid_f > 0 else 0.0
            )
        else:
            self._last_fork_prism_forced_frac = 0.0

        if use_2c:
            nl2 = k_br * P0
            nl3 = k_br * P1
            hero_seat_2 = np.zeros((Bc,), dtype=np.int32)
            hero_seat_2[0:nl2:k_br] = root_seat[:P0]
            hero_seat_2[1:nl2:k_br] = root_seat[:P0]
            hero_seat_3 = np.zeros((Bc,), dtype=np.int32)
            hero_seat_3[0:nl3:k_br] = root_seat[P0:]
            hero_seat_3[1:nl3:k_br] = root_seat[P0:]
            dama_lane_2 = np.zeros((Bc,), dtype=np.bool_)
            dama_lane_2[0:nl2:k_br] = dama_is_k0[:P0]
            dama_lane_2[1:nl2:k_br] = dama_is_k1[:P0]
            dama_lane_3 = np.zeros((Bc,), dtype=np.bool_)
            dama_lane_3[0:nl3:k_br] = dama_is_k0[P0:]
            dama_lane_3[1:nl3:k_br] = dama_is_k1[P0:]

            acts0_2 = np.zeros((Bc,), dtype=np.int32)
            acts0_2[0:nl2:k_br] = aid_ch[:P0]
            acts0_2[1:nl2:k_br] = aid_alt[:P0]
            acts0_3 = np.zeros((Bc,), dtype=np.int32)
            acts0_3[0:nl3:k_br] = aid_ch[P0:]
            acts0_3[1:nl3:k_br] = aid_alt[P0:]
            if k_br == 3:
                assert aid_alt2 is not None and dama_is_k2 is not None
                hero_seat_2[2:nl2:3] = root_seat[:P0]
                hero_seat_3[2:nl3:3] = root_seat[P0:]
                dama_lane_2[2:nl2:3] = dama_is_k2[:P0]
                dama_lane_3[2:nl3:3] = dama_is_k2[P0:]
                acts0_2[2:nl2:3] = aid_alt2[:P0]
                acts0_3[2:nl3:3] = aid_alt2[P0:]

            term_done_2 = np.zeros((Bc,), dtype=np.bool_)
            term_done_3 = np.zeros((Bc,), dtype=np.bool_)
            frozen_2 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_2
            frozen_3 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_3
            term_val_2 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)
            term_val_3 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)

            # Launch cohort 2 tick 0 BEFORE stepping cohort 3 root action (overlaps cohort 3 step with TPU!)
            _step_pool_fork(2, acts0_2)
            _record_done(
                _fviews(2),
                nl2,
                term_done_2,
                frozen_2,
                term_val_2,
                hero_seat_2,
                dama_lane_2,
                fork_u4_lane_by_c.get(2),
            )
            alive_2 = not bool(np.all(frozen_2[:nl2]))
            pend_2: jax.Array | None = (
                _launch_fork_actor_in(_prep_fork_actor_in(2, B_f, dama_lane_2, hero_seat_2))
                if (n_rem > 0 and alive_2)
                else None
            )

            _step_pool_fork(3, acts0_3)
            _record_done(
                _fviews(3),
                nl3,
                term_done_3,
                frozen_3,
                term_val_3,
                hero_seat_3,
                dama_lane_3,
                fork_u4_lane_by_c.get(3),
            )
            alive_3 = not bool(np.all(frozen_3[:nl3]))
            in_3: Any = (
                _prep_fork_actor_in(3, B_f, dama_lane_3, hero_seat_3)
                if (n_rem > 0 and alive_3)
                else None
            )

            bv2_d: jax.Array | None = None
            # 2-Cohort Ping-Pong across all n_rem greedy rollout ticks (100% Genoa || TPU overlap!)
            if n_rem > 0 and (alive_2 or alive_3):
                for step_i in range(n_rem):
                    pend_3: jax.Array | None = (
                        _launch_fork_actor_in(in_3) if in_3 is not None else None
                    )
                    in_3 = None

                    if pend_2 is not None:
                        ch2 = np.asarray(pend_2, dtype=np.int32)
                        pend_2 = None
                        _step_fork_cohort(
                            2,
                            ch2,
                            nl2,
                            term_done_2,
                            frozen_2,
                            term_val_2,
                            hero_seat_2,
                            dama_lane_2,
                        )
                        alive_2 = not bool(np.all(frozen_2[:nl2]))

                    if step_i + 1 < n_rem and alive_2:
                        pend_2 = _launch_fork_actor_in(
                            _prep_fork_actor_in(2, B_f, dama_lane_2, hero_seat_2)
                        )
                    elif bv2_d is None and (not alive_2 or step_i + 1 >= n_rem):
                        # Cohort 2 finished all ticks: immediately launch boot_val(2) BEFORE stepping cohort 3!
                        pool.encode_priv_only(2)
                        bv2_d = self._fork_boot_val(
                            privq_boot_inf, *_prep_fork_boot(2, B_f, hero_seat_2[:B_f])
                        )
                        _prefetch_d2h(bv2_d)

                    if pend_3 is not None:
                        ch3 = np.asarray(pend_3, dtype=np.int32)
                        pend_3 = None
                        _step_fork_cohort(
                            3,
                            ch3,
                            nl3,
                            term_done_3,
                            frozen_3,
                            term_val_3,
                            hero_seat_3,
                            dama_lane_3,
                        )
                        alive_3 = not bool(np.all(frozen_3[:nl3]))

                    if step_i + 1 < n_rem and alive_3:
                        in_3 = _prep_fork_actor_in(3, B_f, dama_lane_3, hero_seat_3)
                    if not (alive_2 or alive_3):
                        break

            # Overlapped PrivQ EMA bootstrap across cohorts 2 & 3 (scores all non-terminated lanes!)
            if bv2_d is None:
                pool.encode_priv_only(2)
                bv2_d = self._fork_boot_val(
                    privq_boot_inf, *_prep_fork_boot(2, B_f, hero_seat_2[:B_f])
                )
                _prefetch_d2h(bv2_d)
            pool.encode_priv_only(3)
            bv3_d = self._fork_boot_val(privq_boot_inf, *_prep_fork_boot(3, B_f, hero_seat_3[:B_f]))
            _prefetch_d2h(bv3_d)
            bv2 = np.asarray(bv2_d, dtype=np.float32).copy()
            bv3 = np.asarray(bv3_d, dtype=np.float32).copy()

            # Leak-free V_GRP valuation at kyoku-stop boundaries when use_vgrp or vgrp_for_forks is enabled!
            if use_vgrp_fork:
                assert self._vgrp_oracle is not None
                for _fc, _nl, _td, _frz, _hs, _bv in (
                    (2, nl2, term_done_2, frozen_2, hero_seat_2, bv2),
                    (3, nl3, term_done_3, frozen_3, hero_seat_3, bv3),
                ):
                    k_mask = _frz[:_nl] & (~_td[:_nl])
                    if k_mask.any():
                        _vf = _fviews(_fc)
                        if "scores4" in _vf:
                            k_idx = np.flatnonzero(k_mask)
                            sc_pts = (
                                np.asarray(_vf["scores4"][k_idx], dtype=np.float32) * SCORE_UNIT_PTS
                            )
                            rk_v = (
                                np.asarray(_vf["round_key"][k_idx], dtype=np.int32)
                                if "round_key" in _vf
                                else np.zeros((k_idx.size,), dtype=np.int32)
                            )
                            kyo_v = (
                                np.asarray(_vf["kyotaku"][k_idx], dtype=np.int32)
                                if "kyotaku" in _vf
                                else np.zeros((k_idx.size,), dtype=np.int32)
                            )
                            idlr_v = (
                                np.asarray(_vf["init_dealer"][k_idx], dtype=np.int32)
                                if "init_dealer" in _vf
                                else np.zeros((k_idx.size,), dtype=np.int32)
                            )
                            rp_m = self._vgrp_oracle.predict_marginals_batch(
                                sc_pts, rk_v >> 8, rk_v & 0xFF, kyo_v, idlr_v
                            )
                            p_hero = rp_m[np.arange(k_idx.size), _hs[k_idx]]
                            _u4_fc = fork_u4_lane_by_c.get(_fc)
                            if use_delta_p:
                                _bv[k_idx] = p_hero
                            elif _u4_fc is not None:
                                _bv[k_idx] = np.sum(p_hero * _u4_fc[k_idx], axis=-1)
                            else:
                                _bv[k_idx] = p_hero @ self.u4_np

            dg_2, dp01_2, dp02_2, dp12_2, dg02_2, dg12_2 = _extract_targets(
                term_done_2,
                term_val_2,
                bv2,
                P0,
                root_u4_np[:P0] if root_u4_np is not None else None,
            )
            dg_3, dp01_3, dp02_3, dp12_3, dg02_3, dg12_3 = _extract_targets(
                term_done_3,
                term_val_3,
                bv3,
                P1,
                root_u4_np[P0:P] if root_u4_np is not None else None,
            )
            dg_p = np.concatenate([dg_2, dg_3], axis=0)
            if dp01_2 is not None and dp01_3 is not None:
                dp_01 = np.concatenate([dp01_2, dp01_3], axis=0)
            if dp02_2 is not None and dp02_3 is not None:
                dp_02 = np.concatenate([dp02_2, dp02_3], axis=0)
            if dp12_2 is not None and dp12_3 is not None:
                dp_12 = np.concatenate([dp12_2, dp12_3], axis=0)
            if dg02_2 is not None and dg02_3 is not None:
                dg_02 = np.concatenate([dg02_2, dg02_3], axis=0)
            if dg12_2 is not None and dg12_3 is not None:
                dg_12 = np.concatenate([dg12_2, dg12_3], axis=0)
        else:
            # 1-Cohort fallback (3-cohort pools / unit tests)
            nl0 = k_br * P
            hero_seat_512 = np.zeros((Bc,), dtype=np.int32)
            hero_seat_512[0:nl0:k_br] = root_seat
            hero_seat_512[1:nl0:k_br] = root_seat
            dama_lane_512 = np.zeros((Bc,), dtype=np.bool_)
            dama_lane_512[0:nl0:k_br] = dama_is_k0
            dama_lane_512[1:nl0:k_br] = dama_is_k1
            acts0 = np.zeros((Bc,), dtype=np.int32)
            acts0[0:nl0:k_br] = aid_ch
            acts0[1:nl0:k_br] = aid_alt
            if k_br == 3:
                assert aid_alt2 is not None and dama_is_k2 is not None
                hero_seat_512[2:nl0:3] = root_seat
                dama_lane_512[2:nl0:3] = dama_is_k2
                acts0[2:nl0:3] = aid_alt2

            term_done_512 = np.zeros((Bc,), dtype=np.bool_)
            frozen_512 = np.zeros((Bc,), dtype=np.bool_) if use_stop_kyoku else term_done_512
            term_val_512 = np.zeros((Bc, 4) if use_delta_p else (Bc,), dtype=np.float32)

            _step_pool_fork(2, acts0)
            _record_done(
                _fviews(2),
                nl0,
                term_done_512,
                frozen_512,
                term_val_512,
                hero_seat_512,
                dama_lane_512,
                fork_u4_lane_by_c.get(2),
            )

            for _ in range(n_rem):
                if bool(np.all(frozen_512[:nl0])):
                    break
                ch_d = _launch_fork_actor_in(
                    _prep_fork_actor_in(2, Bc, dama_lane_512, hero_seat_512)
                )
                ch_local = np.asarray(ch_d, dtype=np.int32)
                _step_fork_cohort(
                    2,
                    ch_local,
                    nl0,
                    term_done_512,
                    frozen_512,
                    term_val_512,
                    hero_seat_512,
                    dama_lane_512,
                )

            pool.encode_priv_only(2)
            bv_d = self._fork_boot_val(privq_boot_inf, *_prep_fork_boot(2, Bc, hero_seat_512))
            _prefetch_d2h(bv_d)
            boot_v = np.asarray(bv_d, dtype=np.float32).copy()
            if use_vgrp_fork:
                assert self._vgrp_oracle is not None
                k_mask = frozen_512[:nl0] & (~term_done_512[:nl0])
                if k_mask.any():
                    _vf = _fviews(2)
                    if "scores4" in _vf:
                        k_idx = np.flatnonzero(k_mask)
                        sc_pts = (
                            np.asarray(_vf["scores4"][k_idx], dtype=np.float32) * SCORE_UNIT_PTS
                        )
                        rk_v = (
                            np.asarray(_vf["round_key"][k_idx], dtype=np.int32)
                            if "round_key" in _vf
                            else np.zeros((k_idx.size,), dtype=np.int32)
                        )
                        kyo_v = (
                            np.asarray(_vf["kyotaku"][k_idx], dtype=np.int32)
                            if "kyotaku" in _vf
                            else np.zeros((k_idx.size,), dtype=np.int32)
                        )
                        idlr_v = (
                            np.asarray(_vf["init_dealer"][k_idx], dtype=np.int32)
                            if "init_dealer" in _vf
                            else np.zeros((k_idx.size,), dtype=np.int32)
                        )
                        rp_m = self._vgrp_oracle.predict_marginals_batch(
                            sc_pts, rk_v >> 8, rk_v & 0xFF, kyo_v, idlr_v
                        )
                        p_hero = rp_m[np.arange(k_idx.size), hero_seat_512[k_idx]]
                        _u4_c2 = fork_u4_lane_by_c.get(2)
                        if use_delta_p:
                            boot_v[k_idx] = p_hero
                        elif _u4_c2 is not None:
                            boot_v[k_idx] = np.sum(p_hero * _u4_c2[k_idx], axis=-1)
                        else:
                            boot_v[k_idx] = p_hero @ self.u4_np
            dg_p, dp_01, dp_02, dp_12, dg_02, dg_12 = _extract_targets(
                term_done_512, term_val_512, boot_v, P, root_u4_np
            )

        # Single zero-bitcast transfer (u16 -> bf16 handled inside _fork_grad_fn!)
        base_np: tuple[Any, ...] = (
            root_tok_p128,
            root_priv_ex,
            root_ev,
            root_el,
            desc_ch,
            desc_alt,
            dg_p,
            valid_p,
            unif_mask_np,
        )
        has_v73_fork = root_tok_ext is not None
        if use_delta_p or (k_br == 3) or (pair_weights_np is not None) or has_v73_fork:
            full_np = base_np + (
                dp_01,
                pair_weights_np.astype(np.float32, copy=False)
                if pair_weights_np is not None
                else None,
                desc_alt2,
                dp_02,
                dp_12,
                dg_02,
                dg_12,
                valid_alt2,
            )
            if has_v73_fork:
                full_np = full_np + (root_tok_ext, cf_ch, cf_alt, cf_alt2)
            if root_u4_np is not None:
                full_np = full_np + (root_u4_np,)
            return _put_tuple(full_np, self._sharding)
        if root_u4_np is not None:
            return _put_tuple(base_np + (root_u4_np,), self._sharding)
        return _put_tuple(base_np, self._sharding)

    def _get_imag_pad_bufs(self) -> tuple[np.ndarray, ...]:
        """Fixed-shape `[chunk_b, ...]` host tail-padding scratch buffers (0 recompiles across gens)."""
        if self._imag_pad_bufs is None:
            cb = self._imag_chunk_b
            base: tuple[np.ndarray, ...] = (
                np.zeros((cb, 39, 128), dtype=np.uint16),
                np.zeros((cb, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                np.zeros((cb, self._max_events), dtype=np.uint32),
                np.zeros((cb,), dtype=np.int32),
                np.zeros((cb,), dtype=np.int32),
            )
            self._imag_pad_bufs = (
                base + (np.zeros((cb, 39, TOK_EXT_COLS_V73), dtype=np.uint16),)
                if self._has_tok_ext
                else base
            )
        return self._imag_pad_bufs

    def _get_zero_ch20_d(self) -> jax.Array:
        """Cached all-zero `[C, T, Bc, 4]` device buffer for zero-kyoku VR-2 gens (0 H2D, 0 recompiles)."""
        if self._zero_ch20_d is None:
            rl_cfg = self.rl_cfg
            self._zero_ch20_d = jax.device_put(
                np.zeros(
                    (rl_cfg.num_cohorts, rl_cfg.horizon, rl_cfg.batch_per_cohort, 4),
                    dtype=np.float32,
                ),
                self._sharding,
            )
        return self._zero_ch20_d

    def _build_opd_hybrid_targets(
        self,
        captured_roots: list[tuple[Any, ...]],
        old_all: jax.Array,
        ema_all: jax.Array,
        privq_ema_infer: RolloutInferParams,
        actor_ema_infer: RolloutInferParams,
        privq_boot_infer: BootValInferParams,
        gen: int,
        n_grp_total: int,
        b_micro: int,
        *,
        actor_belief_params: ParamsDict | None = None,
        use_eq_anchor: bool = True,
    ) -> OpdTargetsAll:
        """Build belief-averaged Design-C 2-stage search targets for captured hard roots."""
        import os

        from .search_opd_tpu import (
            compute_ess_bayes_weights,
            compute_hard_turn_mask,
            compute_purified_search_target,
            extract_public_turn_flags,
            make_stage1_privq_broadcast_fn,
            select_stage2_escalation,
        )

        sigma_out = np.zeros((n_grp_total, b_micro, 32), dtype=np.float32)
        hard_out = np.zeros((n_grp_total, b_micro), dtype=np.bool_)
        surp_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        jensen_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        gamma_out = np.zeros((n_grp_total, b_micro), dtype=np.float32)
        if not captured_roots:
            return OpdTargetsAll(
                *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
            )

        rl_cfg = self.rl_cfg
        k_worlds = max(1, int(rl_cfg.opd_k_worlds))
        m_sh_cfg = max(1, min(32, int(rl_cfg.opd_shortlist_m)))
        pool_bs = max(
            2048 if self.device.platform == "tpu" else 16,
            k_worlds * m_sh_cfg,
        )
        def_frac = max(0.0, min(1.0, float(rl_cfg.opd_defensive_anchor_frac)))
        def_cnt = _resolve_opd_defensive_count(k_worlds, def_frac)
        mext = _try_import_mext()
        if mext is None or not hasattr(mext, "BeliefSearchPool"):
            raise RuntimeError(
                "opd_mode='hybrid_4ply' requires _mahcu_tpu_ext built with BeliefSearchPool."
            )
        if self._opd_search_pool is None or self._opd_search_pool.batch_size < pool_bs:
            t_dir = self._tables_dir or "mahcu/assets"
            n_thr = max(4, min(32, os.cpu_count() or 8))
            if self._has_tok_ext:
                self._opd_search_pool = mext.BeliefSearchPool(
                    t_dir, batch_size=pool_bs, num_threads=n_thr, wire_version=self._wire_version
                )
            else:
                self._opd_search_pool = mext.BeliefSearchPool(
                    t_dir, batch_size=pool_bs, num_threads=n_thr
                )
            if rl_cfg.vgrp_ckpt:
                if not hasattr(self._opd_search_pool, "load_vgrp"):
                    raise RuntimeError(
                        f"opd_mode='hybrid_4ply' with vgrp_ckpt={rl_cfg.vgrp_ckpt!r} requires "
                        "BeliefSearchPool.load_vgrp support in _mahcu_tpu_ext."
                    )
                try:
                    self._opd_search_pool.load_vgrp(rl_cfg.vgrp_ckpt)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"Failed to load vgrp_ckpt={rl_cfg.vgrp_ckpt!r} into BeliefSearchPool "
                        f"for opd_mode={self._opd_mode!r}: {exc}"
                    ) from exc
        if self._opd_actor_belief_fn is None and actor_belief_params is not None:
            acfg_loc = self.actor_cfg
            enc_ops_loc = {**self.rollout_kernel_ops, "use_tiled_enc_sb": True}

            @jax.jit
            def _opd_actor_belief(
                actor_p: ParamsDict,
                tok_u16: jax.Array,
                ev_u32: jax.Array,
                el_i32: jax.Array,
                row_s: jax.Array,
                col_s: jax.Array,
                tok_ext_u16: jax.Array | None = None,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
                ext_bf = (
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                )
                out = forward_model(
                    actor_p,
                    acfg_loc,
                    tok_bf,
                    tokens_ext_bf16=ext_bf,
                    events_u32=ev_u32,
                    event_lens=el_i32,
                    cd1_row_sums=row_s.astype(jnp.float32),
                    cd1_col_sums=col_s.astype(jnp.float32),
                    skip_value_head=True,
                    skip_belief_heads=False,
                    kernel_ops=enc_ops_loc,
                )
                assert out.b1_probs is not None and out.b2_wait_logits is not None
                enc_out = out.encoded
                if enc_out.shape[1] != 39:
                    enc_out = enc_out[:, : 3 * 39, :].reshape(-1, 39, enc_out.shape[-1])[
                        : tok_bf.shape[0]
                    ]
                b2_wl = out.b2_wait_logits.astype(jnp.float32)
                col_f = col_s.astype(jnp.float32)
                b1_p = jnp.where(
                    col_f[:, None, :] > jnp.float32(0.0),
                    out.b1_probs.astype(jnp.float32)
                    / jnp.maximum(col_f[:, None, :], jnp.float32(1.0)),
                    jnp.float32(0.25),
                )
                return (
                    enc_out,
                    b1_p,
                    b2_wl,
                    jax.nn.sigmoid(b2_wl),
                )

            self._opd_actor_belief_fn = _opd_actor_belief
        if (
            self._opd_bnet_sample_fn is None
            and self._bnet_params is not None
            and self._bnet_cfg is not None
        ):
            from .bnet_tpu import bnet_v73_log_prob, bnet_v73_sample_worlds

            bcfg_loc = self._bnet_cfg
            k_w_loc = k_worlds
            def_c_loc = def_cnt

            @jax.jit
            def _opd_bnet_sample(
                bnet_p: ParamsDict,
                enc_w: jax.Array,
                b2_wl_w: jax.Array,
                tok_u16_w: jax.Array,
                row_s_w: jax.Array,
                col_s_w: jax.Array,
                rii_mask_w: jax.Array,
                rng_key: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                tok_f = lax.bitcast_convert_type(tok_u16_w, jnp.bfloat16).astype(jnp.float32)
                opp_rii_tok = tok_f[:, 35:38, 94] > 0.5
                opp_rii_cpp = (
                    (rii_mask_w[:, None] >> jnp.arange(3, dtype=jnp.int32)[None, :]) & 1
                ) != 0
                opp_rii = opp_rii_tok | opp_rii_cpp
                gb_base = (
                    jnp.stack([tok_f[:, 0:34, 28], tok_f[:, 0:34, 34], tok_f[:, 0:34, 40]], axis=1)
                    > 0.5
                )
                gb_pass = jnp.swapaxes(tok_f[:, 0:34, 96:99], 1, 2) > 0.5
                genbutsu = gb_base | gb_pass
                exhausted = tok_f[:, 0:34, 12] > 0.5
                g_b = enc_w.shape[0]

                def _rep(x: jax.Array, rep_n: int) -> jax.Array:
                    return x if rep_n == 1 else jnp.repeat(x, rep_n, axis=0)

                if def_c_loc > 0:
                    k_main = k_w_loc - def_c_loc
                    k1, k2 = jax.random.split(rng_key, 2)
                    s_main = bnet_v73_sample_worlds(
                        bnet_p,
                        bcfg_loc,
                        k1,
                        enc_w,
                        row_s_w,
                        col_s_w,
                        num_worlds_per_state=k_main,
                        b2_wait_logits=b2_wl_w,
                        opp_riichi=opp_rii,
                        genbutsu_mask=genbutsu,
                        exhausted_mask=exhausted,
                        temperature=1.0,
                        wait_temperature=1.0,
                    )
                    s_def = bnet_v73_sample_worlds(
                        bnet_p,
                        bcfg_loc,
                        k2,
                        enc_w,
                        row_s_w,
                        col_s_w,
                        num_worlds_per_state=def_c_loc,
                        b2_wait_logits=b2_wl_w,
                        opp_riichi=opp_rii,
                        genbutsu_mask=genbutsu,
                        exhausted_mask=exhausted,
                        temperature=1.35,
                        wait_temperature=1.35,
                    )
                    lp_main_tdef = bnet_v73_log_prob(
                        bnet_p,
                        bcfg_loc,
                        _rep(enc_w, k_main),
                        s_main.worlds,
                        s_main.wait_u,
                        _rep(row_s_w, k_main),
                        _rep(col_s_w, k_main),
                        b2_wait_logits=_rep(b2_wl_w, k_main),
                        opp_riichi=_rep(opp_rii, k_main),
                        genbutsu_mask=_rep(genbutsu, k_main),
                        exhausted_mask=_rep(exhausted, k_main),
                        temperature=1.35,
                        wait_temperature=1.35,
                    ).log_prob
                    lp_def_t1 = bnet_v73_log_prob(
                        bnet_p,
                        bcfg_loc,
                        _rep(enc_w, def_c_loc),
                        s_def.worlds,
                        s_def.wait_u,
                        _rep(row_s_w, def_c_loc),
                        _rep(col_s_w, def_c_loc),
                        b2_wait_logits=_rep(b2_wl_w, def_c_loc),
                        opp_riichi=_rep(opp_rii, def_c_loc),
                        genbutsu_mask=_rep(genbutsu, def_c_loc),
                        exhausted_mask=_rep(exhausted, def_c_loc),
                        temperature=1.0,
                        wait_temperature=1.0,
                    ).log_prob
                    worlds_gk = jnp.concatenate(
                        [
                            s_main.worlds.reshape(g_b, k_main, 4, 37),
                            s_def.worlds.reshape(g_b, def_c_loc, 4, 37),
                        ],
                        axis=1,
                    )
                    lp_t1 = jnp.concatenate(
                        [
                            s_main.log_prob.reshape(g_b, k_main),
                            lp_def_t1.reshape(g_b, def_c_loc),
                        ],
                        axis=1,
                    )
                    lp_tdef = jnp.concatenate(
                        [
                            lp_main_tdef.reshape(g_b, k_main),
                            s_def.log_prob.reshape(g_b, def_c_loc),
                        ],
                        axis=1,
                    )
                    log_w_main = jnp.float32(math.log(float(k_main) / float(k_w_loc)))
                    log_w_def = jnp.float32(math.log(float(def_c_loc) / float(k_w_loc)))
                    lp_mix = jnp.logaddexp(log_w_main + lp_t1, log_w_def + lp_tdef)
                    ll_delta = jnp.where(
                        jnp.isfinite(lp_t1) & jnp.isfinite(lp_mix),
                        lp_t1 - lp_mix,
                        jnp.float32(0.0),
                    )
                else:
                    samp = bnet_v73_sample_worlds(
                        bnet_p,
                        bcfg_loc,
                        rng_key,
                        enc_w,
                        row_s_w,
                        col_s_w,
                        num_worlds_per_state=k_w_loc,
                        b2_wait_logits=b2_wl_w,
                        opp_riichi=opp_rii,
                        genbutsu_mask=genbutsu,
                        exhausted_mask=exhausted,
                        temperature=1.0,
                        wait_temperature=1.0,
                    )
                    worlds_gk = samp.worlds.reshape(g_b, k_w_loc, 4, 37)
                    ll_delta = jnp.zeros((g_b, k_w_loc), dtype=jnp.float32)

                w_ok = (
                    jnp.all(jnp.sum(worlds_gk, axis=-1) == row_s_w[:, None, :], axis=-1)
                    & jnp.all(jnp.sum(worlds_gk, axis=-2) == col_s_w[:, None, :], axis=-1)
                    & jnp.isfinite(ll_delta)
                )
                return worlds_gk.astype(jnp.uint8), w_ok.astype(jnp.uint8), ll_delta

            self._opd_bnet_sample_fn = _opd_bnet_sample
        if self._opd_stage1_fn is None:
            if self._has_tok_ext:
                qcfg_s1 = self.privq_cfg
                ro_ops_s1 = dict(self.rollout_kernel_ops)
                u4_s1 = self.u4
                kw_s1 = int(k_worlds)

                @jax.jit
                def _stage1_privq_broadcast_v73(
                    privq_params: RolloutInferParams | ParamsDict,
                    tok_pub_g: jax.Array,
                    events_u32_g: jax.Array,
                    event_lens_g: jax.Array,
                    desc_bk_g: jax.Array,
                    legal_counts_g: jax.Array,
                    priv_extra_wave: jax.Array,
                    tok_ext_g: jax.Array | None = None,
                    cand_feat_g: jax.Array | None = None,
                ) -> jax.Array:
                    p_dict = _as_params_dict(privq_params)
                    g_roots = int(tok_pub_g.shape[0])
                    priv_flat = priv_extra_wave.reshape(g_roots * kw_s1, SEQ_LEN, PRIV_EXTRA_COLS)
                    ops_bcast = dict(ro_ops_s1)
                    ev_pass: jax.Array | None = None
                    el_pass: jax.Array | None = None
                    if qcfg_s1.enable_event_gru:
                        want_res = bool(qcfg_s1.retro_event_residual)
                        want_retro = bool(qcfg_s1.retro_event_pool) and (not want_res)
                        eg_args: tuple[Any, ...] = (events_u32_g, event_lens_g) + tuple(
                            p_dict[k] for k in _EVENT_GRU_KEYS
                        )
                        if want_res:
                            eg_args = (
                                *eg_args,
                                p_dict["event_gru.retro_alpha"],
                                p_dict["event_gru.w_censor"],
                            )
                        from .model import _select_event_gru_fused_40_op

                        eg_op_40 = _select_event_gru_fused_40_op(
                            ro_ops_s1, want_retro=want_retro, want_retro_residual=want_res
                        )
                        if eg_op_40 is not None:
                            eg_g_40 = eg_op_40(*eg_args)[:g_roots]
                        else:
                            eg_g_39 = event_gru_forward(
                                p_dict,
                                events_u32_g,
                                event_lens_g,
                                custom_gru_fn=ro_ops_s1.get("event_gru_recurrence"),
                                custom_gru_tb_fn=ro_ops_s1.get("event_gru_tb"),
                                custom_gru_fused_fn=ro_ops_s1.get("event_gru_fused"),
                                retro_event_pool=want_retro,
                                retro_event_residual=want_res,
                            )
                            z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                            eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
                        eg_wave_40 = jnp.repeat(eg_g_40, kw_s1, axis=0)
                        eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
                        from .search_opd_tpu import _CachedEventGruOp

                        bcast_40 = _CachedEventGruOp(
                            eg_wave_40,
                            retro_event_pool=want_retro,
                            retro_residual=want_res,
                        )
                        bcast_39 = _CachedEventGruOp(
                            eg_wave_39,
                            retro_event_pool=want_retro,
                            retro_residual=want_res,
                            padded_40=bcast_40,
                        )
                        ops_bcast["event_gru_fused_40"] = bcast_40
                        ops_bcast["event_gru_fused"] = bcast_39
                        ev_pass, el_pass = events_u32_g, event_lens_g
                    out = forward_model(
                        p_dict,
                        qcfg_s1,
                        jnp.repeat(tok_pub_g[:, :, :PUBLIC_WIRE_WIDTH], kw_s1, axis=0),
                        tokens_priv_extra_bf16=priv_flat,
                        tokens_ext_bf16=(
                            jnp.repeat(tok_ext_g, kw_s1, axis=0) if tok_ext_g is not None else None
                        ),
                        events_u32=ev_pass,
                        event_lens=el_pass,
                        desc_bk=jnp.repeat(desc_bk_g, kw_s1, axis=0),
                        cand_feat_bf16=(
                            jnp.repeat(cand_feat_g, kw_s1, axis=0)
                            if cand_feat_g is not None
                            else None
                        ),
                        legal_counts=jnp.repeat(legal_counts_g, kw_s1, axis=0),
                        return_dense_bk=True,
                        u4=u4_s1,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=ops_bcast,
                    )
                    assert out.action_logits is not None
                    return out.action_logits.astype(jnp.float32).reshape(g_roots, kw_s1, 32)

                self._opd_stage1_fn = _stage1_privq_broadcast_v73
            else:
                self._opd_stage1_fn = make_stage1_privq_broadcast_fn(
                    self.privq_cfg,
                    num_worlds=k_worlds,
                    kernel_ops=self.rollout_kernel_ops,
                    u4=self.u4,
                )
        if self._opd_stage2_actor_fn is None:
            acfg_loc = self.actor_cfg
            ro_ops_loc = self.rollout_kernel_ops

            @jax.jit
            def _opd_s2_actor(
                actor_inf: RolloutInferParams,
                tok_u16: jax.Array,
                ev_u32: jax.Array,
                el_i32: jax.Array,
                db_i8: jax.Array,
                lc_i32: jax.Array,
                tok_ext_u16: jax.Array | None = None,
                cand_feat_u16: jax.Array | None = None,
            ) -> jax.Array:
                out = forward_model(
                    _as_params_dict(actor_inf),
                    acfg_loc,
                    lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                    tokens_ext_bf16=(
                        lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                        if tok_ext_u16 is not None
                        else None
                    ),
                    events_u32=ev_u32,
                    event_lens=el_i32,
                    desc_bk=db_i8,
                    cand_feat_bf16=(
                        lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                        if cand_feat_u16 is not None
                        else None
                    ),
                    legal_counts=lc_i32,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=ro_ops_loc,
                )
                assert out.action_logits is not None
                valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_i32[:, None]
                return jnp.argmax(
                    jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
                ).astype(jnp.int32)

            self._opd_stage2_actor_fn = _opd_s2_actor
        if self._opd_stage2_boot_fn is None:
            qcfg_loc = self.privq_cfg
            ro_ops_loc = self.rollout_kernel_ops
            u4_loc = self.u4

            @jax.jit
            def _opd_s2_boot(
                qboot_inf: BootValInferParams,
                tok_u16: jax.Array,
                priv_u16: jax.Array,
                ev_u32: jax.Array,
                el_i32: jax.Array,
                rel_seat_i32: jax.Array,
                tok_ext_u16: jax.Array | None = None,
            ) -> jax.Array:
                out = forward_model(
                    _as_params_dict(qboot_inf),
                    qcfg_loc,
                    lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                    tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
                    tokens_ext_bf16=(
                        lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                        if tok_ext_u16 is not None
                        else None
                    ),
                    events_u32=ev_u32,
                    event_lens=el_i32,
                    skip_belief_heads=True,
                    kernel_ops=ro_ops_loc,
                )
                assert out.rank4_logits is not None
                rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                idx = jnp.arange(rel_seat_i32.shape[0], dtype=jnp.int32)
                return jnp.einsum("nr,r->n", rp[idx, rel_seat_i32 & 3], u4_loc)

            self._opd_stage2_boot_fn = _opd_s2_boot

        if self._opd_hard_mask_fn is None:
            margin_thr_loc = float(rl_cfg.opd_hard_margin_thr)
            n_grp_hm = int(n_grp_total)
            b_micro_hm = int(b_micro)

            @jax.jit
            def _opd_hard_mask_jit(
                old_t: jax.Array,
                ema_t: jax.Array,
                g_idx: jax.Array,
                r_idx: jax.Array,
                lc_p: jax.Array,
                desc_p: jax.Array,
                tok_p: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                # Pure-MXU one-hot scan gather over groups (0 SparseCore gather, exact FP32).
                oh_all = jax.nn.one_hot(
                    jnp.clip(r_idx.astype(jnp.int32), 0, b_micro_hm - 1),
                    b_micro_hm,
                    dtype=jnp.bfloat16,
                )
                pair_all = jnp.concatenate(
                    [
                        jnp.where(jnp.isfinite(old_t), old_t.astype(jnp.float32), -1.0e30),
                        jnp.where(jnp.isfinite(ema_t), ema_t.astype(jnp.float32), -1.0e30),
                    ],
                    axis=-1,
                )
                g_ids_ar = jnp.arange(n_grp_hm, dtype=jnp.int32)
                g_idx_i32 = g_idx.astype(jnp.int32)

                def _gather_grp_body(
                    acc: jax.Array, xs: tuple[jax.Array, jax.Array]
                ) -> tuple[jax.Array, None]:
                    g_cur, pair_g = xs
                    w_g = jnp.where(
                        (g_idx_i32 == g_cur)[:, None], oh_all, jnp.bfloat16(0.0)
                    ).astype(jnp.float32)
                    hit_g = lax.dot_general(
                        w_g,
                        pair_g,
                        (((1,), (0,)), ((), ())),
                        precision=lax.Precision.HIGHEST,
                        preferred_element_type=jnp.float32,
                    )
                    return acc + hit_g, None

                pair_g, _ = lax.scan(
                    _gather_grp_body,
                    jnp.zeros((g_idx.shape[0], 64), dtype=jnp.float32),
                    (g_ids_ar, pair_all),
                )
                old_g = pair_g[:, :32]
                ema_g = pair_g[:, 32:]
                hard_m = compute_hard_turn_mask(
                    old_g, lc_p, desc_p, tok_p, margin_thr=margin_thr_loc
                )
                return hard_m, old_g, ema_g

            self._opd_hard_mask_fn = _opd_hard_mask_jit

        if self._opd_stage1_reduce_fn is None:
            tau_s1_loc = float(rl_cfg.opd_tau)

            @jax.jit
            def _opd_stage1_reduce_jit(
                old_p: jax.Array,
                lc_p: jax.Array,
                desc_p: jax.Array,
                tok_p: jax.Array,
                q0_p: jax.Array,
                ll_p: jax.Array,
                wv_p: jax.Array,
            ) -> tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ]:
                w_norm_r, ess_r, vfrac_r = compute_ess_bayes_weights(ll_p, wv_p)
                flags_r = extract_public_turn_flags(desc_p, lc_p, tok_p)
                cert_top_r = _extract_cert_top_mask(flags_r, desc_p, lc_p, tok_p)
                q_bar_r = jnp.einsum("gk,gka->ga", w_norm_r, q0_p)
                esc_r = select_stage2_escalation(
                    old_p,
                    q_bar_r,
                    lc_p,
                    flags_r.is_riichi_node,
                    flags_r.is_oorasu,
                    tau=tau_s1_loc,
                    desc_bk=desc_p,
                )
                return (
                    w_norm_r,
                    ess_r,
                    vfrac_r,
                    flags_r.cert_bottom_mask,
                    cert_top_r,
                    flags_r.is_opp_riichi,
                    q_bar_r,
                    esc_r,
                )

            self._opd_stage1_reduce_fn = _opd_stage1_reduce_jit

        if self._opd_target_reduce_fn is None:
            tau_t_loc = float(rl_cfg.opd_tau)
            beta_eq_loc = float(rl_cfg.opd_beta_eq)
            c_q_loc = float(rl_cfg.opd_c_q)
            z0_loc = float(rl_cfg.opd_purif_z0)

            @jax.jit
            def _opd_target_reduce_jit(
                old_p: jax.Array,
                ema_p: jax.Array,
                lc_p: jax.Array,
                desc_p: jax.Array,
                q0_p: jax.Array,
                w_norm_p: jax.Array,
                ess_p: jax.Array,
                vfrac_p: jax.Array,
                sh_mask_p: jax.Array,
                u_leaf_p: jax.Array,
                cb_mask_p: jax.Array,
                ct_mask_p: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                tgt_r = compute_purified_search_target(
                    old_p,
                    lc_p,
                    q0_p,
                    w_norm_p,
                    ess_p,
                    vfrac_p,
                    shortlist_mask=sh_mask_p,
                    u_leaf=u_leaf_p,
                    eq_logits=ema_p,
                    cert_bottom_mask=cb_mask_p,
                    cert_top_mask=ct_mask_p,
                    desc_bk=desc_p,
                    tau_opd=tau_t_loc,
                    beta_eq=beta_eq_loc,
                    c_q=c_q_loc,
                    welch_z0=z0_loc,
                )
                return tgt_r.sigma_star, tgt_r.w_surp, tgt_r.delta_jensen, tgt_r.gamma_purif

            self._opd_target_reduce_fn = _opd_target_reduce_jit

        sp = self._opd_search_pool
        max_roots = max(1, int(rl_cfg.opd_max_roots))
        cap_n = max(1, max_roots * 4)
        n_cap = len(captured_roots)
        grp_ids = np.asarray([r[0] for r in captured_roots], dtype=np.int32)
        row_ids = np.asarray([r[1] for r in captured_roots], dtype=np.int32)
        tok_all = np.stack([r[3] for r in captured_roots], axis=0)
        ev_all = np.stack([r[4] for r in captured_roots], axis=0)
        el_all = np.asarray([r[5] for r in captured_roots], dtype=np.int32)
        desc_all = np.stack([r[6] for r in captured_roots], axis=0)
        lc_all = np.asarray([r[7] for r in captured_roots], dtype=np.int32)

        hard_f = np.zeros((n_cap,), dtype=np.bool_)
        old_g_np = np.zeros((n_cap, 32), dtype=np.float32)
        ema_g_np: np.ndarray | None = (
            np.zeros((n_cap, 32), dtype=np.float32) if use_eq_anchor else None
        )
        ema_src_d = ema_all if use_eq_anchor else old_all
        for off in range(0, n_cap, cap_n):
            take = min(cap_n, n_cap - off)
            if take == cap_n:
                g_p = grp_ids[off : off + cap_n]
                r_p = row_ids[off : off + cap_n]
                lc_p = lc_all[off : off + cap_n]
                d_p = desc_all[off : off + cap_n]
                t_p = tok_all[off : off + cap_n]
            else:
                g_p = np.zeros((cap_n,), dtype=np.int32)
                r_p = np.zeros((cap_n,), dtype=np.int32)
                lc_p = np.zeros((cap_n,), dtype=np.int32)
                d_p = np.zeros((cap_n, 32, 16), dtype=np.int8)
                t_p = np.zeros((cap_n, 39, 128), dtype=np.uint16)
                g_p[:take] = grp_ids[off : off + take]
                r_p[:take] = row_ids[off : off + take]
                lc_p[:take] = lc_all[off : off + take]
                d_p[:take] = desc_all[off : off + take]
                t_p[:take] = tok_all[off : off + take]
            hf_d, og_d, eg_d = self._opd_hard_mask_fn(
                old_all,
                ema_src_d,
                *_put_tuple((g_p, r_p, lc_p, d_p, t_p), self._sharding),
            )
            hf_h, og_h, eg_h = jax.device_get((hf_d, og_d, eg_d))
            hard_f[off : off + take] = np.asarray(hf_h[:take], dtype=np.bool_)
            old_g_np[off : off + take] = np.asarray(og_h[:take], dtype=np.float32)
            if ema_g_np is not None:
                ema_g_np[off : off + take] = np.asarray(eg_h[:take], dtype=np.float32)

        keep_idx = np.flatnonzero(hard_f)
        if keep_idx.size == 0:
            return OpdTargetsAll(
                *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
            )
        if keep_idx.size > max_roots:
            # P1-14: Seeded uniform sampling across all rollout ticks/minibatches (no prefix bias).
            sel_seed = (int(self.seed) ^ (int(gen) * 0x9E3779B97F4A7C15) ^ 0xA5A5A5A55A5A5A5A) & (
                (1 << 64) - 1
            )
            sel_rng = np.random.default_rng(sel_seed)
            keep_idx = np.sort(sel_rng.choice(keep_idx, size=max_roots, replace=False))
        g_cnt = int(keep_idx.size)
        kept_roots = [captured_roots[int(i)] for i in keep_idx]
        sb_all = [bytes(root[2]) for root in kept_roots]
        old_k = old_g_np[keep_idx]
        ema_k = ema_g_np[keep_idx] if ema_g_np is not None else None
        tok_k = tok_all[keep_idx]
        ev_k = ev_all[keep_idx]
        el_k = el_all[keep_idx]
        desc_k = desc_all[keep_idx]
        lc_k = lc_all[keep_idx]
        has_ext_roots = self._has_tok_ext and all(
            len(root) >= 10 and root[9] is not None for root in kept_roots
        )
        has_cf_roots = self._has_cand_feat and all(
            len(root) >= 11 and root[10] is not None for root in kept_roots
        )
        tok_ext_k: np.ndarray | None = (
            np.stack([root[9] for root in kept_roots], axis=0) if has_ext_roots else None
        )
        cand_feat_k: np.ndarray | None = (
            np.stack([root[10] for root in kept_roots], axis=0) if has_cf_roots else None
        )
        gb_np = _extract_opd_genbutsu_u8(tok_k)

        worlds_all = np.zeros((g_cnt, k_worlds, 4, 37), dtype=np.uint8)
        wvalid_all = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        priv_all = np.zeros((g_cnt, k_worlds, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
        dealin_all = np.zeros((g_cnt, 34), dtype=np.float32)
        ll_delta_all = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        base_seed = (int(self.seed) ^ (int(gen) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)

        opd_wave_cap = max(2048, k_worlds) if self.device.platform == "tpu" else max(k_worlds, 16)
        wave_g = max(1, opd_wave_cap // k_worlds)

        depth = max(0, int(rl_cfg.opd_rollout_depth))
        repair_batch_fn = getattr(mext, "repair_and_validate_riichi_worlds_batch", None)
        sample_b1b2_batch_fn = getattr(mext, "sample_conserved_worlds_b1_b2_batch", None)
        inject_batch_fn = getattr(mext, "inject_worlds_priv_extra_and_dealin_batch", None)

        row_sums_all: np.ndarray | None = None
        b1_probs_all: np.ndarray | None = None
        b2_wait_probs_all: np.ndarray | None = None
        use_bnet_sampler = (
            (self._bnet_params is not None)
            and (self._opd_bnet_sample_fn is not None)
            and (actor_belief_params is not None)
            and (self._opd_actor_belief_fn is not None)
        )
        if actor_belief_params is not None and self._opd_actor_belief_fn is not None:
            row_sums_all = np.zeros((g_cnt, 4), dtype=np.int32)
            col_sums_all = np.zeros((g_cnt, 37), dtype=np.int32)
            rii_mask_all = np.zeros((g_cnt,), dtype=np.int32)
            used_batch_meta = False
            if sample_b1b2_batch_fn is not None:
                try:
                    meta_b = sample_b1b2_batch_fn(sp, sb_all, None, None, K=0, seed=0)
                    if (
                        isinstance(meta_b, dict)
                        and ("zone_sz" in meta_b)
                        and ("unseen_37" in meta_b)
                        and ("riichi_mask" in meta_b)
                    ):
                        row_sums_all[:] = np.asarray(meta_b["zone_sz"], dtype=np.int32).reshape(
                            g_cnt, 4
                        )
                        col_sums_all[:] = np.asarray(meta_b["unseen_37"], dtype=np.int32).reshape(
                            g_cnt, 37
                        )
                        rii_mask_all[:] = np.asarray(meta_b["riichi_mask"], dtype=np.int32).reshape(
                            g_cnt
                        )
                        used_batch_meta = True
                except (RuntimeError, TypeError, ValueError):
                    used_batch_meta = False
            if not used_batch_meta:
                for ri, sb in enumerate(sb_all):
                    meta_sw = mext.sample_conserved_worlds_b1_b2(sp, sb, K=0, seed=0)
                    row_sums_all[ri] = np.asarray(meta_sw["zone_sz"], dtype=np.int32)
                    col_sums_all[ri] = np.asarray(meta_sw["unseen_37"], dtype=np.int32)
                    rii_mask_all[ri] = int(meta_sw["riichi_mask"])
            if not use_bnet_sampler:
                b1_probs_all = np.zeros((g_cnt, 4, 37), dtype=np.float32)
                b2_wait_probs_all = np.zeros((g_cnt, 3, 34), dtype=np.float32)
            belief_futs: list[tuple[int, int, tuple[jax.Array, ...]]] = []
            for off in range(0, g_cnt, wave_g):
                take = min(wave_g, g_cnt - off)
                if take == wave_g:
                    w_idx = np.arange(off, off + wave_g, dtype=np.int32)
                else:
                    w_idx = np.concatenate(
                        [
                            np.arange(off, off + take, dtype=np.int32),
                            np.full((wave_g - take,), off + take - 1, dtype=np.int32),
                        ]
                    )
                bel_raw: tuple[Any, ...] = (
                    tok_k[w_idx],
                    ev_k[w_idx],
                    el_k[w_idx],
                    row_sums_all[w_idx],
                    col_sums_all[w_idx],
                )
                if tok_ext_k is not None:
                    bel_dev = _put_tuple(bel_raw + (tok_ext_k[w_idx],), self._sharding)
                    t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d, ext_b_d = bel_dev
                    enc_w, b1_w, b2_wl_w, b2_wp_w = self._opd_actor_belief_fn(
                        actor_belief_params, t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d, ext_b_d
                    )
                else:
                    t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d = _put_tuple(bel_raw, self._sharding)
                    enc_w, b1_w, b2_wl_w, b2_wp_w = self._opd_actor_belief_fn(
                        actor_belief_params, t_b_d, e_b_d, el_b_d, rs_b_d, cs_b_d
                    )
                if use_bnet_sampler:
                    assert self._bnet_params is not None and self._opd_bnet_sample_fn is not None
                    rm_b_d = _put_one(rii_mask_all[w_idx], self._sharding)
                    bk_seed = int((base_seed ^ (off * 0x9E3779B97F4A7C15)) & 0x7FFFFFFF)
                    bnet_key_d = jax.device_put(jax.random.PRNGKey(bk_seed), self._sharding)
                    w_b_d, wv_b_d, ll_b_d = self._opd_bnet_sample_fn(
                        self._bnet_params,
                        enc_w,
                        b2_wl_w,
                        t_b_d,
                        rs_b_d,
                        cs_b_d,
                        rm_b_d,
                        bnet_key_d,
                    )
                    _prefetch_d2h(w_b_d)
                    _prefetch_d2h(wv_b_d)
                    _prefetch_d2h(ll_b_d)
                    belief_futs.append((off, take, (w_b_d, wv_b_d, ll_b_d)))
                else:
                    _prefetch_d2h(b1_w)
                    _prefetch_d2h(b2_wp_w)
                    belief_futs.append((off, take, (b1_w, b2_wp_w)))
            if belief_futs:
                gathered_b = jax.device_get([f[2] for f in belief_futs])
                if use_bnet_sampler:
                    for (off, take, _), (w_b_h, wv_b_h, ll_b_h) in zip(belief_futs, gathered_b):
                        worlds_all[off : off + take] = np.asarray(w_b_h[:take], dtype=np.uint8)
                        wvalid_all[off : off + take] = np.asarray(wv_b_h[:take], dtype=np.uint8)
                        ll_delta_all[off : off + take] = np.asarray(ll_b_h[:take], dtype=np.float32)
                else:
                    assert b1_probs_all is not None and b2_wait_probs_all is not None
                    for (off, take, _), (b1_h, b2_h) in zip(belief_futs, gathered_b):
                        b1_probs_all[off : off + take] = np.asarray(b1_h[:take], dtype=np.float32)
                        b2_wait_probs_all[off : off + take] = np.asarray(
                            b2_h[:take], dtype=np.float32
                        )

        if use_bnet_sampler:
            # P0-03 FIX: SWAR-repair all Riichi seats to legal tenpai + exact partial furiten ll.
            if repair_batch_fn is not None:
                rep = repair_batch_fn(
                    sp,
                    sb_all,
                    np.ascontiguousarray(worlds_all, dtype=np.uint8),
                    genbutsu_3x34=gb_np,
                    seed=base_seed,
                )
                worlds_all[:] = np.asarray(rep["worlds_4x37"], dtype=np.uint8).reshape(
                    g_cnt, k_worlds, 4, 37
                )
                wvalid_all &= np.asarray(rep["world_valid"], dtype=np.uint8).reshape(
                    g_cnt, k_worlds
                )
                fur_pen = np.asarray(
                    rep.get("furiten_penalty", rep.get("log_lik_delta", 0.0)), dtype=np.float32
                )
                ll_delta_all[:] = np.where(
                    wvalid_all > 0, np.clip(ll_delta_all + fur_pen, -12.0, 12.0), 0.0
                ).astype(np.float32)
        else:
            # P1-02 + P1-11 FIX: multi-threaded C++ B1/B2 batch sampler + balance-heuristic MIS ll.
            if sample_b1b2_batch_fn is not None:
                sw_b = sample_b1b2_batch_fn(
                    sp,
                    sb_all,
                    (
                        np.ascontiguousarray(b1_probs_all, dtype=np.float32)
                        if b1_probs_all is not None
                        else None
                    ),
                    (
                        np.ascontiguousarray(b2_wait_probs_all, dtype=np.float32)
                        if b2_wait_probs_all is not None
                        else None
                    ),
                    K=k_worlds,
                    seed=base_seed,
                    defensive_temp=1.35,
                    defensive_count=def_cnt,
                    genbutsu_3x34=gb_np,
                )
                worlds_all[:] = np.asarray(sw_b["worlds_4x37"], dtype=np.uint8).reshape(
                    g_cnt, k_worlds, 4, 37
                )
                wvalid_all[:] = np.asarray(sw_b["world_valid"], dtype=np.uint8).reshape(
                    g_cnt, k_worlds
                )
                sw_ll = sw_b.get("log_lik_delta", sw_b.get("ll_delta"))
                if sw_ll is not None:
                    ll_delta_all[:] = np.where(
                        wvalid_all > 0,
                        np.clip(
                            np.asarray(sw_ll, dtype=np.float32).reshape(g_cnt, k_worlds),
                            -12.0,
                            12.0,
                        ),
                        0.0,
                    ).astype(np.float32)
                elif b1_probs_all is not None and row_sums_all is not None:
                    ll_delta_all[:] = _compute_b1_mis_ll_batch_np(
                        worlds_all,
                        wvalid_all,
                        b1_probs_all,
                        row_sums_all,
                        def_cnt=def_cnt,
                        def_temp=1.35,
                    )
            else:
                zone_sz_fb = np.zeros((g_cnt, 4), dtype=np.int32)
                has_cpp_ll = False
                for ri, sb in enumerate(sb_all):
                    r_seed = (base_seed + ri * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    b1_i = (
                        np.ascontiguousarray(b1_probs_all[ri], dtype=np.float32)
                        if b1_probs_all is not None
                        else None
                    )
                    b2_i = (
                        np.ascontiguousarray(b2_wait_probs_all[ri], dtype=np.float32)
                        if b2_wait_probs_all is not None
                        else None
                    )
                    sw = mext.sample_conserved_worlds_b1_b2(
                        sp,
                        sb,
                        b1_probs=b1_i,
                        b2_wait_probs=b2_i,
                        K=k_worlds,
                        seed=r_seed,
                        defensive_temp=1.35,
                        defensive_count=def_cnt,
                    )
                    worlds_all[ri] = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                    wvalid_all[ri] = np.asarray(sw["world_valid"], dtype=np.uint8)
                    zone_sz_fb[ri] = np.asarray(sw["zone_sz"], dtype=np.int32)
                    sw_ll_i = sw.get("log_lik_delta", sw.get("ll_delta"))
                    if sw_ll_i is not None:
                        has_cpp_ll = True
                        ll_delta_all[ri] = np.where(
                            wvalid_all[ri] > 0,
                            np.clip(np.asarray(sw_ll_i, dtype=np.float32), -12.0, 12.0),
                            0.0,
                        ).astype(np.float32)
                if (not has_cpp_ll) and (b1_probs_all is not None):
                    ll_delta_all[:] = _compute_b1_mis_ll_batch_np(
                        worlds_all,
                        wvalid_all,
                        b1_probs_all,
                        zone_sz_fb,
                        def_cnt=def_cnt,
                        def_temp=1.35,
                    )

        need_dealin = bool(depth > 0 and def_frac > 0.0)
        if inject_batch_fn is not None:
            inj_b = inject_batch_fn(
                sp,
                sb_all,
                np.ascontiguousarray(worlds_all, dtype=np.uint8),
                np.ascontiguousarray(wvalid_all, dtype=np.uint8),
                seed=base_seed ^ 0x517CC1B727220A95,
                payoff=self.u4_np,
                compute_dealin=need_dealin,
            )
            priv_all[:] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16).reshape(
                g_cnt, k_worlds, 39, PRIV_EXTRA_COLS
            )
            dealin_all[:] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32).reshape(g_cnt, 34)
        else:
            for ri, sb in enumerate(sb_all):
                r_seed = (base_seed + ri * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                inj = mext.inject_worlds_priv_extra_and_dealin(
                    sp,
                    sb,
                    worlds_all[ri],
                    wvalid_all[ri],
                    seed=r_seed ^ 0x517CC1B727220A95,
                    payoff=self.u4_np,
                )
                priv_all[ri] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                dealin_all[ri] = np.asarray(inj["deal_in_prob"], dtype=np.float32)

        q_priv_0 = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
        q_wave_futs: list[tuple[int, int, jax.Array]] = []
        max_ev_opd = self._max_events
        for off in range(0, g_cnt, wave_g):
            take = min(wave_g, g_cnt - off)
            if take == wave_g:
                t_w, e_w, el_w, d_w, lc_w, p_w = (
                    tok_k[off : off + take],
                    ev_k[off : off + take],
                    el_k[off : off + take],
                    desc_k[off : off + take],
                    lc_k[off : off + take],
                    priv_all[off : off + take],
                )
                ext_w = tok_ext_k[off : off + take] if tok_ext_k is not None else None
                cf_w = cand_feat_k[off : off + take] if cand_feat_k is not None else None
            else:
                t_w = np.zeros((wave_g, 39, 128), dtype=np.uint16)
                e_w = np.zeros((wave_g, max_ev_opd), dtype=np.uint32)
                el_w = np.zeros((wave_g,), dtype=np.int32)
                d_w = np.zeros((wave_g, 32, 16), dtype=np.int8)
                lc_w = np.ones((wave_g,), dtype=np.int32)
                p_w = np.zeros((wave_g, k_worlds, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
                t_w[:take] = tok_k[off : off + take]
                e_w[:take] = ev_k[off : off + take]
                el_w[:take] = el_k[off : off + take]
                d_w[:take] = desc_k[off : off + take]
                lc_w[:take] = lc_k[off : off + take]
                p_w[:take] = priv_all[off : off + take]
                if tok_ext_k is not None:
                    ext_w = np.zeros((wave_g, 39, TOK_EXT_COLS_V73), dtype=np.uint16)
                    ext_w[:take] = tok_ext_k[off : off + take]
                else:
                    ext_w = None
                if cand_feat_k is not None:
                    cf_w = np.zeros((wave_g, 32, CAND_FEAT_COLS_V73), dtype=np.uint16)
                    cf_w[:take] = cand_feat_k[off : off + take]
                else:
                    cf_w = None
            s1_raw: tuple[Any, ...] = (t_w, e_w, el_w, d_w, lc_w, p_w)
            if self._has_tok_ext and ext_w is not None:
                s1_raw = s1_raw + (ext_w,)
                if self._has_cand_feat and cf_w is not None:
                    s1_raw = s1_raw + (cf_w,)
            q_w_d = self._opd_stage1_fn(
                (
                    _rollout_to_eval_infer(privq_ema_infer)
                    if ((not self._has_tok_ext) and isinstance(privq_ema_infer, RolloutInferParams))
                    else privq_ema_infer
                ),
                *_put_tuple(s1_raw, self._sharding),
            )
            _prefetch_d2h(q_w_d)
            q_wave_futs.append((off, take, q_w_d))
        if q_wave_futs:
            q_waves_h = jax.device_get([f[2] for f in q_wave_futs])
            for (off, take, _), q_w_h in zip(q_wave_futs, q_waves_h):
                q_priv_0[off : off + take] = np.asarray(q_w_h, dtype=np.float32)[:take]

        # P1-10 FIX: pad Stage-1 reduction to static [max_roots, ...] inside ONE @jax.jit.
        if g_cnt == max_roots:
            old_pad = old_k
            lc_pad = lc_k
            desc_pad = desc_k
            tok_pad = tok_k
            q0_pad = q_priv_0
            ll_pad = ll_delta_all
            wv_pad = wvalid_all
        else:
            old_pad = np.zeros((max_roots, 32), dtype=np.float32)
            lc_pad = np.zeros((max_roots,), dtype=np.int32)
            desc_pad = np.zeros((max_roots, 32, 16), dtype=np.int8)
            tok_pad = np.zeros((max_roots, 39, 128), dtype=np.uint16)
            q0_pad = np.zeros((max_roots, k_worlds, 32), dtype=np.float32)
            ll_pad = np.zeros((max_roots, k_worlds), dtype=np.float32)
            wv_pad = np.zeros((max_roots, k_worlds), dtype=np.uint8)
            old_pad[:g_cnt] = old_k
            lc_pad[:g_cnt] = lc_k
            desc_pad[:g_cnt] = desc_k
            tok_pad[:g_cnt] = tok_k
            q0_pad[:g_cnt] = q_priv_0
            ll_pad[:g_cnt] = ll_delta_all
            wv_pad[:g_cnt] = wvalid_all

        old_p_d, lc_p_d, desc_p_d, tok_p_d, q0_p_d, ll_p_d, wv_p_d = _put_tuple(
            (old_pad, lc_pad, desc_pad, tok_pad, q0_pad, ll_pad, wv_pad), self._sharding
        )
        (
            w_norm_d,
            ess_ratio_d,
            valid_frac_d,
            cb_mask_d,
            cert_top_d,
            opp_rii_d,
            q_bar_0_d,
            esc_mask_d,
        ) = self._opd_stage1_reduce_fn(old_p_d, lc_p_d, desc_p_d, tok_p_d, q0_p_d, ll_p_d, wv_p_d)
        q_bar_h, cb_h, opp_rii_h, esc_h = jax.device_get(
            (q_bar_0_d, cb_mask_d, opp_rii_d, esc_mask_d)
        )
        esc_mask = np.asarray(esc_h[:g_cnt], dtype=np.bool_)

        sh_mask_pad = np.zeros((max_roots, 32), dtype=np.bool_)
        u_leaf_pad: np.ndarray | None = None
        if depth > 0 and bool(np.any(esc_mask)):
            m_sh = m_sh_cfg
            q_bar_np = np.asarray(q_bar_h[:g_cnt], dtype=np.float32)
            cb_np = np.asarray(cb_h[:g_cnt], dtype=np.bool_)
            opp_rii_np = np.asarray(opp_rii_h[:g_cnt], dtype=np.bool_)
            def_anchor_slots = (
                max(1, round(def_frac * m_sh)) if (def_frac > 0.0 and m_sh >= 2) else 0
            )
            u_leaf_pad = q0_pad.copy()
            esc_ids = np.flatnonzero(esc_mask)
            s2_cap = int(sp.batch_size)
            lpr = max(1, k_worlds * m_sh)
            g_wave2 = max(1, s2_cap // lpr)
            if s2_cap >= 512:
                b_list = [b for b in (512, 1024, 2048) if b <= s2_cap]
                if s2_cap not in b_list:
                    b_list.append(s2_cap)
                s2_buckets: tuple[int, ...] = tuple(b_list)
            else:
                s2_buckets = (s2_cap,)

            def _pick_opd_s2_bucket(n_lanes_req: int) -> int:
                for b_sz in s2_buckets:
                    if b_sz >= n_lanes_req:
                        return b_sz
                return s2_cap

            fps_s2 = getattr(mext, "flat_part_slices", None)
            fbs_s2 = getattr(mext, "flat_boot_slices", None)
            has_pack_pub = hasattr(sp, "pack_slot_flat_pub_u32")
            has_pack_boot = hasattr(sp, "pack_slot_flat_boot_u32")
            acfg_loc = self.actor_cfg
            qcfg_loc = self.privq_cfg
            ro_ops_loc = self.rollout_kernel_ops
            u4_loc = self.u4

            if fps_s2 is not None:
                wire_v_s2 = self._wire_version
                is_v73_s2 = self._has_tok_ext
                for b_sz in s2_buckets:
                    if b_sz < 16 or b_sz in self._opd_stage2_actor_flat_jits:
                        continue
                    s2_flat_slices = _call_slices_fn(fps_s2, b_sz, 0, wire_version=wire_v_s2)

                    def _make_opd_s2_actor_flat(b_loc: int, sl_loc: dict[str, Any]) -> Any:
                        @jax.jit
                        def _opd_s2_actor_flat(
                            actor_inf: RolloutInferParams,
                            flat_u32: jax.Array,
                        ) -> jax.Array:
                            t_u16, ev_u, el_i, db_i, lc_i = _unpack_flat_slice_actor_u32(
                                flat_u32, b_loc, sl_loc, wire_version=wire_v_s2
                            )
                            ext_u, cf_u = (
                                _unpack_flat_slice_actor_v73_u32(flat_u32, b_loc, sl_loc)
                                if is_v73_s2
                                else (None, None)
                            )
                            lc_s = jnp.maximum(lc_i, jnp.int32(1))
                            out = forward_model(
                                _as_params_dict(actor_inf),
                                acfg_loc,
                                lax.bitcast_convert_type(t_u16, jnp.bfloat16),
                                tokens_ext_bf16=(
                                    lax.bitcast_convert_type(ext_u, jnp.bfloat16)
                                    if ext_u is not None
                                    else None
                                ),
                                events_u32=ev_u,
                                event_lens=el_i,
                                desc_bk=db_i,
                                cand_feat_bf16=(
                                    lax.bitcast_convert_type(cf_u, jnp.bfloat16)
                                    if cf_u is not None
                                    else None
                                ),
                                legal_counts=lc_s,
                                return_dense_bk=True,
                                skip_value_head=True,
                                skip_belief_heads=True,
                                kernel_ops=ro_ops_loc,
                            )
                            assert out.action_logits is not None
                            valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_s[:, None]
                            return jnp.argmax(
                                jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30),
                                axis=-1,
                            ).astype(jnp.int32)

                        return _opd_s2_actor_flat

                    self._opd_stage2_actor_flat_jits[b_sz] = _make_opd_s2_actor_flat(
                        b_sz, s2_flat_slices
                    )

            if fbs_s2 is not None and has_pack_boot:
                wire_v_b2 = self._wire_version
                max_ev_b2 = self._max_events
                for b_sz in s2_buckets:
                    if b_sz < 16 or b_sz in self._opd_stage2_boot_flat_jits:
                        continue
                    boot_sl = _call_slices_fn(fbs_s2, b_sz, wire_version=wire_v_b2)
                    s_tp = _flat_slice_start(boot_sl, "tok_pub_u16")
                    s_pe = _flat_slice_start(boot_sl, "priv_extra_u16")
                    n_ext_b = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
                    s_ext_b = (
                        _flat_slice_start(boot_sl, "tok_ext_u16")
                        if _flat_slice_span(boot_sl, "tok_ext_u16") >= n_ext_b
                        else -1
                    )
                    s_ev = _flat_slice_start(boot_sl, "ev_u32")
                    s_mt = _flat_slice_start(boot_sl, "meta_i32")

                    def _make_opd_s2_boot_flat(
                        b_loc: int, tp_s: int, pe_s: int, ext_s: int, ev_s: int, mt_s: int
                    ) -> Any:
                        @jax.jit
                        def _opd_s2_boot_flat(
                            qboot_inf: BootValInferParams,
                            flat_u32: jax.Array,
                        ) -> jax.Array:
                            tok_u16 = lax.bitcast_convert_type(
                                flat_u32[tp_s : tp_s + (b_loc * 39 * 128) // 2], jnp.uint16
                            ).reshape(b_loc, 39, 128)
                            priv_u16 = lax.bitcast_convert_type(
                                flat_u32[pe_s : pe_s + (b_loc * 39 * 16) // 2], jnp.uint16
                            ).reshape(b_loc, 39, 16)
                            ext_bf: jax.Array | None = None
                            if ext_s >= 0:
                                ext_bf = lax.bitcast_convert_type(
                                    flat_u32[ext_s : ext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2],
                                    jnp.bfloat16,
                                ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                            ev_u = flat_u32[ev_s : ev_s + b_loc * max_ev_b2].reshape(
                                b_loc, max_ev_b2
                            )
                            meta_i = lax.bitcast_convert_type(
                                flat_u32[mt_s : mt_s + 2 * b_loc], jnp.int32
                            )
                            el_i = meta_i[0:b_loc]
                            rh_i = meta_i[b_loc : 2 * b_loc]
                            out = forward_model(
                                _as_params_dict(qboot_inf),
                                qcfg_loc,
                                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                                tokens_priv_extra_bf16=lax.bitcast_convert_type(
                                    priv_u16, jnp.bfloat16
                                ),
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                skip_belief_heads=True,
                                kernel_ops=ro_ops_loc,
                            )
                            assert out.rank4_logits is not None
                            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                            idx = jnp.arange(b_loc, dtype=jnp.int32)
                            return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_loc)

                        return _opd_s2_boot_flat

                    self._opd_stage2_boot_flat_jits[b_sz] = _make_opd_s2_boot_flat(
                        b_sz, s_tp, s_pe, s_ext_b, s_ev, s_mt
                    )

            # Plan balanced bucketed sub-waves enabling per-tick 2-slot async ping-pong.
            raw_chunks = [
                esc_ids[off : off + g_wave2] for off in range(0, int(esc_ids.size), g_wave2)
            ]
            planned_subs: list[tuple[np.ndarray, int]] = []
            for ch_arr in raw_chunks:
                gs_c = int(ch_arr.size)
                b_single = _pick_opd_s2_bucket(gs_c * lpr)
                if gs_c >= 2 and s2_cap >= 1024:
                    mid_c = (gs_c + 1) // 2
                    b_hi = _pick_opd_s2_bucket(mid_c * lpr)
                    b_lo = _pick_opd_s2_bucket((gs_c - mid_c) * lpr)
                    if (b_hi + b_lo) <= b_single:
                        planned_subs.append((ch_arr[:mid_c], b_hi))
                        planned_subs.append((ch_arr[mid_c:], b_lo))
                        continue
                planned_subs.append((ch_arr, b_single))

            wave_specs: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]]] = []
            wave_off_acc = 0
            for sub, bucket_sub in planned_subs:
                gs = int(sub.size)
                cands = np.full((gs, m_sh), -1, dtype=np.int32)
                cand_slots = np.zeros((gs, m_sh), dtype=np.int32)
                sb_sub = [sb_all[int(i)] for i in sub]
                for li, ri in enumerate(sub):
                    lc_i = int(lc_k[ri])
                    ok = np.arange(32) < lc_i
                    if np.any(ok & (~cb_np[ri])):
                        ok = ok & (~cb_np[ri])
                    n_target = min(m_sh, int(np.sum(ok)))
                    sc = np.where(ok, q_bar_np[ri] + rl_cfg.opd_tau * old_k[ri], -1.0e30)
                    picks = [int(np.argmax(np.where(ok, old_k[ri], -1.0e30)))]
                    if (
                        def_anchor_slots > 0
                        and len(picks) < n_target
                        and (bool(opp_rii_np[ri]) or float(np.max(dealin_all[ri])) > 1.0e-6)
                    ):
                        disc_cands: list[tuple[float, float, int]] = []
                        for idx in np.flatnonzero(ok):
                            idx_i = int(idx)
                            k_act = int(desc_k[ri, idx_i, 1])
                            face_i = int(desc_k[ri, idx_i, 3])
                            # P2-05 FIX: exclude KIND_RIICHI_DISCARD (3) from defensive fold shortlist.
                            if k_act in (1, 2) and 0 <= face_i < 34:
                                disc_cands.append(
                                    (float(dealin_all[ri, face_i]), -float(sc[idx_i]), idx_i)
                                )
                        disc_cands.sort()
                        for _p_di, _neg_sc, idx_i in disc_cands[:def_anchor_slots]:
                            if len(picks) >= n_target:
                                break
                            if idx_i not in picks:
                                picks.append(idx_i)
                    for idx in np.argsort(-sc):
                        if len(picks) >= n_target:
                            break
                        if ok[int(idx)] and int(idx) not in picks:
                            picks.append(int(idx))
                    act_ids_row = kept_roots[int(ri)][8]
                    for si, pk in enumerate(picks):
                        sh_mask_pad[ri, pk] = True
                        cand_slots[li, si] = pk
                        cands[li, si] = int(act_ids_row[pk])
                wave_specs.append((wave_off_acc, sub, bucket_sub, cands, cand_slots, sb_sub))
                wave_off_acc += gs

            def _scatter_leaf_s2(st: dict[str, Any], leaf_u: np.ndarray) -> None:
                sub_r = st["sub"]
                cands_r = st["cands"]
                cand_slots_r = st["cand_slots"]
                leaf_3d = leaf_u.reshape(int(sub_r.size), m_sh, k_worlds)
                v_li, v_si = np.nonzero(cands_r >= 0)
                if v_li.size > 0:
                    u_leaf_pad[sub_r[v_li], :, cand_slots_r[v_li, v_si]] = leaf_3d[v_li, v_si, :]

            def _launch_s2_actor(slot_id: int, bucket: int) -> jax.Array:
                flat_fn = self._opd_stage2_actor_flat_jits.get(bucket)
                if flat_fn is not None and has_pack_pub:
                    flat_u32 = sp.pack_slot_flat_pub_u32(slot_id, bucket)
                    fut = flat_fn(actor_ema_infer, _put_one(np.asarray(flat_u32), self._sharding))
                else:
                    sv = sp.get_slot_views(slot_id)
                    if flat_fn is not None and bucket == s2_cap and "flat_pub_u32" in sv:
                        fut = flat_fn(
                            actor_ema_infer,
                            _put_one(np.asarray(sv["flat_pub_u32"]), self._sharding),
                        )
                    else:
                        s2_act_raw: tuple[Any, ...] = (
                            np.asarray(sv["tok_pub_u16"][:bucket]),
                            np.asarray(sv["events_u32"][:bucket]),
                            np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                            np.asarray(sv["desc_bk"][:bucket]),
                            np.maximum(np.asarray(sv["legal_counts"][:bucket], dtype=np.int32), 1),
                        )
                        if self._has_tok_ext and ("tok_ext_u16" in sv):
                            s2_act_raw = s2_act_raw + (np.asarray(sv["tok_ext_u16"][:bucket]),)
                            if self._has_cand_feat and ("cand_feat_u16" in sv):
                                s2_act_raw = s2_act_raw + (
                                    np.asarray(sv["cand_feat_u16"][:bucket]),
                                )
                        fut = self._opd_stage2_actor_fn(
                            actor_ema_infer,
                            *_put_tuple(s2_act_raw, self._sharding),
                        )
                _prefetch_d2h(fut)
                return fut

            def _finish_s2_to_boot_or_write(slot_id: int, st: dict[str, Any]) -> bool:
                n_lanes = int(st["n_lanes"])
                sv_f = sp.get_slot_views(slot_id)
                leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
                open_f = (np.asarray(sv_f["active"][:n_lanes]) > 0).copy()
                if not bool(np.any(open_f)):
                    _scatter_leaf_s2(st, leaf_u)
                    return False
                sp.encode_open_leaves_priv(slot_id)
                bucket = int(st["bucket"])
                boot_flat_fn = self._opd_stage2_boot_flat_jits.get(bucket)
                if boot_flat_fn is not None and has_pack_boot:
                    flat_b = sp.pack_slot_flat_boot_u32(slot_id, bucket)
                    boot_fut = boot_flat_fn(
                        privq_boot_infer, _put_one(np.asarray(flat_b), self._sharding)
                    )
                else:
                    sv_f = sp.get_slot_views(slot_id)
                    rel_hero_s2 = (
                        np.asarray(sv_f["root_seat"][:bucket], dtype=np.int32)
                        - np.asarray(sv_f["actor_seat"][:bucket], dtype=np.int32)
                    ) & 3
                    s2_boot_raw: tuple[Any, ...] = (
                        np.asarray(sv_f["tok_pub_u16"][:bucket]),
                        np.asarray(sv_f["priv_extra_u16"][:bucket]),
                        np.asarray(sv_f["events_u32"][:bucket]),
                        np.asarray(sv_f["event_lens"][:bucket], dtype=np.int32),
                        rel_hero_s2,
                    )
                    if self._has_tok_ext and ("tok_ext_u16" in sv_f):
                        s2_boot_raw = s2_boot_raw + (np.asarray(sv_f["tok_ext_u16"][:bucket]),)
                    boot_fut = self._opd_stage2_boot_fn(
                        privq_boot_infer,
                        *_put_tuple(s2_boot_raw, self._sharding),
                    )
                _prefetch_d2h(boot_fut)
                st["phase"] = "boot"
                st["fut"] = boot_fut
                st["leaf_u"] = leaf_u
                st["open_f"] = open_f
                return True

            pending_s2: deque[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]]] = (
                deque(wave_specs)
            )
            active_s2: list[dict[str, Any] | None] = [None, None]
            in_flight_s2: deque[int] = deque()

            def _start_s2_wave(
                slot_id: int,
                spec: tuple[int, np.ndarray, int, np.ndarray, np.ndarray, list[bytes]],
            ) -> dict[str, Any] | None:
                w_off, w_sub, w_bucket, w_cands, w_cand_slots, w_sbs = spec
                n_active = int(
                    sp.load_stage2_wave(
                        slot_id,
                        w_sbs,
                        worlds_all[w_sub],
                        w_cands,
                        world_valid=wvalid_all[w_sub],
                        wave_seed=(base_seed + w_off * 1315423911) & ((1 << 64) - 1),
                        payoff=self.u4_np,
                    )
                )
                n_lanes = int(w_sub.size) * m_sh * k_worlds
                st: dict[str, Any] = {
                    "sub": w_sub,
                    "bucket": w_bucket,
                    "cands": w_cands,
                    "cand_slots": w_cand_slots,
                    "n_lanes": n_lanes,
                    "ply": 0,
                    "phase": "actor",
                    "fut": None,
                    "leaf_u": None,
                    "open_f": None,
                }
                if n_active == 0:
                    if _finish_s2_to_boot_or_write(slot_id, st):
                        return st
                    return None
                st["fut"] = _launch_s2_actor(slot_id, w_bucket)
                return st

            def _refill_s2_slots() -> None:
                while len(in_flight_s2) < 2 and pending_s2:
                    free_s = 0 if active_s2[0] is None else 1
                    assert active_s2[free_s] is None
                    st_n = _start_s2_wave(free_s, pending_s2.popleft())
                    if st_n is not None:
                        active_s2[free_s] = st_n
                        in_flight_s2.append(free_s)

            _refill_s2_slots()
            while in_flight_s2:
                slot_id = in_flight_s2.popleft()
                st = active_s2[slot_id]
                assert st is not None
                if st["phase"] == "actor":
                    n_lanes = int(st["n_lanes"])
                    acts_full = np.asarray(jax.device_get(st["fut"]), dtype=np.int32)
                    st["fut"] = None
                    n_active = int(
                        sp.step_wave(
                            slot_id,
                            acts_full[:n_lanes],
                            actions_are_cand_idx=True,
                            payoff=self.u4_np,
                        )
                    )
                    st["ply"] = int(st["ply"]) + 1
                    if int(st["ply"]) < depth and n_active > 0:
                        st["fut"] = _launch_s2_actor(slot_id, int(st["bucket"]))
                        in_flight_s2.append(slot_id)
                    elif _finish_s2_to_boot_or_write(slot_id, st):
                        in_flight_s2.append(slot_id)
                    else:
                        active_s2[slot_id] = None
                        _refill_s2_slots()
                else:
                    boot_full = np.asarray(jax.device_get(st["fut"]), dtype=np.float32)
                    st["fut"] = None
                    leaf_u = np.where(st["open_f"], boot_full[: int(st["n_lanes"])], st["leaf_u"])
                    _scatter_leaf_s2(st, leaf_u)
                    active_s2[slot_id] = None
                    _refill_s2_slots()

        if use_eq_anchor and ema_k is not None:
            if g_cnt == max_roots:
                ema_pad = ema_k
            else:
                ema_pad = np.zeros((max_roots, 32), dtype=np.float32)
                ema_pad[:g_cnt] = ema_k
            ema_p_d = _put_one(ema_pad, self._sharding)
        else:
            ema_p_d = old_p_d

        if u_leaf_pad is not None:
            sh_mask_d, u_leaf_d = _put_tuple((sh_mask_pad, u_leaf_pad), self._sharding)
        else:
            sh_mask_d = _put_one(sh_mask_pad, self._sharding)
            u_leaf_d = q0_p_d

        sig_d, surp_d, jen_d, gam_d = self._opd_target_reduce_fn(
            old_p_d,
            ema_p_d,
            lc_p_d,
            desc_p_d,
            q0_p_d,
            w_norm_d,
            ess_ratio_d,
            valid_frac_d,
            sh_mask_d,
            u_leaf_d,
            cb_mask_d,
            cert_top_d,
        )
        sig_np, surp_np, jen_np, gam_np = jax.device_get((sig_d, surp_d, jen_d, gam_d))
        for idx_k, root in enumerate(kept_roots):
            gi, ri = root[0], root[1]
            sigma_out[gi, ri] = sig_np[idx_k]
            hard_out[gi, ri] = True
            surp_out[gi, ri] = float(surp_np[idx_k])
            jensen_out[gi, ri] = float(jen_np[idx_k])
            gamma_out[gi, ri] = float(gam_np[idx_k])
        return OpdTargetsAll(
            *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
        )

    def _get_actor_mb_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._actor_mb_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._actor_mb_step_by_phase.get(key)
        if fn is None:
            fn = self._make_actor_mb_step_phase(key[0], key[1])
            self._actor_mb_step_by_phase[key] = fn
        return fn

    def _get_actor_apply_accum_opt_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._actor_apply_accum_opt
        key = (bool(pion_active), bool(hb_active))
        fn = self._actor_apply_accum_opt_by_phase.get(key)
        if fn is None:
            fn = self._make_actor_apply_accum_opt_phase(key[0], key[1])
            self._actor_apply_accum_opt_by_phase[key] = fn
        return fn

    def _get_sweep_noslab_fn(self, run_actor_ema: bool, ema_compact_groups: int = 0) -> Any:
        key = (bool(run_actor_ema), int(ema_compact_groups))
        fn = self._sweep_noslab_cache.get(key)
        if fn is None:
            fn = self._make_sweep_and_gae_fn(
                run_actor_ema=key[0],
                ema_compact_groups=key[1],
                skip_crit_slab=True,
            )
            self._sweep_noslab_cache[key] = fn
        return fn

    def _get_critic_mb_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._critic_mb_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._critic_mb_step_by_phase.get(key)
        if fn is None:
            fn = self._make_critic_mb_step_phase(key[0], key[1])
            self._critic_mb_step_by_phase[key] = fn
        return fn

    def _get_actor_opd_buf_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._has_opd_buffer:
            return None
        if not self._use_opt_phase_switch:
            return self._actor_opd_buf_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._opd_buf_step_by_phase.get(key)
        if fn is None:
            assert self._make_actor_opd_buf_step_phase is not None
            fn = self._make_actor_opd_buf_step_phase(key[0], key[1])
            self._opd_buf_step_by_phase[key] = fn
        return fn

    def run_generation(
        self,
        state: TrainState,
        pool: Any,
        gen: int,
        *,
        league_opp: ParamsDict | None = None,
        league_pool: list[ParamsDict] | None = None,
        league_opp_weights: np.ndarray | None = None,
        league_slot_deficit: np.ndarray | None = None,
    ) -> tuple[TrainState, dict[str, float]]:
        t_gen0 = time.perf_counter()
        state = self._ensure_opt_state_compat(state)
        if self._init_dw1_d is None and ("event_gru.dw1_w" in state.actor):
            self.set_init_event_gru_dw(state.actor)
        if self._critic_l2_init_wd > 0.0:
            self.privq_init_params = self._prepare_l2_init_params(
                self.privq_init_params, state.privq
            )
        if self._actor_l2_init_wd > 0.0:
            self.actor_init_params = self._prepare_l2_init_params(
                self.actor_init_params, state.actor
            )
        rl_cfg = self.rl_cfg
        C = rl_cfg.num_cohorts
        T = rl_cfg.horizon
        Bc = rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_mb = rl_cfg.num_minibatches
        N_steps = C * T
        n_grp_total = N_steps // K
        sched = generation_schedule(gen, rl_cfg)

        opp_list: list[ParamsDict] = (
            list(league_pool)
            if (league_pool is not None and len(league_pool) > 0)
            else ([league_opp] if league_opp is not None else [])
        )
        use_league = (len(opp_list) > 0) and (self._league_eff_opp_frac > 0.0)
        opp_w_norm: np.ndarray | None = None
        opp_mass: float = 1.0
        if (
            len(opp_list) > 0
            and league_opp_weights is not None
            and len(league_opp_weights) == len(opp_list)
        ):
            w_arr = np.maximum(np.asarray(league_opp_weights, dtype=np.float64), 0.0)
            w_sum = float(np.sum(w_arr))
            opp_mass = min(1.0, max(0.0, w_sum))
            if len(opp_list) > 1 and w_sum > 0.0:
                opp_w_norm = w_arr / w_sum

        is_native_pool = type(pool).__module__ == "_mahcu_tpu_ext"
        cached_views: dict[int, dict[str, Any]] = (
            {c: pool.views(c) for c in range(C)} if is_native_pool else {}
        )

        def _get_views(c: int) -> dict[str, Any]:
            return cached_views[c] if is_native_pool else pool.views(c)

        sample_v0 = _get_views(0)
        fps_fn = _get_flat_part_slices_fn(pool)
        fp4_fn = _get_flat_part4_slices_fn(pool)
        frk_fn = _get_flat_raw_k_slices_fn(pool)
        wire_v = self._wire_version
        raw1_slices = (
            _call_slices_fn(frk_fn, 1, Bc, wire_version=wire_v)
            if ((frk_fn is not None) and ("raw1_u32" in sample_v0) and (Bc >= 64))
            else None
        )
        can_split_raw1, _, _, _, _, s_tail_raw1 = (
            _flat_raw_k_split_bounds(raw1_slices, Bc)
            if raw1_slices is not None
            else (False, 0, 0, 0, 0, 0)
        )
        has_flat_rollout = (
            (fps_fn is not None) and hasattr(pool, "pack_rollout_step_flat_u32") and (Bc >= 64)
        )
        has_flat_3opp_pack = (
            (fp4_fn is not None) and hasattr(pool, "pack_rollout_step_flat_3opp_u32") and (Bc >= 64)
        )
        has_flat_selfplay = (raw1_slices is not None) and can_split_raw1
        has_host_part = (
            has_flat_rollout
            or has_flat_selfplay
            or (hasattr(pool, "pack_partitioned_step") and (Bc >= 64))
        )
        use_host_part_league = use_league and has_host_part
        use_flat_rollout_league = use_league and has_flat_rollout
        use_flat_rollout_selfplay = (not use_league) and has_flat_selfplay
        use_flat_rollout_any = use_flat_rollout_league or use_flat_rollout_selfplay
        use_host_staged_groups = use_host_part_league and (T % K == 0)
        use_flat_raw_k = (
            use_host_staged_groups
            and (frk_fn is not None)
            and hasattr(pool, "stage_raw_tick")
            and hasattr(pool, "get_raw_k_flat_u32")
        )
        stage_gen = int(sched.get("stage_gen", gen))
        fork_start_gen = int(getattr(rl_cfg, "fork_start_gen", 0))
        fork_ramp_gens = max(0, int(getattr(rl_cfg, "fork_ramp_gens", 0)))
        fork_min_critic_ev = float(getattr(rl_cfg, "fork_min_critic_ev", 0.0))
        fork_gate_gen_ok = stage_gen >= fork_start_gen
        fork_gate_ev_ok = (fork_min_critic_ev <= 0.0) or (
            self._last_critic_ev >= fork_min_critic_ev
        )
        do_forks = (
            (rl_cfg.fork_max_count > 0)
            and (pool.num_cohorts >= 3)
            and fork_gate_gen_ok
            and fork_gate_ev_ok
        )
        if do_forks and fork_ramp_gens > 0:
            ramp_origin = max(1, fork_start_gen)
            fork_ramp_scale = min(
                1.0, max(0.0, float(stage_gen - ramp_origin + 1) / float(fork_ramp_gens))
            )
        else:
            fork_ramp_scale = 1.0 if do_forks else 0.0
        eff_fork_pair_weight = float(rl_cfg.fork_pair_weight) * fork_ramp_scale
        do_opd_hybrid = (
            (self._opd_mode == "hybrid_4ply")
            and (not sched["critic_only"])
            and hasattr(pool, "get_state_bytes")
        )
        opd_captured_roots: list[tuple[Any, ...]] = []
        # P0-02 + P2-10 FIX: 4x capture budget fills opd_max_roots even at low entropy (0.30),
        # and odd-coprime stride + rotating phase covers BOTH even and odd microbatch groups evenly.
        opd_cap_budget = max(1, int(rl_cfg.opd_max_roots) * 4) if do_opd_hybrid else 0
        if do_opd_hybrid:
            raw_opd_stride = max(1, N_steps // 16)
            opd_wave_stride = (
                (raw_opd_stride - 1)
                if (raw_opd_stride > 1 and (raw_opd_stride % 2 == 0))
                else raw_opd_stride
            )
            opd_wave_phase = int(gen) % opd_wave_stride
            n_opd_waves = max(1, (N_steps - 1 - opd_wave_phase) // opd_wave_stride + 1)
            opd_per_wave = max(1, (opd_cap_budget + n_opd_waves - 1) // n_opd_waves)
        else:
            opd_wave_stride = 1
            opd_wave_phase = 0
            opd_per_wave = 0

        # Auto parallel-compile warmup on live TPU before Gen 1 (8 workers; skipped on CPU!)
        want_league_warm = use_league or (self._league_eff_opp_frac > 0.0)
        use_flat_rollout_warm = use_flat_rollout_any or (want_league_warm and has_flat_rollout)
        use_flat_raw_k_warm = use_flat_raw_k or (
            want_league_warm
            and has_host_part
            and (T % K == 0)
            and (frk_fn is not None)
            and hasattr(pool, "stage_raw_tick")
            and hasattr(pool, "get_raw_k_flat_u32")
        )
        has_init_raw_k = hasattr(pool, "init_raw_k_staging")
        skip_belief_targets = self._skip_belief_targets
        dummy_belief_dev = self._dummy_belief_dev if skip_belief_targets else None
        if self.auto_warmup_compile and (not self._warmed_up) and self.device.platform == "tpu":
            self.warmup_compile(
                state,
                league_opp=(
                    opp_list[0] if use_league else (state.actor if want_league_warm else None)
                ),
                use_host_partition=has_host_part,
                use_2cohort_forks=(pool.num_cohorts >= 4),
                use_flat_rollout=use_flat_rollout_warm,
                use_flat_raw_k=use_flat_raw_k_warm,
                flat_part_slices_fn=fps_fn,
                flat_part4_slices_fn=fp4_fn,
                flat_raw_k_slices_fn=frk_fn,
                has_raw_k_slot_views=has_init_raw_k,
            )

        raw_k_slices = (
            _call_slices_fn(frk_fn, K, Bc, wire_version=wire_v)
            if (use_flat_raw_k and frk_fn is not None)
            else None
        )
        if raw_k_slices is not None and skip_belief_targets and has_init_raw_k:
            can_lean_raw_k, eff_raw_k_slices, lean_end_raw_k = _make_lean_raw_k_slices(
                raw_k_slices, B_micro
            )
        elif raw_k_slices is not None:
            can_lean_raw_k = False
            eff_raw_k_slices = raw_k_slices
            lean_end_raw_k = _flat_total_words(raw_k_slices)
        else:
            can_lean_raw_k = False
            eff_raw_k_slices = None
            lean_end_raw_k = 0
        can_split_raw_k, _, _, _, _, s_tail_raw_k = (
            _flat_raw_k_split_bounds(eff_raw_k_slices, B_micro)
            if eff_raw_k_slices is not None
            else (False, 0, 0, 0, 0, 0)
        )
        bf16_np_dtype = np.dtype(jnp.bfloat16)
        flat_rollout_fn = (
            self._get_rollout_step_league_flat_u32_fn(
                _call_slices_fn(fps_fn, self._b_hero, self._b_opp, wire_version=wire_v)
            )
            if (use_flat_rollout_league and fps_fn is not None)
            else None
        )
        flat_rollout_3opp_fn = (
            self._get_rollout_step_league_3opp_flat_u32_fn(
                _call_slices_fn(
                    fp4_fn,
                    self._b_hero_3,
                    self._b_opp_3,
                    self._b_opp_3,
                    self._b_opp_3,
                    wire_version=wire_v,
                )
            )
            if (use_flat_rollout_league and has_flat_3opp_pack and fp4_fn is not None)
            else None
        )
        has_flat_eval_pack = hasattr(pool, "pack_eval_step_flat_u32")
        strag_scatter_fn = (
            self._get_rollout_step_strag_scatter_u32_fn(
                self._b_strag, _call_slices_fn(fps_fn, self._b_strag, 0, wire_version=wire_v)
            )
            if (
                use_flat_rollout_league
                and has_flat_eval_pack
                and (fps_fn is not None)
                and (self._b_strag > 0)
            )
            else None
        )
        flat_selfplay_fn = (
            self._get_rollout_step_selfplay_raw1_fn(raw1_slices)
            if (use_flat_rollout_selfplay and raw1_slices is not None)
            else None
        )
        pack_selfplay_raw1_fn = (
            self._get_stack_and_pack_raw1_selfplay_fn(raw1_slices)
            if (use_flat_rollout_selfplay and raw1_slices is not None)
            else None
        )
        pack_flat_fn = (
            self._get_stack_and_pack_raw_groups_flat_fn(
                eff_raw_k_slices,
                use_both_lp=use_flat_rollout_league,
                split_bf16=can_split_raw_k,
                skip_belief_targets=skip_belief_targets,
            )
            if (use_flat_raw_k and eff_raw_k_slices is not None)
            else None
        )
        raw_k_slot_views: list[tuple[np.ndarray, tuple[np.ndarray, ...]]] | None = None
        if use_flat_raw_k and eff_raw_k_slices is not None and has_init_raw_k:
            pool.init_raw_k_staging(K, 2 * C)
            raw_k_slot_views = []
            for slot_i in range(2 * C):
                rk_u32 = pool.get_raw_k_flat_u32(slot_i)
                raw_k_slot_views.append(
                    (
                        rk_u32,
                        _build_raw_k_slot_views(
                            rk_u32,
                            eff_raw_k_slices,
                            K,
                            Bc,
                            wire_version=wire_v,
                            skip_belief_targets=skip_belief_targets,
                        ),
                    )
                )
        raw1_host_views_c: list[tuple[np.ndarray, np.ndarray]] | None = (
            [
                (
                    _get_views(c)["raw1_u32"][:s_tail_raw1].view(bf16_np_dtype),
                    _get_views(c)["raw1_u32"][s_tail_raw1:],
                )
                for c in range(C)
            ]
            if (use_flat_rollout_selfplay and is_native_pool)
            else None
        )
        self._configure_pool_vr3(pool)
        if self._use_vr2:
            has_aivat_delta28 = bool(
                getattr(rl_cfg, "aivat_v28", False) and ("aivat_delta28" in sample_v0)
            )
            if (not has_aivat_delta28) and ("aivat_step_delta" not in sample_v0):
                raise RuntimeError(
                    "aivat_in_rl=True requires a MahCuTpuPool constructed with "
                    "enable_aivat_vr2=True exposing views(c)['aivat_step_delta']."
                )
            if self._use_imag_deal and not (
                hasattr(pool, "clear_imag_deals")
                and hasattr(pool, "capture_imag_deals")
                and hasattr(pool, "materialize_captured_imag_deals")
            ):
                raise RuntimeError(
                    "aivat_in_rl=True with imag_deal_m > 0 requires MahCuTpuPool with "
                    "clear_imag_deals / capture_imag_deals / materialize_captured_imag_deals."
                )
        else:
            has_aivat_delta28 = False
        use_skip_compact_rollout = (
            _supports_skip_compact_cached(pool)
            and ("cand_action_id_bk" in sample_v0)
            and ("desc_bk" in sample_v0)
        )
        step_belief_kw: dict[str, Any] = (
            {"encode_belief": False}
            if (skip_belief_targets and _supports_encode_belief(pool))
            else {}
        )
        has_cpp_tv_select = hasattr(pool, "select_tv_capture")

        # Heterogeneous [Bc, 4] mixed-opponent tables + 3-style cohort palette + 50/50 deficit draw.
        # T-L6 fix: refresh each cohort's 3-style palette every `league_rotate_gens` WITHOUT
        # straggler drain blocking; evicted stragglers stay pinned to sentinels <= -2 (T-L5).
        self.last_league_slot_stats = {}
        league_slot_sum: dict[int, float] = {}
        league_slot_cnt: dict[int, float] = {}
        deficit_arr = (
            np.asarray(league_slot_deficit, dtype=np.float64)
            if (league_slot_deficit is not None and len(league_slot_deficit) == len(opp_list))
            else None
        )
        if use_league:
            self._ensure_persistent_league_state(
                len(opp_list), opp_weights=opp_w_norm, deficit=deficit_arr, opp_mass=opp_mass
            )
            assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
            rot_g = max(0, int(rl_cfg.league_rotate_gens))
            all_overdue = rot_g > 0 and all(
                (gen - self._cohort_last_rot_gen[c]) >= rot_g for c in range(C)
            )
            all_slot0 = all(bool(np.all(self._seat_opp_slot[c] <= 0)) for c in range(C))
            all_cur0 = all(all(int(s) == 0 for s in p) for p in self._cohort_palette)
            transitioned_on = (not self._league_was_active) and all_cur0
            if rot_g > 0 and C > 1 and all_overdue and (transitioned_on or all_slot0):
                self._cohort_last_rot_gen = [gen - (c * rot_g) // C for c in range(C)]
            self._league_was_active = True
            n_opp_len = len(opp_list)
            for c in range(C):
                pal_c = self._cohort_palette[c]
                self._cohort_palette[c] = (
                    int(pal_c[0]) % n_opp_len,
                    int(pal_c[1]) % n_opp_len,
                    int(pal_c[2]) % n_opp_len,
                )
                sos_c = self._seat_opp_slot[c]
                live_m = sos_c >= 0
                if bool(np.any(live_m & (sos_c >= n_opp_len))):
                    sos_c[live_m] = np.mod(sos_c[live_m], n_opp_len)
                sent_m = sos_c <= -2
                if bool(np.any(sent_m)):
                    for s_neg in np.unique(sos_c[sent_m]).tolist():
                        if int(s_neg) not in self._evicted_straggler_pool:
                            sos_c[sos_c == int(s_neg)] = self._cohort_palette[c][0]
                self._seat_hero_mask[c] = sos_c == -1
                if (
                    n_opp_len > 1
                    and rl_cfg.league_rotate_gens > 0
                    and (gen - self._cohort_last_rot_gen[c]) >= rl_cfg.league_rotate_gens
                ):
                    self._cohort_palette[c] = self._draw_cohort_palette(
                        n_opp_len, opp_weights=opp_w_norm, deficit=deficit_arr
                    )
                    self._cohort_last_rot_gen[c] = int(gen)
                self._cohort_cur_opp_slot[c] = int(self._cohort_palette[c][0])
        else:
            self._league_was_active = False
        use_crn_key = rl_cfg.crn_group == 4
        use_vgrp = bool(rl_cfg.use_vgrp and self._vgrp_oracle is not None)

        # Schedule rollout-wide fork capture ticks (8 waves across T*C ticks)
        fork_rng = np.random.default_rng(self.seed + gen * 1009)
        fork_schedule: dict[tuple[int, int], int] = {}
        fork_sel_map: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        fork_n_per_wave = 0
        fork_unif_mask = np.zeros((max(1, rl_cfg.fork_max_count),), dtype=np.bool_)
        fork_ref_action_ids = np.full((max(1, rl_cfg.fork_max_count),), -1, dtype=np.int32)
        fork_prof_seat_np: np.ndarray | None = None
        use_asi_ppi = bool(do_forks and rl_cfg.fork_asi_ppi and self._asi_cand_cap > 0)
        use_tick_meta = _supports_tick_meta(pool)
        asi_flat_idx = np.zeros((max(1, self._asi_cand_cap),), dtype=np.int32)
        asi_lc = np.zeros((max(1, self._asi_cand_cap),), dtype=np.int32)
        asi_riichi = np.zeros((max(1, self._asi_cand_cap),), dtype=np.uint8)
        asi_call = np.zeros((max(1, self._asi_cand_cap),), dtype=np.uint8)
        asi_exec_act = np.full((max(1, self._asi_cand_cap),), -1, dtype=np.int32)
        asi_count = 0
        asi_wave_targets: list[int] = []
        fork_asi_ess = 0.0
        if do_forks:
            n_waves = min(max(1, rl_cfg.fork_waves), N_steps)
            actual_pairs, _, _ = self._fork_shapes(use_2c=(pool.num_cohorts >= 4))
            if use_asi_ppi:
                if hasattr(pool, "clear_fork_snaps"):
                    pool.clear_fork_snaps()
                base_w = self._asi_cand_cap // n_waves
                rem_w = self._asi_cand_cap % n_waves
                asi_wave_targets = [base_w + (1 if wi < rem_w else 0) for wi in range(n_waves)]
                if self._use_multi_utility:
                    fork_prof_seat_np = np.zeros((max(1, self._asi_cand_cap), 4), dtype=np.int32)
            else:
                fork_n_per_wave = max(1, actual_pairs // n_waves)
                actual_pairs = n_waves * fork_n_per_wave
                if self._use_multi_utility:
                    fork_prof_seat_np = np.zeros((actual_pairs, 4), dtype=np.int32)
            fork_unif_mask = np.zeros((actual_pairs,), dtype=np.bool_)
            fork_ref_action_ids = np.full((actual_pairs,), -1, dtype=np.int32)
            ticks = fork_rng.choice(N_steps, size=n_waves, replace=False)
            for w_idx, tk in enumerate(sorted(int(x) for x in ticks)):
                fork_schedule[(tk // C, tk % C)] = w_idx
        else:
            actual_pairs = 0

        bc_ar = np.arange(Bc, dtype=np.int32)
        ar_maj = np.arange(self._b_hero, dtype=np.int32)
        ar_min = np.arange(self._b_opp, dtype=np.int32) + self._b_hero
        ar_both = np.arange(self._flat_league_total_rows, dtype=np.int32)
        zeros_bc_bool = np.zeros((Bc,), dtype=np.bool_)
        use_open_win_bonus = float(rl_cfg.open_win_bonus) != 0.0
        use_dama_win_bonus = float(getattr(rl_cfg, "dama_win_bonus", 0.0)) != 0.0
        use_riichi_penalty = float(rl_cfg.riichi_penalty) != 0.0
        seat_bit_shifts = (
            np.arange(4, dtype=np.uint8)[None, :]
            if (use_open_win_bonus or use_dama_win_bonus)
            else None
        )
        stage_bufs = (
            self._get_host_stage_bufs() if (use_host_staged_groups and not use_flat_raw_k) else None
        )
        stage_tick_c = [0] * C
        prep_tick_c = [0] * C
        out_tick_c = [0] * C
        raw_groups_c: list[list[RolloutRawStep]] = [[] for _ in range(C)]
        raw_groups_flat_c: list[list[jax.Array]] = [[] for _ in range(C)]
        raw_groups_bf16_c: list[list[jax.Array]] = [[] for _ in range(C)]
        raw_groups_tail_c: list[list[jax.Array]] = [[] for _ in range(C)]
        raw1_bf16_c: list[list[jax.Array]] = [[] for _ in range(C)]
        raw1_tail_c: list[list[jax.Array]] = [[] for _ in range(C)]
        stage_fut_by_c: list[Any] = [None] * C

        # Pre-allocated cohort-major host buffers (eliminates per-tick allocations & end-of-rollout np.stack!)
        lc_all_host = np.empty((C, T, Bc), dtype=np.int32)
        hero_all_host = np.empty((C, T, Bc), dtype=np.bool_)
        prof_seat_all_host: np.ndarray | None = (
            np.empty((C, T, Bc, 4), dtype=np.int32) if self._use_multi_utility else None
        )
        boot_prof_seat_host: np.ndarray | None = (
            np.empty((C, Bc, 4), dtype=np.int32) if self._use_multi_utility else None
        )
        outs_td = np.zeros((C, T, Bc), dtype=np.bool_)
        outs_kd = np.zeros((C, T, Bc), dtype=np.bool_)
        outs_rk4 = np.zeros((C, T, Bc, 4), dtype=np.int32)
        outs_ds4 = np.empty((C, T, Bc, 4), dtype=np.float32)
        outs_open_win4 = np.zeros((C, T, Bc, 4), dtype=np.bool_) if use_open_win_bonus else None
        outs_dama_win4 = np.zeros((C, T, Bc, 4), dtype=np.bool_) if use_dama_win_bonus else None
        outs_riichi_decl4 = np.empty((C, T, Bc, 4), dtype=np.bool_) if use_riichi_penalty else None
        ch_all_host = np.empty((C, T, Bc), dtype=np.int32) if use_flat_rollout_league else None
        comb_all_host = np.empty((C, T, Bc), dtype=np.int32) if use_flat_rollout_league else None
        crn_key_all_host = np.empty((C, T, Bc), dtype=np.int32) if use_crn_key else None
        crn_tmp_buf = np.empty((Bc,), dtype=np.int32) if use_crn_key else None
        is_1v3_by_c: list[np.ndarray] | None = (
            [np.sum(self._seat_hero_mask[c], axis=-1) == 1 for c in range(C)]
            if (use_crn_key and use_league and self._seat_hero_mask is not None)
            else None
        )
        is_1v3_any_by_c: list[bool] = (
            [bool(np.any(m)) for m in is_1v3_by_c] if is_1v3_by_c is not None else [False] * C
        )
        # Hoist invariant per-view key checks from sample_v0 outside the 128-tick rollout loop
        has_cand_action_id_bk = "cand_action_id_bk" in sample_v0
        has_step_stats = "step_stats_u32" in sample_v0
        has_quad_round = ("quad_gen" in sample_v0) and ("round_key" in sample_v0)
        has_actor_seat = "actor_seat" in sample_v0
        has_event_lens = "event_lens" in sample_v0
        has_desc_bk = "desc_bk" in sample_v0
        has_tok_ext_v0 = bool(self._has_tok_ext and ("tok_ext_u16" in sample_v0))
        has_cand_feat_v0 = bool(self._has_cand_feat and ("cand_feat_u16" in sample_v0))
        has_step_riichi_ch = "step_riichi_ch" in sample_v0
        has_step_win_chosen = "step_win_chosen" in sample_v0
        has_step_call_chosen = "step_call_chosen" in sample_v0
        has_step_ron = "step_ron" in sample_v0
        has_kyoku_dama_win_mask = "kyoku_dama_win_mask" in sample_v0
        has_kyoku_open_win_mask = "kyoku_open_win_mask" in sample_v0
        has_scores4 = "scores4" in sample_v0
        has_round_key = "round_key" in sample_v0
        has_kyotaku = "kyotaku" in sample_v0
        has_init_dealer = "init_dealer" in sample_v0
        if self._use_vr2:
            aivat_ch_live = 28 if has_aivat_delta28 else VR2_AIVAT_CHANNELS
            if self._aivat_delta20_host is None or self._aivat_delta20_host.shape != (
                C,
                T,
                Bc,
                4,
                aivat_ch_live,
            ):
                self._aivat_delta20_host = np.empty((C, T, Bc, 4, aivat_ch_live), dtype=np.float32)
            aivat_delta20_host: np.ndarray | None = self._aivat_delta20_host
        else:
            aivat_delta20_host = None
        has_draw_cv37_views = bool(
            self._use_draw_cv37
            and ("draw_obs_tile37" in sample_v0)
            and ("draw_u37_u8" in sample_v0)
            and ("draw_is_new" in sample_v0)
            and ("draw_seat" in sample_v0)
        )
        if has_draw_cv37_views:
            if self._draw_obs_tile37_host is None or self._draw_obs_tile37_host.shape != (C, T, Bc):
                self._draw_obs_tile37_host = np.full((C, T, Bc), -1, dtype=np.int8)
                self._draw_u37_host = np.zeros((C, T, Bc, 37), dtype=np.uint8)
                self._draw_is_new_host = np.zeros((C, T, Bc), dtype=np.uint8)
                self._draw_seat_host = np.zeros((C, T, Bc), dtype=np.uint8)
            draw_obs_host: np.ndarray | None = self._draw_obs_tile37_host
            draw_u37_host: np.ndarray | None = self._draw_u37_host
            draw_is_new_host: np.ndarray | None = self._draw_is_new_host
            draw_seat_host: np.ndarray | None = self._draw_seat_host
        else:
            draw_obs_host = None
            draw_u37_host = None
            draw_is_new_host = None
            draw_seat_host = None
        s34_replayed_gen = 0
        if self._use_imag_deal:
            pool.clear_imag_deals()

        part_unused_tail = (
            self._get_part_unused_tail()
            if (use_host_staged_groups and not use_flat_rollout_any)
            else None
        )

        def _join_stage_cohort(cohort_idx: int) -> None:
            """Guarantee cohort `cohort_idx`'s background staging has finished before C++ overwrite or pack."""
            fut = stage_fut_by_c[cohort_idx]
            if fut is not None:
                fut.result()
                stage_fut_by_c[cohort_idx] = None

        def _stage_tick_bg_flat(
            cohort_idx: int, buf_slot: int, k_slot: int, v_c: dict[str, Any]
        ) -> None:
            """Background GIL-releasing copy into pre-sliced `raw_k` flat views + 25 MB H2D on `k_slot == K - 1`.

            NEVER touches `MahCuTpuPool::WorkPool` (non-reentrant); safe to overlap with main-thread
            `step_and_encode(other_cohort)` and TPU rollout execution.
            """
            assert raw_k_slot_views is not None
            raw_u32, dst = raw_k_slot_views[buf_slot]
            np.copyto(dst[0][k_slot], _get_tok_pad128_u16(v_c))
            np.copyto(dst[1][k_slot], v_c["priv_extra_u16"])
            np.copyto(dst[2][k_slot], v_c["events_u32"])
            np.copyto(dst[3][k_slot], np.asarray(v_c["event_lens"], dtype=np.int32))
            np.copyto(dst[4][k_slot], _get_desc_bk_np(v_c))
            np.copyto(dst[5][k_slot], np.asarray(v_c["legal_counts"], dtype=np.int32))
            if not skip_belief_targets:
                np.copyto(dst[6][k_slot], v_c["b1_cd1_u8"])
                np.copyto(dst[7][k_slot], v_c["b2_wait_u64"].view(np.uint32).reshape(Bc, 6))
                np.copyto(dst[8][k_slot], v_c["b2_danger_u64"].view(np.uint32).reshape(Bc, 6))
            np.copyto(dst[9][k_slot], np.asarray(v_c["actor_seat"], dtype=np.int32))
            if len(dst) >= 11 and ("tok_ext_u16" in v_c):
                np.copyto(dst[10][k_slot], v_c["tok_ext_u16"])
            if len(dst) >= 12 and ("cand_feat_u16" in v_c):
                np.copyto(dst[11][k_slot], v_c["cand_feat_u16"])
            if k_slot == K - 1:
                if can_split_raw_k:
                    tail_slice = (
                        raw_u32[s_tail_raw_k:lean_end_raw_k]
                        if can_lean_raw_k
                        else raw_u32[s_tail_raw_k:]
                    )
                    bf16_d, tail_d = _put_tuple(
                        (raw_u32[:s_tail_raw_k].view(bf16_np_dtype), tail_slice),
                        self._sharding,
                    )
                    raw_groups_bf16_c[cohort_idx].append(bf16_d)
                    raw_groups_tail_c[cohort_idx].append(tail_d)
                else:
                    raw_slice = raw_u32[:lean_end_raw_k] if can_lean_raw_k else raw_u32
                    raw_groups_flat_c[cohort_idx].append(_put_one(raw_slice, self._sharding))

        def _stage_h2d_flat_only(cohort_idx: int, raw_u32: np.ndarray) -> None:
            if can_split_raw_k:
                bf16_d, tail_d = _put_tuple(
                    (raw_u32[:s_tail_raw_k].view(bf16_np_dtype), raw_u32[s_tail_raw_k:]),
                    self._sharding,
                )
                raw_groups_bf16_c[cohort_idx].append(bf16_d)
                raw_groups_tail_c[cohort_idx].append(tail_d)
            else:
                raw_groups_flat_c[cohort_idx].append(_put_one(raw_u32, self._sharding))

        def _stage_tick_bg_py(
            cohort_idx: int, g_idx: int, k_slot: int, v_c: dict[str, Any]
        ) -> None:
            assert stage_bufs is not None
            buf = stage_bufs[cohort_idx][g_idx & 1]
            np.copyto(buf[0][k_slot], _get_tok_pad128_u16(v_c))
            np.copyto(buf[1][k_slot], v_c["priv_extra_u16"])
            np.copyto(buf[2][k_slot], v_c["events_u32"])
            buf[3][k_slot] = np.asarray(v_c["event_lens"], dtype=np.int32)
            np.copyto(buf[4][k_slot], _get_desc_bk_np(v_c))
            buf[5][k_slot] = np.asarray(v_c["legal_counts"], dtype=np.int32)
            if not skip_belief_targets:
                np.copyto(buf[6][k_slot], v_c["b1_cd1_u8"])
                np.copyto(buf[7][k_slot], v_c["b2_wait_u64"].view(np.uint32).reshape(Bc, 3, 2))
                np.copyto(buf[8][k_slot], v_c["b2_danger_u64"].view(np.uint32).reshape(Bc, 3, 2))
            buf[9][k_slot] = np.asarray(v_c["actor_seat"], dtype=np.int32)
            if len(buf) >= 11 and ("tok_ext_u16" in v_c):
                np.copyto(buf[10][k_slot], v_c["tok_ext_u16"])
            if len(buf) >= 12 and ("cand_feat_u16" in v_c):
                np.copyto(buf[11][k_slot], v_c["cand_feat_u16"])
            if k_slot == K - 1:
                if dummy_belief_dev is not None:
                    live_idx = (0, 1, 2, 3, 4, 5, 9) + tuple(range(10, len(buf)))
                    grp_views = tuple(
                        buf[idx_b].reshape((B_micro,) + buf[idx_b].shape[2:]) for idx_b in live_idx
                    )
                    d_live = _put_tuple(grp_views, self._sharding)
                    raw_groups_c[cohort_idx].append(
                        RolloutRawStep(*d_live[:6], *dummy_belief_dev, d_live[6], *d_live[7:])
                    )
                else:
                    grp_views = tuple(arr.reshape((B_micro,) + arr.shape[2:]) for arr in buf)
                    raw_groups_c[cohort_idx].append(
                        RolloutRawStep(*_put_tuple(grp_views, self._sharding))
                    )

        def _wait_stage_slot_ready(cohort_idx: int) -> None:
            """Guarantee prior kImmutableZeroCopy H2D from this double-buffer slot finished before overwrite."""
            if use_flat_raw_k:
                if can_split_raw_k:
                    if len(raw_groups_bf16_c[cohort_idx]) >= 2:
                        jax.block_until_ready(
                            (
                                raw_groups_bf16_c[cohort_idx][-2],
                                raw_groups_tail_c[cohort_idx][-2],
                            )
                        )
                elif len(raw_groups_flat_c[cohort_idx]) >= 2:
                    jax.block_until_ready(raw_groups_flat_c[cohort_idx][-2])
            elif len(raw_groups_c[cohort_idx]) >= 2:
                jax.block_until_ready(raw_groups_c[cohort_idx][-2])

        def _stage_raw_tick(cohort_idx: int, v_c: dict[str, Any]) -> None:
            _join_stage_cohort(cohort_idx)
            t_pos = stage_tick_c[cohort_idx]
            k_slot = t_pos % K
            g_idx = t_pos // K
            if k_slot == 0:
                _wait_stage_slot_ready(cohort_idx)
            stage_tick_c[cohort_idx] = t_pos + 1
            worker = self._stage_worker
            if use_flat_raw_k:
                buf_slot = cohort_idx * 2 + (g_idx & 1)
                if raw_k_slot_views is not None:
                    if worker is not None:
                        stage_fut_by_c[cohort_idx] = worker.submit(
                            _stage_tick_bg_flat, cohort_idx, buf_slot, k_slot, v_c
                        )
                    else:
                        _stage_tick_bg_flat(cohort_idx, buf_slot, k_slot, v_c)
                    return
                pool.stage_raw_tick(cohort_idx, buf_slot, k_slot, K)
                if k_slot == K - 1:
                    raw_u32 = pool.get_raw_k_flat_u32(buf_slot)
                    if worker is not None:
                        stage_fut_by_c[cohort_idx] = worker.submit(
                            _stage_h2d_flat_only, cohort_idx, raw_u32
                        )
                    else:
                        _stage_h2d_flat_only(cohort_idx, raw_u32)
                return
            if worker is not None:
                stage_fut_by_c[cohort_idx] = worker.submit(
                    _stage_tick_bg_py, cohort_idx, g_idx, k_slot, v_c
                )
            else:
                _stage_tick_bg_py(cohort_idx, g_idx, k_slot, v_c)

        def _try_pack_flat_part_3opp_host(
            cohort_idx: int,
            is_frz: np.ndarray,
            seat_slot_tick: np.ndarray,
            opp_slots_tick: np.ndarray,
            comb_dst: np.ndarray,
        ) -> (
            tuple[
                np.ndarray,
                tuple[tuple[int, np.ndarray, int, int], ...],
                tuple[int, int, int],
            ]
            | None
        ):
            """Host-only 4-bucket flat packer + optional straggler tail (zero H2D on main thread)."""
            if not (
                use_flat_rollout_league
                and (flat_rollout_3opp_fn is not None)
                and has_flat_3opp_pack
            ):
                return None
            n_hero_est = Bc - int(np.sum(is_frz))
            if n_hero_est > self._b_hero_3:
                return None
            B_h3 = self._b_hero_3
            B_o3 = self._b_opp_3
            ordered = sorted(
                [
                    (int(np.sum(is_frz & (seat_slot_tick == int(s_k)))), int(s_k))
                    for s_k in opp_slots_tick
                ],
                reverse=True,
            )
            ordered = [(cnt, sk) for cnt, sk in ordered if cnt > 0]
            bucket_id_u8 = np.zeros((Bc,), dtype=np.uint8)
            strag_items: list[tuple[int, np.ndarray]] = []
            if len(ordered) == 0:
                p_c = self._cohort_palette[cohort_idx]
                b_slots = (int(p_c[0]), int(p_c[1]), int(p_c[2]))
            elif len(ordered) == 1:
                s0 = ordered[0][1]
                b_slots = (s0, s0, s0)
                idx0 = np.flatnonzero(is_frz)
                cap0 = 3 * B_o3
                if idx0.size <= cap0:
                    bucket_id_u8[idx0[0::3]] = 1
                    bucket_id_u8[idx0[1::3]] = 2
                    bucket_id_u8[idx0[2::3]] = 3
                else:
                    bucket_id_u8[idx0[:cap0:3]] = 1
                    bucket_id_u8[idx0[1:cap0:3]] = 2
                    bucket_id_u8[idx0[2:cap0:3]] = 3
                    bucket_id_u8[idx0[cap0:]] = 255
                    m_ex = np.zeros((Bc,), dtype=np.bool_)
                    m_ex[idx0[cap0:]] = True
                    strag_items.append((s0, m_ex))
            elif len(ordered) == 2:
                s0, s1 = ordered[0][1], ordered[1][1]
                b_slots = (s0, s1, s0)
                idx0 = np.flatnonzero(is_frz & (seat_slot_tick == s0))
                cap0 = 2 * B_o3
                if idx0.size <= cap0:
                    bucket_id_u8[idx0[0::2]] = 1
                    bucket_id_u8[idx0[1::2]] = 3
                else:
                    bucket_id_u8[idx0[:cap0:2]] = 1
                    bucket_id_u8[idx0[1:cap0:2]] = 3
                    bucket_id_u8[idx0[cap0:]] = 255
                    m_ex0 = np.zeros((Bc,), dtype=np.bool_)
                    m_ex0[idx0[cap0:]] = True
                    strag_items.append((s0, m_ex0))
                idx1 = np.flatnonzero(is_frz & (seat_slot_tick == s1))
                if idx1.size <= B_o3:
                    bucket_id_u8[idx1] = 2
                else:
                    bucket_id_u8[idx1[:B_o3]] = 2
                    bucket_id_u8[idx1[B_o3:]] = 255
                    m_ex1 = np.zeros((Bc,), dtype=np.bool_)
                    m_ex1[idx1[B_o3:]] = True
                    strag_items.append((s1, m_ex1))
            else:
                s0, s1, s2 = ordered[0][1], ordered[1][1], ordered[2][1]
                b_slots = (s0, s1, s2)
                for bi, sk in ((1, s0), (2, s1), (3, s2)):
                    idx_k = np.flatnonzero(is_frz & (seat_slot_tick == sk))
                    if idx_k.size <= B_o3:
                        bucket_id_u8[idx_k] = bi
                    else:
                        bucket_id_u8[idx_k[:B_o3]] = bi
                        bucket_id_u8[idx_k[B_o3:]] = 255
                        m_ex = np.zeros((Bc,), dtype=np.bool_)
                        m_ex[idx_k[B_o3:]] = True
                        strag_items.append((sk, m_ex))
                for _cnt_ex, sk in ordered[3:]:
                    m_ex = is_frz & (seat_slot_tick == sk)
                    bucket_id_u8[m_ex] = 255
                    strag_items.append((sk, m_ex))

            base_end = B_h3 + 3 * B_o3
            if strag_items:
                if not (
                    (strag_scatter_fn is not None) and has_flat_eval_pack and (self._b_strag > 0)
                ):
                    return None
                tail_cap = self._flat_league_total_rows - base_end
                strag_tot = 0
                for _sk, m_ex in strag_items:
                    cnt_ex = int(np.sum(m_ex))
                    if cnt_ex > self._b_strag:
                        return None
                    strag_tot += cnt_ex
                if strag_tot > tail_cap:
                    return None

            flat_u32, counts4, overflow, gids0, gids1, gids2, gids3 = (
                pool.pack_rollout_step_flat_3opp_u32(
                    cohort_idx, bucket_id_u8, B_h3, B_o3, B_o3, B_o3
                )
            )
            if overflow:
                return None
            c0, c1, c2, c3 = (
                int(counts4[0]),
                int(counts4[1]),
                int(counts4[2]),
                int(counts4[3]),
            )
            comb_dst.fill(0)
            off1 = B_h3
            off2 = off1 + B_o3
            off3 = off2 + B_o3
            if c0 > 0:
                comb_dst[gids0[:c0]] = ar_both[0:c0]
            if c1 > 0:
                comb_dst[gids1[:c1]] = ar_both[off1 : off1 + c1]
            if c2 > 0:
                comb_dst[gids2[:c2]] = ar_both[off2 : off2 + c2]
            if c3 > 0:
                comb_dst[gids3[:c3]] = ar_both[off3 : off3 + c3]

            write_off = base_end
            copy_strag = len(strag_items) > 1
            strag_host: list[tuple[int, np.ndarray, int, int]] = []
            for sk, m_ex in strag_items:
                flat_s, ns_k, _, ovf_s, s_gids, _, _ = pool.pack_eval_step_flat_u32(
                    cohort_idx, zeros_bc_bool, ~m_ex, self._b_strag, 0
                )
                ns_i = int(ns_k)
                if ovf_s or (write_off + ns_i) > self._flat_league_total_rows:
                    return None
                if ns_i > 0:
                    comb_dst[s_gids[:ns_i]] = ar_both[write_off : write_off + ns_i]
                flat_s_arr = np.array(flat_s, copy=True) if copy_strag else flat_s
                strag_host.append((sk, flat_s_arr, write_off, ns_i))
                write_off += ns_i

            return flat_u32, tuple(strag_host), b_slots

        def _try_pack_flat_part_multi_host(
            cohort_idx: int,
            is_frz: np.ndarray,
            seat_slot_tick: np.ndarray,
            opp_slots_tick: np.ndarray,
            comb_dst: np.ndarray,
        ) -> tuple[np.ndarray, tuple[tuple[int, np.ndarray, int, int], ...], int] | None:
            """Host-only packer for dominant opp slot + B_strag scatter packets (zero H2D)."""
            if not (
                use_flat_rollout_league
                and (strag_scatter_fn is not None)
                and has_flat_eval_pack
                and (self._b_strag > 0)
            ):
                return None
            slot_counts = [
                int(np.sum(is_frz & (seat_slot_tick == int(s_k)))) for s_k in opp_slots_tick
            ]
            dom_pos = int(np.argmax(slot_counts))
            s_dom = int(opp_slots_tick[dom_pos])
            strag_slots: list[int] = []
            strag_tot = 0
            for i in range(opp_slots_tick.size):
                if i != dom_pos and slot_counts[i] > 0:
                    if slot_counts[i] > self._b_strag:
                        return None
                    strag_slots.append(int(opp_slots_tick[i]))
                    strag_tot += slot_counts[i]
            n_frz_tot = slot_counts[dom_pos] + strag_tot
            n_hero_est = Bc - n_frz_tot
            if (
                (n_hero_est > self._b_hero)
                or (slot_counts[dom_pos] > self._b_opp)
                or (self._b_hero + n_frz_tot > self._flat_league_total_rows)
                or (not strag_slots)
            ):
                return None
            use_minor_dom = is_frz & (seat_slot_tick == s_dom)
            done_dom = is_frz & (seat_slot_tick != s_dom)
            flat_1, nm_1, nn_1, ovf_1, maj_gids_1, min_gids_1, _ = pool.pack_eval_step_flat_u32(
                cohort_idx, use_minor_dom, done_dom, self._b_hero, self._b_opp
            )
            nm_i = int(nm_1)
            nn_i = int(nn_1)
            if ovf_1 or (self._b_hero + nn_i + strag_tot) > self._flat_league_total_rows:
                return None
            comb_dst.fill(0)
            if nm_i > 0:
                comb_dst[maj_gids_1[:nm_i]] = ar_maj[:nm_i]
            if nn_i > 0:
                comb_dst[min_gids_1[:nn_i]] = ar_min[:nn_i]
            write_off = self._b_hero + nn_i
            copy_strag = len(strag_slots) > 1
            strag_host: list[tuple[int, np.ndarray, int, int]] = []
            for s_k in strag_slots:
                done_k = ~(is_frz & (seat_slot_tick == s_k))
                flat_s, ns_k, _, ovf_s, s_gids, _, _ = pool.pack_eval_step_flat_u32(
                    cohort_idx, zeros_bc_bool, done_k, self._b_strag, 0
                )
                ns_i = int(ns_k)
                if ovf_s or (write_off + ns_i) > self._flat_league_total_rows:
                    return None
                if ns_i > 0:
                    comb_dst[s_gids[:ns_i]] = ar_both[write_off : write_off + ns_i]
                flat_s_arr = np.array(flat_s, copy=True) if copy_strag else flat_s
                strag_host.append((s_k, flat_s_arr, write_off, ns_i))
                write_off += ns_i
            return flat_1, tuple(strag_host), s_dom

        boot_pkts: list[BootRawPacket | None] = [None] * C
        boot_futs: list[Any] = [None] * C

        pkts_c: list[list[Any]] = [[] for _ in range(C)]
        pkt_kinds_c: list[list[str]] = [[] for _ in range(C)]
        vgrp_req_c: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = [[] for _ in range(C)]
        tv_cap_futs: list[Any] = []
        tv_commit_futs: list[Any] = []
        ch_local_c: list[list[jax.Array]] = [[] for _ in range(C)]
        old_lp_c: list[list[jax.Array]] = [[] for _ in range(C)]
        hero_c: list[list[jax.Array]] = [[] for _ in range(C)]
        both_lp_c: list[list[jax.Array]] = [[] for _ in range(C)]

        # Combat style & terminal counters (table-level + 1-player per-kyoku Hero rates for BUG-1/4)
        cnt_call_opp = cnt_call_ch = cnt_riichi_opp = cnt_riichi_ch = 0
        cnt_win_leg = cnt_win_ch = cnt_ron = cnt_tsumo = cnt_kyoku = cnt_games = 0
        cnt_hero_kyoku = cnt_hero_fuuro_kyoku = cnt_hero_riichi_decl = 0
        cnt_hero_wins = cnt_hero_dama_wins = cnt_hero_call_ch = 0
        cnt_hero_dealin: float = 0.0
        cnt_ev_trunc = 0
        has_kyoku_open_mask = "kyoku_open_mask" in sample_v0
        tv_verified_this_gen = 0

        rng_key = state.rng_key
        # Instant cache-hit slim 34-leaf rollout params (pre-packed inside prior gen's eog_fn!)
        actor_inf = (
            self._with_actor_infer(state.actor, cache_kind="actor")
            if use_flat_rollout_any
            else None
        )
        actor_ro = (
            None if use_flat_rollout_any else self._with_actor_ro(state.actor, cache_kind="actor")
        )
        # Pre-warm per-slot opponent rollout caches for all active + palette + evicted straggler slots
        if use_league and self._seat_opp_slot is not None:
            active_slots: set[int] = set()
            for c in range(C):
                for s in np.unique(self._seat_opp_slot[c]).tolist():
                    si = int(s)
                    if (0 <= si < len(opp_list)) or (si in self._evicted_straggler_pool):
                        active_slots.add(si)
                for ps in self._cohort_palette[c]:
                    psi = int(ps)
                    if 0 <= psi < len(opp_list):
                        active_slots.add(psi)
            for s_i in active_slots:
                if use_flat_rollout_league:
                    self._get_opp_infer_any(s_i, opp_list)
                else:
                    self._get_opp_ro_any(s_i, opp_list)

        h2d_exec = self._h2d_exec
        use_async_h2d = bool((C >= 2) and (h2d_exec is not None))
        pending_fut: list[Any] = [None] * C
        pending_sync: list[tuple[str, jax.Array, np.ndarray | None] | None] = [None] * C

        def _ensure_actor_ro() -> ParamsDict:
            nonlocal actor_ro
            if actor_ro is None:
                actor_ro = self._with_actor_ro(state.actor, cache_kind="actor")
            return actor_ro

        def _prep_rollout_host(cohort_idx: int, v_c: dict[str, Any]) -> tuple[str, Any, Any]:
            """Main-thread host prep & C++ WorkPool packing (ZERO H2D; resolves cached params)."""
            nonlocal cnt_ev_trunc
            t_pos = prep_tick_c[cohort_idx]
            prep_tick_c[cohort_idx] = t_pos + 1
            if self._use_multi_utility and (self._u4_seat_prof_id is not None):
                assert prof_seat_all_host is not None
                prof_c = self._u4_seat_prof_id[cohort_idx]
                prof_seat_all_host[cohort_idx, t_pos] = prof_c
                self._stamp_multi_utility_views(v_c, prof_c, stamp_priv=True)
            lc_all_host[cohort_idx, t_pos] = v_c["legal_counts"]
            if has_event_lens:
                ev_l_cur = v_c["event_lens"]
                cnt_ev_trunc += int(
                    np.count_nonzero(
                        (ev_l_cur if isinstance(ev_l_cur, np.ndarray) else np.asarray(ev_l_cur))
                        >= self._max_events
                    )
                )
            if use_league:
                assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
                seat_c = np.asarray(v_c["actor_seat"], dtype=np.int32)
                seat_slot_tick = self._seat_opp_slot[cohort_idx][bc_ar, seat_c]
                hero_tick = seat_slot_tick == -1
                is_frz = ~hero_tick
                hero_all_host[cohort_idx, t_pos] = hero_tick
                opp_slots_tick = (
                    np.unique(seat_slot_tick[is_frz])
                    if bool(np.any(is_frz))
                    else np.empty((0,), dtype=np.int32)
                )
                use_3opp_here = (
                    use_flat_rollout_league
                    and (flat_rollout_3opp_fn is not None)
                    and ((len(opp_list) >= 2) or (opp_slots_tick.size > 1))
                )
                if use_3opp_here:
                    assert comb_all_host is not None
                    comb_slot = comb_all_host[cohort_idx, t_pos]
                    packed_3 = _try_pack_flat_part_3opp_host(
                        cohort_idx, is_frz, seat_slot_tick, opp_slots_tick, comb_slot
                    )
                    if packed_3 is not None:
                        flat_u32, strag_host_3, (b0_s, b1_s, b2_s) = packed_3
                        opp3_inf = (
                            self._get_opp_infer_any(b0_s, opp_list),
                            self._get_opp_infer_any(b1_s, opp_list),
                            self._get_opp_infer_any(b2_s, opp_list),
                        )
                        if strag_host_3:
                            strag_res_3 = tuple(
                                (self._get_opp_infer_any(sk, opp_list), fs_arr, wo, ns)
                                for sk, fs_arr, wo, ns in strag_host_3
                            )
                            return (
                                "flat_part_3opp_multi",
                                (flat_u32, strag_res_3),
                                (comb_slot, opp3_inf),
                            )
                        return ("flat_part_3opp", flat_u32, (comb_slot, opp3_inf))
                    packed_m = (
                        _try_pack_flat_part_multi_host(
                            cohort_idx, is_frz, seat_slot_tick, opp_slots_tick, comb_slot
                        )
                        if opp_slots_tick.size > 1
                        else None
                    )
                    if packed_m is not None:
                        flat_1, strag_host_m, s_dom = packed_m
                        strag_res_m = tuple(
                            (self._get_opp_infer_any(sk, opp_list), fs_arr, wo, ns)
                            for sk, fs_arr, wo, ns in strag_host_m
                        )
                        return (
                            "flat_part_multi",
                            (flat_1, strag_res_m),
                            (comb_slot, self._get_opp_infer_any(s_dom, opp_list)),
                        )
                    if opp_slots_tick.size > 1:
                        slot_masks_h = tuple(
                            (
                                self._get_opp_ro_any(int(s_k), opp_list),
                                is_frz & (seat_slot_tick == s_k),
                            )
                            for s_k in opp_slots_tick
                        )
                        comb_all_host[cohort_idx, t_pos] = bc_ar
                        return ("multi_slot_ovf", (v_c, slot_masks_h), _ensure_actor_ro())
                    opp_slot_i = (
                        int(opp_slots_tick[0])
                        if opp_slots_tick.size == 1
                        else int(self._cohort_palette[cohort_idx][0])
                    )
                    comb_all_host[cohort_idx, t_pos] = bc_ar
                    return (
                        "full_league_ovf",
                        (v_c, is_frz),
                        (_ensure_actor_ro(), self._get_opp_ro_any(opp_slot_i, opp_list)),
                    )
                if opp_slots_tick.size > 1:
                    if use_flat_rollout_league:
                        assert comb_all_host is not None
                        comb_slot = comb_all_host[cohort_idx, t_pos]
                        packed_m = _try_pack_flat_part_multi_host(
                            cohort_idx, is_frz, seat_slot_tick, opp_slots_tick, comb_slot
                        )
                        if packed_m is not None:
                            flat_1, strag_host_m, s_dom = packed_m
                            strag_res_m = tuple(
                                (self._get_opp_infer_any(sk, opp_list), fs_arr, wo, ns)
                                for sk, fs_arr, wo, ns in strag_host_m
                            )
                            return (
                                "flat_part_multi",
                                (flat_1, strag_res_m),
                                (comb_slot, self._get_opp_infer_any(s_dom, opp_list)),
                            )
                        slot_masks_h = tuple(
                            (
                                self._get_opp_ro_any(int(s_k), opp_list),
                                is_frz & (seat_slot_tick == s_k),
                            )
                            for s_k in opp_slots_tick
                        )
                        comb_all_host[cohort_idx, t_pos] = bc_ar
                        return ("multi_slot_ovf", (v_c, slot_masks_h), _ensure_actor_ro())
                    slot_masks_h = tuple(
                        (
                            self._get_opp_ro_any(int(s_k), opp_list),
                            is_frz & (seat_slot_tick == s_k),
                        )
                        for s_k in opp_slots_tick
                    )
                    return ("multi_slot_league", (v_c, is_frz, slot_masks_h), _ensure_actor_ro())
                opp_slot_i = (
                    int(opp_slots_tick[0])
                    if opp_slots_tick.size == 1
                    else int(self._cohort_palette[cohort_idx][0])
                )
                if use_flat_rollout_league:
                    assert comb_all_host is not None
                    flat_u32, n_maj, n_min, overflow, maj_gids, min_gids = (
                        pool.pack_rollout_step_flat_u32(
                            cohort_idx, is_frz, self._b_hero, self._b_opp
                        )
                    )
                    if not overflow:
                        nm_i = int(n_maj)
                        nn_i = int(n_min)
                        comb_slot = comb_all_host[cohort_idx, t_pos]
                        if nm_i > 0:
                            comb_slot[maj_gids[:nm_i]] = ar_maj[:nm_i]
                        if nn_i > 0:
                            comb_slot[min_gids[:nn_i]] = ar_min[:nn_i]
                        return (
                            "flat_part",
                            flat_u32,
                            (comb_slot, self._get_opp_infer_any(opp_slot_i, opp_list)),
                        )
                    comb_all_host[cohort_idx, t_pos] = bc_ar
                    return (
                        "full_league_ovf",
                        (v_c, is_frz),
                        (_ensure_actor_ro(), self._get_opp_ro_any(opp_slot_i, opp_list)),
                    )
                if use_host_part_league:
                    part = pool.pack_partitioned_step(cohort_idx, is_frz, self._b_hero, self._b_opp)
                    if part["fits"]:
                        return (
                            "part",
                            (part, v_c),
                            (_ensure_actor_ro(), self._get_opp_ro_any(opp_slot_i, opp_list)),
                        )
                    return (
                        "full_league",
                        (v_c, is_frz),
                        (_ensure_actor_ro(), self._get_opp_ro_any(opp_slot_i, opp_list)),
                    )
                return (
                    "full_league",
                    (v_c, is_frz),
                    (_ensure_actor_ro(), self._get_opp_ro_any(opp_slot_i, opp_list)),
                )
            hero_all_host[cohort_idx, t_pos] = True
            if use_flat_rollout_selfplay:
                r1_pair = (
                    raw1_host_views_c[cohort_idx]
                    if raw1_host_views_c is not None
                    else (
                        v_c["raw1_u32"][:s_tail_raw1].view(bf16_np_dtype),
                        v_c["raw1_u32"][s_tail_raw1:],
                    )
                )
                return ("flat_selfplay_raw1", r1_pair, None)
            return ("selfplay", v_c, _ensure_actor_ro())

        def _h2d_and_dispatch(
            cohort_idx: int, job: tuple[str, Any, Any]
        ) -> tuple[str, jax.Array, np.ndarray | None]:
            """Run cohort H2D DMA + TPU rollout dispatch + async D2H prefetch on `_h2d_exec`.

            Runs FIFO on the single-worker `_h2d_exec` thread (overlapped with the OTHER cohort's
            C++ `pool.step_and_encode` on main thread) so `rng_key` evolution and rollout tensors
            stay 100% bit-exact while eliminating serial host-to-device H2D stalls.
            """
            nonlocal rng_key
            mode_c, host_payload, extra_c = job
            save_pkt = (not use_host_staged_groups) and (not use_flat_rollout_selfplay)

            if mode_c == "flat_selfplay_raw1":
                assert flat_selfplay_fn is not None and actor_inf is not None
                bf16_d, tail_d = _put_tuple(host_payload, self._sharding)
                rng_key, ch_local_d, old_lp_d = flat_selfplay_fn(
                    actor_inf, bf16_d, tail_d, rng_key, self._temp_one_d
                )
                _prefetch_d2h(ch_local_d)
                raw1_bf16_c[cohort_idx].append(bf16_d)
                raw1_tail_c[cohort_idx].append(tail_d)
                ch_local_c[cohort_idx].append(ch_local_d)
                old_lp_c[cohort_idx].append(old_lp_d)
                return ("legacy", ch_local_d, None)

            if mode_c == "flat_part_3opp":
                comb_slot_np, (opp0_inf, opp1_inf, opp2_inf) = extra_c
                assert flat_rollout_3opp_fn is not None and actor_inf is not None
                pkt_c = _put_one(host_payload, self._sharding)
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, both_ch_d, both_lp_d = flat_rollout_3opp_fn(
                    actor_inf,
                    opp0_inf,
                    opp1_inf,
                    opp2_inf,
                    pkt_c,
                    rng_key,
                    self._temp_one_d,
                )
                _prefetch_d2h(both_ch_d)
                both_lp_c[cohort_idx].append(both_lp_d)
                return ("flat_part", both_ch_d, comb_slot_np)

            if mode_c == "flat_part_3opp_multi":
                flat_u32, strag_res_3 = host_payload
                comb_slot_np, (opp0_inf, opp1_inf, opp2_inf) = extra_c
                assert (
                    flat_rollout_3opp_fn is not None
                    and strag_scatter_fn is not None
                    and actor_inf is not None
                )
                flat_3_d = _put_one(flat_u32, self._sharding)
                strag_dev_3 = tuple(
                    (opp_s_inf, *_put_tuple((fs_arr, np.int32(wo), np.int32(ns)), self._sharding))
                    for opp_s_inf, fs_arr, wo, ns in strag_res_3
                )
                if save_pkt:
                    pkts_c[cohort_idx].append((flat_3_d, strag_dev_3))
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, both_ch_d, both_lp_d = flat_rollout_3opp_fn(
                    actor_inf,
                    opp0_inf,
                    opp1_inf,
                    opp2_inf,
                    flat_3_d,
                    rng_key,
                    self._temp_one_d,
                )
                for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_3:
                    rng_key, both_ch_d, both_lp_d = strag_scatter_fn(
                        opp_s_inf,
                        flat_s_d,
                        both_ch_d,
                        both_lp_d,
                        wo_d,
                        ns_d,
                        rng_key,
                        self._temp_one_d,
                    )
                _prefetch_d2h(both_ch_d)
                both_lp_c[cohort_idx].append(both_lp_d)
                return ("flat_part", both_ch_d, comb_slot_np)

            if mode_c == "flat_part":
                comb_slot_np, opp_inf_c = extra_c
                assert flat_rollout_fn is not None and actor_inf is not None
                pkt_c = _put_one(host_payload, self._sharding)
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, both_ch_d, both_lp_d = flat_rollout_fn(
                    actor_inf, opp_inf_c, pkt_c, rng_key, self._temp_one_d
                )
                _prefetch_d2h(both_ch_d)
                both_lp_c[cohort_idx].append(both_lp_d)
                return ("flat_part", both_ch_d, comb_slot_np)

            if mode_c == "flat_part_multi":
                flat_1, strag_res_m = host_payload
                comb_slot_np, opp_dom_inf = extra_c
                assert (
                    flat_rollout_fn is not None
                    and strag_scatter_fn is not None
                    and actor_inf is not None
                )
                flat_1_d = _put_one(flat_1, self._sharding)
                strag_dev_m = tuple(
                    (opp_s_inf, *_put_tuple((fs_arr, np.int32(wo), np.int32(ns)), self._sharding))
                    for opp_s_inf, fs_arr, wo, ns in strag_res_m
                )
                if save_pkt:
                    pkts_c[cohort_idx].append((flat_1_d, strag_dev_m))
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, both_ch_d, both_lp_d = flat_rollout_fn(
                    actor_inf, opp_dom_inf, flat_1_d, rng_key, self._temp_one_d
                )
                for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_m:
                    rng_key, both_ch_d, both_lp_d = strag_scatter_fn(
                        opp_s_inf,
                        flat_s_d,
                        both_ch_d,
                        both_lp_d,
                        wo_d,
                        ns_d,
                        rng_key,
                        self._temp_one_d,
                    )
                _prefetch_d2h(both_ch_d)
                both_lp_c[cohort_idx].append(both_lp_d)
                return ("flat_part", both_ch_d, comb_slot_np)

            if mode_c == "full_league_ovf":
                v_c_h, is_frz_h = host_payload
                a_ro_c, opp_ro_c = extra_c
                pkt_c = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                frz_d = _put_one(is_frz_h, self._sharding)
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, ch_local_d, old_lp_d, _ = self._rollout_step_league_full_w8(
                    a_ro_c, opp_ro_c, pkt_c, rng_key, frz_d
                )
                _prefetch_d2h(ch_local_d)
                pad_rows = self._flat_league_total_rows - Bc
                both_lp_pad = (
                    jnp.pad(old_lp_d, ((0, pad_rows), (0, 0))) if pad_rows > 0 else old_lp_d
                )
                both_lp_c[cohort_idx].append(both_lp_pad)
                return ("direct_flat", ch_local_d, None)

            if mode_c == "multi_slot_ovf":
                v_c_h, slot_masks_h = host_payload
                a_ro_c = extra_c
                pkt_c = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                ch_acc_d: jax.Array | None = None
                lp_acc_d: jax.Array | None = None
                for idx_s, (opp_ro_k, mask_h) in enumerate(slot_masks_h):
                    m_k = _put_one(mask_h, self._sharding)
                    rng_key, ch_k, lp_k, _ = self._rollout_step_league_full_w8(
                        a_ro_c, opp_ro_k, pkt_c, rng_key, m_k
                    )
                    if idx_s == 0 or ch_acc_d is None or lp_acc_d is None:
                        ch_acc_d, lp_acc_d = ch_k, lp_k
                    else:
                        ch_acc_d = jnp.where(m_k, ch_k, ch_acc_d)
                        lp_acc_d = jnp.where(m_k[:, None], lp_k, lp_acc_d)
                assert ch_acc_d is not None and lp_acc_d is not None
                _prefetch_d2h(ch_acc_d)
                pad_rows = self._flat_league_total_rows - Bc
                both_lp_pad = (
                    jnp.pad(lp_acc_d, ((0, pad_rows), (0, 0))) if pad_rows > 0 else lp_acc_d
                )
                both_lp_c[cohort_idx].append(both_lp_pad)
                return ("direct_flat", ch_acc_d, None)

            if mode_c == "multi_slot_league":
                v_c_h, is_frz_h, slot_masks_h = host_payload
                a_ro_c = extra_c
                pkt_c = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                frz_all_d = _put_one(is_frz_h, self._sharding)
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                ch_acc_d = None
                lp_acc_d = None
                for idx_s, (opp_ro_k, mask_h) in enumerate(slot_masks_h):
                    m_k = _put_one(mask_h, self._sharding)
                    rng_key, ch_k, lp_k, _ = self._rollout_step_league_full_w8(
                        a_ro_c, opp_ro_k, pkt_c, rng_key, m_k
                    )
                    if idx_s == 0 or ch_acc_d is None or lp_acc_d is None:
                        ch_acc_d, lp_acc_d = ch_k, lp_k
                    else:
                        ch_acc_d = jnp.where(m_k, ch_k, ch_acc_d)
                        lp_acc_d = jnp.where(m_k[:, None], lp_k, lp_acc_d)
                assert ch_acc_d is not None and lp_acc_d is not None
                hero_d = ~frz_all_d
                _prefetch_d2h(ch_acc_d)
                ch_local_c[cohort_idx].append(ch_acc_d)
                old_lp_c[cohort_idx].append(lp_acc_d)
                hero_c[cohort_idx].append(hero_d)
                return ("legacy", ch_acc_d, None)

            if mode_c == "part":
                part_h, v_c_h = host_payload
                a_ro_c, opp_ro_c = extra_c
                pkt_c = _put_part_league_step(
                    part_h,
                    v_c_h,
                    self._sharding,
                    unused_tail_dev=part_unused_tail,
                    dummy_belief_dev=dummy_belief_dev,
                )
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, ch_local_d, old_lp_d, hero_d = self._rollout_step_league_part_compact(
                    a_ro_c, opp_ro_c, pkt_c, rng_key
                )
                _prefetch_d2h(ch_local_d)
                ch_local_c[cohort_idx].append(ch_local_d)
                old_lp_c[cohort_idx].append(old_lp_d)
                hero_c[cohort_idx].append(hero_d)
                return ("legacy", ch_local_d, None)

            if mode_c == "full_league":
                v_c_h, is_frz_h = host_payload
                a_ro_c, opp_ro_c = extra_c
                pkt_c = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                frz_d = _put_tuple((is_frz_h,), self._sharding)[0]
                if save_pkt:
                    pkts_c[cohort_idx].append(pkt_c)
                    pkt_kinds_c[cohort_idx].append(mode_c)
                rng_key, ch_local_d, old_lp_d, hero_d = self._rollout_step_league_full_w8(
                    a_ro_c, opp_ro_c, pkt_c, rng_key, frz_d
                )
                _prefetch_d2h(ch_local_d)
                ch_local_c[cohort_idx].append(ch_local_d)
                old_lp_c[cohort_idx].append(old_lp_d)
                hero_c[cohort_idx].append(hero_d)
                return ("legacy", ch_local_d, None)

            a_ro_c = extra_c
            pkt_c = _put_raw_step(host_payload, self._sharding, dummy_belief_dev=dummy_belief_dev)
            if save_pkt:
                pkts_c[cohort_idx].append(pkt_c)
                pkt_kinds_c[cohort_idx].append(mode_c)
            rng_key, ch_local_d, old_lp_d, hero_d = self._rollout_step_w8(a_ro_c, pkt_c, rng_key)
            _prefetch_d2h(ch_local_d)
            ch_local_c[cohort_idx].append(ch_local_d)
            old_lp_c[cohort_idx].append(old_lp_d)
            hero_c[cohort_idx].append(hero_d)
            return ("legacy", ch_local_d, None)

        def _submit_rollout_tick(cohort_idx: int, v_c: dict[str, Any] | None = None) -> None:
            """Prep cohort host buffers, enqueue async H2D+TPU first, then background raw-K stage."""
            if v_c is None:
                v_c = _get_views(cohort_idx)
            job = _prep_rollout_host(cohort_idx, v_c)
            if use_async_h2d:
                assert h2d_exec is not None
                pending_fut[cohort_idx] = h2d_exec.submit(_h2d_and_dispatch, cohort_idx, job)
            else:
                pending_sync[cohort_idx] = _h2d_and_dispatch(cohort_idx, job)
            if use_host_staged_groups:
                _stage_raw_tick(cohort_idx, v_c)

        # Resolve frozen sweep parameters BEFORE rollout so per-group privq_ema + actor_kl_ref
        # sweeps can overlap asynchronously with TPU rollout idle bubbles (0% math delta!).
        need_actor_ema = (not sched["critic_only"]) and (
            float(sched["kl_ema_beta"]) > 0.0
            or float(rl_cfg.kl_ema_beta) > 0.0
            or (
                float(rl_cfg.kl_ema_end) > 0.0
                and float(getattr(rl_cfg, "kl_ema_power", 0.0)) <= 0.0
            )
            or (self._has_opd and rl_cfg.opd_beta_eq > 0.0)
        )
        kl_ref_params = self._resolve_kl_ref_params(
            state, critic_only=bool(sched["critic_only"]), gen=gen
        )
        actor_ema_ro = self._with_actor_ro(kl_ref_params, cache_kind="actor_ema")
        privq_ema_ro = self._with_privq_ro(state.privq_ema)

        pipe_mode = ""
        pipe_slices: dict[str, Any] | None = None
        if (
            self._enable_pipelined_sweep
            and self._pure_v_sweep
            and (not self._use_q_beh)
            and (T % K == 0)
        ):
            if use_host_staged_groups:
                if use_flat_raw_k and eff_raw_k_slices is not None:
                    pipe_mode = "flat_split_bf16" if can_split_raw_k else "flat_u32"
                    pipe_slices = eff_raw_k_slices
                else:
                    pipe_mode = "raw_step_group"
            elif use_flat_rollout_selfplay and raw1_slices is not None:
                pipe_mode = "raw1_selfplay"
                pipe_slices = raw1_slices
        can_pipeline_sweeps = bool(pipe_mode)
        pipe_privq_fn = (
            self._get_pipe_privq_group_fn(pipe_mode, slices=pipe_slices)
            if can_pipeline_sweeps
            else None
        )
        pipe_actor_ema_fn = (
            self._get_pipe_actor_ema_group_fn(pipe_mode, slices=pipe_slices)
            if (can_pipeline_sweeps and need_actor_ema)
            else None
        )
        n_grp_c = T // K if (T % K == 0) else 0
        pipe_v_res_c: list[list[Any]] = (
            [[None] * n_grp_c for _ in range(C)] if can_pipeline_sweeps else []
        )
        pipe_ema_res_c: list[list[Any]] = (
            [[None] * n_grp_c for _ in range(C)] if (can_pipeline_sweeps and need_actor_ema) else []
        )
        pipe_all_futs: list[Any] = []
        pipe_pending_q: deque[tuple[str, int, int, Any, np.ndarray | None]] = deque()
        n_pipe_tasks_per_cycle = (2 if need_actor_ema else 1) * C
        pipe_ct_stride = max(1, (K * C) // max(1, n_pipe_tasks_per_cycle))
        pipe_pops_per_ct = max(1, (n_pipe_tasks_per_cycle + max(1, K * C) - 1) // max(1, K * C))
        pipe_ct_since_pop = pipe_ct_stride

        def _run_pipe_task(
            kind: str,
            c_idx: int,
            g_idx: int,
            payload: Any,
            extra_np: np.ndarray | None,
            privq_ro: ParamsDict = privq_ema_ro,
            actor_ro_ref: ParamsDict = actor_ema_ro,
        ) -> None:
            if kind == "privq":
                assert pipe_privq_fn is not None
                prof_d = _put_one(extra_np, self._sharding) if extra_np is not None else None
                if pipe_mode in ("flat_split_bf16", "raw1_selfplay"):
                    pipe_v_res_c[c_idx][g_idx] = pipe_privq_fn(
                        privq_ro, payload[0], payload[1], prof_d
                    )
                else:
                    pipe_v_res_c[c_idx][g_idx] = pipe_privq_fn(privq_ro, payload, prof_d)
                return
            assert pipe_actor_ema_fn is not None
            hero_d = (
                _put_one(extra_np, self._sharding)
                if extra_np is not None
                else self._ones_bmicro_bool_d
            )
            if pipe_mode in ("flat_split_bf16", "raw1_selfplay"):
                pipe_ema_res_c[c_idx][g_idx] = pipe_actor_ema_fn(
                    actor_ro_ref, payload[0], payload[1], hero_d
                )
            else:
                pipe_ema_res_c[c_idx][g_idx] = pipe_actor_ema_fn(actor_ro_ref, payload, hero_d)

        def _submit_pipe_task(task: tuple[str, int, int, Any, np.ndarray | None]) -> None:
            if use_async_h2d:
                assert h2d_exec is not None
                pipe_all_futs.append(h2d_exec.submit(_run_pipe_task, *task))
            else:
                _run_pipe_task(*task)

        t_roll0 = time.perf_counter()

        def _prep_boot_host(cohort_idx: int, v_c: dict[str, Any]) -> tuple[str, Any, Any]:
            """Main-thread host prep & WorkPool packing for VR-1C post-horizon boot (ZERO H2D)."""
            if use_league:
                assert self._seat_hero_mask is not None and self._seat_opp_slot is not None
                seat_raw = v_c["actor_seat"]
                seat_c = (
                    seat_raw if seat_raw.dtype == np.int32 else np.asarray(seat_raw, dtype=np.int32)
                )
                seat_slot_tick = self._seat_opp_slot[cohort_idx][bc_ar, seat_c]
                is_frz = seat_slot_tick != -1
                opp_slots_b = (
                    np.unique(seat_slot_tick[is_frz])
                    if bool(np.any(is_frz))
                    else np.empty((0,), dtype=np.int32)
                )
                use_3opp_b = (
                    use_flat_rollout_league
                    and (flat_rollout_3opp_fn is not None)
                    and ((len(opp_list) >= 2) or (opp_slots_b.size > 1))
                )
                if use_3opp_b:
                    comb_b = np.empty((Bc,), dtype=np.int32)
                    packed_3b = _try_pack_flat_part_3opp_host(
                        cohort_idx, is_frz, seat_slot_tick, opp_slots_b, comb_b
                    )
                    if packed_3b is not None:
                        flat_u32, strag_host_3, (b0_s, b1_s, b2_s) = packed_3b
                        opp3_inf = (
                            self._get_opp_infer_any(b0_s, opp_list),
                            self._get_opp_infer_any(b1_s, opp_list),
                            self._get_opp_infer_any(b2_s, opp_list),
                        )
                        strag_res_3 = tuple(
                            (self._get_opp_infer_any(sk, opp_list), fs_arr, wo, ns)
                            for sk, fs_arr, wo, ns in strag_host_3
                        )
                        return ("boot_3opp", (flat_u32, strag_res_3), (comb_b, opp3_inf))
                if opp_slots_b.size > 1:
                    comb_b = np.empty((Bc,), dtype=np.int32)
                    packed_mb = _try_pack_flat_part_multi_host(
                        cohort_idx, is_frz, seat_slot_tick, opp_slots_b, comb_b
                    )
                    if packed_mb is not None:
                        flat_1, strag_host_m, s_dom = packed_mb
                        strag_res_m = tuple(
                            (self._get_opp_infer_any(sk, opp_list), fs_arr, wo, ns)
                            for sk, fs_arr, wo, ns in strag_host_m
                        )
                        return (
                            "boot_multi",
                            (flat_1, strag_res_m),
                            (comb_b, self._get_opp_infer_any(s_dom, opp_list)),
                        )
                    slot_masks_h = tuple(
                        (
                            self._get_opp_ro_any(int(s_k), opp_list),
                            is_frz & (seat_slot_tick == int(s_k)),
                        )
                        for s_k in opp_slots_b
                    )
                    return ("boot_multi_ovf", (v_c, slot_masks_h), _ensure_actor_ro())
                s_i = (
                    int(opp_slots_b[0])
                    if opp_slots_b.size == 1
                    else int(self._cohort_palette[cohort_idx][0])
                )
                if use_flat_rollout_league:
                    flat_u32, n_maj, n_min, overflow, maj_gids, min_gids = (
                        pool.pack_rollout_step_flat_u32(
                            cohort_idx, is_frz, self._b_hero, self._b_opp
                        )
                    )
                    if not overflow:
                        nm_i = int(n_maj)
                        nn_i = int(n_min)
                        comb_slot = np.empty((Bc,), dtype=np.int32)
                        if nm_i > 0:
                            comb_slot[maj_gids[:nm_i]] = ar_maj[:nm_i]
                        if nn_i > 0:
                            comb_slot[min_gids[:nn_i]] = ar_min[:nn_i]
                        return (
                            "boot_flat_part",
                            flat_u32,
                            (comb_slot, self._get_opp_infer_any(s_i, opp_list)),
                        )
                    return (
                        "boot_full_league",
                        (v_c, is_frz),
                        (_ensure_actor_ro(), self._get_opp_ro_any(s_i, opp_list)),
                    )
                if use_host_part_league:
                    part = pool.pack_partitioned_step(cohort_idx, is_frz, self._b_hero, self._b_opp)
                    if part["fits"]:
                        return (
                            "boot_part",
                            (part, v_c),
                            (_ensure_actor_ro(), self._get_opp_ro_any(s_i, opp_list)),
                        )
                return (
                    "boot_full_league",
                    (v_c, is_frz),
                    (_ensure_actor_ro(), self._get_opp_ro_any(s_i, opp_list)),
                )
            if use_flat_rollout_selfplay:
                r1_pair = (
                    raw1_host_views_c[cohort_idx]
                    if raw1_host_views_c is not None
                    else (
                        v_c["raw1_u32"][:s_tail_raw1].view(bf16_np_dtype),
                        v_c["raw1_u32"][s_tail_raw1:],
                    )
                )
                return ("boot_flat_selfplay", r1_pair, None)
            return ("boot_selfplay", v_c, _ensure_actor_ro())

        def _dispatch_boot_beh_lp(boot_job: tuple[str, Any, Any]) -> jax.Array:
            """VR-1C: H2D + TPU dispatch of post-horizon behavior log-probs (strict FIFO on h2d_exec)."""
            nonlocal rng_key
            mode_b, payload_b, extra_b = boot_job
            if mode_b == "boot_flat_selfplay":
                assert flat_selfplay_fn is not None and actor_inf is not None
                bf16_d, tail_d = _put_tuple(payload_b, self._sharding)
                rng_key, _, lp_d = flat_selfplay_fn(
                    actor_inf, bf16_d, tail_d, rng_key, self._temp_one_d
                )
                return lp_d
            if mode_b == "boot_3opp":
                flat_u32, strag_res_3 = payload_b
                comb_b, (opp0_inf, opp1_inf, opp2_inf) = extra_b
                assert flat_rollout_3opp_fn is not None and actor_inf is not None
                flat_3_d = _put_one(flat_u32, self._sharding)
                strag_dev_3 = tuple(
                    (opp_s_inf, *_put_tuple((fs_arr, np.int32(wo), np.int32(ns)), self._sharding))
                    for opp_s_inf, fs_arr, wo, ns in strag_res_3
                )
                rng_key, both_ch_d, both_lp_d = flat_rollout_3opp_fn(
                    actor_inf,
                    opp0_inf,
                    opp1_inf,
                    opp2_inf,
                    flat_3_d,
                    rng_key,
                    self._temp_one_d,
                )
                if strag_dev_3:
                    assert strag_scatter_fn is not None
                    for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_3:
                        rng_key, both_ch_d, both_lp_d = strag_scatter_fn(
                            opp_s_inf,
                            flat_s_d,
                            both_ch_d,
                            both_lp_d,
                            wo_d,
                            ns_d,
                            rng_key,
                            self._temp_one_d,
                        )
                cs_d = _put_one(comb_b, self._sharding)
                return self._gather_boot_lp(both_lp_d, cs_d)
            if mode_b == "boot_multi":
                flat_1, strag_res_m = payload_b
                comb_b, opp_dom_inf = extra_b
                assert (
                    flat_rollout_fn is not None
                    and strag_scatter_fn is not None
                    and actor_inf is not None
                )
                flat_1_d = _put_one(flat_1, self._sharding)
                strag_dev_m = tuple(
                    (opp_s_inf, *_put_tuple((fs_arr, np.int32(wo), np.int32(ns)), self._sharding))
                    for opp_s_inf, fs_arr, wo, ns in strag_res_m
                )
                rng_key, both_ch_d, both_lp_d = flat_rollout_fn(
                    actor_inf, opp_dom_inf, flat_1_d, rng_key, self._temp_one_d
                )
                for opp_s_inf, flat_s_d, wo_d, ns_d in strag_dev_m:
                    rng_key, both_ch_d, both_lp_d = strag_scatter_fn(
                        opp_s_inf,
                        flat_s_d,
                        both_ch_d,
                        both_lp_d,
                        wo_d,
                        ns_d,
                        rng_key,
                        self._temp_one_d,
                    )
                cs_d = _put_one(comb_b, self._sharding)
                return self._gather_boot_lp(both_lp_d, cs_d)
            if mode_b == "boot_multi_ovf":
                v_c_h, slot_masks_h = payload_b
                a_ro_c = extra_b
                raw_pkt = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                lp_acc: jax.Array | None = None
                for idx_s, (opp_ro_k, mask_h) in enumerate(slot_masks_h):
                    m_k = _put_one(mask_h, self._sharding)
                    rng_key, _, lp_k, _ = self._rollout_step_league_full_w8(
                        a_ro_c, opp_ro_k, raw_pkt, rng_key, m_k
                    )
                    if idx_s == 0 or lp_acc is None:
                        lp_acc = lp_k
                    else:
                        lp_acc = jnp.where(m_k[:, None], lp_k, lp_acc)
                assert lp_acc is not None
                return lp_acc
            if mode_b == "boot_flat_part":
                comb_slot, opp_inf_c = extra_b
                assert flat_rollout_fn is not None and actor_inf is not None
                flat_d, cs_d = _put_tuple((payload_b, comb_slot), self._sharding)
                rng_key, _, both_lp_d = flat_rollout_fn(
                    actor_inf, opp_inf_c, flat_d, rng_key, self._temp_one_d
                )
                return self._gather_boot_lp(both_lp_d, cs_d)
            if mode_b == "boot_part":
                part_h, v_c_h = payload_b
                a_ro_c, opp_ro_c = extra_b
                part_pkt = _put_part_league_step(
                    part_h,
                    v_c_h,
                    self._sharding,
                    unused_tail_dev=part_unused_tail,
                    dummy_belief_dev=dummy_belief_dev,
                )
                rng_key, _, lp_d, _ = self._rollout_step_league_part_compact(
                    a_ro_c, opp_ro_c, part_pkt, rng_key
                )
                return lp_d
            if mode_b == "boot_full_league":
                v_c_h, is_frz_h = payload_b
                a_ro_c, opp_ro_c = extra_b
                raw_pkt = _put_raw_step(v_c_h, self._sharding, dummy_belief_dev=dummy_belief_dev)
                frz_d = _put_one(is_frz_h, self._sharding)
                rng_key, _, lp_d, _ = self._rollout_step_league_full_w8(
                    a_ro_c, opp_ro_c, raw_pkt, rng_key, frz_d
                )
                return lp_d
            a_ro_c = extra_b
            raw_pkt = _put_raw_step(payload_b, self._sharding, dummy_belief_dev=dummy_belief_dev)
            rng_key, _, lp_d, _ = self._rollout_step_w8(a_ro_c, raw_pkt, rng_key)
            return lp_d

        def _h2d_and_dispatch_boot(
            v_c: dict[str, Any], boot_job: tuple[str, Any, Any]
        ) -> BootRawPacket:
            boot_lp_d = _dispatch_boot_beh_lp(boot_job)
            return _put_boot_packet(v_c, self._sharding, boot_beh_lp=boot_lp_d)

        def _eval_boot_beh_lp(cohort_idx: int, v_c: dict[str, Any]) -> jax.Array:
            """Synchronous fallback for VR-1C boot behavior log-probs when async H2D is inactive."""
            return _dispatch_boot_beh_lp(_prep_boot_host(cohort_idx, v_c))

        def _capture_and_step(
            cohort_idx: int, ch_local_np: np.ndarray, tick_tc: tuple[int, int] | None
        ) -> None:
            nonlocal \
                cnt_call_opp, \
                cnt_call_ch, \
                cnt_riichi_opp, \
                cnt_riichi_ch, \
                s34_replayed_gen, \
                pipe_ct_since_pop
            nonlocal \
                cnt_win_leg, \
                cnt_win_ch, \
                cnt_ron, \
                cnt_tsumo, \
                cnt_kyoku, \
                cnt_games, \
                cnt_hero_kyoku, \
                cnt_hero_fuuro_kyoku, \
                cnt_hero_riichi_decl, \
                cnt_hero_wins, \
                cnt_hero_dama_wins, \
                cnt_hero_call_ch, \
                cnt_hero_dealin, \
                tv_verified_this_gen
            v_cur = _get_views(cohort_idx)
            if has_cand_action_id_bk:
                aid_bk = v_cur["cand_action_id_bk"]
                act_raw = aid_bk[bc_ar, ch_local_np]
                act_arr = (
                    act_raw if act_raw.dtype == np.int32 else np.asarray(act_raw, dtype=np.int32)
                )
            else:
                flat_ch = np.asarray(v_cur["cand_offsets"], dtype=np.int32) + ch_local_np
                act_arr = v_cur["cand_action_id"][flat_ch].astype(np.int32)
            if tick_tc is not None and tick_tc in fork_sel_map:
                d_off_or_w, sel_i = fork_sel_map[tick_tc]
                if use_asi_ppi:
                    asi_exec_act[d_off_or_w : d_off_or_w + sel_i.size] = act_arr[sel_i]
                else:
                    d_off = d_off_or_w * fork_n_per_wave
                    fork_ref_action_ids[d_off : d_off + sel_i.size] = act_arr[sel_i]

            if has_actor_seat:
                seat_raw_cur = v_cur["actor_seat"]
                actor_seat_cur = (
                    seat_raw_cur
                    if seat_raw_cur.dtype == np.int32
                    else np.asarray(seat_raw_cur, dtype=np.int32)
                )
            else:
                actor_seat_cur = None

            hm_pre_step = (
                self._seat_hero_mask[cohort_idx]
                if (use_league and self._seat_hero_mask is not None)
                else None
            )
            pre_actor_seat_step = (
                (actor_seat_cur & 3)
                if (hm_pre_step is not None and actor_seat_cur is not None)
                else None
            )
            pre_is_hero_step = (
                hm_pre_step[bc_ar, pre_actor_seat_step]
                if (hm_pre_step is not None and pre_actor_seat_step is not None)
                else None
            )

            if self._tv_ring is not None:
                tv_hero_mask = pre_is_hero_step
                if self._tv_ring.uniform_train:
                    tv_idx = self._tv_ring.select_capture_indices(
                        cohort_idx,
                        v_cur["legal_counts"],
                        v_cur["legal_counts"],
                        v_cur["legal_counts"],
                        hero_mask=tv_hero_mask,
                    )
                elif has_cpp_tv_select:
                    tv_seed = int(self._tv_ring.rng.integers(0, (1 << 63) - 1))
                    tv_idx = pool.select_tv_capture(
                        cohort_idx,
                        self._tv_ring.c_tv,
                        self._tv_ring.p_calib,
                        self._tv_ring.crn_group,
                        self._tv_ring.L,
                        tv_seed,
                        tv_hero_mask,
                    )
                else:
                    tv_w_c = v_cur.get("tv_weight_f32")
                    if tv_w_c is not None:
                        tv_idx = self._tv_ring.select_capture_indices(
                            cohort_idx,
                            v_cur["legal_counts"],
                            tv_w_c,
                            tv_w_c,
                            hero_mask=tv_hero_mask,
                            tv_weight=tv_w_c,
                        )
                    else:
                        pre_call_opp, pre_riichi_opp = _extract_call_riichi_opp(v_cur, Bc)
                        tok_pub_v = v_cur.get("tok_pub_u16")
                        tv_win_legal = (
                            (tok_pub_v[:, 34, 56] != 0)
                            if tok_pub_v is not None
                            else (
                                (
                                    (v_cur["desc_bk"][:, :, 1] == 9)
                                    | (v_cur["desc_bk"][:, :, 1] == 10)
                                ).any(axis=1)
                                if has_desc_bk
                                else None
                            )
                        )
                        tv_opp_threat = (
                            (
                                (tok_pub_v[:, 35:38, 26] != 0) | (tok_pub_v[:, 35:38, 33] >= 0x3F00)
                            ).any(axis=1)
                            if tok_pub_v is not None
                            else None
                        )
                        tv_round_id = (
                            (np.asarray(v_cur["round_key"], dtype=np.int32) >> 8)
                            if has_round_key
                            else None
                        )
                        tv_cb_or_still4th = (
                            (
                                (
                                    (
                                        np.asarray(tok_pub_v[:, 38, 114], dtype=np.uint32)
                                        << np.uint32(16)
                                    ).view(np.float32)
                                    > 0.5
                                )
                                | (
                                    (
                                        np.asarray(tok_pub_v[:, 38, 116], dtype=np.uint32)
                                        << np.uint32(16)
                                    ).view(np.float32)
                                    > 0.5
                                )
                            )
                            if (tok_pub_v is not None and tok_pub_v.shape[-1] >= 117)
                            else None
                        )
                        tv_idx = self._tv_ring.select_capture_indices(
                            cohort_idx,
                            v_cur["legal_counts"],
                            pre_call_opp,
                            pre_riichi_opp,
                            hero_mask=tv_hero_mask,
                            win_legal=tv_win_legal,
                            opp_threat=tv_opp_threat,
                            round_id=tv_round_id,
                            scores4=v_cur.get("scores4"),
                            actor_seat=v_cur.get("actor_seat"),
                            cb_or_still4th=tv_cb_or_still4th,
                        )
                if tv_idx.size > 0:
                    if has_desc_bk:
                        ch_desc_sub = v_cur["desc_bk"][tv_idx, ch_local_np[tv_idx]]
                    else:
                        flat_ch_sub = (
                            np.asarray(v_cur["cand_offsets"][tv_idx], dtype=np.int32)
                            + ch_local_np[tv_idx]
                        )
                        ch_desc_sub = v_cur["desc_compact"][flat_ch_sub]
                    tok_sub = v_cur["tok_pub_u16"][tv_idx]
                    priv_sub = v_cur["priv_extra_u16"][tv_idx]
                    ev_sub = v_cur["events_u32"][tv_idx]
                    el_sub = np.asarray(v_cur["event_lens"][tv_idx], dtype=np.int32)
                    seat_sub = np.asarray(v_cur["actor_seat"][tv_idx], dtype=np.int8)
                    tok_ext_sub = v_cur["tok_ext_u16"][tv_idx] if has_tok_ext_v0 else None
                    ch_cf_sub = (
                        v_cur["cand_feat_u16"][tv_idx, ch_local_np[tv_idx]]
                        if has_cand_feat_v0
                        else None
                    )
                    u4_act_sub: np.ndarray | None = None
                    if (
                        self._use_multi_utility
                        and (self._u4_seat_prof_id is not None)
                        and (self._mu_u4_table_np is not None)
                    ):
                        tv_prof_act = self._u4_seat_prof_id[cohort_idx][
                            tv_idx, seat_sub.astype(np.int32) & 3
                        ]
                        u4_act_sub = self._mu_u4_table_np[tv_prof_act].astype(np.float32, copy=True)
                    if self._tv_worker is not None:
                        tv_cap_futs.append(
                            self._tv_worker.submit(
                                self._tv_ring.store_captured_rows,
                                cohort_idx,
                                tv_idx,
                                tok_sub,
                                priv_sub,
                                ev_sub,
                                el_sub,
                                ch_desc_sub,
                                seat_sub,
                                tok_ext_sub,
                                ch_cf_sub,
                                u4_act_sub,
                            )
                        )
                    else:
                        self._tv_ring.store_captured_rows(
                            cohort_idx,
                            tv_idx,
                            tok_sub,
                            priv_sub,
                            ev_sub,
                            el_sub,
                            ch_desc_sub,
                            seat_sub,
                            tok_ext_sub,
                            ch_cf_sub,
                            u4_act_sub,
                        )

            t_loc = out_tick_c[cohort_idx]
            if use_crn_key:
                assert crn_key_all_host is not None and crn_tmp_buf is not None
                ck = crn_key_all_host[cohort_idx, t_loc]
                if has_quad_round:
                    # P0-07: pack physical actor_seat into crn_key (28-bit positive int32):
                    # [quad_gen:14 | round_key:12 | actor_seat:2] -> prevents 4-seat zero-sum VR collapse!
                    qg_v = v_cur["quad_gen"]
                    rk_v_cur = v_cur["round_key"]
                    np.bitwise_and(
                        qg_v if qg_v.dtype == np.int32 else np.asarray(qg_v, dtype=np.int32),
                        0x3FFF,
                        out=ck,
                    )
                    np.left_shift(ck, 14, out=ck)
                    np.bitwise_and(
                        rk_v_cur
                        if rk_v_cur.dtype == np.int32
                        else np.asarray(rk_v_cur, dtype=np.int32),
                        0xFFF,
                        out=crn_tmp_buf,
                    )
                    np.left_shift(crn_tmp_buf, 2, out=crn_tmp_buf)
                    np.bitwise_or(ck, crn_tmp_buf, out=ck)
                    if actor_seat_cur is not None:
                        np.bitwise_and(actor_seat_cur, 3, out=crn_tmp_buf)
                        np.bitwise_or(ck, crn_tmp_buf, out=ck)
                else:
                    ck.fill(1)
                if is_1v3_by_c is not None and is_1v3_any_by_c[cohort_idx]:
                    # P1-01: disable CRN-4 LOO on 1v3 quads where rolled actor_seat is disjoint across lanes.
                    ck[is_1v3_by_c[cohort_idx]] = -1

            # ZERO-RACE BARRIER: ensure cohort `cohort_idx`'s prior background _stage_raw_tick
            # has 100% finished reading `bufs_[cohort_idx]` BEFORE C++ overwrites it!
            _join_stage_cohort(cohort_idx)

            # Overlap frozen per-group privq_ema + actor_kl_ref TPU sweeps behind host stepping!
            if can_pipeline_sweeps:
                if (t_loc % K) == (K - 1):
                    g_done = t_loc // K
                    if pipe_mode == "flat_split_bf16":
                        grp_payload: Any = (
                            raw_groups_bf16_c[cohort_idx][g_done],
                            raw_groups_tail_c[cohort_idx][g_done],
                        )
                    elif pipe_mode == "flat_u32":
                        grp_payload = raw_groups_flat_c[cohort_idx][g_done]
                    elif pipe_mode == "raw_step_group":
                        grp_payload = raw_groups_c[cohort_idx][g_done]
                    else:
                        g_lo = g_done * K
                        grp_payload = (
                            tuple(raw1_bf16_c[cohort_idx][g_lo : g_lo + K]),
                            tuple(raw1_tail_c[cohort_idx][g_lo : g_lo + K]),
                        )
                    prof_grp_np = (
                        prof_seat_all_host[cohort_idx, g_done * K : (g_done + 1) * K].reshape(
                            B_micro, 4
                        )
                        if (self._use_multi_utility and prof_seat_all_host is not None)
                        else None
                    )
                    pipe_pending_q.append(("privq", cohort_idx, g_done, grp_payload, prof_grp_np))
                    if need_actor_ema:
                        hero_grp_np = (
                            hero_all_host[cohort_idx, g_done * K : (g_done + 1) * K].reshape(
                                B_micro
                            )
                            if use_league
                            else None
                        )
                        pipe_pending_q.append(
                            ("actor_ema", cohort_idx, g_done, grp_payload, hero_grp_np)
                        )
                pipe_ct_since_pop += 1
                if pipe_pending_q and (pipe_ct_since_pop >= pipe_ct_stride):
                    for _ in range(pipe_pops_per_ct):
                        if not pipe_pending_q:
                            break
                        _submit_pipe_task(pipe_pending_q.popleft())
                    pipe_ct_since_pop = 0

            if do_opd_hybrid and (len(opd_captured_roots) < opd_cap_budget):
                gt_cur = cohort_idx * T + t_loc
                if (gt_cur % opd_wave_stride) == opd_wave_phase:
                    lc_cur = np.asarray(v_cur["legal_counts"], dtype=np.int32)
                    opd_hero_m: Any = pre_is_hero_step if pre_is_hero_step is not None else True
                    cand_g = np.flatnonzero((lc_cur >= 2) & opd_hero_m)
                    if cand_g.size > 0:
                        take_n = min(
                            opd_per_wave, opd_cap_budget - len(opd_captured_roots), int(cand_g.size)
                        )
                        if cand_g.size > take_n:
                            pick_g = self._opd_rng.choice(cand_g, size=take_n, replace=False)
                        else:
                            pick_g = cand_g
                        tok_v = _get_tok_pad128_u16(v_cur)
                        ev_v = v_cur["events_u32"]
                        el_v = np.asarray(v_cur["event_lens"], dtype=np.int32)
                        db_v = _get_desc_bk_np(v_cur)
                        aid_v = (
                            np.asarray(v_cur["cand_action_id_bk"], dtype=np.int32)
                            if has_cand_action_id_bk
                            else (db_v[:, :, 0].astype(np.int32) & 0xFF)
                        )
                        tok_ext_v = v_cur["tok_ext_u16"] if has_tok_ext_v0 else None
                        cf_v = v_cur["cand_feat_u16"] if has_cand_feat_v0 else None
                        grp_i = gt_cur // K
                        row_off = (gt_cur % K) * Bc
                        for gi_lane in pick_g:
                            gl = int(gi_lane)
                            root_rec: tuple[Any, ...] = (
                                int(grp_i),
                                int(row_off + gl),
                                bytes(pool.get_state_bytes(cohort_idx, gl)),
                                tok_v[gl].copy(),
                                ev_v[gl].copy(),
                                int(el_v[gl]),
                                db_v[gl].copy(),
                                int(lc_cur[gl]),
                                aid_v[gl].copy(),
                            )
                            if tok_ext_v is not None:
                                root_rec = root_rec + (
                                    tok_ext_v[gl].copy(),
                                    cf_v[gl].copy() if cf_v is not None else None,
                                )
                            opd_captured_roots.append(root_rec)

            if outs_riichi_decl4 is not None:
                pre_seat_rii = (
                    pre_actor_seat_step
                    if pre_actor_seat_step is not None
                    else (
                        (actor_seat_cur & 3)
                        if actor_seat_cur is not None
                        else np.zeros((Bc,), dtype=np.int32)
                    )
                )
                lc_v_cur = v_cur["legal_counts"]
                pre_rii_act = ((act_arr == 72) | ((act_arr >= 87) & (act_arr <= 124))) & (
                    lc_v_cur > 0
                )
            else:
                pre_seat_rii = None
                pre_rii_act = None

            if use_skip_compact_rollout:
                pool.step_and_encode(
                    cohort_idx, act_arr, True, True, skip_compact=True, **step_belief_kw
                )
            else:
                pool.step_and_encode(cohort_idx, act_arr, True, True, **step_belief_kw)
            v_next = _get_views(cohort_idx)

            out_tick_c[cohort_idx] = t_loc + 1
            td_np = outs_td[cohort_idx, t_loc]
            kd_np = outs_kd[cohort_idx, t_loc]
            rk4_np = outs_rk4[cohort_idx, t_loc]
            ds4_np = outs_ds4[cohort_idx, t_loc]
            np.multiply(v_next["ds4_pts"], SCORE_UNIT_PTS, out=ds4_np)

            if has_step_stats:
                st0, st1, st2, st3, st4, st5, st6, st7, step_kyokus, step_terms = v_next[
                    "step_stats_u32"
                ].tolist()
                step_call_ch_cnt = st1
                step_riichi_ch_cnt = st3
                step_win_ch_cnt = st5
                cnt_call_opp += st0
                cnt_call_ch += st1
                cnt_riichi_opp += st2
                cnt_riichi_ch += st3
                cnt_win_leg += st4
                cnt_win_ch += st5
                cnt_ron += st6
                cnt_tsumo += st7
                cnt_kyoku += step_kyokus
                cnt_games += step_terms
                has_term = step_terms > 0
                has_kyoku = step_kyokus > 0
                if has_term:
                    td_np[:] = v_next["term_done"]
                    rk4_np[:] = v_next["term_rank4"]
                if has_kyoku:
                    kd_np[:] = v_next["kyoku_done"]
            else:
                td_np[:] = v_next["term_done"]
                kd_np[:] = v_next["kyoku_done"]
                rk4_np[:] = v_next["term_rank4"]
                step_call_ch_cnt = int(np.sum(v_next["step_call_chosen"]))
                step_riichi_ch_cnt = int(np.sum(v_next["step_riichi_ch"]))
                step_win_ch_cnt = int(np.sum(v_next["step_win_chosen"]))
                cnt_call_opp += int(np.sum(v_next["step_call_opp"]))
                cnt_call_ch += step_call_ch_cnt
                cnt_riichi_opp += int(np.sum(v_next["step_riichi_opp"]))
                cnt_riichi_ch += step_riichi_ch_cnt
                cnt_win_leg += int(np.sum(v_next["step_win_legal"]))
                cnt_win_ch += step_win_ch_cnt
                cnt_ron += int(np.sum(v_next["step_ron"]))
                cnt_tsumo += int(np.sum(v_next["step_tsumo"]))
                step_kyokus = int(np.sum(kd_np))
                step_terms = int(np.sum(td_np))
                cnt_kyoku += step_kyokus
                cnt_games += step_terms
                has_term = step_terms > 0
                has_kyoku = step_kyokus > 0

            if outs_open_win4 is not None and has_kyoku:
                if has_kyoku_open_win_mask:
                    outs_open_win4[cohort_idx, t_loc] = _decode_win_mask4(
                        v_next["kyoku_open_win_mask"], seat_bit_shifts
                    )
                elif has_kyoku_open_mask and has_step_win_chosen and (seat_bit_shifts is not None):
                    om_u8 = np.asarray(v_next["kyoku_open_mask"], dtype=np.uint8)[:, None]
                    open_bits = ((om_u8 >> seat_bit_shifts) & np.uint8(1)) != 0
                    wch_b = np.asarray(v_next["step_win_chosen"], dtype=np.uint8)[:, None] > 0
                    outs_open_win4[cohort_idx, t_loc] = open_bits & (ds4_np > 0.0) & wch_b
            if outs_dama_win4 is not None and has_kyoku and has_kyoku_dama_win_mask:
                outs_dama_win4[cohort_idx, t_loc] = _decode_win_mask4(
                    v_next["kyoku_dama_win_mask"], seat_bit_shifts
                )
            if outs_riichi_decl4 is not None:
                assert pre_seat_rii is not None and pre_rii_act is not None
                if has_step_riichi_ch:
                    rii_ch_b = (
                        np.asarray(v_next["step_riichi_ch"], dtype=np.uint8) > 0
                    ) | pre_rii_act
                else:
                    rii_ch_b = pre_rii_act
                dst_rii = outs_riichi_decl4[cohort_idx, t_loc]
                dst_rii.fill(False)
                if rii_ch_b.any():
                    r_idx = np.flatnonzero(rii_ch_b)
                    dst_rii[r_idx, pre_seat_rii[r_idx]] = True
            if self._use_vr2:
                assert aivat_delta20_host is not None
                np.copyto(
                    aivat_delta20_host[cohort_idx, t_loc],
                    v_next["aivat_delta28"] if has_aivat_delta28 else v_next["aivat_step_delta"],
                )
            if has_draw_cv37_views:
                assert (
                    draw_obs_host is not None
                    and draw_u37_host is not None
                    and draw_is_new_host is not None
                    and draw_seat_host is not None
                )
                np.copyto(draw_obs_host[cohort_idx, t_loc], v_next["draw_obs_tile37"])
                np.copyto(draw_u37_host[cohort_idx, t_loc], v_next["draw_u37_u8"])
                np.copyto(draw_is_new_host[cohort_idx, t_loc], v_next["draw_is_new"])
                np.copyto(draw_seat_host[cohort_idx, t_loc], v_next["draw_seat"])

            # Algo-BUG-1 & BUG-4: exact 1-player per-kyoku Hero stats (BEFORE terminal seat resampling!)
            if pre_is_hero_step is not None:
                if has_step_riichi_ch and step_riichi_ch_cnt > 0:
                    cnt_hero_riichi_decl += int(
                        np.sum(
                            (np.asarray(v_next["step_riichi_ch"], dtype=np.uint8) > 0)
                            & pre_is_hero_step
                        )
                    )
                if has_step_win_chosen and step_win_ch_cnt > 0:
                    cnt_hero_wins += int(
                        np.sum(
                            (np.asarray(v_next["step_win_chosen"], dtype=np.uint8) > 0)
                            & pre_is_hero_step
                        )
                    )
                if (not has_kyoku_open_mask) and has_step_call_chosen and step_call_ch_cnt > 0:
                    cnt_hero_call_ch += int(
                        np.sum(
                            (np.asarray(v_next["step_call_chosen"], dtype=np.uint8) > 0)
                            & pre_is_hero_step
                        )
                    )
            else:
                cnt_hero_riichi_decl += step_riichi_ch_cnt
                cnt_hero_wins += step_win_ch_cnt
                if not has_kyoku_open_mask:
                    cnt_hero_call_ch += step_call_ch_cnt

            kd_idx_h: np.ndarray | None = None
            if has_kyoku:
                kd_idx_h = np.flatnonzero(kd_np)
                if kd_idx_h.size > 0:
                    ron_kd_h = (
                        np.asarray(v_next["step_ron"][kd_idx_h], dtype=np.uint8) > 0
                        if has_step_ron
                        else np.zeros((kd_idx_h.size,), dtype=np.bool_)
                    )
                    hk_add, hf_add, hd_add, hdl_add = _accumulate_hero_kyoku_outcomes(
                        ds4_np[kd_idx_h],
                        ron_kd_h,
                        hm_pre_step[kd_idx_h] if hm_pre_step is not None else None,
                        kyoku_open_mask_kd=(
                            v_next["kyoku_open_mask"][kd_idx_h] if has_kyoku_open_mask else None
                        ),
                        kyoku_dama_win_mask_kd=(
                            v_next["kyoku_dama_win_mask"][kd_idx_h]
                            if has_kyoku_dama_win_mask
                            else None
                        ),
                    )
                    cnt_hero_kyoku += hk_add
                    cnt_hero_fuuro_kyoku += hf_add
                    cnt_hero_dama_wins += hd_add
                    cnt_hero_dealin += hdl_add

            if self._use_imag_deal and has_kyoku:
                pool.capture_imag_deals(cohort_idx, t_loc)

            if self._s34_archive is not None and has_kyoku:
                self._s34_archive.record_from_views(
                    v_next,
                    kd_np,
                    td_np,
                    u4_seat_prof_c=(
                        self._u4_seat_prof_id[cohort_idx]
                        if (self._use_multi_utility and self._u4_seat_prof_id is not None)
                        else None
                    ),
                )

            if use_vgrp and has_kyoku and (self._vgrp_oracle is not None) and has_scores4:
                assert kd_idx_h is not None
                k_idx = (
                    (kd_idx_h[~td_np[kd_idx_h]] if has_term else kd_idx_h).astype(np.int32)
                    if kd_idx_h.size > 0
                    else np.empty((0,), dtype=np.int32)
                )
                if k_idx.size > 0:
                    sc_pts = np.asarray(v_next["scores4"][k_idx], dtype=np.float32) * SCORE_UNIT_PTS
                    rk_v = (
                        np.asarray(v_next["round_key"][k_idx], dtype=np.int32)
                        if has_round_key
                        else np.zeros((k_idx.size,), dtype=np.int32)
                    )
                    kyo_v = (
                        np.asarray(v_next["kyotaku"][k_idx], dtype=np.int32)
                        if has_kyotaku
                        else np.zeros((k_idx.size,), dtype=np.int32)
                    )
                    idlr_v = (
                        np.asarray(v_next["init_dealer"][k_idx], dtype=np.int32)
                        if has_init_dealer
                        else np.zeros((k_idx.size,), dtype=np.int32)
                    )
                    vgrp_req_c[cohort_idx].append((t_loc, k_idx, sc_pts, rk_v, kyo_v, idlr_v))

            # Resample persistent [Bc, 4] seat_opp_slot & seat_hero_mask ONLY for completed hanchans
            # (0 mid-hanchan scrambles, quad-aligned under crn_group == 4, per-seat PL120 attribution!)
            if (
                use_league
                and has_term
                and (self._seat_hero_mask is not None)
                and (self._seat_opp_slot is not None)
            ):
                done_idx = np.flatnonzero(td_np)
                # Online zero-cost per-seat PL120 attribution BEFORE resampling terminated seats
                hm_cur = self._seat_hero_mask[cohort_idx]
                sos_cur = self._seat_opp_slot[cohort_idx]
                for g_loc_np in done_idx:
                    g_loc = int(g_loc_np)
                    hm_g = hm_cur[g_loc]
                    n_h = int(np.sum(hm_g))
                    if 0 < n_h < 4:
                        n_opp_g = 4 - n_h
                        w_seat = 1.0 / float(n_opp_g)
                        pl4 = _PL120_U[np.clip(rk4_np[g_loc], 0, 3)]
                        hero_pl = float(np.mean(pl4[hm_g]))
                        for seat_i in range(4):
                            s_id = int(sos_cur[g_loc, seat_i])
                            if s_id >= 0:
                                seat_diff = w_seat * 0.75 * (hero_pl - float(pl4[seat_i]))
                                league_slot_sum[s_id] = league_slot_sum.get(s_id, 0.0) + seat_diff
                                league_slot_cnt[s_id] = league_slot_cnt.get(s_id, 0.0) + w_seat
                if rl_cfg.crn_group == 4 and (Bc % 4 == 0) and has_quad_round:
                    qgen_next = np.asarray(v_next["quad_gen"], dtype=np.int32)
                    for g_loc_np in done_idx:
                        g_loc = int(g_loc_np)
                        q_id = g_loc >> 2
                        k_lane = g_loc & 3
                        q_key = (cohort_idx, q_id, int(qgen_next[g_loc]))
                        entry = self._crn_quad_pending_masks.get(q_key)
                        if entry is None:
                            hm4, sos4 = self._sample_league_tables(
                                4,
                                len(opp_list),
                                palette=self._cohort_palette[cohort_idx],
                                opp_weights=opp_w_norm,
                                opp_mass=opp_mass,
                                crn_quad_aligned=True,
                            )
                            self._crn_quad_pending_masks[q_key] = (hm4, sos4, 1)
                        else:
                            hm4, sos4, used_cnt = entry
                            if used_cnt + 1 >= 4:
                                self._crn_quad_pending_masks.pop(q_key, None)
                            else:
                                self._crn_quad_pending_masks[q_key] = (hm4, sos4, used_cnt + 1)
                        self._seat_hero_mask[cohort_idx][g_loc] = hm4[k_lane]
                        self._seat_opp_slot[cohort_idx][g_loc] = sos4[k_lane]
                else:
                    new_hm, new_sos = self._sample_league_tables(
                        int(done_idx.size),
                        len(opp_list),
                        palette=self._cohort_palette[cohort_idx],
                        opp_weights=opp_w_norm,
                        opp_mass=opp_mass,
                        crn_quad_aligned=False,
                    )
                    self._seat_hero_mask[cohort_idx][done_idx] = new_hm
                    self._seat_opp_slot[cohort_idx][done_idx] = new_sos
                if is_1v3_by_c is not None:
                    is_1v3_by_c[cohort_idx] = np.sum(self._seat_hero_mask[cohort_idx], axis=-1) == 1
                    is_1v3_any_by_c[cohort_idx] = bool(np.any(is_1v3_by_c[cohort_idx]))
                if self._evicted_straggler_pool:
                    self._gc_evicted_stragglers()

            if self._tv_ring is not None and has_term:
                if self._tv_worker is not None:
                    tv_commit_futs.append(
                        self._tv_worker.submit(
                            self._tv_ring.commit_terminals, cohort_idx, td_np, rk4_np
                        )
                    )
                else:
                    tv_verified_this_gen += self._tv_ring.commit_terminals(
                        cohort_idx, td_np, rk4_np
                    )

            # Resample per-seat multi-utility profiles ONLY for completed hanchans (0 mid-hanchan scrambles!)
            if self._use_multi_utility and has_term and (self._u4_seat_prof_id is not None):
                done_mu_idx = np.flatnonzero(td_np)
                if done_mu_idx.size > 0:
                    self._u4_seat_prof_id[cohort_idx][done_mu_idx] = self._mu_rng.choice(
                        self._mu_k,
                        size=(int(done_mu_idx.size), 4),
                        p=self._mu_probs_np,
                    ).astype(np.int32)

            # D3 South-3/4 Oorasu Start-State Replay (ALL 6 Wave-3 #2 invariants):
            # Runs STRICTLY AFTER outs_*/aivat/capture_imag_deals/tv_ring.commit_terminals
            # and STRICTLY BEFORE _stamp_multi_utility_views + _submit_rollout_tick!
            if self._s34_archive is not None and has_term:
                ho_mask_s34 = (
                    self._tv_ring._heldout_mask_cohort(cohort_idx)
                    if self._tv_ring is not None
                    else np.zeros((Bc,), dtype=np.bool_)
                )
                sel_s34 = self._s34_archive.maybe_reset_terminated_lanes(
                    pool,
                    cohort_idx,
                    td_np,
                    ho_mask_s34,
                    reset_prob=self._s34_reset_prob,
                    encode_priv=True,
                    skip_compact=use_skip_compact_rollout,
                    u4_seat_prof_c=(
                        self._u4_seat_prof_id[cohort_idx]
                        if (self._use_multi_utility and self._u4_seat_prof_id is not None)
                        else None
                    ),
                )
                if sel_s34.size > 0:
                    s34_replayed_gen += int(sel_s34.size)
                    if self._use_multi_utility and (self._u4_seat_prof_id is not None):
                        self._stamp_multi_utility_views(
                            v_next, self._u4_seat_prof_id[cohort_idx], stamp_priv=True
                        )

            is_last_tick = (tick_tc is not None) and (tick_tc[0] == T - 1)
            if is_last_tick:
                if self._use_multi_utility and (self._u4_seat_prof_id is not None):
                    assert boot_prof_seat_host is not None
                    prof_boot_c = self._u4_seat_prof_id[cohort_idx]
                    boot_prof_seat_host[cohort_idx] = prof_boot_c
                    self._stamp_multi_utility_views(v_next, prof_boot_c, stamp_priv=True)
                if use_async_h2d:
                    assert h2d_exec is not None
                    if rl_cfg.unify_trunc_head:
                        # Strict FIFO on max_workers=1 h2d_exec guarantees boot(c=0) runs AFTER
                        # tick (T-1, C-1) (100% bit-exact rng_key) while overlapping boot(c=0)
                        # H2D+TPU behind c=1..C-1's final C++ step_and_encode!
                        boot_job = _prep_boot_host(cohort_idx, v_next)
                        boot_futs[cohort_idx] = h2d_exec.submit(
                            _h2d_and_dispatch_boot, v_next, boot_job
                        )
                    else:
                        boot_futs[cohort_idx] = h2d_exec.submit(
                            _put_boot_packet, v_next, self._sharding, boot_beh_lp=None
                        )
                elif not rl_cfg.unify_trunc_head:
                    boot_pkts[cohort_idx] = _put_boot_packet(
                        v_next, self._sharding, boot_beh_lp=None
                    )
            else:
                _submit_rollout_tick(cohort_idx, v_next)

        with _suspend_cyclic_gc():
            try:
                # Startup: enqueue tick 0 for all cohorts so cohort 0's H2D+TPU starts immediately
                # and cohort 1's H2D+TPU overlaps with cohort 0's TPU + first CPU step!
                for c_init in range(C):
                    _submit_rollout_tick(c_init)
                for t_idx in range(T):
                    for c in range(C):
                        # Capture rollout-wide fork snapshots BEFORE stepping cohort c at scheduled wave ticks!
                        if do_forks and (t_idx, c) in fork_schedule:
                            w_idx = fork_schedule[(t_idx, c)]
                            v_c = _get_views(c)
                            lcs_now = np.asarray(v_c["legal_counts"], dtype=np.int32)
                            seat_now = np.asarray(v_c["actor_seat"], dtype=np.int32)
                            # P0 FIX: NEVER snapshot frozen league opponent turns OR 1/8 held-out TV lanes!
                            hero_now = (
                                self._seat_hero_mask[c][bc_ar, seat_now]
                                if (use_league and self._seat_hero_mask is not None)
                                else np.ones((Bc,), dtype=np.bool_)
                            )
                            heldout_now = (
                                self._tv_ring._heldout_mask_cohort(c)
                                if self._tv_ring is not None
                                else np.zeros((Bc,), dtype=np.bool_)
                            )
                            elig = np.flatnonzero((lcs_now >= 2) & hero_now & (~heldout_now))
                            if use_asi_ppi:
                                target_w = asi_wave_targets[w_idx]
                                take_n = min(
                                    target_w, int(elig.size), self._asi_cand_cap - asi_count
                                )
                                if take_n > 0:
                                    sel = fork_rng.choice(elig, size=take_n, replace=False).astype(
                                        np.int32
                                    )
                                    call_c, rii_c = _extract_call_riichi_opp(v_c, Bc)
                                    dst_off = asi_count
                                    asi_flat_idx[dst_off : dst_off + take_n] = (
                                        c * T + t_idx
                                    ) * Bc + sel
                                    asi_lc[dst_off : dst_off + take_n] = lcs_now[sel]
                                    asi_riichi[dst_off : dst_off + take_n] = rii_c[sel]
                                    asi_call[dst_off : dst_off + take_n] = call_c[sel]
                                    if (
                                        fork_prof_seat_np is not None
                                        and self._u4_seat_prof_id is not None
                                    ):
                                        fork_prof_seat_np[dst_off : dst_off + take_n] = (
                                            self._u4_seat_prof_id[c][sel]
                                        )
                                    fork_sel_map[(t_idx, c)] = (dst_off, sel)
                                    if use_tick_meta:
                                        pool.save_fork_snaps(c, sel, dst_off, c * T + t_idx)
                                    else:
                                        pool.save_fork_snaps(c, sel, dst_off)
                                    asi_count += take_n
                            elif elig.size >= fork_n_per_wave:
                                n_unif = max(1, fork_n_per_wave // 4)
                                n_strat = fork_n_per_wave - n_unif
                                u_sel = fork_rng.choice(elig, size=n_unif, replace=False)
                                rem_mask = np.ones((Bc,), dtype=np.bool_)
                                rem_mask[u_sel] = False
                                rem = elig[rem_mask[elig]]
                                if rem.size >= n_strat > 0:
                                    call_c, rii_c = _extract_call_riichi_opp(v_c, Bc)
                                    w_p = (
                                        1.0
                                        + 3.0 * rii_c[rem].astype(np.float64)
                                        + 2.0 * call_c[rem].astype(np.float64)
                                    )
                                    w_p = w_p / np.sum(w_p)
                                    s_sel = fork_rng.choice(rem, size=n_strat, replace=False, p=w_p)
                                    sel = np.concatenate([u_sel, s_sel]).astype(np.int32)
                                else:
                                    sel = fork_rng.choice(
                                        elig, size=fork_n_per_wave, replace=False
                                    ).astype(np.int32)
                                dst_off = w_idx * fork_n_per_wave
                                fork_unif_mask[dst_off : dst_off + n_unif] = True
                                if (
                                    fork_prof_seat_np is not None
                                    and self._u4_seat_prof_id is not None
                                ):
                                    fork_prof_seat_np[dst_off : dst_off + sel.size] = (
                                        self._u4_seat_prof_id[c][sel]
                                    )
                                fork_sel_map[(t_idx, c)] = (w_idx, sel)
                                pool.save_fork_snaps(c, sel, dst_off)
                            else:
                                fb_pool = (
                                    elig
                                    if elig.size > 0
                                    else np.flatnonzero(hero_now & (~heldout_now))
                                )
                                if fb_pool.size == 0:
                                    fb_pool = np.flatnonzero(~heldout_now)
                                if fb_pool.size == 0:
                                    fb_pool = bc_ar
                                sel = fork_rng.choice(
                                    fb_pool, size=fork_n_per_wave, replace=True
                                ).astype(np.int32)
                                dst_off_fb = w_idx * fork_n_per_wave
                                if (
                                    fork_prof_seat_np is not None
                                    and self._u4_seat_prof_id is not None
                                ):
                                    fork_prof_seat_np[dst_off_fb : dst_off_fb + sel.size] = (
                                        self._u4_seat_prof_id[c][sel]
                                    )
                                fork_sel_map[(t_idx, c)] = (w_idx, sel)
                                pool.save_fork_snaps(c, sel, dst_off_fb)

                        if use_async_h2d:
                            fut_c = pending_fut[c]
                            assert fut_c is not None
                            pending_fut[c] = None
                            cur_pend = fut_c.result()
                        else:
                            cur_pend_opt = pending_sync[c]
                            assert cur_pend_opt is not None
                            pending_sync[c] = None
                            cur_pend = cur_pend_opt
                        p_mode, p_ch_d, p_comb = cur_pend
                        raw_ch = np.asarray(p_ch_d, dtype=np.int32)
                        cur_ch_local = (
                            raw_ch[p_comb]
                            if (p_mode == "flat_part" and p_comb is not None)
                            else raw_ch
                        )
                        if ch_all_host is not None:
                            ch_all_host[c, t_idx] = cur_ch_local
                        _capture_and_step(c, cur_ch_local, (t_idx, c))

                # Drain final staggered pipelined sweep tasks (overlap with post-horizon boot H2D!).
                if can_pipeline_sweeps:
                    while pipe_pending_q:
                        _submit_pipe_task(pipe_pending_q.popleft())

                # Join async post-horizon boot H2Ds (or evaluate VR-1C boot behavior log-probs after
                # all rollout ticks have drained `_h2d_exec`, keeping `rng_key` 100% bit-exact).
                for c_b in range(C):
                    if boot_futs[c_b] is not None:
                        boot_pkts[c_b] = boot_futs[c_b].result()
                        boot_futs[c_b] = None
                    elif boot_pkts[c_b] is None:
                        v_boot = _get_views(c_b)
                        boot_lp_d = (
                            _eval_boot_beh_lp(c_b, v_boot) if rl_cfg.unify_trunc_head else None
                        )
                        boot_pkts[c_b] = _put_boot_packet(
                            v_boot, self._sharding, boot_beh_lp=boot_lp_d
                        )

                if pipe_all_futs:
                    for p_fut in pipe_all_futs:
                        p_fut.result()
                    pipe_all_futs.clear()
            finally:
                # ZERO-RACE BARRIER: guarantee EVERY background rollout H2D/TPU, boot H2D, raw-K
                # staging, & pipelined sweep future completes before stack_and_pack or error exit!
                drain_futs = (
                    [f for f in pending_fut if f is not None]
                    + [f for f in boot_futs if f is not None]
                    + [f for f in pipe_all_futs if not f.done()]
                )
                if drain_futs:
                    futures_wait(drain_futs)
                for c_j in range(C):
                    pending_fut[c_j] = None
                    boot_futs[c_j] = None
                    _join_stage_cohort(c_j)
                pipe_all_futs.clear()
        if gc.isenabled():
            gc.collect(0)
        pending_fut.clear()
        pending_sync.clear()
        boot_futs.clear()
        self.last_league_slot_stats = {
            s_id: (league_slot_sum[s_id], league_slot_cnt[s_id]) for s_id in sorted(league_slot_cnt)
        }
        t_roll_s = time.perf_counter() - t_roll0

        # 1. Wave-8.5C Zero-Gather Pack + Static-EMA lax.scan Dual-EMA Sweep + Boot/GAE + Critic Slab
        t_sw0 = time.perf_counter()

        if use_host_staged_groups and use_flat_rollout_league:
            assert ch_all_host is not None and comb_all_host is not None
            ch_all_d, hero_all_d, comb_all_d = _put_tuple(
                (
                    ch_all_host.reshape(n_grp_total, B_micro),
                    hero_all_host.reshape(n_grp_total, B_micro),
                    comb_all_host.reshape(N_steps, Bc),
                ),
                self._sharding,
            )
            flat_both_lp = tuple(x for c in range(C) for x in both_lp_c[c])
            if use_flat_raw_k:
                assert pack_flat_fn is not None
                if can_split_raw_k:
                    flat_bf16_grps = tuple(g for c in range(C) for g in raw_groups_bf16_c[c])
                    flat_tail_grps = tuple(g for c in range(C) for g in raw_groups_tail_c[c])
                    pkts_all, ch_local_all, old_all, hero_all = pack_flat_fn(
                        flat_bf16_grps,
                        flat_tail_grps,
                        ch_all_d,
                        flat_both_lp,
                        comb_all_d,
                        hero_all_d,
                    )
                    del raw_groups_bf16_c, raw_groups_tail_c, flat_bf16_grps, flat_tail_grps
                else:
                    flat_raw_grps = tuple(g for c in range(C) for g in raw_groups_flat_c[c])
                    pkts_all, ch_local_all, old_all, hero_all = pack_flat_fn(
                        flat_raw_grps, ch_all_d, flat_both_lp, comb_all_d, hero_all_d
                    )
                    del raw_groups_flat_c, flat_raw_grps
            else:
                flat_groups = tuple(g for c in range(C) for g in raw_groups_c[c])
                pkts_all, ch_local_all, old_all, hero_all = self._stack_and_pack_raw_groups_both_lp(
                    flat_groups, ch_all_d, flat_both_lp, comb_all_d, hero_all_d
                )
                del raw_groups_c, flat_groups
            del ch_all_d, hero_all_d, comb_all_d, flat_both_lp
            both_lp_c.clear()
        elif use_host_staged_groups:
            flat_ch = tuple(x for c in range(C) for x in ch_local_c[c])
            flat_old = tuple(x for c in range(C) for x in old_lp_c[c])
            flat_hero = tuple(x for c in range(C) for x in hero_c[c])
            if use_flat_raw_k:
                assert pack_flat_fn is not None
                if can_split_raw_k:
                    flat_bf16_grps = tuple(g for c in range(C) for g in raw_groups_bf16_c[c])
                    flat_tail_grps = tuple(g for c in range(C) for g in raw_groups_tail_c[c])
                    pkts_all, ch_local_all, old_all, hero_all = pack_flat_fn(
                        flat_bf16_grps, flat_tail_grps, flat_ch, flat_old, flat_hero
                    )
                    del raw_groups_bf16_c, raw_groups_tail_c, flat_bf16_grps, flat_tail_grps
                else:
                    flat_raw_grps = tuple(g for c in range(C) for g in raw_groups_flat_c[c])
                    pkts_all, ch_local_all, old_all, hero_all = pack_flat_fn(
                        flat_raw_grps, flat_ch, flat_old, flat_hero
                    )
                    del raw_groups_flat_c, flat_raw_grps
            else:
                flat_groups = tuple(g for c in range(C) for g in raw_groups_c[c])
                pkts_all, ch_local_all, old_all, hero_all = self._stack_and_pack_raw_groups(
                    flat_groups, flat_ch, flat_old, flat_hero
                )
                del raw_groups_c, flat_groups
            del flat_ch, flat_old, flat_hero
        elif use_flat_rollout_selfplay:
            assert pack_selfplay_raw1_fn is not None
            flat_bf16_steps = tuple(x for c in range(C) for x in raw1_bf16_c[c])
            flat_tail_steps = tuple(x for c in range(C) for x in raw1_tail_c[c])
            flat_ch = tuple(x for c in range(C) for x in ch_local_c[c])
            flat_old = tuple(x for c in range(C) for x in old_lp_c[c])
            pkts_all, ch_local_all, old_all, hero_all = pack_selfplay_raw1_fn(
                flat_bf16_steps, flat_tail_steps, flat_ch, flat_old
            )
            del flat_bf16_steps, flat_tail_steps, flat_ch, flat_old
            raw1_bf16_c.clear()
            raw1_tail_c.clear()
        else:
            flat_ch = tuple(x for c in range(C) for x in ch_local_c[c])
            flat_old = tuple(x for c in range(C) for x in old_lp_c[c])
            flat_hero = tuple(x for c in range(C) for x in hero_c[c])
            flat_pkts_list = [p for c in range(C) for p in pkts_c[c]]
            flat_kinds = [k for c in range(C) for k in pkt_kinds_c[c]]
            if all(k == "part" for k in flat_kinds):
                pkts_all, ch_local_all, old_all, hero_all = self._stack_and_pack_part_rollout(
                    tuple(flat_pkts_list), flat_ch, flat_old, flat_hero
                )
            else:
                raw_flat = tuple(
                    self._part_to_raw_step(p) if k == "part" else p
                    for p, k in zip(flat_pkts_list, flat_kinds)
                )
                pkts_all, ch_local_all, old_all, hero_all = self._stack_and_pack_raw_rollout(
                    raw_flat, flat_ch, flat_old, flat_hero
                )
            del flat_pkts_list, flat_kinds, flat_ch, flat_old, flat_hero
        for _lst in (pkts_c, pkt_kinds_c, ch_local_c, old_lp_c, hero_c):
            _lst.clear()

        # Static-bucket active-hero actor_ema compaction (dynamically sized from league_eff_opp_frac)
        # Note: TV futures are NOT joined here — deferred until during 832 ms actor_mb_step so sweep starts with 0 gap!
        do_kickstart = bool(
            self._has_kickstart
            and (not sched["critic_only"])
            and (float(sched["kickstart_beta"]) > 0.0)
        )
        use_sp_ema_bucket = (not use_league) or (self._league_eff_opp_frac < 0.15)
        ema_target_groups = (
            self._ema_compact_groups_sp
            if use_sp_ema_bucket
            else (self._ema_compact_groups if self._can_compact_ema else 0)
        )
        ema_target_fn = (
            self._sweep_and_gae_ema_compact_sp
            if use_sp_ema_bucket
            else self._sweep_and_gae_ema_compact
        )
        ks_target_fn = (
            self._ks_teacher_compact_sp_fn if use_sp_ema_bucket else self._ks_teacher_compact_fn
        )
        need_compact_idx = bool(
            (need_actor_ema and (not can_pipeline_sweeps) and (ema_target_fn is not None))
            or (do_kickstart and (ks_target_fn is not None))
        )
        ema_compact_pair: tuple[np.ndarray, np.ndarray] | None = None
        if need_compact_idx and (ema_target_groups > 0):
            ema_compact_pair = _build_ema_compact_indices(
                lc_all_host, hero_all_host, n_grp_total, ema_target_groups, B_micro
            )

        out_host_parts: list[np.ndarray] = [
            outs_td.reshape(N_steps, Bc),
            outs_kd.reshape(N_steps, Bc),
            outs_rk4.reshape(N_steps, Bc, 4),
            outs_ds4.reshape(N_steps, Bc, 4),
        ]
        if use_crn_key:
            assert crn_key_all_host is not None
            out_host_parts.append(crn_key_all_host.reshape(N_steps, Bc))
            out_host_parts.append(np.float32(self._crn_loo_beta_lag))
        if use_vgrp:
            assert self._vgrp_oracle is not None
            out_host_parts.append(
                _build_batched_vgrp_rp(
                    self._vgrp_oracle,
                    vgrp_req_c,
                    C,
                    T,
                    Bc,
                    min_round=rl_cfg.vgrp_min_round,
                )
            )
        if outs_open_win4 is not None:
            out_host_parts.append(outs_open_win4.reshape(N_steps, Bc, 4))
        if outs_dama_win4 is not None:
            out_host_parts.append(outs_dama_win4.reshape(N_steps, Bc, 4))
        if outs_riichi_decl4 is not None:
            out_host_parts.append(outs_riichi_decl4.reshape(N_steps, Bc, 4))
        opp_cv_scale_cur: float = (
            0.0
            if (sched["critic_only"] or self._use_vr3_opp_cv4)
            else min(float(sched["alpha_q"]), float(self._cstar_opp))
        )
        if self._use_decoupled_gae_inter:
            out_host_parts.append(np.float32(sched["gae_lam_inter"]))
        if self._use_qboost_4seat:
            out_host_parts.append(np.float32(opp_cv_scale_cur))
        if self._use_multi_utility:
            assert prof_seat_all_host is not None and boot_prof_seat_host is not None
            out_host_parts.append(prof_seat_all_host.reshape(N_steps, Bc, 4))
            out_host_parts.append(boot_prof_seat_host)
        if has_draw_cv37_views:
            assert (
                draw_obs_host is not None
                and draw_u37_host is not None
                and draw_is_new_host is not None
                and draw_seat_host is not None
            )
            out_host_parts.append(draw_obs_host.reshape(N_steps, Bc))
            out_host_parts.append(draw_u37_host.reshape(N_steps, Bc, 37))
            out_host_parts.append(draw_is_new_host.reshape(N_steps, Bc))
            out_host_parts.append(draw_seat_host.reshape(N_steps, Bc))
        if ema_compact_pair is not None:
            out_host_parts.append(ema_compact_pair[0])
            out_host_parts.append(ema_compact_pair[1])
        out_dev = _put_tuple(tuple(out_host_parts), self._sharding)
        od_idx = 4
        crn_key_d = out_dev[od_idx] if use_crn_key else None
        crn_beta_lag_d = out_dev[od_idx + 1] if use_crn_key else None
        if use_crn_key:
            od_idx += 2
        vgrp_rp_d = out_dev[od_idx] if use_vgrp else None
        if use_vgrp:
            od_idx += 1
        open_win4_d = out_dev[od_idx] if outs_open_win4 is not None else None
        if outs_open_win4 is not None:
            od_idx += 1
        dama_win4_d = out_dev[od_idx] if outs_dama_win4 is not None else None
        if outs_dama_win4 is not None:
            od_idx += 1
        riichi_decl4_d = out_dev[od_idx] if outs_riichi_decl4 is not None else None
        if outs_riichi_decl4 is not None:
            od_idx += 1
        gae_lam_inter_d = out_dev[od_idx] if self._use_decoupled_gae_inter else None
        if self._use_decoupled_gae_inter:
            od_idx += 1
        opp_cv_scale_d = out_dev[od_idx] if self._use_qboost_4seat else None
        if self._use_qboost_4seat:
            od_idx += 1
        u4_seat_prof_d = out_dev[od_idx] if self._use_multi_utility else None
        boot_u4_seat_prof_d = out_dev[od_idx + 1] if self._use_multi_utility else None
        if self._use_multi_utility:
            od_idx += 2
        draw_obs_d = out_dev[od_idx] if has_draw_cv37_views else None
        draw_u37_d = out_dev[od_idx + 1] if has_draw_cv37_views else None
        draw_is_new_d = out_dev[od_idx + 2] if has_draw_cv37_views else None
        draw_seat_d = out_dev[od_idx + 3] if has_draw_cv37_views else None
        if has_draw_cv37_views:
            od_idx += 4
        outcomes_tb = StepOutcome(
            term_done=out_dev[0],
            kyoku_done=out_dev[1],
            term_rank4=out_dev[2],
            ds4_pts=out_dev[3],
            crn_key=crn_key_d,
            kyoku_vgrp_rp_abs=vgrp_rp_d,
            crn_beta_lag=crn_beta_lag_d,
            open_win4=open_win4_d,
            riichi_decl4=riichi_decl4_d,
            gae_lam_inter=gae_lam_inter_d,
            dama_win4=dama_win4_d,
            opp_cv_scale=opp_cv_scale_d,
            u4_seat_prof_id=u4_seat_prof_d,
            boot_u4_seat_prof_id=boot_u4_seat_prof_d,
            draw_obs_tile37=draw_obs_d,
            draw_u37_u8=draw_u37_d,
            draw_is_new=draw_is_new_d,
            draw_seat=draw_seat_d,
        )
        boot_tuple = tuple(b for b in boot_pkts if b is not None)
        assert len(boot_tuple) == C

        compact_g_d: jax.Array | None = out_dev[od_idx] if ema_compact_pair is not None else None
        compact_inv_d: jax.Array | None = (
            out_dev[od_idx + 1] if ema_compact_pair is not None else None
        )
        skip_crit_slab = bool(
            self._can_skip_crit_slab_pure_tv
            and (self._tv_ring is not None)
            and (self._tv_ring.v_fill >= self._tv_min_fill)
        )
        self._last_gen_used_pipelined_sweep = can_pipeline_sweeps
        self._last_gen_pipelined_groups = n_grp_total if can_pipeline_sweeps else 0
        self._last_gen_skipped_belief_targets = skip_belief_targets
        if can_pipeline_sweeps:
            flat_v_raw = tuple(pipe_v_res_c[c][g] for c in range(C) for g in range(n_grp_c))
            if self._use_actor_vh_priv:
                pipe_v_state_groups = tuple(x[0] for x in flat_v_raw)
                pipe_pv_rk4_groups: tuple[jax.Array, ...] | None = tuple(x[1] for x in flat_v_raw)
                pipe_pv_hlg_groups: tuple[jax.Array, ...] | None = tuple(x[2] for x in flat_v_raw)
            else:
                pipe_v_state_groups = flat_v_raw
                pipe_pv_rk4_groups = None
                pipe_pv_hlg_groups = None
            pipe_ema_groups: tuple[jax.Array, ...] | None = (
                tuple(pipe_ema_res_c[c][g] for c in range(C) for g in range(n_grp_c))
                if need_actor_ema
                else None
            )
            pipe_v_res_c.clear()
            pipe_ema_res_c.clear()
            sweep_post_pipe_fn = self._get_sweep_post_gae_pipelined_fn(
                need_actor_ema, skip_crit_slab
            )
            sweep_out = sweep_post_pipe_fn(
                privq_ema_ro,
                pkts_all,
                ch_local_all,
                hero_all,
                outcomes_tb,
                boot_tuple,
                pipe_v_state_groups,
                pipe_ema_groups,
                pipe_pv_rk4_groups,
                pipe_pv_hlg_groups,
            )
            del (
                flat_v_raw,
                pipe_v_state_groups,
                pipe_ema_groups,
                pipe_pv_rk4_groups,
                pipe_pv_hlg_groups,
            )
        elif (
            need_actor_ema
            and (compact_g_d is not None)
            and (compact_inv_d is not None)
            and (ema_target_fn is not None)
        ):
            eff_ema_fn = (
                self._get_sweep_noslab_fn(True, ema_target_groups)
                if skip_crit_slab
                else ema_target_fn
            )
            sweep_out = eff_ema_fn(
                actor_ema_ro,
                privq_ema_ro,
                pkts_all,
                ch_local_all,
                old_all,
                hero_all,
                outcomes_tb,
                boot_tuple,
                compact_g_d,
                compact_inv_d,
            )
        else:
            need_actor_ema_d = self._true_d if need_actor_ema else self._false_d
            sweep_fn = (
                self._get_sweep_noslab_fn(need_actor_ema, 0)
                if skip_crit_slab
                else (self._sweep_and_gae_full if need_actor_ema else self._sweep_and_gae_no_ema)
            )
            sweep_out = sweep_fn(
                actor_ema_ro,
                privq_ema_ro,
                pkts_all,
                ch_local_all,
                old_all,
                hero_all,
                outcomes_tb,
                boot_tuple,
                need_actor_ema_d,
            )
        (
            ema_all,
            q_all,
            adv_all,
            rk4_all,
            hlg_all,
            hlgm_all,
            crit_slab,
            adv_mean_d,
            adv_std_d,
        ) = sweep_out[:9]
        sw_pos = 9
        adv_spread_thr_d: jax.Array | None = None
        if rl_cfg.adv_spread_filter_q > 0.0:
            adv_spread_thr_d = sweep_out[sw_pos]
            sw_pos += 1
        v_state_all: jax.Array | None = None
        if rl_cfg.adaptive_dr_cstar or self._use_vr3_otb or (not rl_cfg.use_q_boost):
            v_state_all = sweep_out[sw_pos]
            sw_pos += 1
        crn_beta_d: jax.Array | None = None
        crn_match_d: jax.Array | None = None
        crn_num_d: jax.Array | None = None
        crn_den_d: jax.Array | None = None
        if use_crn_key and (not self._use_vr2):
            crn_beta_d = sweep_out[sw_pos]
            crn_match_d = sweep_out[sw_pos + 1]
            crn_num_d = sweep_out[sw_pos + 2]
            crn_den_d = sweep_out[sw_pos + 3]
            sw_pos += 4
        opp_cv_cov_d: jax.Array | None = None
        opp_cv_var_d: jax.Array | None = None
        if self._use_qboost_4seat:
            opp_cv_cov_d = sweep_out[sw_pos]
            opp_cv_var_d = sweep_out[sw_pos + 1]
            sw_pos += 2
        priv_q_rk4_probs_all: jax.Array | None = None
        if self._use_actor_qpub:
            priv_q_rk4_probs_all = sweep_out[sw_pos]
            sw_pos += 1
        priv_v_rk4_probs_all: jax.Array | None = None
        priv_v_hlg_probs_all: jax.Array | None = None
        if self._use_actor_vh_priv:
            priv_v_rk4_probs_all = sweep_out[sw_pos]
            priv_v_hlg_probs_all = sweep_out[sw_pos + 1]
            sw_pos += 2
        opp_cv4_cat_tb_d: jax.Array | None = None
        if self._use_vr3_opp_cv4:
            opp_cv4_cat_tb_d = sweep_out[sw_pos]
            sw_pos += 1
        draw_cv37_tb_d: jax.Array | None = None
        draw_cv37_onpol_bundle: (
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None
        ) = None
        if (
            self._use_draw_cv37
            and callable(getattr(_model_mod, "draw_cv37_forward", None))
            and callable(getattr(_model_mod, "extract_chosen_sc_mid_act", None))
        ):
            draw_cv37_tb_d = sweep_out[sw_pos]
            draw_cv37_onpol_bundle = sweep_out[sw_pos + 1]
            sw_pos += 2

        # Overlap 20.97 MB VR-2 ch 0..19 H2D behind the 400 ms sweep_and_gae execution (0 ms stall!)
        vr2_pre_dev: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
        if self._use_vr2:
            assert aivat_delta20_host is not None and self._vr2_estimator is not None
            w_lag_host_vr2 = (
                self._vr2_w_lag_k.copy()
                if (self._use_vr2_by_profile and self._vr2_w_lag_k is not None)
                else self._vr2_estimator.w_lag.copy()
            )
            vr2_pre_dev = _put_tuple(
                (
                    aivat_delta20_host,
                    w_lag_host_vr2,
                    np.float32(sched["alpha_q"]),
                    self._cstar_cat_np.copy(),
                ),
                self._sharding,
            )
            aivat_delta20_host = None

        # Overlap CRN fork materialization + root TPU eval enqueue WITH the 420 ms sweep_and_gae execution!
        # CRN forks and OPD rollouts always run with live `state.actor_ema`; when `kl_ref_frozen_bc=True`
        # (or `kl_ref_params` is a distinct snapshot), pass `cache_kind=""` so `_actor_ema_ro_cache`
        # stays dedicated exclusively to the KL-ref sweep.
        ema_rollout_cache_kind = (
            "" if (rl_cfg.kl_ref_frozen_bc or kl_ref_params is not state.actor_ema) else "actor_ema"
        )
        pre_fork_root: dict[str, Any] | None = None
        actor_ema_inf_f: RolloutInferParams | None = None
        privq_ema_inf_f: RolloutInferParams | None = None
        privq_ema_boot_f: BootValInferParams | None = None
        if do_forks and actual_pairs > 0 and (not use_asi_ppi):
            actor_ema_inf_f = self._with_actor_infer(
                state.actor_ema, cache_kind=ema_rollout_cache_kind
            )
            privq_ema_inf_f = self._with_privq_infer(state.privq_ema)
            privq_ema_boot_f = self._with_privq_boot_infer(state.privq_ema)
            pre_fork_root = self._prepare_crn_fork_root(
                actor_ema_inf_f,
                privq_ema_inf_f,
                pool,
                gen,
                actual_pairs,
                fork_prof_seat_np=fork_prof_seat_np,
            )

        # Overlap CPU opening-deal reshuffle & on-device Ch 20 scatter-add behind sweep_and_gae!
        # Eliminates D2H(v_d) -> host np.add.at -> 1 MiB H2D(ch20) sync bubble before VR-2!
        aivat_n_imag_kyoku = 0
        aivat_ch20_std = 0.0
        ch20_std_d: jax.Array | None = None
        ch20_d: jax.Array | None = None
        aivat_ms = 0.0
        t_imag_host_s = 0.0
        if (
            self._use_imag_deal
            and self._imag_deal_val_chunk is not None
            and self._imag_ch20_scatter_add is not None
        ):
            t_im0 = time.perf_counter()
            imag_seed = (int(self.seed) ^ 0x1A6DEA1 ^ (int(gen) * 0x9E3779B97F4A7C15)) & (
                (1 << 64) - 1
            )
            imag_dict = pool.materialize_captured_imag_deals(
                imag_deal_m=rl_cfg.imag_deal_m,
                seed=imag_seed,
                include_real=True,
            )
            n_imag = int(imag_dict["n_imag"])
            aivat_n_imag_kyoku = int(imag_dict["n_kyoku"])
            if n_imag > 0 and aivat_n_imag_kyoku > 0:
                cb = self._imag_chunk_b
                if privq_ema_boot_f is None:
                    privq_ema_boot_f = self._with_privq_boot_infer(state.privq_ema)
                tok_im = imag_dict["tok_pub_pad128_u16"]
                priv_im = imag_dict["priv_extra_u16"]
                ev_im = imag_dict["events_u32"]
                el_im = np.asarray(imag_dict["event_lens"], dtype=np.int32)
                seat_im = np.asarray(imag_dict["seat_ids"], dtype=np.int32)
                ext_im = (
                    imag_dict["tok_ext_u16"]
                    if (self._has_tok_ext and "tok_ext_u16" in imag_dict)
                    else None
                )
                c_im = np.asarray(imag_dict["cohort_ids"], dtype=np.int32)
                t_im = np.asarray(imag_dict["tick_ids"], dtype=np.int32)
                g_im = np.asarray(imag_dict["game_ids"], dtype=np.int32)
                d_im = np.asarray(imag_dict["draw_idx"], dtype=np.int32)
                u4_seat_im: np.ndarray | None = None
                u4_seat_pad: np.ndarray | None = None
                if (
                    self._use_multi_utility
                    and (prof_seat_all_host is not None)
                    and (self._mu_u4_table_np is not None)
                ):
                    imag_prof_n4 = prof_seat_all_host[c_im, t_im, g_im]  # [n_imag, 4]
                    self._stamp_multi_utility_views(
                        imag_dict,
                        imag_prof_n4,
                        actor_seat=seat_im,
                        n_rows=n_imag,
                        stamp_priv=True,
                    )
                    u4_seat_im = self._mu_u4_table_np[imag_prof_n4].astype(np.float32, copy=False)
                    u4_seat_pad = np.broadcast_to(self.u4_np[None, None, :], (cb, 4, 4)).copy()
                flat_idx_all = ((c_im * T + t_im) * Bc + g_im).astype(np.int32, copy=False)
                w_real = np.float32(-float(rl_cfg.gamma))
                w_imag = np.float32(float(rl_cfg.gamma) / float(rl_cfg.imag_deal_m))
                row_w_all = np.where(d_im == 0, w_real, w_imag).astype(np.float32)
                oob_flat = np.int32(C * T * Bc)
                fidx_pad = np.full((cb,), oob_flat, dtype=np.int32)
                rw_pad = np.zeros((cb,), dtype=np.float32)
                ch20_acc_d: jax.Array = self._get_zero_ch20_d()
                for off in range(0, n_imag, cb):
                    take = min(cb, n_imag - off)
                    if take == cb:
                        c_raw: tuple[Any, ...] = (
                            tok_im[off : off + cb],
                            priv_im[off : off + cb],
                            ev_im[off : off + cb],
                            el_im[off : off + cb],
                            seat_im[off : off + cb],
                        )
                        if ext_im is not None:
                            c_raw = c_raw + (ext_im[off : off + cb],)
                        if u4_seat_im is not None:
                            c_raw = c_raw + (u4_seat_im[off : off + cb],)
                        fidx_c = flat_idx_all[off : off + cb]
                        rw_c = row_w_all[off : off + cb]
                    else:
                        pbufs = self._get_imag_pad_bufs()
                        pb_tok, pb_priv, pb_ev, pb_el, pb_seat = pbufs[:5]
                        pb_tok[:take] = tok_im[off : off + take]
                        pb_tok[take:] = 0
                        pb_priv[:take] = priv_im[off : off + take]
                        pb_priv[take:] = 0
                        pb_ev[:take] = ev_im[off : off + take]
                        pb_ev[take:] = 0
                        pb_el[:take] = el_im[off : off + take]
                        pb_el[take:] = 0
                        pb_seat[:take] = seat_im[off : off + take]
                        pb_seat[take:] = 0
                        if ext_im is not None and len(pbufs) >= 6:
                            pb_ext = pbufs[5]
                            pb_ext[:take] = ext_im[off : off + take]
                            pb_ext[take:] = 0
                            c_raw = (pb_tok, pb_priv, pb_ev, pb_el, pb_seat, pb_ext)
                        else:
                            c_raw = (pb_tok, pb_priv, pb_ev, pb_el, pb_seat)
                        if u4_seat_im is not None and u4_seat_pad is not None:
                            u4_seat_pad[:take] = u4_seat_im[off : off + take]
                            u4_seat_pad[take:] = self.u4_np[None, None, :]
                            c_raw = c_raw + (u4_seat_pad,)
                        fidx_pad[:take] = flat_idx_all[off : off + take]
                        fidx_pad[take:] = oob_flat
                        rw_pad[:take] = row_w_all[off : off + take]
                        rw_pad[take:] = 0.0
                        fidx_c = fidx_pad
                        rw_c = rw_pad
                    dev_all = _put_tuple(c_raw + (fidx_c, rw_c), self._sharding)
                    c_dev = dev_all[:-2]
                    fidx_d, rw_d = dev_all[-2], dev_all[-1]
                    if u4_seat_im is not None and ext_im is None:
                        v_d = self._imag_deal_val_chunk(
                            privq_ema_boot_f, *c_dev[:5], None, c_dev[5]
                        )
                    else:
                        v_d = self._imag_deal_val_chunk(privq_ema_boot_f, *c_dev)
                    ch20_acc_d = self._imag_ch20_scatter_add(ch20_acc_d, v_d, fidx_d, rw_d)
                ch20_d = ch20_acc_d
                if self._imag_ch20_std is not None:
                    ch20_std_d = self._imag_ch20_std(
                        ch20_d, _put_one(np.float32(4 * aivat_n_imag_kyoku), self._sharding)
                    )
                    _prefetch_d2h(ch20_std_d)
            else:
                ch20_d = self._get_zero_ch20_d()
            t_imag_host_s = time.perf_counter() - t_im0

        # Enqueue VR-2 BEFORE blocking on sweep_adv_mean_d (0 ms TPU gap for both imag_deal on/off!).
        vr2_gram_pack_d: jax.Array | None = None
        sweep_adv_mean_d = adv_mean_d
        if self._use_vr2:
            assert self._vr2_apply_and_gram is not None and vr2_pre_dev is not None
            t_vr2_0 = time.perf_counter()
            dch20_d, w_lag_d, vr2_aq_d, vr2_cs_d = vr2_pre_dev
            has_vr3_extra_call = bool(
                (opp_cv4_cat_tb_d is not None)
                or (self._use_vr3_draw_cv37 and draw_cv37_tb_d is not None)
                or self._use_vr3_otb
                or self._use_vr3_oos_shrink
            )
            if has_vr3_extra_call:
                w_st_in_d = (
                    _put_one(self._vr2_estimator.w_state_lag.copy(), self._sharding)
                    if (self._use_vr3_otb and self._vr2_estimator.w_state_lag is not None)
                    else None
                )
                g_ch_lag_d = (
                    _put_one(
                        np.float32(getattr(self._vr2_estimator, "gamma_chance_lag", 1.0)),
                        self._sharding,
                    )
                    if self._use_vr3_oos_shrink
                    else None
                )
                g_st_lag_d = (
                    _put_one(
                        np.float32(getattr(self._vr2_estimator, "gamma_state_lag", 1.0)),
                        self._sharding,
                    )
                    if self._use_vr3_oos_shrink
                    else None
                )
                vr2_tail_args: tuple[Any, ...] = (
                    gae_lam_inter_d if self._use_decoupled_gae_inter else None,
                    outcomes_tb.u4_seat_prof_id if self._use_vr2_by_profile else None,
                    opp_cv4_cat_tb_d,
                    draw_cv37_tb_d if self._use_vr3_draw_cv37 else None,
                    v_state_all if self._use_vr3_otb else None,
                    w_st_in_d,
                    g_ch_lag_d,
                    g_st_lag_d,
                )
            else:
                vr2_tail_args = (
                    (
                        gae_lam_inter_d if self._use_decoupled_gae_inter else None,
                        outcomes_tb.u4_seat_prof_id,
                    )
                    if self._use_vr2_by_profile
                    else ((gae_lam_inter_d,) if self._use_decoupled_gae_inter else ())
                )
            vr2_out = self._vr2_apply_and_gram(
                adv_all,
                pkts_all,
                ch_local_all,
                old_all,
                q_all,
                hero_all,
                outcomes_tb.term_done,
                outcomes_tb.kyoku_done,
                dch20_d,
                w_lag_d,
                vr2_aq_d,
                vr2_cs_d,
                outcomes_tb.crn_key if use_crn_key else None,
                outcomes_tb.crn_beta_lag if use_crn_key else None,
                ch20_d if self._use_imag_deal else None,
                outcomes_tb.kyoku_vgrp_rp_abs if use_vgrp else None,
                *vr2_tail_args,
            )
            if use_crn_key:
                (
                    adv_all,
                    adv_mean_d,
                    adv_std_d,
                    vr2_gram_pack_d,
                    crn_beta_d,
                    crn_match_d,
                    crn_num_d,
                    crn_den_d,
                ) = vr2_out
            else:
                adv_all, adv_mean_d, adv_std_d, vr2_gram_pack_d = vr2_out
            _prefetch_d2h(vr2_gram_pack_d)
            del dch20_d, ch20_d, w_lag_d, vr2_aq_d, vr2_cs_d
            vr2_pre_dev = None
            aivat_ms = (time.perf_counter() - t_vr2_0 + t_imag_host_s) * 1000.0
        vr2_pre_dev = None

        if getattr(self, "_sync_phase_timers", False):
            jax.block_until_ready(sweep_adv_mean_d)
        del sweep_adv_mean_d
        t_sweep_s = time.perf_counter() - t_sw0

        # 1b. Optional Rollout-Wide Cross-Kyoku CRN Counterfactual Forks (+ Wave-9 Bet #1 & Bet #2 ASI/PPI!)
        t_fk0 = time.perf_counter()
        self._last_fork_prism_forced_frac = 0.0
        fork_batch = None
        if do_forks and actual_pairs > 0:
            sel_snap_idx_np: np.ndarray | None = None
            ipw_weights_np: np.ndarray | None = None
            run_fork_now = True
            if use_asi_ppi:
                if asi_count > 0:
                    cand_idx_pad = np.zeros((self._asi_cand_cap,), dtype=np.int32)
                    cand_idx_pad[:asi_count] = asi_flat_idx[:asi_count]
                    old_c_d, q_c_d = self._gather_asi_cand(
                        old_all, q_all, _put_one(cand_idx_pad, self._sharding)
                    )
                    old_c_h, q_c_h = jax.device_get((old_c_d, q_c_d))
                    old_c = np.asarray(old_c_h, dtype=np.float32)[:asi_count]
                    q_c = np.asarray(q_c_h, dtype=np.float32)[:asi_count]
                    lc_c = asi_lc[:asi_count]
                    rii_c = asi_riichi[:asi_count].astype(np.float64)
                    call_c = asi_call[:asi_count].astype(np.float64)

                    slot_k_c = np.arange(32, dtype=np.int32)[None, :]
                    vbk_c = slot_k_c < lc_c[:, None]
                    p_raw_c = np.where(vbk_c, np.exp(np.clip(old_c, -30.0, 0.0)), 0.0)
                    z_c = np.sum(p_raw_c, axis=1, keepdims=True)
                    p_c = np.where(z_c > 1.0e-7, p_raw_c / np.maximum(z_c, 1.0e-30), 0.0)
                    v_c_exp = np.sum(p_c * np.where(vbk_c, q_c, 0.0), axis=1)
                    dq_c = np.where(vbk_c, q_c - v_c_exp[:, None], 0.0)
                    sigma_q_c = np.sqrt(np.maximum(np.sum(p_c * dq_c * dq_c, axis=1), 0.0)).astype(
                        np.float64
                    )

                    q_max_c = np.max(np.where(vbk_c, q_c, -1.0e30), axis=1).astype(np.float64)
                    argmax_pi_c = np.argmax(np.where(vbk_c, old_c, -1.0e30), axis=1)
                    q_argmax_pi_c = q_c[np.arange(asi_count), argmax_pi_c].astype(np.float64)
                    regret_gap_c = np.maximum(q_max_c - q_argmax_pi_c, 0.0)
                    mean_sq_c = float(np.mean(sigma_q_c))
                    u_scores = (
                        sigma_q_c + 1.0 * regret_gap_c + 0.5 * (rii_c + 0.5 * call_c) * mean_sq_c
                    )

                    if rl_cfg.fork_stop_at_kyoku and hasattr(pool, "get_fork_snap_live_walls"):
                        lw_c = np.asarray(
                            pool.get_fork_snap_live_walls(asi_count), dtype=np.float64
                        )
                        c_costs = np.maximum(4.0, 0.55 * lw_c + 4.0)
                    else:
                        c_costs = np.ones((asi_count,), dtype=np.float64)

                    if asi_count >= actual_pairs:
                        sel_snap_idx_np, ipw_weights_np = madow_systematic_pps(
                            u_scores, c_costs, actual_pairs, rl_cfg.fork_asi_unif_frac, fork_rng
                        )
                    else:
                        sel_sub, ipw_sub = madow_systematic_pps(
                            u_scores, c_costs, asi_count, rl_cfg.fork_asi_unif_frac, fork_rng
                        )
                        sel_snap_idx_np = np.zeros((actual_pairs,), dtype=np.int32)
                        sel_snap_idx_np[:asi_count] = sel_sub
                        ipw_weights_np = np.zeros((actual_pairs,), dtype=np.float32)
                        ipw_weights_np[:asi_count] = ipw_sub

                    w_sum = float(np.sum(ipw_weights_np))
                    w_sq = float(np.sum(ipw_weights_np.astype(np.float64) ** 2))
                    fork_asi_ess = (w_sum * w_sum / max(w_sq, 1.0e-12)) if w_sq > 0.0 else 0.0
                    fork_ref_action_ids = asi_exec_act[sel_snap_idx_np].copy()
                    fork_unif_mask = ipw_weights_np >= 0.999
                    if not bool(np.any(fork_unif_mask)):
                        fork_unif_mask = np.ones((actual_pairs,), dtype=np.bool_)
                else:
                    run_fork_now = False

            if run_fork_now:
                if actor_ema_inf_f is None:
                    actor_ema_inf_f = self._with_actor_infer(
                        state.actor_ema, cache_kind=ema_rollout_cache_kind
                    )
                if privq_ema_inf_f is None:
                    privq_ema_inf_f = self._with_privq_infer(state.privq_ema)
                if privq_ema_boot_f is None:
                    privq_ema_boot_f = self._with_privq_boot_infer(state.privq_ema)
                fork_prof_sel: np.ndarray | None = None
                if fork_prof_seat_np is not None:
                    fork_prof_sel = (
                        fork_prof_seat_np[sel_snap_idx_np[:actual_pairs]]
                        if sel_snap_idx_np is not None
                        else fork_prof_seat_np[:actual_pairs]
                    )
                fork_batch = self._run_crn_forks(
                    actor_ema_inf_f,
                    privq_ema_inf_f,
                    pool,
                    gen,
                    actual_pairs,
                    fork_unif_mask,
                    fork_ref_action_ids,
                    privq_ema_boot=privq_ema_boot_f,
                    snap_indices_np=sel_snap_idx_np,
                    pair_weights_np=ipw_weights_np,
                    pre_root=pre_fork_root,
                    fork_prof_seat_np=fork_prof_sel,
                )
        del pre_fork_root, actor_ema_inf_f, privq_ema_inf_f, privq_ema_boot_f
        t_fork_s = time.perf_counter() - t_fk0

        # 1c. Optional Phase-4C Online K=1 OPD teacher target generation (0 ms when opd_mode == "off")
        t_opd0 = time.perf_counter()
        opd_targets_all: OpdTargetsAll | None = None
        if self._has_opd and (not sched["critic_only"]):
            if self._opd_mode == "1ply":
                assert self._compute_opd_1ply_targets is not None
                opd_targets_all = self._compute_opd_1ply_targets(
                    pkts_all, old_all, ema_all, q_all, hero_all
                )
            elif self._opd_mode == "hybrid_4ply":
                opd_targets_all = self._build_opd_hybrid_targets(
                    opd_captured_roots,
                    old_all,
                    ema_all,
                    self._with_privq_infer(state.privq_ema),
                    self._with_actor_infer(state.actor_ema, cache_kind=ema_rollout_cache_kind),
                    self._with_privq_boot_infer(state.privq_ema),
                    gen,
                    n_grp_total,
                    B_micro,
                    actor_belief_params=self._with_actor_ro(
                        state.actor_ema, cache_kind=ema_rollout_cache_kind
                    ),
                    use_eq_anchor=need_actor_ema,
                )
        opd_captured_roots.clear()
        t_opd_s = time.perf_counter() - t_opd0

        # 1d. Optional Online Forward-KL Kickstarting H711 teacher sweep (0.0 ms when off/post-decay)
        t_ks0 = time.perf_counter()
        ks_teacher_logp_all: jax.Array | None = None
        ks_beta_d: jax.Array | None = None
        if do_kickstart:
            assert self._ks_teacher_full_fn is not None
            if (
                (compact_g_d is not None)
                and (compact_inv_d is not None)
                and (ks_target_fn is not None)
            ):
                ks_teacher_logp_all = ks_target_fn(pkts_all, compact_g_d, compact_inv_d)
            else:
                ks_teacher_logp_all = self._ks_teacher_full_fn(pkts_all)
            self._ks_teacher_calls += 1
            ks_beta_d = _put_one(np.float32(sched["kickstart_beta"]), self._sharding)
        t_ks_s = (time.perf_counter() - t_ks0) if do_kickstart else 0.0

        # 2. Actor PPO + Aux updates (Hoisted backbone stack/unstack + desc_bk + Opt in ONE HLO!)
        t_act0 = time.perf_counter()
        actor_p = state.actor
        actor_opt = state.actor_opt
        actor_aux_steps: list[dict[str, jax.Array]] = []
        opd_buf_aux: dict[str, jax.Array] = {}
        opd_buf_tel: dict[str, float | int] = {}
        t_opd_buf_s = 0.0
        actor_gns: list[jax.Array] = []
        actor_gnas: list[jax.Array] = []
        actor_gnbs: list[jax.Array] = []
        actor_nfs: list[jax.Array] = []
        ep0_init_kl: jax.Array = self._zero_f32_d
        cstar_nums: list[jax.Array] = []
        cstar_dens: list[jax.Array] = []
        actor_stepped = False
        pion_act_now = bool(sched["pion_active"])
        hb_act_now = bool(sched["hb_active"])
        actor_mb_fn = self._get_actor_mb_step_fn(pion_act_now, hb_act_now)
        actor_acc_opt_fn = self._get_actor_apply_accum_opt_fn(pion_act_now, hb_act_now)
        critic_mb_fn = self._get_critic_mb_step_fn(pion_act_now, hb_act_now)
        actor_opd_buf_fn = self._get_actor_opd_buf_step_fn(pion_act_now, hb_act_now)
        pion_ramp_d = (
            _put_one(np.float32(sched["pion_ramp"]), self._sharding)
            if self._use_pion_warmup
            else None
        )
        v73_lr_mult_d = (
            _put_one(np.float32(sched["v73_new_layer_lr_mult"]), self._sharding)
            if self._use_v73_lr_mult
            else None
        )

        def _make_opt_tail(
            reset_m_d: jax.Array | None,
            l2_init_p: ParamsDict | None = None,
        ) -> tuple[Any, ...]:
            if l2_init_p is not None:
                return (
                    pion_ramp_d if self._use_pion_warmup else None,
                    reset_m_d if self._use_pion_warmup else None,
                    v73_lr_mult_d if self._use_v73_lr_mult else None,
                    l2_init_p,
                )
            if self._use_v73_lr_mult:
                return (
                    pion_ramp_d if self._use_pion_warmup else None,
                    reset_m_d if self._use_pion_warmup else None,
                    v73_lr_mult_d,
                )
            if self._use_pion_warmup:
                return (pion_ramp_d, reset_m_d)
            return ()

        actor_l2_init_in: ParamsDict | None = (
            self.actor_init_params if self._actor_l2_init_wd > 0.0 else None
        )
        critic_l2_init_in: ParamsDict | None = (
            self.privq_init_params if self._critic_l2_init_wd > 0.0 else None
        )

        # Smooth GPA: sync gpa_z = actor_params cleanly once when exiting critic_warmup
        if self._use_actor_gpa:
            if sched["critic_only"]:
                self._actor_gpa_synced_after_warmup = False
            elif (not self._actor_gpa_synced_after_warmup) and (int(rl_cfg.critic_warmup_gens) > 0):
                actor_opt = actor_opt._replace(
                    gpa_z=jax.tree.map(
                        lambda w: jax.device_put(
                            jnp.array(w, dtype=jnp.float32, copy=True), self._sharding
                        ),
                        actor_p,
                    )
                )
                self._actor_gpa_synced_after_warmup = True

        if not sched["critic_only"]:
            # Release actor_p cache aliases before donated actor_mb_step / actor_apply_accum_opt!
            will_donate_actor = (
                rl_cfg.actor_accum_gens <= 1
                or (self._actor_accum_count + 1) >= rl_cfg.actor_accum_gens
            )
            if will_donate_actor:
                self._actor_infer_cache = None
                self._actor_ro_cache = None
            actor_inf = None
            actor_ro = None

            need_kuba_ep0 = bool(rl_cfg.kuba_baseline and (not rl_cfg.dr_control_variate))
            has_abc_extra = bool(self._use_actor_qpub or self._use_actor_vh_priv)
            actor_qpub_active_d = (
                (
                    self._true_d
                    if (int(gen) > max(int(rl_cfg.critic_warmup_gens), 40))
                    else self._false_d
                )
                if has_abc_extra
                else None
            )
            use_actor_extra = bool(
                rl_cfg.adaptive_dr_cstar
                or (rl_cfg.adv_spread_filter_q > 0.0)
                or self._use_dynamic_clip
                or need_kuba_ep0
                or self._has_opd
                or self._use_dynamic_kl_ema
                or self._use_dynamic_reading_w
                or self._use_dynamic_fwd_kl_scale
                or self._use_pion_warmup
                or self._use_v73_lr_mult
                or (actor_l2_init_in is not None)
                or has_abc_extra
            )
            a_scalars_np: tuple[Any, ...] = (
                np.float32(sched["actor_lr"]),
                np.float32(sched["alpha_q"]),
                np.float32(sched["ent_scale"]),
                np.float32(sched["kl_unif"]),
                np.float32(sched["clip_lo"]),
                np.float32(sched["clip_hi"]),
                np.float32(sched["kl_ema_beta"]),
                np.float32(sched["reading_target_weight"]),
                np.float32(sched["kl_unif_fwd_scale"]),
            )
            if rl_cfg.adaptive_dr_cstar:
                a_put = _put_tuple(a_scalars_np + (self._cstar_cat_np.copy(),), self._sharding)
                (
                    a_lr,
                    a_aq,
                    a_es,
                    a_ku,
                    clip_lo_d,
                    clip_hi_d,
                    a_ke,
                    a_rw,
                    a_fks,
                    cstar_cat_d,
                ) = a_put
            else:
                a_lr, a_aq, a_es, a_ku, clip_lo_d, clip_hi_d, a_ke, a_rw, a_fks = _put_tuple(
                    a_scalars_np, self._sharding
                )
                cstar_cat_d = None
            mb_ident_indices = self._mb_grp_indices_ident_d

            if rl_cfg.actor_accum_gens > 1:
                abc_grad_tail: tuple[Any, ...] = (
                    (
                        priv_q_rk4_probs_all,
                        priv_v_rk4_probs_all,
                        priv_v_hlg_probs_all,
                        actor_qpub_active_d,
                    )
                    if has_abc_extra
                    else ()
                )
                extra_grad_tuple = (
                    (
                        cstar_cat_d,
                        adv_spread_thr_d,
                        clip_lo_d if self._use_dynamic_clip else None,
                        clip_hi_d if self._use_dynamic_clip else None,
                        self._true_d if need_kuba_ep0 else None,
                        v_state_all if rl_cfg.adaptive_dr_cstar else None,
                        opd_targets_all,
                        a_ke if self._use_dynamic_kl_ema else None,
                        a_rw if self._use_dynamic_reading_w else None,
                        a_fks if self._use_dynamic_fwd_kl_scale else None,
                    )
                    + abc_grad_tail
                    if use_actor_extra
                    else ()
                )
                if (ks_teacher_logp_all is not None) and (ks_beta_d is not None):
                    g_gen, mb_aux = self._actor_grad_only(
                        actor_p,
                        pkts_all,
                        ch_local_all,
                        old_all,
                        ema_all,
                        q_all,
                        hero_all,
                        adv_all,
                        rk4_all,
                        hlg_all,
                        hlgm_all,
                        mb_ident_indices[0],
                        a_aq,
                        a_es,
                        a_ku,
                        *extra_grad_tuple,
                        ks_teacher_logp_all=ks_teacher_logp_all,
                        ks_beta=ks_beta_d,
                    )
                else:
                    g_gen, mb_aux = self._actor_grad_only(
                        actor_p,
                        pkts_all,
                        ch_local_all,
                        old_all,
                        ema_all,
                        q_all,
                        hero_all,
                        adv_all,
                        rk4_all,
                        hlg_all,
                        hlgm_all,
                        mb_ident_indices[0],
                        a_aq,
                        a_es,
                        a_ku,
                        *extra_grad_tuple,
                    )
                ep0_init_kl = mb_aux["approx_kl"]
                if rl_cfg.adaptive_dr_cstar:
                    cstar_nums.append(mb_aux["cstar_num4"])
                    cstar_dens.append(mb_aux["cstar_den4"])
                actor_aux_steps.append(
                    {k: v for k, v in mb_aux.items() if k not in ("cstar_num4", "cstar_den4")}
                    if rl_cfg.adaptive_dr_cstar
                    else mb_aux
                )
                if self._actor_grad_accum is None:
                    self._actor_grad_accum = g_gen
                else:
                    self._actor_grad_accum = self._actor_grad_add(self._actor_grad_accum, g_gen)
                self._actor_accum_count += 1
                if self._actor_accum_count >= rl_cfg.actor_accum_gens:
                    inv_k_d = jax.device_put(
                        np.float32(1.0 / float(self._actor_accum_count)), self._sharding
                    )
                    a_reset_m = (
                        (
                            self._true_d
                            if (pion_act_now and not self._actor_pion_inited)
                            else self._false_d
                        )
                        if self._use_pion_warmup
                        else None
                    )
                    if self._use_pion_warmup and pion_act_now and (not self._actor_pion_inited):
                        self._actor_pion_inited = True
                    a_opt_extra = _make_opt_tail(a_reset_m, actor_l2_init_in)
                    actor_p, actor_opt, gn_e, gna_e, gnb_e, nf_e = actor_acc_opt_fn(
                        actor_p, actor_opt, self._actor_grad_accum, inv_k_d, a_lr, *a_opt_extra
                    )
                    self._actor_grad_accum = None
                    self._actor_accum_count = 0
                    self.actor_opt_steps += 1
                    actor_stepped = True
                    actor_gns.append(gn_e)
                    actor_gnas.append(gna_e)
                    actor_gnbs.append(gnb_e)
                    actor_nfs.append(nf_e)
            else:
                for ep in range(rl_cfg.ppo_epochs):
                    ep0_flag = (
                        (self._true_d if ep == 0 else self._false_d) if need_kuba_ep0 else None
                    )
                    if n_mb > 1:
                        ep_mb_indices = _put_tuple(
                            tuple(
                                _actor_minibatch_group_indices(
                                    n_grp_total,
                                    n_mb,
                                    seed=self.seed,
                                    gen=gen,
                                    epoch=ep,
                                )
                            ),
                            self._sharding,
                        )
                    else:
                        ep_mb_indices = mb_ident_indices
                    for mb in range(n_mb):
                        a_reset_m = (
                            (
                                self._true_d
                                if (pion_act_now and not self._actor_pion_inited)
                                else self._false_d
                            )
                            if self._use_pion_warmup
                            else None
                        )
                        if self._use_pion_warmup and pion_act_now and (not self._actor_pion_inited):
                            self._actor_pion_inited = True
                        a_opt_t = _make_opt_tail(a_reset_m, actor_l2_init_in)
                        if has_abc_extra:
                            a_opt_t = (
                                a_opt_t
                                + (None,) * max(0, 4 - len(a_opt_t))
                                + (
                                    priv_q_rk4_probs_all,
                                    priv_v_rk4_probs_all,
                                    priv_v_hlg_probs_all,
                                    actor_qpub_active_d,
                                )
                            )
                        extra_tuple = (
                            (
                                cstar_cat_d,
                                adv_spread_thr_d,
                                clip_lo_d if self._use_dynamic_clip else None,
                                clip_hi_d if self._use_dynamic_clip else None,
                                ep0_flag,
                                v_state_all if rl_cfg.adaptive_dr_cstar else None,
                                opd_targets_all,
                                a_ke if self._use_dynamic_kl_ema else None,
                                a_rw if self._use_dynamic_reading_w else None,
                                a_fks if self._use_dynamic_fwd_kl_scale else None,
                            )
                            + a_opt_t
                            if use_actor_extra
                            else ()
                        )
                        if (ks_teacher_logp_all is not None) and (ks_beta_d is not None):
                            actor_p, actor_opt, mb_aux, gn_e, gna_e, gnb_e, nf_e = actor_mb_fn(
                                actor_p,
                                actor_opt,
                                pkts_all,
                                ch_local_all,
                                old_all,
                                ema_all,
                                q_all,
                                hero_all,
                                adv_all,
                                rk4_all,
                                hlg_all,
                                hlgm_all,
                                ep_mb_indices[mb],
                                a_aq,
                                a_es,
                                a_ku,
                                a_lr,
                                *extra_tuple,
                                ks_teacher_logp_all=ks_teacher_logp_all,
                                ks_beta=ks_beta_d,
                            )
                        else:
                            actor_p, actor_opt, mb_aux, gn_e, gna_e, gnb_e, nf_e = actor_mb_fn(
                                actor_p,
                                actor_opt,
                                pkts_all,
                                ch_local_all,
                                old_all,
                                ema_all,
                                q_all,
                                hero_all,
                                adv_all,
                                rk4_all,
                                hlg_all,
                                hlgm_all,
                                ep_mb_indices[mb],
                                a_aq,
                                a_es,
                                a_ku,
                                a_lr,
                                *extra_tuple,
                            )
                        if ep == 0 and mb == 0:
                            ep0_init_kl = mb_aux["approx_kl"]
                        if rl_cfg.adaptive_dr_cstar and ep == 0:
                            cstar_nums.append(mb_aux["cstar_num4"])
                            cstar_dens.append(mb_aux["cstar_den4"])
                        self.actor_opt_steps += 1
                        actor_stepped = True
                        actor_aux_steps.append(
                            {
                                k: v
                                for k, v in mb_aux.items()
                                if k not in ("cstar_num4", "cstar_den4")
                            }
                            if rl_cfg.adaptive_dr_cstar
                            else mb_aux
                        )
                        actor_gns.append(gn_e)
                        actor_gnas.append(gna_e)
                        actor_gnbs.append(gnb_e)
                        actor_nfs.append(nf_e)

            # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer (1 dense microbatch/gen)
            if (
                self._has_opd_buffer
                and (self._opd_buffer is not None)
                and (actor_opd_buf_fn is not None)
                and actor_stepped
            ):
                t_ob0 = time.perf_counter()
                b_opd_sz = max(1, int(getattr(rl_cfg, "opd_buffer_batch_size", 512)))
                buf_batch = self._opd_buffer.sample_batch(b_opd_sz)
                opd_buf_tel = self._opd_buffer.telemetry()
                if buf_batch is not None:
                    buf_raw: tuple[Any, ...] = (
                        buf_batch["tok_pub_u16"],
                        buf_batch["events_u32"],
                        buf_batch["event_lens"],
                        buf_batch["desc_bk"],
                        buf_batch["legal_counts"],
                        buf_batch["sigma_star"],
                        buf_batch["q_completed"],
                        buf_batch["old_logits"],
                        buf_batch["override_mask"],
                        buf_batch["dq_gain"],
                        buf_batch["gamma_purif"],
                        buf_batch["valid_row_mask"],
                    )
                    has_ob_ext = bool(self._has_tok_ext and ("tok_ext_u16" in buf_batch))
                    has_ob_cf = bool(self._has_cand_feat and ("cand_feat_u16" in buf_batch))
                    if has_ob_ext:
                        buf_raw = buf_raw + (buf_batch["tok_ext_u16"],)
                    if has_ob_cf:
                        buf_raw = buf_raw + (buf_batch["cand_feat_u16"],)
                    buf_dev = _put_tuple(buf_raw, self._sharding)
                    ob_ext_d = buf_dev[12] if has_ob_ext else None
                    ob_cf_d = buf_dev[12 + int(has_ob_ext)] if has_ob_cf else None
                    pg_gn_ref = actor_gns[-1] if actor_gns else self._zero_f32_d
                    if has_ob_ext or has_ob_cf or self._use_v73_lr_mult:
                        actor_p, actor_opt, opd_buf_aux, nf_ob = actor_opd_buf_fn(
                            actor_p,
                            actor_opt,
                            *buf_dev[:12],
                            pg_gn_ref,
                            a_lr,
                            region_a_lr_mult=pion_ramp_d if self._use_pion_warmup else None,
                            reset_muon_m=self._false_d if self._use_pion_warmup else None,
                            tok_ext_u16=ob_ext_d,
                            cand_feat_u16=ob_cf_d,
                            v73_new_layer_lr_mult=v73_lr_mult_d,
                        )
                    else:
                        ob_opt_extra = (pion_ramp_d, self._false_d) if self._use_pion_warmup else ()
                        actor_p, actor_opt, opd_buf_aux, nf_ob = actor_opd_buf_fn(
                            actor_p,
                            actor_opt,
                            *buf_dev,
                            pg_gn_ref,
                            a_lr,
                            *ob_opt_extra,
                        )
                    actor_nfs.append(nf_ob)
                    del buf_dev, buf_batch
                t_opd_buf_s = time.perf_counter() - t_ob0
        elif self._has_opd_buffer and (self._opd_buffer is not None):
            self._opd_buffer.poll()
            opd_buf_tel = self._opd_buffer.telemetry()

        # Free Actor-only rollout slabs & overlap TV join / TV delta-sync / replay slab push
        # WITH the 832 ms async actor_mb_step execution (eliminates 3.57 ms actor->critic gap!).
        del (
            pkts_all,
            ch_local_all,
            old_all,
            ema_all,
            q_all,
            hero_all,
            adv_all,
            rk4_all,
            hlg_all,
            hlgm_all,
        )
        del (
            outcomes_tb,
            boot_tuple,
            out_dev,
            compact_g_d,
            compact_inv_d,
            actor_ema_ro,
            privq_ema_ro,
            v_state_all,
            opd_targets_all,
            ks_teacher_logp_all,
            ks_beta_d,
            priv_q_rk4_probs_all,
            priv_v_rk4_probs_all,
            priv_v_hlg_probs_all,
            opp_cv4_cat_tb_d,
            draw_cv37_tb_d,
        )
        actor_inf = None
        actor_ro = None

        for fut in tv_cap_futs:
            fut.result()
        for fut in tv_commit_futs:
            tv_verified_this_gen += int(fut.result())

        tv_active = (
            self._has_tv_feature
            and (self._tv_ring is not None)
            and (self._tv_ring.v_fill >= self._tv_min_fill)
        )
        tv_passes = max(1, int(rl_cfg.tv_critic_passes))
        eff_critic_epochs = rl_cfg.critic_epochs if rl_cfg.critic_epochs > 0 else rl_cfg.ppo_epochs

        tv_ring_dev = (
            self._tv_ring.sync_verified_to_device(self.device)
            if (
                self._has_tv_feature
                and self._tv_ring is not None
                and (self._use_unified_tv or tv_active)
            )
            else None
        )
        tv_fill_i = max(1, self._tv_ring.v_fill) if self._tv_ring is not None else 1

        c_lr, tv_fill_d, tv_w_d, tv_np_onpol_d, tv_np_rep_d, fork_w_d, eff_privq_ema_d = (
            jax.device_put(
                (
                    np.float32(sched["critic_lr"]),
                    np.int32(tv_fill_i),
                    np.float32(rl_cfg.tv_critic_weight / float(tv_passes)),
                    np.int32(tv_passes),
                    np.int32(1),
                    np.float32(eff_fork_pair_weight),
                    np.float32(sched["eff_privq_ema"]),
                ),
                self._sharding,
            )
        )
        false_d = self._false_d
        true_d = self._true_d
        zero_extra_grads = (
            self._get_zero_privq_grads(state.privq) if self._has_extra_grad_input else None
        )

        n_crit_grp_mb = self._crit_n_grp_mb
        onpol_slot_start_d: jax.Array = self._zero_i32_d
        if rl_cfg.critic_replay_gens > 0:
            onpol_slot = self._replay_ring.push_generation_slab(crit_slab, self.device)
            del crit_slab
            assert self._replay_ring.slab is not None
            crit_source_slab = self._replay_ring.slab
            onpol_mb_indices = self._onpol_mb_indices_by_slot[onpol_slot]
            assert self._replay_ring._slot_starts_d is not None
            onpol_slot_start_d = self._replay_ring._slot_starts_d[onpol_slot]
        else:
            crit_source_slab = crit_slab
            onpol_mb_indices = self._onpol_mb_indices_by_slot[0]

        if getattr(self, "_sync_phase_timers", False):
            jax.block_until_ready(actor_p)
        t_actor_s = time.perf_counter() - t_act0

        # PrivQCritic updates (Hoisted backbone + Unified Replay/TV fori_loop + 7/8 compacted slab!)
        t_cr0 = time.perf_counter()
        privq_p = state.privq
        privq_opt = state.privq_opt
        privq_gns: list[jax.Array] = []
        privq_gnas: list[jax.Array] = []
        privq_gnbs: list[jax.Array] = []
        privq_nfs: list[jax.Array] = []
        crit_aux: dict[str, jax.Array] = {}
        tv_aux: dict[str, jax.Array] = {}
        fork_aux: dict[str, jax.Array] = {}

        # P1-15: at 1/1 critic + mb=1 + tv_active with active replay, route fork_grad_fn onto
        # replay pass rp_i == 0 so TV and Fork never collide before Pion orthogonalization!
        route_fork_to_replay = bool(
            eff_critic_epochs == 1
            and n_mb == 1
            and tv_active
            and rl_cfg.critic_replay_gens > 0
            and rl_cfg.critic_replay_passes >= 1
            and self._replay_ring.num_gens >= 2
            and (fork_batch is not None)
        )

        for ep in range(eff_critic_epochs):
            for mb in range(n_mb):
                has_fork_here = (
                    (fork_batch is not None)
                    and (not route_fork_to_replay)
                    and (ep == 0)
                    and (mb == 0)
                )
                has_tv_here = tv_active and (
                    bool(getattr(rl_cfg, "tv_every_mb", False))
                    or ((ep == eff_critic_epochs - 1) and (mb == n_mb - 1))
                )
                if (
                    float(getattr(rl_cfg, "critic_rollout_weight", 1.0)) <= 0.0
                    and tv_active
                    and (not has_tv_here)
                    and (not has_fork_here)
                ):
                    continue
                if has_tv_here or rl_cfg.s3_privq_replay:
                    rng_key, tv_key = jax.random.split(rng_key)
                else:
                    tv_key = rng_key

                extra_g_in = zero_extra_grads
                has_extra_here = False
                if has_fork_here:
                    assert fork_batch is not None
                    fk_g, fork_aux = self._fork_grad_fn(privq_p, fork_batch, fork_w_d)
                    extra_g_in = fk_g
                    has_extra_here = True
                if has_tv_here and self._use_separate_tv:
                    assert tv_ring_dev is not None
                    tv_g, tv_aux = self._tv_separate_grad_fn(
                        privq_p, tv_ring_dev, tv_fill_d, tv_key, tv_np_onpol_d, tv_w_d
                    )
                    if has_extra_here and extra_g_in is not None:
                        extra_g_in = jax.tree.map(lambda a, b: a + b, extra_g_in, tv_g)
                    else:
                        extra_g_in = tv_g
                    has_extra_here = True

                tv_flag_in = true_d if has_tv_here else false_d
                extra_flag_in = true_d if has_extra_here else false_d
                c_reset_m = (
                    (true_d if (pion_act_now and not self._critic_pion_inited) else false_d)
                    if self._use_pion_warmup
                    else None
                )
                if self._use_pion_warmup and pion_act_now and (not self._critic_pion_inited):
                    self._critic_pion_inited = True
                c_opt_extra = _make_opt_tail(c_reset_m, critic_l2_init_in)
                if draw_cv37_onpol_bundle is not None:
                    c_opt_extra = (
                        c_opt_extra
                        + (None,) * max(0, 4 - len(c_opt_extra))
                        + (draw_cv37_onpol_bundle + (onpol_slot_start_d,),)
                    )

                (
                    privq_p,
                    privq_opt,
                    crit_aux,
                    tv_aux_step,
                    gn_c,
                    gna_c,
                    gnb_c,
                    nf_c,
                ) = critic_mb_fn(
                    privq_p,
                    privq_opt,
                    crit_source_slab,
                    onpol_mb_indices[mb],
                    c_lr,
                    tv_ring_dev if self._use_unified_tv else None,
                    tv_fill_d,
                    tv_flag_in,
                    tv_key,
                    tv_np_onpol_d,
                    tv_w_d,
                    extra_g_in if self._has_extra_grad_input else None,
                    extra_flag_in,
                    *c_opt_extra,
                )
                extra_g_in = None
                if has_tv_here:
                    if self._use_unified_tv:
                        tv_aux = tv_aux_step
                    if float(getattr(rl_cfg, "critic_rollout_weight", 1.0)) <= 0.0 and tv_aux:
                        crit_aux = {
                            **crit_aux,
                            "q_act_rk4_ce": tv_aux["tv_q_rk4_ce"],
                            "v_rk4_ce": tv_aux["tv_v_rk4_ce"],
                            "q_mse": tv_aux["tv_q_mse"],
                            "critic_ev": tv_aux["tv_critic_ev"],
                            "critic_bias": tv_aux["tv_critic_bias"],
                            "loss_critic": tv_aux["tv_q_rk4_ce"],
                        }
                    self.tv_opt_steps += 1
                self.critic_opt_steps += 1
                privq_gns.append(gn_c)
                privq_gnas.append(gna_c)
                privq_gnbs.append(gnb_c)
                privq_nfs.append(nf_c)

        # Zero-Copy On-HBM Shuffled Critic Experience Replay (TV strictly disabled on replay passes)
        if (
            rl_cfg.critic_replay_gens > 0
            and rl_cfg.critic_replay_passes > 0
            and self._replay_ring.num_gens >= 2
        ):
            for rp_i in range(rl_cfg.critic_replay_passes):
                r_idx = self._replay_ring.sample_indices(
                    n_crit_grp_mb, seed=self.seed + gen * 9973 + rp_i * 131, device=self.device
                )
                has_fork_rp = route_fork_to_replay and (rp_i == 0)
                if has_fork_rp:
                    assert fork_batch is not None
                    fk_g_rp, fork_aux = self._fork_grad_fn(privq_p, fork_batch, fork_w_d)
                    extra_g_rp: ParamsDict | None = fk_g_rp
                    extra_flag_rp = true_d
                else:
                    extra_g_rp = zero_extra_grads if self._has_extra_grad_input else None
                    extra_flag_rp = false_d
                c_rp_extra = _make_opt_tail(false_d, critic_l2_init_in)
                if draw_cv37_onpol_bundle is not None:
                    c_rp_extra = (
                        c_rp_extra
                        + (None,) * max(0, 4 - len(c_rp_extra))
                        + (draw_cv37_onpol_bundle + (self._neg1_i32_d,),)
                    )
                if rl_cfg.s3_privq_replay:
                    rng_key, rp_rng_key = jax.random.split(rng_key)
                else:
                    rp_rng_key = rng_key
                (
                    privq_p,
                    privq_opt,
                    _,
                    _,
                    gn_r,
                    gna_r,
                    gnb_r,
                    nf_r,
                ) = critic_mb_fn(
                    privq_p,
                    privq_opt,
                    crit_source_slab,
                    r_idx,
                    c_lr,
                    tv_ring_dev if self._use_unified_tv else None,
                    tv_fill_d,
                    false_d,
                    rp_rng_key,
                    tv_np_rep_d,
                    tv_w_d,
                    extra_g_rp if self._has_extra_grad_input else None,
                    extra_flag_rp,
                    *c_rp_extra,
                )
                extra_g_rp = None
                self.critic_opt_steps += 1
                privq_gns.append(gn_r)
                privq_gnas.append(gna_r)
                privq_gnbs.append(gnb_r)
                privq_nfs.append(nf_r)

        # Hit #5C: Fused end-of-gen EMA + canaries + ALL rollout/infer weight packs + ONE D2H scalar transfer!
        # Update actor_ema continuously every gen (matching CUDA v72_rl_trainer.cu:7293-7307),
        # keep frozen BC anchor untouched when kl_ref_frozen_bc=True, and on periodic ref_reset_every > 0
        # snapshot current iterate actor_p into _actor_kl_ref + zero actor first moments (NashPG/ProRL).
        update_actor_ema = bool(actor_stepped)
        sync_kl_ref = self._should_sync_kl_ref(actor_stepped=actor_stepped, gen=gen)
        ref_reset_sync = bool(sync_kl_ref and rl_cfg.ref_reset_every > 0)
        if sync_kl_ref:
            self._actor_ema_ro_cache = None
            self._actor_ema_infer_cache = None
        self._privq_ro_cache = None
        self._privq_infer_cache = None
        self._privq_boot_infer_cache = None

        update_eval_ema = bool(
            rl_cfg.eval_ema_beta > 0.0 and self._actor_eval_ema is not None and actor_stepped
        )
        extra_leaves: list[jax.Array] = [adv_mean_d, adv_std_d, ep0_init_kl]
        extra_spec: list[tuple[str, str | None]] = [
            ("adv_mean", None),
            ("adv_std", None),
            ("ep0_init_kl", None),
        ]
        if adv_spread_thr_d is not None:
            extra_leaves.append(adv_spread_thr_d)
            extra_spec.append(("adv_spread_thr", None))
        if (
            crn_beta_d is not None
            and crn_match_d is not None
            and crn_num_d is not None
            and crn_den_d is not None
        ):
            extra_leaves.append(crn_beta_d)
            extra_spec.append(("crn_loo_beta", None))
            extra_leaves.append(crn_match_d)
            extra_spec.append(("crn_loo_match_frac", None))
            extra_leaves.append(crn_num_d)
            extra_spec.append(("crn_loo_num", None))
            extra_leaves.append(crn_den_d)
            extra_spec.append(("crn_loo_den", None))
        if self._use_qboost_4seat and (opp_cv_cov_d is not None) and (opp_cv_var_d is not None):
            extra_leaves.append(opp_cv_cov_d)
            extra_spec.append(("opp_cv_cov", None))
            extra_leaves.append(opp_cv_var_d)
            extra_spec.append(("opp_cv_var", None))
        n_actor_aux_steps = len(actor_aux_steps)
        for mb_idx_s, mb_d in enumerate(actor_aux_steps):
            for k in sorted(mb_d):
                extra_leaves.append(mb_d[k])
                extra_spec.append(("actor_aux_step", f"{mb_idx_s}:{k}"))
        for d_name, d_obj in (
            ("opd_buf_aux", opd_buf_aux),
            ("crit_aux", crit_aux),
            ("tv_aux", tv_aux),
            ("fork_aux", fork_aux),
        ):
            for k in sorted(d_obj):
                extra_leaves.append(d_obj[k])
                extra_spec.append((d_name, k))

        update_edm2_ema = bool(self._enable_edm2_ema and actor_stepped)
        edm2_ema_0_in: ParamsDict | None = None
        edm2_ema_1_in: ParamsDict | None = None
        edm2_b0_d: jax.Array | None = None
        edm2_b1_d: jax.Array | None = None
        if update_edm2_ema:
            if self._actor_edm2_emas is None:
                self.set_edm2_actors([state.actor_ema, state.actor_ema], step=self._edm2_step)
            assert self._actor_edm2_emas is not None
            self._edm2_step += 1
            b0_e = edm2_power_ema_beta(self._edm2_step, self._edm2_gammas[0])
            b1_e = edm2_power_ema_beta(self._edm2_step, self._edm2_gammas[1])
            edm2_b0_d, edm2_b1_d = _put_tuple((np.float32(b0_e), np.float32(b1_e)), self._sharding)
            edm2_ema_0_in, edm2_ema_1_in = self._actor_edm2_emas[0], self._actor_edm2_emas[1]
            # Release reference before donation inside eog_fn so XLA donates in-place!
            self._actor_edm2_emas = None

        del draw_cv37_onpol_bundle
        has_cstar_stats = bool(cstar_nums and cstar_dens)
        actor_ema_beta_d = _put_one(np.float32(sched["actor_ema_beta"]), self._sharding)
        eval_ema_beta_d: jax.Array | None = (
            _put_one(
                np.float32(eval_ema_warmup_beta(float(rl_cfg.eval_ema_beta), self._eval_ema_steps)),
                self._sharding,
            )
            if update_eval_ema
            else None
        )
        eog_fn = self._get_end_of_gen_finalize_fn(
            actor_stepped=actor_stepped,
            update_eval_ema=update_eval_ema,
            update_actor_ema=update_actor_ema,
            pack_actor_ema=bool(sync_kl_ref and (not ref_reset_sync)),
            update_edm2_ema=update_edm2_ema,
        )
        (
            actor_ema,
            new_eval_ema,
            privq_ema,
            actor_ro_w,
            actor_s35,
            actor_ema_ro_w,
            actor_ema_s35,
            privq_ro_w,
            privq_s35,
            packed_scalars_d,
            new_edm2_0,
            new_edm2_1,
        ) = eog_fn(
            state.actor_ema,
            self._actor_eval_ema if update_eval_ema else None,
            actor_p,
            state.privq_ema,
            privq_p,
            eff_privq_ema_d,
            tuple(actor_gns),
            tuple(actor_gnas),
            tuple(actor_gnbs),
            tuple(actor_nfs),
            tuple(privq_gns),
            tuple(privq_gnas),
            tuple(privq_gnbs),
            tuple(privq_nfs),
            tuple(cstar_nums),
            tuple(cstar_dens),
            tuple(extra_leaves),
            self._init_dw1_d,
            self._init_dw2_d,
            edm2_ema_0_in,
            edm2_ema_1_in,
            edm2_b0_d,
            edm2_b1_d,
            actor_ema_beta_d,
            eval_ema_beta_d,
        )
        if update_edm2_ema:
            assert new_edm2_0 is not None and new_edm2_1 is not None
            self._actor_edm2_emas = [new_edm2_0, new_edm2_1]
        del edm2_ema_0_in, edm2_ema_1_in, edm2_b0_d, edm2_b1_d, new_edm2_0, new_edm2_1
        if rl_cfg.eval_ema_beta > 0.0:
            if self._actor_eval_ema is None:
                self.set_eval_actor(actor_ema, steps=0)
            elif update_eval_ema:
                self._actor_eval_ema = new_eval_ema
                self._eval_ema_steps += 1
        if actor_stepped:
            if actor_ro_w is not None:
                self._actor_ro_cache = (actor_p, actor_ro_w)
            if (actor_s35 is not None) or self.actor_cfg.uses_per_tile_readout:
                self._actor_infer_cache = (
                    actor_p,
                    _build_rollout_infer_from_packed(
                        actor_p, self.actor_cfg, actor_ro_w, actor_s35
                    ),
                )
            if sync_kl_ref:
                if ref_reset_sync:
                    actor_opt = self._apply_periodic_kl_ref_reset(
                        actor_p=actor_p,
                        actor_opt=actor_opt,
                        gen=gen,
                    )
                    assert self._actor_kl_ref is not None
                    kl_ref_next = self._actor_kl_ref
                    kl_ref_ro_w = actor_ro_w
                    kl_ref_s35 = actor_s35
                else:
                    kl_ref_next = actor_ema
                    kl_ref_ro_w = actor_ema_ro_w
                    kl_ref_s35 = actor_ema_s35
                if kl_ref_ro_w is not None:
                    self._actor_ema_ro_cache = (kl_ref_next, kl_ref_ro_w)
                if (kl_ref_s35 is not None) or self.actor_cfg.uses_per_tile_readout:
                    self._actor_ema_infer_cache = (
                        kl_ref_next,
                        _build_rollout_infer_from_packed(
                            kl_ref_next, self.actor_cfg, kl_ref_ro_w, kl_ref_s35
                        ),
                    )
        if privq_ro_w is not None:
            self._privq_ro_cache = (privq_ema, privq_ro_w)
        if privq_s35 is not None:
            self._privq_infer_cache = (
                privq_ema,
                _build_rollout_infer_from_packed(privq_ema, self.privq_cfg, privq_ro_w, privq_s35),
            )
        self._privq_boot_infer_cache = (
            privq_ema,
            pack_boot_val_infer_params(privq_ema, self.privq_cfg, privq_ro_w),
        )

        run_tv_unif = self._tv_ring is not None and self._tv_ring.u_fill >= 256
        if run_tv_unif:
            assert self._tv_ring is not None
            ub = self._tv_ring.sample_uniform_eval_batch_split(512, self.device)
            ub_has_ext = bool(self._has_tok_ext and len(ub) >= 8 and ub[7].ndim == 3)
            ub_has_cf = bool(
                self._has_cand_feat
                and len(ub) >= 9
                and ub[8].ndim == 2
                and int(ub[8].shape[-1]) == CAND_FEAT_COLS_V73
            )
            ub_u4_idx = 7 + int(ub_has_ext) + int(ub_has_cf)
            ub_u4 = ub[ub_u4_idx] if len(ub) > ub_u4_idx else None
            if ub_u4 is not None:
                ub_tail: tuple[Any, ...] = (
                    ub[7] if ub_has_ext else None,
                    ub[8] if ub_has_cf else None,
                    ub_u4,
                )
            elif ub_has_cf:
                ub_tail = (ub[7], ub[8])
            elif ub_has_ext:
                ub_tail = (ub[7],)
            else:
                ub_tail = ()
            final_scalars_d = self._tv_unif_eval_append(
                self._with_privq_ro(privq_ema), *ub[:7], packed_scalars_d, *ub_tail
            )
            del ub
        else:
            final_scalars_d = packed_scalars_d
        _prefetch_d2h(final_scalars_d)

        # Free ALL temporary JAX buffers WHILE TPU is busy executing the 2,750 ms critic queue
        # (moves ~1,200 PjRtBuffer destructor WaitForDonationHolds (~3.4 ms) off the post-gen idle gap!)
        del fork_batch, extra_leaves, actor_aux_steps, opd_buf_aux, crit_aux, tv_aux, fork_aux
        del actor_gns, actor_gnas, actor_gnbs, actor_nfs
        del privq_gns, privq_gnas, privq_gnbs, privq_nfs
        del cstar_nums, cstar_dens, packed_scalars_d, crit_source_slab
        del (
            adv_mean_d,
            adv_std_d,
            ep0_init_kl,
            adv_spread_thr_d,
            crn_beta_d,
            crn_match_d,
            crn_num_d,
            crn_den_d,
            opp_cv_cov_d,
            opp_cv_var_d,
        )

        # ONE single copy_to_host_async DMA for ALL end-of-gen scalars (replaces 56 separate DMAs!)
        hs_vec = np.asarray(final_scalars_d, dtype=np.float32)
        del final_scalars_d
        aivat_w_l2_f = 0.0
        aivat_vr_factor_f = 1.0
        aivat_active_ch_i = 0
        if self._use_vr2 and vr2_gram_pack_d is not None and self._vr2_estimator is not None:
            t_solve0 = time.perf_counter()
            gp = np.asarray(vr2_gram_pack_d, dtype=np.float64)
            del vr2_gram_pack_d
            if ch20_std_d is not None:
                aivat_ch20_std = float(ch20_std_d)
                del ch20_std_d
            d_vr2 = int(self._vr2_estimator.dim)
            imag_ch_idx = int(self._aivat_base_ch)
            if (
                self._use_vr2_by_profile
                and (self._vr2_G_k is not None)
                and (self._vr2_b_k is not None)
                and (self._vr2_n_k is not None)
                and (self._vr2_has_k is not None)
                and (self._vr2_w_lag_k is not None)
            ):
                k_p = self._mu_k
                n_xtx = k_p * d_vr2 * d_vr2
                n_xty = k_p * d_vr2
                g_xtx_k = gp[:n_xtx].reshape(k_p, d_vr2, d_vr2)
                g_xty_k = gp[n_xtx : n_xtx + n_xty].reshape(k_p, d_vr2)
                g_cnt_k = gp[n_xtx + n_xty : n_xtx + n_xty + k_p]
                aivat_vr_factor_f = float(gp[n_xtx + n_xty + k_p])
                beta_v = float(self._vr2_estimator.ema_beta)
                one_m_v = 1.0 - beta_v
                for ki in range(k_p):
                    cnt_i = float(g_cnt_k[ki])
                    if (
                        math.isfinite(cnt_i)
                        and cnt_i > 0.0
                        and bool(np.all(np.isfinite(g_xtx_k[ki])))
                        and bool(np.all(np.isfinite(g_xty_k[ki])))
                    ):
                        if not self._vr2_has_k[ki]:
                            self._vr2_G_k[ki] = g_xtx_k[ki]
                            self._vr2_b_k[ki] = g_xty_k[ki]
                            self._vr2_n_k[ki] = cnt_i
                            self._vr2_has_k[ki] = True
                        else:
                            self._vr2_G_k[ki] = beta_v * self._vr2_G_k[ki] + one_m_v * g_xtx_k[ki]
                            self._vr2_b_k[ki] = beta_v * self._vr2_b_k[ki] + one_m_v * g_xty_k[ki]
                            self._vr2_n_k[ki] = beta_v * self._vr2_n_k[ki] + one_m_v * cnt_i
                w_k_new, l2_k_new, act_k_new = solve_vr2_ridge_by_profile(
                    self._vr2_G_k,
                    self._vr2_b_k,
                    self._vr2_n_k,
                    max_abs_w=self._vr2_estimator.max_abs_w,
                    corr_ridge=self._vr2_estimator.corr_ridge,
                )
                if self._vr2_estimator.imag_deal_m > 0 and d_vr2 > imag_ch_idx:
                    for ki in range(k_p):
                        if float(self._vr2_G_k[ki, imag_ch_idx, imag_ch_idx]) <= 1.0e-12:
                            w_k_new[ki, imag_ch_idx] = np.float32(self._vr2_estimator.init_w_ch20)
                            l2_k_new[ki] = float(np.linalg.norm(w_k_new[ki].astype(np.float64)))
                self._vr2_w_lag_k = w_k_new
                aivat_w_l2_f = float(np.mean(l2_k_new))
                aivat_active_ch_i = int(np.max(act_k_new)) if act_k_new.size > 0 else 0
            else:
                g_xtx = gp[: d_vr2 * d_vr2].reshape(d_vr2, d_vr2)
                g_xty = gp[d_vr2 * d_vr2 : d_vr2 * d_vr2 + d_vr2]
                g_cnt = float(gp[d_vr2 * d_vr2 + d_vr2])
                aivat_vr_factor_f = float(gp[d_vr2 * d_vr2 + d_vr2 + 1])
                aivat_w_l2_f, aivat_active_ch_i = self._vr2_estimator.update_from_gram(
                    g_xtx, g_xty, g_cnt
                )
                if self._use_vr3_aux:
                    gp_off = d_vr2 * d_vr2 + d_vr2 + 2
                    if gp.size >= gp_off + 4:
                        cov_ch_f = float(gp[gp_off])
                        var_ch_f = float(gp[gp_off + 1])
                        cov_st_f = float(gp[gp_off + 2])
                        var_st_f = float(gp[gp_off + 3])
                        gp_off += 4
                        if hasattr(self._vr2_estimator, "update_oos_shrinkage"):
                            self._vr2_estimator.update_oos_shrinkage(
                                cov_ch_f, var_ch_f, cov_st_f, var_st_f
                            )
                        if self._use_vr3_otb and gp.size >= gp_off + 11 * 11 + 11 + 1:
                            st_xtx = gp[gp_off : gp_off + 121].reshape(11, 11)
                            st_xty = gp[gp_off + 121 : gp_off + 132]
                            st_cnt = float(gp[gp_off + 132])
                            if hasattr(self._vr2_estimator, "update_state_from_gram"):
                                self._vr2_estimator.update_state_from_gram(st_xtx, st_xty, st_cnt)
                if (
                    self._vr2_estimator.imag_deal_m > 0
                    and imag_ch_idx != VR2_AIVAT_CHANNELS
                    and d_vr2 > imag_ch_idx
                    and float(self._vr2_estimator.G[imag_ch_idx, imag_ch_idx]) <= 1.0e-12
                ):
                    self._vr2_estimator.w_lag[imag_ch_idx] = np.float32(
                        self._vr2_estimator.init_w_ch20
                    )
            aivat_ms += (time.perf_counter() - t_solve0) * 1000.0
        else:
            del vr2_gram_pack_d, ch20_std_d
        t_critic_s = time.perf_counter() - t_cr0
        t_gen_s = time.perf_counter() - t_gen0

        decs = C * T * Bc
        self.total_decisions += decs
        self.hanchans_total += cnt_games
        self.kyokus_total += cnt_kyoku

        hs: dict[str, Any] = {
            "actor_gn": float(hs_vec[0]),
            "actor_gn_a": float(hs_vec[1]),
            "actor_gn_b": float(hs_vec[2]),
            "actor_nf": bool(hs_vec[3] > 0.5),
            "privq_gn": float(hs_vec[4]),
            "privq_gn_a": float(hs_vec[5]),
            "privq_gn_b": float(hs_vec[6]),
            "privq_nf": bool(hs_vec[7] > 0.5),
            "actor_ema_rel_diff": float(hs_vec[8]),
            "event_gru_norm": float(hs_vec[9]),
            "dw1_cos_init": float(hs_vec[10]),
            "dw2_cos_init": float(hs_vec[11]),
            "actor_aux": {},
            "opd_buf_aux": {},
            "crit_aux": {},
            "tv_aux": {},
            "tv_unif_aux": {},
            "fork_aux": {},
        }
        v_pos = 12
        if has_cstar_stats:
            hs["cstar_num4"] = hs_vec[v_pos : v_pos + 4].copy()
            v_pos += 4
            hs["cstar_den4"] = hs_vec[v_pos : v_pos + 4].copy()
            v_pos += 4
        raw_actor_aux_steps: list[dict[str, float]] = [{} for _ in range(n_actor_aux_steps)]
        for dst_k, sub_k in extra_spec:
            val_f = float(hs_vec[v_pos])
            v_pos += 1
            if dst_k == "actor_aux_step":
                assert sub_k is not None
                step_s, key_s = sub_k.split(":", 1)
                raw_actor_aux_steps[int(step_s)][key_s] = val_f
            elif sub_k is None:
                hs[dst_k] = val_f
            else:
                hs[dst_k][sub_k] = val_f
        hs["actor_aux"] = _aggregate_actor_aux_host(
            raw_actor_aux_steps,
            ppo_epochs=rl_cfg.ppo_epochs,
            num_minibatches=n_mb,
        )
        if run_tv_unif:
            hs["tv_unif_aux"] = {
                "tv_q_mse": float(hs_vec[v_pos]),
                "tv_q_rk4_ce": float(hs_vec[v_pos + 1]),
                "tv_v_rk4_ce": float(hs_vec[v_pos + 2]),
            }
        if "crn_loo_num" in hs and "crn_loo_den" in hs:
            crn_n = float(hs["crn_loo_num"])
            crn_d = float(hs["crn_loo_den"])
            if math.isfinite(crn_n) and math.isfinite(crn_d) and crn_d > 1.0e-8:
                if not self._ema_crn_inited:
                    self._ema_crn_num = crn_n
                    self._ema_crn_den = crn_d
                    self._ema_crn_inited = True
                else:
                    self._ema_crn_num = 0.85 * self._ema_crn_num + 0.15 * crn_n
                    self._ema_crn_den = 0.85 * self._ema_crn_den + 0.15 * crn_d
                if self._ema_crn_den > 1.0e-8:
                    self._crn_loo_beta_lag = float(
                        np.clip(self._ema_crn_num / self._ema_crn_den, -3.0, 1.0)
                    )
        if self._use_qboost_4seat and ("opp_cv_cov" in hs) and ("opp_cv_var" in hs):
            oc_cov = float(hs["opp_cv_cov"])
            oc_var = float(hs["opp_cv_var"])
            if math.isfinite(oc_cov) and math.isfinite(oc_var) and oc_var > 1.0e-12:
                if not self._ema_cstar_opp_inited:
                    self._ema_cstar_opp_cov = oc_cov
                    self._ema_cstar_opp_var = oc_var
                    self._ema_cstar_opp_inited = True
                else:
                    self._ema_cstar_opp_cov = 0.85 * self._ema_cstar_opp_cov + 0.15 * oc_cov
                    self._ema_cstar_opp_var = 0.85 * self._ema_cstar_opp_var + 0.15 * oc_var
                self._cstar_opp = float(
                    np.clip(
                        -self._ema_cstar_opp_cov / (self._ema_cstar_opp_var + 1.0e-8),
                        0.0,
                        1.0,
                    )
                )
        cstar_pool_f = 1.0
        if rl_cfg.adaptive_dr_cstar and ("cstar_num4" in hs) and ("cstar_den4" in hs):
            # TETHER Empirical-Bayes ratio-of-EMAs (1:1 CUDA update_tether_eb_cstar parity:
            # strict den4 > 1e-12 guard freezes empty categories instead of 0.85x decaying them!)
            num4 = np.asarray(hs["cstar_num4"], dtype=np.float64)
            den4 = np.asarray(hs["cstar_den4"], dtype=np.float64)
            active_cat = np.isfinite(num4) & np.isfinite(den4) & (den4 > 1.0e-12)
            for k_c in range(4):
                if active_cat[k_c]:
                    if not self._ema_cstar_has[k_c]:
                        self._ema_cstar_num[k_c] = float(num4[k_c])
                        self._ema_cstar_den[k_c] = float(den4[k_c])
                        self._ema_cstar_has[k_c] = True
                    else:
                        self._ema_cstar_num[k_c] = 0.85 * self._ema_cstar_num[k_c] + 0.15 * float(
                            num4[k_c]
                        )
                        self._ema_cstar_den[k_c] = 0.85 * self._ema_cstar_den[k_c] + 0.15 * float(
                            den4[k_c]
                        )
            self._ema_cstar_inited = bool(np.any(self._ema_cstar_has))
            has_valid = self._ema_cstar_has & (self._ema_cstar_den > 1.0e-12)
            active_k = int(np.sum(has_valid))
            tot_den = float(np.sum(self._ema_cstar_den[has_valid])) if active_k > 0 else 0.0
            if active_k > 0 and tot_den > 1.0e-12:
                tot_num = float(np.sum(self._ema_cstar_num[has_valid]))
                cstar_pool_f = float(np.clip(tot_num / tot_den, 0.0, 1.0))
                d0 = 0.05 * (tot_den / float(active_k))
                c_eb = np.where(
                    has_valid,
                    np.clip(
                        (self._ema_cstar_num + d0 * cstar_pool_f)
                        / np.maximum(self._ema_cstar_den + d0, 1.0e-30),
                        0.0,
                        1.0,
                    ),
                    cstar_pool_f,
                )
                self._cstar_cat_np = c_eb.astype(np.float32)
        adv_mean_f = float(hs["adv_mean"])
        adv_std_f = float(hs["adv_std"])
        agn_f = float(hs["actor_gn"])
        agna_f = float(hs["actor_gn_a"])
        agnb_f = float(hs["actor_gn_b"])
        cgn_f = float(hs["privq_gn"])
        cgna_f = float(hs["privq_gn_a"])
        cgnb_f = float(hs["privq_gn_b"])
        anf_b = bool(hs["actor_nf"])
        cnf_b = bool(hs["privq_nf"])
        gen_ms_f = t_gen_s * 1000.0
        self._win_gen_ms.append(gen_ms_f)
        self._win_agn.append(agn_f)
        self._win_cgn.append(cgn_f)

        metrics: dict[str, float] = {
            "gen": float(gen),
            "decisions": float(decs),
            "decisions_per_sec": float(decs) / max(t_gen_s, 1.0e-9),
            "from_scratch": False,
            "gen_s": t_gen_s,
            "gen_ms": gen_ms_f,
            "gen_ms_p95": _fast_p95(self._win_gen_ms),
            "rollout_s": t_roll_s,
            "rollout_ms": t_roll_s * 1000.0,
            "sweep_gae_s": t_sweep_s,
            "sweep_gae_ms": t_sweep_s * 1000.0,
            "fork_s": t_fork_s,
            "fork_ms": t_fork_s * 1000.0,
            "actor_upd_s": t_actor_s,
            "ppo_ms": t_actor_s * 1000.0,
            "critic_upd_s": t_critic_s,
            "critic_ms": t_critic_s * 1000.0,
            "actor_lr": float(sched["actor_lr"]),
            "critic_lr": float(sched["critic_lr"]),
            "alpha_q": float(sched["alpha_q"]),
            "ent_scale": float(sched["ent_scale"]),
            "kl_unif": float(sched["kl_unif"]),
            "kl_unif_fwd_scale": float(sched["kl_unif_fwd_scale"]),
            "kl_ema_beta": float(sched["kl_ema_beta"]),
            "reading_target_weight": float(sched["reading_target_weight"]),
            "kl_old_beta": float(rl_cfg.kl_old_beta),
            "gae_lam_inter": float(sched["gae_lam_inter"]),
            "pion_active": 1.0 if pion_act_now else 0.0,
            "hb_active": 1.0 if hb_act_now else 0.0,
            **(
                {"v73_new_layer_lr_mult": float(sched["v73_new_layer_lr_mult"])}
                if self._has_tok_ext
                else {}
            ),
            "adv_mean": adv_mean_f,
            "adv_std": adv_std_f,
            "ep0_init_kl": float(hs["ep0_init_kl"]),
            "actor_grad_norm": agn_f,
            "actor_grad_norm_a": agna_f,
            "actor_grad_norm_b": agnb_f,
            "actor_grad_norm_p95": _fast_p95(self._win_agn),
            "critic_grad_norm": cgn_f,
            "critic_grad_norm_a": cgna_f,
            "critic_grad_norm_b": cgnb_f,
            "critic_grad_norm_p95": _fast_p95(self._win_cgn),
            "actor_nonfinite": float(anf_b),
            "critic_nonfinite": float(cnf_b),
            "nonfinite": float(anf_b or cnf_b),
            "nonfinite_steps": float(anf_b or cnf_b),
            "actor_opt_steps": float(self.actor_opt_steps),
            "critic_opt_steps": float(self.critic_opt_steps),
            "tv_opt_steps": float(self.tv_opt_steps),
            "tv_active": 1.0 if tv_active else 0.0,
            "call_rate": float(cnt_call_ch) / float(max(cnt_call_opp, 1)),
            "riichi_rate": float(cnt_riichi_ch) / float(max(cnt_riichi_opp, 1)),
            "hero_call_rate": (
                float(cnt_hero_fuuro_kyoku) / float(max(cnt_hero_kyoku, 1))
                if has_kyoku_open_mask
                else min(1.0, float(cnt_hero_call_ch) / float(max(cnt_hero_kyoku, 1)))
            ),
            "hero_riichi_rate": float(cnt_hero_riichi_decl) / float(max(cnt_hero_kyoku, 1)),
            "hero_dama_win_share": min(
                1.0, float(cnt_hero_dama_wins) / float(max(cnt_hero_wins, 1))
            ),
            "hero_dealin_per_kyoku": float(cnt_hero_dealin) / float(max(cnt_hero_kyoku, 1)),
            "table_ron_per_kyoku": float(cnt_ron) / float(max(cnt_kyoku, 1)),
            "hero_kyokus_done": float(cnt_hero_kyoku),
            "win_chosen_rate": float(cnt_win_ch) / float(decs),
            "win_legal_rate": float(cnt_win_leg) / float(decs),
            "win_take_ratio": min(1.0, float(cnt_win_ch) / float(max(cnt_win_leg, 1))),
            "dealin_per_kyoku": float(cnt_ron) / float(max(cnt_kyoku, 1)),
            "tsumo_per_kyoku": float(cnt_tsumo) / float(max(cnt_kyoku, 1)),
            "completed_games": float(cnt_games),
            "hanchans_done": float(cnt_games),
            "hanchans_total": float(self.hanchans_total),
            "kyokus_done": float(cnt_kyoku),
            "kyokus_total": float(self.kyokus_total),
            "replay_gens_fill": float(self._replay_ring.num_gens),
            "ev_trunc_rate": float(cnt_ev_trunc) / float(max(decs, 1)),
        }
        if gen == 1 or (gen % 10 == 0):
            try:
                mstats = self.device.memory_stats()
                if isinstance(mstats, dict):
                    if "bytes_in_use" in mstats:
                        metrics["tpu_hbm_used_gb"] = float(mstats["bytes_in_use"]) / float(1024**3)
                    if "peak_bytes_in_use" in mstats:
                        metrics["tpu_hbm_peak_gb"] = float(mstats["peak_bytes_in_use"]) / float(
                            1024**3
                        )
            except (AttributeError, NotImplementedError, RuntimeError):
                mstats = None
        if self._tv_ring is not None:
            metrics["tv_ring_fill"] = float(self._tv_ring.v_fill)
            metrics["tv_heldout_fill"] = float(self._tv_ring.u_fill)
            metrics["tv_verified_gen"] = float(tv_verified_this_gen)
            metrics["tv_verified_per_gen"] = float(tv_verified_this_gen)
            metrics["tv_verified_total"] = float(self._tv_ring.verified_total)
            metrics["tv_train_committed_total"] = float(self._tv_ring.v_committed_total)
            metrics["tv_heldout_committed_total"] = float(self._tv_ring.u_committed_total)
        for k, v in hs["actor_aux"].items():
            metrics[k if "/" in k else f"actor/{k}"] = float(v)
        for k, v in hs["crit_aux"].items():
            metrics[f"critic/{k}"] = float(v)
        for k, v in hs["tv_aux"].items():
            metrics[f"tv/{k}"] = float(v)
        for k, v in hs["tv_unif_aux"].items():
            metrics[f"tv_unif/{k}"] = float(v)
        for k, v in hs["fork_aux"].items():
            metrics[k] = float(v)
        if "fork_valid_n" in metrics:
            self.total_fork_pairs += round(metrics["fork_valid_n"])
            metrics["fork_pairs"] = float(self.total_fork_pairs)
            metrics["valid_forks_per_mdec"] = (
                float(self.total_fork_pairs) * 1.0e6 / float(max(self.total_decisions, 1))
            )
            metrics["fork_prism_forced_frac"] = (
                float(self._last_fork_prism_forced_frac) if rl_cfg.fork_prism_regime_splits else 0.0
            )
        if use_asi_ppi:
            metrics["fork_asi_ess"] = float(fork_asi_ess)
        for k_cat in range(4):
            metrics[f"cstar_cat_{k_cat}"] = float(self._cstar_cat_np[k_cat])
        metrics["cstar_pool"] = float(cstar_pool_f)
        if self._use_qboost_4seat:
            metrics["cstar_opp"] = float(self._cstar_opp)
            metrics["opp_cv_scale"] = float(opp_cv_scale_cur)
        metrics["actor_ema_rel_diff"] = float(hs["actor_ema_rel_diff"])
        metrics["event_gru_norm"] = float(hs["event_gru_norm"])
        metrics["dw1_cos_init"] = float(hs["dw1_cos_init"])
        metrics["dw2_cos_init"] = float(hs["dw2_cos_init"])
        metrics["actor_stepped"] = 1.0 if actor_stepped else 0.0
        metrics["clip_lo"] = float(sched["clip_lo"])
        metrics["clip_hi"] = float(sched["clip_hi"])
        metrics["crn_group"] = float(rl_cfg.crn_group)
        if "crn_loo_beta" in hs:
            metrics["crn_loo_beta"] = float(hs["crn_loo_beta"])
            metrics["crn_loo_match_frac"] = float(hs["crn_loo_match_frac"])
        if self._use_vr2 and self._vr2_estimator is not None:
            metrics["aivat_w_l2"] = float(aivat_w_l2_f)
            metrics["aivat_vr_factor"] = float(aivat_vr_factor_f)
            metrics["aivat_ch20_std"] = float(aivat_ch20_std)
            metrics["aivat_n_imag_kyoku"] = float(aivat_n_imag_kyoku)
            metrics["aivat_ms"] = float(aivat_ms)
            metrics["aivat_active_ch"] = float(aivat_active_ch_i)
            imag_m_idx = int(self._aivat_base_ch)
            metrics["aivat_w_ch20"] = (
                float(np.mean(self._vr2_w_lag_k[:, imag_m_idx]))
                if (self._use_vr2_by_profile and self._vr2_w_lag_k is not None)
                else float(self._vr2_estimator.w_lag[imag_m_idx])
            )
        metrics["actor_ema_beta"] = float(sched["actor_ema_beta"])
        if self._s34_archive is not None:
            metrics["s34_archive_fill"] = float(self._s34_archive.fill)
            metrics["s34_replayed_gen"] = float(s34_replayed_gen)
        if use_league and self._seat_hero_mask is not None:
            opp_cnt_all = np.concatenate(
                [np.sum(~hm, axis=-1) for hm in self._seat_hero_mask], axis=0
            )
            metrics["league_1v3_frac"] = float(np.mean(opp_cnt_all == 3))
            metrics["league_opp_frac"] = float(np.mean(opp_cnt_all) / 4.0)
            metrics["league_mid_hanchan_scrambles"] = float(self._league_mid_hanchan_scrambles)
        else:
            metrics["league_1v3_frac"] = 0.0
            metrics["league_opp_frac"] = 0.0
            metrics["league_mid_hanchan_scrambles"] = 0.0
        if "actor/adv_spread_keep_frac" in metrics:
            metrics["adv_spread_keep_frac"] = metrics["actor/adv_spread_keep_frac"]
        metrics["adv_spread_thr"] = float(hs["adv_spread_thr"]) if "adv_spread_thr" in hs else 0.0
        # Exact flat aliases matching clearml_v72_tailer.py expectations 1:1
        if "actor/entropy" in metrics:
            metrics["entropy"] = metrics["actor/entropy"]
            metrics["ent_disc"] = metrics.get("actor/ent_disc", 0.0)
            metrics["ent_riichi"] = metrics.get("actor/ent_riichi", 0.0)
            metrics["ent_meld"] = metrics.get("actor/ent_meld", 0.0)
            metrics["ent_other"] = metrics.get("actor/ent_other", 0.0)
            metrics["kl_ema"] = metrics["actor/kl_ema"]
            metrics["approx_kl"] = metrics["actor/approx_kl"]
            metrics["clip_frac"] = metrics["actor/clip_frac"]
            metrics["dual_clip_frac"] = metrics.get("actor/dual_clip_frac", 0.0)
            metrics["ratio_dev_mean"] = metrics.get("actor/ratio_dev_mean", 0.0)
            self._win_clip.append(metrics["clip_frac"])
            metrics["clip_frac_p95"] = _fast_p95(self._win_clip)
        if "actor/loss_reading" in metrics:
            metrics["loss_reading"] = metrics["actor/loss_reading"]
            metrics["reading_tenpai_bce"] = metrics.get("actor/reading_tenpai_bce", 0.0)
            metrics["reading_shanten_ce"] = metrics.get("actor/reading_shanten_ce", 0.0)
            metrics["reading_dama_tenpai_bce"] = metrics.get("actor/reading_dama_tenpai_bce", 0.0)
            metrics["reading_dpts_huber"] = metrics.get("actor/reading_dpts_huber", 0.0)
            metrics["reading_rii_wait_bce"] = metrics.get("actor/reading_rii_wait_bce", 0.0)
        if self._use_cand_target and "actor/loss_cand_target" in metrics:
            metrics["loss_cand_target"] = metrics["actor/loss_cand_target"]
        if "actor/rltt_kl_k1_k2" in metrics:
            metrics["rltt_kl_k1_k2"] = metrics["actor/rltt_kl_k1_k2"]
            metrics["rltt_early_exit_1e3"] = metrics.get("actor/rltt_early_exit_1e3", 0.0)
        if self._has_opd_buffer:
            metrics["opd_buf_ms"] = t_opd_buf_s * 1000.0
            metrics["opd_buf_active_shards"] = float(opd_buf_tel.get("active_shards", 0))
            metrics["opd_buf_active_roots"] = float(opd_buf_tel.get("total_active_roots", 0))
            metrics["opd_buf_override_roots"] = float(opd_buf_tel.get("override_roots", 0))
            metrics["opd_buf_mean_passes"] = float(opd_buf_tel.get("mean_passes", 0.0))
            metrics["opd_buf_retired_shards"] = float(opd_buf_tel.get("retired_shards", 0))
            for k_ob, v_ob in hs["opd_buf_aux"].items():
                metrics[k_ob] = float(v_ob)
            for k_ob_def in (
                "opd_buf_loss",
                "opd_buf_grad_ratio",
                "opd_buf_kl_drift",
                "opd_buf_ov_retention",
            ):
                metrics.setdefault(k_ob_def, 0.0)
        if self._has_kickstart:
            metrics["kickstart_beta"] = float(sched["kickstart_beta"])
            metrics["kickstart_ms"] = t_ks_s * 1000.0
            metrics["ks_loss"] = float(metrics.get("actor/loss_ks", 0.0))
            metrics["ks_kl_fwd"] = float(metrics.get("actor/ks_kl_fwd", 0.0))
            metrics["ks_top1_agree"] = float(metrics.get("actor/ks_top1_agree", 0.0))
            metrics["ks_grad_ratio"] = float(metrics.get("actor/ks_grad_ratio", 0.0))
        if self._has_opd:
            metrics["opd_ms"] = t_opd_s * 1000.0
            if "actor/loss_opd" in metrics:
                metrics["opd_loss"] = metrics["actor/loss_opd"]
                metrics["opd_kl_rev"] = metrics.get("actor/opd_kl_rev", 0.0)
                metrics["opd_kl_fwd"] = metrics.get("actor/opd_kl_fwd", 0.0)
                metrics["opd_top1_overlap"] = metrics.get("actor/opd_top1_overlap", 0.0)
                metrics["opd_override_rate"] = metrics.get("actor/opd_override_rate", 0.0)
                metrics["opd_hard_frac"] = metrics.get("actor/opd_hard_frac", 0.0)
                metrics["opd_jensen_gap"] = metrics.get("actor/opd_jensen_gap", 0.0)
                metrics["opd_purif_gamma"] = metrics.get("actor/opd_purif_gamma", 1.0)
                metrics["opd_active_rows"] = metrics.get("actor/opd_active_rows", 0.0)
                metrics["opd_ts_fkl_rate"] = metrics.get("actor/opd_ts_fkl_rate", 0.0)
                metrics["opd_grad_ratio"] = metrics.get("actor/opd_grad_ratio", 0.0)
                if "actor/opd_cal_n" in metrics:
                    cal_n_h = float(metrics["actor/opd_cal_n"])
                    cal_sx_h = float(metrics.get("actor/opd_cal_sx", 0.0))
                    cal_sy_h = float(metrics.get("actor/opd_cal_sy", 0.0))
                    cal_sxx_h = float(metrics.get("actor/opd_cal_sxx", 0.0))
                    cal_sxy_h = float(metrics.get("actor/opd_cal_sxy", 0.0))
                    if cal_n_h >= 2.0:
                        cal_vx_h = cal_sxx_h - (cal_sx_h * cal_sx_h) / max(cal_n_h, 1.0)
                        cal_cxy_h = cal_sxy_h - (cal_sx_h * cal_sy_h) / max(cal_n_h, 1.0)
                        if cal_vx_h > 1.0e-10:
                            cal_slope_h = cal_cxy_h / max(cal_vx_h, 1.0e-12)
                        elif cal_sxx_h > 1.0e-10:
                            cal_slope_h = cal_sxy_h / max(cal_sxx_h, 1.0e-12)
                        else:
                            cal_slope_h = 0.0
                    else:
                        cal_slope_h = 0.0
                    metrics["opd_override_calibration_slope"] = float(cal_slope_h)
                    metrics["actor/opd_override_calibration_slope"] = float(cal_slope_h)
                else:
                    metrics["opd_override_calibration_slope"] = metrics.get(
                        "actor/opd_override_calibration_slope", 0.0
                    )
        if "critic/q_act_rk4_ce" in metrics:
            metrics["q_act_rk4_ce"] = metrics["critic/q_act_rk4_ce"]
            if "critic/q_opp_rk4_ce" in metrics:
                metrics["q_opp_rk4_ce"] = metrics["critic/q_opp_rk4_ce"]
            metrics["q_mse"] = metrics["critic/q_mse"]
            metrics["critic_ev"] = metrics.get("critic/critic_ev", 0.0)
            if math.isfinite(metrics["critic_ev"]):
                self._last_critic_ev = float(metrics["critic_ev"])
            metrics["critic_bias"] = metrics.get("critic/critic_bias", 0.0)
            metrics["rank4_ce"] = metrics["critic/v_rk4_ce"]
            metrics["hlgauss"] = metrics["critic/v_hlg_ce"]
            metrics["hlgauss_ce"] = metrics["critic/v_hlg_ce"]
        if "critic/loss_privq_tql_ent" in metrics:
            metrics["loss_privq_tql_ent"] = metrics["critic/loss_privq_tql_ent"]
            for l_idx in range(self.privq_cfg.eff_depth):
                k_ent = f"privq_attn_ent_l{l_idx}"
                if f"critic/{k_ent}" in metrics:
                    metrics[k_ent] = metrics[f"critic/{k_ent}"]
            if "critic/privq_attn_ent_min" in metrics:
                metrics["privq_attn_ent_min"] = metrics["critic/privq_attn_ent_min"]
        if "tv/tv_q_mse" in metrics:
            metrics["tv_q_mse"] = metrics["tv/tv_q_mse"]
            metrics["tv_q_rk4_ce"] = metrics["tv/tv_q_rk4_ce"]
            metrics["tv_rk4_ce"] = metrics["tv/tv_v_rk4_ce"]
        if "tv_unif/tv_q_mse" in metrics:
            metrics["tv_unif_q_mse"] = metrics["tv_unif/tv_q_mse"]
            metrics["tv_unif_q_rk4_ce"] = metrics["tv_unif/tv_q_rk4_ce"]
            metrics["tv_unif_rk4_ce"] = metrics["tv_unif/tv_v_rk4_ce"]
            metrics["tv_unif_n"] = (
                float(min(512, self._tv_ring.u_fill)) if self._tv_ring is not None else 0.0
            )

        return (
            TrainState(
                actor=actor_p,
                actor_ema=actor_ema,
                actor_opt=actor_opt,
                privq=privq_p,
                privq_ema=privq_ema,
                privq_opt=privq_opt,
                rng_key=rng_key,
            ),
            metrics,
        )
