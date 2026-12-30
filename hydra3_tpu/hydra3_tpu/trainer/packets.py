"""Named packet and rollout-state containers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    PUBLIC_WIRE_WIDTH,
)
from ..model import ParamsDict
from ..optim import (
    OptState,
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

    tok_pub_bf16: jax.Array | None  # [B_micro, 39, 128] bf16 (None when packed_tok_pub=True)
    priv_extra_bf16: jax.Array | None  # [B_micro, 39, 16] bf16 (None when Pure-TV skips crit_slab)
    events_u32: jax.Array  # [B_micro, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [B_micro] i32
    desc_bk: jax.Array  # [B_micro, 32, 16] i8
    legal_counts: jax.Array  # [B_micro] i32
    b1_cd1_u8: jax.Array  # [B_micro, 4, 37] u8
    b2_wait_u32: jax.Array  # [B_micro, 3, 2] u32
    b2_danger_u32: jax.Array  # [B_micro, 3, 2] u32
    actor_seat: jax.Array  # [B_micro] i32
    tok_ext_bf16: jax.Array | None = None  # [B_micro, 39, 16] bf16 (v7.3/v8)
    cand_feat_bf16: jax.Array | None = None  # [B_micro, 32, 16] bf16 (v7.3)
    tok_tile_u32: jax.Array | None = None  # [B_micro, 384] u32 (packed_tok_pub=True)
    tok_meta_bf16: jax.Array | None = None  # [B_micro, 5, 128] bf16 (packed_tok_pub=True)


def _pkt_tokens_args(
    pkt: PackedRolloutGroup,
) -> tuple[jax.Array | None, tuple[jax.Array, jax.Array] | None]:
    """Return `(tokens_bf16, tokens_packed)` for `forward_model` / `actor_minibatch_loss`."""
    if pkt.tok_tile_u32 is not None and pkt.tok_meta_bf16 is not None:
        return None, (pkt.tok_tile_u32, pkt.tok_meta_bf16)
    assert pkt.tok_pub_bf16 is not None
    return pkt.tok_pub_bf16, None


class OpdTargetsAll(NamedTuple):
    """Static-shape Phase-4C Online K=1 OPD teacher targets aligned with `pkts_all`."""

    sigma_star: jax.Array  # [n_grp_total, B_micro, 32] f32
    hard_mask: jax.Array  # [n_grp_total, B_micro] bool
    surp_w: jax.Array  # [n_grp_total, B_micro] f32
    delta_jensen: jax.Array  # [n_grp_total, B_micro] f32
    gamma_purif: jax.Array  # [n_grp_total, B_micro] f32


class BootRawPacket(NamedTuple):
    """Post-horizon cohort state for ValueHead bootstrap (stacked & bitcast inside JIT)."""

    tok_pub_pad128_u16: jax.Array | None  # [Bc, 39, 128] u16 (None when packed_tok_pub=True)
    priv_extra_u16: jax.Array  # [Bc, 39, 16] u16
    events_u32: jax.Array  # [Bc, max_events] u32 (72 or 96)
    event_lens: jax.Array  # [Bc] i32
    actor_seat: jax.Array  # [Bc] i32
    desc_bk: jax.Array | None = None  # optional [Bc, 32, 16] i8 (VR-1C unify_trunc_head)
    legal_counts: jax.Array | None = None  # optional [Bc] i32 (VR-1C unify_trunc_head)
    boot_beh_lp: jax.Array | None = None  # optional [Bc, 32] f32 (VR-1C unify_trunc_head)
    tok_ext_u16: jax.Array | None = None  # optional [Bc, 39, 16] u16 (v7.3/v8)
    cand_feat_u16: jax.Array | None = None  # optional [Bc, 32, 16] u16 (v7.3 unify_trunc_head)
    tok_tile_u32: jax.Array | None = None  # optional [Bc, 384] u32 (packed_tok_pub=True)
    tok_meta_u16: jax.Array | None = None  # optional [Bc, 5, 128] u16 (packed_tok_pub=True)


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
