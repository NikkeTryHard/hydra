"""TPU actor rollout and full-hanchan CRN continuation primitives for paired PG."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import V72ModelConfig, wire_has_cand_feat, wire_has_tok_ext
from ..model import ParamsDict, forward_model
from ..rl_loss import sample_gumbel_actions_dense_bk
from .surrogate import sample_paired_gumbel_actions_dense_bk


def make_rollout_step_fn(
    actor_cfg: V72ModelConfig,
    *,
    paired_gumbel: bool = True,
    temperature: float = 1.0,
    kernel_ops: dict[str, Any] | None = None,
) -> Callable[..., jax.Array]:
    """Compile a static-shape TPU actor rollout step (paired shared Gumbel or independent Gumbel)."""
    has_ext = wire_has_tok_ext(actor_cfg.wire_version)
    has_cf = wire_has_cand_feat(actor_cfg.wire_version)

    @jax.jit
    def _step_fn(
        actor_params: ParamsDict,
        tok_u16: jax.Array,
        ext_u16: jax.Array | None,
        ev: jax.Array,
        evl: jax.Array,
        dbk: jax.Array,
        cf_u16: jax.Array | None,
        lc: jax.Array,
        rng_key: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            actor_params,
            actor_cfg,
            jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                jax.lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
                if (has_ext and ext_u16 is not None)
                else None
            ),
            events_u32=ev,
            event_lens=evl,
            desc_bk=dbk,
            cand_feat_bf16=(
                jax.lax.bitcast_convert_type(cf_u16, jnp.bfloat16)
                if (has_cf and cf_u16 is not None)
                else None
            ),
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=kernel_ops,
        )
        assert out.action_logits is not None
        if paired_gumbel:
            ch_local, _, _ = sample_paired_gumbel_actions_dense_bk(
                rng_key, out.action_logits, lc, temperature=temperature
            )
            return ch_local
        ch_local, _, _, _ = sample_gumbel_actions_dense_bk(
            rng_key, out.action_logits, None, lc, temperature=temperature
        )
        return ch_local

    return _step_fn


@dataclass(frozen=True)
class PairedContinuationResult:
    """Outputs of full-hanchan CRN paired continuations for `P` roots."""

    rank_a: np.ndarray
    rank_b: np.ndarray
    cont_dec_a: np.ndarray
    cont_dec_b: np.ndarray
    total_cont_dec: int
    finished_mask: np.ndarray
    hero_seat: np.ndarray
    steps_taken: int


def map_local_to_ext_actions(
    views: Mapping[str, Any],
    local_acts: np.ndarray,
    alive_mask: np.ndarray,
    batch_per_cohort: int,
) -> np.ndarray:
    """Convert per-lane local candidate slots into external MahCu action IDs."""
    acts_buf = np.zeros((batch_per_cohort,), dtype=np.int32)
    if not np.any(alive_mask):
        return acts_buf
    aidx = np.flatnonzero(alive_mask)
    lcs = np.asarray(views["legal_counts"], dtype=np.int32)[aidx]
    safe_loc = np.clip(local_acts[aidx].astype(np.int32), 0, np.maximum(lcs - 1, 0))
    if "cand_action_id_bk" in views:
        acts_buf[aidx] = np.asarray(views["cand_action_id_bk"], dtype=np.int32)[aidx, safe_loc]
    else:
        offs = np.asarray(views["cand_offsets"], dtype=np.int32)
        acts_buf[aidx] = np.asarray(views["cand_action_id"], dtype=np.int32)[offs[aidx] + safe_loc]
    return acts_buf


def _run_fork_continuations_tpu(
    pool: Any,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    snap_act: np.ndarray,
    root_local: np.ndarray,
    k_branches: int,
    b_step: int,
    *,
    dst_cohort: int,
    seed_base: int,
    per_seat_draw_queues: bool | None,
    rng_key: jax.Array,
    temperature: float,
    max_steps: int,
    step_fn: Callable[..., jax.Array] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Shared CRN full-hanchan continuation runner (`k_branches=1` or `2`) to `term_done`."""
    bc = int(pool.batch_per_cohort)
    n_lanes = int(snap_act.shape[0]) * int(k_branches)
    if n_lanes > bc:
        raise ValueError(f"active_lanes ({n_lanes}) exceeds pool.batch_per_cohort ({bc})")

    mat_kw: dict[str, Any] = {"encode_priv": False, "skip_compact": True, "encode_belief": False}
    if per_seat_draw_queues is not None:
        mat_kw["per_seat_draw_queues"] = bool(per_seat_draw_queues)
    pool.materialize_crn_forks_indexed(
        int(dst_cohort),
        np.ascontiguousarray(snap_act, dtype=np.int32),
        int(k_branches),
        int(seed_base) & ((1 << 64) - 1),
        **mat_kw,
    )

    v = pool.views(int(dst_cohort))
    hero_act = np.asarray(v["actor_seat"][0:n_lanes:k_branches], dtype=np.int32).copy()
    lane_hero = np.repeat(hero_act, int(k_branches))
    done = np.asarray(v["is_terminated"][:n_lanes], dtype=np.uint8) > 0
    ranks_lane = np.zeros((n_lanes,), dtype=np.int32)
    cont_lane = np.zeros((n_lanes,), dtype=np.int32)
    step_kw = {
        "encode_priv": False,
        "auto_reset": False,
        "skip_compact": True,
        "stop_at_kyoku": False,
        "compute_aivat": False,
        "encode_belief": False,
    }

    def _capture(vn: Mapping[str, Any]) -> None:
        newly = (np.asarray(vn["term_done"][:n_lanes], dtype=np.uint8) > 0) & (~done)
        if np.any(newly):
            nidx = np.flatnonzero(newly)
            rk4 = np.asarray(vn["term_rank4"], dtype=np.int32)
            ranks_lane[nidx] = np.clip(rk4[nidx, lane_hero[nidx]], 0, 3)
            done[nidx] = True

    alive0 = (~done) & (np.asarray(v["legal_counts"][:n_lanes], dtype=np.int32) > 0)
    pool.step_and_encode(
        int(dst_cohort), map_local_to_ext_actions(v, root_local, alive0, bc), **step_kw
    )
    _capture(pool.views(int(dst_cohort)))

    roll_fn = (
        step_fn
        if step_fn is not None
        else make_rollout_step_fn(
            actor_cfg, paired_gumbel=(k_branches == 2), temperature=temperature
        )
    )
    has_ext = wire_has_tok_ext(actor_cfg.wire_version)
    has_cf = wire_has_cand_feat(actor_cfg.wire_version)
    key = rng_key
    steps_taken = 0
    for _ in range(int(max_steps)):
        v = pool.views(int(dst_cohort))
        alive = (~done) & (np.asarray(v["legal_counts"][:n_lanes], dtype=np.int32) > 0)
        if not np.any(alive):
            break
        cont_lane[alive] += 1
        steps_taken += 1
        key, sk = jax.random.split(key)
        tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v else "tok_pub_u16"
        ch_j = roll_fn(
            actor_params,
            jnp.asarray(v[tok_key][:b_step]),
            jnp.asarray(v["tok_ext_u16"][:b_step]) if (has_ext and "tok_ext_u16" in v) else None,
            jnp.asarray(v["events_u32"][:b_step]),
            jnp.asarray(v["event_lens"][:b_step]),
            jnp.asarray(v["desc_bk"][:b_step]),
            jnp.asarray(v["cand_feat_u16"][:b_step]) if (has_cf and "cand_feat_u16" in v) else None,
            jnp.asarray(v["legal_counts"][:b_step]),
            sk,
        )
        ch_np = np.asarray(ch_j, dtype=np.int32)[:n_lanes]
        pool.step_and_encode(
            int(dst_cohort), map_local_to_ext_actions(v, ch_np, alive, bc), **step_kw
        )
        _capture(pool.views(int(dst_cohort)))

    if not np.all(done):
        v_end = pool.views(int(dst_cohort))
        if "scores4" in v_end:
            rem = np.flatnonzero(~done)
            sc4 = np.asarray(v_end["scores4"], dtype=np.int32)[rem]
            for idx_i, ln in enumerate(rem):
                order = np.argsort(-sc4[idx_i], kind="stable")
                pos = np.flatnonzero(order == int(lane_hero[ln]))
                ranks_lane[ln] = int(pos[0]) if pos.size > 0 else 0
    return ranks_lane, cont_lane, done, hero_act, steps_taken


def rollout_paired_continuations_tpu(
    pool: Any,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    snap_indices: np.ndarray,
    act_a: np.ndarray,
    act_b: np.ndarray,
    *,
    dst_cohort: int = 1,
    pair_seed_base: int = 1,
    active_mask: np.ndarray | None = None,
    per_seat_draw_queues: bool | None = True,
    rng_key: jax.Array | None = None,
    temperature: float = 1.0,
    max_steps: int = 2048,
    step_fn: Callable[..., jax.Array] | None = None,
) -> PairedContinuationResult:
    """Roll out full-hanchan CRN paired continuations (`k_branches=2`) with shared per-pair Gumbel."""
    sidx_all = np.asarray(snap_indices, dtype=np.int32).reshape(-1)
    n_pairs = int(sidx_all.shape[0])
    act_a_all = np.asarray(act_a, dtype=np.int32).reshape(n_pairs)
    act_b_all = np.asarray(act_b, dtype=np.int32).reshape(n_pairs)
    active_all = (
        np.ones((n_pairs,), dtype=np.bool_)
        if active_mask is None
        else np.asarray(active_mask, dtype=np.bool_).reshape(n_pairs)
    )
    rank_a_out = np.zeros((n_pairs,), dtype=np.int32)
    rank_b_out = np.zeros((n_pairs,), dtype=np.int32)
    cont_a_out = np.zeros((n_pairs,), dtype=np.int32)
    cont_b_out = np.zeros((n_pairs,), dtype=np.int32)
    finished_out = np.zeros((n_pairs,), dtype=np.bool_)
    hero_seat_out = np.zeros((n_pairs,), dtype=np.int32)

    aidx = np.flatnonzero(active_all)
    if aidx.size == 0:
        return PairedContinuationResult(
            rank_a_out, rank_b_out, cont_a_out, cont_b_out, 0, finished_out, hero_seat_out, 0
        )

    bc = int(pool.batch_per_cohort)
    # Keep b_step strictly static and even (independent of dynamic active count aidx.size)
    # so varying active masks never trigger XLA recompiles in paired rollout_step_fn.
    b_step = min(bc - (bc % 2), 2 * n_pairs)
    root_local = np.empty((2 * int(aidx.size),), dtype=np.int32)
    root_local[0::2] = act_a_all[aidx]
    root_local[1::2] = act_b_all[aidx]
    key = rng_key if rng_key is not None else jax.random.PRNGKey(int(pair_seed_base) & 0xFFFFFFFF)

    ranks, cont, done, hero_act, steps = _run_fork_continuations_tpu(
        pool,
        actor_params,
        actor_cfg,
        sidx_all[aidx],
        root_local,
        2,
        b_step,
        dst_cohort=dst_cohort,
        seed_base=pair_seed_base,
        per_seat_draw_queues=per_seat_draw_queues,
        rng_key=key,
        temperature=temperature,
        max_steps=max_steps,
        step_fn=step_fn,
    )
    rank_a_out[aidx], rank_b_out[aidx] = ranks[0::2], ranks[1::2]
    cont_a_out[aidx], cont_b_out[aidx] = cont[0::2], cont[1::2]
    finished_out[aidx] = done[0::2] & done[1::2]
    hero_seat_out[aidx] = hero_act
    return PairedContinuationResult(
        rank_a=rank_a_out,
        rank_b=rank_b_out,
        cont_dec_a=cont_a_out,
        cont_dec_b=cont_b_out,
        total_cont_dec=int(np.sum(cont_a_out + cont_b_out)),
        finished_mask=finished_out,
        hero_seat=hero_seat_out,
        steps_taken=int(steps),
    )


def rollout_single_continuations_tpu(
    pool: Any,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    snap_indices: np.ndarray,
    act_std: np.ndarray,
    *,
    dst_cohort: int = 1,
    seed_base: int = 1,
    active_mask: np.ndarray | None = None,
    per_seat_draw_queues: bool | None = True,
    rng_key: jax.Array | None = None,
    temperature: float = 1.0,
    max_steps: int = 2048,
    step_fn: Callable[..., jax.Array] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Matched `k_branches=1` full-hanchan continuations on identical roots for `g_std` baseline."""
    sidx_all = np.asarray(snap_indices, dtype=np.int32).reshape(-1)
    n_roots = int(sidx_all.shape[0])
    act_all = np.asarray(act_std, dtype=np.int32).reshape(n_roots)
    active_all = (
        np.ones((n_roots,), dtype=np.bool_)
        if active_mask is None
        else np.asarray(active_mask, dtype=np.bool_).reshape(n_roots)
    )
    rank_out = np.zeros((n_roots,), dtype=np.int32)
    cont_out = np.zeros((n_roots,), dtype=np.int32)
    aidx = np.flatnonzero(active_all)
    if aidx.size == 0:
        return rank_out, cont_out, 0

    b_step = min(int(pool.batch_per_cohort), n_roots)
    key = rng_key if rng_key is not None else jax.random.PRNGKey(int(seed_base) & 0xFFFFFFFF)
    ranks, cont, _, _, _ = _run_fork_continuations_tpu(
        pool,
        actor_params,
        actor_cfg,
        sidx_all[aidx],
        act_all[aidx],
        1,
        b_step,
        dst_cohort=dst_cohort,
        seed_base=seed_base,
        per_seat_draw_queues=per_seat_draw_queues,
        rng_key=key,
        temperature=temperature,
        max_steps=max_steps,
        step_fn=step_fn,
    )
    rank_out[aidx], cont_out[aidx] = ranks, cont
    return rank_out, cont_out, int(np.sum(cont_out))
