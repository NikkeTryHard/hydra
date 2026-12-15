"""Fast Duplicate-Deal Bidirectional TPU H2H Evaluator (v6e-1 ~150-250 games/s).

Evaluates any candidate Actor EMA checkpoint against a reference Actor EMA (e.g. zero_rl_s1_14m
or prior Stage-2 champion) using exact duplicate-deal 4-seat quads (1v3 + 3v1 bidirectional)
with Student-t 95% CIs on Arena PL120, Tenhou pt7d, pt9d_rel, Mean Rank, and combat style stats.
"""

from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from .config import V72ModelConfig
from .model import ParamsDict, forward_model

# Exact integer payouts (match eval-v72 / clearml_v72_tailer.py!)
_PL120_U = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
_PT7D_U = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
_PT9D_U = np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float64)
_PT9D_REL_U = _PT9D_U - float(np.mean(_PT9D_U))  # {+97.5, +52.5, +7.5, -157.5}, exact zero-sum!


def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (exact Cornish-Fisher approximation for df>=8)."""
    if df <= 1:
        return 12.706
    if df == 2:
        return 4.303
    if df < 8:
        tbl = {3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
        return tbl[df]
    z = 1.959963984540054
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    return z + g1 / df + g2 / (df * df)


_EVAL_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_PACK_WEIGHTS_CACHE: dict[tuple[Any, ...], Any] = {}


def compact_partition_sizes(batch_size: int, p_min: float = 0.25) -> tuple[int, int]:
    """Compute 12-aligned `(B_maj, B_min)` host-partition capacities (`< 3e-7` overflow at `B >= 512`).

    For `B=512, p_min=0.25` returns `(432, 180)`; for `B=1024` returns `(840, 336)`;
    for `B=64` returns `(60, 36)`; for `B < 64` returns `(B, B)`.
    """
    B = int(batch_size)
    if B < 64:
        return B, B
    p = min(max(float(p_min), 0.01), 0.99)
    std = math.sqrt(B * p * (1.0 - p))
    k_maj = 4.85 if B >= 128 else 3.4
    k_min = 5.2 if B >= 128 else 3.4
    raw_maj = int(math.ceil(B * (1.0 - p) + k_maj * std))
    raw_min = int(math.ceil(B * p + k_min * std))
    b_maj = min(B, ((raw_maj + 11) // 12) * 12)
    b_min = min(B, ((raw_min + 11) // 12) * 12)
    return b_maj, b_min


def _rkops_cache_key(rkops: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((str(k), id(v)) for k, v in rkops.items()))


def _get_pack_weights_fn(actor_cfg: V72ModelConfig, mega: Any, platform: str) -> Any:
    key = (actor_cfg, id(mega), platform)
    fn = _PACK_WEIGHTS_CACHE.get(key)
    if fn is None:
        fn = jax.jit(lambda p: mega.pack_weights(p, actor_cfg))
        _PACK_WEIGHTS_CACHE[key] = fn
    return fn


def _get_dual_greedy_step_part_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    b_maj: int,
    b_min: int,
    rkops: dict[str, Any],
    platform: str,
) -> Any:
    """Wave-8 host-partitioned dual greedy step (ZERO lax.cond, ZERO argsort, ZERO TPU gather_fusion)."""
    B = int(batch_size)
    BM = int(b_maj)
    BN = int(b_min)
    key = ("part", actor_cfg, B, BM, BN, _rkops_cache_key(rkops), platform)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_frozen = dict(rkops)

    @jax.jit
    def _dual_greedy_step_part(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok_pad128_u16: jax.Array,
        maj_ev: jax.Array,
        maj_el: jax.Array,
        maj_desc_bk: jax.Array,
        maj_lcs: jax.Array,
        min_tok_pad128_u16: jax.Array,
        min_ev: jax.Array,
        min_el: jax.Array,
        min_desc_bk: jax.Array,
        min_lcs: jax.Array,
        inv_slot: jax.Array,
        use_minor_u8: jax.Array,
    ) -> jax.Array:
        ma_logits = forward_model(
            major_p,
            actor_cfg,
            maj_tok_pad128_u16,
            events_u32=maj_ev,
            event_lens=maj_el,
            desc_bk=maj_desc_bk,
            legal_counts=maj_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            actor_cfg,
            min_tok_pad128_u16,
            events_u32=min_ev,
            event_lens=min_el,
            desc_bk=min_desc_bk,
            legal_counts=min_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        ch_maj = jnp.argmax(
            jnp.where(slot_k < maj_lcs.astype(jnp.int32)[:, None], ma_logits, -1.0e30),
            axis=-1,
        ).astype(jnp.int32)
        ch_min = jnp.argmax(
            jnp.where(slot_k < min_lcs.astype(jnp.int32)[:, None], mi_logits, -1.0e30),
            axis=-1,
        ).astype(jnp.int32)
        both_ch = jnp.concatenate([ch_maj, ch_min], axis=0)
        comb_slot = jnp.where(
            use_minor_u8 != 0,
            inv_slot.astype(jnp.int32) + jnp.int32(BM),
            inv_slot.astype(jnp.int32),
        )
        return both_ch[comb_slot]

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_part
    return _dual_greedy_step_part


def _get_dual_greedy_step_full_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    use_desc_bk: bool,
) -> Any:
    """Lazy full-batch dual greedy fallback (rare `<3e-7` host-partition overflow or small `B < 64`)."""
    B = int(batch_size)
    mode = "full_bk" if use_desc_bk else "full_legacy"
    key = (mode, actor_cfg, B, _rkops_cache_key(rkops), platform)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_frozen = dict(rkops)

    if use_desc_bk:
        @jax.jit
        def _dual_greedy_step_full_bk(
            major_p: ParamsDict,
            minor_p: ParamsDict,
            tok_pad128_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_bk: jax.Array,
            lcs: jax.Array,
            use_minor: jax.Array,
        ) -> jax.Array:
            ma_o = forward_model(
                major_p,
                actor_cfg,
                tok_pad128_u16,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops_frozen,
            )
            mi_o = forward_model(
                minor_p,
                actor_cfg,
                tok_pad128_u16,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops_frozen,
            )
            logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

        _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_bk
        return _dual_greedy_step_full_bk

    @jax.jit
    def _dual_greedy_step_full_legacy(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc: jax.Array,
        gid: jax.Array,
        offs: jax.Array,
        lcs: jax.Array,
        use_minor: jax.Array,
    ) -> jax.Array:
        ma_o = forward_model(
            major_p,
            actor_cfg,
            tok_u16,
            events_u32=ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        )
        mi_o = forward_model(
            minor_p,
            actor_cfg,
            tok_u16,
            events_u32=ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        )
        logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
        return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_legacy
    return _dual_greedy_step_full_legacy


def evaluate_h2h_tpu(
    hero_params: ParamsDict,
    opp_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    pool: Any,
    *,
    cohort: int = 2,
    cohort2: int | None = None,
    eval_seed: int = 81000,
    num_quads_per_dir: int = 256,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
) -> dict[str, Any]:
    """Run exact duplicate-deal bidirectional H2H (num_quads_per_dir*4*2 games total).

    Uses Wave-8 host AVX-512 maj/min partitioning (`pack_partitioned_step`), 128-aligned
    `tok_pub_pad128_u16`, dense `desc_bk`, zero-`lax.cond` cached JITs, and 2-cohort CPU-TPU
    ping-pong overlap whenever a second dedicated cohort is available.
    """
    t0 = time.perf_counter()
    dev = device or jax.devices()[0]
    is_cpu = dev.platform == "cpu"
    B = int(pool.batch_per_cohort)
    assert B % 4 == 0
    quads_per_wave = B // 4
    n_waves = max(1, (num_quads_per_dir + quads_per_wave - 1) // quads_per_wave)
    actual_quads = n_waves * quads_per_wave
    rkops = rollout_kernel_ops or {}

    # Commit both param dicts to `dev` so 1v3 (opp, hero) and 3v1 (hero, opp) share ONE executable!
    hero_p = jax.device_put(hero_params, dev)
    opp_p = jax.device_put(opp_params, dev)

    # Pre-stack 6-layer rollout weights ONCE via cached JIT (eliminates up to 12,000x 26.1 MiB copies!)
    mega = rkops.get("rollout_mega_6l")
    if (
        mega is not None
        and hasattr(mega, "pack_weights")
        and actor_cfg.depth == 6
        and actor_cfg.rec_loops == 1
        and actor_cfg.enable_attn_res
        and actor_cfg.enable_graph_bias
    ):
        pack_fn = _get_pack_weights_fn(actor_cfg, mega, dev.platform)
        hero_ro: ParamsDict = {**hero_p, "_stacked_rollout_w": pack_fn(hero_p)}
        opp_ro: ParamsDict = {**opp_p, "_stacked_rollout_w": pack_fn(opp_p)}
    else:
        hero_ro = hero_p
        opp_ro = opp_p

    has_host_part = hasattr(pool, "pack_partitioned_step") and (B >= 64)
    B_maj, B_min = compact_partition_sizes(B, 0.25) if has_host_part else (B, B)
    _dual_greedy_part = (
        _get_dual_greedy_step_part_fn(actor_cfg, B, B_maj, B_min, rkops, dev.platform)
        if has_host_part
        else None
    )

    seat_rot = np.arange(B, dtype=np.int32) & 3  # game 4*q+k has hero (1v3) or opp (3v1) at seat k
    jobs: list[tuple[int, int]] = [(direction, w) for direction in (0, 1) for w in range(n_waves)]

    if cohort2 is None and int(getattr(pool, "num_cohorts", cohort + 1)) > cohort + 1:
        cohort2 = cohort + 1
    use_pingpong = (cohort2 is not None) and (cohort2 != cohort) and (len(jobs) >= 2)
    cohorts = [cohort, cohort2] if use_pingpong else [cohort]
    n_slots = len(cohorts)

    hero_ranks = np.zeros(4, dtype=np.int64)
    hero_calls = hero_call_opps = hero_riichis = hero_riichi_opps = hero_wins = hero_win_opps = 0
    total_kyokus = 0

    def _put_tuple(raw_in: tuple[Any, ...]) -> tuple[jax.Array, ...]:
        if is_cpu:
            return jax.device_put(
                tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in raw_in),
                dev,
            )
        return jax.device_put(raw_in, dev)

    def _prep_step_inputs(
        c: int, direction: int
    ) -> tuple[str, ParamsDict, ParamsDict, tuple[jax.Array, ...], np.ndarray]:
        v = pool.views(c)
        actor_seat = v["actor_seat"]
        if direction == 0:
            is_hero = (actor_seat == seat_rot)
            major_p, minor_p, use_minor = opp_ro, hero_ro, is_hero
        else:
            is_hero = (actor_seat != seat_rot)
            major_p, minor_p, use_minor = hero_ro, opp_ro, ~is_hero

        if has_host_part:
            part = pool.pack_partitioned_step(c, use_minor, B_maj, B_min)
            if part["fits"]:
                raw_in = (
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
                return "part", major_p, minor_p, _put_tuple(raw_in), is_hero

        if ("desc_bk" in v) and ("tok_pub_pad128_u16" in v):
            raw_in = (
                v["tok_pub_pad128_u16"],
                v["events_u32"],
                np.asarray(v["event_lens"], dtype=np.int32),
                v["desc_bk"],
                np.asarray(v["legal_counts"], dtype=np.int32),
                use_minor,
            )
            return "full_bk", major_p, minor_p, _put_tuple(raw_in), is_hero

        raw_in = (
            v["tok_pub_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            v["desc_compact"],
            v["cand_game_id"],
            np.asarray(v["cand_offsets"], dtype=np.int32),
            np.asarray(v["legal_counts"], dtype=np.int32),
            use_minor,
        )
        return "full_legacy", major_p, minor_p, _put_tuple(raw_in), is_hero

    job_iter = iter(jobs)
    slot_job: list[tuple[int, int] | None] = [None] * n_slots
    slot_ranks: list[np.ndarray] = [np.full((B, 4), -1, dtype=np.int32) for _ in range(n_slots)]
    slot_done: list[np.ndarray] = [np.zeros((B,), dtype=np.bool_) for _ in range(n_slots)]
    slot_steps: list[int] = [0] * n_slots
    slot_ready_in: list[tuple[str, ParamsDict, ParamsDict, tuple[jax.Array, ...], np.ndarray] | None] = [
        None
    ] * n_slots
    slot_pending: list[tuple[jax.Array, np.ndarray] | None] = [None] * n_slots
    completed_ranks: dict[tuple[int, int], np.ndarray] = {}

    def _load_next_job(s: int) -> bool:
        nxt = next(job_iter, None)
        if nxt is None:
            slot_job[s] = None
            slot_ready_in[s] = None
            slot_pending[s] = None
            return False
        direction, w = nxt
        c = cohorts[s]
        pool.reset_eval_quads(c, int(eval_seed), int(w * quads_per_wave), False)
        slot_job[s] = nxt
        slot_ranks[s] = np.full((B, 4), -1, dtype=np.int32)
        slot_done[s] = np.zeros((B,), dtype=np.bool_)
        slot_steps[s] = 0
        slot_ready_in[s] = _prep_step_inputs(c, direction)
        slot_pending[s] = None
        return True

    def _launch_slot(s: int) -> None:
        inp = slot_ready_in[s]
        if inp is not None:
            mode, major_p, minor_p, d_in, is_hero = inp
            if mode == "part":
                assert _dual_greedy_part is not None
                ch_d = _dual_greedy_part(major_p, minor_p, *d_in)
            elif mode == "full_bk":
                fn_full = _get_dual_greedy_step_full_fn(
                    actor_cfg, B, rkops, dev.platform, use_desc_bk=True
                )
                ch_d = fn_full(major_p, minor_p, *d_in)
            else:
                fn_leg = _get_dual_greedy_step_full_fn(
                    actor_cfg, B, rkops, dev.platform, use_desc_bk=False
                )
                ch_d = fn_leg(major_p, minor_p, *d_in)
            slot_pending[s] = (ch_d, is_hero)
            slot_ready_in[s] = None

    def _finish_step_slot(s: int) -> None:
        nonlocal hero_call_opps, hero_calls, hero_riichi_opps, hero_riichis
        nonlocal hero_win_opps, hero_wins, total_kyokus
        pend = slot_pending[s]
        if pend is None:
            return
        ch_d, is_hero = pend
        slot_pending[s] = None
        c = cohorts[s]
        job = slot_job[s]
        assert job is not None
        direction, _w = job
        ch_local = np.asarray(jax.device_get(ch_d), dtype=np.int32)
        v = pool.views(c)
        offs = v["cand_offsets"]
        lcs = v["legal_counts"]
        act_ids = v["cand_action_id"]
        done_mask = slot_done[s]
        acts = np.zeros((B,), dtype=np.int32)
        alive = (~done_mask) & (lcs > 0)
        if np.any(alive):
            aidx = np.flatnonzero(alive)
            acts[aidx] = act_ids[offs[aidx] + ch_local[aidx]].astype(np.int32)
        pool.step_and_encode(c, acts, False, False)
        vn = pool.views(c)

        # Accumulate hero combat style stats on hero turns
        h_alive = alive & is_hero
        if np.any(h_alive):
            hero_call_opps += int(np.sum(vn["step_call_opp"][h_alive]))
            hero_calls += int(np.sum(vn["step_call_chosen"][h_alive]))
            hero_riichi_opps += int(np.sum(vn["step_riichi_opp"][h_alive]))
            hero_riichis += int(np.sum(vn["step_riichi_ch"][h_alive]))
            hero_win_opps += int(np.sum(vn["step_win_legal"][h_alive]))
            hero_wins += int(np.sum(vn["step_win_chosen"][h_alive]))
        total_kyokus += int(np.sum(vn["kyoku_done"]))

        newly = (vn["term_done"] > 0) & (~done_mask)
        if np.any(newly):
            nidx = np.flatnonzero(newly)
            slot_ranks[s][nidx] = vn["term_rank4"][nidx]
            done_mask[nidx] = True

        slot_steps[s] += 1
        if np.all(done_mask) or slot_steps[s] >= 3000:
            completed_ranks[job] = slot_ranks[s].copy()
            _load_next_job(s)
        else:
            slot_ready_in[s] = _prep_step_inputs(c, direction)

    for s in range(n_slots):
        _load_next_job(s)

    if n_slots == 2:
        # 2-cohort CPU-TPU ping-pong: keep TPU executing slot `cur` while Genoa CPU steps `other`!
        _launch_slot(0)
        cur = 1
        while any(j is not None for j in slot_job):
            other = 1 - cur
            if slot_ready_in[cur] is not None:
                _launch_slot(cur)
            if slot_pending[other] is not None:
                _finish_step_slot(other)
            cur = other
    else:
        while slot_job[0] is not None:
            _launch_slot(0)
            _finish_step_slot(0)

    quad_pl120_1v3: list[float] = []
    quad_pl120_3v1: list[float] = []
    quad_pt7d_1v3: list[float] = []
    quad_pt7d_3v1: list[float] = []
    quad_pt9d_1v3: list[float] = []
    quad_pt9d_3v1: list[float] = []
    quad_mr_1v3: list[float] = []
    quad_mr_3v1: list[float] = []

    for direction in (0, 1):  # 0 = 1v3 (1 hero vs 3 opp), 1 = 3v1 (3 hero vs 1 opp)
        for w in range(n_waves):
            final_ranks = completed_ranks[(direction, w)]
            # Aggregate per duplicate-deal quad (4 games per quad).
            # Direction 0 (1v3): unique seat k is Hero -> Hero's 1-seat payout.
            # Direction 1 (3v1): unique seat k is Opponent -> Opponent's 1-seat payout
            # (matching CUDA eval-v72 dir_3v1_opp 1:1, so Hero net = 0.5 * (dir_1v3 - dir_3v1_opp)!).
            for q in range(quads_per_wave):
                pl_q = pt7_q = pt9_q = mr_q = 0.0
                for k in range(4):
                    g = 4 * q + k
                    rk = int(final_ranks[g, k])  # rank of unique seat k
                    pl_q += _PL120_U[rk]
                    pt7_q += _PT7D_U[rk]
                    pt9_q += _PT9D_REL_U[rk]
                    mr_q += (rk + 1.0)
                    if direction == 0:
                        hero_ranks[rk] += 1
                    else:
                        for s in range(4):
                            if s != k:
                                hero_ranks[int(final_ranks[g, s])] += 1
                if direction == 0:
                    quad_pl120_1v3.append(pl_q / 4.0)
                    quad_pt7d_1v3.append(pt7_q / 4.0)
                    quad_pt9d_1v3.append(pt9_q / 4.0)
                    quad_mr_1v3.append(mr_q / 4.0)
                else:
                    quad_pl120_3v1.append(pl_q / 4.0)
                    quad_pt7d_3v1.append(pt7_q / 4.0)
                    quad_pt9d_3v1.append(pt9_q / 4.0)
                    quad_mr_3v1.append(mr_q / 4.0)

    q_pl_1 = np.asarray(quad_pl120_1v3, dtype=np.float64)
    q_pl_3_opp = np.asarray(quad_pl120_3v1, dtype=np.float64)
    q_pt7_1 = np.asarray(quad_pt7d_1v3, dtype=np.float64)
    q_pt7_3_opp = np.asarray(quad_pt7d_3v1, dtype=np.float64)
    q_pt9_1 = np.asarray(quad_pt9d_1v3, dtype=np.float64)
    q_pt9_3_opp = np.asarray(quad_pt9d_3v1, dtype=np.float64)
    q_mr_1 = np.asarray(quad_mr_1v3, dtype=np.float64)
    q_mr_3_opp = np.asarray(quad_mr_3v1, dtype=np.float64)

    # Bidirectional net per matched duplicate-deal quad (1:1 identical to CUDA eval-v72!)
    q_pl_net = 0.5 * (q_pl_1 - q_pl_3_opp)
    q_pt7_net = 0.5 * (q_pt7_1 - q_pt7_3_opp)
    q_pt9_net = 0.5 * (q_pt9_1 - q_pt9_3_opp)
    q_mr_net = 0.5 * (q_mr_1 + (5.0 - q_mr_3_opp))

    nq = int(q_pl_net.size)
    t_crit = _t_crit_95(nq - 1)

    def _stats(arr: np.ndarray) -> tuple[float, float, float, float, float, float]:
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
        p05 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return m, se, m - t_crit * se, m + t_crit * se, p05, p95

    pl_m, pl_se, pl_lo, pl_hi, pl_p05, pl_p95 = _stats(q_pl_net)
    pt7_m, pt7_se, pt7_lo, pt7_hi, pt7_p05, pt7_p95 = _stats(q_pt7_net)
    pt9_m, pt9_se, pt9_lo, pt9_hi, _, _ = _stats(q_pt9_net)
    mr_m, mr_se, mr_lo, mr_hi, mr_p05, mr_p95 = _stats(q_mr_net)
    pl1_m, pl1_se, _, _, _, _ = _stats(q_pl_1)
    pl3_m, pl3_se, _, _, _, _ = _stats(q_pl_3_opp)

    wall_s = time.perf_counter() - t0
    total_games = actual_quads * 4 * 2
    rank_tot = max(int(np.sum(hero_ranks)), 1)

    return {
        "eval_seed": int(eval_seed),
        "opp_type": "s1_h2h",
        "bidirectional": True,
        "aivat_applied": False,
        "games": int(total_games),
        "games_completed": int(total_games),
        "quads_per_dir": int(nq),
        "games_per_sec": float(total_games) / max(wall_s, 1.0e-6),
        "wall_s": float(wall_s),
        "arena_pl120": pl_m,
        "arena_pl120_se": pl_se,
        "arena_pl120_ci95_lo": pl_lo,
        "arena_pl120_ci95_hi": pl_hi,
        "arena_pl120_1v3": pl1_m,
        "arena_pl120_3v1": -pl3_m,
        "arena_pl_raw": pl_m / 120.0,
        "arena_pl_raw_se": pl_se / 120.0,
        "arena_pl_raw_ci95_lo": pl_lo / 120.0,
        "arena_pl_raw_ci95_hi": pl_hi / 120.0,
        "arena_pl_raw_p05": pl_p05 / 120.0,
        "arena_pl_raw_p95": pl_p95 / 120.0,
        "dir_1v3": {
            "games": int(actual_quads * 4),
            "quads": int(nq),
            "arena_pl_raw": pl1_m / 120.0,
            "arena_pl_raw_se": pl1_se / 120.0,
        },
        "dir_3v1_opp": {
            "games": int(actual_quads * 4),
            "quads": int(nq),
            "arena_pl_raw": pl3_m / 120.0,
            "arena_pl_raw_se": pl3_se / 120.0,
        },
        "pt_7d": pt7_m,
        "pt_7d_se": pt7_se,
        "pt_7d_ci95_lo": pt7_lo,
        "pt_7d_ci95_hi": pt7_hi,
        "pt_7d_p05": pt7_p05,
        "pt_7d_p95": pt7_p95,
        "pt7d": pt7_m,
        "pt7d_se": pt7_se,
        "pt_9d_rel": pt9_m,
        "pt_9d_rel_se": pt9_se,
        "pt_9d_rel_ci95_lo": pt9_lo,
        "pt_9d_rel_ci95_hi": pt9_hi,
        "pt9d_rel": pt9_m,
        "mean_rank": mr_m,
        "mean_rank_se": mr_se,
        "mean_rank_ci95_lo": mr_lo,
        "mean_rank_ci95_hi": mr_hi,
        "mean_rank_p05": mr_p05,
        "mean_rank_p95": mr_p95,
        "rank_rates": [float(hero_ranks[r]) / float(rank_tot) for r in range(4)],
        "call_rate": float(hero_calls) / float(max(hero_call_opps, 1)),
        "riichi_rate": float(hero_riichis) / float(max(hero_riichi_opps, 1)),
        "win_chosen_rate": float(hero_wins) / float(max(hero_win_opps, 1)),
        "quad_pl120_net": [round(float(x), 4) for x in q_pl_net],
    }
