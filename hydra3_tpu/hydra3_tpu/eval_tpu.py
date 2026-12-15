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


def evaluate_h2h_tpu(
    hero_params: ParamsDict,
    opp_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    pool: Any,
    *,
    cohort: int = 2,
    eval_seed: int = 81000,
    num_quads_per_dir: int = 256,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
) -> dict[str, Any]:
    """Run exact duplicate-deal bidirectional H2H (num_quads_per_dir*4*2 games total)."""
    t0 = time.perf_counter()
    dev = device or jax.devices()[0]
    B = int(pool.batch_per_cohort)
    assert B % 4 == 0
    quads_per_wave = B // 4
    n_waves = max(1, (num_quads_per_dir + quads_per_wave - 1) // quads_per_wave)
    actual_quads = n_waves * quads_per_wave
    rkops = rollout_kernel_ops or {}

    # Pre-stack 6-layer rollout weights ONCE (eliminates up to 12,000x 26.1 MiB weight copies!)
    mega = rkops.get("rollout_mega_6l")
    if (
        mega is not None
        and hasattr(mega, "pack_weights")
        and actor_cfg.depth == 6
        and actor_cfg.rec_loops == 1
        and actor_cfg.enable_attn_res
        and actor_cfg.enable_graph_bias
    ):
        hero_ro: ParamsDict = {**hero_params, "_stacked_rollout_w": mega.pack_weights(hero_params, actor_cfg)}
        opp_ro: ParamsDict = {**opp_params, "_stacked_rollout_w": mega.pack_weights(opp_params, actor_cfg)}
    else:
        hero_ro = hero_params
        opp_ro = opp_params

    use_compact = B >= 64
    B_maj = min(B, ((int(math.ceil(B * 0.85)) + 11) // 12) * 12) if use_compact else B
    B_min = min(B, ((int(math.ceil(B * 0.375)) + 11) // 12) * 12) if use_compact else B

    @jax.jit
    def _dual_greedy_step(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc: jax.Array,
        gid: jax.Array,
        offs: jax.Array,
        lcs: jax.Array,
        use_minor: jax.Array,  # [B] bool (~25% True in both 1v3 and 3v1!)
    ) -> jax.Array:
        tok = jax.lax.bitcast_convert_type(tok_u16, jnp.bfloat16)

        def _full_eval(_):
            ma_o = forward_model(
                major_p, actor_cfg, tok, events_u32=ev, event_lens=el, desc_i8=desc,
                cand_game_id=gid, cand_offsets=offs, legal_counts=lcs,
                return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
            )
            mi_o = forward_model(
                minor_p, actor_cfg, tok, events_u32=ev, event_lens=el, desc_i8=desc,
                cand_game_id=gid, cand_offsets=offs, legal_counts=lcs,
                return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
            )
            return jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)

        if use_compact:
            n_min = jnp.sum(use_minor.astype(jnp.int32))
            n_maj = B - n_min
            fits = (n_maj <= B_maj) & (n_min <= B_min)

            def _compact_eval(_):
                idx_maj = jnp.argsort(use_minor.astype(jnp.int32))[:B_maj]
                idx_min = jnp.argsort((~use_minor).astype(jnp.int32))[:B_min]
                ma_sub = forward_model(
                    major_p, actor_cfg, tok[idx_maj], events_u32=ev[idx_maj], event_lens=el[idx_maj],
                    desc_i8=desc, cand_game_id=gid, cand_offsets=offs[idx_maj], legal_counts=lcs[idx_maj],
                    return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                ).action_logits
                mi_sub = forward_model(
                    minor_p, actor_cfg, tok[idx_min], events_u32=ev[idx_min], event_lens=el[idx_min],
                    desc_i8=desc, cand_game_id=gid, cand_offsets=offs[idx_min], legal_counts=lcs[idx_min],
                    return_dense_bk=True, skip_value_head=True, skip_belief_heads=True, kernel_ops=rkops,
                ).action_logits
                l_maj = jnp.zeros((B, 32), dtype=jnp.float32).at[idx_maj].set(ma_sub)
                l_min = jnp.zeros((B, 32), dtype=jnp.float32).at[idx_min].set(mi_sub)
                return jnp.where(use_minor[:, None], l_min, l_maj)

            logits = lax.cond(fits, _compact_eval, _full_eval, None)
        else:
            logits = _full_eval(None)

        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
        masked = jnp.where(valid_bk, logits, -1.0e30)
        return jnp.argmax(masked, axis=-1).astype(jnp.int32)

    seat_rot = np.arange(B, dtype=np.int32) & 3  # game 4*q+k has hero (1v3) or opp (3v1) at seat k
    quad_pl120_1v3: list[float] = []
    quad_pl120_3v1: list[float] = []
    quad_pt7d_1v3: list[float] = []
    quad_pt7d_3v1: list[float] = []
    quad_pt9d_1v3: list[float] = []
    quad_pt9d_3v1: list[float] = []
    quad_mr_1v3: list[float] = []
    quad_mr_3v1: list[float] = []
    hero_ranks = np.zeros(4, dtype=np.int64)
    hero_calls = hero_call_opps = hero_riichis = hero_riichi_opps = hero_wins = hero_win_opps = 0
    total_kyokus = 0

    for direction in (0, 1):  # 0 = 1v3 (1 hero vs 3 opp), 1 = 3v1 (3 hero vs 1 opp)
        for w in range(n_waves):
            pool.reset_eval_quads(cohort, int(eval_seed), int(w * quads_per_wave), False)
            final_ranks = np.full((B, 4), -1, dtype=np.int32)
            done_mask = np.zeros((B,), dtype=np.bool_)

            for _ in range(3000):
                if np.all(done_mask):
                    break
                v = pool.views(cohort)
                actor_seat = v["actor_seat"]
                if direction == 0:
                    is_hero = (actor_seat == seat_rot)
                    major_p, minor_p, use_minor = opp_ro, hero_ro, is_hero
                else:
                    is_hero = (actor_seat != seat_rot)
                    major_p, minor_p, use_minor = hero_ro, opp_ro, ~is_hero
                d_in = jax.device_put(
                    (
                        v["tok_pub_u16"].copy(),
                        v["events_u32"].copy(),
                        v["event_lens"].astype(np.int32, copy=True),
                        v["desc_compact"].copy(),
                        v["cand_game_id"].copy(),
                        v["cand_offsets"].astype(np.int32, copy=True),
                        v["legal_counts"].astype(np.int32, copy=True),
                        use_minor,
                    ),
                    dev,
                )
                ch_local = np.asarray(jax.device_get(_dual_greedy_step(major_p, minor_p, *d_in)), dtype=np.int32)
                offs = v["cand_offsets"]
                lcs = v["legal_counts"]
                act_ids = v["cand_action_id"]
                acts = np.zeros((B,), dtype=np.int32)
                alive = (~done_mask) & (lcs > 0)
                if np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = act_ids[offs[aidx] + ch_local[aidx]].astype(np.int32)
                pool.step_and_encode(cohort, acts, False, False)
                vn = pool.views(cohort)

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
                    final_ranks[nidx] = vn["term_rank4"][nidx]
                    done_mask[nidx] = True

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
