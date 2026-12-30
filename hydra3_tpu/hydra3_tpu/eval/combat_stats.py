"""H2H eval step execution, input preparation, and hero combat-stat accumulation."""

from __future__ import annotations

import inspect
from typing import Any

import jax
import numpy as np

from .h2h_runtime import H2hEvalRuntime
from .infer_jit import _get_dual_greedy_step_full_fn


def _run_h2h_steps(
    pool: Any,
    actor_cfg: Any,
    eff_opp_cfg: Any,
    dev: Any,
    sh: Any,
    is_cpu: bool,
    dims: tuple[int, int, int, int, int, int],
    host_flags: tuple[bool, bool, bool],
    step_cfg: tuple[int, int, bool, int],
    models: tuple[Any, Any, Any, Any],
    dg_dirs: tuple[Any, Any, Any, Any],
    dir_meta: tuple[Any, Any, Any],
    runtime: H2hEvalRuntime,
) -> tuple[Any, ...]:
    B, B_maj, B_min, B_tail, B_tail_maj, B_tail_min = dims
    has_flat_eval, has_host_part, use_tail_compact = host_flags
    quads_per_wave, eval_seed, indep_dir_seeds, max_steps = step_cfg
    hero_ro, opp_ro, hero_inf, opp_inf = models
    _dual_greedy_full_flat_dir, _dual_greedy_tail_flat_dir = dg_dirs[0:2]
    _dual_greedy_part_packed_dir, _dual_greedy_tail_packed_dir = dg_dirs[2:4]
    _dir_cert_flags, _dir_cfgs, _dir_ops = dir_meta
    seat_rot = runtime.seat_rot
    jobs = runtime.jobs
    cohorts = runtime.cohorts
    n_slots = runtime.n_slots
    _get_views = runtime._get_views
    use_skip_compact = runtime.use_skip_compact
    step_extra_kw = runtime.step_extra_kw
    hero_calls_dir = runtime.hero_calls_dir
    hero_call_opps_dir = runtime.hero_call_opps_dir
    hero_riichis_dir = runtime.hero_riichis_dir
    hero_riichi_opps_dir = runtime.hero_riichi_opps_dir
    hero_wins_dir = runtime.hero_wins_dir
    hero_win_opps_dir = runtime.hero_win_opps_dir
    hero_fuuro_kyokus_dir = runtime.hero_fuuro_kyokus_dir
    hero_seat_kyokus_dir = runtime.hero_seat_kyokus_dir
    total_kyokus = runtime.total_kyokus
    full_part_steps = runtime.full_part_steps
    tail_compact_steps = runtime.tail_compact_steps
    tail_overflow_steps = runtime.tail_overflow_steps
    slot_acts = runtime.slot_acts
    slot_n_alive = runtime.slot_n_alive
    slot_meta_full = runtime.slot_meta_full
    slot_tail_tok = runtime.slot_tail_tok
    slot_tail_ev = runtime.slot_tail_ev
    slot_tail_desc = runtime.slot_tail_desc
    slot_tail_meta = runtime.slot_tail_meta
    f_o_maj_lc = runtime.f_o_maj_lc
    f_o_min_el = runtime.f_o_min_el
    f_o_min_lc = runtime.f_o_min_lc
    f_o_inv = runtime.f_o_inv
    f_o_use = runtime.f_o_use
    t_o_maj_lc = runtime.t_o_maj_lc
    t_o_min_el = runtime.t_o_min_el
    t_o_min_lc = runtime.t_o_min_lc
    t_o_inv = runtime.t_o_inv
    t_o_use = runtime.t_o_use

    def _put_one(arr: np.ndarray) -> jax.Array:
        if is_cpu:
            return jax.device_put(np.array(arr, copy=True), sh)
        return jax.device_put(arr, sh)

    def _put_tuple(raw_in: tuple[Any, ...]) -> tuple[jax.Array, ...]:
        if is_cpu:
            return jax.device_put(
                tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in raw_in),
                sh,
            )
        return jax.device_put(raw_in, sh)

    def _prep_step_inputs(
        s: int,
        c: int,
        direction: int,
        done_mask: np.ndarray,
        v: dict[str, Any] | None = None,
    ) -> tuple[str, Any, Any, tuple[jax.Array, ...], np.ndarray, Any]:
        nonlocal full_part_steps, tail_compact_steps, tail_overflow_steps
        if v is None:
            v = _get_views(c)
        actor_seat = v["actor_seat"]
        if direction == 0:
            is_hero = actor_seat == seat_rot
            major_p, minor_p, use_minor = opp_ro, hero_ro, is_hero
            major_inf, minor_inf = opp_inf, hero_inf
        else:
            is_hero = actor_seat != seat_rot
            major_p, minor_p, use_minor = hero_ro, opp_ro, ~is_hero
            major_inf, minor_inf = hero_inf, opp_inf

        # Wave-8.5C Flat 1D uint32 path (1 H2D, 1 D2H, 34-leaf EvalInferParams, C++ tail + full!)
        if has_flat_eval:
            if use_tail_compact and slot_n_alive[s] <= B_tail:
                flat_u32, n_maj, n_min, overflow, maj_gids, min_gids, _n_alive = (
                    pool.pack_eval_step_flat_u32(c, use_minor, done_mask, B_tail_maj, B_tail_min)
                )
                if not overflow:
                    nm_i = int(n_maj)
                    nn_i = int(n_min)
                    maj_g = np.array(maj_gids[:nm_i], dtype=np.int32, copy=True)
                    min_g = np.array(min_gids[:nn_i], dtype=np.int32, copy=True)
                    tail_compact_steps += 1
                    return (
                        "tail_flat",
                        major_inf,
                        minor_inf,
                        (_put_one(flat_u32),),
                        is_hero,
                        (B_tail_maj, nm_i, nn_i, maj_g, min_g),
                    )
                tail_overflow_steps += 1

            flat_u32, n_maj, n_min, overflow, maj_gids, min_gids, _n_alive = (
                pool.pack_eval_step_flat_u32(c, use_minor, done_mask, B_maj, B_min)
            )
            if not overflow:
                nm_i = int(n_maj)
                nn_i = int(n_min)
                maj_g = np.array(maj_gids[:nm_i], dtype=np.int32, copy=True)
                min_g = np.array(min_gids[:nn_i], dtype=np.int32, copy=True)
                full_part_steps += 1
                return (
                    "full_flat",
                    major_inf,
                    minor_inf,
                    (_put_one(flat_u32),),
                    is_hero,
                    (B_maj, nm_i, nn_i, maj_g, min_g),
                )

        # Legacy Wave-8.5 dead-game tail compaction (mock / pre-8.5C C++ pool fallback)
        if (
            (not has_flat_eval)
            and use_tail_compact
            and ("tok_pub_pad128_u16" in v)
            and ("desc_bk" in v)
        ):
            lcs_v = v["legal_counts"]
            alive_idx = np.flatnonzero((~done_mask) & (lcs_v > 0))
            n_alive = int(alive_idx.size)
            if 0 < n_alive <= B_tail:
                use_min_a = use_minor[alive_idx]
                maj_pos = np.flatnonzero(~use_min_a)
                min_pos = np.flatnonzero(use_min_a)
                n_maj = int(maj_pos.size)
                n_min = int(min_pos.size)
                if n_maj <= B_tail_maj and n_min <= B_tail_min:
                    maj_g = alive_idx[maj_pos]
                    min_g = alive_idx[min_pos]
                    t_tok = slot_tail_tok[s]
                    t_ev = slot_tail_ev[s]
                    t_desc = slot_tail_desc[s]
                    t_meta = slot_tail_meta[s]

                    tok_src = v["tok_pub_pad128_u16"]
                    ev_src = v["events_u32"]
                    desc_src = v["desc_bk"]
                    el_src = v["event_lens"]

                    if n_maj > 0:
                        t_tok[:n_maj] = tok_src[maj_g]
                        t_ev[:n_maj] = ev_src[maj_g]
                        t_desc[:n_maj] = desc_src[maj_g]
                    if n_maj < B_tail_maj:
                        t_tok[n_maj:B_tail_maj] = 0
                        t_ev[n_maj:B_tail_maj] = 0
                        t_desc[n_maj:B_tail_maj] = 0

                    m0 = B_tail_maj
                    if n_min > 0:
                        t_tok[m0 : m0 + n_min] = tok_src[min_g]
                        t_ev[m0 : m0 + n_min] = ev_src[min_g]
                        t_desc[m0 : m0 + n_min] = desc_src[min_g]
                    if n_min < B_tail_min:
                        t_tok[m0 + n_min :] = 0
                        t_ev[m0 + n_min :] = 0
                        t_desc[m0 + n_min :] = 0

                    t_meta.fill(0)
                    if n_maj > 0:
                        t_meta[0:n_maj] = el_src[maj_g]
                        t_meta[t_o_maj_lc : t_o_maj_lc + n_maj] = lcs_v[maj_g]
                        t_meta[t_o_inv + maj_pos] = np.arange(n_maj, dtype=np.int32)
                    if n_min > 0:
                        t_meta[t_o_min_el : t_o_min_el + n_min] = el_src[min_g]
                        t_meta[t_o_min_lc : t_o_min_lc + n_min] = lcs_v[min_g]
                        t_meta[t_o_inv + min_pos] = np.arange(n_min, dtype=np.int32)
                    t_meta[t_o_use : t_o_use + n_alive] = use_min_a

                    tail_compact_steps += 1
                    return (
                        "tail_packed",
                        major_p,
                        minor_p,
                        _put_tuple((t_tok, t_ev, t_desc, t_meta)),
                        is_hero,
                        alive_idx,
                    )
                tail_overflow_steps += 1

        if has_host_part and (not has_flat_eval):
            part = pool.pack_partitioned_step(c, use_minor, B_maj, B_min)
            if part["fits"]:
                meta = slot_meta_full[s]
                meta[0:f_o_maj_lc] = part["maj_event_lens"]
                meta[f_o_maj_lc:f_o_min_el] = part["maj_legal_counts"]
                meta[f_o_min_el:f_o_min_lc] = part["min_event_lens"]
                meta[f_o_min_lc:f_o_inv] = part["min_legal_counts"]
                meta[f_o_inv:f_o_use] = part["inv_slot"]
                meta[f_o_use:] = part["use_minor_u8"]
                raw_in = (
                    part["maj_tok_pad128_u16"],
                    part["maj_events_u32"],
                    part["maj_desc_bk"],
                    part["min_tok_pad128_u16"],
                    part["min_events_u32"],
                    part["min_desc_bk"],
                    meta,
                )
                full_part_steps += 1
                return "part_packed", major_p, minor_p, _put_tuple(raw_in), is_hero, None

        if ("desc_bk" in v) and ("tok_pub_pad128_u16" in v):
            raw_in_list: list[Any] = [
                v["tok_pub_pad128_u16"],
                v["events_u32"],
                np.asarray(v["event_lens"], dtype=np.int32),
                v["desc_bk"],
                np.asarray(v["legal_counts"], dtype=np.int32),
                use_minor,
            ]
            if (actor_cfg.has_tok_ext or eff_opp_cfg.has_tok_ext) and (
                "tok_ext_u16" in v or "cand_feat_u16" in v
            ):
                raw_in_list.append(v.get("tok_ext_u16"))
                raw_in_list.append(v.get("cand_feat_u16"))
            return "full_bk", major_p, minor_p, _put_tuple(tuple(raw_in_list)), is_hero, None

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
        return "full_legacy", major_p, minor_p, _put_tuple(raw_in), is_hero, None

    job_iter = iter(jobs)
    slot_job: list[tuple[int, int] | None] = [None] * n_slots
    slot_ranks: list[np.ndarray] = [np.full((B, 4), -1, dtype=np.int32) for _ in range(n_slots)]
    slot_done: list[np.ndarray] = [np.zeros((B,), dtype=np.bool_) for _ in range(n_slots)]
    slot_seat_open: list[np.ndarray] = [np.zeros((B, 4), dtype=np.bool_) for _ in range(n_slots)]
    slot_steps: list[int] = [0] * n_slots
    slot_ready_in: list[tuple[str, Any, Any, tuple[jax.Array, ...], np.ndarray, Any] | None] = [
        None
    ] * n_slots
    slot_pending: list[tuple[str, jax.Array, np.ndarray, Any] | None] = [None] * n_slots
    completed_ranks: dict[tuple[int, int], np.ndarray] = {}

    # VR-1A (ADR-V72-038): exact CUDA eval_quad_seed parity (v72_eval_stats.hpp:16-25)
    _DIR_3V1_SALT = 0x3F1B72D19E3779B9
    _reset_eval_fn = getattr(pool, "reset_eval_quads", None)
    _has_native_indep_seed = False
    if _reset_eval_fn is not None:
        if "indep_dir_seeds" in (getattr(_reset_eval_fn, "__doc__", "") or ""):
            _has_native_indep_seed = True
        else:
            try:
                _has_native_indep_seed = (
                    "indep_dir_seeds" in inspect.signature(_reset_eval_fn).parameters
                )
            except (TypeError, ValueError):
                _has_native_indep_seed = False

    def _dir_seed(direction: int) -> int:
        if indep_dir_seeds and direction == 1:
            return (int(eval_seed) ^ _DIR_3V1_SALT) & 0xFFFFFFFFFFFFFFFF
        return int(eval_seed) & 0xFFFFFFFFFFFFFFFF

    def _load_next_job(s: int) -> bool:
        nxt = next(job_iter, None)
        if nxt is None:
            slot_job[s] = None
            slot_ready_in[s] = None
            slot_pending[s] = None
            return False
        direction, w = nxt
        c = cohorts[s]
        if _has_native_indep_seed:
            pool.reset_eval_quads(
                c,
                int(eval_seed) & 0xFFFFFFFFFFFFFFFF,
                int(w * quads_per_wave),
                False,
                use_skip_compact,
                direction == 1,
                bool(indep_dir_seeds),
            )
        else:
            pool.reset_eval_quads(c, _dir_seed(direction), int(w * quads_per_wave), False)
        slot_job[s] = nxt
        slot_ranks[s] = np.full((B, 4), -1, dtype=np.int32)
        slot_done[s] = np.zeros((B,), dtype=np.bool_)
        slot_seat_open[s].fill(False)
        slot_n_alive[s] = B
        slot_steps[s] = 0
        slot_ready_in[s] = _prep_step_inputs(s, c, direction, slot_done[s])
        slot_pending[s] = None
        return True

    def _launch_slot(s: int) -> None:
        inp = slot_ready_in[s]
        if inp is not None:
            job_s = slot_job[s]
            assert job_s is not None
            dir_s = int(job_s[0])
            cmaj_s, cmin_s = _dir_cert_flags[dir_s]
            mode, major_p, minor_p, d_in, is_hero, extra_meta = inp
            if mode == "tail_flat":
                fn_tf = _dual_greedy_tail_flat_dir[dir_s]
                assert fn_tf is not None
                ch_d = fn_tf(major_p, minor_p, d_in[0])
            elif mode == "full_flat":
                fn_ff = _dual_greedy_full_flat_dir[dir_s]
                assert fn_ff is not None
                ch_d = fn_ff(major_p, minor_p, d_in[0])
            elif mode == "tail_packed":
                fn_tp = _dual_greedy_tail_packed_dir[dir_s]
                assert fn_tp is not None
                ch_d = fn_tp(major_p, minor_p, *d_in)
            elif mode == "part_packed":
                fn_pp = _dual_greedy_part_packed_dir[dir_s]
                assert fn_pp is not None
                ch_d = fn_pp(major_p, minor_p, *d_in)
            elif mode == "full_bk":
                mj_cfg_s, mn_cfg_s = _dir_cfgs[dir_s]
                mj_ops_s, mn_ops_s = _dir_ops[dir_s]
                fn_full = _get_dual_greedy_step_full_fn(
                    mj_cfg_s,
                    B,
                    mj_ops_s,
                    dev.platform,
                    use_desc_bk=True,
                    apply_cert_maj=cmaj_s,
                    apply_cert_min=cmin_s,
                    minor_cfg=mn_cfg_s,
                    minor_rkops=mn_ops_s,
                )
                ch_d = fn_full(major_p, minor_p, *d_in)
            else:
                mj_cfg_s, mn_cfg_s = _dir_cfgs[dir_s]
                mj_ops_s, mn_ops_s = _dir_ops[dir_s]
                fn_leg = _get_dual_greedy_step_full_fn(
                    mj_cfg_s,
                    B,
                    mj_ops_s,
                    dev.platform,
                    use_desc_bk=False,
                    apply_cert_maj=cmaj_s,
                    apply_cert_min=cmin_s,
                    minor_cfg=mn_cfg_s,
                    minor_rkops=mn_ops_s,
                )
                ch_d = fn_leg(major_p, minor_p, *d_in)
            slot_pending[s] = (mode, ch_d, is_hero, extra_meta)
            slot_ready_in[s] = None

    def _finish_step_slot(s: int) -> None:
        nonlocal total_kyokus
        pend = slot_pending[s]
        if pend is None:
            return
        mode, ch_d, is_hero, extra_meta = pend
        slot_pending[s] = None
        c = cohorts[s]
        job = slot_job[s]
        assert job is not None
        direction, _w = job
        ch_local = np.asarray(jax.device_get(ch_d), dtype=np.int32)
        v = _get_views(c)
        done_mask = slot_done[s]
        acts = slot_acts[s]
        acts.fill(0)

        hero_gids_fast: np.ndarray | None = None
        aid_bk = v.get("cand_action_id_bk")
        if mode in ("full_flat", "tail_flat"):
            bm_cap, n_maj, n_min, maj_g, min_g = extra_meta
            if aid_bk is not None:
                if n_maj > 0:
                    acts[maj_g] = aid_bk[maj_g, ch_local[:n_maj]]
                if n_min > 0:
                    acts[min_g] = aid_bk[min_g, ch_local[bm_cap : bm_cap + n_min]]
            elif use_skip_compact:
                dbk = v["desc_bk"]
                if n_maj > 0:
                    acts[maj_g] = dbk[maj_g, ch_local[:n_maj], 0].view(np.uint8)
                if n_min > 0:
                    acts[min_g] = dbk[min_g, ch_local[bm_cap : bm_cap + n_min], 0].view(np.uint8)
            else:
                offs = v["cand_offsets"]
                act_ids = v["cand_action_id"]
                if n_maj > 0:
                    acts[maj_g] = act_ids[offs[maj_g] + ch_local[:n_maj]]
                if n_min > 0:
                    acts[min_g] = act_ids[offs[min_g] + ch_local[bm_cap : bm_cap + n_min]]
            # Direction 0 (1v3): minor==hero -> min_g; Direction 1 (3v1): major==hero -> maj_g!
            hero_gids_fast = min_g if direction == 0 else maj_g
            alive = None
        else:
            lcs = v["legal_counts"]
            alive = (~done_mask) & (lcs > 0)
            if aid_bk is not None and mode != "full_legacy":
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = aid_bk[extra_meta, ch_local[: extra_meta.size]]
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = aid_bk[aidx, ch_local[aidx]]
            elif use_skip_compact and mode != "full_legacy":
                dbk = v["desc_bk"]
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = dbk[extra_meta, ch_local[: extra_meta.size], 0].view(
                            np.uint8
                        )
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = dbk[aidx, ch_local[aidx], 0].view(np.uint8)
            else:
                offs = v["cand_offsets"]
                act_ids = v["cand_action_id"]
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = act_ids[
                            offs[extra_meta] + ch_local[: extra_meta.size]
                        ].astype(np.int32)
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = act_ids[offs[aidx] + ch_local[aidx]].astype(np.int32)

        pre_step_actor_seat = (
            np.array(v["actor_seat"], copy=True)
            if (
                v.get("kyoku_open_mask") is None
                and v.get("prev_actor_seat") is None
                and "actor_seat" in v
            )
            else None
        )
        if step_extra_kw:
            pool.step_and_encode(c, acts, False, False, **step_extra_kw)
        else:
            pool.step_and_encode(c, acts, False, False)
        vn = _get_views(c)

        # Accumulate hero combat style stats ONLY on active hero lanes (separated by 1v3 vs 3v1!)
        if hero_gids_fast is not None:
            if hero_gids_fast.size > 0:
                hero_call_opps_dir[direction] += int(vn["step_call_opp"][hero_gids_fast].sum())
                hero_calls_dir[direction] += int(vn["step_call_chosen"][hero_gids_fast].sum())
                hero_riichi_opps_dir[direction] += int(vn["step_riichi_opp"][hero_gids_fast].sum())
                hero_riichis_dir[direction] += int(vn["step_riichi_ch"][hero_gids_fast].sum())
                hero_win_opps_dir[direction] += int(vn["step_win_legal"][hero_gids_fast].sum())
                hero_wins_dir[direction] += int(vn["step_win_chosen"][hero_gids_fast].sum())
        else:
            assert alive is not None
            h_alive = alive & is_hero
            if np.any(h_alive):
                hero_call_opps_dir[direction] += int(np.sum(vn["step_call_opp"][h_alive]))
                hero_calls_dir[direction] += int(np.sum(vn["step_call_chosen"][h_alive]))
                hero_riichi_opps_dir[direction] += int(np.sum(vn["step_riichi_opp"][h_alive]))
                hero_riichis_dir[direction] += int(np.sum(vn["step_riichi_ch"][h_alive]))
                hero_win_opps_dir[direction] += int(np.sum(vn["step_win_legal"][h_alive]))
                hero_wins_dir[direction] += int(np.sum(vn["step_win_chosen"][h_alive]))

        # Track open-hand (!is_concealed) state per seat and count fuuro kyokus at kyoku end
        # (matches ext_eval_pool_tpu.hpp:394-397 instead of summing raw call actions).
        active_lanes = ~done_mask
        open_mask_arr = vn.get("kyoku_open_mask")
        if open_mask_arr is None:
            called_idx = np.flatnonzero(active_lanes & (vn["step_call_chosen"] > 0))
            if called_idx.size > 0:
                prev_seats = vn.get("prev_actor_seat")
                if prev_seats is not None:
                    slot_seat_open[s][called_idx, prev_seats[called_idx] & 3] = True
                elif pre_step_actor_seat is not None:
                    slot_seat_open[s][called_idx, pre_step_actor_seat[called_idx] & 3] = True

        kd_idx = np.flatnonzero(active_lanes & (vn["kyoku_done"] > 0))
        alive_kd = int(kd_idx.size)
        if alive_kd > 0:
            total_kyokus += alive_kd
            k_seats = seat_rot[kd_idx]
            if open_mask_arr is not None:
                km = open_mask_arr[kd_idx]
                if direction == 0:
                    hero_fuuro_kyokus_dir[0] += int(((km >> k_seats) & 1).sum())
                    hero_seat_kyokus_dir[0] += alive_kd
                else:
                    all_open = (km & 1) + ((km >> 1) & 1) + ((km >> 2) & 1) + ((km >> 3) & 1)
                    opp_open = (km >> k_seats) & 1
                    hero_fuuro_kyokus_dir[1] += int((all_open - opp_open).sum())
                    hero_seat_kyokus_dir[1] += 3 * alive_kd
            else:
                so = slot_seat_open[s]
                if direction == 0:
                    hero_fuuro_kyokus_dir[0] += int(so[kd_idx, k_seats].sum())
                    hero_seat_kyokus_dir[0] += alive_kd
                else:
                    all_open = so[kd_idx].sum(axis=1)
                    opp_open = so[kd_idx, k_seats].astype(np.int32)
                    hero_fuuro_kyokus_dir[1] += int((all_open - opp_open).sum())
                    hero_seat_kyokus_dir[1] += 3 * alive_kd
                so[kd_idx, :] = False

        td = vn["term_done"]
        if td.any():
            newly = (td > 0) & (~done_mask)
            if newly.any():
                nidx = np.flatnonzero(newly)
                slot_ranks[s][nidx] = vn["term_rank4"][nidx]
                done_mask[nidx] = True
                slot_n_alive[s] -= int(nidx.size)

        slot_steps[s] += 1
        if slot_n_alive[s] <= 0 or slot_steps[s] >= max_steps:
            completed_ranks[job] = slot_ranks[s].copy()
            _load_next_job(s)
        else:
            slot_ready_in[s] = _prep_step_inputs(s, c, direction, done_mask, v=vn)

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

    return (
        completed_ranks,
        (
            hero_calls_dir,
            hero_call_opps_dir,
            hero_riichis_dir,
            hero_riichi_opps_dir,
            hero_wins_dir,
            hero_win_opps_dir,
            hero_fuuro_kyokus_dir,
            hero_seat_kyokus_dir,
        ),
        full_part_steps,
        tail_compact_steps,
        tail_overflow_steps,
    )
