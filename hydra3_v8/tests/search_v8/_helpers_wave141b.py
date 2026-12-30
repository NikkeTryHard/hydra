from __future__ import annotations

from ._common import (
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    np,
    pick_bucket,
    resolve_flat_pub_layout,
)


def _wave141b_sections3_4(
    _SlicesMext: Any,
    sh: Any,
) -> None:
    # 3) End-to-end V8SearchEngine parity: fused P=3 single-JIT + const_args bound JITs vs
    #    separate P=3 across compact_mode=True (bucket drops, staggered b0!=b1!=b2, early slice
    #    finish) + Wave-141C step_wave_and_pack_pub_fast zero-alloc path, for BOTH seq_halving!
    buckets = (24, 48, 96, 128, 256, 512)
    wv_e2e = 8
    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"FP3_{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k * 13 + 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _CompactP3Pool:
        """C++-faithful 6-slot compact-mode pool with separate flat_pub vs bucket_pub_cache."""

        def __init__(self, *, expose_fast: bool) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(6)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(6)]
            self._cfg_buckets: tuple[int, ...] = ()
            self._expose_fast = expose_fast
            self.fast_calls = 0

        def _get_buf(self, sid: int, b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            return buf

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = self._get_buf(sid, b, compact=compact)
            buf.fill(0)
            orig_ids = st["orig_map"][: int(st["n_comp"])]
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 29
                    + int(st["lane_root"][o]) * 13
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 7
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32((sig ^ 0xA5A5) & 0xFFFFFFFF)
                buf[lay.s_meta + i] = np.uint32((sig % 17) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 5) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            st["cur_buf"] = buf
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Deliberately stagger latch depths across models (m=0 finishes earliest, m=2 latest)
            # to exercise bucket drops, b0 != b1 != b2 lifting, and early slice termination!
            m_tag = int(lane_kw[0] % 3) if n_l > 0 else 0
            r_mod = (lane_kw * 5 + lane_root * 3 + lane_cand) % 10
            latch_at = np.where(
                r_mod < 4,
                1 + m_tag,
                np.where(r_mod < 7, 3 + m_tag, np.where(r_mod < 9, 5 + m_tag, 12)),
            ).astype(np.int32)
            init_b = int(kw["active_bucket"])
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "cur_bucket": init_b,
                "compact_mode": False,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
                "cur_buf": None,
            }
            self.slots[sid] = st
            self._write_rows(sid, st, init_b, compact=False)
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            assert int(bucket) == int(st["cur_bucket"])
            return st["cur_buf"]

        def _step_core(
            self, sid: int, acts: np.ndarray, b_list: tuple[int, ...]
        ) -> tuple[int, int]:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            assert int(acts.shape[0]) >= n_comp
            st["ply"] += 1
            ply = int(st["ply"])
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_bonus = (
                    0.42 if st["lane_cand"][o] == 2 else (0.19 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += (
                    c_bonus + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                )
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
            n_act = int(np.sum(st["active"] > 0))
            if n_act <= 0:
                return (0, 0)
            b_s = pick_bucket(n_act, b_list)
            if b_s != int(st["cur_bucket"]):
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(int(st["n_comp"]))
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
                st["compact_mode"] = True
            self._write_rows(sid, st, b_s, compact=bool(st["compact_mode"]))
            return (n_act, b_s)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            n_act, b_s = self._step_core(sid, acts, tuple(buckets))
            if n_act <= 0:
                return (0, 0, None, None)
            return (n_act, b_s, None, self.slots[sid]["cur_buf"])

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = st["acc"][op].astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _CompactP3FastPool(_CompactP3Pool):
        def configure_step_defaults(self, buckets_in: tuple[int, ...], payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in buckets_in)

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
        ) -> tuple[int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            assert self._cfg_buckets
            assert acts.dtype == np.int32 and acts.ndim == 1 and acts.flags.c_contiguous
            self.fast_calls += 1
            return self._step_core(sid, acts, self._cfg_buckets)

    def _eval_soa_slice(m_id: int, flat_u32: np.ndarray, b_i: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ext0 = (
            flat_u32[lay.s_ext : lay.s_ext + b_i * 312 : 312].astype(np.int64)
            if lay.s_ext >= 0
            else np.zeros((b_i,), dtype=np.int64)
        )
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        db0 = flat_u32[lay.s_db : lay.s_db + b_i * 128 : 128].astype(np.int64)
        el = flat_u32[lay.s_meta : lay.s_meta + b_i].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        h = (tok0 * 3 + ext0 * 5 + ev0 * 7 + (db0 & 0xFF) + el * 11 + m_id * 17) % np.maximum(lc, 1)
        return h.astype(np.int32)

    bf1 = np.uint16(0x3F80)
    n_roots = 10
    tok_e2e = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    # Mix E1 and S4W roots so 6-slot pool runs TWO P=3 super-waves concurrently (slots 0..2 + 3..5)!
    tok_e2e[[1, 4, 7], TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg_e2e = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg_e2e[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep_e2e = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok_e2e,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_p3(
        *, seq_h: bool, fuse_p: bool, use_fast_pool: bool
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], int, int, int, int]:
        launch_cnt = [0]
        captured_q: list[np.ndarray] = []

        def _mk_leg(m_id: int) -> dict[int, Any]:
            return {
                b: (
                    lambda _p, fl, _m=m_id, _b=b: (
                        launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                        _eval_soa_slice(_m, fl, _b),
                    )[1]
                )
                for b in buckets
            }

        def _mk_bnd(m_id: int) -> dict[int, Any]:
            return {
                b: (
                    lambda fl, _m=m_id, _b=b: (
                        launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                        _eval_soa_slice(_m, fl, _b),
                    )[1]
                )
                for b in buckets
            }

        fused_map: dict[int, Any] = {
            b: (
                lambda u0, u1, u2, _b=b: (
                    launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                    np.stack(
                        [
                            _eval_soa_slice(0, u0, _b),
                            _eval_soa_slice(1, u1, _b),
                            _eval_soa_slice(2, u2, _b),
                        ],
                        axis=0,
                    ),
                )[1]
            )
            for b in buckets
        }

        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            wire_version=wv_e2e,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=9,
            seq_halving=seq_h,
            fuse_portfolio_waves=fuse_p,
        )
        pool: Any = (
            _CompactP3FastPool(expose_fast=True)
            if use_fast_pool
            else _CompactP3Pool(expose_fast=False)
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_e2e,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_mk_leg(0), _mk_leg(1), _mk_leg(2)),
            portfolio_bound_jits=(_mk_bnd(0), _mk_bnd(1), _mk_bnd(2)) if fuse_p else (),
            fused_portfolio_jits=fused_map if fuse_p else {},
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=sh if fuse_p else None,
            b2_logit_bias=0.0,
            is_cpu=not fuse_p,
        )
        if fuse_p:
            # Direct bound/fused path must NOT spawn ThreadPoolExecutor even when is_cpu=False!
            assert eng._h2d_exec is None
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        try:
            act = eng.select_cohort_actions(0, prep_e2e)
            return (
                act,
                captured_q,
                eng.telemetry.to_dict(),
                launch_cnt[0],
                eng._fused_portfolio_launches,
                eng._fused_portfolio_slots_saved,
                int(getattr(pool, "fast_calls", 0)),
            )
        finally:
            eng.close()

    for seq_h in (True, False):
        act_sep, q_sep, td_sep, l_sep, f_sep, _, _ = _run_p3(
            seq_h=seq_h, fuse_p=False, use_fast_pool=False
        )
        assert f_sep == 0
        for use_fast in (False, True):
            act_f, q_f, td_f, l_f, f_cnt, f_saved, fast_c = _run_p3(
                seq_h=seq_h, fuse_p=True, use_fast_pool=use_fast
            )
            assert f_cnt > 0 and f_saved == 2 * f_cnt
            assert l_f < l_sep, f"seq_h={seq_h}, fast={use_fast}: {l_f} !< {l_sep}"
            if use_fast:
                assert fast_c > 0
            np.testing.assert_array_equal(act_f, act_sep)
            assert len(q_f) == len(q_sep) == n_roots
            for qa, qb in zip(q_f, q_sep):
                np.testing.assert_array_equal(qa, qb)
            for k_int in (
                "search_overrides",
                "latched_lanes",
                "total_lanes",
                "open_leaf_vgrp_evals",
                "rollout_waves",
            ):
                assert td_f[k_int] == td_sep[k_int], f"{k_int}: {td_f[k_int]} != {td_sep[k_int]}"
            for k_flt in ("mean_rollout_plies", "crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
                assert td_f[k_flt] == td_sep[k_flt], f"{k_flt}: {td_f[k_flt]} != {td_sep[k_flt]}"

    # 4) Verify shared-pool configure_step_defaults safety: two live engines sharing one pool
    #    with different (buckets, payoff) must NOT clobber each other; after close(), re-claim works!
    shared_pool = _CompactP3FastPool(expose_fast=True)
    cfg_sh = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=wv_e2e)
    eng_a = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 96),
        wave_cap=96,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_b_same = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 96),
        wave_cap=96,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_c_diff = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 128),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng_a._has_fast_step_pack is True
        assert eng_b_same._has_fast_step_pack is True
        assert eng_c_diff._has_fast_step_pack is False
        assert shared_pool._cfg_buckets == (24, 48, 96)
    finally:
        eng_c_diff.close()
        eng_b_same.close()
        eng_a.close()
    # Once all previous owners close, a new engine can cleanly claim new defaults on the same pool!
    eng_d = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 128),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.5, 0.0, -1.5], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng_d._has_fast_step_pack is True
        assert shared_pool._cfg_buckets == (24, 48, 128)
    finally:
        eng_d.close()
