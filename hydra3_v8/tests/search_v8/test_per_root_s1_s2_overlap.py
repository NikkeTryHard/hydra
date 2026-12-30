from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _mock_soa_flat_part_slices,
    np,
    pick_bucket,
    recompress_rank_cube_stage2_survivors_np,
    resolve_flat_pub_layout,
)


def test_wave143c_per_root_s1_s2_overlap_0ulp_parity() -> None:
    """Verify per-root S1->S2 overlap (P=1 & P=3, pure-S4W + rank_cube) has 0-ULP parity."""
    # 1) Direct chunk-invariance proof for `recompress_rank_cube_stage2_survivors_np` with root_seeds_u64.
    rng = np.random.default_rng(14301)
    g_cnt, k_prop, k0, k1 = 12, 96, 32, 32
    w_raw = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_raw[:, k_i, 0, 0] = k_i
    wv_raw = np.ones((g_cnt, k_prop), dtype=np.uint8)
    p_raw = rng.uniform(0.1, 2.0, size=(g_cnt, k_prop))
    p_norm = p_raw / np.sum(p_raw, axis=1, keepdims=True)
    ctrl_all = rng.normal(0.0, 0.4, size=(g_cnt, k_prop, 4))
    sl_faces = np.tile(np.array([[1, 5, 12, 23]], dtype=np.int32), (g_cnt, 1))
    surv_cols = np.array([[i % 4, (i + 1) % 4] for i in range(g_cnt)], dtype=np.int32)
    s2_ctx = {
        "w_raw": w_raw,
        "wv_raw": wv_raw,
        "p_norm": p_norm,
        "has_mass": np.ones((g_cnt,), dtype=bool),
        "valid_mask": np.ones((g_cnt, k_prop), dtype=bool),
        "ctrl_all": ctrl_all,
        "sl_faces": sl_faces,
        "k0": k0,
        "k1": k1,
        "seed": 0x14301430,
    }
    w_full = np.zeros((g_cnt, k0 + k1, 4, 37), dtype=np.uint8)
    wv_full = np.zeros((g_cnt, k0 + k1), dtype=np.uint8)
    wt_full = np.zeros((g_cnt, k0 + k1), dtype=np.float64)
    recompress_rank_cube_stage2_survivors_np(
        s2_ctx, w_full, wv_full, wt_full, survivor_cols=surv_cols
    )
    for chunk_sz in (1, 4):
        w_ch = np.zeros_like(w_full)
        wv_ch = np.zeros_like(wv_full)
        wt_ch = np.zeros_like(wt_full)
        for off in range(0, g_cnt, chunk_sz):
            sl_r = list(range(off, min(g_cnt, off + chunk_sz)))
            recompress_rank_cube_stage2_survivors_np(
                s2_ctx,
                w_ch,
                wv_ch,
                wt_ch,
                global_roots=sl_r,
                local_roots=sl_r,
                survivor_cols=surv_cols[sl_r],
            )
        np.testing.assert_array_equal(w_ch, w_full)
        np.testing.assert_array_equal(wv_ch, wv_full)
        np.testing.assert_array_equal(wt_ch, wt_full)

    # 2) End-to-end pure-S4W V8SearchEngine overlap test for BOTH P=1 and P=3 (9-slot fused)
    #    with `resampler="rank_cube"` + `seq_halving=True`: Stage-2 starts BEFORE Stage-1
    #    stragglers finish AND produces 0-ULP bit-exact parity vs `per_root_s1_s2_overlap=False`!
    buckets = (24, 48, 96, 128, 256, 512, 1024, 1536, 2048)
    wv_e2e = 8

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 8
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    n_roots = 10
    k_prop_e = 96
    k_w_e = 64
    bf1 = np.uint16(0x3F80)
    tok_s4 = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok_s4[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc_s4 = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    for r in range(n_roots):
        for c in range(4):
            desc_s4[r, c, DESC_COL_KIND] = KIND_DISCARD
            desc_s4[r, c, DESC_COL_PRIMARY_FACE] = (r * 3 + c) % 34
            desc_s4[r, c, DESC_COL_PRIMARY_RED] = 0
    lg_s4 = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg_s4[:, :4] = np.array([1.2, 1.0, 0.92, 0.78], dtype=np.float32)
    prep_s4 = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok_s4,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": desc_s4,
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    rng_p = np.random.default_rng(14302)
    phys_bank = np.zeros((n_roots, k_prop_e, 3, 4), dtype=np.uint32)
    for r in range(n_roots):
        for k_i in range(k_prop_e):
            if rng_p.random() < 0.35:
                f_hit = int(desc_s4[r, int(rng_p.integers(0, 4)), DESC_COL_PRIMARY_FACE])
                if f_hit < 32:
                    phys_bank[r, k_i, 0, 0] |= np.uint32(1 << f_hit)
                    phys_bank[r, k_i, 0, 1] |= np.uint32(1 << f_hit)
                phys_bank[r, k_i, 0, 2] |= np.uint32(1 << 4)
                phys_bank[r, k_i, 0, 3] = np.uint32(96 << 14)

    class _OverlapExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"OV{i:02d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _OverlapMext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k_i in range(K):
                    w[r, k_i, 0, 0] = k_i
                    w[r, k_i, 0, 1] = (r * 17 + k_i * 7) % 251
            ll = np.sin(np.arange(g * K, dtype=np.float32).reshape(g, K) * 0.37) * 0.4
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            gn = len(sb_in)
            kk = int(worlds.shape[1])
            out = np.zeros((gn, kk, 3, 4), dtype=np.uint32)
            for r in range(gn):
                idx_t = worlds[r, :, 0, 0].astype(np.intp)
                out[r] = phys_bank[r, idx_t]
            return out

    class _PerRootDonePool:
        def __init__(self, n_slots: int) -> None:
            self.num_slots = n_slots
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(n_slots)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(n_slots)]
            self._cfg_buckets: tuple[int, ...] = ()
            self.timeline: list[tuple[str, int, int]] = []  # (event, min_kw, n_roots)

        def configure_step_defaults(self, b_in: tuple[int, ...], payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in b_in)

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            buf.fill(0)
            orig_ids = st["orig_map"][: int(st["n_comp"])]
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 23
                    + int(st["lane_root"][o]) * 11
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 3
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32(sig)
                buf[lay.s_meta + i] = np.uint32((sig % 9) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 4) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            st["cur_buf"] = buf
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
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
            g_w = len(sb_w)
            min_kw = int(np.min(src_kw)) if src_kw.size > 0 else 0
            self.timeline.append(("load", min_kw, g_w))
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_rl = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 1].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_rl[sl] = rl
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Roots 0..7 latch early at ply 2; roots 8..9 are 8-ply S4W stragglers!
            latch_at = np.where(lane_root < 8, 2, 8).astype(np.int32)
            root_rem = np.zeros((g_w,), dtype=np.int32)
            for rl_v in lane_rl.tolist():
                root_rem[rl_v] += 1
            init_b = int(kw["active_bucket"])
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_rl": lane_rl,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "root_rem": root_rem,
                "done_queue": [],
                "min_kw": min_kw,
                "g_w": g_w,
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

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            st = self.slots[sid]
            out = np.asarray(st["done_queue"], dtype=np.int32)
            st["done_queue"] = []
            return out

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int] | tuple[int, int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            newly_done = 0
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_b = (
                    0.45 if st["lane_cand"][o] == 2 else (0.18 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += c_b + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
                    rl = int(st["lane_rl"][o])
                    st["root_rem"][rl] -= 1
                    if st["root_rem"][rl] == 0:
                        st["done_queue"].append(rl)
                        newly_done += 1
            n_act = int(np.sum(st["active"] > 0))
            if n_act <= 0:
                self.timeline.append(("done", int(st["min_kw"]), int(st["g_w"])))
                return (0, 0, newly_done) if return_done_roots else (0, 0)
            b_s = pick_bucket(n_act, self._cfg_buckets)
            if b_s != int(st["cur_bucket"]):
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(n_comp)
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
                st["compact_mode"] = True
            self._write_rows(sid, st, b_s, compact=bool(st["compact_mode"]))
            return (n_act, b_s, newly_done) if return_done_roots else (n_act, b_s)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _eval_soa(m_id: int, fl: np.ndarray, b_i: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = fl[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        lc = fl[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 * 3 + m_id * 11) % np.maximum(lc, 1)).astype(np.int32)

    def _run_ov(
        n_mod: int, r_ckpts: str, n_sl: int, enable_ov: bool
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], _PerRootDonePool, int]:
        captured_q: list[np.ndarray] = []
        pool = _PerRootDonePool(n_sl)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts=r_ckpts,
            wire_version=wv_e2e,
            k_worlds=k_w_e,
            k_prop=k_prop_e,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=12,
            seq_halving=True,
            resampler="rank_cube",
            per_root_s1_s2_overlap=enable_ov,
            s2_overlap_min_roots_s4w=4,
            fuse_portfolio_waves=(n_mod > 1),
        )
        leg_j = tuple(
            {b: (lambda _p, f, _m=m, _b=b: _eval_soa(_m, f, _b)) for b in buckets}
            for m in range(n_mod)
        )
        bnd_j = tuple(
            {b: (lambda f, _m=m, _b=b: _eval_soa(_m, f, _b)) for b in buckets} for m in range(n_mod)
        )
        fused_j = (
            {
                b: (
                    lambda u0, u1, u2, _b=b: np.stack(
                        [_eval_soa(0, u0, _b), _eval_soa(1, u1, _b), _eval_soa(2, u2, _b)],
                        axis=0,
                    )
                )
                for b in buckets
            }
            if n_mod == 3
            else {}
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_OverlapMext(),
            eval_pool=_OverlapExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_s4,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=tuple(f"p{i}" for i in range(n_mod)),
            portfolio_rollout_jits=leg_j,
            portfolio_bound_jits=bnd_j,
            fused_portfolio_jits=fused_j,
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=2048,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=n_sl,
        )
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        try:
            act = eng.select_cohort_actions(0, prep_s4)
            return act, captured_q, eng.telemetry.to_dict(), pool, eng._per_root_early_harvests
        finally:
            eng.close()

    for n_mod, r_ckpts, n_sl in ((1, "", 6), (3, "m0.st,m1.st,m2.st", 9)):
        act_on, q_on, td_on, pool_on, early_on = _run_ov(n_mod, r_ckpts, n_sl, True)
        act_off, q_off, td_off, _, early_off = _run_ov(n_mod, r_ckpts, n_sl, False)
        assert early_on > 0 and early_off == 0
        s2_loads = [
            i for i, (ev, mk, _) in enumerate(pool_on.timeline) if ev == "load" and mk >= 32
        ]
        s1_dones = [i for i, (ev, mk, _) in enumerate(pool_on.timeline) if ev == "done" and mk < 32]
        assert s2_loads and s1_dones and min(s2_loads) < min(s1_dones), (
            f"P={n_mod}: expected S2 overlap before S1 straggler done: {pool_on.timeline}"
        )
        np.testing.assert_array_equal(act_on, act_off)
        assert len(q_on) == len(q_off) == n_roots
        for qa, qb in zip(q_on, q_off):
            np.testing.assert_array_equal(qa, qb)
        for k_int in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
            assert td_on[k_int] == td_off[k_int]
        for k_flt in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
            assert td_on[k_flt] == td_off[k_flt]

    # 3) Regression check for active pipeline occupancy (Wave-136A MAJOR #2):
    #    When 2 waves are active (S4W + E1 concurrently in flight) and only 4 S4W roots finish
    #    early with s2_overlap_min_roots_s4w=16, active occupancy is 2 (> 1) so Stage-2 MUST NOT
    #    prematurely flush those 4 roots while E1 is still in flight!
    n_mix = (
        12  # roots 0..5 = S4W (4 fast @ ply 2, 2 stragglers @ ply 8); roots 6..11 = E1 (@ ply 5)
    )
    tok_mix = np.zeros((n_mix, 39, 128), dtype=np.uint16)
    tok_mix[:6, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc_mix = np.full((n_mix, 32, 16), -1, dtype=np.int8)
    for r in range(n_mix):
        for c in range(4):
            desc_mix[r, c, DESC_COL_KIND] = KIND_DISCARD
            desc_mix[r, c, DESC_COL_PRIMARY_FACE] = (r * 3 + c) % 34
            desc_mix[r, c, DESC_COL_PRIMARY_RED] = 0
    lg_mix = np.full((n_mix, 32), -9.0, dtype=np.float32)
    lg_mix[:, :4] = np.array([1.2, 1.0, 0.92, 0.78], dtype=np.float32)
    prep_mix = {
        "n_hero": n_mix,
        "hero_tok_pad128_u16": tok_mix,
        "hero_events_u32": np.zeros((n_mix, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_mix,), dtype=np.int32),
        "hero_desc_bk": desc_mix,
        "hero_legal_counts": np.full((n_mix,), 4, dtype=np.int32),
    }

    class _OccCheckPool(_PerRootDonePool):
        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            n_l = super().load_stage2_wave_ragged(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw
            )
            st = self.slots[sid]
            lr = st["lane_root"]
            # S4W roots 0..3 latch @ ply 2 (4 early roots); S4W 4..5 @ ply 9; E1 6..11 @ ply 5!
            st["latch_at"] = np.where(lr < 4, 2, np.where(lr < 6, 9, 5)).astype(np.int32)
            st["is_s4w_tag"] = bool(np.all(lr < 6))
            self.timeline[-1] = (
                "load_s4w" if st["is_s4w_tag"] else "load_e1",
                int(st["min_kw"]),
                int(st["g_w"]),
            )
            return n_l

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int] | tuple[int, int, int]:
            st = self.slots[sid]
            prev_len = len(self.timeline)
            res = super().step_wave_and_pack_pub_fast(
                sid,
                acts,
                compact_mode=compact_mode,
                actions_are_cand_idx=actions_are_cand_idx,
                auto_step_forced=auto_step_forced,
                return_done_roots=return_done_roots,
            )
            if len(self.timeline) > prev_len and self.timeline[-1][0] == "done":
                self.timeline[-1] = (
                    "done_s4w" if st["is_s4w_tag"] else "done_e1",
                    int(st["min_kw"]),
                    int(st["g_w"]),
                )
            return res

    pool_occ = _OccCheckPool(6)
    cfg_occ = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        wire_version=wv_e2e,
        k_worlds=k_w_e,
        k_prop=k_prop_e,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        max_rollout_ply=12,
        seq_halving=True,
        per_root_s1_s2_overlap=True,
        s2_overlap_min_roots_s4w=16,
        s2_overlap_min_roots_e1=32,
    )
    eng_occ = V8SearchEngine(
        cfg=cfg_occ,
        mext=_OverlapMext(),
        eval_pool=_OverlapExtPool(),
        sp=pool_occ,
        root_actor_fn=lambda *_a: {
            "action_logits": lg_mix,
            "b1_probs": np.full((n_mix, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_mix, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({b: (lambda _p, f, _b=b: _eval_soa(0, f, _b)) for b in buckets},),
        portfolio_bound_jits=({b: (lambda f, _b=b: _eval_soa(0, f, _b)) for b in buckets},),
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=2048,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        num_slots=6,
    )
    try:
        eng_occ.select_cohort_actions(0, prep_mix)
    finally:
        eng_occ.close()
    assert eng_occ._per_root_early_harvests >= 4
    s4w_s2_loads = [
        i for i, (ev, mk, _) in enumerate(pool_occ.timeline) if ev == "load_s4w" and mk >= 32
    ]
    e1_s1_dones = [
        i for i, (ev, mk, _) in enumerate(pool_occ.timeline) if ev == "done_e1" and mk < 32
    ]
    assert s4w_s2_loads and e1_s1_dones
    # While E1 Stage 1 is still active (occupancy=2), 4 early S4W roots MUST NOT prematurely flush!
    assert min(s4w_s2_loads) > min(e1_s1_dones), (
        f"Premature 4-root S4W flush while E1 was still in flight: {pool_occ.timeline}"
    )
