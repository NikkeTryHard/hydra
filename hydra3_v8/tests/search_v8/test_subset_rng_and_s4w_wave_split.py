from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    KIND_PON,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    ROLLOUT_BUCKETS,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    np,
    patch,
    pick_bucket,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
)


def test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel() -> None:
    """Verify Stage-2 subset eff_seed decoupling and unpadded mixed discard+non-discard 0-C_0."""
    from hydra3_v8._runtime import (
        cube_compress_two_stage_packed_np,
        recompress_rank_cube_stage2_survivors_np,
    )
    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        compute_compression_ess_stats,
        randomized_moment_compress_batch,
    )

    # 1) Subset RNG mixing in recompress_rank_cube_stage2_survivors_np.
    rng = np.random.default_rng(11402)
    g_cnt, k_prop, k_w = 4, 96, 64
    k0, k1 = 32, 32
    w_raw = np.zeros((g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        w_raw[:, k, 0, 0] = k
    wv_raw = np.ones((g_cnt, k_prop), dtype=np.uint8)
    lw = rng.normal(0.0, 0.6, size=(g_cnt, k_prop))
    p_ex = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    p_norm = p_ex / np.sum(p_ex, axis=1, keepdims=True)
    ctrl_all = rng.normal(0.0, 0.5, size=(g_cnt, k_prop, 2))
    seed_s2 = 0x123456789ABCDEF0
    s2_ctx: dict[str, Any] = {
        "w_raw": w_raw,
        "wv_raw": wv_raw,
        "p_norm": p_norm,
        "has_mass": np.ones((g_cnt,), dtype=bool),
        "valid_mask": np.ones((g_cnt, k_prop), dtype=bool),
        "ctrl_all": ctrl_all,
        "sl_faces": np.tile(np.array([[4, 22]], dtype=np.int32), (g_cnt, 1)),
        "k0": k0,
        "k1": k1,
        "seed": seed_s2,
    }
    worlds = np.zeros((g_cnt, k_w, 4, 37), dtype=np.uint8)
    wv = np.ones((g_cnt, k_w), dtype=np.uint8)
    weights = np.full((g_cnt, k_w), 1.0 / k_w, dtype=np.float64)
    seen_root_seeds: list[np.ndarray] = []

    def _spy_rmcb(*args: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        rs = kw.get("root_seeds_u64")
        assert rs is not None, "Wave-143C requires per-root root_seeds_u64 for 0-ULP invariance"
        seen_root_seeds.append(np.asarray(rs, dtype=np.uint64).copy())
        return randomized_moment_compress_batch(*args, **kw)

    with patch("hydra3_v8.balanced_compress.randomized_moment_compress_batch", _spy_rmcb):
        # Full batch derives deterministic per-root seeds from `(seed_s2, li)`.
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            survivor_cols=np.tile(np.array([[0, 1]], dtype=np.int32), (g_cnt, 1)),
        )
        # Disjoint equal-length E1-S3 [0, 1] and S4W [2, 3] slices get distinct per-root seeds
        # that exactly match the corresponding slices of the full batch (0-ULP chunk invariance!).
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            global_roots=[0, 1],
            local_roots=[0, 1],
            survivor_cols=np.array([[0, 1], [0, 1]], dtype=np.int32),
        )
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            global_roots=[2, 3],
            local_roots=[2, 3],
            survivor_cols=np.array([[0, 1], [0, 1]], dtype=np.int32),
        )
    assert len(seen_root_seeds) == 3
    assert len(set(seen_root_seeds[0].tolist())) == g_cnt
    assert set(seen_root_seeds[1].tolist()).isdisjoint(set(seen_root_seeds[2].tolist()))
    np.testing.assert_array_equal(seen_root_seeds[1], seen_root_seeds[0][:2])
    np.testing.assert_array_equal(seen_root_seeds[2], seen_root_seeds[0][2:])

    # 2) Unpadded mixed discard+non-discard sentinel in build_action_diff_compression_features_np.
    desc_m = np.full((3, 8, 16), -1, dtype=np.int32)
    # Root 0: mixed [DISCARD(4), DISCARD(22), PON(4)] -> unpadded sl_faces [4, 22], mixed=True.
    desc_m[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_m[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 22]
    desc_m[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_PON, 4]
    # Root 1: all discards [DISCARD(1), DISCARD(9)] -> unpadded sl_faces [1, 9], mixed=False.
    desc_m[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 1]
    desc_m[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_TSUMOGIRI, 9]
    # Root 2: all non-discard [PON(4), PASS] -> mixed=False.
    desc_m[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_PON, 4]
    desc_m[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [0, -1]
    h_cands_m = [
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    ]
    hnd = extract_shortlist_has_non_discard_np(desc_m, h_cands_m)
    assert hnd.tolist() == [True, False, False]

    sl2 = extract_shortlist_tile_faces_np(desc_m[:2], h_cands_m[:2], max_m=4)
    assert sl2.tolist() == [[4, 22], [1, 9]]  # no -1 pad column!

    phys_m = np.zeros((2, k_prop, 3, 4), dtype=np.uint32)
    tok_m = np.zeros((2, 39, 128), dtype=np.float32)
    tok_m[:, 34:38, 12] = np.array([25000.0, 28000.0, 24000.0, 23000.0], dtype=np.float32) / 1e5
    tok_m[:, 38, 7] = 0.70
    for g_i in range(2):
        for k_i in range(k_prop):
            for o_i in range(3):
                if rng.random() < 0.25:
                    f_p = int(sl2[g_i, int(rng.integers(0, 2))])
                    phys_m[g_i, k_i, o_i, 1] |= np.uint32(1 << f_p)
                    phys_m[g_i, k_i, o_i, 3] = np.uint32((200 & 0x3FF) << 14)

    # All-discard backwards parity: has_non_discard=None and [False, False] match bit-for-bit.
    phi_base, ctrl_base = build_action_diff_compression_features_np(phys_m, tok_m, sl2)
    phi_all_disc, ctrl_all_disc = build_action_diff_compression_features_np(
        phys_m, tok_m, sl2, has_non_discard=[False, False]
    )
    assert np.array_equal(phi_base, phi_all_disc)
    assert np.array_equal(ctrl_base, ctrl_all_disc)
    assert phi_base.shape == (2, k_prop, 1)

    # Unpadded M=1 mixed root preserves 0 - C_0 instead of returning 0 feature cols!
    phi_m1_off, _ = build_action_diff_compression_features_np(
        phys_m[:1], tok_m[:1], sl2[:1, :1], has_non_discard=[False]
    )
    phi_m1_mix, ctrl_m1_mix = build_action_diff_compression_features_np(
        phys_m[:1], tok_m[:1], sl2[:1, :1], has_non_discard=[True]
    )
    assert phi_m1_off.shape == (1, k_prop, 0)
    assert phi_m1_mix.shape == (1, k_prop, 1)
    assert np.allclose(phi_m1_mix[0, :, 0], -ctrl_m1_mix[0, :, 0], atol=1.0e-15)

    # Already-padded mixed root does NOT add a redundant column.
    sl_pad = np.array([[4, 22, -1], [1, 9, 10]], dtype=np.int32)
    phi_pad_off, _ = build_action_diff_compression_features_np(
        phys_m, tok_m, sl_pad, has_non_discard=[False, False]
    )
    phi_pad_mix, _ = build_action_diff_compression_features_np(
        phys_m, tok_m, sl_pad, has_non_discard=[True, False]
    )
    assert np.array_equal(phi_pad_off, phi_pad_mix)

    # End-to-end cube_compress_two_stage_packed_np preserves 0 - C_0 AND C_1 - C_0 on root 0
    # while keeping exact rank<=2 (ESS_slot >= 31.0) on all-discard root 1!
    w_m = np.zeros((2, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_m[:, k_i, 0, 0] = k_i
    w_o, _, wt_o, _ = cube_compress_two_stage_packed_np(
        w_m,
        np.ones((2, k_prop), dtype=np.uint8),
        lw[:2],
        phys_m,
        tok_m,
        k_w=64,
        seed_u64=1149,
        shortlist_tile_faces=sl2,
        shortlist_has_non_discard=hnd[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
    )
    w_s0_r0 = 2.0 * wt_o[0, :32]
    idx_s0_r0 = w_o[0, :32, 0, 0].astype(np.intp)
    assert (
        abs(
            float(w_s0_r0 @ (-ctrl_base[0, idx_s0_r0, 0]))
            - float(p_norm[0] @ (-ctrl_base[0, :, 0]))
        )
        < 1.0e-11
    )
    assert (
        abs(
            float(w_s0_r0 @ (ctrl_base[0, idx_s0_r0, 1] - ctrl_base[0, idx_s0_r0, 0]))
            - float(p_norm[0] @ (ctrl_base[0, :, 1] - ctrl_base[0, :, 0]))
        )
        < 1.0e-11
    )
    w_s0_r1 = 2.0 * wt_o[1, :32]
    idx_s0_r1 = w_o[1, :32, 0, 0].astype(np.intp)
    ess_r1, _ = compute_compression_ess_stats(idx_s0_r1, w_s0_r1)
    assert float(ess_r1) >= 31.0 - 1.0e-9


def test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge() -> None:
    """Verify Win #1a: no forced 2-wave split on is_s4w or <2048 lanes, and no E1+S4W wave merge."""
    bf1 = np.uint16(0x3F80)
    buckets = (24, 48, 96, 128, 256, 512, 1024)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    # 1) plan_crn_waves: is_s4w=True stays 1 wave even when tot_p*k_i >= 2048 (<= wave_cap).
    cpos = [np.arange(4, dtype=np.int32) for _ in range(30)]
    cact = [np.arange(4, dtype=np.int32) for _ in range(30)]
    w_s4w = plan_crn_waves(
        cpos, cact, k_st=32, wave_cap=6144, buckets=ROLLOUT_BUCKETS, num_models=1, is_s4w=True
    )
    assert len(w_s4w) == 1 and w_s4w[0].is_s4w and int(w_s4w[0].pair_cand_pos.size) == 120
    w_e1_big = plan_crn_waves(
        cpos, cact, k_st=32, wave_cap=6144, buckets=ROLLOUT_BUCKETS, num_models=1, is_s4w=False
    )
    assert len(w_e1_big) == 2 and all(not w.is_s4w for w in w_e1_big)
    w_e1_small = plan_crn_waves(
        cpos[:15],
        cact[:15],
        k_st=32,
        wave_cap=6144,
        buckets=ROLLOUT_BUCKETS,
        num_models=1,
        is_s4w=False,
    )
    assert len(w_e1_small) == 1 and int(w_e1_small[0].pair_cand_pos.size) == 60

    # 1b) Pure-S4W plan_model_grouped_crn_waves preserves is_s4w=True and stays 1 wave even with
    #     merge_within_wave_cap=True and >=2048 lanes (Wave-121G P1-1 regression check!).
    w_s4w_only = plan_model_grouped_crn_waves(
        cpos,
        cact,
        0,
        32,
        num_models=1,
        wave_cap=6144,
        buckets=ROLLOUT_BUCKETS,
        is_s4w_hard=np.ones((30,), dtype=bool),
        merge_within_wave_cap=True,
    )
    assert (
        len(w_s4w_only) == 1
        and w_s4w_only[0].is_s4w
        and int(w_s4w_only[0].pair_cand_pos.size) == 120
    )

    # 2) Even with merge_s4w_within_wave_cap=True and tot_lanes <= wave_cap, mixed E1+S4W NEVER
    #    merges E1 into S4W waves (both SeqHalving overlap AND flat mode stay segregated!).
    n_roots = 6
    is_s4w = np.array([False, True, False, True, False, False], dtype=bool)
    tok = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok[is_s4w, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg[:, :4] = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"M{i}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _SegCheckPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.loaded_events: list[tuple[str, bool, int]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            roots_in_wave = [
                int((copy_idx[int(pair_root_local[p_i]), 0] >> 18) & 0xFFF) for p_i in range(n_p)
            ]
            s4_flags = {bool(is_s4w[r]) for r in roots_in_wave}
            assert len(s4_flags) == 1, f"Mixed E1+S4W leaked into one wave: {roots_in_wave}"
            w_s4w = next(iter(s4_flags))
            self.loaded_events.append(("load", w_s4w, int(np.min(src_kw))))
            latch_at = np.full((n_l,), 6 if w_s4w else 2, dtype=np.int32)
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "latch_at": latch_at,
                "w_s4w": w_s4w,
                "min_kw": int(np.min(src_kw)),
                "init_b": int(kw["active_bucket"]),
                "ply": 0,
            }
            return n_l

        def pack_slot_flat_pub_u32(self, _sid: int, b: int) -> np.ndarray:
            return np.zeros((2 * b,), dtype=np.uint32)

        def step_wave_and_pack_pub(
            self, sid: int, _acts: np.ndarray, **kw: Any
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            st = self.slots[sid]
            st["ply"] += 1
            if st["ply"] >= int(st["latch_at"][0]):
                st["active"][:] = 0
                st["latched"][:] = 1
                self.loaded_events.append(("done", bool(st["w_s4w"]), int(st["min_kw"])))
                return (0, 0, None, None)
            b_s = pick_bucket(int(st["active"].size), tuple(kw["buckets"]))
            return (int(st["active"].size), b_s, None, np.zeros((2 * b_s,), dtype=np.uint32))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    for seq_h in (True, False):
        pool = _SegCheckPool()
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=32,
            shortlist_m=4,
            seq_halving=seq_h,
            max_rollout_ply=16,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(
                {b: (lambda _p, f, _b=b: np.zeros((_b,), dtype=np.int32)) for b in buckets},
            ),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=1024,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            merge_s4w_within_wave_cap=True,
        )
        eng.select_cohort_actions(0, prep)
        assert (
            V8SearchEngine(
                cfg=cfg,
                mext=_Mext(),
                eval_pool=_ExtPool(),
                sp=pool,
                root_actor_fn=lambda *_a: {"action_logits": lg},
                portfolio_infer_params=("p0",),
                portfolio_rollout_jits=({},),
                pub_splits=pub_splits,
                rollout_buckets=buckets,
                wave_cap=1024,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=0.0,
                is_cpu=False,
            ).merge_s4w_within_wave_cap
            is False
        )
        if seq_h:
            e1_s1 = [
                i
                for i, (ev, s4, kw) in enumerate(pool.loaded_events)
                if ev == "load" and not s4 and kw >= 16
            ]
            s4_s0_done = [
                i
                for i, (ev, s4, kw) in enumerate(pool.loaded_events)
                if ev == "done" and s4 and kw < 16
            ]
            assert e1_s1 and s4_s0_done and min(e1_s1) < max(s4_s0_done)

    # 3) Pure-S4W V8SearchEngine cohort with >=2048 lanes (20 roots * 4 cands * 32 worlds = 2560)
    #    stays 1 Stage-0 wave (never split into 2) in both flat AND SeqHalving modes!
    n_s4 = 20
    tok_s4 = np.zeros((n_s4, 39, 128), dtype=np.uint16)
    tok_s4[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg_s4 = np.full((n_s4, 32), -9.0, dtype=np.float32)
    lg_s4[:, :4] = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    prep_s4 = {
        "n_hero": n_s4,
        "hero_tok_pad128_u16": tok_s4,
        "hero_events_u32": np.zeros((n_s4, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_s4,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_s4, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_s4,), 4, dtype=np.int32),
    }
    big_buckets = (24, 48, 96, 128, 256, 512, 1024, 2048, 2560, 3072, 6144)
    big_splits = {b: (b, 2 * b) for b in big_buckets}

    class _PureS4WPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.wave_loads: list[tuple[int, int]] = []  # (min_kw, n_lanes)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            n_l = int(pair_cand_act_id.size) * int(w_arr.shape[1])
            self.wave_loads.append((int(np.min(src_kw)), n_l))
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    for seq_h, k_w in ((False, 32), (True, 64)):
        p_s4 = _PureS4WPool()
        eng_s4 = V8SearchEngine(
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                shortlist_m=4,
                seq_halving=seq_h,
                max_rollout_ply=16,
            ),
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=p_s4,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_s4,
                "b1_probs": np.full((n_s4, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_s4, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(
                {b: (lambda _p, f, _b=b: np.zeros((_b,), dtype=np.int32)) for b in big_buckets},
            ),
            pub_splits=big_splits,
            rollout_buckets=big_buckets,
            wave_cap=6144,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            merge_s4w_within_wave_cap=True,
        )
        eng_s4.select_cohort_actions(0, prep_s4)
        s0_loads = [n_l for kw_m, n_l in p_s4.wave_loads if kw_m == 0]
        assert s0_loads == [2560], f"seq_h={seq_h}: expected 1 S4W wave of 2560, got {s0_loads}"
