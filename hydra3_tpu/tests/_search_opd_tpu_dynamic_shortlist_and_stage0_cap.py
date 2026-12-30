from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_RIICHI_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        compute_hard_turn_mask,
        eval_search_tpu,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_RIICHI_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        compute_hard_turn_mask,
        eval_search_tpu,
        jnp,
        math,
        np,
    )


def test_w5a_dynamic_shortlist_and_grouped_rollout() -> None:
    """Verify S2 dynamic shortlist m in {2, 3} and zero-dead-lane grouped rollout_shortlist."""
    cfg_dyn = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=4,
        dynamic_shortlist_m=True,
        guard_min_pi=0.08,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord = eval_search_tpu.DesignCSearchCoordinator(
        cfg_dyn, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    # Row 0: lc==2 -> m=2 (no dead 3rd/4th slots).
    # Row 1: lc==4, p3=0.05 < 0.08, no def/sash -> m=2.
    # Row 2: lc==4, p3=0.14 >= 0.08, no def/sash -> m=3 (capped at 3, not 4).
    # Row 3: lc==4, p3=0.05 < 0.08, Oorasu Sashikomi fires on slot 3 -> m=3 with slot 3.
    # Row 4: lc==4, p3=0.05 < 0.08, def anchor fires on slot 3 (di=0.0 vs max=0.12) -> m=3.
    lg = np.full((5, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, :2] = [math.log(0.60), math.log(0.40)]
    for r_i in (1, 3, 4):
        lg[r_i, :4] = [math.log(0.70), math.log(0.22), math.log(0.05), math.log(0.03)]
    lg[2, :4] = [math.log(0.50), math.log(0.30), math.log(0.14), math.log(0.06)]
    lc = np.array([2, 4, 4, 4, 4], dtype=np.int32)
    desc = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(4):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5
    q0 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    cb = np.zeros((5, MAX_ACTIONS_BK), dtype=np.bool_)
    rud = np.zeros((5, 34), dtype=np.float32)
    rud[3, 15] = 0.20  # slot 3 face=15
    di = np.zeros((5, 34), dtype=np.float32)
    di[4, 0], di[4, 5], di[4, 10], di[4, 15] = 0.12, 0.08, 0.05, 0.00
    sl = coord._build_shortlist_mask(
        lg,
        q0,
        lc,
        cb,
        desc_arr=desc,
        deal_in_prob=di,
        ron_util_delta=rud,
        is_oorasu=np.array([False, False, False, True, False], dtype=np.bool_),
        hero_rank=np.array([1, 1, 1, 2, 1], dtype=np.int32),
    )
    assert np.array_equal(np.sum(sl, axis=-1), np.array([2, 2, 3, 3, 3])), (
        f"Unexpected dynamic shortlist counts: {np.sum(sl, axis=-1)}"
    )
    assert bool(sl[3, 3]) and int(coord._last_sashikomi_slot[3]) == 3
    assert bool(sl[4, 3]) and not bool(sl[1, 2]) and bool(sl[2, 2])

    # Fixed --no-dynamic-shortlist-m with shortlist_m=4 still emits 4 slots on lc==4,
    # and --shortlist-m 2 stays 2.
    cfg_fix4 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=4,
        dynamic_shortlist_m=False,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_fix4 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_fix4, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_fix4 = coord_fix4._build_shortlist_mask(lg, q0, lc, cb, desc_arr=desc)
    assert np.array_equal(np.sum(sl_fix4, axis=-1), np.array([2, 4, 4, 4, 4]))

    cfg_m2 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=2,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_m2 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_m2, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_m2 = coord_m2._build_shortlist_mask(lg, q0, lc, cb, desc_arr=desc)
    assert np.array_equal(np.sum(sl_m2, axis=-1), np.array([2, 2, 2, 2, 2]))

    # Grouped rollout_shortlist: verify zero -1 dead lanes and exact root-order reassembly across
    # G==0, all-m==2, all-m==3, and interleaved mixed m==2 / m==3 roots.
    class _FakeSp:
        def __init__(self, cap: int) -> None:
            self.batch_size = cap
            self.seen_cands: list[np.ndarray] = []
            self._views: list[dict[str, np.ndarray]] = [self._alloc(cap), self._alloc(cap)]
            self._n_lanes = [0, 0]

        @staticmethod
        def _alloc(cap: int) -> dict[str, np.ndarray]:
            return {
                "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
                "priv_extra_u16": np.zeros((cap, 39, 16), dtype=np.uint16),
                "events_u32": np.zeros((cap, 72), dtype=np.uint32),
                "event_lens": np.zeros((cap,), dtype=np.int32),
                "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
                "legal_counts": np.ones((cap,), dtype=np.int32),
                "root_seat": np.zeros((cap,), dtype=np.int32),
                "actor_seat": np.zeros((cap,), dtype=np.int32),
                "active": np.zeros((cap,), dtype=np.uint8),
                "latched": np.zeros((cap,), dtype=np.uint8),
                "leaf_util": np.zeros((cap,), dtype=np.float32),
            }

        def load_stage2_wave(
            self,
            slot_id: int,
            sb_list: list[bytes],
            w_sub: np.ndarray,
            cands: np.ndarray,
            **_: Any,
        ) -> int:
            del sb_list
            self.seen_cands.append(np.array(cands, dtype=np.int32, copy=True))
            gs, m_loc = int(cands.shape[0]), int(cands.shape[1])
            k_w = int(w_sub.shape[1])
            n_lanes = gs * m_loc * k_w
            self._n_lanes[slot_id] = n_lanes
            sv = self._views[slot_id]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["leaf_util"][:] = 0.0
            for li in range(gs):
                for si in range(m_loc):
                    cid = int(cands[li, si])
                    for kw in range(k_w):
                        lane = (li * m_loc + si) * k_w + kw
                        sv["leaf_util"][lane] = float(cid) + 0.01 * float(kw)
                        if (kw & 1) == 0:
                            sv["latched"][lane] = 1
                        else:
                            sv["active"][lane] = 1
            return int(np.sum(sv["active"][:n_lanes]))

        def step_wave(self, slot_id: int, acts: np.ndarray, **_: Any) -> int:
            del acts
            sv = self._views[slot_id]
            n_l = self._n_lanes[slot_id]
            sv["latched"][:n_l] = 1
            sv["active"][:n_l] = 0
            return 0

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._views[slot_id]

        def encode_open_leaves_priv(self, slot_id: int) -> None:
            del slot_id

    sp_fake = _FakeSp(cap=32)
    adapter = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_fake,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_boot_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.float32),
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=32,
        s2_buckets=(16, 32),
    )
    k_test = 4
    n_roots = 5
    for g_i in range(n_roots):
        aids = np.arange(32, dtype=np.int32) + 100 * (g_i + 1)
        adapter._last_worlds[g_i] = (
            b"sb",
            np.zeros((k_test, 4, 37), dtype=np.uint8),
            np.ones((k_test,), dtype=np.uint8),
            aids,
        )

    # Edge case 1: G == 0
    r_empty = adapter.rollout_shortlist(
        np.zeros((0,), dtype=np.int32), np.zeros((0, 32), dtype=np.bool_), k_test, 2
    )
    assert r_empty["u_leaf"].shape == (0, k_test, 32) and len(sp_fake.seen_cands) == 0

    # Edge case 2: Mixed interleaved m = [2, 3, 2, 3, 2]
    sl_mix = np.zeros((n_roots, 32), dtype=np.bool_)
    picks_expected = [[0, 2], [0, 1, 4], [1, 3], [0, 2, 5], [0, 6]]
    for g_i, pks in enumerate(picks_expected):
        sl_mix[g_i, pks] = True
    r_mix = adapter.rollout_shortlist(np.arange(n_roots, dtype=np.int32), sl_mix, k_test, 2)
    widths = sorted({int(c.shape[1]) for c in sp_fake.seen_cands})
    assert widths == [2, 3], f"Expected separate m=2 and m=3 waves, got widths={widths}"
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands), (
        f"Found dead -1 padding lanes in grouped rollout_shortlist: {sp_fake.seen_cands}"
    )
    u_mix = r_mix["u_leaf"]
    lat_mix = r_mix["leaf_latched"]
    assert u_mix.shape == (n_roots, k_test, 32) and lat_mix.shape == (n_roots, k_test, 32)
    for g_i, pks in enumerate(picks_expected):
        for a_i in range(32):
            if a_i in pks:
                expected_u = np.array(
                    [float(100 * (g_i + 1) + a_i) + 0.01 * kw for kw in range(k_test)],
                    dtype=np.float32,
                )
                assert np.allclose(u_mix[g_i, :, a_i], expected_u, atol=1.0e-5)
                assert bool(np.all(lat_mix[g_i, :, a_i]))
            else:
                assert np.allclose(u_mix[g_i, :, a_i], 0.0)
                assert not bool(np.any(lat_mix[g_i, :, a_i]))

    # Edge case 3 & 4: All-m==2 and All-m==3 batches
    sp_fake.seen_cands.clear()
    sl_all2 = np.zeros((3, 32), dtype=np.bool_)
    sl_all2[:, [0, 1]] = True
    adapter.rollout_shortlist(np.arange(3, dtype=np.int32), sl_all2, k_test, 2)
    assert [int(c.shape[1]) for c in sp_fake.seen_cands] == [2] * len(sp_fake.seen_cands)
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands)

    sp_fake.seen_cands.clear()
    sl_all3 = np.zeros((3, 32), dtype=np.bool_)
    sl_all3[:, [0, 1, 2]] = True
    adapter.rollout_shortlist(np.arange(3, dtype=np.int32), sl_all3, k_test, 2)
    assert [int(c.shape[1]) for c in sp_fake.seen_cands] == [3] * len(sp_fake.seen_cands)
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands)


def test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional() -> None:
    """Verify S3 p1 >= 0.96 cap on Oorasu/Riichi while CertBottom fires unconditionally at 0.99."""
    logits, lc, desc, tok = _base_turn_batch(7)
    for r_i in range(7):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34

    # Row 0: Oorasu, p1 ~ 0.988 >= 0.96 -> False
    logits[0, 0] = 5.5
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 1: Oorasu, p1 ~ 0.870 < 0.96 -> True
    logits[1, 0] = 3.0
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 2: Riichi node, p1 ~ 0.988 >= 0.96 -> False
    logits[2, 0] = 5.5
    desc[2, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[2, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 3: Riichi node, p1 ~ 0.870 < 0.96 -> True
    logits[3, 0] = 3.0
    desc[3, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[3, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 4: Oorasu CertBottom Tsumo at p1 ~ 0.993 >= 0.96 -> True (unconditional!)
    logits[4, 0] = 6.0
    desc[4, 0, DESC_COL_KIND] = KIND_TSUMO
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    # Row 5: Oorasu non-Riichi non-Haitei CertBottom Ron at p1 ~ 0.993 >= 0.96 -> True!
    logits[5, 0] = 6.0
    desc[5, 0, DESC_COL_KIND] = KIND_RON
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    # Row 6: Oorasu twin-merged p1_eff = 0.50 + 0.48 = 0.98 >= 0.96 -> False
    lc[6] = 3
    logits[6, :3] = [math.log(0.50), math.log(0.48), math.log(0.02)]
    desc[6, 0, DESC_COL_KIND], desc[6, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[6, 1, DESC_COL_KIND], desc[6, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc[6, 2, DESC_COL_KIND], desc[6, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 9
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    got_jax = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok), 1.40
        )
    )
    got_np, cb_np, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.40
    )
    expected = np.array([False, True, False, True, True, True, False], dtype=np.bool_)
    assert np.array_equal(got_jax, expected), f"JAX got={got_jax} expected={expected}"
    assert np.array_equal(got_np, expected), f"NumPy got={got_np} expected={expected}"
    assert bool(cb_np[4, 0]) and bool(cb_np[5, 0])
