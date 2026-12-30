from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_CHI,
        KIND_DISCARD,
        KIND_PASS,
        KIND_RIICHI_DISCARD,
        KIND_TSUMO,
        MAX_ACTIONS_BK,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_COL_SOUTH_PLUS,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        compute_hard_turn_mask,
        compute_purified_search_target,
        eval_search_tpu,
        jax,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_CHI,
        KIND_DISCARD,
        KIND_PASS,
        KIND_RIICHI_DISCARD,
        KIND_TSUMO,
        MAX_ACTIONS_BK,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_COL_SOUTH_PLUS,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        compute_hard_turn_mask,
        compute_purified_search_target,
        eval_search_tpu,
        jax,
        jnp,
        math,
        np,
    )


def test_w6c_tactical_only_and_h6_active_compaction_parity() -> None:
    """Verify --tactical-only regime filter, H6 active compaction (2048->512) & boot skip, CLI."""
    # 1. --tactical-only: 14-row matrix across quiet E1-E3/S2 vs all 6 high-leverage regimes.
    logits, lc, desc, tok = _base_turn_batch(14)
    for r_i in range(14):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0  # normal mid-hand lw=40

    # Row 0: Quiet East-1 close-margin discard -> False
    tok[0, TOK_MATCH_ROW, 0], tok[0, TOK_MATCH_ROW, 3] = 1.0, 1.0
    logits[0, 0], logits[0, 1] = 1.2, 1.0
    # Row 1: Quiet East-3 close-margin discard -> False
    tok[1, TOK_MATCH_ROW, 0], tok[1, TOK_MATCH_ROW, 5] = 1.0, 1.0
    logits[1, 0], logits[1, 1] = 1.1, 1.0
    # Row 2: Quiet South-2 close-margin discard -> False
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[2, TOK_MATCH_ROW, 4], tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0, 1.0
    logits[2, 0], logits[2, 1] = 1.1, 1.0
    # Row 3: Opp-Riichi (p1 ~ 0.87 < 0.96) -> True
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    # Row 4: Riichi/Dama node (p1 ~ 0.87 < 0.96) -> True
    desc[4, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[4, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 5: Contested Call (has_call & margin 0.6 < 1.15) -> True
    lc[5] = 2
    desc[5, 0, DESC_COL_KIND], desc[5, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[5, 0], logits[5, 1] = 0.6, 0.0
    # Row 6: Uncontested Call (has_call & p_call ~ 0.01 < 0.05) -> False
    lc[6] = 2
    desc[6, 0, DESC_COL_KIND], desc[6, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[6, 0], logits[6, 1] = 4.6, 0.0
    # Row 7: South-3 (round_wind=1, round_idx&3=2, p1 < 0.96) -> True
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 8: South-4 Oorasu (p1 < 0.96) -> True
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 9: South-4 slam-dunk (p1 ~ 0.988 >= 0.96) -> False
    logits[9, 0] = 5.5
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 10: East-1 late live wall (lw == 12 <= 12) -> True
    tok[10, TOK_MATCH_ROW, 0], tok[10, TOK_MATCH_ROW, 3] = 1.0, 1.0
    tok[10, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 12.0 / 70.0
    # Row 11: East-1 lw == 13 (> 12, quiet wide margin) -> False
    tok[11, TOK_MATCH_ROW, 0], tok[11, TOK_MATCH_ROW, 3] = 1.0, 1.0
    tok[11, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 13.0 / 70.0
    # Row 12: CertBottom Tsumo at p1 ~ 0.993 >= 0.96 -> True (unconditional!)
    logits[12, 0] = 6.0
    desc[12, 0, DESC_COL_KIND] = KIND_TSUMO
    tok[12, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[12, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    # Row 13: Forced single action lc==1 in South-4 -> False
    lc[13] = 1
    tok[13, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    expected_tact = np.array(
        [
            False,
            False,
            False,
            True,
            True,
            True,
            False,
            True,
            True,
            False,
            True,
            False,
            True,
            False,
        ],
        dtype=np.bool_,
    )
    got_jax = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits),
            jnp.asarray(lc),
            jnp.asarray(desc),
            jnp.asarray(tok),
            1.15,
            tactical_only=True,
        )
    )
    got_np, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.15, tactical_only=True
    )
    assert np.array_equal(got_jax, expected_tact), f"JAX tactical_only={got_jax}"
    assert np.array_equal(got_np, expected_tact), f"NumPy tactical_only={got_np}"

    # 2. H6 Active-Lane Compaction (2048 -> 512) + n_open == 0 boot skip + deep-root isolation.
    class _CompactionSp:
        def __init__(self, cap: int = 2048, *, latch_all_at_ply: int = 99) -> None:
            self.batch_size = cap
            self.latch_all_at_ply = latch_all_at_ply
            self._views = [self._alloc(cap), self._alloc(cap)]
            self._n_lanes = [0, 0]
            self._ply = [0, 0]
            self._lane_cid = [np.zeros((cap,), dtype=np.int32), np.zeros((cap,), dtype=np.int32)]
            self.active_buckets_seen: list[int] = []
            self.seen_wave_shapes: list[tuple[int, int]] = []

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
            active_bucket: int = 0,
            **_: Any,
        ) -> int:
            del sb_list
            self.active_buckets_seen.append(int(active_bucket))
            gs, m_loc = int(cands.shape[0]), int(cands.shape[1])
            k_w = int(w_sub.shape[1])
            self.seen_wave_shapes.append((gs, m_loc))
            n_lanes = gs * m_loc * k_w
            self._n_lanes[slot_id] = n_lanes
            self._ply[slot_id] = 0
            sv = self._views[slot_id]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["leaf_util"][:] = 0.0
            for li in range(gs):
                for si in range(m_loc):
                    cid = int(cands[li, si])
                    for kw in range(k_w):
                        lane = (li * m_loc + si) * k_w + kw
                        self._lane_cid[slot_id][lane] = cid
                        sv["tok_pub_u16"][lane, 0, 0] = np.uint16((cid + kw) & 0xFFFF)
                        sv["priv_extra_u16"][lane, 0, 0] = np.uint16((cid + 3 * kw) & 0xFFFF)
                        sv["legal_counts"][lane] = 4
                        sv["active"][lane] = 1
            return n_lanes

        def step_wave(self, slot_id: int, acts: np.ndarray, **_: Any) -> int:
            sv = self._views[slot_id]
            n_l = self._n_lanes[slot_id]
            self._ply[slot_id] += 1
            p = self._ply[slot_id]
            act_m = sv["active"][:n_l] > 0
            sv["leaf_util"][:n_l] += np.where(
                act_m, 0.01 * acts[:n_l].astype(np.float32) + 0.001 * float(p), 0.0
            )
            # After ply 3 (so entering ply >= 3), latch all lanes except 400 scattered lanes!
            if p >= self.latch_all_at_ply:
                sv["latched"][:n_l] = 1
                sv["active"][:n_l] = 0
            elif p == 3:
                keep = (np.arange(n_l, dtype=np.int32) % 5) == 0  # 410 / 2048 -> bucket 512!
                latch_now = act_m & (~keep)
                sv["latched"][:n_l] = np.where(latch_now, 1, sv["latched"][:n_l])
                sv["active"][:n_l] = np.where(latch_now, 0, sv["active"][:n_l])
            return int(np.sum(sv["active"][:n_l]))

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._views[slot_id]

        def encode_open_leaves_priv(self, slot_id: int) -> None:
            del slot_id

    def _run_compaction_case(
        compact_flag: bool, depth: int, latch_all: int
    ) -> tuple[dict[str, np.ndarray], list[int], list[int], list[int]]:
        sp = _CompactionSp(cap=2048, latch_all_at_ply=latch_all)
        actor_bs: list[int] = []
        boot_bs: list[int] = []

        def _det_actor(_p: Any, tok: jax.Array, *_: Any) -> jax.Array:
            actor_bs.append(int(tok.shape[0]))
            return (tok[:, 0, 0].astype(jnp.int32) % 4).astype(jnp.int32)

        def _det_boot(_p: Any, tok: jax.Array, priv: jax.Array, *_: Any) -> jax.Array:
            boot_bs.append(int(tok.shape[0]))
            return (
                tok[:, 0, 0].astype(jnp.float32) * 1.0e-3
                + priv[:, 0, 0].astype(jnp.float32) * 5.0e-4
            )

        ad = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp,
            stage2_actor_fn=_det_actor,
            stage2_boot_fn=_det_boot,
            actor_params={},
            privq_boot_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=2048,
            s2_buckets=(256, 512, 768, 1024, 1536, 2048),
            compact_active_lanes=compact_flag,
        )
        g_n, k_n = 32, 32
        sl_2 = np.zeros((g_n, 32), dtype=np.bool_)
        sl_2[:, [0, 3]] = True
        for gi in range(g_n):
            ad._last_worlds[gi] = (
                b"sb",
                np.zeros((k_n, 4, 37), dtype=np.uint8),
                np.ones((k_n,), dtype=np.uint8),
                np.arange(32, dtype=np.int32) + 50 * (gi + 1),
            )
        out = ad.rollout_shortlist(np.arange(g_n, dtype=np.int32), sl_2, k_n, depth)
        return out, actor_bs, boot_bs, sp.active_buckets_seen

    out_cmp, act_cmp, boot_cmp, ab_seen = _run_compaction_case(True, depth=5, latch_all=99)
    out_raw, act_raw, boot_raw, _ = _run_compaction_case(False, depth=5, latch_all=99)
    assert ab_seen == [2048], (
        f"Expected single 2048 wave without pointless 2x1024 split, got {ab_seen}"
    )
    assert act_raw == [2048] * 5 and boot_raw == [2048]
    assert act_cmp == [2048, 2048, 2048, 512, 512], f"Expected 2048->512 compaction, got {act_cmp}"
    assert boot_cmp == [512], f"Expected compacted boot at [512], got {boot_cmp}"
    assert np.array_equal(out_cmp["u_leaf"], out_raw["u_leaf"]), (
        "H6 active-lane compaction must produce bit-exact identical u_leaf"
    )
    assert np.array_equal(out_cmp["leaf_latched"], out_raw["leaf_latched"])

    # 100% latched at depth 5 (latch_all_at_ply=5): S2_PrivQ_Boot skipped completely (0 calls!).
    out_lat, _, boot_lat, _ = _run_compaction_case(True, depth=5, latch_all=5)
    assert boot_lat == [], f"100%-latched wave must skip S2_PrivQ_Boot completely, got {boot_lat}"
    assert bool(np.all(out_lat["leaf_latched"][:, :, 0]))

    # Deep-root isolation: 1 deep root (oo_depth=6) + 3 normal roots (rollout_depth=4) split cleanly.
    sp_iso = _CompactionSp(cap=512, latch_all_at_ply=99)
    ad_iso = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_iso,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_boot_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.float32),
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=512,
        s2_buckets=(256, 512),
    )
    for gi in range(4):
        ad_iso._last_worlds[gi] = (
            b"sb",
            np.zeros((4, 4, 37), dtype=np.uint8),
            np.ones((4,), dtype=np.uint8),
            np.arange(32, dtype=np.int32),
        )
    sl_iso = np.zeros((4, 32), dtype=np.bool_)
    sl_iso[:, [0, 1]] = True
    ad_iso.rollout_shortlist(
        np.arange(4, dtype=np.int32),
        sl_iso,
        4,
        4,
        oorasu_rollout_depth=6,
        deep_root_mask=np.array([False, True, False, False], dtype=np.bool_),
    )
    assert sorted(sp_iso.seen_wave_shapes) == [(1, 2), (3, 2)], (
        f"Deep root must be isolated from normal roots, got waves={sp_iso.seen_wave_shapes}"
    )

    # 3. Verify all Wave-6 CLI flags parse cleanly.
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--privq-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--guard-mode",
            "sparta_ev",
            "--sparta-dq-min",
            "0.018",
            "--sparta-dq-min-tactical",
            "0.011",
            "--tactical-only",
            "--open-leaf-mode",
            "vgrp_only",
            "--oracle-belief",
            "--rao-blackwell-ply0-dealin",
            "--no-compact-active-lanes",
            "--no-host-stage2-post",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    scfg.validate()
    assert scfg.guard_mode == "sparta_ev"
    assert abs(scfg.sparta_dq_min - 0.018) < 1.0e-7
    assert abs(scfg.sparta_dq_min_tactical - 0.011) < 1.0e-7
    assert scfg.tactical_only is True
    assert scfg.open_leaf_mode == "vgrp_only"
    assert scfg.oracle_belief is True
    assert scfg.rao_blackwell_ply0_dealin is True
    assert scfg.compact_active_lanes is False
    assert scfg.host_stage2_post is False


def test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp() -> None:
    """Verify OPD-P0-1: guard-rejected overrides revert sigma_star==pi & w_surp==0 (JAX & NumPy)."""
    k_w = 16
    w = jnp.full((3, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((3,), dtype=jnp.float32)
    lc = np.array([3, 3, 3], dtype=np.int32)
    desc = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((3, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    # Row 0: low-prior candidate pi=0.03 < guard_min_pi=0.08 -> guard REJECTS in both modes!
    lg[0, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 1: strong clean override pi=0.35 -> guard ACCEPTS in both modes!
    lg[1, :3] = [math.log(0.55), math.log(0.35), math.log(0.10)]
    # Row 2: no override (Q == 0) -> prior_best kept, not guard-rejected.
    lg[2, :3] = [math.log(0.60), math.log(0.30), math.log(0.10)]

    q0 = np.zeros((3, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 1] = 0.50
    q0[1, :, 1] = 0.45

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    _, pi_ref = eval_search_tpu._masked_log_softmax_probs_np(lg, valid_m)

    for sparta_mode in (False, True):
        tgt = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(q0),
            w,
            ones,
            ones,
            eq_logits=jnp.asarray(lg),
            desc_bk=jnp.asarray(desc),
            tau_opd=0.035,
            beta_eq=0.0,
            c_q=0.90,
            welch_z0=0.85,
            sigma_epi=0.006,
            enable_safety_guard=True,
            guard_z_min=1.50,
            guard_min_pi=0.08,
            sparta_ev_mode=sparta_mode,
            sparta_dq_min=0.015,
        )
        np_out = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            q0,
            np.asarray(w),
            np.asarray(ones),
            np.asarray(ones),
            eq_logits=lg,
            desc_bk=desc,
            tau_opd=0.035,
            beta_eq=0.0,
            c_q=0.90,
            welch_z0=0.85,
            sigma_epi=0.006,
            enable_safety_guard=True,
            guard_z_min=1.50,
            guard_min_pi=0.08,
            sparta_ev_mode=sparta_mode,
            sparta_dq_min=0.015,
        )
        # Row 0 rejected: sigma_star == pi_act_ok, w_surp == 0.0, guard_rejected == True, override == False.
        assert bool(tgt.guard_rejected[0]) and not bool(tgt.override_mask[0])
        assert int(tgt.best_idx[0]) == 0
        assert np.allclose(np.asarray(tgt.sigma_star[0]), pi_ref[0], atol=1.0e-6)
        assert float(tgt.w_surp[0]) == 0.0 and abs(float(tgt.dq_gain[0])) < 1.0e-6
        # Row 1 accepted: override_mask == True, guard_rejected == False, w_surp > 0, dq_gain ~ 0.45.
        assert bool(tgt.override_mask[1]) and not bool(tgt.guard_rejected[1])
        assert int(tgt.best_idx[1]) == 1 and float(tgt.w_surp[1]) > 0.25
        assert abs(float(tgt.dq_gain[1]) - 0.45) < 1.0e-5
        # Row 2 non-override: guard_rejected == False, override_mask == False.
        assert not bool(tgt.guard_rejected[2]) and not bool(tgt.override_mask[2])
        # Exact JAX <-> NumPy parity.
        assert np.array_equal(np.asarray(tgt.guard_rejected), np_out["guard_rejected"])
        assert np.array_equal(np.asarray(tgt.override_mask), np_out["override_mask"])
        assert np.allclose(np.asarray(tgt.sigma_star), np_out["sigma_star"], atol=1.0e-6)
        assert np.allclose(np.asarray(tgt.w_surp), np_out["w_surp"], atol=1.0e-6)
        assert np.allclose(np.asarray(tgt.dq_gain), np_out["dq_gain"], atol=1.0e-6)
