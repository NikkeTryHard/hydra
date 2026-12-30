from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        _REPO_ROOT,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_CHI,
        KIND_DISCARD,
        KIND_PASS,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_ROW,
        Any,
        Path,
        _base_turn_batch,
        compute_hard_turn_mask,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        _REPO_ROOT,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_CHI,
        KIND_DISCARD,
        KIND_PASS,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_ROW,
        Any,
        Path,
        _base_turn_batch,
        compute_hard_turn_mask,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
        tempfile,
    )


def test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards() -> None:
    """Verify PathB-P1-1, P1-2, P0-3, C4 vpub_actor, vgrp_only guard, C1 InfoNCE, & S3 OPD shards."""
    from hydra3_tpu.search_opd_tpu import TOK_MATCH_COL_MAX_OPP_MELDS

    # 1. PathB-P1-1: 2+ opp melds, p_call in [0.05, 0.95], late-wall slam-dunk cap & lw==0 exempt.
    lg, lc, desc, tok = _base_turn_batch(6)
    for r_i in range(6):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    # Row 0: 2 opp open melds (col 100 = 0.50 > 0.375) with not_slam_dunk -> True
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50
    # Row 1: 1 opp open meld (col 100 = 0.25 <= 0.375) quiet E1 -> False
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.25
    # Row 2: Contested call with margin 2.0 (p_call ~ 0.119 in [0.05, 0.95]) -> True!
    lc[2] = 2
    desc[2, 0, DESC_COL_KIND], desc[2, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    lg[2, 0], lg[2, 1] = 2.0, 0.0
    # Row 3: Late wall lw=10 with slam-dunk p1 ~ 0.99 >= 0.96 -> False (capped!)
    lg[3, 0] = 6.0
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 10.0 / 70.0
    # Row 4: Exact Haitei lw==0 with slam-dunk p1 ~ 0.99 >= 0.96 -> True (exempt!)
    lg[4, 0] = 6.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 0.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    # Row 5: 2 opp melds with slam-dunk p1 ~ 0.99 >= 0.96 -> False
    lg[5, 0] = 6.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50

    exp_p11 = np.array([True, False, True, False, True, False], dtype=np.bool_)
    got_p11_j = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(desc),
            jnp.asarray(tok),
            1.15,
            tactical_only=True,
        )
    )
    got_p11_n, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        lg, lc, desc, tok, margin_thr=1.15, tactical_only=True
    )
    assert np.array_equal(got_p11_j, exp_p11), f"P1-1 JAX={got_p11_j} exp={exp_p11}"
    assert np.array_equal(got_p11_n, exp_p11), f"P1-1 NumPy={got_p11_n} exp={exp_p11}"

    # 2. PathB-P1-2: sparta_ev_mode ok_kan & hero_top2_south tighter deal-in guard (JAX == NumPy).
    k_w = 8
    w4 = jnp.full((4, k_w), 1.0 / k_w, dtype=jnp.float32)
    o4 = jnp.ones((4,), dtype=jnp.float32)
    lc4 = np.full((4,), 3, dtype=np.int32)
    desc4 = np.zeros((4, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc4[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc4[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    # Row 0: Ankan with pi=0.20 < guard_kan_min_pi=0.30, dq=0.05 -> REJECT!
    desc4[0, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 1: Ankan with pi=0.38 >= 0.30, dq=0.020 < 2*0.015=0.030 -> REJECT!
    desc4[1, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 2: Discard with di_cand - di_pri = 0.015, hero_top2_south=True (> 0.01 threshold) & dq=0.020 < 0.030 -> REJECT!
    # Row 3: Same discard with di_cand - di_pri = 0.015, hero_top2_south=False (<= 0.02 threshold) & dq=0.020 -> ACCEPT!
    lg4 = np.full((4, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg4[0, :3] = [math.log(0.75), math.log(0.20), math.log(0.05)]
    lg4[1, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    lg4[2, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    lg4[3, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    q4 = np.zeros((4, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q4[0, :, 1] = 0.050
    q4[1, :, 1] = 0.020
    q4[2, :, 1] = 0.020
    q4[3, :, 1] = 0.020
    di4 = np.zeros((4, MAX_ACTIONS_BK), dtype=np.float32)
    di4[2, 0], di4[2, 1] = 0.020, 0.035
    di4[3, 0], di4[3, 1] = 0.020, 0.035
    top2_4 = np.array([False, False, True, False], dtype=np.bool_)

    t_p12 = compute_purified_search_target(
        jnp.asarray(lg4),
        jnp.asarray(lc4),
        jnp.asarray(q4),
        w4,
        o4,
        o4,
        desc_bk=jnp.asarray(desc4),
        dealin_probs_bk=jnp.asarray(di4),
        hero_top2_south=jnp.asarray(top2_4),
        tau_opd=0.02,
        beta_eq=0.0,
        c_q=1.0,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
    )
    n_p12 = eval_search_tpu._run_stage2_post_np(
        lg4,
        lc4,
        q4,
        np.asarray(w4),
        np.asarray(o4),
        np.asarray(o4),
        desc_bk=desc4,
        dealin_probs_bk=di4,
        hero_top2_south=top2_4,
        tau_opd=0.02,
        beta_eq=0.0,
        c_q=1.0,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
    )
    assert np.array_equal(np.asarray(t_p12.best_idx), np.array([0, 0, 0, 1], dtype=np.int32))
    assert np.array_equal(np.asarray(t_p12.best_idx), n_p12["best_action"])
    assert np.allclose(np.asarray(t_p12.sigma_star), n_p12["sigma_star"], atol=1.0e-6)

    # 3. PathB-P0-3: _resolve_s2_buckets includes (64, 128, ...), _plan_s2_subwaves keeps 1920 as 1 wave,
    #    shortlist_slot3_min_pi decoupled from guard_min_pi.
    bks = eval_search_tpu._resolve_s2_buckets(2048)
    assert bks[:2] == (64, 128) and bks[-1] == 2048
    plan_1920 = eval_search_tpu._plan_s2_subwaves(10, 192, 2048, bks)
    assert len(plan_1920) == 1 and plan_1920[0][1] == 2048 and int(plan_1920[0][0].size) == 10

    cfg_sl3 = eval_search_tpu.SearchEvalConfig(
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        guard_min_pi=0.03,
        shortlist_slot3_min_pi=0.10,
        shortlist_m=3,
        dynamic_shortlist_m=True,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        beta_mag=0.0,
    )
    coord_sl3 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_sl3, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    lg_sl3 = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_sl3[0, :4] = [math.log(0.70), math.log(0.20), math.log(0.06), math.log(0.04)]
    sl3_m = coord_sl3._build_shortlist_mask(
        lg_sl3,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32),
        np.array([4], dtype=np.int32),
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_),
    )
    assert int(np.sum(sl3_m[0])) == 2, (
        "pi=0.06 < shortlist_slot3_min_pi=0.10 must stay m=2 despite guard_min_pi=0.03"
    )

    # 4. PathB-P0-1 + Path C4: vgrp_only raises RuntimeError without vgrp_oracle; vpub_actor aligns
    #    via skip_hero_turn=True and indexes exact rel_seat = (root_seat - actor_seat) & 3.
    class _VpubMockSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self.skip_hero_calls = 0
            self.vgrp_calls = 0
            self._v = [
                {
                    "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                    "events_u32": np.zeros((64, 72), dtype=np.uint32),
                    "event_lens": np.zeros((64,), dtype=np.int32),
                    "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                    "legal_counts": np.ones((64,), dtype=np.int32),
                    "root_seat": np.array([2, 2, 2, 2] + [0] * 60, dtype=np.int32),
                    "actor_seat": np.array([1, 2, 0, 3] + [0] * 60, dtype=np.int32),
                    "active": np.array([1, 1, 1, 1] + [0] * 60, dtype=np.uint8),
                    "latched": np.zeros((64,), dtype=np.uint8),
                    "leaf_util": np.zeros((64,), dtype=np.float32),
                }
            ] * 2

        def load_stage2_wave(self, slot_id: int, *_: Any, **__: Any) -> int:
            sv = self._v[slot_id]
            sv["active"][:4] = 1
            sv["actor_seat"][:4] = [1, 2, 0, 3]
            return 4

        def step_wave(
            self, slot_id: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            del acts
            sv = self._v[slot_id]
            if skip_hero_turn:
                self.skip_hero_calls += 1
                # Advance opponent lanes 0 & 2 to Hero seat 2; leave lane 3 on seat 3 (residual <0.5% test!).
                sv["actor_seat"][0] = 2
                sv["actor_seat"][2] = 2
            return int(np.sum(sv["active"][:4]))

        def eval_open_leaves_vgrp(self, slot_id: int, **_: Any) -> None:
            self.vgrp_calls += 1
            self._v[slot_id]["leaf_util"][:4] = 0.123

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._v[slot_id]

    sp_vp = _VpubMockSp()
    ad_vgrp_none = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_vp,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        actor_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        vgrp_oracle=None,
        open_leaf_mode="vgrp_only",
    )
    ad_vgrp_none._last_worlds[0] = (
        b"sb",
        np.zeros((2, 4, 37), dtype=np.uint8),
        np.ones((2,), dtype=np.uint8),
        np.arange(32, dtype=np.int32),
    )
    sl_1 = np.zeros((1, 32), dtype=np.bool_)
    sl_1[0, :2] = True
    try:
        ad_vgrp_none.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
        raise AssertionError("vgrp_only with vgrp_oracle=None must raise RuntimeError")
    except RuntimeError:
        pass
    ad_vgrp_none.vgrp_oracle = object()
    r_vgrp = ad_vgrp_none.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
    assert sp_vp.vgrp_calls == 1 and np.allclose(r_vgrp["u_leaf"][0, :, :2], 0.123, atol=1.0e-5)

    # Path C4 vpub_actor: u_4seats returns [0.1, 0.2, 0.3, 0.4]; lanes 0,1,2 have rel_seat=0 -> 0.1,
    # lane 3 has root_seat=2, actor_seat=3 -> rel_seat=(2-3)&3 = 3 -> 0.4!
    ad_vpub = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_vp,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_vpub_fn=lambda _p, tok, *_: jnp.broadcast_to(
            jnp.array([[0.1, 0.2, 0.3, 0.4]], dtype=jnp.float32), (tok.shape[0], 4)
        ),
        actor_params={},
        vpub_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="vpub_actor",
    )
    ad_vpub._last_worlds[0] = ad_vgrp_none._last_worlds[0]
    r_vp = ad_vpub.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
    assert sp_vp.skip_hero_calls >= 1
    assert np.allclose(r_vp["u_leaf"][0, :, 0], [0.1, 0.1], atol=1.0e-5)
    assert np.allclose(r_vp["u_leaf"][0, :, 1], [0.1, 0.4], atol=1.0e-5)

    # 5. Path C1 InfoNCE systematic resampling + OPD-P1-8 21m vgrp auto-detect.
    w_prop = np.arange(2 * 16 * 4 * 37, dtype=np.uint8).reshape(2, 16, 4, 37)
    wv_prop = np.ones((2, 16), dtype=np.uint8)
    wv_prop[0, 0] = 0  # invalid world with huge score must NEVER be selected!
    sc_prop = np.zeros((2, 16), dtype=np.float32)
    sc_prop[0, 0] = 999.0
    sc_prop[0, 7] = 20.0
    w_res, wv_res, ll_res, ess_ic = eval_search_tpu._infonce_systematic_resample_np(
        w_prop, wv_prop, sc_prop, k_out=4, temp=1.0, seed=42
    )
    assert w_res.shape == (2, 4, 4, 37) and np.all(wv_res == 1) and np.all(ll_res == 0.0)
    assert np.array_equal(w_res[0, 0], w_prop[0, 7])
    assert 0.0 < float(ess_ic[0]) < 0.25 and abs(float(ess_ic[1]) - 1.0) < 1.0e-5
    vgrp_21m = eval_search_tpu._resolve_vgrp_ckpt_path("", "21m")
    if (_REPO_ROOT / "v7" / "v7.2" / "assets" / "vgrp_h3grp2_v2_21m_s1.bin").is_file():
        assert vgrp_21m.endswith("vgrp_h3grp2_v2_21m_s1.bin")

    # 6. S3 OpdShardWriter atomic .npz shard creation + exact 12-key schema & shapes.
    with tempfile.TemporaryDirectory() as td:
        writer = eval_search_tpu.OpdShardWriter(td, shard_size=3)
        for batch_i in range(2):
            n_b = 2
            writer.append(
                tok_pub_128=np.full((n_b, SEQ_LEN, PUBLIC_WIRE_WIDTH), float(batch_i), np.float32),
                events_u32=np.zeros((n_b, MAX_EVENTS), dtype=np.uint32),
                event_lens=np.full((n_b,), 5, dtype=np.int32),
                desc_bk=np.zeros((n_b, MAX_ACTIONS_BK, 16), dtype=np.int8),
                legal_counts=np.full((n_b,), 4, dtype=np.int32),
                sigma_star=np.full((n_b, MAX_ACTIONS_BK), 0.25, dtype=np.float32),
                q_completed=np.zeros((n_b, MAX_ACTIONS_BK), dtype=np.float32),
                old_logits=np.zeros((n_b, MAX_ACTIONS_BK), dtype=np.float32),
                override_mask=np.array([True, False], dtype=np.bool_),
                dq_gain=np.array([0.05, 0.0], dtype=np.float32),
                gamma_purif=np.ones((n_b,), dtype=np.float32),
                delta_jensen=np.zeros((n_b,), dtype=np.float32),
            )
        writer.flush()
        assert writer.shards_written == 2 and writer.total_written == 4
        s0_path = Path(td) / "shard_0000.npz"
        s1_path = Path(td) / "shard_0001.npz"
        assert s0_path.is_file() and s1_path.is_file()
        with np.load(s0_path) as d0, np.load(s1_path) as d1:
            assert set(d0.files) == set(eval_search_tpu.OpdShardWriter.SHARD_KEYS)
            assert d0["tok_pub_u16"].shape == (3, SEQ_LEN, PUBLIC_WIRE_WIDTH)
            assert d0["tok_pub_u16"].dtype == np.uint16
            assert d0["events_u32"].shape == (3, MAX_EVENTS)
            assert d0["event_lens"].shape == (3,)
            assert d0["desc_bk"].shape == (3, MAX_ACTIONS_BK, 16)
            assert d0["legal_counts"].shape == (3,)
            assert d0["sigma_star"].shape == (3, MAX_ACTIONS_BK)
            assert d0["q_completed"].shape == (3, MAX_ACTIONS_BK)
            assert d0["old_logits"].shape == (3, MAX_ACTIONS_BK)
            assert d0["override_mask"].shape == (3,) and d0["override_mask"].dtype == np.bool_
            assert d0["dq_gain"].shape == (3,) and d0["gamma_purif"].shape == (3,)
            assert d0["delta_jensen"].shape == (3,)
            assert d1["tok_pub_u16"].shape == (1, SEQ_LEN, PUBLIC_WIRE_WIDTH)

    # 7. CLI parsing for all new S1 Track 2 flags.
    parsed_s1 = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--open-leaf-mode",
            "vpub_actor",
            "--vpub-ckpt",
            "__vpub__",
            "--skip-stage1-privq",
            "--rollout-style-mode",
            "root",
            "--shortlist-slot3-min-pi",
            "0.09",
            "--infonce-rescorer-ckpt",
            "__ic__",
            "--k-prop",
            "192",
            "--infonce-temp",
            "0.85",
            "--dump-opd-shards-out",
            "/tmp/opd_shards_test",
            "--opd-shard-size",
            "4096",
            "--beta-mag",
            "0.0",
        ]
    )
    scfg_s1 = eval_search_tpu.SearchEvalConfig.from_namespace(parsed_s1)
    scfg_s1.validate()
    assert scfg_s1.open_leaf_mode == "vpub_actor" and scfg_s1.vpub_ckpt == "__vpub__"
    assert scfg_s1.skip_stage1_privq is True and scfg_s1.rollout_style_mode == "root"
    assert abs(scfg_s1.shortlist_slot3_min_pi - 0.09) < 1.0e-7
    assert scfg_s1.infonce_rescorer_ckpt == "__ic__" and scfg_s1.k_prop == 192
    assert abs(scfg_s1.infonce_temp - 0.85) < 1.0e-7
    assert scfg_s1.dump_opd_shards_out == "/tmp/opd_shards_test" and scfg_s1.opd_shard_size == 4096
