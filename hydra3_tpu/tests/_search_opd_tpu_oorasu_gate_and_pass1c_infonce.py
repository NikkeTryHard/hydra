from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        eval_search_tpu,
        jax,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_ROW,
        Any,
        _base_turn_batch,
        eval_search_tpu,
        jax,
        jnp,
        math,
        np,
    )


def test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce() -> None:
    """Verify P1 Oorasu exemption under tactical_contest_gate, P1-1 coordinator HT bypass & P1-5 Pass 1c."""
    from hydra3_tpu.search_opd_tpu import TOK_MATCH_COL_MAX_OPP_MELDS, TOK_MATCH_COL_ROUND_WEST

    # 1. P1: Under tactical_contest_gate, Oorasu (OORASU / South-4 / West) uses not_slam_dunk
    # (< 0.96), while opp_2melds, South-3, and late_wall remain gated by close_margin.
    lg, lc, desc, tok = _base_turn_batch(8)
    for r_i in range(8):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    # Default row logits: [2.5, 0.0, 0.0, 0.0] -> margin=2.5 > 1.15 (NOT close_margin),
    # p_top1 = e^2.5 / (e^2.5 + 3) = 0.802 < 0.96 (passes not_slam_dunk).
    lg[:, 0] = 2.5
    lg[:, 1:4] = 0.0
    # Row 0: explicit Oorasu flag (non-slam-dunk, wide margin) -> True
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 1: South-4 (ROUND_SOUTH + ROUND_IDX3, wide margin) -> True
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    # Row 2: West round (ROUND_WEST, wide margin) -> True
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_WEST] = 1.0
    # Row 3: Oorasu slam-dunk (p1 ~ 0.996 >= 0.96) -> False
    lg[3, 0] = 6.5
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 4: South-3 with wide margin (NOT close_margin) -> False
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    # Row 5: South-3 with close_margin (margin=0.5 < 1.15) -> True
    lg[5, 0], lg[5, 1] = 0.5, 0.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    # Row 6: opp_2melds with wide margin (NOT close_margin) -> False
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50
    # Row 7: late_wall lw=10 with wide margin (NOT close_margin) -> False
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 10.0 / 70.0

    got_cg, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        lg,
        lc,
        desc,
        tok,
        margin_thr=1.15,
        tactical_only=True,
        tactical_contest_gate=True,
    )
    exp_cg = np.array([True, True, True, False, False, True, False, False], dtype=np.bool_)
    assert np.array_equal(got_cg, exp_cg), f"tactical_contest_gate got={got_cg} exp={exp_cg}"

    # 2. P1-1 & P1-5: Coordinator end-to-end HT beta=1.0 bypass across Pass 1a (skip_s1),
    # Pass 1b (Stage-1), and Pass 1c (lw==0), plus Pass 1c non-None encoded forwarding to InfoNCE.
    w_ht_vec = np.array([0.76, 0.08, 0.08, 0.08], dtype=np.float32)
    ll_ht_vec = np.log(w_ht_vec).astype(np.float32)
    ess_ht_exp = float(1.0 / (4.0 * float(np.sum(w_ht_vec * w_ht_vec))))  # 0.4189 < 0.45

    class _HtInfoNceMockPool:
        def __init__(self, *, unique_pps: bool) -> None:
            self.bnet_sample_fn = None
            self.infonce_score_fn = lambda _p, enc, w: jnp.zeros(
                (enc.shape[0], w.shape[1]), dtype=jnp.float32
            )
            self.infonce_unique_pps = unique_pps
            self.seen_calls: list[tuple[int, int, Any]] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **kw: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            enc = kw.get("encoded")
            self.seen_calls.append((gn, k_worlds, None if enc is None else int(enc.shape[0])))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.tile(ll_ht_vec[None, :k_worlds], (gn, 1)),
                "infonce_ess_frac": np.full((gn,), ess_ht_exp, dtype=np.float32),
            }

        def eval_live_wall_le3(
            self, game_indices: np.ndarray, k_worlds: int
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, 0, 1] = 1.0
            return {"is_active": np.ones((gn,), dtype=np.uint8), "action_util": u}

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, 0, 1] = 1.0
            return {"u_leaf": u}

    def _actor_fn(tok_in: np.ndarray, *_: Any) -> dict[str, Any]:
        bsz_loc = int(tok_in.shape[0])
        logits_loc = np.full((bsz_loc, MAX_ACTIONS_BK), -20.0, dtype=np.float32)
        logits_loc[:, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
        return {
            "action_logits": logits_loc,
            "encoded": jnp.ones((bsz_loc, SEQ_LEN, 8), dtype=jnp.float32),
        }

    # (a) Pass 1a (skip_s1=True): unique_pps=True preserves exact beta=1.0 weight 0.76 vs <0.74.
    tok_b = np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_b[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    desc_b = np.zeros((2, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_b[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc_b[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    ev_b = np.zeros((2, MAX_EVENTS), dtype=np.uint32)
    el_b = np.zeros((2,), dtype=np.int32)
    lc_b = np.full((2,), 3, dtype=np.int32)

    sp_ht = _HtInfoNceMockPool(unique_pps=True)
    cfg_ht = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=True,
        infonce_unique_pps=True,
        target_ess_ratio=0.45,
        beta_mag=0.0,
        tau=0.10,
        c_q=1.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
        host_stage2_post=True,
    )
    coord_ht = eval_search_tpu.DesignCSearchCoordinator(
        cfg_ht, actor_forward_fn=_actor_fn, search_pool=sp_ht
    )
    coord_ht.record_debug_meta = True
    acts_ht = coord_ht.select_actions(tok_b, ev_b, el_b, desc_b, lc_b)
    assert np.array_equal(acts_ht, np.array([1, 1], dtype=np.int32))
    assert coord_ht.last_batch_debug is not None
    assert abs(float(coord_ht.last_batch_debug["q_s2_cand"][0]) - 0.76) < 1.0e-4
    assert abs(float(coord_ht.telemetry.to_dict()["bayes_ess_ratio"]) - ess_ht_exp) < 1.0e-4

    sp_not_ht = _HtInfoNceMockPool(unique_pps=False)
    coord_not_ht = eval_search_tpu.DesignCSearchCoordinator(
        eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=True,
            infonce_unique_pps=False,
            target_ess_ratio=0.45,
            beta_mag=0.0,
            tau=0.10,
            c_q=1.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=8,
            guard_mode="sparta_ev",
            host_stage2_post=True,
        ),
        actor_forward_fn=_actor_fn,
        search_pool=sp_not_ht,
    )
    coord_not_ht.record_debug_meta = True
    coord_not_ht.select_actions(tok_b, ev_b, el_b, desc_b, lc_b)
    assert coord_not_ht.last_batch_debug is not None
    assert float(coord_not_ht.last_batch_debug["q_s2_cand"][0]) < 0.745
    assert float(coord_not_ht.telemetry.to_dict()["bayes_ess_ratio"]) >= 0.449

    # (b) Pass 1b (Stage-1) + Pass 1c (lw==0) together: Pass 1c forwards non-None encoded (padded
    # to _INFONCE_G_BUCKETS) to InfoNCE and both Stage-1 & Pass 1c preserve beta=1.0 HT weights.
    tok_mix = tok_b.copy()
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 0.0
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = 1.0
    sp_mix = _HtInfoNceMockPool(unique_pps=True)
    cfg_mix = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=False,
        allow_stage1_override=True,
        rollout_depth=0,
        enable_live_wall_le3_solver=True,
        lw_exact_max=0,
        infonce_unique_pps=True,
        target_ess_ratio=0.45,
        beta_mag=0.0,
        tau=0.10,
        c_q=1.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
        host_stage2_post=True,
    )

    def _s1_privq_fn(_p: Any, tok_w: jax.Array, *_: Any) -> jax.Array:
        q_out = np.zeros((int(tok_w.shape[0]), 4, MAX_ACTIONS_BK), dtype=np.float32)
        q_out[:, 0, 1] = 1.0
        return jnp.asarray(q_out)

    coord_mix = eval_search_tpu.DesignCSearchCoordinator(
        cfg_mix,
        actor_forward_fn=_actor_fn,
        stage1_privq_fn=_s1_privq_fn,
        privq_params={},
        search_pool=sp_mix,
    )
    coord_mix.record_debug_meta = True
    acts_mix = coord_mix.select_actions(tok_mix, ev_b, el_b, desc_b, lc_b)
    assert np.array_equal(acts_mix, np.array([1, 1], dtype=np.int32))
    assert len(sp_mix.seen_calls) == 2
    assert all(
        enc_sz in set(eval_search_tpu._INFONCE_G_BUCKETS) for _, _, enc_sz in sp_mix.seen_calls
    ), f"Expected Pass 1b + Pass 1c to forward bucketed encoded to InfoNCE, got {sp_mix.seen_calls}"
    assert coord_mix.last_batch_debug is not None
    assert abs(float(coord_mix.last_batch_debug["q_s1_cand"][0]) - 0.76) < 1.0e-4
    assert abs(float(coord_mix.last_batch_debug["q_s2_cand"][1]) - 0.76) < 1.0e-4
    assert abs(float(coord_mix.telemetry.to_dict()["bayes_ess_ratio"]) - ess_ht_exp) < 1.0e-4
