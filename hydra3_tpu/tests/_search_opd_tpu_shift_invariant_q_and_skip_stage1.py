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
        Any,
        compute_purified_search_target,
        eval_search_tpu,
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
        Any,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
    )


def test_s1_shift_invariant_completed_q_and_skip_stage1() -> None:
    """Verify shift-invariant q_unr=v_s_bar (q_center==0 outside S, +C invariance) & --skip-stage1-privq."""
    k_w = 16
    g_sz = 3
    lc = np.array([5, 6, 4], dtype=np.int32)
    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, :5] = [math.log(0.45), math.log(0.30), math.log(0.15), math.log(0.06), math.log(0.04)]
    lg[1, :6] = [
        math.log(0.50),
        math.log(0.25),
        math.log(0.10),
        math.log(0.07),
        math.log(0.05),
        math.log(0.03),
    ]
    lg[2, :4] = [math.log(0.40), math.log(0.35), math.log(0.15), math.log(0.10)]
    sl = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :2] = True  # Only slots 0 and 1 searched; slots 2..lc-1 unsearched!

    rng = np.random.default_rng(722)
    u_base = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    u_base[:, :, :2] = rng.normal(loc=0.10, scale=0.15, size=(g_sz, k_w, 2)).astype(np.float32)
    u_base[0, :, 1] += 0.12
    q0_zero = np.zeros_like(u_base)
    w = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((g_sz,), dtype=jnp.float32)

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    _, pi_canon = eval_search_tpu._masked_log_softmax_probs_np(lg, valid_m)

    t_base = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0_zero),
        w,
        ones,
        ones,
        shortlist_mask=jnp.asarray(sl),
        u_leaf=jnp.asarray(u_base),
        beta_eq=0.0,
        tau_opd=0.035,
        c_q=0.90,
        mfmc_gamma_max=0.0,
        sparta_ev_mode=True,
        skip_stage1_privq=True,
    )
    np_base = eval_search_tpu._run_stage2_post_np(
        lg,
        lc,
        q0_zero,
        np.asarray(w),
        np.asarray(ones),
        np.asarray(ones),
        shortlist_mask=sl,
        u_leaf=u_base,
        beta_eq=0.0,
        tau_opd=0.035,
        c_q=0.90,
        mfmc_gamma_max=0.0,
        sparta_ev_mode=True,
        skip_stage1_privq=True,
    )
    assert np.allclose(np.asarray(t_base.sigma_star), np_base["sigma_star"], atol=1.0e-6)
    assert float(np.min(np.asarray(t_base.delta_jensen))) >= -1.0e-6

    # Check q_center(a not in S) == 0.0 identically for every legal unsearched slot!
    q_comp = np.asarray(t_base.q_completed)
    q_center = q_comp - np.sum(pi_canon * q_comp, axis=-1, keepdims=True)
    unsearched = valid_m & (~sl)
    assert float(np.max(np.abs(q_center[unsearched]))) < 1.0e-6, (
        f"Unsearched q_center must be 0.0, got max={float(np.max(np.abs(q_center[unsearched]))):.3e}"
    )

    # Exact shift invariance across 1st..4th place (+0.85 and -1.30 shifts)!
    for shift_c in (0.85, -1.30):
        u_shifted = u_base + np.float32(shift_c)
        t_sh = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(q0_zero),
            w,
            ones,
            ones,
            shortlist_mask=jnp.asarray(sl),
            u_leaf=jnp.asarray(u_shifted),
            beta_eq=0.0,
            tau_opd=0.035,
            c_q=0.90,
            mfmc_gamma_max=0.0,
            sparta_ev_mode=True,
            skip_stage1_privq=True,
        )
        np_sh = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            q0_zero,
            np.asarray(w),
            np.asarray(ones),
            np.asarray(ones),
            shortlist_mask=sl,
            u_leaf=u_shifted,
            beta_eq=0.0,
            tau_opd=0.035,
            c_q=0.90,
            mfmc_gamma_max=0.0,
            sparta_ev_mode=True,
            skip_stage1_privq=True,
        )
        assert (
            float(np.max(np.abs(np.asarray(t_sh.sigma_star) - np.asarray(t_base.sigma_star))))
            < 1.0e-6
        )
        assert float(np.max(np.abs(np_sh["sigma_star"] - np_base["sigma_star"]))) < 1.0e-6
        assert (
            float(np.max(np.abs(np.asarray(t_sh.delta_jensen) - np.asarray(t_base.delta_jensen))))
            < 1.0e-5
        )

    # Verify --skip-stage1-privq coordinator bypasses Stage-1 PrivQ (0 calls) and escalates straight to S2.
    s1_calls = [0]
    s2_calls = [0]

    class _SkipS1Pool:
        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            s2_calls[0] += 1
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.25
            return {"u_leaf": u}

    cfg_sk = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=True,
        beta_mag=0.0,
        tau=0.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
    )
    cfg_sk.validate()
    coord_sk = eval_search_tpu.DesignCSearchCoordinator(
        cfg_sk,
        actor_forward_fn=lambda tok_in, *_: {
            "action_logits": np.tile(
                np.array([[0.3, 0.1, -0.5] + [-20.0] * 29], dtype=np.float32), (tok_in.shape[0], 1)
            )
        },
        stage1_privq_fn=lambda *_: s1_calls.__setitem__(0, s1_calls[0] + 1),
        search_pool=_SkipS1Pool(),
    )
    tok_sk = np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    desc_sk = np.zeros((2, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_sk[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc_sk[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    acts_sk = coord_sk.select_actions(
        tok_sk,
        np.zeros((2, MAX_EVENTS), dtype=np.uint32),
        np.zeros((2,), dtype=np.int32),
        desc_sk,
        np.array([3, 3], dtype=np.int32),
    )
    assert s1_calls[0] == 0 and s2_calls[0] == 1
    assert np.array_equal(acts_sk, np.array([1, 1], dtype=np.int32))
    assert coord_sk.telemetry.tier1_resolved_turns == 0 and coord_sk.telemetry.stage2_turns == 2
