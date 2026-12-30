from __future__ import annotations

from ._h3_qb4_common import (
    SEQ_LEN,
    _bf16,
    edit_scorer_all_k_qboost4_vmem,
    edit_scorer_all_k_vmem,
    edit_scorer_forward,
    jnp,
    lax,
    np,
    payoff_vector,
    reprice_q4_rel_from_rank4,
    time,
)
from ._qboost4_model_zero_init_and_helpers import (
    _make_privq_cfg,
    _make_rich_candidates,
    _make_scorer_params_nonzero,
    _max_abs,
    _pack_enc_3g_sb,
)


def test_nonzero_xla_vs_pallas_parity() -> None:
    """Non-zero weights parity: XLA vs Pallas 24-ch (encoded & enc_sb) across v6/v7.3 and tiny/14m/21m."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260402)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # Cover tiny (W=128), 14m (W=384), and 21m (W=512) across both wire_version=6 and wire_version=7
    cases = [
        ("tiny_v6", 128, 6, 12, True),
        ("tiny_v7", 128, 7, 12, True),
        ("14m_v6", 384, 6, 6, False),
        ("14m_v7", 384, 7, 6, True),
        ("21m_v6", 512, 6, 6, True),
        ("21m_v7", 512, 7, 6, False),
    ]

    for name, width, wver, B, emit_reg in cases:
        lcs_np = rng.integers(1, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        lcs_np[1] = 1
        lcs_np[2] = 32
        desc_bk, lcs, cf_bk, desc_i8, gid, offs = _make_rich_candidates(rng, B, lcs_np)
        cf_in = cf_bk if wver >= 7 else None
        # Exercise uint16 bitcast path on v7.3 cases with even width // 128
        cf_in_vmem = (
            lax.bitcast_convert_type(cf_bk, jnp.uint16)
            if (wver >= 7 and (width // 128) % 2 == 0)
            else cf_in
        )

        cfg_on = _make_privq_cfg(width, wire_version=wver, enable_qboost_4seat=True)
        cfg_off = _make_privq_cfg(width, wire_version=wver, enable_qboost_4seat=False)
        p_on = _make_scorer_params_nonzero(
            width, wire_version=wver, enable_qboost_4seat=True, seed=100 + width + wver
        )
        p_off = {
            k: v
            for k, v in p_on.items()
            if k not in ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
        }

        enc_bf16 = _bf16(jnp.asarray(rng.normal(0.0, 0.45, (B, SEQ_LEN, width)).astype(np.float32)))
        enc_sb_bf16 = _pack_enc_3g_sb(enc_bf16, align_sb=2)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        illegal_bk = slot_k >= lcs[:, None]

        # 1. XLA reference (enable_qboost_4seat=True vs False)
        xla_l_on, xla_q4_on, xla_reg_on, xla_opp_on = edit_scorer_forward(
            p_on,
            cfg_on,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_in,
            legal_counts=lcs,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_opp_rank4=True,
        )
        xla_l_off, xla_q4_off, xla_reg_off = edit_scorer_forward(
            p_off,
            cfg_off,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_in,
            legal_counts=lcs,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
        )
        assert xla_q4_on is not None and xla_q4_off is not None and xla_opp_on is not None
        assert xla_opp_on.shape == (B, 32, 3, 4) and xla_opp_on.dtype == jnp.float32
        assert _max_abs(xla_l_on, xla_l_off) == 0.0, f"{name}: XLA action_logits drifted"
        assert _max_abs(xla_q4_on, xla_q4_off) == 0.0, f"{name}: XLA q_rank4_logits drifted"
        if emit_reg:
            assert xla_reg_on is not None and xla_reg_off is not None
            assert _max_abs(xla_reg_on, xla_reg_off) == 0.0
        # Exact illegal-slot masking in XLA
        assert float(jnp.max(jnp.abs(jnp.where(illegal_bk, xla_l_on, 0.0)))) == 0.0
        assert float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None], xla_q4_on, 0.0)))) == 0.0
        assert (
            float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None, None], xla_opp_on, 0.0)))) == 0.0
        )

        # 2. Pallas VMEM 24-ch (both 7-game `encoded` and zero-copy 6-game `enc_sb`)
        for path_name, use_sb in (("7g_encoded", False), ("6g_enc_sb", True)):
            if use_sb:
                sb_override = 1 if (width == 128 and wver == 7) else None
                pv_l_on, pv_q4_on, pv_reg_on, pv_opp_on = edit_scorer_all_k_vmem(
                    p_on,
                    cfg_on,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    return_q_opp_rank4=True,
                    interpret=True,
                    sb_per_tile=sb_override,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                pv_l_off, pv_q4_off, pv_reg_off = edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    sb_per_tile=sb_override,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
            else:
                pv_l_on, pv_q4_on, pv_reg_on, pv_opp_on = edit_scorer_all_k_qboost4_vmem(
                    p_on,
                    cfg_on,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                pv_l_off, pv_q4_off, pv_reg_off = edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )

            assert pv_q4_on is not None and pv_q4_off is not None and pv_opp_on is not None
            assert pv_opp_on.shape == (B, 32, 3, 4) and pv_opp_on.dtype == jnp.float32

            # Non-trivial signal check (ensure random weights actually produced active opp logits)
            assert float(jnp.max(jnp.abs(pv_opp_on))) > 1.0e-2

            # XLA vs Pallas BF16 parity (scale-aware BF16 ULP bound across tiny/14m/21m widths)
            err_l = _max_abs(xla_l_on, pv_l_on)
            err_q4 = _max_abs(xla_q4_on, pv_q4_on)
            err_opp = _max_abs(xla_opp_on, pv_opp_on)
            tol_l = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_l_on)))
            tol_q4 = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_q4_on)))
            tol_opp = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_opp_on)))
            assert err_l < tol_l, (
                f"{name}/{path_name} action_logits max_abs={err_l:.5f} (tol={tol_l:.5f})"
            )
            assert err_q4 < tol_q4, (
                f"{name}/{path_name} q_rank4_logits max_abs={err_q4:.5f} (tol={tol_q4:.5f})"
            )
            assert err_opp < tol_opp, (
                f"{name}/{path_name} q_opp_rank4_logits max_abs={err_opp:.5f} (tol={tol_opp:.5f})"
            )
            if emit_reg:
                assert xla_reg_on is not None and pv_reg_on is not None and pv_reg_off is not None
                err_reg = _max_abs(xla_reg_on, pv_reg_on)
                tol_reg = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_reg_on)))
                assert err_reg < tol_reg, (
                    f"{name}/{path_name} regret max_abs={err_reg:.5f} (tol={tol_reg:.5f})"
                )
                assert _max_abs(pv_reg_on, pv_reg_off) < 1.0e-5

            # Exact illegal-slot masking in Pallas
            assert float(jnp.max(jnp.abs(jnp.where(illegal_bk, pv_l_on, 0.0)))) == 0.0
            assert float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None], pv_q4_on, 0.0)))) == 0.0
            assert (
                float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None, None], pv_opp_on, 0.0))))
                == 0.0
            )

            # 24-ch vs 8-ch invariance on action_logits and q_rank4_logits
            assert _max_abs(pv_l_on, pv_l_off) < 1.0e-5, (
                f"{name}/{path_name}: 24-ch vs 8-ch action_logits mismatch"
            )
            assert _max_abs(pv_q4_on, pv_q4_off) < 1.0e-5, (
                f"{name}/{path_name}: 24-ch vs 8-ch q_rank4_logits mismatch"
            )

        # 3. Compact [TC, 3, 4] scatter path & explicit w_q_rank4_opp/b_q_rank4_opp override on tiny cases
        if width == 128:
            xla_tc_l, xla_tc_q4, _, xla_tc_opp = edit_scorer_forward(
                p_on,
                cfg_on,
                enc_bf16,
                desc_i8,
                gid,
                cand_feat_bf16=cf_in,
                cand_offsets=offs,
                legal_counts=lcs,
                return_dense_bk=False,
                u4=u4,
                return_q_opp_rank4=True,
            )
            pv_tc_l, pv_tc_q4, _, pv_tc_opp = edit_scorer_all_k_vmem(
                p_off,
                cfg_off,
                enc_bf16,
                desc_i8,
                gid,
                cand_feat_bf16=cf_in,
                cand_offsets=offs,
                legal_counts=lcs,
                return_dense_bk=False,
                u4=u4,
                return_q_opp_rank4=True,
                w_q_rank4_opp=p_on["scorer.w_q_rank4_opp"],
                b_q_rank4_opp=p_on["scorer.b_q_rank4_opp"],
                interpret=True,
            )
            assert xla_tc_q4 is not None and pv_tc_q4 is not None
            assert xla_tc_opp is not None and pv_tc_opp is not None
            assert xla_tc_opp.shape == (desc_i8.shape[0], 3, 4)
            assert pv_tc_opp.shape == (desc_i8.shape[0], 3, 4)
            assert _max_abs(xla_tc_l, pv_tc_l) < 2.0e-2
            assert _max_abs(xla_tc_q4, pv_tc_q4) < 2.0e-2
            assert _max_abs(xla_tc_opp, pv_tc_opp) < 2.0e-2

            # Guard check: passing w_q_rank4_opp with return_q_opp_rank4=False must raise ValueError
            try:
                edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    enc_bf16,
                    desc_bk=desc_bk,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    w_q_rank4_opp=p_on["scorer.w_q_rank4_opp"],
                    interpret=True,
                )
                raise AssertionError("Expected ValueError when return_q_opp_rank4=False")
            except ValueError:
                pass

    print(
        f"[PASS] 2. Non-zero XLA vs Pallas 24-ch parity (v6 & v7.3, W=128/384/512, 7g & enc_sb) [{time.perf_counter() - t0:.2f}s]"
    )


def test_reprice_q4_rel_from_rank4_math() -> None:
    """Analytical NumPy FP64 verification of `reprice_q4_rel_from_rank4` across payoff modes & layouts."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260403)
    B, K = 5, 32
    q_act_np = rng.normal(0.0, 2.0, (B, K, 4)).astype(np.float32)
    q_opp_np = rng.normal(0.0, 2.0, (B, K, 3, 4)).astype(np.float32)
    q_opp_flat_np = q_opp_np.reshape(B, K, 12)

    def _np_softmax_dot(logits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float64)
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        p = e / np.sum(e, axis=-1, keepdims=True)
        return np.sum(p * weights.astype(np.float64), axis=-1).astype(np.float32)

    weight_sets = [
        ("pl120_arena", np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32), 1.0e-5),
        ("tenhou_7d", np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32), 1.0e-4),
        ("mean_rank", payoff_vector("mean_rank"), 1.0e-5),
    ]

    for name, w_np, tol in weight_sets:
        ref = np.empty((B, K, 4), dtype=np.float32)
        ref[..., 0] = _np_softmax_dot(q_act_np, w_np)
        for opp in range(3):
            ref[..., 1 + opp] = _np_softmax_dot(q_opp_np[..., opp, :], w_np)

        got_34 = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np), jnp.asarray(q_opp_np), jnp.asarray(w_np)
        )
        got_12 = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np), jnp.asarray(q_opp_flat_np), jnp.asarray(w_np)
        )
        assert got_34.shape == (B, K, 4) and got_34.dtype == jnp.float32
        assert _max_abs(got_34, got_12) == 0.0, f"{name}: [...,3,4] vs [...,12] layout mismatch"
        err = _max_abs(got_34, jnp.asarray(ref))
        assert err < tol, f"{name}: max_abs={err:.6e} >= {tol}"

    # Verify exact channel ordering: acting->1st, opp0(shimocha)->2nd, opp1(toimen)->3rd, opp2(kamicha)->4th
    w_tenhou = jnp.array([90.0, 45.0, 0.0, -135.0], dtype=jnp.float32)
    q_act_peak = jnp.array([[50.0, -50.0, -50.0, -50.0]], dtype=jnp.float32)
    q_opp_peak = jnp.array(
        [
            [
                [-50.0, 50.0, -50.0, -50.0],  # opp0 -> 2nd -> +45
                [-50.0, -50.0, 50.0, -50.0],  # opp1 -> 3rd -> 0
                [-50.0, -50.0, -50.0, 50.0],  # opp2 -> 4th -> -135
            ]
        ],
        dtype=jnp.float32,
    )
    q4_peak = reprice_q4_rel_from_rank4(q_act_peak, q_opp_peak, w_tenhou)
    assert _max_abs(q4_peak, w_tenhou[None, :]) < 1.0e-5

    # Verify per-lane [B, 4] weights + valid_mask masking + extreme logit numerical stability
    w_lane_np = np.stack(
        [
            np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32),
            np.array([1.0, 0.5, 0.0, -1.5], dtype=np.float32),
            np.array([1.0, 0.5, 0.0, -2.0], dtype=np.float32),
            payoff_vector("mean_rank"),
        ],
        axis=0,
    )
    valid_bk_np = np.arange(K)[None, :] < np.array([[3], [1], [0], [16], [32]])
    got_lane = reprice_q4_rel_from_rank4(
        jnp.asarray(q_act_np),
        jnp.asarray(q_opp_np),
        jnp.asarray(w_lane_np),
        valid_mask=jnp.asarray(valid_bk_np),
    )
    for b in range(B):
        ref_b = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np[b]),
            jnp.asarray(q_opp_np[b]),
            jnp.asarray(w_lane_np[b]),
            valid_mask=jnp.asarray(valid_bk_np[b]),
        )
        assert _max_abs(got_lane[b], ref_b) < 1.0e-5
    assert float(jnp.max(jnp.abs(jnp.where(~valid_bk_np[..., None], got_lane, 0.0)))) == 0.0

    # Extreme logits (+/- 500) must stay finite with no NaN/Inf
    q_ext_act = jnp.array([[500.0, -500.0, 0.0, -500.0]], dtype=jnp.float32)
    q_ext_opp = jnp.array(
        [
            [
                [-500.0, 500.0, -500.0, 0.0],
                [0.0, 0.0, 500.0, -500.0],
                [-500.0, -500.0, -500.0, 500.0],
            ]
        ],
        dtype=jnp.float32,
    )
    q4_ext = reprice_q4_rel_from_rank4(q_ext_act, q_ext_opp, w_tenhou)
    assert bool(jnp.all(jnp.isfinite(q4_ext)))
    assert _max_abs(q4_ext, w_tenhou[None, :]) < 1.0e-5

    print(
        f"[PASS] 3. reprice_q4_rel_from_rank4 analytical math & stability [{time.perf_counter() - t0:.2f}s]"
    )
