from __future__ import annotations

from ._common import (
    DESC_COL_FROM_DRAW,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    Any,
    V8SearchConfig,
    V8SearchTelemetry,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    load_ckpt_cfg,
    math,
    np,
    patch,
    resolve_b2_danger_logit_bias,
    resolve_b2_logit_bias,
    safebayes_temper_weights_np,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    score_safebayes_riichi_batched,
    sys,
    types,
)


def test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams() -> None:
    """Verify 13A P1-1/2/3, 13D P2-5 Bonferroni m_init, and 13E P1-3/P2-7 seam fixes."""
    # 1) 13A P1-1: pre-t_R furiten preservation at e=0, e=0.35, e=1.0.
    post_pen = np.array([[0.0, 0.0, -1.0, 0.0]], dtype=np.float64)
    pre_pen = np.array([[-2.5, 0.0, -2.5, 0.0]], dtype=np.float64)
    ll_sb = np.array([[-0.5, -0.5, -0.5, -0.5]], dtype=np.float64)
    wv = np.ones((1, 4), dtype=np.uint8)
    hrm = np.array([1], dtype=np.uint8)
    lw0, _, e0, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=0.0, ess_floor=0.25, pre_tR_pen=pre_pen
    )
    assert float(e0[0]) == 0.0
    np.testing.assert_allclose(lw0, post_pen + pre_pen, atol=1.0e-12)
    lw35, _, e35, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=0.35, ess_floor=0.10, pre_tR_pen=pre_pen
    )
    assert math.isclose(float(e35[0]), 0.35, abs_tol=1.0e-12)
    np.testing.assert_allclose(lw35, post_pen + 0.65 * pre_pen + 0.35 * ll_sb, atol=1.0e-12)
    lw1, _, e1, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=1.0, ess_floor=0.10, pre_tR_pen=pre_pen
    )
    assert math.isclose(float(e1[0]), 1.0, abs_tol=1.0e-12)
    np.testing.assert_allclose(lw1, post_pen + ll_sb, atol=1.0e-12)

    # Also verify ESS clamp to e_star=0 still preserves full pre_tR_pen!
    post_spike = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    lw_clamp, _, e_clamp, _ = safebayes_temper_weights_np(
        post_spike, ll_sb, wv, hrm, eta=1.0, ess_floor=0.80, pre_tR_pen=pre_pen
    )
    assert float(e_clamp[0]) == 0.0
    np.testing.assert_allclose(lw_clamp, post_spike + pre_pen, atol=1.0e-12)

    # Verify sample_hard_worlds wires pre_tR_pen = ll - post_pen at eta=0.35!
    class _InterpMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            ll_m = np.zeros((g, K), dtype=np.float32)
            ll_m[0, 0] = -2.5  # Pre-t_R furiten on world 0 only
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll_m,
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 4,
                "tok_pad128_u16": np.zeros((4, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((4, 72), dtype=np.uint32),
                "event_lens": np.zeros((4,), dtype=np.int32),
                "desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
                "legal_counts": np.full((4,), 2, dtype=np.int32),
                "item_g": np.zeros((4,), dtype=np.int32),
                "item_k": np.arange(4, dtype=np.int32),
                "target_c_idx": np.zeros((4,), dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 4), dtype=np.float32),
            }

    def _eq_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -9.0, dtype=np.float32)
        lg[:, :2] = [0.0, 0.0]
        return {"action_logits": lg}

    cfg_i = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        safebayes_eta=0.35,
        safebayes_eps=1.0e-4,
        safebayes_ess_floor=0.10,
    )
    _, _, wt_i = sample_hard_worlds(
        cfg=cfg_i,
        mext=_InterpMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"I0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=5,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_eq_actor,
        hero_buckets=(4,),
    )
    # World 0 retains 0.65 * (-2.5) = -1.625 relative to worlds 1..3!
    assert math.isclose(float(wt_i[0, 0] / wt_i[0, 1]), math.exp(-1.625), rel_tol=1.0e-6)

    # 2) 13A P1-2: SafeBayes tsumogiri twin merge eliminates -ln(2) split bias.
    desc_sb = np.full((5, 32, 16), -1, dtype=np.int8)
    # Item 0: TSUMOGIRI(face=4, red=0) at slot 1 + DISCARD(face=4, red=0) twin at slot 0 -> merge!
    desc_sb[
        0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 4, 0, 0]
    desc_sb[
        0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_TSUMOGIRI, 4, 0, 1]
    desc_sb[
        0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 9, 0, 0]
    # Item 1: TSUMOGIRI(face=4, red=1) vs DISCARD(face=4, red=0) -> red-5 != black-5, NO merge!
    desc_sb[
        1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 4, 0, 0]
    desc_sb[
        1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_TSUMOGIRI, 4, 1, 1]
    # Item 2: Fused-Riichi TSUMOGIRI(face=13, red=0, fd=1) + tedashi twin(fd=0) -> merge!
    desc_sb[
        2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 0]
    desc_sb[
        2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]
    # Item 3: Fused-Riichi TSUMOGIRI(fd=1) vs normal KIND_DISCARD -> different kind, NO merge!
    desc_sb[
        3, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 13, 0, 0]
    desc_sb[
        3, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]
    # Item 4: Fused-Riichi tedashi(fd=0) target -> NOT tsumogiri, NO merge!
    desc_sb[
        4, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 0]
    desc_sb[
        4, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]

    class _TwinSbMext:
        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 5,
                "tok_pad128_u16": np.zeros((5, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((5, 72), dtype=np.uint32),
                "event_lens": np.zeros((5,), dtype=np.int32),
                "desc_bk": desc_sb,
                "legal_counts": np.array([3, 2, 2, 2, 2], dtype=np.int32),
                "item_g": np.zeros((5,), dtype=np.int32),
                "item_k": np.arange(5, dtype=np.int32),
                "target_c_idx": np.array([1, 1, 1, 1, 0], dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 5), dtype=np.float32),
            }

    def _const_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, :3] = [1.0, 1.0, 1.0]  # Equal logits -> twin merge gives exact +ln(2)!
        return {"action_logits": lg}

    ll_tw, _, _, n_inv_tw = score_safebayes_riichi_batched(
        mext=_TwinSbMext(),
        sp=None,
        sb_list=[b"S0"],
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        worlds_4x37=np.zeros((1, 5, 4, 37), dtype=np.uint8),
        world_valid=np.ones((1, 5), dtype=np.uint8),
        seed=9,
        root_actor_fn=_const_actor,
        hero_buckets=(8,),
        sharding=None,
        eps=1.0e-4,
    )
    assert n_inv_tw == 0
    assert math.isclose(float(ll_tw[0, 0]), math.log(1.0e-4 + 2.0 / 3.0), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 1]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 2]), math.log(1.0e-4 + 1.0), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 3]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 4]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)

    # 3) 13A P1-3: Fused-Riichi twin collapse (preserves red-5 vs black-5).
    d_fr = np.full((2, 32, 16), -1, dtype=np.int8)
    d_fr[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        0,
    ]
    d_fr[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        1,
    ]
    d_fr[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        10,
        0,
        0,
    ]
    d_fr[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        1,
        0,
    ]
    d_fr[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        1,
    ]
    lg_fr = np.full((2, 32), -9.0, dtype=np.float32)
    lg_fr[0, :3] = [1.0, 1.2, 1.5]  # logaddexp(1.0, 1.2) = 1.798 > 1.5!
    lg_fr[1, :2] = [1.0, 1.2]
    lc_fr = np.array([3, 2], dtype=np.int32)
    dup_fr = same_tile_discard_twin_mask_np(d_fr, lc_fr, lg_fr)
    assert dup_fr[0, :3].tolist() == [True, False, False]
    assert dup_fr[1, :2].tolist() == [False, False]
    eff_fr, ch_fr, _, cnt_fr = apply_root_agari_and_twin_gate_np(
        lg_fr, d_fr, lc_fr, np.zeros((2, 39, 128), dtype=np.uint16)
    )
    assert ch_fr.tolist() == [1, 1] and cnt_fr.tolist() == [2, 2]
    assert math.isclose(float(eff_fr[0, 1]), float(np.logaddexp(1.0, 1.2)), abs_tol=1.0e-6)

    # 4) 13D P2-5: Bonferroni m_init keeps stricter radius than shrunken s_cnt.
    q_bf = np.zeros((2, 32), dtype=np.float64)
    q_bf[1] = -0.0168  # Between s_cnt=2 (rad~0.0154) and m_init=6 (rad~0.0181)!
    w_bf = np.ones((32,), dtype=np.float64)
    lp_bf = np.zeros((2,), dtype=np.float64)
    s_default = asympcs_prune_survivors(lp_bf, q_bf, w_bf, tau=0.0, alpha=0.05)
    s_minit = asympcs_prune_survivors(lp_bf, q_bf, w_bf, tau=0.0, alpha=0.05, m_init=6)
    assert s_default.tolist() == [0]
    assert s_minit.tolist() == [0, 1]

    # 5) 13E P1-3: Hero BCE bias is NOT zeroed by an NWM InfoNCE checkpoint.
    bce_hero = {"b2_pos_weight": "4.0"}
    nwm_ic = {"b2_logit_bias": "0.0", "b2_is_nwm": "true"}
    assert math.isclose(resolve_b2_logit_bias(bce_hero, nwm_ic), -math.log(4.0), abs_tol=1.0e-12)
    assert math.isclose(
        resolve_b2_danger_logit_bias(bce_hero, nwm_ic), -math.log(4.0), abs_tol=1.0e-12
    )
    assert math.isclose(resolve_b2_logit_bias({}, nwm_ic), -math.log(4.0), abs_tol=1.0e-12)

    # 6) 13E P2-7: load_ckpt_cfg passes wire_version=None when wire_v=6 so v7.3 auto-detects.
    seen_wv: list[int | None] = []

    class _FakeSlice:
        def get_shape(self) -> tuple[int, ...]:
            return (1,)

    class _FakeSafeOpen:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return ["a"]

        def get_slice(self, _k: str) -> Any:
            return _FakeSlice()

        def metadata(self) -> dict[str, str]:
            return {}

    fake_cfg_mod = types.ModuleType("hydra3_tpu.config")

    def _fake_infer(*_a: Any, wire_version: int | None = None, **_kw: Any) -> str:
        seen_wv.append(wire_version)
        return "ok"

    fake_cfg_mod.infer_model_cfg_from_ckpt = _fake_infer  # type: ignore[attr-defined]
    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = lambda *_a, **_kw: _FakeSafeOpen()  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"hydra3_tpu.config": fake_cfg_mod, "safetensors": fake_st}):
        assert load_ckpt_cfg("dummy.st", 6) == "ok"
        assert load_ckpt_cfg("dummy.st", 7) == "ok"
    assert seen_wv == [None, 7]
