from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    detect_s4w_roots_np,
    np,
)


def test_wave148h_cpp_root_gate_batch_wiring_and_parity() -> None:
    """Wave-148H-Py: C++23 gate_and_build_shortlists_batch wiring + live 0-bit parity."""
    import os

    mext_live: Any = None
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        try:
            from hydra3_tpu import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
        except ImportError:
            mext_live = None
    if mext_live is None or not hasattr(mext_live, "gate_and_build_shortlists_batch"):
        return

    rng = np.random.default_rng(148081)
    n_hero = 64
    logits = np.ascontiguousarray(rng.normal(0.0, 1.3, size=(n_hero, 32)), dtype=np.float32)
    desc = np.zeros((n_hero, 32, 16), dtype=np.int8)
    lc = np.ascontiguousarray(rng.integers(1, 14, size=(n_hero,), dtype=np.int32))
    # Populate diverse legal actions using real DESC_COL_* layout (kind=1, face=3, red5=4, rii=6).
    for i in range(n_hero):
        k_i = int(lc[i])
        for j in range(k_i):
            kind = 1 if j < max(1, k_i - 2) else int(rng.choice([1, 2, 3, 5, 9, 10]))
            tile = int(rng.integers(0, 34))
            desc[i, j, 1] = np.int8(kind)
            desc[i, j, 3] = np.int8(tile)
            desc[i, j, 4] = np.int8(1 if (tile in (4, 13, 22) and (j & 1)) else 0)
            desc[i, j, 6] = np.int8(1 if kind == 3 else 0)
    # Build BF16 uint16 tokens with Oorasu/4th/S4W/Riichi/genbutsu/cert-top/init-wind flags.
    tok_f32 = np.zeros((n_hero, 39, 128), dtype=np.float32)
    for i in range(n_hero):
        tok_f32[i, 34, 8 + (i % 4)] = 1.0
        if (i % 3) == 0:
            tok_f32[i, 38, 9] = 1.0  # IS_OORASU
            tok_f32[i, 38, 22] = 1.0  # rank 4th
        if (i % 5) == 0:
            tok_f32[i, 38, 115] = 1.0  # CERT_TOP
        if (i % 4) == 0:
            tok_f32[i, 35, 0] = 1.0  # opp 0 riichi
            tok_f32[i, 35, 32:44] = 1.0  # genbutsu subset
        if (i % 7) == 0:
            tok_f32[i, 36, 1] = 2.0  # opp 1 2-meld
    tok_u16 = np.ascontiguousarray(
        (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16), dtype=np.uint16
    )
    b2_danger = np.ascontiguousarray(rng.uniform(0.0, 0.35, size=(n_hero, 3, 34)), dtype=np.float32)
    b2_danger[0, 0, 5] = np.nan
    el_h = np.arange(n_hero, dtype=np.int32) + 10

    class _MinPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"s" * 8 for _ in range(n)], np.zeros((n, 32), dtype=np.int32)

    def _make_eng(cfg_in: V8SearchConfig) -> V8SearchEngine:
        return V8SearchEngine(
            cfg=cfg_in,
            mext=mext_live,
            eval_pool=_MinPool(),
            sp=None,
            root_actor_fn=lambda *a, **k: {},
            portfolio_infer_params=(None,),
            portfolio_rollout_jits=(lambda *a, **k: {},),
            pub_splits=(1,),
            rollout_buckets=(32,),
            wave_cap=32,
            u4_payoff=np.asarray([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )

    prev_env = os.environ.get("HYDRA3_DISABLE_CPP_ROOT_GATE")
    try:
        for sl_m, m_thr in ((4, 2.0), (2, 2.0), (4, -100.0)):
            cfg_t = V8SearchConfig(
                cand_ckpt="c.st",
                opp_ckpt="o.pth",
                shortlist_m=sl_m,
                margin_thr=m_thr,
                threat_margin_thr=3.0 if m_thr > 0.0 else -100.0,
                hard_gate_b2_danger_thr=0.20 if m_thr > 0.0 else 0.0,
                prior_kl_floor=-3.0,
                oorasu_4th_kl_guard=True,
                agari_certified=True,
                collapse_red5_dominated=True,
                inject_safe_shortlist=True,
                stratify_defensive=True,
                mp_pikl_tau=0.08,
                mp_pikl_leak_weight=0.25,
                num_threads=4,
            )
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "0"
            eng_cpp = _make_eng(cfg_t)
            ch_cpp, g_cpp = eng_cpp._gate_cohort_hard_roots(
                0, n_hero, tok_u16, desc, lc, logits, None, None, b2_danger, None, event_lens_h=el_h
            )
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "1"
            eng_py = _make_eng(cfg_t)
            ch_py, g_py = eng_py._gate_cohort_hard_roots(
                0, n_hero, tok_u16, desc, lc, logits, None, None, b2_danger, None, event_lens_h=el_h
            )
            np.testing.assert_array_equal(ch_cpp, ch_py)
            assert eng_cpp.telemetry.forced_turns == eng_py.telemetry.forced_turns
            assert eng_cpp.telemetry.decision_turns == eng_py.telemetry.decision_turns
            assert eng_cpp.telemetry.hard_turns == eng_py.telemetry.hard_turns
            assert (
                eng_cpp.telemetry.safe_shortlist_injections
                == eng_py.telemetry.safe_shortlist_injections
            )
            if g_py is None:
                assert g_cpp is None
                continue
            assert g_cpp is not None
            assert g_cpp["h_slots_l"] == g_py["h_slots_l"]
            np.testing.assert_array_equal(g_cpp["h_slots"], g_py["h_slots"])
            assert len(g_cpp["h_cands"]) == len(g_py["h_cands"])
            for c1, c2, l1, l2 in zip(
                g_cpp["h_cands"], g_py["h_cands"], g_cpp["h_lps"], g_py["h_lps"], strict=True
            ):
                np.testing.assert_array_equal(c1, c2)
                np.testing.assert_allclose(l1, l2, rtol=1.0e-12, atol=1.0e-12)
            np.testing.assert_array_equal(g_cpp["cand_mask"], g_py["cand_mask"])
            np.testing.assert_array_equal(g_cpp["sl_faces"], g_py["sl_faces"])
            assert g_cpp["sl_faces"].shape == g_py["sl_faces"].shape
            assert g_cpp["sl_faces"].shape[1] <= sl_m
            np.testing.assert_array_equal(g_cpp["sl_has_non_discard"], g_py["sl_has_non_discard"])
            np.testing.assert_array_equal(g_cpp["hero_seats"], g_py["hero_seats"])
            np.testing.assert_array_equal(
                g_cpp["is_s4w_hard"], detect_s4w_roots_np(g_py["tok_hard"])
            )

        # Graceful fallback on float32 tok_h (must NOT silently corrupt BF16 via C++).
        os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "0"
        cfg_fb = V8SearchConfig(cand_ckpt="c.st", opp_ckpt="o.pth", shortlist_m=4, margin_thr=2.0)
        eng_fb = _make_eng(cfg_fb)
        ch_fb, g_fb = eng_fb._gate_cohort_hard_roots(
            0, n_hero, tok_f32, desc, lc, logits, None, None, None, None
        )
        assert ch_fb.shape == (n_hero,) and (g_fb is None or g_fb["is_s4w_hard"] is None)
    finally:
        if prev_env is None:
            os.environ.pop("HYDRA3_DISABLE_CPP_ROOT_GATE", None)
        else:
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = prev_env
