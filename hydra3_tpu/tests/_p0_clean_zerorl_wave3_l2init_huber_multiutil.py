from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        Path,
        load_safetensors_metadata,
        np,
        params_to_numpy_f32,
        save_safetensors_numpy,
        sys,
        tempfile,
        time,
    )
    from _p0_clean_zerorl_extra_wave3 import (
        _wave3_p0_14a_nap_width_invariance,
        _wave3_p0_14b_l2_init_optimizer_step,
        _wave3_p0_14c_qboost4_zero_corrupt,
        _wave3_p0_14d_huber_multi_utility,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        Path,
        load_safetensors_metadata,
        np,
        params_to_numpy_f32,
        save_safetensors_numpy,
        sys,
        tempfile,
        time,
    )
    from tests._p0_clean_zerorl_extra_wave3 import (
        _wave3_p0_14a_nap_width_invariance,
        _wave3_p0_14b_l2_init_optimizer_step,
        _wave3_p0_14c_qboost4_zero_corrupt,
        _wave3_p0_14d_huber_multi_utility,
    )


def test_14_wave3_p0_l2init_huber_shor_multiutil_soup() -> None:
    """Verify Wave-3 P0 fixes: NaP width-invariance, L2-Init, qboost4 zero-corrupt, Huber, SHOR-PSRO, Multi-U4, Soup S3."""
    import importlib.util

    t0 = time.perf_counter()

    _wave3_p0_14a_nap_width_invariance()

    tiny_q, q_init, rng = _wave3_p0_14b_l2_init_optimizer_step()

    u4_arena = _wave3_p0_14c_qboost4_zero_corrupt(rng)

    _wave3_p0_14d_huber_multi_utility(rng, q_init, tiny_q, u4_arena)

    # 14e. [P0-5] SHOR-PSRO L1 + L2 + L3 + Live-SP fallback + L2-Init resume_bundle persistence
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec_t = importlib.util.spec_from_file_location("train_tpu_v72_wave3", str(script_path))
    assert spec_t is not None and spec_t.loader is not None
    tmod = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(tmod)

    # L1: maturity gate + --from-scratch default --league-min-gen=1280 + SHOR defaults
    assert not tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.62, "hero_riichi_rate": 0.20},
    )
    assert not tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.30, "hero_riichi_rate": 0.10},
    )
    assert tmod._is_league_mature(
        from_scratch=True,
        has_external_anchor=False,
        gen=1280,
        league_min_gen=1280,
        metrics={"win_take_ratio": 0.92, "hero_call_rate": 0.30, "hero_riichi_rate": 0.20},
    )
    pa_fs = tmod.parse_args(["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o", "--from-scratch"])
    assert pa_fs.league_min_gen == 1280
    assert abs(pa_fs.league_pfsp_lam_shor_start - 0.75) < 1e-9
    assert abs(pa_fs.league_pfsp_lam_shor_end - 0.95) < 1e-9
    assert pa_fs.league_min_dynamic_weight == 0.0
    pa_fs_exp = tmod.parse_args(
        [
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--from-scratch",
            "--league-min-gen",
            "640",
            "--critic-l2-init-wd",
            "0.01",
            "--actor-l2-init-wd",
            "0.005",
            "--q-huber-delta",
            "0.5",
            "--multi-utility-mix",
            "arena:0.6,avoid4:0.4",
            "--no-ctde-priv-u4",
        ]
    )
    assert pa_fs_exp.league_min_gen == 640
    assert abs(pa_fs_exp.critic_l2_init_wd - 0.01) < 1e-9
    assert abs(pa_fs_exp.actor_l2_init_wd - 0.005) < 1e-9
    assert abs(pa_fs_exp.q_huber_delta - 0.5) < 1e-9
    assert pa_fs_exp.multi_utility_mix == "arena:0.6,avoid4:0.4"
    assert pa_fs_exp.ctde_priv_u4 is False

    # L2: dominance-first eviction BEFORE 4D style + proactive purge
    st4 = [
        [0.35, 0.18, 0.02, 0.13],  # slot 0 pinned anchor
        [0.25, 0.20, 0.02, 0.13],  # slot 1 dynamic (clone of newest, NOT dominated)
        [0.10, 0.30, 0.15, 0.08],  # slot 2 dynamic (unique style, BUT dominated pl_hat=+22!)
        [0.251, 0.201, 0.020, 0.130],  # slot 3 newest (excluded)
    ]
    # eff_n=50, prior=50 => denom=100; slot 2 sum=2200 => pl_hat=+22 > +15!
    assert (
        tmod._select_league_evict_idx(
            [5000.0, 0.0, 2200.0, 0.0],
            [100.0, 50.0, 50.0, 0.0],
            st4,
            n_pinned_anchors=1,
            eb_prior_n=50.0,
        )
        == 2
    )
    # Without dominance, falls back to 4D style distance (evicts clone slot 1)
    assert (
        tmod._select_league_evict_idx(
            [5000.0, 0.0, 500.0, 0.0],
            [100.0, 50.0, 50.0, 0.0],
            st4,
            n_pinned_anchors=1,
            eb_prior_n=50.0,
        )
        == 1
    )
    # Proactive purge: eff_n >= 80 & pl_hat > +25 (denom=150, sum=4500 => +30)
    assert tmod._find_proactive_purge_idx([5000.0, 4500.0], [100.0, 100.0], n_pinned_anchors=1) == 1
    assert tmod._find_proactive_purge_idx([4500.0], [100.0], n_pinned_anchors=0) is None

    # L3: zero-sum tier returns exact zeros (Live-SP fallback, NEVER 1/m uniform!)
    z_tier = tmod._normalize_pfsp_tier(np.array([0.0, 0.0, 0.0]), 1.0, 0.0)
    assert float(np.max(np.abs(z_tier))) == 0.0
    w_all_dom = tmod._compute_pfsp_weights(
        3,
        has_anchor=False,
        n_anchors=0,
        slot_pl_sum=[5000.0, 6000.0, 7000.0],
        slot_games=[100.0, 100.0, 100.0],
        mode="adaptive",
    )
    assert bool(np.all(np.isfinite(w_all_dom))) and float(np.sum(w_all_dom)) == 0.0
    w_anc_domdyn = tmod._compute_pfsp_weights(
        3,
        anchor_weight=0.50,
        has_anchor=True,
        n_anchors=1,
        slot_pl_sum=[0.0, 6000.0, 7000.0],
        slot_games=[100.0, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(w_anc_domdyn[0]) - 0.50) < 1e-9
    assert float(w_anc_domdyn[1]) == 0.0 and float(w_anc_domdyn[2]) == 0.0

    # L2-Init resume_bundle atomic save + SHA-256 verified reload
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        q_np = params_to_numpy_f32(q_init)
        b_dir = td_p / "resume_bundle"
        tmod.save_resume_bundle_atomic(
            out_dir=td_p,
            bundle_dir=b_dir,
            model_blobs=[("privq.latest.safetensors", q_np, {"arch": "tiny_q"})],
            opt_blobs=[],
            ts_dict={"gen": 10},
            meta_dict={"gen": 10, "arch": "tiny_q"},
            bundle_only_model_blobs=[
                ("privq_init.safetensors", q_np, {"arch": "tiny_q", "ema_kind": "privq_init"}),
                ("actor_init.safetensors", q_np, {"arch": "tiny_q", "ema_kind": "actor_init"}),
            ],
        )
        v_bundle = tmod.load_and_verify_resume_bundle(td_p)
        assert "privq_init.safetensors" in v_bundle["verified_paths"]
        assert "actor_init.safetensors" in v_bundle["verified_paths"]

    # 14f. [P0-2] make_soup_v72.py & make_edm2_v72.py S3/v73 metadata preservation & mismatch rejection
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import make_edm2_v72 as edm2_mod
    import make_soup_v72 as soup_mod

    s3_meta_keys = (
        "max_events",
        "enable_event_gru",
        "enable_s3_equiv",
        "directed_graph_bias",
        "enable_boardmix",
        "enable_cand_direct",
    )
    for mk in s3_meta_keys:
        assert mk in soup_mod.COMPAT_META_KEYS and mk in soup_mod.PRESERVE_META_KEYS

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_meta = {
            "arch": "21m",
            "backend": "tier2",
            "b1_norm_unseen": "true",
            "b1_norm_90": "exact_n_unseen",
            "git_sha": "c2234317",
            "opt_mode": "pion",
            "privq_factorization_a": "true",
            "use_muon": "true",
            "wire_version": "7",
            "wire_features_v2": "true",
            "max_events": "96",
            "enable_event_gru": "1",
            "enable_s3_equiv": "1",
            "directed_graph_bias": "1",
            "enable_boardmix": "1",
            "enable_cand_direct": "1",
            "ema_kind": "latest",
            "is_ema": "false",
            "gen": "100",
            "total_decisions": "6553600",
        }
        c1 = td_p / "c1.safetensors"
        c2 = td_p / "c2.safetensors"
        c_bad = td_p / "c_bad.safetensors"
        save_safetensors_numpy(
            c1, {"w": np.array([1.0, 2.0], dtype=np.float32)}, metadata=base_meta
        )
        save_safetensors_numpy(
            c2,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={**base_meta, "gen": "120"},
        )
        save_safetensors_numpy(
            c_bad,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={**base_meta, "enable_s3_equiv": "0"},
        )
        # Soup preserves all 6 S3/v73 metadata keys
        out_soup = td_p / "soup.safetensors"
        soup_mod.average_v72_checkpoints([c1, c2], out_soup)
        out_m = load_safetensors_metadata(out_soup)
        for mk in s3_meta_keys:
            exp_v = soup_mod._norm_meta_val(mk, base_meta[mk])
            assert out_m.get(mk) == exp_v, (
                f"Soup dropped/changed {mk}: {out_m.get(mk)!r} != {exp_v!r}"
            )
        # Mixing S3=1 and S3=0 MUST fail!
        mixed_rejected = False
        try:
            soup_mod.validate_v72_candidates([c1, c_bad])
        except ValueError:
            mixed_rejected = True
        assert mixed_rejected, "make_soup_v72 failed to reject enable_s3_equiv mismatch!"
        # EDM2 synthesis inherits both validation & metadata preservation
        e1 = td_p / "actor.edm2_005.safetensors"
        e2 = td_p / "actor.edm2_010.safetensors"
        save_safetensors_numpy(
            e1,
            {"w": np.array([1.0, 2.0], dtype=np.float32)},
            metadata={
                **base_meta,
                "ema_kind": "edm2_005",
                "is_ema": "true",
                "edm2_sigma_rel": "0.05",
            },
        )
        save_safetensors_numpy(
            e2,
            {"w": np.array([3.0, 4.0], dtype=np.float32)},
            metadata={
                **base_meta,
                "ema_kind": "edm2_010",
                "is_ema": "true",
                "edm2_sigma_rel": "0.10",
            },
        )
        out_edm2 = td_p / "actor.edm2_posthoc_0075.safetensors"
        edm2_mod.synthesize_edm2_v72([e1, e2], [0.075], out_path=out_edm2)
        edm2_m = load_safetensors_metadata(out_edm2)
        for mk in s3_meta_keys:
            exp_v = soup_mod._norm_meta_val(mk, base_meta[mk])
            assert edm2_m.get(mk) == exp_v, (
                f"EDM2 dropped/changed {mk}: {edm2_m.get(mk)!r} != {exp_v!r}"
            )

    print(
        f"[PASS] 14. Wave-3 P0 (NaP width-inv, L2-Init, qboost4 zero-corrupt, Huber, SHOR-PSRO, Multi-U4, Soup S3) "
        f"[{time.perf_counter() - t0:.2f}s]"
    )
