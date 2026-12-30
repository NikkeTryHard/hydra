from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _compute_weighted_dealin_batch,
        _eval_config_on_bank,
        _pack_phys_seat,
        _validate_cfg_override_keys,
        build_arg_parser,
        math,
        np,
        pytest,
        run_compare,
        shortlist_proposal_capacity_stages,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _compute_weighted_dealin_batch,
        _eval_config_on_bank,
        _pack_phys_seat,
        _validate_cfg_override_keys,
        build_arg_parser,
        math,
        np,
        pytest,
        run_compare,
        shortlist_proposal_capacity_stages,
        sys,
    )


def test_wave30a_zero_ply_telemetry_integrity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-30A Fix 3: genuine `k_worlds == 0` runs 0 worlds/hard-roots & tags compare JSON."""
    import types

    import hydra3_v8.blind_fork_eval as bfe
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    n_roots = 4
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    bank = {
        "tok_pub": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "desc_bk": desc,
        "legal_counts": np.full((n_roots,), 2, dtype=np.int32),
        "cand_actions": np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        "phys_true": np.zeros((n_roots, 3, 4), dtype=np.uint32),
        "opp_riichi": np.zeros((n_roots, 3), dtype=np.uint8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.ones((n_roots,), dtype=np.uint8),
        "state_bytes": np.zeros((n_roots, 8), dtype=np.uint8),
        "match_cluster_id": np.array([1, 1, 2, 2], dtype=np.int64),
        "margin": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        "is_threat": np.zeros((n_roots,), dtype=np.uint8),
    }
    actor_out = {
        "action_logits": np.array(
            [
                [0.9, 0.8] + [-9.0] * 30,
                [0.3, 0.4] + [-9.0] * 30,
                [1.1, 1.0] + [-9.0] * 30,
                [0.2, 0.5] + [-9.0] * 30,
            ],
            dtype=np.float32,
        )
    }

    class _ForbidTouch:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"Zero-ply arm must NEVER touch search backend attribute {name!r}")

    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=64, tau=0.025)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

    def _forbid_shortlist(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Zero-ply arm must NEVER run hard-turn shortlist selection")

    def _forbid_make_engine(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Zero-ply arm must NEVER construct V8SearchEngine")

    with (
        monkeypatch.context() as mp,
    ):
        mp.setattr(bfe.rt, "select_hard_turn_shortlists_np", _forbid_shortlist)
        mp.setattr(bfe, "_make_engine", _forbid_make_engine)
        acts_0, diag_0 = _eval_config_on_bank(
            "zero_ply",
            {"k_worlds": 0},
            base_cfg,
            bank,
            [b"S0", b"S1", b"S2", b"S3"],
            actor_out,
            _ForbidTouch(),
            _ForbidTouch(),
            _ForbidTouch(),
            u4,
        )
    assert acts_0.tolist() == [10, 20, 10, 20]
    assert diag_0["is_zero_ply"] is True
    assert diag_0["k_worlds"] == 0
    assert diag_0["effective_k_worlds"] == 0
    assert diag_0["effective_tau"] is None
    assert diag_0["n_hard"] == 0
    assert diag_0["hard_roots"] == 0
    assert diag_0["coverage"] == {}
    assert diag_0["danger"] == {}
    assert diag_0["capacity_stages"] == {}

    # End-to-end `run_compare` tags `effective_k_worlds`, `effective_tau`, `is_zero_ply` for A(0-ply) vs B(search).
    bank_p = tmp_path / "zp_bank.npz"
    np.savez(bank_p, **bank, meta_json=np.asarray('{"margin_thr": 2.0}'))
    champ = str(tmp_path / "champ.st")

    class _FakeMod:
        def __init__(self) -> None:
            self.portfolio_cfgs = ("c0",)
            self.portfolio_infs = (None,)
            self.jits_by_cfg: dict[str, dict[Any, Any]] = {"c0": {}}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}
            self.root_jit = None
            self.sb_actor_jit = None
            self.b2_is_nwm = False

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    class _FakeMext:
        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    class _FakeEng:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def _sample_hard_worlds(
            self, sb_c: list[bytes], *_a: Any, **_kw: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            g, k = len(sb_c), int(self.cfg.k_worlds)
            return (
                np.zeros((g, k, 4, 37), dtype=np.uint8),
                np.ones((g, k), dtype=np.uint8),
                np.ones((g, k), dtype=np.float64),
            )

        def _run_stage_rollouts(
            self,
            _sb: Any,
            _w: Any,
            _wv: Any,
            rcp: list[np.ndarray],
            rca: list[np.ndarray],
            ws: int,
            we: int,
            _seed: int,
            q_acc: list[np.ndarray],
        ) -> None:
            for g, (cp, ca) in enumerate(zip(rcp, rca)):
                for p_i, a_id in zip(cp.tolist(), ca.tolist()):
                    q_acc[g][p_i, ws:we] = 0.15 if int(a_id) == 20 else 0.0

        def close(self) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": u4  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: _FakeMext())
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(bfe, "_run_root_actor_batched", lambda *_a, **_kw: actor_out)
    monkeypatch.setattr(bfe, "_make_engine", lambda cfg, *_a, **_kw: _FakeEng(cfg))

    ap = build_arg_parser()
    a_cmp = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            '{"k_worlds": 0}',
            "--config-b",
            '{"k_worlds": 4, "tau": 0.04}',
            "--k-eval",
            "2",
        ]
    )
    summary = run_compare(a_cmp)
    assert summary["effective_k_worlds"] == {"A": 0, "B": 4}
    assert summary["effective_tau"] == {"A": None, "B": 0.04}
    assert summary["is_zero_ply"] == {"A": True, "B": False}
    assert summary["config_a"]["is_zero_ply"] is True
    assert summary["config_a"]["hard_roots"] == 0
    assert summary["config_a"]["effective_k_worlds"] == 0
    assert summary["config_a"]["effective_tau"] is None
    assert summary["config_a"]["coverage"] == {}
    assert summary["config_a"]["danger"] == {}
    assert summary["config_a"]["capacity_stages"] == {}
    assert summary["config_b"]["is_zero_ply"] is False
    assert summary["config_b"]["hard_roots"] == 4
    assert summary["config_b"]["effective_k_worlds"] == 4
    assert summary["config_b"]["effective_tau"] == 0.04


def test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork() -> None:
    """Verify cube_compress & oorasu_4th_kl_guard wiring in blind_fork_eval."""
    import types

    from hydra3_v8._runtime import (
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_IS_OORASU,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RANK_4TH,
        TOK_SEAT_COL_RIICHI,
    )
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    # 1) _validate_cfg_override_keys accepts both cube_compress and oorasu_4th_kl_guard.
    _validate_cfg_override_keys(
        {
            "cube_compress": True,
            "oorasu_4th_kl_guard": True,
            "k_worlds": 64,
            "k_prop": 192,
            "seq_halving": True,
        }
    )

    # 2) shortlist_proposal_capacity_stages uses actual compressed weights & ignores zero-weight pad.
    pt_cap = np.zeros((1, 3, 4), dtype=np.uint32)
    pt_cap[0, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
    pp_cap = np.zeros((1, 64, 3, 4), dtype=np.uint32)
    # World 0 carries weight 0.40 and hits face 4; world 30 carries weight 0.00 (pad) and hits face 5!
    pp_cap[0, 0, 0] = _pack_phys_seat([4], [4], dora_red=4)
    pp_cap[0, 30, 0] = _pack_phys_seat([5], [5], dora_red=4)
    w_cap = np.zeros((1, 64), dtype=np.float64)
    w_cap[0, 0] = 0.40
    w_cap[0, 1] = 0.10
    w_cap[0, 32] = 0.50
    desc_cap = np.full((1, 32, 16), -1, dtype=np.int8)
    desc_cap[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_cap[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    cap_res = shortlist_proposal_capacity_stages(
        None,
        pp_cap,
        pt_cap,
        desc_cap,
        [np.array([0, 1], dtype=np.int32)],
        weights_post=w_cap,
        sh_prefixes=(32,),
    )
    # Face 5 hit ONLY on zero-weight pad slot 30 -> excluded from p_cov (1/2, NOT 2/2)!
    # Post weighted p_sel = mean([0.40, 0.0]) = 0.20 (NOT uniform (1/64 + 1/64)/2)!
    # Prefix_32 weighted p_sel = mean([0.40 / 0.50, 0.0]) = 0.40!
    assert math.isclose(
        cap_res["stages"]["post_resample"]["legal_ron"]["p_cov"], 0.5, abs_tol=1.0e-12
    )
    assert math.isclose(
        cap_res["stages"]["post_resample"]["legal_ron"]["p_sel"], 0.20, abs_tol=1.0e-12
    )
    assert math.isclose(cap_res["stages"]["prefix_32"]["legal_ron"]["p_sel"], 0.40, abs_tol=1.0e-12)

    # 3) _compute_weighted_dealin_batch uses exact compressed weights (no uniform 1/64 resampling!).
    class _WeightedDealinMext:
        def __init__(self) -> None:
            self.calls = 0

        def inject_worlds_priv_extra_and_dealin_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds: np.ndarray,
            *_a: Any,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.calls += 1
            n = len(sb_list)
            assert int(worlds.shape[1]) == 1
            di = np.zeros((n, 34), dtype=np.float32)
            pts = np.zeros((n, 34), dtype=np.float32)
            du = np.zeros((n, 34), dtype=np.float32)
            dur5 = np.zeros((n, 3), dtype=np.float32)
            for i in range(n):
                tag = int(worlds[i, 0, 0, 0])
                if tag == 1:
                    di[i, 4], pts[i, 4], du[i, 4], dur5[i, 0] = 1.0, 8000.0, -0.80, -0.90
                elif tag == 2:
                    di[i, 4], pts[i, 4], du[i, 4], dur5[i, 0] = 1.0, 2000.0, -0.20, -0.30
            return {
                "deal_in_prob": di,
                "expected_ron_pts": pts,
                "ron_util_delta": du,
                "ron_util_delta_red5": dur5,
            }

    w_wd = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    w_wd[0, 0, 0, 0] = 1  # 8000 pts, weight 0.60
    w_wd[0, 1, 0, 0] = 2  # 2000 pts, weight 0.20
    w_wd[0, 2, 0, 0] = 0  # safe, weight 0.20
    w_wd[0, 3, 0, 0] = 1  # zero-weight pad (must be ignored!)
    wv_wd = np.array([[1, 1, 1, 0]], dtype=np.uint8)
    wt_wd = np.array([[0.60, 0.20, 0.20, 0.0]], dtype=np.float64)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    wd_mext = _WeightedDealinMext()
    pw_r, spw_r, duw_r, dur5_r = _compute_weighted_dealin_batch(
        wd_mext, None, [b"R0"], w_wd, wv_wd, wt_wd, 42, u4
    )
    assert wd_mext.calls == 1
    assert math.isclose(float(pw_r[0, 4]), 0.80, abs_tol=1.0e-6)
    # Conditional E[pts | Ron] = (0.60 * 8000 + 0.20 * 2000) / 0.80 = 6500.0!
    assert math.isclose(float(spw_r[0, 4]), 6500.0, abs_tol=1.0e-3)
    assert math.isclose(float(duw_r[0, 4]), 0.60 * (-0.80) + 0.20 * (-0.20), abs_tol=1.0e-6)
    assert math.isclose(float(dur5_r[0, 0]), 0.60 * (-0.90) + 0.20 * (-0.30), abs_tol=1.0e-6)

    # 4) End-to-end _eval_config_on_bank with BOTH cube_compress=True and oorasu_4th_kl_guard=True!
    bf1 = np.uint16(0x3F80)
    n_roots, k_prop, k_w = 2, 128, 64
    tok2 = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok2[:, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_RIICHI] = bf1
    tok2[:, 27, 28] = bf1  # genbutsu face 27 vs opp 0
    # Root 0: Oorasu 4th must-push; Root 1: E1-S3 4th.
    tok2[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok2[0, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    tok2[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1

    desc2 = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    for r in range(n_roots):
        desc2[r, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
        desc2[r, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
        desc2[r, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 27]
    lg2 = np.full((n_roots, 32), -30.0, dtype=np.float32)
    lg2[:, 0] = 0.0
    lg2[:, 1] = -0.5
    lg2[:, 2] = -8.0  # injected genbutsu fold

    rng = np.random.default_rng(32028)
    worlds_128 = rng.integers(0, 4, size=(n_roots, k_prop, 4, 37), dtype=np.uint8)
    wv_128 = np.ones((n_roots, k_prop), dtype=np.uint8)
    ll_128 = rng.normal(0.0, 0.7, size=(n_roots, k_prop)).astype(np.float32)
    phys_128 = np.zeros((n_roots, k_prop, 3, 4), dtype=np.uint32)
    for r in range(n_roots):
        for k in range(k_prop):
            if k % 3 == 0:
                phys_128[r, k, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
            elif k % 5 == 0:
                phys_128[r, k, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)

    bank2 = {
        "tok_pub": tok2,
        "desc_bk": desc2,
        "legal_counts": np.full((n_roots,), 3, dtype=np.int32),
        "cand_actions": np.tile(np.array([10, 20, 30] + [0] * 29, dtype=np.int32), (n_roots, 1)),
        "phys_true": np.zeros((n_roots, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([[1, 0, 0], [1, 0, 0]], dtype=np.uint8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.ones((n_roots,), dtype=np.uint8),
        "state_bytes": np.zeros((n_roots, 8), dtype=np.uint8),
    }
    actor_out2 = {
        "action_logits": lg2,
        "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
        "b2_danger_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
    }

    class _CubeBankMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            assert len(sb_list) == n_roots and int(K) == k_prop
            return {
                "worlds_4x37": worlds_128.copy(),
                "world_valid": wv_128.copy(),
                "log_lik_delta": ll_128.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            if k == k_prop:
                return phys_128.copy()
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                matches = np.all(
                    worlds[r][:, None, :, :] == worlds_128[r][None, :, :, :], axis=(2, 3)
                )
                idx = np.argmax(matches, axis=1)
                out[r] = phys_128[r, idx]
            return out

    class _CubeBankSP:
        num_slots = 2

        def __init__(self) -> None:
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            _pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **_kw: Any,
        ) -> int:
            k_st = int(w_arr.shape[1])
            act_l = np.repeat(pair_cand_act_id, k_st)
            # Fold action 30 gets +0.12 over push action 10 (0.0); action 20 gets -0.10.
            lu = np.where(act_l == 30, 0.12, np.where(act_l == 20, -0.10, 0.0)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((act_l.size,), dtype=np.uint8),
                "latched": np.ones((act_l.size,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    mod2 = types.SimpleNamespace(
        portfolio_cfgs=("c0",),
        portfolio_infs=("p0",),
        jits_by_cfg={"c0": {256: lambda *_a: np.zeros((256,), dtype=np.int32)}},
        pub_splits={256: (256, 512)},
        rollout_buckets=(256,),
        wave_cap=256,
        sharding=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        is_cpu=True,
        hero_meta={},
        infonce_meta=None,
        hero_fwd_p={},
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_w, k_prop=k_prop)
    common_ov: dict[str, Any] = {
        "k_worlds": k_w,
        "k_prop": k_prop,
        "shortlist_m": 3,
        "tau": 0.025,
        "margin_thr": 2.0,
        "inject_safe_shortlist": True,
        "prior_kl_floor": -3.0,
        "seq_halving": True,
        "cube_compress": True,
    }
    import hydra3_v8.blind_fork_eval as bfe

    seen_sl_faces: list[np.ndarray | None] = []
    orig_shw = bfe.sv8.V8SearchEngine._sample_hard_worlds

    def _spy_shw(self: Any, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen_sl_faces.append(kwargs.get("shortlist_tile_faces"))
        return orig_shw(self, *args, **kwargs)

    bfe.sv8.V8SearchEngine._sample_hard_worlds = _spy_shw  # type: ignore[method-assign]
    try:
        acts_no_guard, diag_ng = _eval_config_on_bank(
            "cube_no_guard",
            {**common_ov, "oorasu_4th_kl_guard": False},
            base_cfg,
            bank2,
            [b"R0", b"R1"],
            actor_out2,
            mod2,
            _CubeBankMext(),
            _CubeBankSP(),
            u4,
        )
        acts_guard, diag_g = _eval_config_on_bank(
            "cube_guard",
            {**common_ov, "oorasu_4th_kl_guard": True},
            base_cfg,
            bank2,
            [b"R0", b"R1"],
            actor_out2,
            mod2,
            _CubeBankMext(),
            _CubeBankSP(),
            u4,
        )
    finally:
        bfe.sv8.V8SearchEngine._sample_hard_worlds = orig_shw  # type: ignore[method-assign]
    assert len(seen_sl_faces) == 2
    for sf in seen_sl_faces:
        assert sf is not None and sf.tolist() == [[4, 5, 27], [4, 5, 27]]
    # Without guard: both clamp fold barrier to -3.0 -> fold (action 30).
    assert acts_no_guard.tolist() == [30, 30]
    # With guard: Root 0 (Oorasu 4th must-push) keeps -8.0 -> pushes (action 10); Root 1 folds (30)!
    assert acts_guard.tolist() == [10, 30]
    assert diag_ng["n_hard"] == 2 and diag_g["n_hard"] == 2
    assert diag_g["capacity_stages"]["n_pairs"] == 6
    assert diag_g["danger"]["worlds_any"]["n_pairs"] == 6.0
