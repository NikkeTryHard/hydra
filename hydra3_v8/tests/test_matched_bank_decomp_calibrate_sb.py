from __future__ import annotations

try:
    from _matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _pack_phys_seat,
        bfe,
        build_arg_parser,
        math,
        np,
        pytest,
        run_calibrate_sb,
        sys,
        types,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _pack_phys_seat,
        bfe,
        build_arg_parser,
        math,
        np,
        pytest,
        run_calibrate_sb,
        sys,
        types,
    )


def test_wave86c_run_calibrate_sb_wires_w_true_mis_and_scarcity_seq_offsets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-86C: end-to-end `run_calibrate_sb` passes `w_true_u8`, drops invalid-true, logs mode."""
    rng = np.random.default_rng(20268602)
    n_b, k_prop = (
        200,
        33,
    )  # k_sample = 32 -> (21 ord, 5 ron, 6 hv) or split_defensive_mis_budget(32)
    bank_p = tmp_path / "cal_w86c_bank.npz"
    desc_b = np.full((n_b, 32, 16), -1, dtype=np.int8)
    desc_b[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_b[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]

    # Sample synthetic exact Bayes world codes (0=ord, 1=ron, 2=hv) for each root using known scores.
    # For defensive_mis, offset is (0.0, -3.5, -5.0) + per-root constant +73.0.
    k_ord, k_ron, _k_hv = bfe.split_defensive_mis_budget(k_prop - 1)
    k_neg = k_prop - 1
    codes_neg = np.zeros((n_b, k_neg), dtype=np.uint8)
    codes_neg[:, k_ord : k_ord + k_ron] = 1
    codes_neg[:, k_ord + k_ron :] = 2
    g_neg = (
        rng.normal(0.0, 1.0, size=(n_b, k_neg)) + 1.0 * (codes_neg >= 1) + 0.5 * (codes_neg == 2)
    )
    g_true_cand = rng.normal(0.0, 1.0, size=(n_b, k_prop))
    codes_pool = np.concatenate([np.zeros((n_b, 1), dtype=np.uint8), codes_neg], axis=1)
    g_pool = np.concatenate([g_true_cand[:, :1], g_neg], axis=1)
    off_pool = np.where(codes_pool == 2, -5.0, np.where(codes_pool == 1, -3.5, 0.0))
    z_pool = off_pool + g_pool
    z_pool -= np.max(z_pool, axis=1, keepdims=True)
    p_pool = np.exp(z_pool)
    p_pool /= np.sum(p_pool, axis=1, keepdims=True)
    pick = np.clip(np.sum(rng.random((n_b, 1)) > np.cumsum(p_pool, axis=1), axis=1), 0, k_prop - 1)
    rows_b = np.arange(n_b)
    w_true_codes = codes_pool[rows_b, pick]
    g_true = g_pool[rows_b, pick]
    # Poison roots 0..1 (rejected via w_true_valid_u8 == 0 in all modes) with extreme score!
    g_true[:2] = -40.0

    # Encode each root's world identity in byte [0, 0] (class 0/1/2) and byte [0, 1] (slot id)
    # so score_worlds_infonce_batched returns exact g_true / g_neg with zero duplicate collisions.
    w_true_b = np.zeros((n_b, 4, 37), dtype=np.uint8)
    w_true_b[:, 0, 0] = w_true_codes
    w_true_b[:, 0, 1] = 250  # distinct from negative slot indices 0..31
    w_true_b[:, 0, 2] = np.arange(n_b, dtype=np.uint8)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_b, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_b, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_b, 72), dtype=np.uint32),
        event_lens=np.zeros((n_b,), dtype=np.int32),
        desc_bk=desc_b,
        legal_counts=np.full((n_b,), 2, dtype=np.int32),
        snaps_bytes=np.zeros((n_b, 3, 16), dtype=np.uint8),
        snap_mask=np.zeros((n_b,), dtype=np.uint8),
        w_true=w_true_b,
        w_true_valid=np.ones((n_b,), dtype=np.uint8),
        quad_id=np.repeat(np.arange(n_b // 4, dtype=np.int64), 4),
    )

    class _W86CMext:
        def __init__(self, *, non_zero_base: bool = False) -> None:
            self.non_zero_base = non_zero_base
            self.mis_saw_w_true = False
            self.seq_saw_w_true = False

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert w_true_u8 is not None
            self.mis_saw_w_true = True
            g = len(sb_list)
            r_ids = w_true_u8[:, 0, 2].astype(np.int64)
            k_tot = k_ordinary + k_marked_ron + k_marked_hv
            w = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            w[:, :, 0, 0] = codes_neg[r_ids]
            w[:, :, 0, 1] = np.arange(k_tot, dtype=np.uint8)[None, :]
            w[:, :, 0, 2] = r_ids.astype(np.uint8)[:, None]
            bid_m = codes_neg[r_ids].copy()
            # Arbitrary per-root offset +73.0 and optional non-zero log_w_base to verify ratio_only.
            c_root = 73.0 + 0.2 * r_ids.astype(np.float64)
            lw_ratio_neg = np.where(bid_m == 2, -5.0, np.where(bid_m == 1, -3.5, 0.0))
            lw_base_neg = (
                (1.5 * g_neg[r_ids]) if self.non_zero_base else np.zeros((g, k_tot), np.float64)
            )
            lw_mis_neg = c_root[:, None] + lw_base_neg + lw_ratio_neg
            wt_code = w_true_u8[:, 0, 0]
            wt_ratio = np.where(wt_code == 2, -5.0, np.where(wt_code == 1, -3.5, 0.0))
            wt_lwb = (1.5 * g_true[r_ids]) if self.non_zero_base else np.zeros((g,), np.float64)
            wt_lwm = c_root + wt_lwb + wt_ratio
            wt_val = (r_ids >= 4).astype(np.uint8)
            wt_lwm = np.where(wt_val > 0, wt_lwm, -np.inf)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw_mis_neg,
                "log_w_base_f64": lw_base_neg,
                "branch_id_u8": bid_m,
                "in_e_u8": (bid_m >= 1).astype(np.uint8),
                "in_v_u8": (bid_m == 2).astype(np.uint8),
                "p_e_f64": np.full((g,), 0.05, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.01, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "w_true_log_w_mis_f64": wt_lwm,
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_valid_u8": wt_val,
            }

        def sample_joint_dfa_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            K: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert w_true_u8 is not None
            self.seq_saw_w_true = True
            g = len(sb_list)
            r_ids = w_true_u8[:, 0, 2].astype(np.int64)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            w[:, :, 0, 0] = codes_neg[r_ids]
            w[:, :, 0, 1] = np.arange(K, dtype=np.uint8)[None, :]
            w[:, :, 0, 2] = r_ids.astype(np.uint8)[:, None]
            c_root = -40.0 + 0.1 * r_ids.astype(np.float64)
            lw_neg = c_root[:, None] + np.where(
                codes_neg[r_ids] == 2, -5.0, np.where(codes_neg[r_ids] == 1, -3.5, 0.0)
            )
            wt_code = w_true_u8[:, 0, 0]
            wt_lwb = c_root + np.where(wt_code == 2, -5.0, np.where(wt_code == 1, -3.5, 0.0))
            wt_val = (r_ids >= 2).astype(np.uint8)
            wt_lwb = np.where(wt_val > 0, wt_lwb, -np.inf)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_weight_f64": lw_neg,
                "accept_rate_f64": np.ones((g,), dtype=np.float64),
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_valid_u8": wt_val,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                for j in range(k):
                    code = int(worlds[r, j, 0, 0])
                    if code == 1:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=1)
                    elif code == 2:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
            return out

    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", types.ModuleType("hydra3_tpu"))
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(np.array([0.4, 0.3] + [-9.0] * 30, np.float32), (n_b, 1)),
            "b1_probs": np.full((n_b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_b, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_b, 39, 8), dtype=np.float32),
        },
    )

    def _score_exact_g(
        _jit: Any, _params: Any, _enc: Any, worlds: np.ndarray, *_a: Any, **_kw: Any
    ) -> np.ndarray:
        r_ids = worlds[:, 0, 0, 2].astype(np.int64)
        out = np.empty((int(worlds.shape[0]), int(worlds.shape[1])), dtype=np.float32)
        out[:, 0] = g_true[r_ids].astype(np.float32)
        out[:, 1:] = g_neg[r_ids].astype(np.float32)
        return out

    monkeypatch.setattr(bfe.rt, "score_worlds_infonce_batched", _score_exact_g)
    ap = build_arg_parser()

    # (A) defensive_mis + log_w_mis_exact
    mext_a = _W86CMext(non_zero_base=False)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_a)
    mod_a = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_a, object()))
    cal_a = run_calibrate_sb(
        ap.parse_args(
            [
                "calibrate-sb",
                "--bank",
                str(bank_p),
                "--cand-ckpt",
                "c.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "defensive_mis",
                "--k-prop",
                str(k_prop),
            ]
        )
    )
    assert mext_a.mis_saw_w_true is True
    assert cal_a["base_offset_mode"] == "log_w_mis_exact"
    assert cal_a["n_true_invalid_dropped"] == 4
    assert cal_a["n_roots"] == n_b - 4
    assert abs(cal_a["alpha_star"] - 1.0) < 0.15
    assert max(abs(x) for x in cal_a["dep_phys_6d_frozen_scale"]["gamma"]) < 0.25

    # (B) defensive_mis + legacy ratio_only (non-zero log_w_base cancels exactly via lw_mis - lw_base)
    mext_b = _W86CMext(non_zero_base=True)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_b)
    mod_b = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={"score_offset_mode": "ratio_only", "proposal_mode": "defensive_mis"},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_b, object()))
    cal_b = run_calibrate_sb(
        ap.parse_args(
            [
                "calibrate-sb",
                "--bank",
                str(bank_p),
                "--cand-ckpt",
                "c.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "defensive_mis",
                "--k-prop",
                str(k_prop),
            ]
        )
    )
    assert mext_b.mis_saw_w_true is True
    assert cal_b["base_offset_mode"] == "ratio_only"
    assert cal_b["n_true_invalid_dropped"] == 4
    assert cal_b["n_roots"] == n_b - 4
    assert math.isclose(cal_b["alpha_star"], cal_a["alpha_star"], abs_tol=1.0e-10)

    # (C) joint_dfa_lpl + scarcity_seq (`log_w_base_exact`)
    mext_c = _W86CMext(non_zero_base=False)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_c)
    mod_c = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={
            "score_offset_mode": "log_w_base_exact",
            "proposal_mode": "joint_dfa_lpl",
            "joint_dfa_mode": "scarcity_seq",
        },
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_c, object()))
    cal_c = run_calibrate_sb(
        ap.parse_args(
            [
                "calibrate-sb",
                "--bank",
                str(bank_p),
                "--cand-ckpt",
                "c.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--joint-dfa-mode",
                "scarcity_seq",
                "--k-prop",
                str(k_prop),
            ]
        )
    )
    assert mext_c.seq_saw_w_true is True
    assert cal_c["base_offset_mode"] == "log_w_base_exact"
    assert cal_c["n_true_invalid_dropped"] == 2
    assert cal_c["n_roots"] == n_b - 2
    assert abs(cal_c["alpha_star"] - 1.0) < 0.15
