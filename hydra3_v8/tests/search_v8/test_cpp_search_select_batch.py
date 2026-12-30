from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    ensure_tpu_import_path,
    math,
    np,
    patch,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
)


def test_wave148g_cpp_search_select_batch_wiring_and_parity() -> None:
    """Verify Wave-148G-Py C++ batch halving/final wiring, Mode-B routing, env toggle, & live parity."""
    from hydra3_v8.search_v8_tpu import _select_halving_survivors_np, paired_crn_se_vs_prior_np

    class _MockCppSelectMext:
        """Reference mock implementing the exact Wave-148G nanobind batch signatures."""

        def __init__(self, *, force_sentinel_root: int | None = None) -> None:
            self.halving_calls: list[dict[str, Any]] = []
            self.final_calls: list[dict[str, Any]] = []
            self._force_sentinel_root = force_sentinel_root

        def select_halving_survivors_batch_f64(
            self,
            log_pi: np.ndarray,
            q_acc: np.ndarray,
            weights: np.ndarray,
            surv_in: np.ndarray,
            surv_cnt: np.ndarray,
            k_used: np.ndarray,
            *,
            q_opps_acc: np.ndarray | None = None,
            cv_mean: np.ndarray | None = None,
            cv_worlds: np.ndarray | None = None,
            tau: float = 0.025,
            prior_kl_floor: float = 0.0,
            mp_pikl_leak_weight: float = 0.0,
            margin_gate_tau_m: float = -1.0,
            keep_k: int = 2,
            pin_incumbent: bool = False,
            num_threads: int = 0,
        ) -> tuple[np.ndarray, np.ndarray]:
            assert log_pi.dtype == np.float64 and log_pi.flags.c_contiguous
            assert q_acc.dtype == np.float64 and q_acc.flags.c_contiguous
            assert weights.dtype == np.float64 and weights.flags.c_contiguous
            assert surv_in.dtype == np.int32 and surv_cnt.dtype == np.int32
            assert k_used.dtype == np.int32 and num_threads >= 0
            assert prior_kl_floor == 0.0, "h_lps is already floored; must pass prior_kl_floor=0.0"
            g_cnt, m_max = log_pi.shape
            self.halving_calls.append(
                {
                    "G": g_cnt,
                    "M_max": m_max,
                    "tau": tau,
                    "mp_leak": mp_pikl_leak_weight,
                    "mg_tau": margin_gate_tau_m,
                    "keep_k": keep_k,
                    "pin_incumbent": pin_incumbent,
                    "has_q_opps": q_opps_acc is not None,
                    "has_cv": cv_mean is not None and cv_worlds is not None,
                }
            )
            surv_out = np.full((g_cnt, m_max), -1, dtype=np.int32)
            cnt_out = np.zeros((g_cnt,), dtype=np.int32)
            for i in range(g_cnt):
                ns = int(surv_cnt[i])
                ku = int(k_used[i])
                s = surv_in[i, :ns].copy()
                wc = weights[i, :ku]
                if float(np.sum(wc)) <= 0.0:
                    wc = np.ones((ku,), dtype=np.float64)
                if cv_mean is not None and cv_worlds is not None:
                    ds = select_v8_search_action(
                        log_pi[i, s],
                        q_acc[i, s, :ku],
                        wc,
                        tau,
                        ctrl_bank_mean=cv_mean[i, s],
                        ctrl_worlds=cv_worlds[i, s, :ku],
                    )
                else:
                    ds = select_v8_search_action(log_pi[i, s], q_acc[i, s, :ku], wc, tau)
                qow = None if q_opps_acc is None else q_opps_acc[i][:, s, :ku]
                nxt = _select_halving_survivors_np(
                    s,
                    ds.scores,
                    keep_k,
                    pin_incumbent=pin_incumbent,
                    q_opps_w=qow,
                    w_c=wc if qow is not None else None,
                    mp_pikl_leak_weight=mp_pikl_leak_weight,
                    margin_gate_tau_m=margin_gate_tau_m,
                )
                surv_out[i, : nxt.size] = nxt
                cnt_out[i] = int(nxt.size)
            return surv_out, cnt_out

        def select_final_actions_batch_f64(
            self,
            log_pi: np.ndarray,
            q_acc: np.ndarray,
            weights: np.ndarray,
            surv_in: np.ndarray,
            surv_cnt: np.ndarray,
            k_used: np.ndarray,
            *,
            q_opps_acc: np.ndarray | None = None,
            cv_mean: np.ndarray | None = None,
            cv_worlds: np.ndarray | None = None,
            root_seeds: np.ndarray | None = None,
            tau: float = 0.025,
            prior_kl_floor: float = 0.0,
            mp_pikl_tau: float = 0.0,
            mp_pikl_leak_weight: float = 0.0,
            margin_gate_tau_m: float = -1.0,
            ggse_eps: float = 0.0,
            mp_pikl_deterministic: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            assert log_pi.dtype == np.float64 and q_acc.dtype == np.float64
            assert prior_kl_floor == 0.0 and num_threads >= 0
            g_cnt = int(log_pi.shape[0])
            self.final_calls.append(
                {
                    "G": g_cnt,
                    "tau": tau,
                    "mp_tau": mp_pikl_tau,
                    "mp_leak": mp_pikl_leak_weight,
                    "mg_tau": margin_gate_tau_m,
                    "ggse_eps": ggse_eps,
                    "mp_det": mp_pikl_deterministic,
                    "has_q_opps": q_opps_acc is not None,
                    "has_cv": cv_mean is not None and cv_worlds is not None,
                    "has_seeds": root_seeds is not None,
                }
            )
            pos = np.full((g_cnt,), -1, dtype=np.int32)
            ess = np.zeros((g_cnt,), dtype=np.float64)
            jen = np.zeros((g_cnt,), dtype=np.float64)
            se = np.zeros((g_cnt,), dtype=np.float64)
            kl = np.zeros((g_cnt,), dtype=np.float64)
            lk = np.zeros((g_cnt,), dtype=np.float64)
            blk = np.zeros((g_cnt,), dtype=np.uint8)
            flp = np.zeros((g_cnt,), dtype=np.uint8)
            for i in range(g_cnt):
                if self._force_sentinel_root is not None and i == self._force_sentinel_root:
                    continue
                ns = int(surv_cnt[i])
                ku = int(k_used[i])
                s = surv_in[i, :ns]
                wg = weights[i, :ku]
                inc_m = np.flatnonzero(s == 0)
                inc_loc = int(inc_m[0]) if inc_m.size > 0 else None
                rs_i = (
                    None
                    if (root_seeds is None or (mp_pikl_deterministic and mp_pikl_tau > 0.0))
                    else int(root_seeds[i])
                )
                sel = select_v8_final_action_with_anti_gridlock(
                    log_pi[i, s],
                    q_acc[i, s, :ku],
                    wg,
                    tau,
                    q_opps_worlds=None if q_opps_acc is None else q_opps_acc[i][:, s, :ku],
                    incumbent_idx=inc_loc,
                    mp_pikl_tau=mp_pikl_tau,
                    mp_pikl_leak_weight=mp_pikl_leak_weight,
                    margin_gate_tau_m=margin_gate_tau_m,
                    ggse_eps=ggse_eps,
                    root_seed=rs_i,
                    ctrl_bank_mean=None if cv_mean is None else cv_mean[i, s],
                    ctrl_worlds=None if cv_worlds is None else cv_worlds[i, s, :ku],
                )
                bg = int(s[sel.chosen_m])
                pos[i] = bg
                ess[i] = sel.decision.ess_ratio
                jen[i] = sel.decision.jensen_gap
                se[i] = paired_crn_se_vs_prior_np(
                    q_acc[i, :, :ku],
                    bg,
                    wg,
                    ctrl_worlds_g=None if cv_worlds is None else cv_worlds[i, :, :ku],
                )
                kl[i] = sel.kl_div
                lk[i] = sel.chosen_leakage
                blk[i] = 1 if sel.margin_gate_blocked else 0
                flp[i] = 1 if sel.stoch_flipped else 0
            return {
                "chosen_cand_pos": pos,
                "ess_ratio": ess,
                "jensen_gap": jen,
                "crn_se": se,
                "kl_div": kl,
                "chosen_leakage": lk,
                "margin_blocked": blk,
                "stoch_flipped": flp,
            }

    class _ZeroPlyLeaf4Pool:
        """Immediate-latch pool providing deterministic leaf_util & leaf_util4 (exercises S1->S2)."""

        def __init__(self, *, inject_nan_opp: bool = False) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self._inject_nan_opp = inject_nan_opp

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            lu = np.empty((n_l,), dtype=np.float32)
            lu4 = np.zeros((n_l, 4), dtype=np.float32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                tag = int(sb_w[rl][0])
                for k_i in range(k_w):
                    skw = int(src_kw[rl, k_i])
                    base = 0.08 * math.sin(0.37 * tag + 0.71 * ca + 0.19 * skw) + 0.05 * (ca % 4)
                    idx = p_i * k_w + k_i
                    lu[idx] = np.float32(base)
                    lu4[idx, 0] = np.float32(base)
                    lu4[idx, 1] = np.float32(0.12 * ca + 0.02 * (skw % 5))
                    lu4[idx, 2] = np.float32(-0.04 * ca + 0.01 * (tag % 3))
                    lu4[idx, 3] = np.float32(0.06 * ((ca + 1) % 3))
            if self._inject_nan_opp and n_l > 0:
                lu4[0, 1] = np.float32(np.nan)
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
                "leaf_util4": lu4,
                "root_seat": np.zeros((n_l,), dtype=np.int32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            if not self.slots[sid]:
                return {
                    "active": np.zeros((1,), dtype=np.uint8),
                    "latched": np.ones((1,), dtype=np.uint8),
                    "leaf_util": np.zeros((1,), dtype=np.float32),
                    "leaf_util4": np.zeros((1, 4), dtype=np.float32),
                }
            return self.slots[sid]

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            del sid
            return np.zeros((0,), dtype=np.int32)

    # 1) Mode-B heterogeneous batch (3 jobs x 2 roots = 6 roots, K=32, M=4, seq_halving=True):
    #    Job 0 = god_eq + residual CV, Job 1 = mp_pikl det=True + leakage, Job 2 = margin_gate.
    rng = np.random.default_rng(14807)
    n_h = 6
    k_w = 32
    cfg0 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        prior_kl_floor=-6.0,
    )
    cfg1 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        mp_pikl_tau=0.08,
        mp_pikl_leak_weight=0.25,
        mp_pikl_deterministic=True,
        prior_kl_floor=-6.0,
    )
    cfg2 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        margin_gate_tau_m=0.18,
        ggse_eps=0.0,
        prior_kl_floor=-6.0,
    )
    sb_list = [bytes([10 + g] * 8) for g in range(n_h)]
    aids = np.tile(np.arange(32, dtype=np.int32), (n_h, 1))
    h_cands = [np.array([0, 1, 2, 3], dtype=np.int32) for _ in range(n_h)]
    h_lps = [
        np.log(np.array([0.42, 0.28, 0.18, 0.12], dtype=np.float64) + 0.01 * g) for g in range(n_h)
    ]
    worlds = np.zeros((n_h, k_w, 4, 37), dtype=np.uint8)
    wv_arr = np.ones((n_h, k_w), dtype=np.uint8)
    weights = rng.uniform(0.5, 1.5, size=(n_h, k_w)).astype(np.float64)
    is_s4w = np.zeros((n_h,), dtype=np.bool_)
    copy_ids = np.arange(100, 100 + n_h, dtype=np.int32)
    cv_mean_list: list[np.ndarray | None] = [
        rng.normal(0.0, 0.05, size=(4,)).astype(np.float64),
        rng.normal(0.0, 0.05, size=(4,)).astype(np.float64),
        None,
        None,
        None,
        None,
    ]
    cv_sel_list: list[np.ndarray | None] = [
        rng.normal(0.0, 0.05, size=(4, k_w)).astype(np.float64),
        rng.normal(0.0, 0.05, size=(4, k_w)).astype(np.float64),
        None,
        None,
        None,
        None,
    ]
    r_jids = [0, 0, 1, 1, 2, 2]
    r_cfgs = [cfg0, cfg0, cfg1, cfg1, cfg2, cfg2]
    r_seeds = [91000] * n_h

    def _run_mode_b(
        mext_obj: Any, *, disable_env: bool, inject_nan_opp: bool = False
    ) -> tuple[list[int | None], dict[int, dict[str, Any]], V8SearchEngine]:
        tels = {0: V8SearchTelemetry(), 1: V8SearchTelemetry(), 2: V8SearchTelemetry()}
        eng = V8SearchEngine(
            cfg=cfg0,
            mext=mext_obj,
            eval_pool=object(),
            sp=_ZeroPlyLeaf4Pool(inject_nan_opp=inject_nan_opp),
            root_actor_fn=lambda *_a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32, 64, 128),
            wave_cap=128,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=4,
            telemetry_by_job=tels,
            vc_to_cfg={0: cfg0, 1: cfg1, 2: cfg2},
        )
        try:
            env_patch = {"HYDRA3_DISABLE_CPP_SEARCH_SELECT": "1" if disable_env else "0"}
            with patch.dict("os.environ", env_patch):
                sel = eng._run_hard_roots_rollouts_and_select(
                    sb_list,
                    aids,
                    h_cands,
                    h_lps,
                    worlds,
                    wv_arr,
                    weights,
                    is_s4w,
                    copy_ids,
                    cv_bank_mean=cv_mean_list,
                    cv_sel=cv_sel_list,
                    hero_seats=np.zeros((n_h,), dtype=np.int32),
                    root_steps=np.arange(n_h, dtype=np.int32),
                    root_job_ids=r_jids,
                    root_cfgs=r_cfgs,
                    root_seeds=r_seeds,
                )
        finally:
            eng.close()
        return sel, {k: v.to_dict() for k, v in tels.items()}, eng

    mock_cpp = _MockCppSelectMext()
    sel_cpp, tel_cpp, eng_cpp = _run_mode_b(mock_cpp, disable_env=False)
    sel_py, tel_py, eng_py = _run_mode_b(mock_cpp, disable_env=True)
    assert sel_cpp == sel_py
    assert eng_cpp._cpp_halving_batch_calls == 3 and eng_cpp._cpp_final_select_batch_calls == 3
    assert eng_py._cpp_halving_batch_calls == 0 and eng_py._cpp_final_select_batch_calls == 0
    assert [c["G"] for c in mock_cpp.halving_calls] == [2, 2, 2]
    assert [c["G"] for c in mock_cpp.final_calls] == [2, 2, 2]
    assert all(not c["has_seeds"] for c in mock_cpp.final_calls)
    for jid in (0, 1, 2):
        assert tel_cpp[jid] == tel_py[jid], f"job {jid} telemetry mismatch"
    assert tel_cpp[1]["mp_pikl_roots"] == 2 and tel_cpp[2]["margin_gate_roots"] == 2

    # Verify fail-closed `-1` sentinel from C++ maps to `None` + `world_fallback_roots += 1`.
    mock_sent = _MockCppSelectMext(force_sentinel_root=0)
    sel_sent, tel_sent, _ = _run_mode_b(mock_sent, disable_env=False)
    assert sel_sent[0] is None and sel_sent[2] is None and sel_sent[4] is None
    for jid in (0, 1, 2):
        assert tel_sent[jid]["world_fallback_roots"] == 1

    # Verify Stage-1 halving fails closed with RuntimeError when q_opps_acc contains NaN.
    try:
        _run_mode_b(_MockCppSelectMext(), disable_env=False, inject_nan_opp=True)
        raise AssertionError("expected RuntimeError on non-finite Stage-1 q_opps_acc")
    except RuntimeError as exc:
        assert "non-finite" in str(exc)

    # 2) Gated live `_mahcu_tpu_ext` parity check (<= 1e-11 across all regimes + NaN fail-closed).
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        return
    if not (
        hasattr(mext_live, "select_halving_survivors_batch_f64")
        and hasattr(mext_live, "select_final_actions_batch_f64")
    ):
        return

    rng_l = np.random.default_rng(148071)
    g_l, m_l, k_l = 8, 4, 32
    lp_l = np.ascontiguousarray(rng_l.normal(-1.2, 0.5, size=(g_l, m_l)), dtype=np.float64)
    q_l = np.ascontiguousarray(rng_l.normal(0.0, 0.35, size=(g_l, m_l, k_l)), dtype=np.float64)
    qo_l = np.ascontiguousarray(rng_l.normal(0.0, 0.25, size=(g_l, 3, m_l, k_l)), dtype=np.float64)
    w_l = np.ascontiguousarray(rng_l.uniform(0.4, 1.8, size=(g_l, k_l)), dtype=np.float64)
    cvm_l = np.ascontiguousarray(rng_l.normal(0.0, 0.08, size=(g_l, m_l)), dtype=np.float64)
    cvw_l = np.ascontiguousarray(rng_l.normal(0.0, 0.08, size=(g_l, m_l, k_l)), dtype=np.float64)
    surv_full = np.ascontiguousarray(np.tile(np.arange(m_l, dtype=np.int32), (g_l, 1)))
    cnt_full = np.full((g_l,), m_l, dtype=np.int32)
    ku_h = np.full((g_l,), k_l // 2, dtype=np.int32)
    ku_f = np.full((g_l,), k_l, dtype=np.int32)

    # 2a) Stage-1 halving parity: god_eq+CV, mp_pikl+pin_incumbent, margin_gate+pin_incumbent.
    for h_kw in (
        {"q_opps_acc": None, "cv_mean": cvm_l, "cv_worlds": cvw_l, "pin_incumbent": False},
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "mp_pikl_leak_weight": 0.25,
            "pin_incumbent": True,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "margin_gate_tau_m": 0.12,
            "pin_incumbent": True,
        },
    ):
        s_cpp, c_cpp = mext_live.select_halving_survivors_batch_f64(
            lp_l, q_l, w_l, surv_full, cnt_full, ku_h, tau=0.025, keep_k=2, **h_kw
        )
        s_ref, c_ref = _MockCppSelectMext().select_halving_survivors_batch_f64(
            lp_l, q_l, w_l, surv_full, cnt_full, ku_h, tau=0.025, keep_k=2, **h_kw
        )
        np.testing.assert_array_equal(s_cpp, s_ref)
        np.testing.assert_array_equal(c_cpp, c_ref)

    # 2b) Final selection parity (<= 1e-11): god_eq+CV+partial-NaN, det & stoch anti-gridlock.
    q_pnan = q_l.copy()
    q_pnan[0, 0, k_l // 2 :] = np.nan
    surv_fin_l = surv_full.copy()
    surv_fin_l[0, :2] = [1, 3]
    cnt_fin_l = cnt_full.copy()
    cnt_fin_l[0] = 2
    seeds_l = np.ascontiguousarray(rng_l.integers(0, (1 << 63) - 1, size=(g_l,), dtype=np.uint64))
    for f_kw in (
        {"q_opps_acc": None, "cv_mean": cvm_l, "cv_worlds": cvw_l},
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "mp_pikl_tau": 0.08,
            "mp_pikl_leak_weight": 0.25,
            "mp_pikl_deterministic": True,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "mp_pikl_tau": 0.08,
            "mp_pikl_leak_weight": 0.25,
            "mp_pikl_deterministic": False,
            "ggse_eps": 0.1,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "margin_gate_tau_m": 0.12,
            "ggse_eps": 0.15,
        },
        {
            "q_opps_acc": None,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "ggse_eps": 0.2,
        },
    ):
        r_cpp = mext_live.select_final_actions_batch_f64(
            lp_l, q_pnan, w_l, surv_fin_l, cnt_fin_l, ku_f, tau=0.025, **f_kw
        )
        r_ref = _MockCppSelectMext().select_final_actions_batch_f64(
            lp_l, q_pnan, w_l, surv_fin_l, cnt_fin_l, ku_f, tau=0.025, **f_kw
        )
        np.testing.assert_array_equal(r_cpp["chosen_cand_pos"], r_ref["chosen_cand_pos"])
        np.testing.assert_array_equal(r_cpp["margin_blocked"], r_ref["margin_blocked"])
        np.testing.assert_array_equal(r_cpp["stoch_flipped"], r_ref["stoch_flipped"])
        for k_m in ("ess_ratio", "jensen_gap", "crn_se", "kl_div", "chosen_leakage"):
            np.testing.assert_allclose(r_cpp[k_m], r_ref[k_m], rtol=1.0e-11, atol=1.0e-11)

    # 2c) NaN fail-closed check in live C++.
    q_nan = q_l.copy()
    q_nan[1, 2, 0] = np.nan
    r_nan = mext_live.select_final_actions_batch_f64(
        lp_l, q_nan, w_l, surv_full, cnt_full, ku_f, tau=0.025
    )
    assert int(r_nan["chosen_cand_pos"][1]) == -1 and int(r_nan["chosen_cand_pos"][0]) >= 0
