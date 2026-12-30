from __future__ import annotations

from ._wave52_sol_jax_utils import Any, Hydra3TpuTrainer, V72RlConfig, _put_one, jax, jnp, np, os
from ._wave52_sol_kpipe_parity import _fast_cfgs, _make_lean_raw_k_slices, make_initial_train_state
from ._wave52_sol_parity_compact_partition_and_staging import _LegacyFlatPoolProxy, _put_tuple
from ._wave52_sol_parity_config_and_kernel_utils import TerminalVerifiedRing, init_model_params
from ._wave52_sol_parity_trainer_utils import _build_raw_k_slot_views, _flat_raw_k_split_bounds


def test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity() -> None:
    """Verify 0.00e+00 bit-exact parity of Wave-53A fused C++ pack+stage, split-BF16, & TV uniform."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[SKIP] test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity (_mahcu_tpu_ext unavailable)"
        )
        return

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    K_stage = 4
    T = 16
    wire_v = 7
    bf16_np = np.dtype(jnp.bfloat16)

    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v, readout_mode="edit_scorer")
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5301)
    qp = init_model_params(q_cfg, seed=5302)
    opp0 = init_model_params(a_cfg, seed=5303)
    opp1 = init_model_params(a_cfg, seed=5304)
    opp2 = init_model_params(a_cfg, seed=5305)

    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=8, device=dev, seed=5306, auto_warmup_compile=False
    )
    try:
        # 1. Direct kernel parity: split-BF16 rollout unpack vs legacy u32 (1-opp AND 3-opp).
        pool_k = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5310,
            wire_version=wire_v,
        )
        part_sl = mext.flat_part_slices(tr._b_hero, tr._b_opp, wire_v)
        part4_sl = mext.flat_part4_slices(
            tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3, wire_v
        )
        fn_1_u32 = tr._get_rollout_step_league_flat_u32_fn(part_sl)
        fn_1_sp = tr._get_rollout_step_league_flat_split_bf16_fn(part_sl)
        fn_3_u32 = tr._get_rollout_step_league_3opp_flat_u32_fn(part4_sl)
        fn_3_sp = tr._get_rollout_step_league_3opp_flat_split_bf16_fn(part4_sl)
        a_inf = tr._with_actor_infer(ap, cache_kind="actor")
        o0_inf = tr._with_actor_infer(opp0, cache_kind="opp0_f")
        o1_inf = tr._with_actor_infer(opp1, cache_kind="opp1_f")
        o2_inf = tr._with_actor_infer(opp2, cache_kind="opp2_f")
        rk = jax.random.key(5311)

        is_frz = np.zeros((Bc,), dtype=np.bool_)
        is_frz[1::6] = True
        comb_sp = np.empty((Bc,), dtype=np.int32)
        bf16_1_u16, tail_1_u32, nm1, nn1, ovf1, _, _ = pool_k.pack_and_stage_flat_split(
            0, is_frz, tr._b_hero, tr._b_opp, stage_buf_slot=-1, comb_out=comb_sp
        )
        flat_1_u32, nm1_r, nn1_r, ovf1_r, maj_g, min_g = pool_k.pack_rollout_step_flat_u32(
            0, is_frz, tr._b_hero, tr._b_opp
        )
        assert (not ovf1) and (not ovf1_r) and (nm1 == nm1_r) and (nn1 == nn1_r)
        comb_ref = np.empty((Bc,), dtype=np.int32)
        comb_ref[maj_g[:nm1_r]] = np.arange(nm1_r, dtype=np.int32)
        comb_ref[min_g[:nn1_r]] = np.arange(nn1_r, dtype=np.int32) + tr._b_hero
        assert np.array_equal(comb_sp, comb_ref), "1-opp comb_out mismatch"

        _, ch_1_u32, lp_1_u32 = fn_1_u32(
            a_inf, o0_inf, _put_one(flat_1_u32, tr._sharding, is_cpu=True), rk, tr._temp_one_d
        )
        b1_d, t1_d = _put_tuple((bf16_1_u16.view(bf16_np), tail_1_u32), tr._sharding, is_cpu=True)
        _, ch_1_sp, lp_1_sp = fn_1_sp(a_inf, o0_inf, b1_d, t1_d, rk, tr._temp_one_d)
        assert np.array_equal(np.asarray(ch_1_sp), np.asarray(ch_1_u32)), "1-opp split ch mismatch"
        lp1_err = float(np.max(np.abs(np.asarray(lp_1_sp) - np.asarray(lp_1_u32))))
        assert lp1_err == 0.0, f"1-opp split logp diff={lp1_err}"

        bid4 = np.zeros((Bc,), dtype=np.uint8)
        bid4[0:10] = 1
        bid4[10:20] = 2
        bid4[20:30] = 3
        comb4_sp = np.empty((Bc,), dtype=np.int32)
        bf16_4_u16, tail_4_u32, c4_sp, ovf4_sp, *_ = pool_k.pack_and_stage_flat_3opp_split(
            0,
            bid4,
            tr._b_hero_3,
            tr._b_opp_3,
            tr._b_opp_3,
            tr._b_opp_3,
            stage_buf_slot=-1,
            comb_out=comb4_sp,
        )
        flat_4_u32, c4_r, ovf4_r, g0, g1, g2, g3 = pool_k.pack_rollout_step_flat_3opp_u32(
            0, bid4, tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3
        )
        assert (not ovf4_sp) and (not ovf4_r) and np.array_equal(c4_sp, c4_r)
        comb4_ref = np.zeros((Bc,), dtype=np.int32)
        bh3, bo3 = tr._b_hero_3, tr._b_opp_3
        comb4_ref[g0[: int(c4_r[0])]] = np.arange(int(c4_r[0]), dtype=np.int32)
        comb4_ref[g1[: int(c4_r[1])]] = np.arange(int(c4_r[1]), dtype=np.int32) + bh3
        comb4_ref[g2[: int(c4_r[2])]] = np.arange(int(c4_r[2]), dtype=np.int32) + bh3 + bo3
        comb4_ref[g3[: int(c4_r[3])]] = np.arange(int(c4_r[3]), dtype=np.int32) + bh3 + 2 * bo3
        assert np.array_equal(comb4_sp, comb4_ref), "3-opp comb_out mismatch"

        _, ch_3_u32, lp_3_u32 = fn_3_u32(
            a_inf,
            o0_inf,
            o1_inf,
            o2_inf,
            _put_one(flat_4_u32, tr._sharding, is_cpu=True),
            rk,
            tr._temp_one_d,
        )
        b4_d, t4_d = _put_tuple((bf16_4_u16.view(bf16_np), tail_4_u32), tr._sharding, is_cpu=True)
        _, ch_3_sp, lp_3_sp = fn_3_sp(a_inf, o0_inf, o1_inf, o2_inf, b4_d, t4_d, rk, tr._temp_one_d)
        assert np.array_equal(np.asarray(ch_3_sp), np.asarray(ch_3_u32)), "3-opp split ch mismatch"
        lp3_err = float(np.max(np.abs(np.asarray(lp_3_sp) - np.asarray(lp_3_u32))))
        assert lp3_err == 0.0, f"3-opp split logp diff={lp3_err}"

        # 2. Direct fused pack+stage vs legacy Python _stage_tick_bg_flat + TV uniform_into parity
        #    across Bc=128, C=2, K_stage=4, T=16 (4 chunks/cohort = 2 slot reuse cycles) on real games!
        raw_sl = mext.flat_raw_k_slices(K_stage, Bc, wire_v)
        can_lean, eff_lean_sl, lean_end = _make_lean_raw_k_slices(raw_sl, K_stage * Bc)
        assert can_lean
        can_sp_rk, _, _, _, _, s_tail_rk = _flat_raw_k_split_bounds(eff_lean_sl, K_stage * Bc)
        assert can_sp_rk
        tv_u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

        for lean_mode in (True, False):
            sl_use = eff_lean_sl if lean_mode else raw_sl
            pool_new = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5320 + int(lean_mode),
                wire_version=wire_v,
            )
            pool_ref = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5320 + int(lean_mode),
                wire_version=wire_v,
            )
            pool_new.init_raw_k_staging(K_stage, 2 * C)
            pool_ref.init_raw_k_staging(K_stage, 2 * C)
            ref_slot_views = [
                (
                    pool_ref.get_raw_k_flat_u32(si),
                    _build_raw_k_slot_views(
                        pool_ref.get_raw_k_flat_u32(si),
                        sl_use,
                        K_stage,
                        Bc,
                        wire_version=wire_v,
                        skip_belief_targets=lean_mode,
                    ),
                )
                for si in range(2 * C)
            ]
            ring_cpp = TerminalVerifiedRing(
                C,
                Bc,
                tv_u4,
                slots_per_lane=8,
                capacity=4096,
                unif_eval_cap=1024,
                seed=5330,
                p_calib=0.35,
                c_tv=0.35,
                wire_version=wire_v,
                uniform_train=True,
            )
            ring_ref = TerminalVerifiedRing(
                C,
                Bc,
                tv_u4,
                slots_per_lane=8,
                capacity=4096,
                unif_eval_cap=1024,
                seed=5330,
                p_calib=0.35,
                c_tv=0.35,
                wire_version=wire_v,
                uniform_train=True,
            )
            rng_sim = np.random.default_rng(5340 + int(lean_mode))
            bc_ar = np.arange(Bc, dtype=np.int32)
            chunks_checked = 0
            tv_rows_checked = 0

            for t_i in range(T):
                k_slot = t_i % K_stage
                p_idx = t_i // K_stage
                slot_bit = p_idx & 1
                for c in range(C):
                    buf_slot = c * 2 + slot_bit
                    # Include a forced pack-overflow tick at (t_i=5, c=1) to verify overflow staging!
                    if t_i == 5 and c == 1:
                        use_min = np.zeros((Bc,), dtype=np.bool_)
                        use_min[0:2] = True
                    else:
                        use_min = rng_sim.random(Bc) < 0.20

                    comb_n = np.empty((Bc,), dtype=np.int32)
                    _, _, nm_n, nn_n, ovf_n, _, _ = pool_new.pack_and_stage_flat_split(
                        c,
                        use_min,
                        tr._b_hero,
                        tr._b_opp,
                        stage_buf_slot=buf_slot,
                        stage_k_slot=k_slot,
                        stage_k_steps=K_stage,
                        skip_belief_targets=lean_mode,
                        comb_out=comb_n,
                    )
                    _, nm_r, nn_r, ovf_r, mg_r, ng_r = pool_ref.pack_rollout_step_flat_u32(
                        c, use_min, tr._b_hero, tr._b_opp
                    )
                    assert (ovf_n == ovf_r) and (nm_n == nm_r) and (nn_n == nn_r)
                    if not ovf_n:
                        comb_r = np.empty((Bc,), dtype=np.int32)
                        if nm_r > 0:
                            comb_r[mg_r[:nm_r]] = np.arange(nm_r, dtype=np.int32)
                        if nn_r > 0:
                            comb_r[ng_r[:nn_r]] = np.arange(nn_r, dtype=np.int32) + tr._b_hero
                        assert np.array_equal(comb_n, comb_r), f"comb mismatch at t={t_i}, c={c}"
                    else:
                        assert t_i == 5 and c == 1

                    # Legacy Python _stage_tick_bg_flat copy into ref_slot_views[buf_slot]
                    v_r = pool_ref.views(c)
                    raw_r_u32, dst_r = ref_slot_views[buf_slot]
                    np.copyto(dst_r[0][k_slot], v_r["tok_pub_pad128_u16"])
                    np.copyto(dst_r[1][k_slot], v_r["priv_extra_u16"])
                    np.copyto(dst_r[2][k_slot], v_r["events_u32"])
                    np.copyto(dst_r[3][k_slot], np.asarray(v_r["event_lens"], dtype=np.int32))
                    np.copyto(dst_r[4][k_slot], v_r["desc_bk"])
                    np.copyto(dst_r[5][k_slot], np.asarray(v_r["legal_counts"], dtype=np.int32))
                    if not lean_mode:
                        np.copyto(dst_r[6][k_slot], v_r["b1_cd1_u8"])
                        np.copyto(
                            dst_r[7][k_slot], v_r["b2_wait_u64"].view(np.uint32).reshape(Bc, 6)
                        )
                        np.copyto(
                            dst_r[8][k_slot], v_r["b2_danger_u64"].view(np.uint32).reshape(Bc, 6)
                        )
                    np.copyto(dst_r[9][k_slot], np.asarray(v_r["actor_seat"], dtype=np.int32))
                    np.copyto(dst_r[10][k_slot], v_r["tok_ext_u16"])
                    np.copyto(dst_r[11][k_slot], v_r["cand_feat_u16"])

                    if k_slot == K_stage - 1:
                        got_bf16_u16, got_tail = pool_new.get_raw_k_split_u16_u32(
                            buf_slot, lean=lean_mode
                        )
                        exp_bf16_u16 = raw_r_u32[:s_tail_rk].view(np.uint16)
                        exp_tail = (
                            raw_r_u32[s_tail_rk:lean_end] if lean_mode else raw_r_u32[s_tail_rk:]
                        )
                        assert np.array_equal(got_bf16_u16, exp_bf16_u16), (
                            f"raw_k bf16 mismatch lean={lean_mode} c={c} p={p_idx}"
                        )
                        assert np.array_equal(got_tail, exp_tail), (
                            f"raw_k tail mismatch lean={lean_mode} c={c} p={p_idx}"
                        )
                        chunks_checked += 1

                    # Deterministic action + TV uniform_into vs legacy NumPy capture parity
                    lcs = np.asarray(v_r["legal_counts"], dtype=np.int32)
                    ch_loc = (rng_sim.integers(0, 32, size=(Bc,), dtype=np.int32)) % np.maximum(
                        lcs, 1
                    )
                    hero_m = ~use_min
                    tv_seed = int(rng_sim.integers(1, (1 << 62) - 1))
                    n_sel_cpp = ring_cpp.capture_uniform_cpp_into(
                        pool_new, c, ch_loc, hero_mask=hero_m, step_seed=tv_seed
                    )
                    if n_sel_cpp > 0:
                        assert ring_cpp._cpp_tv_weight is not None
                        assert np.all(ring_cpp._cpp_tv_weight[:n_sel_cpp] == np.float32(1.0))
                    tv_idx_ref = pool_ref.select_tv_capture(
                        c,
                        ring_ref.c_tv,
                        ring_ref.p_calib,
                        ring_ref.crn_group,
                        ring_ref.L,
                        tv_seed,
                        hero_m,
                        uniform_train=True,
                    )
                    assert n_sel_cpp == int(tv_idx_ref.size)
                    if tv_idx_ref.size > 0:
                        ring_ref.store_captured_rows(
                            c,
                            tv_idx_ref,
                            v_r["tok_pub_u16"][tv_idx_ref],
                            v_r["priv_extra_u16"][tv_idx_ref],
                            v_r["events_u32"][tv_idx_ref],
                            np.asarray(v_r["event_lens"][tv_idx_ref], dtype=np.int32),
                            v_r["desc_bk"][tv_idx_ref, ch_loc[tv_idx_ref]],
                            np.asarray(v_r["actor_seat"][tv_idx_ref], dtype=np.int8),
                            v_r["tok_ext_u16"][tv_idx_ref],
                            v_r["cand_feat_u16"][tv_idx_ref, ch_loc[tv_idx_ref]],
                        )
                        tv_rows_checked += n_sel_cpp

                    act_ids = np.asarray(v_r["cand_action_id_bk"][bc_ar, ch_loc], dtype=np.int32)
                    pool_new.step_and_encode(c, act_ids, True, True, skip_compact=True)
                    pool_ref.step_and_encode(c, act_ids, True, True, skip_compact=True)

                    v_after = pool_new.views(c)
                    td_a = np.asarray(v_after["term_done"], dtype=np.bool_)
                    rk4_a = np.asarray(v_after["term_rank4"], dtype=np.int32)
                    if bool(np.any(td_a)):
                        c_cpp = ring_cpp.commit_terminals(c, td_a, rk4_a)
                        c_ref = ring_ref.commit_terminals(c, td_a, rk4_a)
                        assert c_cpp == c_ref

            assert chunks_checked == C * (T // K_stage)
            assert tv_rows_checked > 0
            # Force-commit all remaining pending lanes with synthetic ranks to compare every byte!
            all_done = np.ones((Bc,), dtype=np.bool_)
            synth_rk4 = np.broadcast_to(np.array([0, 1, 2, 3], dtype=np.int32), (Bc, 4)).copy()
            for c in range(C):
                assert ring_cpp.commit_terminals(
                    c, all_done, synth_rk4
                ) == ring_ref.commit_terminals(c, all_done, synth_rk4)
            assert ring_cpp.v_fill == ring_ref.v_fill and ring_cpp.v_fill > 0
            assert ring_cpp.u_fill == ring_ref.u_fill and ring_cpp.u_fill > 0
            vf = ring_cpp.v_fill
            uf = ring_cpp.u_fill
            for attr in (
                "v_tok_pub",
                "v_priv_ex",
                "v_events",
                "v_ev_lens",
                "v_ch_desc",
                "v_ret",
                "v_rk4",
                "v_tok_ext",
                "v_ch_cf",
            ):
                assert np.array_equal(getattr(ring_cpp, attr)[:vf], getattr(ring_ref, attr)[:vf]), (
                    f"TV train ring mismatch on {attr}"
                )
            for attr in (
                "u_tok_pub",
                "u_priv_ex",
                "u_events",
                "u_ev_lens",
                "u_ch_desc",
                "u_ret",
                "u_rk4",
                "u_tok_ext",
                "u_ch_cf",
            ):
                assert np.array_equal(getattr(ring_cpp, attr)[:uf], getattr(ring_ref, attr)[:uf]), (
                    f"TV calib ring mismatch on {attr}"
                )

        # 3. Full end-to-end Hydra3TpuTrainer.run_generation parity on real MahCuTpuPool:
        #    wired Wave-53A C++ fused pack+stage + split-BF16 vs legacy Python _stage_tick_bg_flat.
        st_fast = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5350, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_leg = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5350, device=dev, use_muon=False, opt_mode="adamw"
        )
        pool_fast = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5351,
            wire_version=wire_v,
        )
        pool_leg = _LegacyFlatPoolProxy(
            mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5351,
                wire_version=wire_v,
            )
        )
        st_out_f, m_f = tr.run_generation(st_fast, pool_fast, gen=1, league_opp=opp0)
        assert tr._last_gen_used_cpp_fused_pack_stage is True
        assert tr._last_gen_used_split_flat_rollout is True
        assert m_f["nonfinite"] == 0.0

        tr._seat_hero_mask = None
        tr._seat_opp_slot = None
        tr._league_rng = np.random.default_rng(tr.seed + 31337)
        tr._league_was_active = False
        tr._cohort_palette = [(0, 0, 0) for _ in range(C)]
        tr._cohort_cur_opp_slot = [0] * C
        tr.actor_opt_steps = 0
        tr.critic_opt_steps = 0
        tr.total_decisions = 0
        tr.hanchans_total = 0
        tr.kyokus_total = 0
        st_out_l, m_l = tr.run_generation(st_leg, pool_leg, gen=1, league_opp=opp0)
        assert tr._last_gen_used_cpp_fused_pack_stage is False
        assert tr._last_gen_used_split_flat_rollout is False
        assert m_l["nonfinite"] == 0.0

        max_actor_d = max(
            float(jnp.max(jnp.abs(st_out_f.actor[k] - st_out_l.actor[k]))) for k in st_out_f.actor
        )
        max_privq_d = max(
            float(jnp.max(jnp.abs(st_out_f.privq[k] - st_out_l.privq[k]))) for k in st_out_f.privq
        )
        assert max_actor_d == 0.0, f"End-to-end Wave-53A actor diff={max_actor_d}"
        assert max_privq_d == 0.0, f"End-to-end Wave-53A privq diff={max_privq_d}"

        # 3b. End-to-end 3-opp (league_pool=[opp0, opp1, opp2]) bit-exact parity on real pool.
        st_3f = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5355, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_3l = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5355, device=dev, use_muon=False, opt_mode="adamw"
        )
        pool_3f = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5356,
            wire_version=wire_v,
        )
        pool_3l = _LegacyFlatPoolProxy(
            mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5356,
                wire_version=wire_v,
            )
        )
        st_3f_out: Any = None
        st_3l_out: Any = None
        for cur_st, cur_pool, expect_fast in (
            (st_3f, pool_3f, True),
            (st_3l, pool_3l, False),
        ):
            tr._seat_hero_mask = None
            tr._seat_opp_slot = None
            tr._league_rng = np.random.default_rng(tr.seed + 31337)
            tr._league_was_active = False
            tr._cohort_palette = [(0, 0, 0) for _ in range(C)]
            tr._cohort_cur_opp_slot = [0] * C
            tr.actor_opt_steps = 0
            tr.critic_opt_steps = 0
            tr.total_decisions = 0
            tr.hanchans_total = 0
            tr.kyokus_total = 0
            out_s, m_s = tr.run_generation(cur_st, cur_pool, gen=1, league_pool=[opp0, opp1, opp2])
            assert tr._last_gen_used_cpp_fused_pack_stage is expect_fast
            assert tr._last_gen_used_split_flat_rollout is expect_fast
            assert m_s["nonfinite"] == 0.0
            if expect_fast:
                st_3f_out = out_s
            else:
                st_3l_out = out_s
        assert st_3f_out is not None and st_3l_out is not None
        max_actor_3d = max(
            float(jnp.max(jnp.abs(st_3f_out.actor[k] - st_3l_out.actor[k])))
            for k in st_3f_out.actor
        )
        max_privq_3d = max(
            float(jnp.max(jnp.abs(st_3f_out.privq[k] - st_3l_out.privq[k])))
            for k in st_3f_out.privq
        )
        assert max_actor_3d == 0.0, f"End-to-end 3-opp Wave-53A actor diff={max_actor_3d}"
        assert max_privq_3d == 0.0, f"End-to-end 3-opp Wave-53A privq diff={max_privq_3d}"

        # 4. End-to-end 3-opp + tv_uniform_train=True + warmup_compile(use_flat_rollout_split=True).
        rl_cfg_tv = V72RlConfig(
            gens=1,
            batch_per_cohort=Bc,
            num_cohorts=C,
            horizon=T,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_ema_beta=0.04,
            b1_weight=0.0,
            b2_weight=0.0,
            skip_actor_value_head=True,
            tv_critic_slots=4,
            tv_critic_cap=1024,
            tv_batch_size=32,
            tv_min_fill=32,
            tv_uniform_train=True,
            tv_c_train=0.30,
            tv_p_calib=0.30,
            fork_max_count=0,
            critic_replay_gens=0,
            league_table_mix=(0.60, 0.25, 0.05, 0.10),
        )
        tr_tv = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg_tv, pack_steps=8, device=dev, seed=5360, auto_warmup_compile=False
        )
        try:
            st_tv = make_initial_train_state(
                ap, qp, a_cfg, q_cfg, seed=5361, device=dev, use_muon=False, opt_mode="adamw"
            )
            pool_tv = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5362,
                wire_version=wire_v,
            )
            st_tv_out, m_tv = tr_tv.run_generation(
                st_tv, pool_tv, gen=1, league_pool=[opp0, opp1, opp2]
            )
            assert tr_tv._last_gen_used_cpp_fused_pack_stage is True
            assert tr_tv._last_gen_used_split_flat_rollout is True
            assert tr_tv._last_gen_used_cpp_tv_uniform_into is True
            assert m_tv["nonfinite"] == 0.0
            assert tr_tv._tv_ring is not None
            assert (tr_tv._tv_ring.pending_count() + tr_tv._tv_ring.verified_total) > 0

            orig_strag = tr_tv._b_strag
            tr_tv._b_strag = 0
            try:
                timings_sp = tr_tv.warmup_compile(
                    st_tv_out,
                    league_opp=opp0,
                    use_host_partition=True,
                    use_flat_rollout=True,
                    use_flat_raw_k=True,
                    flat_part_slices_fn=mext.flat_part_slices,
                    flat_part4_slices_fn=mext.flat_part4_slices,
                    flat_raw_k_slices_fn=mext.flat_raw_k_slices,
                    has_raw_k_slot_views=True,
                    use_flat_rollout_split=True,
                    force_on_cpu=True,
                )
            finally:
                tr_tv._b_strag = orig_strag
            assert "compile_rollout_league_flat_split_bf16_s" in timings_sp
            assert "compile_rollout_league_3opp_flat_split_bf16_s" in timings_sp
        finally:
            tr_tv.close()

        print(
            "[PASS] test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity "
            f"(1opp_lp={lp1_err:.2e}, 3opp_lp={lp3_err:.2e}, "
            f"e2e_1opp={max_actor_d:.2e}/{max_privq_d:.2e}, "
            f"e2e_3opp={max_actor_3d:.2e}/{max_privq_3d:.2e}, "
            f"tv_rows={tv_rows_checked})"
        )
    finally:
        tr.close()
