#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::init_ranks() {
    B = cfg.games;
    T = cfg.horizon;
    b = static_cast<Sz>(B);
    t_sz = static_cast<Sz>(T);
    cap_cands = static_cast<U32>(B) * 64U;
    cc = static_cast<Sz>(cap_cands);
    max_forks = (cfg.fork_max_count > 0) ? std::min(B / 2, cfg.fork_max_count) : 0;
    num_forks =
        (cfg.fork_audit_prob > 0.0F && cfg.fork_max_count > 0 && B >= 2 && cfg.fork_horizon >= 1)
        ? std::min(
              max_forks,
              std::max(
                  1,
                  static_cast<int>(std::lround(
                      static_cast<double>(cfg.fork_audit_prob) * static_cast<double>(B * T)
                  ))
              )
          )
        : 0;

    ranks.clear();
    ranks.resize(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)] = std::make_unique<RlRank>();
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        rk.dev = devs[static_cast<Sz>(r)];
        rk.cap_cands = cap_cands;
        rk.tc_t.assign(t_sz, 0);
        rk.ev_t.assign(t_sz, 0);
        rk.base_seed =
            mahcu::lane_seed(mahcu::mix_u64(cfg.seed ^ static_cast<U64>(0xC0FFEE72ULL)), r + 1);
        const U64 start_off = static_cast<U64>(std::max(0, start_gen - 1));
        rk.rng = start_off * 1000ULL;
        rk.reset_epoch = 1ULL + start_off * static_cast<U64>(cfg.horizon + 1);
        ck(cudaStreamCreate(&rk.stream), "ddp rl stream");
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        rk.ecfg = ecfg;
        rk.batch =
            std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, B, rk.base_seed, false);
        rk.batch->reset_with_epoch_async(rk.next_epoch_seed(), rk.stream);

        rk.actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
        if (r == 0) {
            if (has_actor_ckpt) {
                rk.actor.load_safetensors(cfg.init_actor_ckpt, false);
            }
            if (!cfg.init_actor_ema_ckpt.empty()) {
                rk.actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
            }
        }
        if (need_actor_bc) {
            rk.actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
        }
        rk.actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
        rk.privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
        if (r == 0) {
            if (!cfg.init_privq_ckpt.empty()) {
                rk.privq.load_safetensors(cfg.init_privq_ckpt, false);
            } else if (has_actor_ckpt) {
                rk.privq.init_privq_from_actor(rk.actor, rk.stream);
                ck(cudaStreamSynchronize(rk.stream), "ddp init_privq_from_actor");
            }
            if (!cfg.init_privq_ema_ckpt.empty()) {
                rk.privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
            }
        }
        rk.privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);
        rk.use_gh200 = gh200::v72_use_gh200_opt();
        if (rk.use_gh200 && B <= 1024 && T >= 2) {
            std::size_t free_b = 0U;
            std::size_t total_b = 0U;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                rk.pack2_enabled = (free_b >= (std::size_t{16384U} << 20U));
            }
        }
        const int pack_mult = rk.pack2_enabled ? 2 : 1;
        const Sz pack_m = static_cast<Sz>(pack_mult);
        rk.ws_a.allocate(acfg, B * pack_mult, static_cast<int>(cap_cands) * pack_mult);

        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "ddp rl mal");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "ddp rl memset");
        };
        if (cfg.use_muon) {
            rk.opt_a_muon.allocate(rk.actor);
            rk.opt_q_muon.allocate(rk.privq);
        } else {
            mal(rk.am, rk.actor.total_numel);
            mal(rk.av, rk.actor.total_numel);
            mal(rk.agn, 8U);
            mal(rk.anf, 2U);
            mal(rk.qm, rk.privq.total_numel);
            mal(rk.qv, rk.privq.total_numel);
            mal(rk.qgn, 8U);
            mal(rk.qnf, 2U);
            mal(rk.a_wd_mask, rk.actor.total_numel);
            mal(rk.q_wd_mask, rk.privq.total_numel);
            const std::vector<std::uint8_t> h_amask = v72_build_adam_wd_mask(rk.actor);
            const std::vector<std::uint8_t> h_qmask = v72_build_adam_wd_mask(rk.privq);
            ck(cudaMemcpy(rk.a_wd_mask, h_amask.data(), h_amask.size(), cudaMemcpyHostToDevice),
               "ddp h2d awm");
            ck(cudaMemcpy(rk.q_wd_mask, h_qmask.data(), h_qmask.size(), cudaMemcpyHostToDevice),
               "ddp h2d qwm");
        }
        mal(rk.tok71, b * 39U * 64U);
        mal(rk.desc_d, b * static_cast<Sz>(kMaxActV71) * 16U);
        mal(rk.b2_wait_u64, b * 3U);
        mal(rk.b2_danger_u64, b * 3U);
        mal(rk.boot_pub, b * static_cast<Sz>(kV72PublicWireFloats));
        mal(rk.boot_priv, b * static_cast<Sz>(kV72PrivWireFloats));
        mal(rk.boot_ev, b * ev_s);
        mal(rk.boot_evl, b);
        mal(rk.boot_cur_p, b);
        mal(rk.boot_rk4_abs, b * 16U);
        mal(rk.d_tc, 2U);
        mal(rk.acts, b);
        mal(rk.m_pre, b);
        mal(rk.m_post, b);
        mal(rk.tok_pub, t_sz * b * static_cast<Sz>(kV72PublicWireFloats));
        mal(rk.tok_priv, t_sz * b * static_cast<Sz>(kV72PrivWireFloats));
        mal(rk.ev_u32, t_sz * b * ev_s);
        mal(rk.evl, t_sz * b);
        mal(rk.desc_c, t_sz * cc * 16U);
        if (is_v73) {
            constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
            mal(rk.tok_ext, t_sz * b * kExtFloats);
            mal(rk.boot_tok_ext, b * kExtFloats);
            mal(rk.cand_feat_d, b * static_cast<Sz>(kMaxActV71) * kCfCols);
            mal(rk.cand_feat_c, t_sz * cc * kCfCols);
            if (rk.pack2_enabled) {
                mal(rk.pack_cand_feat, cc * 2U * kCfCols);
            }
            if (cfg.unify_trunc_head) {
                mal(rk.boot_cand_feat_c, cc * kCfCols);
            }
        }
        if (use_reading_target) {
            mal(rk.reading_opp, t_sz * b * 3U * static_cast<Sz>(kV73ReadingOppDim));
            mal(rk.reading_tile, t_sz * b * 34U * static_cast<Sz>(kV73ReadingTileDim));
        }
        if (use_cand_target) {
            mal(rk.cand_target_mb, cc * pack_m * static_cast<Sz>(kV73CandTargetDim));
            mal(rk.cand_target_mask_mb, cc * pack_m);
        }
        if (use_actor_qpub) {
            mal(rk.priv_q_rk4_bf16, t_sz * cc * 4U);
            if (rk.pack2_enabled) {
                mal(rk.pack_priv_q_rk4_bf16, cc * 2U * 4U);
            }
            mal(rk.d_q_pub_mb, cc * pack_m * 4U);
        }
        if (use_actor_vh_priv) {
            mal(rk.priv_v_rk4_bf16, t_sz * b * 16U);
            mal(rk.priv_v_hlg_bf16, t_sz * b * static_cast<Sz>(acfg.hl_gauss_bins));
            mal(rk.actor_rk4_blend_mb, b * pack_m * 16U);
        }
        if (use_actor_gpa) {
            mal(rk.actor_gpa_z_f32, rk.actor.total_numel);
            mal(rk.actor_gpa_tmp_f32, rk.actor.total_numel);
        }
        mal(rk.offs, t_sz * b);
        mal(rk.lc, t_sz * b);
        mal(rk.old_lp, t_sz * cc);
        mal(rk.ema_lp, t_sz * cc);
        if (need_bc_kl) {
            mal(rk.bc_lp, t_sz * cc);
        }
        mal(rk.qp, t_sz * cc);
        mal(rk.ch, t_sz * b);
        mal(rk.cw, t_sz * b);
        mal(rk.ve, t_sz * b);
        mal(rk.q_ch, t_sz * b);
        mal(rk.v_rk4_act, t_sz * b * 4U);
        mal(rk.actor_seat, t_sz * b);
        mal(rk.valid_step, t_sz * b);
        mal(rk.round_id, t_sz * b);
        mal(rk.rew4, t_sz * b * 4U);
        mal(rk.ds4_pts, t_sz * b * 4U);
        mal(rk.term_done, t_sz * b);
        mal(rk.kyoku_done, t_sz * b);
        mal(rk.term_rk4_abs, t_sz * b * 4U);
        mal(rk.adv, t_sz * b);
        mal(rk.ret, t_sz * b);
        mal(rk.b1c, t_sz * b * 148U);
        mal(rk.b1r, t_sz * b * 4U);
        mal(rk.b1k, t_sz * b * 37U);
        mal(rk.b2w, t_sz * b * 102U);
        mal(rk.b2d, t_sz * b * 102U);
        mal(rk.rk4_soft, t_sz * b * 16U);
        mal(rk.hlg, t_sz * b);
        mal(rk.hlg_mask, t_sz * b);
        mal(rk.dl_ext, cc * pack_m);
        mal(rk.qt_mb, cc * pack_m);
        mal(rk.qm_mb, cc * pack_m);
        mal(rk.qrk4_t_mb, cc * 4U * pack_m);
        mal(rk.qrk4_m_mb, cc * pack_m);
        if (rk.pack2_enabled) {
            mal(rk.pack_offsets, b * 2U);
            mal(rk.pack_desc, cc * 2U * 16U);
            mal(rk.pack_old_lp, cc * 2U);
            mal(rk.pack_ema_lp, cc * 2U);
            if (need_bc_kl) {
                mal(rk.pack_bc_lp, cc * 2U);
            }
            mal(rk.pack_qp, cc * 2U);
            mal(rk.pack_tmp_lp, cc * 2U);
        }
        mal(rk.rll2, 2U);
        mal(rk.ppod6, 6U);
        mal(rk.reg6, 6U);
        mal(rk.cl7, 7U);
        mal(rk.al7, 7U);
        mal(rk.replay_cl7, 7U);
        mal(rk.critic_ev6, 6U);
        mal(rk.ema_rd2, 2U);
        mal(rk.stage_critic_ev15, 15U);
        mal(rk.cat_ent_stats8, 8U);
        mal(rk.eg_norm_stats3, 3U);
        mal(rk.style7, 7U);
        mal(rk.game4, 4U);
        if (cfg.multi_lambda) {
            mal(rk.lane_lid, b);
            mal(rk.lane_lambda, b * pack_m);
            static constexpr float kLamGrid[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
            std::vector<std::uint8_t> h_lid(b);
            std::vector<float> h_lam(b);
            for (int g = 0; g < B; ++g) {
                const int rem = g & 7;
                const std::uint8_t lid = (rem < 4) ? 2U
                    : (rem == 4)                   ? 0U
                    : (rem == 5)                   ? 1U
                    : (rem == 6)                   ? 3U
                                                   : 4U;
                h_lid[static_cast<Sz>(g)] = lid;
                h_lam[static_cast<Sz>(g)] = kLamGrid[lid];
            }
            ck(cudaMemcpyAsync(rk.lane_lid, h_lid.data(), b, cudaMemcpyHostToDevice, rk.stream),
               "ddp h2d lid");
            ck(cudaMemcpyAsync(
                   rk.lane_lambda,
                   h_lam.data(),
                   b * sizeof(float),
                   cudaMemcpyHostToDevice,
                   rk.stream
               ),
               "ddp h2d lam");
            if (pack_mult > 1) {
                ck(cudaMemcpyAsync(
                       rk.lane_lambda + b,
                       h_lam.data(),
                       b * sizeof(float),
                       cudaMemcpyHostToDevice,
                       rk.stream
                   ),
                   "ddp h2d lam2");
            }
        }
        if (cfg.critic_replay_gens > 0 && cfg.critic_replay_passes > 0) {
            rk.replay_ring.allocate(
                cfg.critic_replay_gens,
                T,
                B,
                cap_cands,
                qcfg.enable_event_gru,
                qcfg.wire_version,
                ev_stride
            );
        }
        if (cfg.tv_critic_slots > 0 && cfg.tv_critic_cap > 0) {
            rk.tv_ring.allocate(
                B,
                T,
                cfg.tv_critic_slots,
                cfg.tv_critic_cap,
                qcfg.enable_event_gru,
                cfg.dist_q_rank4,
                rk.stream,
                qcfg.wire_version,
                ev_stride,
                cfg.tv_batch_size
            );
        }
        const int tv_ws_b = rk.tv_ring.enabled() ? rk.tv_ring.batch_tv : 0;
        const int privq_ws_batch = std::max(B * pack_mult, tv_ws_b);
        const int privq_ws_cands = std::max(static_cast<int>(cap_cands) * pack_mult, tv_ws_b);
        rk.ws_q.allocate(qcfg, privq_ws_batch, privq_ws_cands, false, qboost4_active);
        if (qboost4_active) {
            mal(rk.v_exp4_rel, t_sz * b * 4U);
            mal(rk.q_ch4_rel, t_sz * b * 4U);
            mal(rk.adv_raw, t_sz * b);
            mal(rk.opp_cv_unit, t_sz * b);
            mal(rk.cstar_opp_stats5, 5U);
            ck(cudaMallocHost(&rk.h_cstar_opp5, 5U * sizeof(double)), "ddp pin cstar_opp5");
            ck(cudaEventCreateWithFlags(&rk.cstar_opp_ev, cudaEventDisableTiming),
               "ddp cstar_opp_ev");
            mal(rk.qrk4_opp_t_mb, cc * 12U * pack_m);
            mal(rk.qrk4_opp_m_mb, cc * pack_m);
            if (rk.tv_ring.enabled()) {
                mal(rk.tv_qrk4_opp_mb, static_cast<Sz>(rk.tv_ring.batch_tv) * 12U);
            }
        }
        if (cfg.unify_trunc_head) {
            mal(rk.boot_desc_c, cc * 16U);
            mal(rk.boot_offs, b);
            mal(rk.boot_lc, b);
            mal(rk.boot_beh_lp, cc);
            mal(rk.boot_v_exp_abs, b * 4U);
        }
        if (cfg.adaptive_dr_cstar) {
            mal(rk.cstar_stats8, 8U);
            ck(cudaMallocHost(&rk.h_cstar8, 8U * sizeof(float)), "ddp pin cstar8");
        }
        if (cfg.aivat_in_rl || cfg.imag_deal_m > 0) {
            mal(rk.chance_cv4, t_sz * b * 4U);
            mal(rk.score_wt, t_sz * b);
            mal(rk.aivat_delta_ch, t_sz * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim));
            mal(rk.aivat_w_lag, static_cast<Sz>(kV72Vr2RidgeDim));
            mal(rk.aivat_gram463, static_cast<Sz>(kV72Vr2GramDoubles));
            ck(cudaMallocHost(
                   &rk.h_aivat_gram_pin,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double)
               ),
               "ddp pin vr2 gram");
            ck(cudaMallocHost(&rk.h_aivat_w_pin, static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float)),
               "ddp pin vr2 w");
            ck(cudaEventCreateWithFlags(&rk.aivat_gram_ev, cudaEventDisableTiming), "ddp vr2 ev");
        }
        if (cfg.aivat_in_rl) {
            mal(rk.aivat_states, 4U * b);
            mahcu::aivat_rl_sync_reset_lanes_async(*rk.batch, rk.aivat_states, nullptr, rk.stream);
        }
        if (cfg.imag_deal_m > 0) {
            rk.imag_cap = compute_imag_cap_ddp(B, T);
            const Sz ic = static_cast<Sz>(rk.imag_cap);
            rk.imag_batch = std::make_unique<mahcu::CudaBatch>(
                tables_owner.view,
                ecfg,
                rk.imag_cap,
                mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                false
            );
            rk.imag_batch->reset_with_epoch_async(
                mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                rk.stream
            );
            mal(rk.kd_t, ic);
            mal(rk.kd_g, ic);
            mal(rk.kd_dealer, ic);
            mal(rk.kd_cnt, 1U);
            ck(cudaMallocHost(&rk.h_kd_cnt_pin, sizeof(U32)), "ddp pin kd_cnt");
            mal(rk.imag_tok71, ic * 39U * 64U);
            mal(rk.imag_desc_dense, ic * static_cast<Sz>(kMaxActV71) * 16U);
            mal(rk.imag_tok_pub, ic * static_cast<Sz>(kV72PublicWireFloats));
            mal(rk.imag_tok_priv, ic * static_cast<Sz>(kV72PrivWireFloats));
            if (is_v73) {
                mal(rk.imag_tok_ext, ic * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            }
            mal(rk.imag_v_real, ic * 4U);
            mal(rk.imag_v_sum, ic * 4U);
        }
        const bool ddp_regret_on = cfg.regret_head && cfg.dist_q_rank4;
        if (ddp_regret_on) {
            const Sz tu_cap = static_cast<Sz>(T);
            mal(rk.regret_priv, tu_cap * cc);
            mal(rk.regret_grad_mb, rk.pack2_enabled ? (2U * cc) : cc);
            const float eb =
                cfg.regret_use_for_dr ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F) : 0.0F;
            if (eb > 0.0F && eb < 0.999F) {
                mal(rk.dr_blend_buf, tu_cap * cc);
            }
            if (num_forks > 0) {
                mal(rk.fork_d_a, static_cast<Sz>(num_forks));
                mal(rk.fork_d_b, static_cast<Sz>(num_forks));
            }
        }
        if (num_forks > 0) {
            const Sz f = static_cast<Sz>(num_forks);
            const Sz f2 = 2U * f;
            mahcu::EngineConfig fork_ecfg = ecfg;
            fork_ecfg.crn_round_wall_key = true;
            fork_ecfg.per_seat_draw_queues = true;
            rk.fork_batch = std::make_unique<mahcu::CudaBatch>(
                tables_owner.view,
                fork_ecfg,
                static_cast<int>(f2),
                mahcu::mix_u64(rk.base_seed ^ 0xF02C72ULL),
                false
            );
            mal(rk.fork_keys_b, b);
            mal(rk.fork_src_lane, f);
            mal(rk.fork_src_t, f);
            mal(rk.fork_is_unif, f);
            mal(rk.fork_valid, f);
            mal(rk.fork_alt_idx, f);
            mal(rk.fork_root_seat, f);
            mal(rk.fork_done_2f, f2);
            mal(rk.fork_steps_2f, f2);
            mal(rk.fork_lc, f2);
            mal(rk.fork_cur_p, f2);
            mal(rk.fork_alt_qprob, f);
            mal(rk.fork_c_a, f);
            mal(rk.fork_c_b, f);
            mal(rk.fork_acc_r_2f, f2);
            mal(rk.fork_term_rk4_2f, f2 * 4U);
            mal(rk.fork_boot_rk4, f2 * 16U);
            mal(rk.fork_g_a, f);
            mal(rk.fork_g_b, f);
            mal(rk.fork_rk4_a, f * 4U);
            mal(rk.fork_rk4_b, f * 4U);
            mal(rk.q_pair_grad_mb, rk.pack2_enabled ? (2U * cc) : cc);
            mal(rk.fork_actions_2f, f2);
            mal(rk.fork_desc_c, f2 * 64U * 16U);
            if (is_v73) {
                mal(rk.fork_cand_feat_c, f2 * 64U * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(rk.fork_offs, f2);
            mal(rk.fork_meta_pre, f2);
            mal(rk.fork_meta_post, f2);
        }
        if (!cfg.league_ckpts.empty()) {
            std::vector<std::uint8_t> slot_model;
            if (cfg.league_ckpts.size() == 1U && cfg.league_ckpts[0] == "__synthetic_league__") {
                for (int m = 0; m < 3; ++m) {
                    auto pm = std::make_unique<V72ModelParams>();
                    pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                    rk.league_models.push_back(std::move(pm));
                    slot_model.push_back(static_cast<std::uint8_t>(m));
                }
            } else {
                for (const auto& ckpt : cfg.league_ckpts) {
                    if (ckpt == "__self__") {
                        slot_model.push_back(255U);
                        continue;
                    }
                    if (rk.league_models.size() >= 4U) {
                        continue;
                    }
                    const int m = static_cast<int>(rk.league_models.size());
                    auto pm = std::make_unique<V72ModelParams>();
                    pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                    if (ckpt != "__synthetic__") {
                        pm->load_safetensors(ckpt, false);
                    }
                    rk.league_models.push_back(std::move(pm));
                    slot_model.push_back(static_cast<std::uint8_t>(m));
                }
            }
            if (!rk.league_models.empty()) {
                const std::vector<std::uint8_t> h_osm = v72_build_league_seat_table(
                    B,
                    static_cast<int>(rk.league_models.size()),
                    slot_model,
                    cfg.league_balanced_tables,
                    cfg.league_1v3_frac,
                    cfg.seed ^ (static_cast<U64>(r + 1) * static_cast<U64>(0x9E3779B97F4A7C15ULL)),
                    cfg.league_self_frac
                );
                rk.league_slice_start = std::clamp(v72_league_active_slice_start(h_osm, B), 0, B);
                rk.league_slice_len = B - rk.league_slice_start;
                rk.use_league_slice = (rk.league_slice_start > 0 && rk.league_slice_len >= 256);
                rk.opp_cap_cands = rk.use_league_slice
                    ? static_cast<U32>(std::min<std::uint64_t>(
                          static_cast<std::uint64_t>(cap_cands),
                          static_cast<std::uint64_t>(rk.league_slice_len) *
                              static_cast<std::uint64_t>(125U)
                      ))
                    : cap_cands;
                rk.ws_league = std::make_unique<V72ModelWorkspace>();
                rk.ws_league->allocate(
                    acfg,
                    rk.use_league_slice ? rk.league_slice_len : B,
                    static_cast<int>(rk.opp_cap_cands),
                    true
                );
                mal(rk.opp_seat_model, b * 4U);
                mal(rk.opp_actions_tmp, b);
                mal(rk.opp_ch_tmp, b);
                mal(rk.opp_lp_tmp, cc);
                mal(rk.beh_lp, t_sz * cc);
                mal(rk.hero_mask, t_sz * b);
                mal(rk.hero_cnt_t_dev, t_sz);
                ck(cudaMallocHost(&rk.h_hero_cnt_t, t_sz * sizeof(U32)), "ddp rl pin hero_cnt");
                ck(cudaEventCreateWithFlags(&rk.hero_cnt_ev, cudaEventDisableTiming),
                   "ddp hero_cnt_ev");
                if (rk.use_league_slice) {
                    const Sz occ = static_cast<Sz>(rk.opp_cap_cands);
                    const Sz sl = static_cast<Sz>(rk.league_slice_len);
                    mal(rk.opp_desc_c, occ * 16U);
                    if (is_v73) {
                        mal(rk.opp_cand_feat_c, occ * static_cast<Sz>(kV73CandFeatCols));
                    }
                    mal(rk.opp_offsets, sl);
                    mal(rk.d_tc_opp, 1U);
                    ck(cudaMallocHost(&rk.h_tc_opp_pin, sizeof(U32)), "ddp rl pin tc_opp");
                    ck(cudaEventCreateWithFlags(&rk.league_tc_ev, cudaEventDisableTiming),
                       "ddp league_tc_ev");
                }
                ck(cudaMemcpyAsync(
                       rk.opp_seat_model,
                       h_osm.data(),
                       h_osm.size(),
                       cudaMemcpyHostToDevice,
                       rk.stream
                   ),
                   "ddp h2d osm");
            }
        }
        ck(cudaMallocHost(&rk.h_tc, 2U * sizeof(U32)), "ddp rl pin tc2");
        ck(cudaMallocHost(&rk.h_m16, 56U * sizeof(float)), "ddp rl pin m56");
        ck(cudaMallocHost(&rk.h_u16, 20U * sizeof(U32)), "ddp rl pin u20");
        ck(cudaMallocHost(&rk.h_diag_f64, 34U * sizeof(double)), "ddp rl pin f64");
        if (rk.use_gh200) {
            ck(cudaEventCreateWithFlags(&rk.gh_tc_ev, cudaEventDisableTiming), "ddp gh tc_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_fork_ev, cudaEventDisableTiming), "ddp gh fk_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_tv_ev, cudaEventDisableTiming), "ddp gh tv_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_ep0_ev, cudaEventDisableTiming), "ddp gh ep0_ev");
            ck(cudaEventCreateWithFlags(&rk.gh_kd_cnt_ev, cudaEventDisableTiming),
               "ddp gh kd_cnt_ev");
            ck(cudaMallocHost(&rk.gh_ep0_pin, 6U * sizeof(float)), "ddp gh ep0_pin");
            ck(cudaMallocHost(&rk.gh_tv_pin, 4U * sizeof(U32)), "ddp gh tv_pin");
            ck(cudaMallocHost(&rk.gh_tv_loss_pin, 7U * sizeof(float)), "ddp gh tvl_pin");
            if (num_forks > 0) {
                ck(cudaMallocHost(&rk.gh_fork_u8_pin, static_cast<Sz>(num_forks) * 2U),
                   "ddp gh fku8");
                ck(cudaMallocHost(
                       &rk.gh_fork_f32_pin,
                       static_cast<Sz>(num_forks) * 6U * sizeof(float)
                   ),
                   "ddp gh fkf32");
            }
        }
    });
}

}  // namespace hydra3::v72::ddp
