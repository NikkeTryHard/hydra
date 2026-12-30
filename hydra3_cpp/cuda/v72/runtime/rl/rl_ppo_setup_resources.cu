#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::pack_pair_offsets(int b_sz, U32 tc0_v, const U32* o0, const U32* o1, U32* o_out) {
    if (use_sm120) {
        sm120::launch_v72_sm120_pack_pair_offsets({b_sz, tc0_v}, {o0, o1, o_out}, stream);
    } else {
        gh200::launch_v72_gh200_pack_pair_offsets({b_sz, tc0_v}, {o0, o1, o_out}, stream);
    }
}

void RlPpoRun::pack_pair_cands(
    U32 tc0_v,
    U32 tc1_v,
    const std::int8_t* d0,
    const std::int8_t* d1,
    std::int8_t* dout,
    const float* old0,
    const float* old1,
    float* old_out,
    const float* ema0,
    const float* ema1,
    float* ema_out,
    const float* bc0,
    const float* bc1,
    float* bc_out,
    const float* qp0,
    const float* qp1,
    float* qp_out
) {
    if (use_sm120) {
        sm120::launch_v72_sm120_pack_pair_cands(
            {tc0_v, tc1_v},
            {d0,
             d1,
             dout,
             old0,
             old1,
             old_out,
             ema0,
             ema1,
             ema_out,
             bc0,
             bc1,
             bc_out,
             qp0,
             qp1,
             qp_out},
            stream
        );
    } else {
        gh200::launch_v72_gh200_pack_pair_cands(
            {tc0_v, tc1_v},
            {d0,
             d1,
             dout,
             old0,
             old1,
             old_out,
             ema0,
             ema1,
             ema_out,
             bc0,
             bc1,
             bc_out,
             qp0,
             qp1,
             qp_out},
            stream
        );
    }
}

void RlPpoRun::unpack_pair_f32(U32 tc0_v, U32 tc1_v, const float* src, float* d0, float* d1) {
    if (use_sm120) {
        sm120::launch_v72_sm120_unpack_pair_f32({tc0_v, tc1_v}, src, d0, d1, stream);
    } else {
        gh200::launch_v72_gh200_unpack_pair_f32({tc0_v, tc1_v}, src, d0, d1, stream);
    }
}

void RlPpoRun::setup_resources() {
    B = cfg.games;
    T = cfg.horizon;
    cap_cands = B * 64;
    use_sm120 = sm120::v72_use_sm120_opt();
    use_gh200 = gh200::v72_use_gh200_opt();
    // Keep packed batch inside RTX 5070's 48 MB L2 cache sweet spot (B_eff <= 192 -> ffn_gu+act <= 46 MB!).
    // Above B=96, K=2 packing evicts ffn_gu/qgkv out of L2 and slows every memory-bound kernel by 15-45%.
    // On GH200 (132 SMs, 4.8 TB/s HBM3e, 97.9 GB), pack K=2 up to B=1024 (B_eff<=2048) to saturate
    // Hopper WGMMA with minimal split-K and double active CTAs on Event-GRU/PMA-4/EditScorer.
    pack2_enabled = false;
    if ((use_sm120 && B <= 96 && T >= 2) || (use_gh200 && B <= 1024 && T >= 2)) {
        std::size_t free_b = 0U;
        std::size_t total_b = 0U;
        const std::size_t min_free =
            use_gh200 ? (std::size_t{16384U} << 20U) : (std::size_t{2048U} << 20U);
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            pack2_enabled = (free_b >= min_free);
        }
    }
    pack_mult = pack2_enabled ? 2 : 1;
    ws_actor.allocate(acfg, B * pack_mult, cap_cands * pack_mult);

    if (cfg.use_muon) {
        opt_actor_muon.allocate(actor);
        opt_privq_muon.allocate(privq);
    } else {
        opt_actor.allocate(actor);
        opt_privq.allocate(privq);
    }
    actor_gn_base = cfg.use_muon ? opt_actor_muon.grad_norm_sq_dev : opt_actor.grad_norm_sq4;
    actor_nf_ptr = (cfg.use_muon ? opt_actor_muon.nonfinite_dev : opt_actor.nonfinite) + 1;
    privq_gn_base = cfg.use_muon ? opt_privq_muon.grad_norm_sq_dev : opt_privq.grad_norm_sq4;
    privq_nf_ptr = (cfg.use_muon ? opt_privq_muon.nonfinite_dev : opt_privq.nonfinite) + 1;

    r_accum = std::max(1, cfg.rollout_accum);
    if (r_accum > 1 && cfg.ppo_epochs > 1) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: rollout_accum > 1 requires ppo_epochs == 1"
        );
    }

    rb.allocate(
        T,
        B,
        pack_mult,
        need_bc_kl,
        ev_stride,
        is_v73,
        use_reading_target,
        use_cand_target,
        use_actor_qpub,
        use_actor_vh_priv,
        acfg.hl_gauss_bins
    );
    if (cfg.critic_replay_gens > 0 && cfg.critic_replay_passes > 0) {
        replay_ring.allocate(
            cfg.critic_replay_gens,
            T,
            B,
            static_cast<U32>(cap_cands),
            qcfg.enable_event_gru,
            qcfg.wire_version,
            ev_stride
        );
    }
    const int max_forks = (cfg.fork_max_count > 0) ? std::min(B / 2, cfg.fork_max_count) : 0;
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
    if (num_forks > 0) {
        rb.allocate_forks(num_forks, B);
        mahcu::EngineConfig fork_ecfg = ecfg;
        fork_ecfg.crn_round_wall_key = true;
        fork_ecfg.per_seat_draw_queues = true;
        fork_batch = std::make_unique<mahcu::CudaBatch>(
            tables_owner.view,
            fork_ecfg,
            2 * num_forks,
            cfg.seed ^ 0xF02C72ULL,
            false
        );
        fork_batch->reset_with_epoch_async(cfg.seed ^ 0xF02C72ULL, stream);
    }
    regret_active = cfg.regret_head && cfg.dist_q_rank4;
    eff_regret_dr_blend = (regret_active && cfg.regret_use_for_dr)
        ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F)
        : 0.0F;
    if (regret_active) {
        rb.allocate_regret(num_forks, eff_regret_dr_blend > 0.0F && eff_regret_dr_blend < 0.999F);
    }
    if (use_gh200) {
        gh_sync.init(num_forks);
    }
    // V72-DEF-7 masked-slot NaN safety contract: skipping cudaMemsetAsync on q_tgt_mb,
    // q_rk4_tgt_mb, and q_rk4_opp_tgt_mb is ONLY valid for dist_q_rank4 (w_q_rank4 != nullptr),
    // where v72_dist_q_rank4_loss_bwd_kernel and v72_dist_q_rank4_opp_ce_bwd_kernel branch on
    // mask > 0.0F BEFORE reading target memory so stale/NaN/Inf values in masked slots never
    // taint losses or gradients. Never enable for non-distributional v72_cand_mse_loss_bwd_kernel
    // (which evaluates m * (q_pred - q_target) unconditionally).
    gh200_skip_q_tgt_memset =
        (use_gh200 && cfg.dist_q_rank4 && qcfg.enable_dist_q_rank4 &&
         privq.bf16.w_q_rank4 != nullptr);

    if (cfg.tv_critic_slots > 0 && cfg.tv_critic_cap > 0) {
        tv_ring.allocate(
            B,
            T,
            cfg.tv_critic_slots,
            cfg.tv_critic_cap,
            qcfg.enable_event_gru,
            cfg.dist_q_rank4,
            stream,
            qcfg.wire_version,
            ev_stride,
            cfg.tv_batch_size
        );
    }
    const int tv_ws_b = tv_ring.enabled() ? tv_ring.batch_tv : 0;
    const int privq_ws_batch = std::max(B * pack_mult, tv_ws_b);
    const int privq_ws_cands = std::max(cap_cands * pack_mult, tv_ws_b);
    ws_privq.allocate(qcfg, privq_ws_batch, privq_ws_cands, false, qboost4_active);
    rb.allocate_vr(
        qboost4_active,
        cfg.unify_trunc_head,
        cfg.adaptive_dr_cstar,
        tv_ring.enabled() ? tv_ring.batch_tv : 0
    );
    const int imag_cap = (cfg.imag_deal_m > 0) ? compute_imag_cap(B, T) : 0;
    rb.allocate_vr2(cfg.aivat_in_rl, false, imag_cap);
    if (cfg.aivat_in_rl) {
        mahcu::aivat_rl_sync_reset_lanes_async(*batch, rb.aivat_states, nullptr, stream);
    }
    if (imag_cap > 0) {
        imag_batch = std::make_unique<mahcu::CudaBatch>(
            tables_owner.view,
            ecfg,
            imag_cap,
            cfg.seed ^ 0x1A6DEA1ULL,
            false
        );
        imag_batch->reset_with_epoch_async(cfg.seed ^ 0x1A6DEA1ULL, stream);
    }

    // Stage-2C Discrete Multi-Lambda Grid: {2.5, 7.4, 8.5, 10.0, 12.0} with 50% mass on 8.5
    static constexpr float kLamGrid[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
    if (cfg.multi_lambda) {
        std::vector<std::uint8_t> h_lid(static_cast<Sz>(B));
        std::vector<float> h_lam(static_cast<Sz>(B));
        for (int g = 0; g < B; ++g) {
            const int r = g & 7;
            const std::uint8_t lid = (r < 4) ? 2U
                : (r == 4)                   ? 0U
                : (r == 5)                   ? 1U
                : (r == 6)                   ? 3U
                                             : 4U;
            h_lid[static_cast<Sz>(g)] = lid;
            h_lam[static_cast<Sz>(g)] = kLamGrid[lid];
        }
        ck(cudaMemcpyAsync(
               rb.lane_lid,
               h_lid.data(),
               static_cast<Sz>(B),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d lid");
        ck(cudaMemcpyAsync(
               rb.lane_lambda,
               h_lam.data(),
               static_cast<Sz>(B) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d lam");
        if (pack_mult > 1) {
            ck(cudaMemcpyAsync(
                   rb.lane_lambda + static_cast<Sz>(B),
                   h_lam.data(),
                   static_cast<Sz>(B) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "rl h2d lam2");
        }
    }

    // Phase-4 Heterogeneous Per-Seat Opponent League (up to 4 frozen models sharing 1 infer WS).
    // Supports `"__self__"` entries to mix live current-actor seats with frozen opponents cleanly.
    if (!cfg.league_ckpts.empty()) {
        if (cfg.league_ckpts.size() == 1U && cfg.league_ckpts[0] == "__synthetic_league__") {
            for (int m = 0; m < 3; ++m) {
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        } else {
            for (const auto& ckpt : cfg.league_ckpts) {
                if (ckpt == "__self__") {
                    league_slot_model.push_back(255U);
                    continue;
                }
                if (league_models.size() >= 4U) {
                    continue;
                }
                const int m = static_cast<int>(league_models.size());
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                if (ckpt != "__synthetic__") {
                    pm->load_safetensors(ckpt, false);
                }
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        }
    }
    has_league = !league_models.empty();
    if (has_league) {
        const std::vector<std::uint8_t> h_osm = v72_build_league_seat_table(
            B,
            static_cast<int>(league_models.size()),
            league_slot_model,
            cfg.league_balanced_tables,
            cfg.league_1v3_frac,
            cfg.seed,
            cfg.league_self_frac
        );
        const int lg_slice_start = std::clamp(v72_league_active_slice_start(h_osm, B), 0, B);
        const int lg_slice_len = B - lg_slice_start;
        const bool lg_use_slice = (lg_slice_start > 0 && lg_slice_len >= 256);
        const U32 lg_opp_cap = lg_use_slice
            ? static_cast<U32>(std::min<std::uint64_t>(
                  static_cast<std::uint64_t>(rb.cap_cands),
                  static_cast<std::uint64_t>(lg_slice_len) * static_cast<std::uint64_t>(125U)
              ))
            : rb.cap_cands;
        rb.allocate_league(lg_slice_start, lg_slice_len, lg_opp_cap);
        ws_league = std::make_unique<V72ModelWorkspace>();
        ws_league->allocate(
            acfg,
            rb.use_league_slice ? rb.league_slice_len : B,
            static_cast<int>(rb.opp_cap_cands),
            true
        );
        ck(cudaMemcpyAsync(
               rb.opp_seat_model,
               h_osm.data(),
               h_osm.size(),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d osm");
    }
    // Declared AFTER all GPU RAII owners (incl. league_models/ws_league) so unwind syncs stream first.
    stream_sync_guard = std::make_unique<ScopedStreamSyncGuard>(stream);
}

}  // namespace hydra3::v72::rl
