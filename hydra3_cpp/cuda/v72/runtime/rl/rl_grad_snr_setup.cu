#include "rl_grad_snr.cuh"

namespace hydra3::v72::rl {

U64 GradSnrRun::next_seed(U64 base, U64& ep_ctr) {
    const U64 e = ep_ctr++;
    return mahcu::mix_u64(
        mahcu::mix_u64(base) ^
        mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0x5A72C001ULL)
    );
}

void GradSnrRun::setup() {
    fact_guard = std::make_unique<mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA>(
        cfg.privq_factorization_a
    );
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_grad_snr_bench: load_tables failed: " + tbl_err);
    }

    K = cfg.bench_grad_snr;
    B_half = std::max(1, cfg.games / 2);
    T = cfg.horizon;
    bu = static_cast<Sz>(B_half);
    cap_cands = B_half * 64;
    ccu = static_cast<Sz>(cap_cands);

    ecfg.fused_riichi = true;
    seed_a = mahcu::mix_u64(cfg.seed ^ 0xA11CE7201ULL);
    seed_b = mahcu::mix_u64(cfg.seed ^ 0xB0B72002ULL);
    batch_a = std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, B_half, seed_a, false);
    batch_b = std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, B_half, seed_b, false);

    acfg = make_rl_actor_cfg(cfg);
    qcfg = make_rl_privq_cfg(cfg, acfg);
    is_v73 = acfg.is_v73_wire() || qcfg.is_v73_wire();
    ev_stride = acfg.effective_max_events();
    ev_s = static_cast<Sz>(ev_stride);
    qboost4_active = cfg.qboost_4seat && cfg.dist_q_rank4;
    payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    has_actor_ckpt = !cfg.init_actor_ckpt.empty() && cfg.init_actor_ckpt != "__scratch__" &&
        cfg.init_actor_ckpt != "__synthetic__";
    is_scratch =
        cfg.from_scratch || cfg.init_actor_ckpt.empty() || cfg.init_actor_ckpt == "__scratch__";
    need_bc_kl = (cfg.kl_bc_beta > 0.0F);

    actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
    if (has_actor_ckpt) {
        actor.load_safetensors(cfg.init_actor_ckpt, false);
    }
    if (need_bc_kl) {
        actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    }
    actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
    if (!cfg.init_privq_ckpt.empty()) {
        privq.load_safetensors(cfg.init_privq_ckpt, false);
    }
    privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);

    stream_guard = std::make_unique<ScopedCudaStream>();
    stream = stream_guard->get();
    if (cfg.init_privq_ckpt.empty() && has_actor_ckpt) {
        privq.init_privq_from_actor(actor, stream);
    }
    if (!cfg.init_actor_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "snr sync actor ema");
        actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               actor.ema_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr actor ema");
    }
    if (!cfg.init_privq_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "snr sync privq ema");
        privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               privq.ema_f32,
               privq.master_f32,
               privq.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr privq ema");
    }
    if (need_bc_kl) {
        ck(cudaMemcpyAsync(
               actor_bc.master_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr actor bc");
        actor_bc.sync_bf16_from_f32(stream);
    }
    sync_eval_clone_from_ema(actor, actor_ema, stream);
    sync_eval_clone_from_ema(privq, privq_ema, stream);

    ws_actor.allocate(acfg, B_half, cap_cands, false, false);
    ws_privq.allocate(qcfg, B_half, cap_cands, true, qboost4_active);

    rb.allocate(T, B_half, 1, need_bc_kl, ev_stride, is_v73, false, false);
    rb.allocate_vr(qboost4_active, cfg.unify_trunc_head, cfg.adaptive_dr_cstar, 0);
    const int imag_cap = (cfg.imag_deal_m > 0) ? compute_imag_cap(B_half, T) : 0;
    rb.allocate_vr2(cfg.aivat_in_rl, cfg.aivat_in_rl, imag_cap);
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
            B_half,
            static_cast<int>(league_models.size()),
            league_slot_model,
            cfg.league_balanced_tables,
            cfg.league_1v3_frac,
            cfg.seed,
            cfg.league_self_frac
        );
        const int lg_slice_start =
            std::clamp(v72_league_active_slice_start(h_osm, B_half), 0, B_half);
        const int lg_slice_len = B_half - lg_slice_start;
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
            rb.use_league_slice ? rb.league_slice_len : B_half,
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
           "snr h2d osm");
    }

    ck(cudaMalloc(&d_grad_a, actor.total_numel * sizeof(float)), "snr d_grad_a");
    snr_guard.ga = d_grad_a;
    ck(cudaMalloc(&d_dot4, 4U * sizeof(double)), "snr d_dot4");
    snr_guard.d4 = d_dot4;

    // Synchronize the active stream before unwinding snr_guard and rb pinned host allocations.
    stream_sync_guard = std::make_unique<ScopedStreamSyncGuard>(stream);

    batch_a->reset_with_epoch_async(next_seed(seed_a, ep_a), stream);
    batch_b->reset_with_epoch_async(next_seed(seed_b, ep_b), stream);
    if (cfg.aivat_in_rl) {
        mahcu::aivat_rl_sync_reset_lanes_async(*batch_a, rb.aivat_states, nullptr, stream);
        mahcu::aivat_rl_sync_reset_lanes_async(*batch_b, rb.aivat_states_b, nullptr, stream);
    }

    eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
    alpha_q_eval = cfg.alpha_q_end;

    tc_per_t.assign(static_cast<Sz>(T), 0);
    ev_per_t.assign(static_cast<Sz>(T), 0);
    rng_tick = 0ULL;

    vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active && rb.h_aivat_w_pinned != nullptr) {
        for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
            rb.h_aivat_w_pinned[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "snr init vr2 w");
    }
}

}  // namespace hydra3::v72::rl
