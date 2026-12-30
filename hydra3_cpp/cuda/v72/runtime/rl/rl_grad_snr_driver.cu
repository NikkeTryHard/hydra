#include "rl_grad_snr.cuh"

namespace hydra3::v72 {

V72RlSummary run_v72_grad_snr_bench(const V72RlConfig& cfg) {
    if (cfg.bench_grad_snr <= 0 || cfg.games <= 0 || cfg.horizon <= 0) {
        throw std::invalid_argument(
            "run_v72_grad_snr_bench: bench_grad_snr/games/horizon must be > 0"
        );
    }
    rl::GradSnrRun run(cfg);
    return run.execute();
}

}  // namespace hydra3::v72

namespace hydra3::v72::rl {

V72RlSummary GradSnrRun::execute() {
    setup();
    // Independent warmup waves (1 default; 2 when VR-2 active so lagged 21x21 ridge weights
    // w_lag fit cleanly on ~2*B*T independent samples strictly BEFORE the K frozen eval waves!).
    const int n_warmup = vr2_active ? 2 : 1;
    if (vr2_active) {
        ck(cudaMemsetAsync(
               rb.aivat_gram463,
               0,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               stream
           ),
           "snr zero vr2 gram");
    }
    for (int w = 0; w < n_warmup; ++w) {
        wave_imag_deal_n = 0;
        const bool do_cs = (w == 0 && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr);
        if (do_cs) {
            ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "snr zero cs");
        }
        run_half(
            *batch_a,
            rb.aivat_states,
            seed_a,
            ep_a,
            static_cast<U32>(101 + w * 2),
            do_cs,
            do_cs,
            vr2_active,
            vr2_active
        );
        if (do_cs) {
            update_cstar_ema();
        }
        run_half(
            *batch_b,
            rb.aivat_states_b,
            seed_b,
            ep_b,
            static_cast<U32>(202 + w * 2),
            false,
            false,
            vr2_active,
            vr2_active
        );
    }
    if (vr2_active) {
        ck(cudaMemcpyAsync(
               rb.h_aivat_gram_pinned,
               rb.aivat_gram463,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h vr2 gram");
        ck(cudaStreamSynchronize(stream), "snr sync vr2 gram");
        aivat_w_l2 = v72_solve_vr2_ridge_corr(
            rb.h_aivat_gram_pinned,
            kV72Vr2RidgeDim,
            rb.h_aivat_w_pinned,
            4.0F,
            0.002
        );
        if (cfg.imag_deal_m > 0 &&
            rb.h_aivat_gram_pinned[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <=
                1.0e-12) {
            rb.h_aivat_w_pinned[kV72AivatChannels] = init_w_ch20;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "snr h2d vr2 w");
    }
    ck(cudaStreamSynchronize(stream), "snr warmup sync");

    std::vector<double> rhos;
    rhos.reserve(static_cast<Sz>(K));
    double sum_ab = 0.0;
    double sum_aa_bb = 0.0;
    double sum_dd = 0.0;
    double sum_l2 = 0.0;
    double total_ms = 0.0;
    float max_ep0_kl = 0.0F;

    for (int k = 0; k < K; ++k) {
        wave_imag_deal_n = 0;
        const auto tw0 = std::chrono::steady_clock::now();
        if (cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
            ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "snr zero cs");
        }
        run_half(
            *batch_a,
            rb.aivat_states,
            seed_a,
            ep_a,
            static_cast<U32>(1000 + k * 2),
            true,
            cfg.adaptive_dr_cstar,
            true,
            false
        );
        ck(cudaMemcpyAsync(
               d_grad_a,
               actor.grad_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr cpy g_a");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned,
               rb.reg_metrics6,
               6U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h ep0");
        run_half(
            *batch_b,
            rb.aivat_states_b,
            seed_b,
            ep_b,
            static_cast<U32>(1001 + k * 2),
            true,
            cfg.adaptive_dr_cstar,
            true,
            false
        );
        last_imag_deal_n = wave_imag_deal_n;
        ck(cudaMemsetAsync(d_dot4, 0, 4U * sizeof(double), stream), "snr zero dot4");
        launch_v72_grad_snr_dot4({d_grad_a, actor.grad_f32, d_dot4, actor.total_numel}, stream);
        double h_dot4[4]{};
        ck(cudaMemcpyAsync(h_dot4, d_dot4, 4U * sizeof(double), cudaMemcpyDeviceToHost, stream),
           "snr d2h dot4");
        ck(cudaStreamSynchronize(stream), "snr wave sync");
        const double w_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0)
                .count();
        total_ms += w_ms;

        const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
        const float ep0_kl = rb.h_metrics_pinned[3] / n_act;
        max_ep0_kl = std::max(max_ep0_kl, std::fabs(ep0_kl));

        const double dot_ab = h_dot4[0];
        const double na2 = h_dot4[1];
        const double nb2 = h_dot4[2];
        const double dd = h_dot4[3];
        const double rho_k = dot_ab / std::sqrt(std::max(na2 * nb2, 1.0e-30));
        rhos.push_back(rho_k);
        sum_ab += dot_ab;
        sum_aa_bb += (na2 + nb2);
        sum_dd += dd;
        sum_l2 += 0.5 * (std::sqrt(std::max(na2, 0.0)) + std::sqrt(std::max(nb2, 0.0)));

        if (cfg.adaptive_dr_cstar) {
            update_cstar_ema();
        }
    }

    const double kd = static_cast<double>(K);
    double rho_mean = 0.0;
    for (double rv : rhos) {
        rho_mean += rv;
    }
    rho_mean /= kd;
    double rho_var = 0.0;
    if (K > 1) {
        for (double rv : rhos) {
            const double d = rv - rho_mean;
            rho_var += d * d;
        }
        rho_var /= static_cast<double>(K - 1);
    }
    const double rho_se = std::sqrt(rho_var / kd);
    const double mean_ab = sum_ab / kd;
    const double mean_norm2 = 0.5 * sum_aa_bb / kd;
    const double rho_pooled = mean_ab / std::max(mean_norm2, 1.0e-30);
    const double snr_b = 2.0 * rho_pooled / std::max(1.0 - rho_pooled, 1.0e-6);
    const double noise_b = 0.25 * sum_dd / kd;
    const double snr_b_ratio = mean_ab / std::max(noise_b, 1.0e-30);
    const double wave_ms = total_ms / kd;
    const double wave_sec = wave_ms * 1.0e-3;
    const double snr_per_sec = snr_b / std::max(wave_sec, 1.0e-6);
    const double grad_l2 = sum_l2 / kd;
    const U64 total_dec = static_cast<U64>(K) * static_cast<U64>(2 * B_half) * static_cast<U64>(T);
    const double dec_per_sec =
        (total_ms > 1.0e-3) ? (static_cast<double>(total_dec) / (total_ms * 1.0e-3)) : 0.0;

    std::printf(
        "BENCH_GRAD_SNR: {\"waves\":%d,\"games\":%d,\"horizon\":%d,\"rho\":%.6f,"
        "\"rho_mean\":%.6f,\"rho_se\":%.6f,\"SNR_B\":%.6f,\"SNR_B_ratio\":%.6f,"
        "\"SNR_per_sec\":%.6f,\"grad_l2\":%.6f,\"dec_per_sec\":%.1f,\"wave_ms\":%.2f,"
        "\"ep0_init_kl\":%.3e,\"cstar\":[%.4f,%.4f,%.4f,%.4f],"
        "\"aivat_w_l2\":%.4f,\"imag_deal_n\":%d,"
        "\"flags\":{\"privq_factorization_a\":%s,\"live_vpi\":%s,\"unify_trunc_head\":%s,"
        "\"qboost_4seat\":%s,\"adaptive_dr_cstar\":%s,\"kuba_baseline\":%s,"
        "\"fix_qmse_jacobian\":%s,\"aivat_in_rl\":%s,\"imag_deal_m\":%d}}\n",
        K,
        2 * B_half,
        T,
        rho_pooled,
        rho_mean,
        rho_se,
        snr_b,
        snr_b_ratio,
        snr_per_sec,
        grad_l2,
        dec_per_sec,
        wave_ms,
        static_cast<double>(max_ep0_kl),
        static_cast<double>(cstar_cat[0]),
        static_cast<double>(cstar_cat[1]),
        static_cast<double>(cstar_cat[2]),
        static_cast<double>(cstar_cat[3]),
        static_cast<double>(aivat_w_l2),
        last_imag_deal_n,
        cfg.privq_factorization_a ? "true" : "false",
        cfg.live_vpi ? "true" : "false",
        cfg.unify_trunc_head ? "true" : "false",
        qboost4_active ? "true" : "false",
        cfg.adaptive_dr_cstar ? "true" : "false",
        cfg.kuba_baseline ? "true" : "false",
        cfg.fix_qmse_jacobian ? "true" : "false",
        cfg.aivat_in_rl ? "true" : "false",
        cfg.imag_deal_m
    );
    std::fflush(stdout);

    V72RlSummary summary{};
    summary.gens_done = K;
    summary.total_decisions = total_dec;
    summary.max_ep0_init_kl = max_ep0_kl;
    summary.decisions_per_sec = dec_per_sec;
    summary.bench_snr_rho = static_cast<float>(rho_pooled);
    summary.bench_snr_b = static_cast<float>(snr_b);
    summary.bench_snr_per_sec = static_cast<float>(snr_per_sec);
    summary.last_aivat_w_l2 = aivat_w_l2;
    summary.last_imag_deal_n = last_imag_deal_n;
    for (int k = 0; k < 4; ++k) {
        summary.last_cstar[k] = cstar_cat[k];
    }
    return summary;
}

}  // namespace hydra3::v72::rl
