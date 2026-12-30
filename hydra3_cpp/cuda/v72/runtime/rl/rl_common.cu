#include "rl_internal.cuh"

namespace hydra3::v72::rl {

volatile std::sig_atomic_t g_v72_preempt_requested = 0;

extern "C" void handle_v72_rl_sigusr1(int) noexcept {
    g_v72_preempt_requested = 1;
}

ScopedSigusr1Guard::ScopedSigusr1Guard() noexcept {
    g_v72_preempt_requested = 0;
    struct sigaction sa{};
    sa.sa_handler = &handle_v72_rl_sigusr1;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    if (::sigaction(SIGUSR1, &sa, &prev_sa) == 0) {
        installed = true;
    }
}

ScopedSigusr1Guard::~ScopedSigusr1Guard() noexcept {
    if (installed) {
        static_cast<void>(::sigaction(SIGUSR1, &prev_sa, nullptr));
        installed = false;
    }
    g_v72_preempt_requested = 0;
}

ScopedCudaStream::ScopedCudaStream() {
    ck(cudaStreamCreate(&s), "rl stream");
}

ScopedCudaStream::~ScopedCudaStream() {
    if (s != nullptr) {
        (void)cudaStreamDestroy(s);
        s = nullptr;
    }
}

void DevF32Buf::allocate_copy(const float* src, Sz numel, cudaStream_t stream) {
    release();
    if (numel == 0U || src == nullptr) {
        return;
    }
    ck(cudaMalloc(&ptr, numel * sizeof(float)), "rl eval_ema malloc");
    ck(cudaMemcpyAsync(ptr, src, numel * sizeof(float), cudaMemcpyDeviceToDevice, stream),
       "rl eval_ema init");
}

void DevF32Buf::release() noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

DevF32Buf::~DevF32Buf() {
    release();
}

std::string resolve_critic_arch_name(const V72RlConfig& cfg) {
    if (cfg.critic_arch.empty() || cfg.critic_arch == "auto") {
        if (cfg.arch == "54m" || cfg.arch == "fast12m" || cfg.arch == "5m" ||
            cfg.arch == "5m_clean" || cfg.arch == "4m" || cfg.arch == "6m") {
            return cfg.arch;
        }
        return "14m";
    }
    return cfg.critic_arch;
}

void apply_muon_recipe_cfg(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept {
    ocfg.adam_beta2 = cfg.adam_beta2;
    ocfg.cautious_mask = cfg.cautious_adamw;
    ocfg.cautious_wd = cfg.cautious_wd;
    ocfg.bf16_ns = cfg.bf16_ns;
    if constexpr (requires { ocfg.ns_mode; }) {
        if (cfg.ns_mode == "polar5" || cfg.ns_mode == "polar") {
            ocfg.ns_mode = V72NsMode::PolarExpress5;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion23") {
            ocfg.ns_mode = V72NsMode::Pion23;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion32") {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = true;
            }
        }
    }
    if constexpr (requires { ocfg.enable_hyperball; }) {
        ocfg.enable_hyperball = cfg.enable_hyperball;
    }
    ocfg.event_gru_dw_lr_mult = cfg.event_gru_dw_lr_mult;
}

double edm2_sigma_rel_to_gamma_rl(double sigma_rel) {
    if (!std::isfinite(sigma_rel) || !(sigma_rel > 0.0)) {
        throw std::invalid_argument("v72 rl edm2 sigma_rel must be finite and > 0");
    }
    const double target = sigma_rel * sigma_rel;
    if (target >= (1.0 / 12.0)) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0e6;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double val = (mid + 1.0) / (((mid + 2.0) * (mid + 2.0)) * (mid + 3.0));
        if (val > target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

float edm2_power_ema_beta_rl(int step, double gamma) noexcept {
    const int t = std::max(1, step);
    if (t <= 1) {
        return 0.0F;
    }
    return static_cast<float>(std::pow(1.0 - 1.0 / static_cast<double>(t), gamma + 1.0));
}

std::string edm2_key_for_sigma_rl(float sigma) {
    const double s = static_cast<double>(sigma);
    constexpr double kMaxSigmaRel = 0.2886751345948129;
    if (!std::isfinite(s) || !(s > 0.0) || !(s < kMaxSigmaRel)) {
        throw std::invalid_argument(
            "v72 rl edm2 sigma_rel must be finite and in (0, sqrt(1/12)), got " + std::to_string(s)
        );
    }
    const double scaled = s * 100.0;
    const double rounded = std::round(scaled);
    char buf[32];
    if (std::fabs(scaled - rounded) < 1.0e-6) {
        std::snprintf(buf, sizeof(buf), "edm2_%03d", static_cast<int>(rounded));
        return std::string(buf);
    }
    std::snprintf(buf, sizeof(buf), "%.4f", s);
    std::string raw(buf);
    while (!raw.empty() && raw.back() == '0') {
        raw.pop_back();
    }
    std::string out = "edm2_";
    for (char ch : raw) {
        if (ch != '.') {
            out.push_back(ch);
        }
    }
    return out;
}

float v73_new_layer_lr_mult_for_gen_rl(int gen, float base_mult, int warmup_gens) noexcept {
    if (std::fabs(base_mult - 1.0F) <= 1.0e-7F) {
        return 1.0F;
    }
    if (warmup_gens <= 0) {
        return base_mult;
    }
    if (gen > warmup_gens) {
        return 1.0F;
    }
    const float frac = std::min(
        1.0F,
        static_cast<float>(std::max(0, gen - 1)) / static_cast<float>(std::max(1, warmup_gens))
    );
    return base_mult + frac * (1.0F - base_mult);
}

float rl_scheduled_lr_wsd(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac
) noexcept {
    if (wsd_stable_frac <= 0.0F) {
        return detail::rl_scheduled_lr(base_lr, min_ratio, step, warmup, total);
    }
    if (warmup > 0 && step <= warmup) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    const int eff_span = std::max(1, total - warmup);
    const float sf = std::clamp(wsd_stable_frac, 0.0F, 1.0F);
    const int decay_start = warmup +
        static_cast<int>(std::llround(static_cast<double>(sf) * static_cast<double>(eff_span)));
    if (step <= decay_start) {
        return base_lr;
    }
    const int decay_len = std::max(1, total - decay_start);
    const float tau_d =
        std::min(1.0F, static_cast<float>(step - decay_start) / static_cast<float>(decay_len));
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * tau_d)));
}

V72ModelConfig make_rl_actor_cfg(const V72RlConfig& cfg) {
    V72ModelConfig c = v72_actor_config_from_name(cfg.arch);
    if (cfg.wire_version >= 7) {
        c.wire_version = cfg.wire_version;
    }
    if (cfg.max_events > 0) {
        c.max_events = cfg.max_events;
    } else if (c.is_v73_wire() && c.max_events < kV73MaxEvents) {
        c.max_events = kV73MaxEvents;
    }
    c.directed_graph_bias = cfg.directed_graph_bias;
    c.enable_s3_equiv = cfg.enable_s3_equiv;
    c.enable_cand_direct = cfg.enable_cand_direct && c.is_v73_wire();
    c.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    if (cfg.actor_qpub_rank4_weight > 0.0F && !cfg.dist_q_rank4) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: actor_qpub_rank4_weight > 0 requires --dist-q-rank4"
        );
    }
    c.enable_actor_q_pub_rank4 = (cfg.actor_qpub_rank4_weight > 0.0F);
    c.enable_reading_heads = (cfg.reading_target_weight > 0.0F) || (cfg.reading_target_end > 0.0F);
    return c;
}

V72ModelConfig make_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg) {
    V72ModelConfig q = v72_privq_config_from_names(cfg.critic_arch, cfg.arch);
    q.enable_dist_q_rank4 = cfg.dist_q_rank4;
    q.privq_factorization_a = cfg.privq_factorization_a;
    if (acfg.is_v73_wire()) {
        q.wire_version = acfg.wire_version;
    }
    q.max_events = acfg.effective_max_events();
    q.directed_graph_bias = cfg.directed_graph_bias;
    q.enable_s3_equiv = cfg.enable_s3_equiv;
    q.enable_cand_direct = false;
    q.enable_cand_target = false;
    q.enable_reading_heads = false;
    return q;
}

void update_tether_eb_cstar(
    const float h_stats8[8],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept {
    for (int k = 0; k < 4; ++k) {
        const double num = static_cast<double>(h_stats8[k]);
        const double den = static_cast<double>(h_stats8[4 + k]);
        if (den > 1.0e-12) {
            if (!has_ema[k]) {
                ema_num[k] = num;
                ema_den[k] = den;
                has_ema[k] = true;
            } else {
                ema_num[k] = 0.85 * ema_num[k] + 0.15 * num;
                ema_den[k] = 0.85 * ema_den[k] + 0.15 * den;
            }
        }
    }
    double tot_num = 0.0;
    double tot_den = 0.0;
    int active_k = 0;
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            tot_num += ema_num[k];
            tot_den += ema_den[k];
            ++active_k;
        }
    }
    if (active_k == 0 || tot_den <= 1.0e-12) {
        return;
    }
    const double c_pool = std::clamp(tot_num / tot_den, 0.0, 1.0);
    const double d0 = 0.05 * (tot_den / static_cast<double>(active_k));
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            const double c_eb = (ema_num[k] + d0 * c_pool) / (ema_den[k] + d0);
            cstar_cat[k] = std::clamp(static_cast<float>(c_eb), 0.0F, 1.0F);
        } else {
            cstar_cat[k] = static_cast<float>(c_pool);
        }
    }
}

}  // namespace hydra3::v72::rl
