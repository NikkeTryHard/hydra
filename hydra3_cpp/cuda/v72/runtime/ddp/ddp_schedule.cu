#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

double edm2_sigma_rel_to_gamma_ddp(double sigma_rel) {
    if (!std::isfinite(sigma_rel) || !(sigma_rel > 0.0)) {
        throw std::invalid_argument("v72 ddp edm2 sigma_rel must be finite and > 0");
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

float edm2_power_ema_beta_ddp(int step, double gamma) noexcept {
    const int t = std::max(1, step);
    if (t <= 1) {
        return 0.0F;
    }
    return static_cast<float>(std::pow(1.0 - 1.0 / static_cast<double>(t), gamma + 1.0));
}

std::string edm2_key_for_sigma_ddp(float sigma) {
    const double s = static_cast<double>(sigma);
    constexpr double kMaxSigmaRel = 0.2886751345948129;
    if (!std::isfinite(s) || !(s > 0.0) || !(s < kMaxSigmaRel)) {
        throw std::invalid_argument(
            "v72 ddp edm2 sigma_rel must be finite and in (0, sqrt(1/12)), got " + std::to_string(s)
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

float v73_new_layer_lr_mult_for_gen_ddp(int gen, float base_mult, int warmup_gens) noexcept {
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

V72ModelConfig make_ddp_rl_actor_cfg(const V72RlConfig& cfg) {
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
            "run_v72_stage2a_ppo_ddp: actor_qpub_rank4_weight > 0 requires --dist-q-rank4"
        );
    }
    c.enable_actor_q_pub_rank4 = (cfg.actor_qpub_rank4_weight > 0.0F);
    c.enable_reading_heads = (cfg.reading_target_weight > 0.0F) || (cfg.reading_target_end > 0.0F);
    return c;
}

V72ModelConfig make_ddp_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg) {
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

void update_tether_eb_cstar_ddp(
    const double sum_num[4],
    const double sum_den[4],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept {
    for (int k = 0; k < 4; ++k) {
        if (sum_den[k] > 1.0e-12) {
            if (!has_ema[k]) {
                ema_num[k] = sum_num[k];
                ema_den[k] = sum_den[k];
                has_ema[k] = true;
            } else {
                ema_num[k] = 0.85 * ema_num[k] + 0.15 * sum_num[k];
                ema_den[k] = 0.85 * ema_den[k] + 0.15 * sum_den[k];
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

int compute_imag_cap_ddp(int games, int horizon) {
    const std::int64_t dec = static_cast<std::int64_t>(games) * static_cast<std::int64_t>(horizon);
    const int raw = static_cast<int>(dec / 16LL);
    const int aligned = (raw + 31) & ~31;
    const int dec_cap = static_cast<int>((dec / 64LL + 31LL) & ~31LL);
    const int upper = std::max(4096, std::max(games * 4, dec_cap));
    return std::max(64, std::min(upper, aligned));
}

int pick_imag_pad_batch_ddp(int chunk, int chunk_max, int avail_rows) noexcept {
    const int lim = std::min(chunk_max, avail_rows);
    if (chunk >= lim) {
        return chunk;
    }
    int pad_b = chunk;
    if (chunk <= 256) {
        pad_b = 256;
    } else if (chunk <= 512) {
        pad_b = 512;
    } else if (chunk <= 1024) {
        pad_b = 1024;
    } else {
        pad_b = 2048;
    }
    if (pad_b > lim) {
        return (lim >= 256) ? lim : chunk;
    }
    return std::max(chunk, pad_b);
}

float cosine_lr_ddp(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac
) noexcept {
    if (step <= warmup && warmup > 0) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    if (wsd_stable_frac > 0.0F) {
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
    const int decay = std::max(1, total - warmup);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - warmup)) / static_cast<float>(decay));
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

float ent_scale_ddp(float start_s, float end_s, int step, int total) noexcept {
    const float s0 = std::max(0.0F, start_s);
    if (end_s < 0.0F) {
        return s0;
    }
    const float s1 = std::max(0.0F, end_s);
    const int denom = std::max(1, total - 1);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - 1)) / static_cast<float>(denom));
    return s1 + (s0 - s1) * 0.5F * (1.0F + std::cos(3.1415926535F * t));
}

float rolling_p95_ddp(std::vector<float>& ring, float sample, std::size_t max_window) {
    if (ring.size() >= max_window) {
        ring.erase(ring.begin());
    }
    ring.push_back(sample);
    std::vector<float> tmp = ring;
    std::sort(tmp.begin(), tmp.end());
    const std::size_t idx = std::min(
        tmp.size() - 1U,
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(tmp.size())) - 1.0)
    );
    return tmp[idx];
}

V72ModelConfig make_distill_cfg_ddp(const V72DistillConfig& d) {
    V72ModelConfig c = v72_distill_config_from_name(d.arch);
    c.enable_event_gru = c.enable_event_gru && d.enable_event_gru;
    c.enable_graph_bias = c.enable_graph_bias && d.enable_graph_bias;
    c.enable_attn_res = c.enable_attn_res && d.enable_attn_res;
    return c;
}

}  // namespace hydra3::v72::ddp
