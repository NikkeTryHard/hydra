#include "rl_internal.cuh"

namespace hydra3::v72::rl {

void rl_adam_step_model(
    V72ModelParams& model,
    RlAdamState& adam,
    const float* anchor_f32,
    float lr,
    float anchor_wd,
    float max_grad_norm,
    int step_idx,
    cudaStream_t stream,
    float beta2,
    bool cautious_mask,
    bool cautious_wd,
    bool skip_simbav2_proj
) {
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        model.grad_f32,
        0U,
        model.muon_numel,
        model.total_numel,
        model.total_numel,
        adam.grad_norm_sq4,
        adam.nonfinite,
        stream
    );
    v72_accum_opt_gen_stats(adam.grad_norm_sq4, adam.nonfinite, stream);
    const int s = std::max(1, step_idx);
    RlAdamWAnchorConfig ac{};
    ac.numel = model.total_numel;
    ac.lr = lr;
    ac.beta1 = 0.9F;
    ac.beta2 = beta2;
    ac.eps = 1.0e-8F;
    ac.anchor_wd = anchor_wd;
    ac.max_grad_norm = max_grad_norm;
    ac.bc1_inv = 1.0F / (1.0F - std::pow(ac.beta1, static_cast<float>(s)));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, static_cast<float>(s)));
    ac.cautious_mask = cautious_mask;
    ac.cautious_wd = cautious_wd;

    RlAdamWAnchorViews av{};
    av.param_f32 = model.master_f32;
    av.param_bf16 = model.weight_bf16;
    av.anchor_f32 = anchor_f32;
    av.m_f32 = adam.m;
    av.v_f32 = adam.v;
    av.grad_f32 = model.grad_f32;
    av.d_grad_norm_sq = adam.grad_norm_sq4;
    av.d_nonfinite = adam.nonfinite;
    av.wd_mask = adam.wd_mask;
    launch_v72_rl_cautious_adamw_anchor(ac, av, stream);

    if (!skip_simbav2_proj) {
        const int W = model.cfg.width;
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            model.f32.w_sb1,
            model.bf16.w_sb1,
            1.0e-6F,
            stream,
            adam.nonfinite
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            model.f32.w_sb2,
            model.bf16.w_sb2,
            1.0e-6F,
            stream,
            adam.nonfinite
        );
    }
}

void prune_rl_edm2_step_snaps(
    const std::string& out_dir,
    const std::string& edm2_key,
    int max_snaps
) {
    if (max_snaps <= 0) {
        return;
    }
    const std::string prefix = "actor." + edm2_key + ".gen";
    const std::string suffix = ".safetensors";
    std::vector<std::pair<std::int64_t, std::filesystem::path>> snaps;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(out_dir, ec)) {
        if (!ent.is_regular_file(ec)) {
            continue;
        }
        const std::string fn = ent.path().filename().string();
        if (fn.size() <= prefix.size() + suffix.size()) {
            continue;
        }
        if (fn.compare(0U, prefix.size(), prefix) != 0 ||
            fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string num_s =
            fn.substr(prefix.size(), fn.size() - prefix.size() - suffix.size());
        bool all_digits = !num_s.empty();
        for (char ch : num_s) {
            if (ch < '0' || ch > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        snaps.emplace_back(std::stoll(num_s), ent.path());
    }
    if (snaps.size() <= static_cast<Sz>(max_snaps)) {
        return;
    }
    std::sort(snaps.begin(), snaps.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    const Sz drop_n = snaps.size() - static_cast<Sz>(max_snaps);
    for (Sz i = 0U; i < drop_n; ++i) {
        std::filesystem::remove(snaps[i].second, ec);
    }
}

void apply_rl_smooth_gpa_step(
    V72ModelParams& actor,
    float* gpa_z_f32,
    const float* y_old_f32,
    const float* init_or_anc_f32,
    const U32* nonfinite_dev,
    const std::uint8_t* full_wd_mask,
    const V72RlConfig& cfg,
    float cur_actor_lr,
    float eff_adam_wd,
    float eff_l2_init_wd,
    float cur_v73_lr_mult,
    cudaStream_t stream
) {
    RlSmoothGpaEq12Args ga{};
    ga.y_f32 = actor.master_f32;
    ga.y_bf16_opt = actor.weight_bf16;
    ga.z_f32 = gpa_z_f32;
    ga.y_old_f32 = y_old_f32;
    ga.init_f32_opt = init_or_anc_f32;
    ga.nonfinite_dev_opt = nonfinite_dev;
    ga.live_mask4_opt = actor.adam_live_lane_mask4;
    ga.wd_mask4_opt = actor.adam_wd_lane_mask4;
    ga.v73_mask4_opt = actor.adam_v73_lane_mask4;
    ga.full_wd_mask_opt = full_wd_mask;
    ga.total_numel = actor.total_numel;
    ga.muon_numel = actor.muon_numel;
    const Sz w_sq = static_cast<Sz>(actor.cfg.width) * static_cast<Sz>(actor.cfg.width);
    if (actor.f32.w_sb1 != nullptr) {
        ga.sb1_beg = static_cast<Sz>(actor.f32.w_sb1 - actor.master_f32);
        ga.sb1_end = ga.sb1_beg + w_sq;
    }
    if (actor.f32.w_sb2 != nullptr) {
        ga.sb2_beg = static_cast<Sz>(actor.f32.w_sb2 - actor.master_f32);
        ga.sb2_end = ga.sb2_beg + w_sq;
    }
    if (actor.f32.w_hero_seat != nullptr) {
        ga.hero_beg = static_cast<Sz>(actor.f32.w_hero_seat - actor.master_f32);
        ga.hero_end = ga.hero_beg + w_sq;
    }
    if (actor.cfg.enable_event_gru) {
        const Sz dw_n =
            static_cast<Sz>(actor.cfg.event_conv_k) * static_cast<Sz>(actor.cfg.event_dim);
        if (actor.f32.eg_dw1_w != nullptr) {
            ga.dw1_beg = static_cast<Sz>(actor.f32.eg_dw1_w - actor.master_f32);
            ga.dw1_end = ga.dw1_beg + dw_n;
        }
        if (actor.f32.eg_dw2_w != nullptr) {
            ga.dw2_beg = static_cast<Sz>(actor.f32.eg_dw2_w - actor.master_f32);
            ga.dw2_end = ga.dw2_beg + dw_n;
        }
    }
    ga.mu_x = cfg.actor_gpa_mu_x;
    ga.mu_y = cfg.actor_gpa_mu_y;
    ga.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
    ga.lr_adamw = cur_actor_lr;
    ga.muon_wd = cfg.muon_wd;
    ga.adam_wd = eff_adam_wd;
    ga.l2_init_wd = eff_l2_init_wd;
    ga.dw_lr_mult = cfg.event_gru_dw_lr_mult;
    ga.v73_lr_mult = cur_v73_lr_mult;
    ga.use_muon = cfg.use_muon;
    launch_v72_smooth_gpa_eq12(ga, cfg.cautious_wd, stream);

    const int W = actor.cfg.width;
    if (actor.f32.w_sb1 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb1,
            actor.bf16.w_sb1,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb1_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.f32.w_sb2 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb2,
            actor.bf16.w_sb2,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb2_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(actor, stream);
        v72_project_s3_equiv_flat(actor, gpa_z_f32, stream);
    }
}

}  // namespace hydra3::v72::rl
