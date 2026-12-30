#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void apply_ddp_smooth_gpa_step(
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

void apply_muon_recipe_cfg_ddp(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept {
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

void DdpStage2aRunner::step_adam(
    V72ModelParams& mdl,
    float* m,
    float* v,
    float* gn,
    U32* nf,
    const std::uint8_t* wd_mask,
    const float* anc,
    float lr,
    float wd,
    float clip,
    int st,
    cudaStream_t s,
    bool skip_simbav2_proj
) {
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        mdl.grad_f32,
        0U,
        mdl.muon_numel,
        mdl.total_numel,
        mdl.total_numel,
        gn,
        nf,
        s
    );
    v72_accum_opt_gen_stats(gn, nf, s);
    RlAdamWAnchorConfig ac{};
    ac.numel = mdl.total_numel;
    ac.lr = lr;
    ac.beta2 = cfg.adam_beta2;
    ac.anchor_wd = wd;
    ac.max_grad_norm = clip;
    ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, static_cast<float>(std::max(1, st))));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, static_cast<float>(std::max(1, st))));
    ac.cautious_mask = cfg.cautious_adamw;
    ac.cautious_wd = cfg.cautious_wd;
    launch_v72_rl_cautious_adamw_anchor(
        ac,
        {mdl.master_f32, mdl.weight_bf16, anc, m, v, mdl.grad_f32, gn, nf, wd_mask},
        s
    );
    if (!skip_simbav2_proj) {
        const int width = mdl.cfg.width;
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            width,
            width,
            mdl.f32.w_sb1,
            mdl.bf16.w_sb1,
            1.0e-6F,
            s,
            nf
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            width,
            width,
            mdl.f32.w_sb2,
            mdl.bf16.w_sb2,
            1.0e-6F,
            s,
            nf
        );
    }
}

}  // namespace hydra3::v72::ddp
