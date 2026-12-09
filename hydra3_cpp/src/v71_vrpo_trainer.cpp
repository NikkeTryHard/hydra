#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/vrpo_trainer.hpp"

namespace hydra3::v71 {
namespace {

using sz = std::size_t;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2H = cudaMemcpyDeviceToHost;

void cp_vrpo(void* dst, const void* src, sz bytes, cudaMemcpyKind kind, cudaStream_t s) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, kind, s), "v71 vrpo memcpy");
    }
}

}  // namespace

V71VrpoQHeadTrainer::V71VrpoQHeadTrainer(
    int rank,
    std::uint32_t cap_dec,
    std::uint32_t cap_act,
    std::uint64_t init_seed,
    cudaStream_t stream
)
    : rank_(std::clamp(rank, 0, 32)),
      cap_dec_(cap_dec),
      cap_act_(cap_act),
      off_w_act_(4U * static_cast<sz>(kPrivFeatDim)),
      off_u_priv_(off_w_act_ + 4U * static_cast<sz>(kActionWidth)),
      off_u_act_(off_u_priv_ + 4U * static_cast<sz>(rank_) * static_cast<sz>(kPrivFeatDim)),
      off_bias_(off_u_act_ + 4U * static_cast<sz>(rank_) * static_cast<sz>(kActionWidth)),
      total_numel_(off_bias_ + 4U) {
    const auto cd = static_cast<sz>(cap_dec_);
    const auto ca = static_cast<sz>(cap_act_);
    ArenaPlanner p;
    const sz o_p = p.reserve<float>(total_numel_, 256U);
    const sz o_e = p.reserve<float>(total_numel_, 256U);
    const sz o_g = p.reserve<float>(total_numel_, 256U);
    const sz o_m = p.reserve<float>(total_numel_, 256U);
    const sz o_v = p.reserve<float>(total_numel_, 256U);
    const sz o_wd = p.reserve<std::uint8_t>(total_numel_, 64U);
    const sz o_lg = p.reserve<std::uint8_t>(total_numel_, 64U);
    const sz o_bl = p.reserve<float>(cd * 4U, 256U);
    const sz o_qp = p.reserve<float>(ca, 256U);
    const sz o_ve = p.reserve<float>(cd, 256U);
    const sz o_av = p.reserve<float>(cd, 256U);
    const sz o_qt = p.reserve<float>(cd, 256U);
    const sz o_aw = p.reserve<float>(cd, 256U);
    const sz o_dg = p.reserve<float>(static_cast<sz>(kVrpoDiagCount), 64U);
    const sz o_lo = p.reserve<float>(kHistChunk, 64U);
    const sz o_gn = p.reserve<float>(kHistChunk, 64U);
    const sz o_nf = p.reserve<std::uint32_t>(kHistChunk, 64U);
    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(stream);
    float* raw_diag_pin = nullptr;
    cuda_check(
        cudaHostAlloc(
            &raw_diag_pin,
            (static_cast<sz>(kVrpoDiagCount) + 2U * kHistChunk) * sizeof(float),
            cudaHostAllocDefault
        ),
        "v71 vrpo pinned diag alloc"
    );
    h_diag_pin_.reset(raw_diag_pin);
    std::uint32_t* raw_nf_pin = nullptr;
    cuda_check(
        cudaHostAlloc(&raw_nf_pin, kHistChunk * sizeof(std::uint32_t), cudaHostAllocDefault),
        "v71 vrpo pinned nf alloc"
    );
    h_nf_pin_.reset(raw_nf_pin);

    d_param_ = arena_.at<float>(o_p);
    d_ema_ = arena_.at<float>(o_e);
    d_grad_ = arena_.at<float>(o_g);
    d_m_ = arena_.at<float>(o_m);
    d_v_ = arena_.at<float>(o_v);
    d_wd_mask_ = arena_.at<std::uint8_t>(o_wd);
    d_lr_grp_ = arena_.at<std::uint8_t>(o_lg);
    d_base_logits_ = arena_.at<float>(o_bl);
    d_q_pred_ = arena_.at<float>(o_qp);
    d_v_exp_ = arena_.at<float>(o_ve);
    d_adv_vrpo_ = arena_.at<float>(o_av);
    d_q_target_ = arena_.at<float>(o_qt);
    d_vrpo_aw_ = arena_.at<float>(o_aw);
    d_diag_ = arena_.at<float>(o_dg);
    d_loss_ = arena_.at<float>(o_lo);
    d_gn_sq_ = arena_.at<float>(o_gn);
    d_nf_ = arena_.at<std::uint32_t>(o_nf);

    // Saddle-free zero-residual initialization: w_priv=0, w_act=0, bias=0, u_act=0,
    // u_priv ~ U[-0.05, +0.05] -> exact Q_priv(s,a) = V_priv_ema(s) at step 0 while d_u_act != 0.
    std::vector<float> h_init(total_numel_, 0.0F);
    if (rank_ > 0) {
        std::mt19937_64 rng(init_seed ^ 0x5652504FULL);
        std::uniform_real_distribution<float> dist(-0.05F, 0.05F);
        for (sz i = off_u_priv_; i < off_u_act_; ++i) {
            h_init[i] = dist(rng);
        }
    }
    std::vector<std::uint8_t> h_wd(total_numel_, 1U);
    for (sz i = off_bias_; i < total_numel_; ++i) {
        h_wd[i] = 0U;
    }
    const std::vector<std::uint8_t> h_lg(total_numel_, 2U);
    cp_vrpo(d_param_, h_init.data(), total_numel_ * sizeof(float), kH2D, stream);
    cp_vrpo(d_ema_, h_init.data(), total_numel_ * sizeof(float), kH2D, stream);
    cp_vrpo(d_wd_mask_, h_wd.data(), total_numel_, kH2D, stream);
    cp_vrpo(d_lr_grp_, h_lg.data(), total_numel_, kH2D, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 vrpo init sync");
}

kernels::V71VrpoQHeadViews V71VrpoQHeadTrainer::make_views(
    const float* base_p,
    float* grad_p
) const noexcept {
    kernels::V71VrpoQHeadViews v{};
    v.w_priv = base_p + off_w_priv_;
    v.w_act = base_p + off_w_act_;
    v.u_priv = (rank_ > 0) ? (base_p + off_u_priv_) : nullptr;
    v.u_act = (rank_ > 0) ? (base_p + off_u_act_) : nullptr;
    v.bias = base_p + off_bias_;
    if (grad_p != nullptr) {
        v.d_w_priv = grad_p + off_w_priv_;
        v.d_w_act = grad_p + off_w_act_;
        v.d_u_priv = (rank_ > 0) ? (grad_p + off_u_priv_) : nullptr;
        v.d_u_act = (rank_ > 0) ? (grad_p + off_u_act_) : nullptr;
        v.d_bias = grad_p + off_bias_;
    }
    return v;
}

void V71VrpoQHeadTrainer::compute_adv_and_blend(
    V71SemiMdpArchive& arch,
    std::uint32_t num_decs,
    int num_games,
    const V71PpoOptions& opt,
    const V71RlPhaseValues& ph,
    float blend_w,
    V71VrpoGenDiag& diag_out,
    cudaStream_t stream
) {
    diag_out = {};
    diag_out.blend_weight = double{blend_w};
    if (num_decs == 0U || num_games <= 0 || arch.actor_cand_logp == nullptr) {
        return;
    }
    const int nd = static_cast<int>(std::min(num_decs, cap_dec_));
    const int ca = static_cast<int>(cap_act_);

    // 1. Build residual base logits = log(kyoku_start_p4 + 1e-5) + old_value4_logits (C1 priv EMA).
    kernels::launch_v71_vrpo_build_base_logits(
        arch.kyoku_start_p4,
        arch.old_value4_logits,
        arch.old_value4,
        d_base_logits_,
        nd,
        stream
    );

    // 2. Evaluate frozen EMA bilinear Q-head over all legal candidates of this generation.
    kernels::V71VrpoQHeadConfig qcfg{};
    qcfg.batch = nd;
    qcfg.cand_cap = ca;
    qcfg.priv_dim = kPrivFeatDim;
    qcfg.act_dim = kActionWidth;
    qcfg.rank = rank_;
    qcfg.ppo_lambda = ph.lambda_sp;
    qcfg.ppo_lambda_lg = ph.lambda_lg;
    qcfg.use_sigma_sp_centered = true;
    kernels::V71VrpoQHeadViews qv = make_views(d_ema_, nullptr);
    qv.priv_f32 = arch.priv_f32;
    qv.desc_i8 = arch.desc_i8;
    qv.offsets = arch.offsets;
    qv.legal_count = arch.legal_count;
    qv.base_logits_v4 = d_base_logits_;
    qv.step_flags = arch.step_flags;
    qv.q_pred_out = d_q_pred_;
    kernels::launch_v71_vrpo_q_head_fwd(qcfg, qv, stream);

    // 3. Expected SARSA(lambda) VRPO advantage & Q-targets.
    kernels::V71VrpoAdvConfig acfg{};
    acfg.num_games = num_games;
    acfg.num_decs = nd;
    acfg.cand_cap = ca;
    acfg.gamma = opt.gamma;
    acfg.gae_lambda = opt.gae_lambda;
    acfg.ppo_lambda = ph.lambda_sp;
    acfg.ppo_lambda_lg = ph.lambda_lg;
    acfg.grp_blend = opt.grp_blend;
    acfg.td_scale = 1.0F;
    acfg.use_sigma_sp_centered = true;
    kernels::V71VrpoAdvViews av{};
    av.traj_head = arch.traj_head;
    av.prev_dec = arch.prev_dec;
    av.offsets = arch.offsets;
    av.legal_count = arch.legal_count;
    av.chosen_idx = arch.chosen_idx;
    av.round_id = arch.round_id;
    av.step_flags = arch.step_flags;
    av.actor_cand_logp = arch.actor_cand_logp;
    av.q_priv_cand = d_q_pred_;
    av.kyoku_term_p4 = arch.kyoku_term_p4;
    av.ranks4 = arch.d_ranks4;
    av.v_exp_out = d_v_exp_;
    av.adv_vrpo_out = d_adv_vrpo_;
    av.q_target_out = d_q_target_;
    av.actor_weight_out = d_vrpo_aw_;
    av.d_diag_out = d_diag_;
    av.honba_id = arch.honba_id;
    kernels::launch_v71_vrpo_expected_sarsa_adv(acfg, av, stream);

    // 4. Blend VRPO advantages into archive advantages once past warmup.
    if (blend_w > 0.0F) {
        kernels::launch_v71_vrpo_blend_adv(
            arch.adv,
            d_adv_vrpo_,
            arch.legal_count,
            std::clamp(blend_w, 0.0F, 1.0F),
            nd,
            stream
        );
    }

    float* const h_diag = h_diag_pin_.get();
    cp_vrpo(h_diag, d_diag_, static_cast<sz>(kVrpoDiagCount) * sizeof(float), kD2H, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 vrpo adv diag sync");
    const auto cnt = double{h_diag[kVrpoDiagCountIdx]};
    if (cnt > 0.0) {
        const double mean = double{h_diag[kVrpoDiagSumAdv]} / cnt;
        const double var = std::max(0.0, double{h_diag[kVrpoDiagSumAdvSq]} / cnt - mean * mean);
        diag_out.adv_std = std::sqrt(var);
        diag_out.q_adv_mean = double{h_diag[kVrpoDiagSumQAdv]} / cnt;
    }
}

void V71VrpoQHeadTrainer::train_gen(
    const V71SemiMdpArchive& arch,
    std::uint32_t num_decs,
    const V71PpoOptions& opt,
    const V71RlPhaseValues& ph,
    std::uint64_t /*gen_seed*/,
    const V71VrpoDdpHook* ddp,
    V71VrpoGenDiag& diag_out,
    cudaStream_t stream
) {
    if (num_decs == 0U || opt.vrpo_steps_per_gen <= 0 || opt.vrpo_lr <= 0.0F) {
        return;
    }
    const int nd = static_cast<int>(std::min(num_decs, cap_dec_));
    const int ca = static_cast<int>(cap_act_);
    const int steps = std::max(1, opt.vrpo_steps_per_gen);
    const int world = (ddp != nullptr && ddp->world_size > 1) ? ddp->world_size : 1;
    const int eff_slice = std::min(nd, std::max(16, (nd + steps - 1) / steps));
    const int span = std::max(1, nd - eff_slice + 1);

    double loss_sum = 0.0;
    std::uint64_t loss_cnt = 0U;
    double gn_sum = 0.0;
    std::uint64_t done_steps = 0U;
    float* const h_loss_buf = h_diag_pin_.get() + static_cast<sz>(kVrpoDiagCount);
    float* const h_gnsq_buf = h_loss_buf + kHistChunk;
    std::uint32_t* const h_nf_buf = h_nf_pin_.get();

    // Enqueue VRPO steps in chunks of up to kHistChunk (64) with ZERO mid-chunk host syncs:
    // after DDP gradient allreduce, d_grad_ (and thus d_gn_sq_/d_nf_) is identical across ranks,
    // and launch_v71_cautious_adamw_step guards on *d_nf_ != 0 || !isfinite(*d_gn_sq_) on-device.
    for (int base_st = 0; base_st < steps; base_st += static_cast<int>(kHistChunk)) {
        const int chunk_n = std::min(static_cast<int>(kHistChunk), steps - base_st);
        const std::uint32_t step_before_chunk = opt_step_;
        for (int loc = 0; loc < chunk_n; ++loc) {
            const int st = base_st + loc;
            const auto lu = static_cast<sz>(loc);
            const int off_d = (nd > eff_slice) ? ((st * eff_slice) % span) : 0;
            const int b = std::min(eff_slice, nd - off_d);
            cuda_check(
                cudaMemsetAsync(d_grad_, 0, total_numel_ * sizeof(float), stream),
                "v71 vrpo zero grad"
            );
            kernels::V71VrpoQHeadConfig qcfg{};
            qcfg.batch = b;
            qcfg.cand_cap = ca;
            qcfg.priv_dim = kPrivFeatDim;
            qcfg.act_dim = kActionWidth;
            qcfg.rank = rank_;
            qcfg.ppo_lambda = ph.lambda_sp;
            qcfg.ppo_lambda_lg = ph.lambda_lg;
            qcfg.huber_delta = std::max(opt.vrpo_huber_delta, 1.0e-3F);
            qcfg.loss_scale = 1.0F / static_cast<float>(b * world);
            qcfg.use_sigma_sp_centered = true;

            kernels::V71VrpoQHeadViews qv = make_views(d_param_, d_grad_);
            qv.priv_f32 = arch.priv_f32 + static_cast<sz>(off_d) * static_cast<sz>(kPrivFeatDim);
            qv.desc_i8 = arch.desc_i8;
            qv.offsets = arch.offsets + static_cast<sz>(off_d);
            qv.legal_count = arch.legal_count + static_cast<sz>(off_d);
            qv.chosen_idx = arch.chosen_idx + static_cast<sz>(off_d);
            qv.base_logits_v4 = d_base_logits_ + static_cast<sz>(off_d) * 4U;
            qv.step_flags = arch.step_flags + static_cast<sz>(off_d);
            if (opt.vrpo_use_huber) {
                qv.q_target = d_q_target_ + static_cast<sz>(off_d);
            } else {
                qv.q_target_v4 = arch.ret_v4 + static_cast<sz>(off_d) * 4U;
            }
            qv.weight = d_vrpo_aw_ + static_cast<sz>(off_d);
            qv.d_loss_out = d_loss_ + lu;
            kernels::launch_v71_vrpo_q_head_bwd(qcfg, qv, stream);

            if (ddp != nullptr && ddp->allreduce_sum_f32 != nullptr && world > 1) {
                ddp->allreduce_sum_f32(ddp->ctx, d_grad_, total_numel_, stream);
            }
            kernels::launch_v71_grad_norm_sq(
                d_grad_,
                total_numel_,
                d_gn_sq_ + lu,
                d_nf_ + lu,
                stream
            );

            ++opt_step_;
            kernels::CautiousAdamWConfig ac{};
            ac.total_numel = total_numel_;
            ac.step = opt_step_;
            ac.lr_enc = opt.vrpo_lr;
            ac.lr_scorer = opt.vrpo_lr;
            ac.lr_critic = opt.vrpo_lr;
            ac.beta1 = opt.beta1;
            ac.beta2 = opt.critic_beta2;
            ac.weight_decay = opt.critic_wd;
            ac.max_grad_norm = 1.0F;
            ac.cautious = true;
            kernels::CautiousAdamWViews av{};
            av.param_f32 = d_param_;
            av.grad_f32 = d_grad_;
            av.m_f32 = d_m_;
            av.v_f32 = d_v_;
            av.apply_wd_mask = d_wd_mask_;
            av.lr_group_id = d_lr_grp_;
            av.grad_norm_sq = d_gn_sq_ + lu;
            av.nonfinite_flag = d_nf_ + lu;
            kernels::launch_v71_cautious_adamw_step(ac, av, stream);
            kernels::launch_v71_ema_update(
                d_ema_,
                d_param_,
                total_numel_,
                ph.critic_ema_decay,
                stream
            );
        }

        const auto cn = static_cast<sz>(chunk_n);
        cp_vrpo(h_loss_buf, d_loss_, cn * sizeof(float), kD2H, stream);
        cp_vrpo(h_gnsq_buf, d_gn_sq_, cn * sizeof(float), kD2H, stream);
        cp_vrpo(h_nf_buf, d_nf_, cn * sizeof(std::uint32_t), kD2H, stream);
        cuda_check(cudaStreamSynchronize(stream), "v71 vrpo chunk sync");

        // Gate opt_step_ strictly on the post-allreduce GPU gradient guard (d_nf_/d_gn_sq_),
        // never on rank-local d_loss_, so DDP ranks stay bit-locked on opt_step_.
        std::uint32_t chunk_done = 0U;
        for (int loc = 0; loc < chunk_n; ++loc) {
            const auto lu = static_cast<sz>(loc);
            const float hl = h_loss_buf[lu];
            const float hg = h_gnsq_buf[lu];
            const bool grad_nf = (h_nf_buf[lu] != 0U) || !std::isfinite(hg);
            if (grad_nf) {
                continue;
            }
            if (std::isfinite(hl)) {
                loss_sum += double{hl} * static_cast<double>(world);
                ++loss_cnt;
            }
            gn_sum += std::sqrt(std::max(0.0, double{hg}));
            ++chunk_done;
        }
        opt_step_ = step_before_chunk + chunk_done;
        done_steps += static_cast<std::uint64_t>(chunk_done);
    }
    diag_out.q_steps = done_steps;
    if (loss_cnt > 0U) {
        diag_out.q_loss = loss_sum / static_cast<double>(loss_cnt);
    }
    if (done_steps > 0U) {
        diag_out.q_grad_norm = gn_sum / static_cast<double>(done_steps);
    }
}

void V71VrpoQHeadTrainer::save_safetensors(
    const std::filesystem::path& path,
    std::uint64_t updates,
    cudaStream_t stream
) const {
    if (path.empty()) {
        return;
    }
    std::vector<float> hp(total_numel_);
    std::vector<float> he(total_numel_);
    std::vector<float> hm(total_numel_);
    std::vector<float> hv(total_numel_);
    cp_vrpo(hp.data(), d_param_, total_numel_ * sizeof(float), kD2H, stream);
    cp_vrpo(he.data(), d_ema_, total_numel_ * sizeof(float), kD2H, stream);
    cp_vrpo(hm.data(), d_m_, total_numel_ * sizeof(float), kD2H, stream);
    cp_vrpo(hv.data(), d_v_, total_numel_ * sizeof(float), kD2H, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 vrpo save sync");

    auto as_bytes = [](const std::vector<float>& v) {
        return std::as_bytes(std::span<const float>(v.data(), v.size()));
    };
    const std::array<StWriteTensor, 4U> tensors{{
        {"param", StDtype::F32, {total_numel_}, as_bytes(hp)},
        {"ema", StDtype::F32, {total_numel_}, as_bytes(he)},
        {"opt_m", StDtype::F32, {total_numel_}, as_bytes(hm)},
        {"opt_v", StDtype::F32, {total_numel_}, as_bytes(hv)},
    }};
    const std::map<std::string, std::string> meta{
        {"format", "hydra3_v71_vrpo_q"},
        {"rank", std::to_string(rank_)},
        {"opt_step", std::to_string(opt_step_)},
        {"updates", std::to_string(updates)},
    };
    write_safetensors_atomic(path, tensors, meta);
}

bool V71VrpoQHeadTrainer::load_safetensors(
    const std::filesystem::path& path,
    bool reset_opt,
    cudaStream_t stream
) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) {
        return false;
    }
    const SafeTensorsFile st(path);
    const auto p_v = st.view<float>("param", StDtype::F32);
    const auto e_v = st.view<float>("ema", StDtype::F32);
    if (p_v.size() != total_numel_ || e_v.size() != total_numel_) {
        return false;
    }
    cp_vrpo(d_param_, p_v.data(), total_numel_ * sizeof(float), kH2D, stream);
    cp_vrpo(d_ema_, e_v.data(), total_numel_ * sizeof(float), kH2D, stream);
    if (!reset_opt && st.has_tensor("opt_m") && st.has_tensor("opt_v")) {
        const auto m_v = st.view<float>("opt_m", StDtype::F32);
        const auto v_v = st.view<float>("opt_v", StDtype::F32);
        if (m_v.size() == total_numel_ && v_v.size() == total_numel_) {
            cp_vrpo(d_m_, m_v.data(), total_numel_ * sizeof(float), kH2D, stream);
            cp_vrpo(d_v_, v_v.data(), total_numel_ * sizeof(float), kH2D, stream);
            if (const auto it = st.metadata().find("opt_step"); it != st.metadata().end()) {
                opt_step_ = static_cast<std::uint32_t>(std::stoul(it->second));
            }
        }
    } else {
        cuda_check(cudaMemsetAsync(d_m_, 0, total_numel_ * sizeof(float), stream), "vrpo zero m");
        cuda_check(cudaMemsetAsync(d_v_, 0, total_numel_ * sizeof(float), stream), "vrpo zero v");
        opt_step_ = 0U;
    }
    cuda_check(cudaStreamSynchronize(stream), "v71 vrpo load sync");
    return true;
}

}  // namespace hydra3::v71
