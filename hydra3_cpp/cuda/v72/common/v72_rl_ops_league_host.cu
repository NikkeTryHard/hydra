#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"
#include "v72_rl_ops_kernels.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

void launch_v72_param_rel_diff2(
    std::size_t numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out,
    cudaStream_t stream
) {
    if (numel == 0U || param_f32 == nullptr || ema_f32 == nullptr || diff_norm2_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>(((numel + 255U) / 256U < 256U) ? ((numel + 255U) / 256U) : 256U);
    v72_param_rel_diff2_kernel<<<blks, 256U, 0U, stream>>>(
        numel,
        param_f32,
        ema_f32,
        diff_norm2_out
    );
    ck_launch(cudaGetLastError(), "v72_param_rel_diff2");
}

std::vector<std::uint8_t> v72_build_adam_wd_mask(const V72ModelParams& model) {
    std::vector<std::uint8_t> mask(model.total_numel, kRlAdamPadMask);
    for (const auto& sl : model.slices) {
        const std::uint8_t val = slice_is_wd_eligible(sl) ? kRlAdamWdApply : kRlAdamWdExempt;
        const Sz end = std::min(model.total_numel, sl.offset + sl.numel);
        for (Sz i = sl.offset; i < end; ++i) {
            mask[i] = val;
        }
    }
    return mask;
}

std::vector<std::uint8_t> v72_build_league_seat_table(
    int games,
    int n_opp_models,
    const std::vector<std::uint8_t>& slot_model,
    bool balanced_tables,
    float frac_1v3,
    std::uint64_t seed,
    float frac_self
) {
    std::vector<std::uint8_t> h_osm(static_cast<Sz>(std::max(0, games)) * 4U, 255U);
    if (games <= 0 || n_opp_models <= 0) {
        return h_osm;
    }
    U64 lseed = seed ^ static_cast<U64>(0x9E3779B97F4A7C15ULL);
    auto next_u64 = [&]() noexcept -> U64 {
        lseed = (lseed ^ (lseed >> 30U)) * static_cast<U64>(0xBF58476D1CE4E5B9ULL);
        lseed ^= (lseed >> 27U);
        return lseed;
    };
    if (!balanced_tables) {
        const Sz n_slots = std::max<Sz>(1U, slot_model.size());
        for (int g = 0; g < games; ++g) {
            const int hero = g & 3;
            for (int s = 0; s < 4; ++s) {
                if (s == hero) {
                    continue;
                }
                h_osm[static_cast<Sz>(g) * 4U + static_cast<Sz>(s)] =
                    slot_model[static_cast<Sz>(next_u64() % static_cast<U64>(n_slots))];
            }
        }
        return h_osm;
    }

    const float f13 = std::clamp(frac_1v3, 0.0F, 1.0F);
    int n_4self = 0;
    int n_3v1 = 0;
    int n_2v2 = 0;
    int n_1v3 = 0;
    if (frac_self >= 0.0F) {
        const float f_self = std::clamp(frac_self, 0.0F, 1.0F);
        n_4self = std::clamp(
            static_cast<int>(std::lround(static_cast<double>(games) * f_self)),
            0,
            games
        );
        n_1v3 = std::clamp(
            static_cast<int>(std::lround(static_cast<double>(games) * f13)),
            0,
            games - n_4self
        );
        n_3v1 = games - n_4self - n_1v3;
        n_2v2 = 0;
    } else {
        n_1v3 =
            std::clamp(static_cast<int>(std::lround(static_cast<double>(games) * f13)), 0, games);
        const int rem = games - n_1v3;
        n_2v2 = rem / 3;
        n_3v1 = (rem - n_2v2) / 2;
        n_4self = rem - n_2v2 - n_3v1;
    }

    std::vector<int> opp_cnt(static_cast<Sz>(games), 0);
    int idx = 0;
    for (int i = 0; i < n_4self; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 0;
    }
    for (int i = 0; i < n_3v1; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 1;
    }
    for (int i = 0; i < n_2v2; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 2;
    }
    for (int i = 0; i < n_1v3; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 3;
    }
    const int n_non_self = n_3v1 + n_2v2 + n_1v3;
    int slice_start = 0;
    if (n_non_self > 0 && n_non_self < games && games >= 256) {
        const int slice_len = std::min(games, ((n_non_self + 255) / 256) * 256);
        slice_start = games - slice_len;
    }
    for (int i = games - 1; i > slice_start; --i) {
        const int span = i - slice_start + 1;
        const int j = slice_start + static_cast<int>(next_u64() % static_cast<U64>(span));
        std::swap(opp_cnt[static_cast<Sz>(i)], opp_cnt[static_cast<Sz>(j)]);
    }

    const U64 n_opp_u = static_cast<U64>(n_opp_models);
    for (int g = 0; g < games; ++g) {
        const int hero = g & 3;
        const int k_opp = opp_cnt[static_cast<Sz>(g)];
        int seats[3] = {(hero + 1) & 3, (hero + 2) & 3, (hero + 3) & 3};
        for (int i = 2; i > 0; --i) {
            const int j = static_cast<int>(next_u64() % static_cast<U64>(i + 1));
            std::swap(seats[i], seats[j]);
        }
        for (int k = 0; k < k_opp; ++k) {
            const auto m = static_cast<std::uint8_t>(next_u64() % n_opp_u);
            h_osm[static_cast<Sz>(g) * 4U + static_cast<Sz>(seats[k])] = m;
        }
    }
    return h_osm;
}

int v72_league_active_slice_start(const std::vector<std::uint8_t>& h_osm, int games) noexcept {
    if (games < 512 || h_osm.size() < static_cast<Sz>(games) * 4U) {
        return 0;
    }
    const int max_start = ((games - 256) / 256) * 256;
    int first_opp = max_start;
    for (int g = 0; g < max_start; ++g) {
        const Sz base = static_cast<Sz>(g) * 4U;
        if (h_osm[base + 0U] != 255U || h_osm[base + 1U] != 255U || h_osm[base + 2U] != 255U ||
            h_osm[base + 3U] != 255U) {
            first_opp = g;
            break;
        }
    }
    return (first_opp / 256) * 256;
}

void launch_v72_league_slice_pack_cands(const RlLeagueSlicePackArgs& a, cudaStream_t stream) {
    if (a.d_tc_opp_out != nullptr) {
        ck_launch(
            cudaMemsetAsync(a.d_tc_opp_out, 0, sizeof(U32), stream),
            "v72_league_slice_pack_cands zero tc_opp"
        );
    }
    if (a.slice_len <= 0 || a.slice_start < 0 || a.desc_compact_in == nullptr ||
        a.offsets_in == nullptr || a.lc_in == nullptr || a.opp_desc_out == nullptr ||
        a.opp_offsets_out == nullptr || a.d_tc_opp_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.slice_len + 7) / 8);
    v72_league_slice_pack_cands_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_league_slice_pack_cands");
}

void launch_v72_extract_q_rank4_probs_bf16(const RlExtractQRank4ProbsArgs& a, cudaStream_t stream) {
    const int tot = a.tc0 + a.tc1;
    if (tot <= 0 || a.q_rk4_logits == nullptr || a.dst0_bf16 == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((tot + 255) / 256);
    v72_extract_q_rank4_probs_bf16_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_extract_q_rank4_probs_bf16");
}

void launch_v72_q_pub_rank4_distill_bwd(const RlQPubRank4DistillBwdArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.offsets == nullptr || a.legal_count == nullptr || a.old_logp == nullptr ||
        a.actor_q_pub_logits == nullptr || a.priv_q_rk4_probs_bf16 == nullptr ||
        a.d_q_pub_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_q_pub_rank4_distill_bwd_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_q_pub_rank4_distill_bwd");
}

void launch_v72_extract_priv_vh_probs_bf16(const RlExtractPrivVhProbsArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_extract_priv_vh_probs_bf16_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_extract_priv_vh_probs_bf16");
}

void launch_v72_blend_actor_vh_rank4(const RlBlendActorVhRank4Args& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.src_rk4_soft == nullptr || a.priv_v_rk4_bf16 == nullptr ||
        a.dst_rk4_soft == nullptr) {
        return;
    }
    const int rows = a.batch * 4;
    const unsigned int blks = static_cast<unsigned int>((rows + 255) / 256);
    v72_blend_actor_vh_rank4_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_blend_actor_vh_rank4");
}

void launch_v72_smooth_gpa_eq12(
    const RlSmoothGpaEq12Args& a,
    bool cautious_wd,
    cudaStream_t stream
) {
    if (a.total_numel == 0U || a.y_f32 == nullptr || a.z_f32 == nullptr || a.y_old_f32 == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.total_numel + 255U) / 256U);
    v72_smooth_gpa_eq12_kernel<<<blks, 256U, 0U, stream>>>({a, cautious_wd});
    ck_launch(cudaGetLastError(), "v72_smooth_gpa_eq12");
}

void launch_v72_smooth_gpa_eq12(const RlSmoothGpaEq12Args& a, cudaStream_t stream) {
    launch_v72_smooth_gpa_eq12(a, false, stream);
}

void launch_v72_recover_gpa_primal_x(const RlRecoverGpaPrimalXArgs& a, cudaStream_t stream) {
    if (a.numel == 0U || a.y_f32 == nullptr || a.z_f32 == nullptr || a.x_out_f32 == nullptr) {
        return;
    }
    const Sz vecs = (a.numel + 3U) / 4U;
    const unsigned int blks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_recover_gpa_primal_x_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_recover_gpa_primal_x");
}

void launch_v72_cap_l2_norm_f32(const RlCapL2NormArgs& a, cudaStream_t stream) {
    if (a.numel <= 0 || !(a.max_norm > 0.0F) || a.vec_f32 == nullptr) {
        return;
    }
    v72_cap_l2_norm_f32_kernel<<<1U, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_cap_l2_norm_f32");
}

void v72_recover_gpa_primal_x(
    const V72ModelParams& actor,
    const float* y_f32,
    const float* z_f32,
    float* x_out_f32,
    float mu_y,
    float nap_w_out_cap,
    cudaStream_t stream
) {
    if (actor.master_f32 == nullptr || actor.total_numel == 0U || y_f32 == nullptr ||
        z_f32 == nullptr || x_out_f32 == nullptr) {
        return;
    }
    launch_v72_recover_gpa_primal_x({y_f32, z_f32, x_out_f32, actor.total_numel, mu_y}, stream);
    const int W = actor.cfg.width;
    if (actor.f32.w_sb1 != nullptr) {
        const Sz off_sb1 = static_cast<Sz>(actor.f32.w_sb1 - actor.master_f32);
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            x_out_f32 + off_sb1,
            nullptr,
            1.0e-6F,
            stream,
            nullptr
        );
    }
    if (actor.f32.w_sb2 != nullptr) {
        const Sz off_sb2 = static_cast<Sz>(actor.f32.w_sb2 - actor.master_f32);
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            x_out_f32 + off_sb2,
            nullptr,
            1.0e-6F,
            stream,
            nullptr
        );
    }
    if (nap_w_out_cap > 0.0F && actor.f32.w_scorer_out != nullptr) {
        const Sz off_wout = static_cast<Sz>(actor.f32.w_scorer_out - actor.master_f32);
        launch_v72_cap_l2_norm_f32(
            {x_out_f32 + off_wout, nullptr, nullptr, W, nap_w_out_cap},
            stream
        );
    }
    if (actor.cfg.enable_s3_equiv) {
        v72_project_s3_equiv_flat(actor, x_out_f32, stream);
    }
}

}  // namespace hydra3::v72
