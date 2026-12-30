#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl.hpp"
#include "v71_ppo_internal.hpp"

namespace hydra3::v71::ppo_detail {

namespace {

using P4 = std::array<float, 4>;
using GM = V71GrpMarkovTable;
using std::tie;
using std::tuple;

constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr std::size_t kCrnK = static_cast<std::size_t>(kCrnKeyCount);  // 128 = 16 rounds * 8 honba

template <class... Ts>
void jf(const char* k, double v, Ts... r) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(r) > 0U) {
        jf(r...);
    }
}

void cp_ppo(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind k, cudaStream_t s) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, k, s), "ppo v71 memcpy");
    }
}

[[nodiscard]] P4 rank_onehot(std::uint8_t rk) noexcept {
    P4 out{};
    out[(rk >= 1U && rk <= 4U) ? static_cast<std::size_t>(rk - 1U) : std::size_t{3U}] = 1.0F;
    return out;
}

[[nodiscard]] P4 softmax4_residual(const float* qk, const float* dz) noexcept {
    P4 z{};
    for (std::size_t c = 0U; c < 4U; ++c) {
        z[c] = std::log(std::max(qk[c], 0.0F) + 1e-5F) + (std::isfinite(dz[c]) ? dz[c] : 0.0F);
    }
    const float mx = std::ranges::max(z);
    const P4 p{std::exp(z[0] - mx), std::exp(z[1] - mx), std::exp(z[2] - mx), std::exp(z[3] - mx)};
    const float sm = p[0] + p[1] + p[2] + p[3];
    const float inv = (sm > 1e-30F) ? (1.0F / sm) : 0.25F;
    return {p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv};
}

[[nodiscard]] bool fill_grp_kyoku_targets(
    const V71PpoGrpContext& ctx,
    std::size_t nd,
    std::uint64_t done_gen,
    const std::uint8_t* h_meta_u8,
    const std::uint16_t* h_slot,
    const std::uint8_t* h_ranks4,
    const int* h_scores4,
    std::vector<V71KyokuTransition>* deferred_tr = nullptr
) {
    V71PpoGrpScratch& sc = *ctx.scratch;
    V71SemiMdpArchive& arch = *ctx.arch;
    kernels::V71MbGatherViews& gv = *ctx.gather_views;
    const std::size_t tg =
        static_cast<std::size_t>(ctx.sp_games) + static_cast<std::size_t>(ctx.lg_games);
    const auto gk = [&](std::size_t d) noexcept {
        return std::size_t{h_slot[d]} * kCrnK + std::min<std::size_t>(h_meta_u8[nd + d], 15U) * 8U +
            std::min<std::size_t>(h_meta_u8[nd * 4U + d], 7U);
    };

    sc.kyoku_seen.assign(tg * kCrnK, 0U);
    std::vector<std::uint32_t> unique_rows;
    for (std::size_t d = 0U; d < nd; ++d) {
        if (const std::size_t k = gk(d); k < tg * kCrnK && sc.kyoku_seen[k] == 0U) {
            sc.kyoku_seen[k] = 1U;
            unique_rows.push_back(static_cast<std::uint32_t>(d));
        }
    }

    std::vector<V71KyokuState> ks(tg * kCrnK);
    std::vector<V71KyokuTransition> tr;
    const std::size_t tok_bytes = static_cast<std::size_t>(ctx.opt->minibatch) * 2496U * 4U;
    const std::size_t cap_sum = std::max<std::size_t>(
        1U,
        std::min<std::size_t>(
            tok_bytes / sizeof(kernels::V71KyokuTokenSummary),
            static_cast<std::size_t>(arch.cap_dec)
        )
    );
    auto* d_sum = reinterpret_cast<kernels::V71KyokuTokenSummary*>(gv.dst_tok_f32);
    std::vector<kernels::V71KyokuTokenSummary> h_sum(std::min(cap_sum, unique_rows.size()));
    for (std::size_t pos = 0U; pos < unique_rows.size(); pos += cap_sum) {
        const std::size_t n = std::min(cap_sum, unique_rows.size() - pos);
        cp_ppo(ctx.d_perm, unique_rows.data() + pos, n * 4U, kH2D, ctx.stream);
        kernels::launch_v71_extract_kyoku_summary(
            arch.packed_tokens,
            ctx.d_perm,
            d_sum,
            static_cast<int>(n),
            ctx.stream
        );
        cp_ppo(h_sum.data(), d_sum, n * sizeof(kernels::V71KyokuTokenSummary), kD2H, ctx.stream);
        cuda_check(cudaStreamSynchronize(ctx.stream), "ppo v71 grp kyoku summary");
        for (std::size_t i = 0U; i < n; ++i) {
            const std::size_t r = unique_rows[pos + i];
            const std::size_t sl = h_slot[r];
            const auto& sm = h_sum[i];
            const auto hb = static_cast<std::uint8_t>(
                std::clamp<long>(std::lround(sm.honba_raw * 8.0F), 0L, 15L)
            );
            const auto ky = static_cast<std::uint8_t>(
                std::clamp<long>(std::lround(sm.kyotaku_raw * 4.0F), 0L, 15L)
            );
            V71KyokuState st{};
            st.grand_kyoku = std::min<std::uint8_t>(h_meta_u8[nd + r], 15U);
            st.honba = hb;
            st.kyotaku = ky;
            std::array<std::uint8_t, 4> fr{};
            for (std::size_t q = 0U; q < 4U; ++q) {
                const std::size_t pseat = (std::size_t{h_meta_u8[r]} + q) & 3U;
                const auto dv = static_cast<int>(std::lround(sm.score_raw[q] * 8192.0F));
                st.scores[pseat] = 25000 + dv;
                st.init_wind[pseat] = (sm.init_wind_code[q] < 4U)
                    ? sm.init_wind_code[q]
                    : static_cast<std::uint8_t>(pseat);
                fr[q] = static_cast<std::uint8_t>(std::clamp<int>(h_ranks4[sl * 4U + q], 1, 4) - 1);
            }
            ks[gk(r)] = st;
            if (std::cmp_less(sl, ctx.sp_games)) {
                tr.push_back({st, fr});
            }
        }
    }

    const bool has_grp = ctx.grp->has_offline_model() || (ctx.grp->online_sample_count() > 0U);
    sc.next_kyoku.assign(tg * kCrnK, std::int16_t{-1});
    sc.kyoku_marginals.resize(has_grp ? (tg * kCrnK) : 0U);
    std::vector<V71KyokuState> gseq;
    std::vector<std::size_t> gkeys;
    gseq.reserve(32U);
    gkeys.reserve(32U);
    for (std::size_t sl = 0U; sl < tg; ++sl) {
        int nxt = -1;
        for (int ky = kCrnKeyCount - 1; ky >= 0; --ky) {
            const std::size_t k = sl * kCrnK + static_cast<std::size_t>(ky);
            sc.next_kyoku[k] = static_cast<std::int16_t>(nxt);
            if (sc.kyoku_seen[k] != 0U) {
                nxt = ky;
            }
        }
        if (has_grp) {
            gseq.clear();
            gkeys.clear();
            for (int ky = 0; ky < kCrnKeyCount; ++ky) {
                const std::size_t k = sl * kCrnK + static_cast<std::size_t>(ky);
                if (sc.kyoku_seen[k] != 0U) {
                    gseq.push_back(ks[k]);
                    gkeys.push_back(k);
                }
            }
            if (!gseq.empty()) {
                const auto seq_marg = ctx.grp->predict_blended_marginals_seq(gseq);
                const std::size_t sn = std::min(gkeys.size(), seq_marg.size());
                for (std::size_t t = 0U; t < sn; ++t) {
                    sc.kyoku_marginals[gkeys[t]] = seq_marg[t];
                }
            }
        }
    }

    if (!tr.empty()) {
        if (deferred_tr != nullptr) {
            *deferred_tr = std::move(tr);
        } else {
            ctx.grp->record_transitions(tr);
            const int rf = ctx.opt->grp_refresh_every;
            if (!ctx.grp->has_offline_model() ||
                (rf > 0 && ((done_gen + 1U) % static_cast<std::uint64_t>(rf) == 0U))) {
                ctx.grp->refresh_online_table();
            }
        }
    }

    sc.h_kyoku_start_p4.assign(nd * 4U, 0.25F);
    std::vector<float> h_kt4(has_grp ? (nd * 4U) : 0U, 0.0F);
    std::vector<float> h_sd(nd, 0.0F);
    for (std::size_t d = 0U; d < nd; ++d) {
        if (const std::size_t sl = h_slot[d]; sl < tg) {
            const std::size_t st = h_meta_u8[d] & 3U;
            const std::size_t k = gk(d);
            const int ny = sc.next_kyoku[k];
            const std::size_t nk = (ny >= 0) ? (sl * kCrnK + static_cast<std::size_t>(ny)) : 0U;
            if (has_grp) {
                const P4 qn =
                    (ny >= 0) ? sc.kyoku_marginals[nk][st] : rank_onehot(h_ranks4[sl * 4U + st]);
                std::copy_n(
                    sc.kyoku_marginals[k][st].begin(),
                    4U,
                    sc.h_kyoku_start_p4.data() + d * 4U
                );
                std::copy_n(qn.begin(), 4U, h_kt4.data() + d * 4U);
            }
            const int sc1 = (ny >= 0) ? ks[nk].scores[st] : h_scores4[sl * 4U + st];
            h_sd[d] =
                std::clamp(static_cast<float>(sc1 - ks[k].scores[st]) / 24000.0F, -1.0F, 1.0F);
        }
    }

    cp_ppo(
        arch.kyoku_start_p4,
        sc.h_kyoku_start_p4.data(),
        (arch.kyoku_start_p4 != nullptr) ? nd * 16U : 0U,
        kH2D,
        ctx.stream
    );
    cp_ppo(
        arch.kyoku_term_p4,
        h_kt4.data(),
        (has_grp && arch.kyoku_term_p4 != nullptr) ? nd * 16U : 0U,
        kH2D,
        ctx.stream
    );
    cp_ppo(
        arch.kyoku_score_delta,
        h_sd.data(),
        (arch.kyoku_score_delta != nullptr) ? nd * 4U : 0U,
        kH2D,
        ctx.stream
    );
    return has_grp;
}

void fill_opp_crn_residuals(
    const V71PpoGrpContext& ctx,
    bool has_grp,
    const std::uint8_t* h_ranks4,
    float lambda_lg
) {
    V71SemiMdpArchive& a = *ctx.arch;
    const V71PpoGrpScratch& sc = *ctx.scratch;
    if (ctx.lg_games <= 0 || !has_grp || a.crn_kyoku_z == nullptr || a.crn_opp_seen == nullptr ||
        a.crn_opp_v4_logits == nullptr) {
        return;
    }
    const auto spu = static_cast<std::size_t>(ctx.sp_games);
    const std::size_t off = spu * 4U * kCrnK;
    const std::size_t cnt = static_cast<std::size_t>(ctx.lg_games) * 4U * kCrnK;
    std::vector<float> hz(cnt);
    std::vector<std::uint8_t> hs(cnt);
    std::vector<float> hl(cnt * 4U);
    cp_ppo(hz.data(), a.crn_kyoku_z + off, cnt * 4U, kD2H, ctx.stream);
    cp_ppo(hs.data(), a.crn_opp_seen + off, cnt, kD2H, ctx.stream);
    cp_ppo(hl.data(), a.crn_opp_v4_logits + off * 4U, cnt * 16U, kD2H, ctx.stream);
    cuda_check(cudaStreamSynchronize(ctx.stream), "ppo v71 opp crn d2h");

    const float blend = std::clamp(ctx.opt->grp_blend, 0.0F, 1.0F);
    const float inv_b = 1.0F - blend;
    for (std::size_t li = 0U; li < cnt; ++li) {
        const std::size_t sl = spu + li / (4U * kCrnK);
        const std::size_t st = (li / kCrnK) & 3U;
        const std::size_t k = sl * kCrnK + (li % kCrnK);
        if (hs[li] != 0U && !std::isfinite(hz[li]) && sc.kyoku_seen[k] != 0U) {
            const int ny = sc.next_kyoku[k];
            const std::size_t nk = (ny >= 0) ? (sl * kCrnK + static_cast<std::size_t>(ny)) : 0U;
            const P4 g_oh = rank_onehot(h_ranks4[sl * 4U + st]);
            P4 qn = g_oh;
            if (ny >= 0 && blend > 0.0F) {
                for (std::size_t r = 0U; r < 4U; ++r) {
                    qn[r] = inv_b * g_oh[r] + blend * sc.kyoku_marginals[nk][st][r];
                }
            }
            const P4 po = softmax4_residual(sc.kyoku_marginals[k][st].data(), hl.data() + li * 4U);
            hz[li] = GM::centered_utility(qn, lambda_lg) - GM::centered_utility(po, lambda_lg);
        }
    }
    cp_ppo(a.crn_kyoku_z + off, hz.data(), cnt * 4U, kH2D, ctx.stream);
}

[[nodiscard]] std::array<std::array<double, 5>, 6> accumulate_critic_diag(
    const float* ov,
    const std::uint8_t* u8p,
    int n,
    float lam,
    float lam_lg
) noexcept {
    const auto nd = static_cast<std::size_t>(n);
    std::array<std::array<double, 5>, 6> a{};
    const float eff_lg = (lam_lg > 0.0F) ? lam_lg : lam;
    for (std::size_t d = 0U; d < nd; ++d) {
        if (const auto wt = double{ov[nd * 8U + d]}; wt > 0.0) {
            const float* po = ov + d * 4U;
            const float* pr = ov + (nd + d) * 4U;
            const bool is_lg = (u8p[nd * 2U + d] & kStepFlagIsLeague) != 0U;
            const float ld = is_lg ? eff_lg : lam;
            const double t = double{GM::centered_utility({pr[0], pr[1], pr[2], pr[3]}, ld)};
            const double e = double{GM::centered_utility({po[0], po[1], po[2], po[3]}, ld)} - t;
            const std::array<double, 5> dv{wt, wt * t, wt * t * t, wt * e, wt * e * e};
            const std::size_t rb = (u8p[nd + d] < 4U) ? 1U : ((u8p[nd + d] >= 7U) ? 2U : 5U);
            for (const std::size_t i :
                 {std::size_t{0U}, is_lg ? std::size_t{4U} : std::size_t{3U}, rb}) {
                for (std::size_t k = 0U; k < 5U; ++k) {
                    a[i][k] += dv[k];
                }
            }
        }
    }
    return a;
}

void apply_critic_diag_acc(
    const std::array<std::array<double, 5>, 6>& a,
    V71PpoGenMetrics& out
) noexcept {
    const auto calc_ev = [](const std::array<double, 5>& row) noexcept {
        const double w = row[0];
        if (w <= 1.0e-9) {
            return 0.0;
        }
        const double vt = std::max(row[2] / w - (row[1] / w) * (row[1] / w), 1.0e-12);
        return 1.0 - std::max(row[4] / w - (row[3] / w) * (row[3] / w), 0.0) / vt;
    };
    const auto calc_bias = [](const std::array<double, 5>& row) noexcept {
        return (row[0] > 0.0) ? (row[3] / row[0]) : 0.0;
    };
    out.critic_ev = calc_ev(a[0]);
    out.critic_ev_east = calc_ev(a[1]);
    out.critic_ev_s4 = calc_ev(a[2]);
    out.critic_bias = calc_bias(a[0]);
    out.sp_critic_bias = calc_bias(a[3]);
    out.lg_critic_bias = calc_bias(a[4]);
}

[[nodiscard]] bool run_ppo_adv_core(
    const V71PpoGrpContext& ctx,
    std::size_t num_decs,
    std::uint64_t done_gen,
    const V71RlPhaseValues& ph,
    const V71CrnEmaState* crn_ema_ro,
    std::vector<std::uint8_t>& h_u8,
    std::vector<float>& h_f,
    V71PpoAdvRankStats* deferred_stats
) {
    const std::size_t nd = num_decs;
    const V71PpoOptions& o = *ctx.opt;
    V71SemiMdpArchive& a = *ctx.arch;
    const int ng = ctx.sp_games + ctx.lg_games;
    std::vector<std::uint16_t> h_sl(nd);
    std::vector<std::uint8_t> h_rk4(static_cast<std::size_t>(ng) * 4U);
    std::vector<int> h_sc4(static_cast<std::size_t>(ng) * 4U);
    cp_ppo(h_sl.data(), a.slot, nd * 2U, kD2H, ctx.stream);
    std::fill_n(h_u8.data() + nd * 4U, nd, std::uint8_t{0U});
    const std::array<const std::uint8_t*, 5>
        u8s{a.seat, a.round_id, a.step_flags, a.legal_count, a.honba_id};
    for (std::size_t k = 0U; k < 5U; ++k) {
        cp_ppo(h_u8.data() + nd * k, u8s[k], (u8s[k] != nullptr) ? nd : 0U, kD2H, ctx.stream);
    }
    cp_ppo(h_f.data(), a.old_value4, nd * 16U, kD2H, ctx.stream);
    cp_ppo(h_rk4.data(), a.d_ranks4, static_cast<std::size_t>(ng) * 4U, kD2H, ctx.stream);
    cp_ppo(h_sc4.data(), a.d_scores4, static_cast<std::size_t>(ng) * 16U, kD2H, ctx.stream);
    cuda_check(cudaStreamSynchronize(ctx.stream), "ppo v71 meta d2h");

    const bool hg = fill_grp_kyoku_targets(
        ctx,
        nd,
        done_gen,
        h_u8.data(),
        h_sl.data(),
        h_rk4.data(),
        h_sc4.data(),
        (deferred_stats != nullptr) ? &deferred_stats->grp_transitions : nullptr
    );
    const auto ni = static_cast<int>(nd);
    const float gb = hg ? o.grp_blend : 0.0F;
    kernels::V71RlAdvConfig ac{ng, ni, o.crn_group, o.gamma, o.gae_lambda, ph.lambda_sp, gb};
    ac.ppo_lambda_lg = ph.lambda_lg;
    ac.style_call_bonus = o.style_call_bonus;
    ac.style_riichi_bonus = o.style_riichi_bonus;
    ac.style_opp_riichi_call_penalty = o.style_opp_riichi_call_penalty;
    ac.style_deal_in_penalty = o.style_deal_in_penalty;
    ac.style_clip_abs = o.style_clip_abs;
    if (crn_ema_ro != nullptr) {
        tie(ac.crn_use_ema_beta, ac.crn_beta_sp, ac.crn_beta_lg) =
            tuple{true, crn_ema_ro->sp.beta_weights(), crn_ema_ro->lg.beta_weights()};
        ac.crn_mu_sp = static_cast<float>(crn_ema_ro->sp.mu_ema);
        ac.crn_mu_lg = static_cast<float>(crn_ema_ro->lg.mu_ema);
    }
    kernels::V71RlAdvViews av{};
    tie(av.traj_head, av.prev_dec, av.legal_count, av.round_id, av.step_flags, av.slot, av.seat) =
        tie(a.traj_head, a.prev_dec, a.legal_count, a.round_id, a.step_flags, a.slot, a.seat);
    tie(av.old_value4, av.kyoku_term_p4, av.ranks4, av.adv_out, av.ret_v4_out) =
        tuple{a.old_value4, hg ? a.kyoku_term_p4 : nullptr, a.d_ranks4, a.adv, a.ret_v4};
    tie(av.actor_weight_out, av.critic_weight_out, av.sigma_sp_buf, av.honba_id) =
        tie(a.actor_weight, a.critic_weight, a.d_sigma_sp, a.honba_id);
    tie(av.kyoku_start_p4, av.old_value4_logits, av.crn_kyoku_z, av.crn_stats_out) =
        tuple{hg ? a.kyoku_start_p4 : nullptr, a.old_value4_logits, a.crn_kyoku_z, a.d_crn_stats};
    av.offsets = a.offsets;
    av.desc_i8 = a.desc_i8;
    av.chosen_idx = a.chosen_idx;
    kernels::launch_v71_semi_mdp_gae_grp(ac, av, ctx.stream);
    fill_opp_crn_residuals(ctx, hg, h_rk4.data(), ph.lambda_lg);
    kernels::launch_v71_kyoku_crn_loo_shrink(ac, av, ctx.stream);
    kernels::launch_v71_dr_grpo_norm(ac, av, ctx.stream);

    const bool r_ov = hg && (a.old_value4_logits != nullptr);
    std::vector<float> h_ovl(r_ov ? (nd * 4U) : 0U);
    std::array<float, 16> h_crn{};
    const bool u_crn = (crn_ema_ro != nullptr) && (a.d_crn_stats != nullptr);
    cp_ppo(h_ovl.data(), a.old_value4_logits, r_ov ? nd * 16U : 0U, kD2H, ctx.stream);
    cp_ppo(h_f.data() + nd * 4U, a.ret_v4, nd * 16U, kD2H, ctx.stream);
    cp_ppo(h_f.data() + nd * 8U, a.critic_weight, nd * 4U, kD2H, ctx.stream);
    cp_ppo(h_crn.data(), a.d_crn_stats, u_crn ? sizeof(h_crn) : 0U, kD2H, ctx.stream);
    cuda_check(cudaStreamSynchronize(ctx.stream), "ppo v71 adv sync");
    if (r_ov) {
        const float* qp4 = ctx.scratch->h_kyoku_start_p4.data();
        for (std::size_t d = 0U; d < nd; ++d) {
            const P4 p4 = softmax4_residual(qp4 + d * 4U, h_ovl.data() + d * 4U);
            std::copy_n(p4.begin(), 4U, h_f.data() + d * 4U);
        }
    }
    if (deferred_stats != nullptr) {
        deferred_stats->has_crn_stats = u_crn;
        std::ranges::copy(h_crn, deferred_stats->crn_stats.begin());
        deferred_stats->critic_diag_acc =
            accumulate_critic_diag(h_f.data(), h_u8.data(), ni, ph.lambda_sp, ph.lambda_lg);
    }
    return hg;
}

}  // namespace

bool run_ppo_adv_and_critic_diag(
    const V71PpoGrpContext& ctx,
    std::size_t num_decs,
    std::uint64_t done_gen,
    const V71RlPhaseValues& ph,
    V71CrnEmaState* crn_ema,
    std::vector<std::uint8_t>& h_u8,
    std::vector<float>& h_f,
    V71PpoGenMetrics& out
) {
    V71PpoAdvRankStats stats{};
    const bool hg = run_ppo_adv_core(ctx, num_decs, done_gen, ph, crn_ema, h_u8, h_f, &stats);
    if (!stats.grp_transitions.empty()) {
        ctx.grp->record_transitions(stats.grp_transitions);
        const int rf = ctx.opt->grp_refresh_every;
        if (!ctx.grp->has_offline_model() ||
            (rf > 0 && ((done_gen + 1U) % static_cast<std::uint64_t>(rf) == 0U))) {
            ctx.grp->refresh_online_table();
        }
    }
    out.grp_samples = ctx.grp->online_sample_count();
    if (stats.has_crn_stats && crn_ema != nullptr) {
        crn_ema->sp.update_from_stats(stats.crn_stats.data());
        crn_ema->lg.update_from_stats(stats.crn_stats.data() + 8U);
        out.crn_beta_sp = double{crn_ema->sp.beta_weights()[1]};
        out.crn_beta_lg = double{crn_ema->lg.beta_weights()[1]};
    }
    apply_critic_diag_acc(stats.critic_diag_acc, out);
    return hg;
}

bool run_ppo_adv_and_critic_diag_rank(
    const V71PpoGrpContext& ctx,
    std::size_t num_decs,
    std::uint64_t done_gen,
    const V71RlPhaseValues& ph,
    const V71CrnEmaState* crn_ema_ro,
    std::vector<std::uint8_t>& h_u8,
    std::vector<float>& h_f,
    V71PpoAdvRankStats& stats_out
) {
    stats_out = V71PpoAdvRankStats{};
    return run_ppo_adv_core(ctx, num_decs, done_gen, ph, crn_ema_ro, h_u8, h_f, &stats_out);
}

void finalize_ppo_adv_ddp_stats(
    V71GrpMarkovTable& grp,
    std::uint64_t done_gen,
    int grp_refresh_every,
    V71CrnEmaState* crn_ema,
    std::span<const V71PpoAdvRankStats> rank_stats,
    V71PpoGenMetrics& out
) {
    bool any_tr = false;
    bool any_crn = false;
    std::array<float, 16> crn_sum{};
    std::array<std::array<double, 5>, 6> diag_sum{};
    for (const auto& rs : rank_stats) {
        if (!rs.grp_transitions.empty()) {
            grp.record_transitions(rs.grp_transitions);
            any_tr = true;
        }
        if (rs.has_crn_stats) {
            any_crn = true;
            for (std::size_t k = 0U; k < 16U; ++k) {
                crn_sum[k] += rs.crn_stats[k];
            }
        }
        for (std::size_t i = 0U; i < 6U; ++i) {
            for (std::size_t k = 0U; k < 5U; ++k) {
                diag_sum[i][k] += rs.critic_diag_acc[i][k];
            }
        }
    }
    if (any_tr &&
        (!grp.has_offline_model() ||
         (grp_refresh_every > 0 &&
          ((done_gen + 1U) % static_cast<std::uint64_t>(grp_refresh_every) == 0U)))) {
        grp.refresh_online_table();
    }
    out.grp_samples = grp.online_sample_count();
    if (any_crn && crn_ema != nullptr) {
        crn_ema->sp.update_from_stats(crn_sum.data());
        crn_ema->lg.update_from_stats(crn_sum.data() + 8U);
        out.crn_beta_sp = double{crn_ema->sp.beta_weights()[1]};
        out.crn_beta_lg = double{crn_ema->lg.beta_weights()[1]};
    }
    apply_critic_diag_acc(diag_sum, out);
}

void probe_v71_g1_heads(
    const V71PolicyParams& actor,
    V71TrainWorkspace& tws,
    float* d_g1,
    int last_batch,
    cudaStream_t stream,
    V71PpoGenMetrics& out
) {
    const V71PolicyParams& p = actor;
    cudaStream_t s = stream;
    const int bp = std::min(last_batch, 64);
    if (bp <= 0) {
        return;
    }
    const V71ModelConfig& cf = p.config();
    const auto nh = static_cast<std::size_t>(cf.heads);
    const std::size_t tot = static_cast<std::size_t>(cf.depth) * nh;
    const DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_w3 = (p.precision() == PrecisionMode::Bf16Sr) && dev_prof.is_g4 &&
        ((cf.width % 8) == 0) && ((cf.ff % 8) == 0) && (tws.v_bank_bf16 != nullptr) &&
        !tws.blocks.empty() && (tws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w4_base = g4_w3 && (cf.head_dim() == 64);
    std::vector<float> hg(tot * 4U);
    cuda_check(cudaMemsetAsync(d_g1, 0, tot * 16U, s), "ppo v71 zero g1");
    for (int l = 0; l < cf.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& bk = tws.blocks[lu];
        const auto& b_ids = p.ids().blocks[lu];
        float* dg = d_g1 + lu * nh * 4U;
        __nv_bfloat16* out_bf16 =
            (tws.dx_tmp0_bf16 != nullptr) ? tws.dx_tmp0_bf16 : bk.attn_gated_bf16;
        if (dev_prof.is_h100 && g4_w4_base && bk.qgkv_bf16 != nullptr && out_bf16 != nullptr) {
            const kernels::AttnG1FusedQkConfig
                fq_cfg{bp, kTokenCount, cf.heads, cf.head_dim(), 0.125F, cf.rms_eps, true};
            const kernels::AttnG1FusedQkFwdViews fq_v{
                bk.qgkv_bf16,
                p.f32_ptr(b_ids.q_norm),
                p.f32_ptr(b_ids.k_norm),
                out_bf16,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                dg
            };
            if (kernels::try_launch_v71_attn_g1_fused_qk_fwd_h100(fq_cfg, fq_v, s)) {
                continue;
            }
        }
        if (g4_w4_base && bk.qgkv_bf16 != nullptr && bk.q_norm_bf16 != nullptr &&
            bk.k_norm_bf16 != nullptr && out_bf16 != nullptr) {
            kernels::AttnG1TcG4FwdViews av{};
            av.out_gated_bf16 = out_bf16;
            av.g1_head_stats = dg;
            av.q_norm_bf16 = bk.q_norm_bf16;
            av.k_norm_bf16 = bk.k_norm_bf16;
            av.qgkv_bf16 = bk.qgkv_bf16;
            kernels::launch_v71_attn_g1_fwd_tc_g4({bp, 39, cf.heads, cf.head_dim(), true}, av, s);
        } else {
            const kernels::AttnG1FwdViews
                av{bk.q_norm, bk.k_norm, bk.qgkv, tws.dx_tmp0, nullptr, nullptr, dg};
            kernels::launch_v71_attn_g1_fwd({bp, 39, cf.heads, cf.head_dim(), true}, av, s);
        }
    }
    cp_ppo(hg.data(), d_g1, tot * 16U, kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "ppo v71 g1 sync");
    const auto en = static_cast<double>(bp * 39 * cf.head_dim());
    const auto lim = static_cast<float>(0.99 * en);
    double mstd = 1.0e9;
    for (std::size_t i = 0U; i < tot; ++i) {
        const float* q = hg.data() + i * 4U;
        const double mn = double{q[0]} / en;
        const double sd = std::sqrt(std::max(0.0, double{q[1]} / en - mn * mn));
        mstd = std::min(mstd, sd);
        out.g1_dead_heads += (sd < 0.01 || q[2] > lim || q[3] > lim) ? 1U : 0U;
    }
    out.g1_min_head_std = (mstd < 1.0e8) ? mstd : 0.0;
}

void emit_ppo_eval_json(
    std::string_view tier,
    std::uint64_t done_gen,
    std::uint64_t opt_step,
    const V71EvalResult& ev,
    bool is_best,
    bool has_best,
    const std::array<double, 3>& best_metrics
) {
    const std::uint64_t dg = done_gen;
    const std::uint64_t os = opt_step;
    const EvalResult& c = ev.core;
    const double orc = ev.cand_opp_riichi_call_rate;
    const double ro = ev.ref_opp_riichi_call_rate;
    const auto ja4 = [](const char* k, const std::array<double, 4>& v) {
        std::print(R"(,"{}":[{:.6f},{:.6f},{:.6f},{:.6f}])", k, v[0], v[1], v[2], v[3]);
    };
    std::print(
        R"({{"event":"ppo_eval","arch":"v7.1","tier":"{}","generation":{},"done_generations":{})",
        tier,
        dg,
        dg
    );
    std::print(R"(,"wall_blocks":{},"completed_hanchan":{})", c.wall_blocks, c.completed_hanchan);
    std::print(R"(,"opt_step":{},"ci_95":[{:.6f},{:.6f}])", os, c.ci_low, c.ci_high);
    std::print(
        R"(,"pt10_ci_95":[{:.6f},{:.6f}],"is_best":{},"promoted":{})",
        c.pt10_ci_low,
        c.pt10_ci_high,
        is_best,
        is_best
    );
    jf("rank_delta", c.rank_delta, "d_star_phoenix", c.d_star_phoenix, "dWin", ev.d_win);
    jf("delta_pt_7d", c.delta_pt_7d, "delta_pt_9d", c.delta_pt_9d, "dHoujuu", ev.d_houjuu);
    jf("candidate_mean_rank", c.candidate_mean_rank, "delta_pt_10d", c.delta_pt_10d);
    jf("prev_best_delta_pt_10d", best_metrics[1], "fixed_vs_rotated_gap", best_metrics[2]);
    if (has_best) {
        jf("best_delta_pt_10d", best_metrics[0]);
    } else {
        std::print(R"(,"best_delta_pt_10d":null)");
    }
    ja4("cand_fuuro_by_round", ev.cand_fuuro_by_round);
    ja4("ref_fuuro_by_round", ev.ref_fuuro_by_round);
    std::print(R"(,"combat":{{"cand_win_per_game":{:.6f})", ev.cand_win_per_game);
    jf("ref_win_per_game", ev.ref_win_per_game, "cand_houjuu_per_game", c.cand_houjuu_per_game);
    jf("ref_houjuu_per_game", c.ref_houjuu_per_game, "cand_riichi_rate", c.cand_riichi_rate);
    jf("cand_call_rate", c.cand_call_rate, "cand_opp_riichi_call_rate", orc);
    std::println(R"(,"ref_opp_riichi_call_rate":{:.6f}}},"elapsed_ms":{:.2f}}})", ro, c.elapsed_ms);
    (void)std::fflush(stdout);
}

}  // namespace hydra3::v71::ppo_detail
