#pragma once

#include "world_physics_batch.hpp"

namespace hydra3::tpu_host {

struct InjectWorldsBatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u16> priv_extra_u16;
    AlignedSlab<float> deal_in_prob;
    AlignedSlab<float> expected_ron_pts;
    AlignedSlab<float> ron_util_delta;
    AlignedSlab<float> ron_util_delta_red5;
    AlignedSlab<float> oorasu_ron_ev;
};

namespace belief_detail {

inline void inject_worlds_dealin_no_priv_extra(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    int K,
    std::size_t gu_tot,
    std::size_t total_u,
    int total,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    u64 seed,
    const float* pf,
    const H3Grp2Mlp& vgrp,
    bool do_ron_u,
    const Tables& tables,
    const RuleConfig& rules,
    InjectWorldsBatchResult& out
) {
    const auto ku = static_cast<std::size_t>(K);
    if (G >= std::max(8, sp.num_threads() * 4)) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            [&](int lo, int hi) {
                belief_detail::FastPrivExtraRootCtx ctx;
                for (int g = lo; g < hi; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    const State& root = roots[g];
                    const int hero = root.current_player & 3;
                    belief_detail::build_fast_priv_extra_root_ctx(root, rules, ctx);

                    int nv = 0;
                    bool filt = false;
                    const u8* wv_g = world_valid_g_k ? (world_valid_g_k + gu * ku) : nullptr;
                    if (wv_g != nullptr) {
                        for (int k = 0; k < K; ++k) {
                            nv += (wv_g[k] != 0U) ? 1 : 0;
                        }
                        if (nv > 0) {
                            filt = true;
                        }
                    }
                    const int vcnt = filt ? nv : K;

                    belief_detail::FastDealInGameCtx gctx{};
                    gctx.vgrp = &vgrp;
                    gctx.pf = pf;
                    gctx.do_ron_u = do_ron_u;
                    if (do_ron_u) {
                        gctx.cr_g = agari_cert_rules_from_rule_config(
                            rules,
                            static_cast<int>(root.round.round_limit),
                            kTargetScore * 100
                        );
                        for (int p = 0; p < 4; ++p) {
                            gctx.iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
                        }
                        gctx.bu_g = vgrp.eval_state(root, pf, gctx.cr_g).util[hero];
                    }

                    int hits[34] = {};
                    float pts_sum[34] = {};
                    float du_sum[34] = {};
                    float up_sum[34] = {};
                    float dur_sum[3] = {};
                    const belief_detail::FastDealInAccum
                        acc{hits, pts_sum, du_sum, up_sum, dur_sum};
                    const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                    const std::size_t base = gu * ku;
                    for (int k = 0; k < K; ++k) {
                        if (filt && wv_g[k] == 0U) {
                            continue;
                        }
                        const u64 wseed =
                            splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
                        (void)belief_detail::eval_world_dealin_swar(
                            tables,
                            rules,
                            root,
                            ctx,
                            gctx,
                            worlds_g_k_4x37 + (base + static_cast<std::size_t>(k)) * 148U,
                            wseed,
                            acc
                        );
                    }

                    const float inv_k = 1.0F / static_cast<float>(std::max(1, vcnt));
                    float* dst_di = out.deal_in_prob.ptr + gu * 34U;
                    float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
                    float* dst_du = out.ron_util_delta.ptr + gu * 34U;
                    float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
                    float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
                    for (int t = 0; t < 34; ++t) {
                        dst_di[t] = static_cast<float>(hits[t]) * inv_k;
                        if (do_ron_u) {
                            dst_pts[t] =
                                (hits[t] > 0) ? (pts_sum[t] / static_cast<float>(hits[t])) : 0.0F;
                            dst_du[t] = du_sum[t] * inv_k;
                            dst_ev[t] = (hits[t] > 0) ? (up_sum[t] / static_cast<float>(hits[t]))
                                                      : gctx.bu_g;
                        } else {
                            dst_pts[t] = 0.0F;
                            dst_du[t] = 0.0F;
                            dst_ev[t] = 0.0F;
                        }
                    }
                    for (int sr = 0; sr < 3; ++sr) {
                        dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
                    }
                }
            }
        );
        return;
    }

    std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
    std::vector<belief_detail::FastDealInGameCtx> game_ctxs(gu_tot);
    std::vector<int> valid_cnt(gu_tot, K);
    std::vector<u8> use_filt(gu_tot, 0U);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& r = roots[g];
        const int hero = r.current_player & 3;
        belief_detail::build_fast_priv_extra_root_ctx(r, rules, root_ctxs[gu]);
        if (world_valid_g_k != nullptr) {
            int nv = 0;
            const u8* wv_g = world_valid_g_k + gu * ku;
            for (int k = 0; k < K; ++k) {
                nv += (wv_g[k] != 0U) ? 1 : 0;
            }
            if (nv > 0) {
                use_filt[gu] = 1U;
                valid_cnt[gu] = nv;
            }
        }
        auto& gctx = game_ctxs[gu];
        gctx.vgrp = &vgrp;
        gctx.pf = pf;
        gctx.do_ron_u = do_ron_u;
        if (do_ron_u) {
            gctx.cr_g = agari_cert_rules_from_rule_config(
                rules,
                static_cast<int>(r.round.round_limit),
                kTargetScore * 100
            );
            for (int p = 0; p < 4; ++p) {
                gctx.iw[p] = static_cast<u8>(r.round.init_wind[p] & 3);
            }
            gctx.bu_g = vgrp.eval_state(r, pf, gctx.cr_g).util[hero];
        }
    }
    std::vector<u64> world_dealin_mask(total_u, 0ULL);
    std::vector<float> world_pts;
    std::vector<float> world_du;
    std::vector<float> world_upost;
    std::vector<float> world_du_r5;
    if (do_ron_u) {
        world_pts.assign(total_u * 34U, 0.0F);
        world_du.assign(total_u * 34U, 0.0F);
        world_upost.assign(total_u * 34U, 0.0F);
        world_du_r5.assign(total_u * 3U, 0.0F);
    }
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                if (world_valid_g_k != nullptr && use_filt[gu] != 0U &&
                    world_valid_g_k[idx_u] == 0U) {
                    continue;
                }
                const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                const u64 wseed =
                    splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
                const belief_detail::FastDealInAccum acc{
                    nullptr,
                    do_ron_u ? (world_pts.data() + idx_u * 34U) : nullptr,
                    do_ron_u ? (world_du.data() + idx_u * 34U) : nullptr,
                    do_ron_u ? (world_upost.data() + idx_u * 34U) : nullptr,
                    do_ron_u ? (world_du_r5.data() + idx_u * 3U) : nullptr
                };
                world_dealin_mask[idx_u] = belief_detail::eval_world_dealin_swar(
                    tables,
                    rules,
                    roots[g],
                    root_ctxs[gu],
                    game_ctxs[gu],
                    worlds_g_k_4x37 + idx_u * 148U,
                    wseed,
                    acc
                );
            }
        }
    );
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        int hits[34] = {};
        float pts_sum[34] = {};
        float du_sum[34] = {};
        float up_sum[34] = {};
        float dur_sum[3] = {};
        const std::size_t base = gu * ku;
        for (int k = 0; k < K; ++k) {
            const std::size_t wk = base + static_cast<std::size_t>(k);
            const u64 mask = world_dealin_mask[wk];
            for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
                const int t = std::countr_zero(m);
                ++hits[t];
                if (do_ron_u) {
                    pts_sum[t] += world_pts[wk * 34U + static_cast<std::size_t>(t)];
                    du_sum[t] += world_du[wk * 34U + static_cast<std::size_t>(t)];
                    up_sum[t] += world_upost[wk * 34U + static_cast<std::size_t>(t)];
                    if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                        dur_sum[sr] += world_du_r5[wk * 3U + static_cast<std::size_t>(sr)];
                    }
                }
            }
        }
        const float inv_k = 1.0F / static_cast<float>(std::max(1, valid_cnt[gu]));
        float* dst_di = out.deal_in_prob.ptr + gu * 34U;
        float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
        float* dst_du = out.ron_util_delta.ptr + gu * 34U;
        float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
        float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
        for (int t = 0; t < 34; ++t) {
            dst_di[t] = static_cast<float>(hits[t]) * inv_k;
            if (do_ron_u) {
                dst_pts[t] = (hits[t] > 0) ? (pts_sum[t] / static_cast<float>(hits[t])) : 0.0F;
                dst_du[t] = du_sum[t] * inv_k;
                dst_ev[t] =
                    (hits[t] > 0) ? (up_sum[t] / static_cast<float>(hits[t])) : game_ctxs[gu].bu_g;
            } else {
                dst_pts[t] = 0.0F;
                dst_du[t] = 0.0F;
                dst_ev[t] = 0.0F;
            }
        }
        for (int sr = 0; sr < 3; ++sr) {
            dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
        }
    }
    return;
}

}  // namespace belief_detail

}  // namespace hydra3::tpu_host
