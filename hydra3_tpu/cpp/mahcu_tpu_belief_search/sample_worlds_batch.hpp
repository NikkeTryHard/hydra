#pragma once

#include "inject_worlds.hpp"

namespace hydra3::tpu_host {

struct SampleWorldsBatchOpts {
    u64 seed = 0ULL;
    float defensive_temp = 1.35F;
    int defensive_count = 0;
    float defensive_anchor_frac = 0.15F;
    bool enable_non_riichi_shanten_match = true;
    float b2_logit_bias = 0.0F;
    bool constructive_tenpai = false;
    bool b2_is_nwm = false;
};

struct SampleWorldsBatchResult {
    int G = 0;
    int K = 0;
    std::int64_t raw_riichi_invalid = 0;
    AlignedSlab<u8> worlds_4x37;
    AlignedSlab<u8> world_valid;
    AlignedSlab<float> log_lik_delta;
    AlignedSlab<i32> riichi_mask;
    AlignedSlab<i32> zone_sz;
    AlignedSlab<i32> unseen_37;
};

inline SampleWorldsBatchResult sample_conserved_worlds_b1_b2_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const float* b1_g_4x37,
    const float* b2_g_3x34,
    int K,
    const SampleWorldsBatchOpts& opts = SampleWorldsBatchOpts{},
    const u8* genbutsu_g_3x34 = nullptr,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2_batch: null roots");
    }
    SampleWorldsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    out.riichi_mask.allocate(static_cast<std::size_t>(G));
    out.zone_sz.allocate(static_cast<std::size_t>(G) * 4U);
    out.unseen_37.allocate(static_cast<std::size_t>(G) * 37U);

    const int def_n = (opts.defensive_count < 0)
        ? ((K >= 4 && opts.defensive_anchor_frac > 0.0F)
               ? clamp_int(
                     static_cast<int>(
                         std::lround(static_cast<float>(K) * opts.defensive_anchor_frac)
                     ),
                     1,
                     K - 1
                 )
               : 0)
        : clamp_int(opts.defensive_count, 0, K);
    const int k_main = K - def_n;
    const float safe_temp = std::max(opts.defensive_temp, 1.0e-3F);
    const float def_inv_t = 1.0F / safe_temp;
    const bool has_mis = (K > 0) && (b1_g_4x37 != nullptr) && (def_n > 0) &&
        (std::fabs(static_cast<double>(safe_temp) - 1.0) > 1.0e-6);
    const bool use_constructive = opts.constructive_tenpai || constructive_tenpai;
    const bool use_b2_nwm = opts.b2_is_nwm || b2_is_nwm;

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    std::vector<belief_detail::BeliefGameMeta> metas(static_cast<std::size_t>(G));
    auto fill_meta = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const u8* gb_g = genbutsu_g_3x34 ? (genbutsu_g_3x34 + gu * 102U) : nullptr;
            const float* b1_g = (has_mis && b1_g_4x37) ? (b1_g_4x37 + gu * 148U) : nullptr;
            belief_detail::build_belief_game_meta(roots[g], rules, gb_g, b1_g, metas[gu]);
            if (K > 0) {
                const float* b1_hoist = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_hoist = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
                belief_detail::hoist_belief_game_meta_caches(
                    metas[gu],
                    b1_hoist,
                    b2_hoist,
                    opts.b2_logit_bias,
                    use_b2_nwm
                );
            }
            out.riichi_mask.ptr[gu] = static_cast<i32>(metas[gu].riichi_mask);
            i32* z_dst = out.zone_sz.ptr + gu * 4U;
            for (int z = 0; z < 4; ++z) {
                z_dst[z] = static_cast<i32>(metas[gu].zone_sz[z]);
            }
            i32* u_dst = out.unseen_37.ptr + gu * 37U;
            for (int t = 0; t < 37; ++t) {
                u_dst[t] = static_cast<i32>(metas[gu].unseen_37[t]);
            }
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            fill_meta
        );
    } else {
        fill_meta(0, G);
    }

    if (K == 0) {
        return out;
    }

    const std::size_t total_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    out.worlds_4x37.allocate(total_u * 148U);
    out.world_valid.allocate(total_u);
    out.log_lik_delta.allocate(total_u);

    std::vector<double> s_b1_buf(has_mis ? total_u : 0U, 0.0);
    std::atomic<std::int64_t> raw_inv_total{0};

    const int total = G * K;
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            std::int64_t loc_raw_inv = 0;
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int kw = idx % K;
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                const auto& meta = metas[gu];
                const float* b1_g = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_g = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
                const u64 g_seed = opts.seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                const bool is_def = (kw >= k_main);

                u8 w4[4][37] = {};
                u8 constructed_mask = 0U;
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    b1_g,
                    b2_g,
                    g_seed,
                    kw,
                    is_def,
                    def_inv_t,
                    opts.b2_logit_bias,
                    w4,
                    nullptr,
                    &tables,
                    use_constructive,
                    use_b2_nwm,
                    &roots[g],
                    &rules,
                    &constructed_mask
                );
                const u8 rmask_u8 = static_cast<u8>(meta.riichi_mask & 7);
                const bool all_riichi_constructed =
                    (rmask_u8 == 0U) || ((constructed_mask & rmask_u8) == rmask_u8);
                const bool raw_inv = !all_riichi_constructed &&
                    belief_detail::has_any_riichi_invalid(tables, w4, meta.riichi_mask);
                if (raw_inv) {
                    ++loc_raw_inv;
                }
                if (meta.riichi_mask != 0 && raw_inv) {
                    u8 mutated_opp_mask = 0U;
                    (void)belief_detail::repair_riichi_world_swar(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        g_seed,
                        kw,
                        b1_g,
                        b2_g,
                        0.35F,
                        0.65F,
                        opts.b2_logit_bias,
                        use_b2_nwm,
                        &mutated_opp_mask
                    );
                    constructed_mask &= static_cast<u8>(~mutated_opp_mask);
                }
                if (opts.enable_non_riichi_shanten_match) {
                    belief_detail::refine_non_riichi_shanten_swar(
                        tables,
                        w4,
                        meta,
                        b1_g,
                        b2_g,
                        g_seed,
                        kw,
                        is_def,
                        opts.b2_logit_bias,
                        &roots[g],
                        &rules,
                        use_b2_nwm,
                        constructed_mask
                    );
                }
                float fur_pen = 0.0F;
                const bool valid =
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz) &&
                    (all_riichi_constructed ||
                     belief_detail::eval_world_riichi_post_repair(
                         tables,
                         w4,
                         meta.riichi_mask,
                         meta.genb,
                         fur_pen
                     ));
                std::memcpy(out.worlds_4x37.ptr + idx_u * 148U, w4, 148U);
                out.world_valid.ptr[idx_u] = valid ? 1U : 0U;
                out.log_lik_delta.ptr[idx_u] = valid ? fur_pen : 0.0F;
                if (has_mis && valid) {
                    double sb = 0.0;
                    for (int z = 0; z < 4; ++z) {
                        for (int t = 0; t < 37; ++t) {
                            if (w4[z][t] != 0U) {
                                sb += static_cast<double>(w4[z][t]) * meta.log_b1[z][t];
                            }
                        }
                    }
                    s_b1_buf[idx_u] = sb;
                }
            }
            if (loc_raw_inv != 0) {
                raw_inv_total.fetch_add(loc_raw_inv, std::memory_order_relaxed);
            }
        }
    );
    out.raw_riichi_invalid = raw_inv_total.load(std::memory_order_relaxed);

    if (!has_mis) {
        return out;
    }

    // Exact balance-heuristic MIS defensive IS weight + exact partial furiten
    // penalty (P1-02 + P1-03 + P2-04: zero B1^1.25 global double-counting).
    const double inv_t_d = 1.0 / static_cast<double>(safe_temp);
    const double gap_d = 1.0 - inv_t_d;

    auto fill_ll = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const std::size_t base = static_cast<std::size_t>(g) * static_cast<std::size_t>(K);
            const u8* wv_g = out.world_valid.ptr + base;
            const double* sb_g = s_b1_buf.data() + base;
            float* ll_g = out.log_lik_delta.ptr + base;

            int n_main_v = 0;
            double max_d = -std::numeric_limits<double>::infinity();
            for (int kw = 0; kw < k_main; ++kw) {
                if (wv_g[kw] != 0U) {
                    const double d = -gap_d * sb_g[kw];
                    if (d > max_d) {
                        max_d = d;
                    }
                    ++n_main_v;
                }
            }

            if (k_main > 0 && n_main_v > 0) {
                double sum_e = 0.0;
                for (int kw = 0; kw < k_main; ++kw) {
                    if (wv_g[kw] != 0U) {
                        sum_e += std::exp((-gap_d * sb_g[kw]) - max_d);
                    }
                }
                const double log_z_ratio = max_d + std::log(sum_e / static_cast<double>(n_main_v));
                const double r = static_cast<double>(def_n) / static_cast<double>(K);
                const double log_1mr = std::log(1.0 - r);
                const double log_r = std::log(r);
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] == 0U) {
                        ll_g[kw] = 0.0F;
                        continue;
                    }
                    const double diff = -gap_d * sb_g[kw] - log_z_ratio;
                    const double ll_mis = -belief_detail::logaddexp_d(log_1mr, log_r + diff);
                    ll_g[kw] = static_cast<float>(ll_mis + static_cast<double>(ll_g[kw]));
                }
            } else {
                int n_v = 0;
                double mean_s = 0.0;
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] != 0U) {
                        mean_s += sb_g[kw];
                        ++n_v;
                    }
                }
                if (n_v > 0) {
                    mean_s /= static_cast<double>(n_v);
                }
                for (int kw = 0; kw < K; ++kw) {
                    if (wv_g[kw] == 0U) {
                        ll_g[kw] = 0.0F;
                        continue;
                    }
                    const double ll_is = gap_d * (sb_g[kw] - mean_s);
                    ll_g[kw] = static_cast<float>(ll_is + static_cast<double>(ll_g[kw]));
                }
            }
        }
    };
    if (G >= 16) {
        sp.pool()
            .parallel_for_dynamic(G, belief_detail::compute_chunk(G, sp.num_threads(), 4), fill_ll);
    } else {
        fill_ll(0, G);
    }
    return out;
}

}  // namespace hydra3::tpu_host
