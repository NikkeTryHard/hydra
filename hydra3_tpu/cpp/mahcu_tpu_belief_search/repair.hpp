#pragma once

#include "pool_pub_copy.hpp"

namespace hydra3::tpu_host {

struct RepairValidateRiichiBatchResult {
    int G = 0;
    int K = 0;
    std::int64_t raw_riichi_invalid = 0;
    AlignedSlab<u8> worlds_4x37;
    AlignedSlab<u8> world_valid;
    AlignedSlab<float> furiten_penalty;
};

inline RepairValidateRiichiBatchResult repair_and_validate_riichi_worlds_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* in_worlds_g_k_4x37,
    int K,
    const u8* genbutsu_g_3x34 = nullptr,
    u64 seed = 0ULL,
    const float* b1_g_4x37 = nullptr,
    const float* b2_g_3x34 = nullptr
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument(
            "repair_and_validate_riichi_worlds_batch: G and K must be >= 0"
        );
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("repair_and_validate_riichi_worlds_batch: null roots");
    }
    if (G > 0 && K > 0 && in_worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("repair_and_validate_riichi_worlds_batch: null worlds_4x37");
    }
    RepairValidateRiichiBatchResult out{};
    out.G = G;
    out.K = K;
    const std::size_t total_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    if (total_u == 0U) {
        return out;
    }
    out.worlds_4x37.allocate(total_u * 148U);
    out.world_valid.allocate(total_u);
    out.furiten_penalty.allocate(total_u);

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    std::vector<belief_detail::BeliefGameMeta> metas(static_cast<std::size_t>(G));
    auto fill_meta = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const u8* gb_g = genbutsu_g_3x34 ? (genbutsu_g_3x34 + gu * 102U) : nullptr;
            belief_detail::build_belief_game_meta(roots[g], rules, gb_g, nullptr, metas[gu]);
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

    const int total = G * K;
    std::atomic<std::int64_t> raw_inv_total{0};
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            std::int64_t loc_raw_inv = 0;
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                const auto& meta = metas[gu];
                const float* b1_g = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_g = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
                u8 w4[4][37];
                std::memcpy(w4, in_worlds_g_k_4x37 + idx_u * 148U, 148U);

                const bool raw_inv =
                    belief_detail::has_any_riichi_invalid(tables, w4, meta.riichi_mask);
                if (raw_inv) {
                    ++loc_raw_inv;
                }
                const bool conserved_pre =
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz);
                if (conserved_pre && meta.riichi_mask != 0 && raw_inv) {
                    const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                    (void)belief_detail::repair_riichi_world_swar(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        g_seed,
                        k,
                        b1_g,
                        b2_g
                    );
                }
                const bool conserved_post = conserved_pre &&
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz);
                float fur_pen = 0.0F;
                const bool valid = conserved_post &&
                    belief_detail::eval_world_riichi_post_repair(
                                       tables,
                                       w4,
                                       meta.riichi_mask,
                                       meta.genb,
                                       fur_pen
                    );
                std::memcpy(out.worlds_4x37.ptr + idx_u * 148U, w4, 148U);
                out.world_valid.ptr[idx_u] = valid ? 1U : 0U;
                out.furiten_penalty.ptr[idx_u] = valid ? fur_pen : 0.0F;
            }
            if (loc_raw_inv != 0) {
                raw_inv_total.fetch_add(loc_raw_inv, std::memory_order_relaxed);
            }
        }
    );
    out.raw_riichi_invalid = raw_inv_total.load(std::memory_order_relaxed);
    return out;
}

}  // namespace hydra3::tpu_host
