#pragma once

#include "world_physics.hpp"

namespace hydra3::tpu_host {

// namespace belief_detail

using belief_detail::compute_world_physics_one;
using belief_detail::kRonTier2MinBp;
using belief_detail::kRonTier3MinBp;
using belief_detail::kRonYakumanMinBp;
using belief_detail::kWorldPhysW3Bp10Mask;
using belief_detail::kWorldPhysW3HasYakumanShift;
using belief_detail::kWorldPhysW3MaxBp10Shift;
using belief_detail::kWorldPhysW3MaxTierShift;
using belief_detail::kWorldPhysW3MeanBp10Shift;
using belief_detail::kWorldPhysW3MeanTierShift;
using belief_detail::kWorldPhysW3NLrMask;
using belief_detail::kWorldPhysW3NLrWaitsShift;
using belief_detail::kWorldPhysW3TierMask;
using belief_detail::pack_world_phys_word3;
using belief_detail::ron_bp_to_tier;
using belief_detail::unpack_world_phys_w3_has_yakuman;
using belief_detail::unpack_world_phys_w3_max_bp10;
using belief_detail::unpack_world_phys_w3_max_tier;
using belief_detail::unpack_world_phys_w3_mean_bp10;
using belief_detail::unpack_world_phys_w3_mean_tier;
using belief_detail::unpack_world_phys_w3_n_lr_waits;

struct WorldPhysicsBatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u32> phys_u32;
};

struct TrueRonSettlementBatchResult {
    int G = 0;
    AlignedSlab<u8> ron_tier_u8;  // [G, 3, 34]
    AlignedSlab<float> ron_pts_f32;  // [G, 3, 34]
    AlignedSlab<u8> opp_is_dealer_u8;  // [G, 3]
    AlignedSlab<u8> opp_is_riichi_u8;  // [G, 3]
    AlignedSlab<u8> valid_u8;  // [G]
};

// Offline supervised label & diagnostic extractor over full ground-truth MahCu
// states. Evaluates exact omote-only Ron settlement (zero ura-dora shuffle) for
// each relative opponent o in {0,1,2} and normal discard face f in {0..33}.
// NEVER call at inference!
inline TrueRonSettlementBatchResult compute_true_ron_settlement_batch(
    BeliefSearchPool& sp,
    const mahcu::State* roots,
    int G,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    if (G < 0) {
        throw std::invalid_argument("compute_true_ron_settlement_batch: G must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("compute_true_ron_settlement_batch: null roots");
    }
    TrueRonSettlementBatchResult out{};
    out.G = G;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    out.ron_tier_u8.allocate(gu_tot * 102U);
    out.ron_pts_f32.allocate(gu_tot * 102U);
    out.opp_is_dealer_u8.allocate(gu_tot * 3U);
    out.opp_is_riichi_u8.allocate(gu_tot * 3U);
    out.valid_u8.allocate(gu_tot);

    const Tables& tables = sp.tables();
    auto run_range = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            belief_detail::compute_true_ron_settlement_one(
                tables,
                rules,
                roots[g],
                out.ron_tier_u8.ptr + gu * 102U,
                out.ron_pts_f32.ptr + gu * 102U,
                out.opp_is_dealer_u8.ptr + gu * 3U,
                out.opp_is_riichi_u8.ptr + gu * 3U,
                out.valid_u8.ptr[gu]
            );
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            run_range
        );
    } else {
        run_range(0, G);
    }
    return out;
}

inline TrueRonSettlementBatchResult compute_true_ron_settlement_batch(
    BeliefSearchPool& sp,
    const std::vector<mahcu::State>& roots,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    return compute_true_ron_settlement_batch(
        sp,
        roots.data(),
        static_cast<int>(roots.size()),
        rules
    );
}

inline WorldPhysicsBatchResult compute_world_physics_batch(
    BeliefSearchPool& sp,
    const mahcu::State* roots,
    int G,
    const u8* worlds_4x37,
    int K,
    const u8* world_valid = nullptr,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("compute_world_physics_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("compute_world_physics_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_4x37 == nullptr) {
        throw std::invalid_argument("compute_world_physics_batch: null worlds_4x37");
    }
    WorldPhysicsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0 || K == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    const std::size_t total_u = gu_tot * static_cast<std::size_t>(K);
    out.phys_u32.allocate(total_u * 12U);

    const Tables& tables = sp.tables();
    std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
    auto build_ctxs = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            belief_detail::build_fast_priv_extra_root_ctx(
                roots[g],
                rules,
                root_ctxs[static_cast<std::size_t>(g)]
            );
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            build_ctxs
        );
    } else {
        build_ctxs(0, G);
    }

    const int total = G * K;
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const auto idx_u = static_cast<std::size_t>(idx);
                u32* dst = out.phys_u32.ptr + idx_u * 12U;
                if (world_valid != nullptr && world_valid[idx_u] == 0U) {
                    std::memset(dst, 0, 12U * sizeof(u32));
                    continue;
                }
                const int g = idx / K;
                const auto gu = static_cast<std::size_t>(g);
                compute_world_physics_one(
                    tables,
                    rules,
                    roots[g],
                    root_ctxs[gu],
                    worlds_4x37 + idx_u * 148U,
                    dst
                );
            }
        }
    );
    return out;
}

}  // namespace hydra3::tpu_host
