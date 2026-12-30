#include <array>
#include <cstddef>
#include <stdexcept>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

namespace {

void verify_stage_plan_partition(const V71DdpStagePlan& plan, std::size_t total_numel) {
    std::array<V71DdpBucketSpan, kMaxDdpSplitStages * 2U> spans{};
    std::size_t count = 0U;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const int n_sp = plan.bucket_spans[ku];
        if (n_sp < 1 || n_sp > 2) {
            throw std::logic_error("make_v71_ddp_stage_plan: invalid bucket span count");
        }
        for (int j = 0; j < n_sp; ++j) {
            const V71DdpBucketSpan sp = plan.buckets[ku][static_cast<std::size_t>(j)];
            if (sp.numel > 0U) {
                if (count >= spans.size()) {
                    throw std::logic_error("make_v71_ddp_stage_plan: bucket span count overflow");
                }
                spans[count++] = sp;
            }
        }
    }
    for (std::size_t i = 1U; i < count; ++i) {
        const V71DdpBucketSpan key = spans[i];
        std::size_t pos = i;
        while (pos > 0U && spans[pos - 1U].off_elems > key.off_elems) {
            spans[pos] = spans[pos - 1U];
            --pos;
        }
        spans[pos] = key;
    }
    std::size_t cursor = 0U;
    for (std::size_t i = 0U; i < count; ++i) {
        if (spans[i].off_elems != cursor) {
            throw std::logic_error("make_v71_ddp_stage_plan: non-contiguous or overlapping bucket");
        }
        cursor += spans[i].numel;
    }
    if (cursor != total_numel) {
        throw std::logic_error("make_v71_ddp_stage_plan: bucket union != total_numel");
    }
}

}  // namespace

V71DdpStagePlan make_v71_ddp_stage_plan(const V71PolicyParams& params) {
    const V71ModelConfig& cfg = params.config();
    const V71ParamIds& ids = params.ids();
    const auto& specs = params.specs();
    const std::size_t total = params.total_numel();
    const int depth = cfg.depth;
    if (depth <= 0 || ids.pma_q < 0 || ids.attnres_q < 0 ||
        static_cast<int>(ids.blocks.size()) != depth) {
        throw std::invalid_argument("make_v71_ddp_stage_plan: invalid V71PolicyParams layout");
    }

    auto off_of = [&](int id) noexcept -> std::size_t {
        return specs[static_cast<std::size_t>(id)].offset_elems;
    };
    const std::size_t off_ar = off_of(ids.attnres_q);
    const std::size_t off_pma = off_of(ids.pma_q);

    V71DdpStagePlan plan{};
    plan.buckets[0][0] = V71DdpBucketSpan{off_pma, total - off_pma};
    plan.bucket_spans[0] = 1;

    const auto set_stage = [&](int idx, V71EncBwdRange rng, std::size_t lo, std::size_t hi) {
        const auto iu = static_cast<std::size_t>(idx);
        plan.enc_ranges[iu - 1U] = rng;
        plan.buckets[iu][0] = V71DdpBucketSpan{lo, hi - lo};
        plan.bucket_spans[iu] = 1;
    };
    const auto set_final = [&](int idx, V71EncBwdRange rng, std::size_t end_a) {
        const auto iu = static_cast<std::size_t>(idx);
        plan.enc_ranges[iu - 1U] = rng;
        plan.buckets[iu][0] = V71DdpBucketSpan{0U, end_a};
        plan.buckets[iu][1] = V71DdpBucketSpan{off_ar, off_pma - off_ar};
        plan.bucket_spans[iu] = 2;
    };

    if (depth == 8) {
        const std::size_t off_b6 = off_of(ids.blocks[6U].norm_attn);
        const std::size_t off_b4 = off_of(ids.blocks[4U].norm_attn);
        const std::size_t off_b2 = off_of(ids.blocks[2U].norm_attn);
        const std::size_t off_b1 = off_of(ids.blocks[1U].norm_attn);
        const std::size_t off_b0_ff = off_of(ids.blocks[0U].norm_ff);
        const std::size_t off_b0 = off_of(ids.blocks[0U].norm_attn);
        plan.num_stages = 8;
        set_stage(1, V71EncBwdRange{7, 6, true, false, true, true}, off_b6, off_ar);
        set_stage(2, V71EncBwdRange{5, 4, false, false, true, true}, off_b4, off_b6);
        set_stage(3, V71EncBwdRange{3, 2, false, false, true, true}, off_b2, off_b4);
        set_stage(4, V71EncBwdRange{1, 1, false, false, true, true}, off_b1, off_b2);
        // Split Block 0 into FFN (~58% of block 0 params, hidden behind Block 0 Attn bwd)
        // and Attn (~42%), halving the non-overlapped critical AllReduce tail before stem.
        set_stage(5, V71EncBwdRange{0, 0, false, false, true, false}, off_b0_ff, off_b1);
        set_stage(6, V71EncBwdRange{0, 0, false, false, false, true}, off_b0, off_b0_ff);
        // block_hi = 0, block_lo = 1 skips the block loop (block_hi < 0 maps to depth - 1)
        // and runs only the Stem + AttnRes/final_norm tail bucket (251.9 KB).
        set_final(7, V71EncBwdRange{0, 1, false, true, true, true}, off_b0);
    } else if (depth >= 2) {
        const std::size_t off_b1 = off_of(ids.blocks[1U].norm_attn);
        plan.num_stages = 3;
        set_stage(1, V71EncBwdRange{depth - 1, 1, true, false}, off_b1, off_ar);
        set_final(2, V71EncBwdRange{0, 0, false, true}, off_b1);
    } else {
        plan.num_stages = 2;
        set_final(1, V71EncBwdRange{0, 0, true, true}, off_ar);
    }

    verify_stage_plan_partition(plan, total);
    return plan;
}

}  // namespace hydra3::v71
