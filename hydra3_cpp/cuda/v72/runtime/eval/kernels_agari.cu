#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

// Zero-spill 0-ply RC-7 AgariOrder.CERTIFIED clamp (1 warp/slot, <3 us, STACK: 0).
// Exact match to search_opd_tpu.py:114-130:
//   - cb_tsumo = tok[38, 114] > 0.5F (exact 32-bit ura-DP CertBottom Tsumo)
//   - cb_ron   = (tok[38, 116] > 0.5F) && !(tok[34, 94] > 0.5F) && !(tok[38, 17] > 0.5F)
//                (strictly non-Riichi & non-Haitei still-4th-ends Ron; NEVER masks Riichi Ron!)
//   - ct       = tok[38, 115] > 0.5F (guaranteed 1st-place CertTop win)
// Safety-guarded so an empty/illegal action mask can NEVER occur!
__global__ void __launch_bounds__(128, 6) v72_eval_apply_agari_cert_0ply_kernel(
    EvalAgariCert0PlyArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    if (slot >= a.active_n) {
        return;
    }
    const int lc = static_cast<int>(a.lc[slot]);
    if (lc < 2) {
        return;
    }
    const Sz slot_base = static_cast<Sz>(slot) * static_cast<Sz>(kV72PublicWireFloats);
    const Sz m38 = slot_base + 38U * static_cast<Sz>(kV72PublicWireWidth);
    const Sz s34 = slot_base + 34U * static_cast<Sz>(kV72PublicWireWidth);
    auto bf_at = [&](Sz idx) noexcept -> float {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(a.tok72_compact + idx);
        return __bfloat162float(b);
    };
    const bool cb_tsumo = (bf_at(m38 + 114U) > 0.5F);
    const bool still_4th = (bf_at(m38 + 116U) > 0.5F);
    const bool hero_riichi = (bf_at(s34 + 94U) > 0.5F);
    const bool is_haitei = (bf_at(m38 + 17U) > 0.5F);
    const bool cb_ron = still_4th && !hero_riichi && !is_haitei;
    const bool ct = (bf_at(m38 + 115U) > 0.5F);
    if (!cb_tsumo && !cb_ron && !ct) {
        return;
    }

    const U32 off = a.offsets[slot];
    U32 any_ct_l = 0U;
    U32 any_cb_l = 0U;
    U32 any_non_cb_l = 0U;
    for (int k = lane; k < lc; k += 32) {
        const int kind = static_cast<int>(
            a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
        );
        const bool is_tsumo = (kind == mahcu::token_wire_detail::kKindTsumo);
        const bool is_ron = (kind == mahcu::token_wire_detail::kKindRon);
        const bool is_cb = (cb_tsumo && is_tsumo) || (cb_ron && is_ron);
        const bool is_ct = ct && (is_tsumo || is_ron);
        if (is_ct) {
            any_ct_l = 1U;
        }
        if (is_cb) {
            any_cb_l = 1U;
        } else {
            any_non_cb_l = 1U;
        }
    }
    const bool has_ct = (__ballot_sync(kFullMask, any_ct_l != 0U) != 0U);
    const bool has_cb = (__ballot_sync(kFullMask, any_cb_l != 0U) != 0U);
    const bool has_non_cb = (__ballot_sync(kFullMask, any_non_cb_l != 0U) != 0U);

    constexpr float kMaskNegInf = -1.0e20F;
    if (has_ct) {
        for (int k = lane; k < lc; k += 32) {
            const int kind = static_cast<int>(
                a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
            );
            const bool is_ct = (kind == mahcu::token_wire_detail::kKindTsumo) ||
                (kind == mahcu::token_wire_detail::kKindRon);
            if (!is_ct) {
                a.logits_io[off + static_cast<U32>(k)] = kMaskNegInf;
            }
        }
    } else if (has_cb && has_non_cb) {
        for (int k = lane; k < lc; k += 32) {
            const int kind = static_cast<int>(
                a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
            );
            const bool is_cb = (cb_tsumo && kind == mahcu::token_wire_detail::kKindTsumo) ||
                (cb_ron && kind == mahcu::token_wire_detail::kKindRon);
            if (is_cb) {
                a.logits_io[off + static_cast<U32>(k)] = kMaskNegInf;
            }
        }
    }
}

}  // namespace hydra3::v72

namespace hydra3::v72::eval_detail {

void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
) {
    if (active_n <= 0 || tok72_compact == nullptr || desc_compact == nullptr ||
        offsets == nullptr || lc == nullptr || logits_io == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((active_n + 3) / 4);
    v72_eval_apply_agari_cert_0ply_kernel<<<blks, 128U, 0U, stream>>>(
        {tok72_compact, desc_compact, offsets, lc, logits_io, active_n}
    );
    ck(cudaGetLastError(), "v72_eval_apply_agari_cert_0ply");
}

}  // namespace hydra3::v72::eval_detail
