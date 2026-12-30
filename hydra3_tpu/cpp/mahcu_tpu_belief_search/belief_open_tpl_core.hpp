#pragma once

#include "belief_constructive_hand.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

struct OpenTplCand {
    ConstructiveFilter flt{};
    u64 miss_mask = 0ULL;
    float weight = 0.0F;
    // 0: fixed filter; 1: atodzuke pon (constant gbf); 2/5/8: atodzuke seq (3*km
    // - 1).
    u8 miss_denom = 0U;
};

struct OpenTplBuilder {
    static constexpr int kMaxCands = 64;
    int av[34] = {};
    float bf[34] = {};
    float log_bf[34] = {};
    OpenTplCand cands[kMaxCands] = {};
    int n_cands = 0;
    int n_av3 = 0;
    int n_nf_av2 = 0;
    int rc_o = 0;
    u64 genb_o = 0ULL;
    const float* wp_34 = nullptr;
    float inv_tot_m1 = 0.0F;
    float inv_tot_m2 = 0.0F;
};

inline bool init_open_tpl_builder(
    OpenTplBuilder& b,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    const int ru[37],
    const OpenTplHoistCtx* hoist_opt = nullptr
) noexcept {
    b.rc_o = rc_o;
    b.genb_o = genb_o;
    b.wp_34 = wp_34;
    const OpenTplRootCache* rc_cache = (hoist_opt != nullptr) ? hoist_opt->b1_cache : nullptr;
    const float hoisted_m2 = (hoist_opt != nullptr) ? hoist_opt->inv_tot_m2 : -1.0F;
    const bool has_m2 = (hoisted_m2 > 0.0F);
    const bool need_log_bf = (rc_o >= 4);

    if (hoist_opt != nullptr && rc_cache != nullptr && rc_cache->valid &&
        hoist_opt->ru_matches_root && hoist_opt->unseen_av34 != nullptr) {
        std::memcpy(b.av, hoist_opt->unseen_av34, sizeof(b.av));
        std::memcpy(b.bf, rc_cache->bf, sizeof(b.bf));
        if (need_log_bf) {
            if (rc_cache->has_log_bf) {
                std::memcpy(b.log_bf, rc_cache->log_bf, 27U * sizeof(float));
            } else {
                for (int f = 0; f < 27; ++f) {
                    if (b.av[f] > 0) {
                        b.log_bf[f] = std::log(std::max(b.bf[f], 1.0e-3F));
                    }
                }
            }
        }
        b.n_av3 = hoist_opt->unseen_n_av3;
        b.n_nf_av2 = rc_cache->n_nf_av2;
        b.inv_tot_m1 = rc_cache->inv_tot_m1;
        if (has_m2) {
            b.inv_tot_m2 = hoisted_m2;
        } else {
            float tot_m2 = 0.0F;
            for (int f = 0; f < 34; ++f) {
                if (((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    tot_m2 += std::max(wp_34[f], 0.0F);
                }
            }
            b.inv_tot_m2 = 1.0F / std::max(tot_m2, 1.0e-6F);
        }
        return true;
    }

    float bf_sum = 0.0F;
    int bf_cnt = 0;
    float tot_m2 = 0.0F;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        const int cb = ru[f];
        const int cr = (rf >= 0) ? ru[rf] : 0;
        b.av[f] = cb + cr;
        if (b.av[f] > 0) {
            const float w = (static_cast<float>(cb) * wb1_o[f] +
                             ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                static_cast<float>(b.av[f]);
            b.bf[f] = std::max(w, 1.0e-5F);
            bf_sum += b.bf[f];
            ++bf_cnt;
            if (b.av[f] >= 3) {
                ++b.n_av3;
            }
            if (b.av[f] >= 2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                ++b.n_nf_av2;
            }
        }
        if (!has_m2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            tot_m2 += std::max(wp_34[f], 0.0F);
        }
    }
    if (bf_cnt <= 0) {
        return false;
    }
    const float inv_mean = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
    float tot_m1 = 0.0F;
    const bool can_reuse_log =
        (need_log_bf && rc_cache != nullptr && rc_cache->valid && rc_cache->has_log_bf);
    for (int f = 0; f < 34; ++f) {
        b.bf[f] *= inv_mean;
        if (need_log_bf && f < 27 && b.av[f] > 0) {
            if (can_reuse_log && b.bf[f] == rc_cache->bf[f]) {
                b.log_bf[f] = rc_cache->log_bf[f];
            } else {
                b.log_bf[f] = std::log(std::max(b.bf[f], 1.0e-3F));
            }
        }
        tot_m1 += static_cast<float>(b.av[f]) * b.bf[f];
    }
    b.inv_tot_m1 = 1.0F / std::max(tot_m1, 1.0e-6F);
    b.inv_tot_m2 = has_m2 ? hoisted_m2 : (1.0F / std::max(tot_m2, 1.0e-6F));
    return true;
}

inline void open_tpl_push(
    OpenTplBuilder& b,
    const ConstructiveFilter& f,
    float w,
    u64 miss_mask = 0ULL,
    u8 miss_denom = 0U
) noexcept {
    if (b.n_cands < OpenTplBuilder::kMaxCands && w > 0.0F && std::isfinite(w)) {
        b.cands[b.n_cands].flt = f;
        b.cands[b.n_cands].miss_mask = miss_mask;
        b.cands[b.n_cands].weight = w;
        b.cands[b.n_cands].miss_denom = miss_denom;
        ++b.n_cands;
    }
}

inline int open_tpl_mask_tiles(const OpenTplBuilder& b, u64 mask) noexcept {
    int cnt = 0;
    for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
        cnt += b.av[std::countr_zero(m)];
    }
    return cnt;
}

inline float open_tpl_mask_affinity(const OpenTplBuilder& b, u64 mask) noexcept {
    float m1 = 0.0F;
    float m2 = 0.0F;
    for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
        const int f = std::countr_zero(m);
        m1 += static_cast<float>(b.av[f]) * b.bf[f];
        if (((b.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            m2 += std::max(b.wp_34[f], 0.0F);
        }
    }
    const float p1 = std::max(m1 * b.inv_tot_m1, 0.04F);
    const float p2 = m2 * b.inv_tot_m2;
    return std::max(1.0e-4F, std::pow(p1, static_cast<float>(b.rc_o) * 0.25F) * (0.15F + p2));
}

inline bool open_tpl_seq_wait_clean(u64 genb_o, int f0, int d) noexcept {
    const int wf = f0 + d;
    if (((genb_o >> static_cast<u32>(wf)) & 1ULL) != 0ULL) {
        return false;
    }
    const int r0 = f0 % 9;
    if (d == 0 && r0 < 6 && ((genb_o >> static_cast<u32>(f0 + 3)) & 1ULL) != 0ULL) {
        return false;
    }
    if (d == 2 && r0 > 0 && ((genb_o >> static_cast<u32>(f0 - 1)) & 1ULL) != 0ULL) {
        return false;
    }
    return true;
}

inline void add_open_mask_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    static constexpr u64 kAll34Mask = (1ULL << 34U) - 1ULL;
    static constexpr u64 kHonorMask = 0x7FULL << 27U;
    static constexpr u64 kTanyaoMask = 0xFEULL | (0xFEULL << 9U) | (0xFEULL << 18U);
    static constexpr u64 kJunchanMask = 0x1C7ULL | (0x1C7ULL << 9U) | (0x1C7ULL << 18U);
    static constexpr u64 kChantaMask = kJunchanMask | kHonorMask;
    const bool chiitoi_ok = oy.is_concealed && (b.rc_o == 13);

    // T1: Tanyao (All Simples).
    if (oy.open_tanyao && open_tpl_mask_tiles(b, kTanyaoMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kTanyaoMask;
        f.wait_yaku_mask = kTanyaoMask;
        f.allow_chiitoi = chiitoi_ok;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kTanyaoMask));
    }

    // T2: Chinitsu(s) & T3: Honitsu(s).
    const int n_open_suits = std::popcount(oy.open_suit_mask);
    if (!oy.open_has_honor && n_open_suits == 1) {
        const int s = std::countr_zero(oy.open_suit_mask);
        const u64 sm = 0x1FFULL << static_cast<u32>(9 * s);
        if (open_tpl_mask_tiles(b, sm) >= b.rc_o) {
            ConstructiveFilter f{};
            f.allowed_mask = sm;
            f.wait_yaku_mask = sm;
            f.allow_chiitoi = chiitoi_ok;
            open_tpl_push(b, f, open_tpl_mask_affinity(b, sm));
        }
    }
    if (n_open_suits <= 1) {
        const int s_lo = (n_open_suits == 1) ? std::countr_zero(oy.open_suit_mask) : 0;
        const int s_hi = (n_open_suits == 1) ? (s_lo + 1) : 3;
        for (int s = s_lo; s < s_hi; ++s) {
            const u64 hm = (0x1FFULL << static_cast<u32>(9 * s)) | kHonorMask;
            if (open_tpl_mask_tiles(b, hm) >= b.rc_o) {
                ConstructiveFilter f{};
                f.allowed_mask = hm;
                f.wait_yaku_mask = hm;
                f.allow_chiitoi = chiitoi_ok;
                open_tpl_push(b, f, open_tpl_mask_affinity(b, hm));
            }
        }
    }

    // T4: Toitoi (All Pungs).
    if (oy.open_all_pung &&
        (b.rc_o == 1 || b.n_av3 >= (b.rc_o - 1) / 3 ||
         (b.n_av3 >= (b.rc_o - 4) / 3 && b.n_nf_av2 >= 2))) {
        ConstructiveFilter f{};
        f.allow_chiitoi = false;
        f.need_toitoi = true;
        const float ratio = (b.rc_o == 1)
            ? 1.0F
            : std::clamp(
                  static_cast<float>(b.n_av3) /
                      static_cast<float>(std::max(1, (b.rc_o - 1) / 3 + 2)),
                  0.15F,
                  1.0F
              );
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kAll34Mask) * ratio);
    }

    // T5: Junchan & T6: Chanta.
    if (oy.open_all_outside && !oy.open_has_honor &&
        open_tpl_mask_tiles(b, kJunchanMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kJunchanMask;
        f.wait_yaku_mask = kJunchanMask;
        f.allow_chiitoi = false;
        f.need_outside = true;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kJunchanMask));
    }
    if (oy.open_all_outside && open_tpl_mask_tiles(b, kChantaMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kChantaMask;
        f.wait_yaku_mask = kChantaMask;
        f.allow_chiitoi = false;
        f.need_outside = true;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kChantaMask));
    }
}

inline void add_open_yakuhai_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    if (b.rc_o < 4) {
        return;
    }
    for (int h = 0; h < 7; ++h) {
        if (((oy.yakuhai_mask >> static_cast<u32>(h)) & 1U) == 0U) {
            continue;
        }
        const int y = 27 + h;
        if (b.av[y] >= 3) {
            ConstructiveFilter f{};
            f.forced_cnt[y] = 3U;
            f.allow_chiitoi = false;
            const float w =
                0.25F * ((b.av[y] >= 4) ? 1.5F : 0.7F) * std::pow(std::max(b.bf[y], 0.05F), 1.5F);
            open_tpl_push(b, f, w);
        }
        if (b.av[y] >= 2 && ((b.genb_o >> static_cast<u32>(y)) & 1ULL) == 0ULL && b.n_nf_av2 >= 2) {
            ConstructiveFilter f{};
            f.force_atodzuke_yaku_pair = y;
            f.wait_yaku_mask = 1ULL << static_cast<u32>(y);
            f.allow_chiitoi = false;
            const float wy2 = std::max(b.wp_34[y], 0.0F) * b.inv_tot_m2;
            const float w = 0.25F * (static_cast<float>(b.av[y]) * 0.25F) * b.bf[y] * b.bf[y] *
                (0.15F + 2.0F * wy2);
            open_tpl_push(b, f, w);
        }
    }
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
