#pragma once

#include "fast_dealin.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

// Exact omote-only Ron base-point packing in world_phys_u32 word[3]:
//   bits  0.. 1: max_ron_tier   (0=none, 1=<800bp, 2=800..1999bp, 3=>=2000bp
//   Mangan+) bits  2.. 3: mean_ron_tier  (tier of integer mean_bp = sum_bp /
//   n_lr) bits  4..13: max_ron_bp_10  (min(max_bp / 10, 1023U); Yakuman 8000 ->
//   800 exact) bits 14..23: mean_ron_bp_10 (min(mean_bp / 10, 1023U))
//   bits 24..27: n_lr_waits     (min(n_lr, 15U))
//   bit  28:     has_yakuman    (1U if max_bp >= 8000)
//   bits 29..31: reserved (0U)
inline constexpr u32 kWorldPhysW3MaxTierShift = 0U;
inline constexpr u32 kWorldPhysW3MeanTierShift = 2U;
inline constexpr u32 kWorldPhysW3MaxBp10Shift = 4U;
inline constexpr u32 kWorldPhysW3MeanBp10Shift = 14U;
inline constexpr u32 kWorldPhysW3NLrWaitsShift = 24U;
inline constexpr u32 kWorldPhysW3HasYakumanShift = 28U;
inline constexpr u32 kWorldPhysW3TierMask = 0x3U;
inline constexpr u32 kWorldPhysW3Bp10Mask = 0x3FFU;
inline constexpr u32 kWorldPhysW3NLrMask = 0xFU;
inline constexpr i32 kRonTier2MinBp = 800;
inline constexpr i32 kRonTier3MinBp = 2000;
inline constexpr i32 kRonYakumanMinBp = 8000;

[[nodiscard]] constexpr u8 ron_bp_to_tier(i32 bp) noexcept {
    if (bp <= 0) {
        return 0U;
    }
    if (bp < kRonTier2MinBp) {
        return 1U;
    }
    if (bp < kRonTier3MinBp) {
        return 2U;
    }
    return 3U;
}

[[nodiscard]] constexpr u32 pack_world_phys_word3(i32 max_bp, i32 sum_bp, u32 n_lr) noexcept {
    if (n_lr == 0U || max_bp <= 0) {
        return 0U;
    }
    const i32 mean_bp = sum_bp / static_cast<i32>(n_lr);
    const u32 max_t = static_cast<u32>(ron_bp_to_tier(max_bp));
    const u32 mean_t = static_cast<u32>(ron_bp_to_tier(mean_bp));
    const u32 max_bp10 =
        std::min<u32>(static_cast<u32>(std::max<i32>(0, max_bp) / 10), kWorldPhysW3Bp10Mask);
    const u32 mean_bp10 =
        std::min<u32>(static_cast<u32>(std::max<i32>(0, mean_bp) / 10), kWorldPhysW3Bp10Mask);
    const u32 n_lr_clamped = std::min<u32>(n_lr, kWorldPhysW3NLrMask);
    const u32 has_yak = (max_bp >= kRonYakumanMinBp) ? 1U : 0U;
    return (max_t << kWorldPhysW3MaxTierShift) | (mean_t << kWorldPhysW3MeanTierShift) |
        (max_bp10 << kWorldPhysW3MaxBp10Shift) | (mean_bp10 << kWorldPhysW3MeanBp10Shift) |
        (n_lr_clamped << kWorldPhysW3NLrWaitsShift) | (has_yak << kWorldPhysW3HasYakumanShift);
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_max_tier(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MaxTierShift) & kWorldPhysW3TierMask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_mean_tier(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MeanTierShift) & kWorldPhysW3TierMask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_max_bp10(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MaxBp10Shift) & kWorldPhysW3Bp10Mask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_mean_bp10(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MeanBp10Shift) & kWorldPhysW3Bp10Mask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_n_lr_waits(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3NLrWaitsShift) & kWorldPhysW3NLrMask;
}

[[nodiscard]] constexpr bool unpack_world_phys_w3_has_yakuman(u32 w3) noexcept {
    return ((w3 >> kWorldPhysW3HasYakumanShift) & 1U) != 0U;
}

// Compute exact omote-only Ron basic points for opponent `op` winning on normal
// tile `face` (zero ura-dora dependence; returns 0 when hand lacks a legal Ron
// yaku).
inline i32 eval_omote_ron_bp(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    int op,
    const i8* h37,
    int face,
    bool rii_eff,
    bool is_houtei,
    const i8* omote_dora_i8,
    YakuValue* out_yv = nullptr
) noexcept {
    const YakuValue yv =
        eval_seat_yaku(tables, rules, root, op, h37, face, true, omote_dora_i8, rii_eff);
    if (out_yv != nullptr) {
        *out_yv = yv;
    }
    if (!yv.has_yaku && !is_houtei) {
        return 0;
    }
    const bool yak = (yv.has_yaku && yv.fu == 0);
    const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
    const bool dr = (root.players.double_riichi[op] != 0) && rii_eff;
    const bool ipp = (root.players.ippatsu[op] != 0) && rii_eff;
    const i32 bonus_fan = (ipp ? 1 : 0) + (dr ? 1 : 0) + (is_houtei ? 1 : 0);
    const i32 fan = yv.fan + (yak ? 0 : bonus_fan);
    return yaku_score(fan, fu, rules.enable_kiriage_mangan);
}

// Zero-copy SWAR per-world opponent physics extractor for InfoNCE belief
// supervision. Packs 3 opponents x 4 u32 words (12 u32 total) into out_3x4:
//   word[0]: can_win_34 low 32 bits (faces 0..31)
//   word[1]: legal_ron_34 low 32 bits (faces 0..31; 0 when furiten or yakuless)
//   word[2]: bit0..1=can_win_34[32..33], bit2..3=legal_ron_34[32..33],
//   bit4=tenpai,
//            bit5=furiten, bit6=has_ron_yaku, bit7=riichi,
//            bits8..15=shanten[0..8], bits16..23=wait_live[0..32],
//            bits24..31=(dora+red)[0..16]
//   word[3]: exact omote-only Ron base-point packing (pack_world_phys_word3; 0
//   if no legal Ron)
inline void compute_world_physics_one(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    const FastPrivExtraRootCtx& ctx,
    const u8* w4x37,
    u32* out_3x4
) noexcept {
    int wall_bag[kTileTypes] = {};
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    const int n_sl = ctx.n_sl;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        const int take = std::min<int>(static_cast<int>(wbag[t]), n_sl - wr);
        if (take > 0) {
            wall_bag[to_tile_type(t)] += take;
            wr += take;
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int op = (ctx.hero + 1 + o) & 3;
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            const int lim = (t >= kTileTypes) ? 1 : 4;
            h37[t] = static_cast<i8>(std::clamp(static_cast<int>(src[t]), 0, lim));
        }
        i8 opp_h34[kTileTypes] = {};
        int opp_dora = ctx.opp_meld_dora[o];
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int red = (rf >= 0) ? static_cast<int>(h37[rf]) : 0;
            const int cnt = std::clamp(static_cast<int>(h37[f]) + red, 0, 4);
            h37[f] = static_cast<i8>(cnt - red);
            opp_h34[f] = static_cast<i8>(cnt);
            opp_dora += cnt * ctx.dora_mult[f];
        }
        const int red_cnt = ctx.opp_meld_red[o] + static_cast<int>(h37[34]) +
            static_cast<int>(h37[35]) + static_cast<int>(h37[36]);

        u64 wmask = 0ULL;
        u32 hm = 0U;
        u32 hp = 0U;
        u32 hs = 0U;
        u32 hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }

        const int opp_sh = vr2_detail::shanten_counts34_fast(tables, opp_h34, ctx.opp_mc[o]);
        const bool tenpai = (wmask != 0ULL);
        bool fur = ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }

        int opp_wait_live = 0;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            opp_wait_live += wall_bag[f];
        }

        u64 ron_yaku_wmask = 0ULL;
        i32 max_ron_bp = 0;
        i32 sum_ron_bp = 0;
        u32 n_lr_waits = 0U;
        if (tenpai) {
            const bool rii = ctx.opp_riichi_eff[o];
            if (rii || ctx.is_houtei) {
                ron_yaku_wmask = wmask;
                if (!fur) {
                    for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
                        const int f = std::countr_zero(m);
                        const i32 bp = eval_omote_ron_bp(
                            tables,
                            rules,
                            root,
                            op,
                            h37,
                            f,
                            rii,
                            ctx.is_houtei,
                            ctx.omote_dora_i8
                        );
                        if (bp > max_ron_bp) {
                            max_ron_bp = bp;
                        }
                        sum_ron_bp += bp;
                        ++n_lr_waits;
                    }
                }
            } else {
                for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
                    const int f = std::countr_zero(m);
                    YakuValue yv{};
                    const i32 bp = eval_omote_ron_bp(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        f,
                        false,
                        false,
                        ctx.omote_dora_i8,
                        &yv
                    );
                    if (yv.has_yaku) {
                        ron_yaku_wmask |= 1ULL << static_cast<u32>(f);
                        if (!fur) {
                            if (bp > max_ron_bp) {
                                max_ron_bp = bp;
                            }
                            sum_ron_bp += bp;
                            ++n_lr_waits;
                        }
                    }
                }
            }
        }
        const u64 legal_ron_wmask = fur ? 0ULL : ron_yaku_wmask;

        u32* dst = out_3x4 + static_cast<std::size_t>(o) * 4U;
        dst[0] = static_cast<u32>(wmask & 0xFFFFFFFFULL);
        dst[1] = static_cast<u32>(legal_ron_wmask & 0xFFFFFFFFULL);
        dst[2] = static_cast<u32>((wmask >> 32U) & 1ULL) |
            (static_cast<u32>((wmask >> 33U) & 1ULL) << 1U) |
            (static_cast<u32>((legal_ron_wmask >> 32U) & 1ULL) << 2U) |
            (static_cast<u32>((legal_ron_wmask >> 33U) & 1ULL) << 3U) | (tenpai ? (1U << 4U) : 0U) |
            (fur ? (1U << 5U) : 0U) | ((ron_yaku_wmask != 0ULL) ? (1U << 6U) : 0U) |
            (ctx.opp_riichi_eff[o] ? (1U << 7U) : 0U) |
            (static_cast<u32>(std::clamp(opp_sh, 0, 8)) << 8U) |
            (static_cast<u32>(std::clamp(opp_wait_live, 0, 32)) << 16U) |
            (static_cast<u32>(std::clamp(opp_dora + red_cnt, 0, 16)) << 24U);
        dst[3] = pack_world_phys_word3(max_ron_bp, sum_ron_bp, n_lr_waits);
    }
}

inline void compute_true_ron_settlement_one(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    u8* out_tier_3x34,
    float* out_pts_3x34,
    u8* out_opp_dlr_3,
    u8* out_opp_rii_3,
    u8& out_valid
) noexcept {
    std::memset(out_tier_3x34, 0, 102U * sizeof(u8));
    std::memset(out_pts_3x34, 0, 102U * sizeof(float));
    out_opp_dlr_3[0] = out_opp_dlr_3[1] = out_opp_dlr_3[2] = 0U;
    out_opp_rii_3[0] = out_opp_rii_3[1] = out_opp_rii_3[2] = 0U;
    out_valid = 0U;
    if (root.terminated != 0) {
        return;
    }

    const int hero = static_cast<int>(root.current_player) & 3;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            if (static_cast<int>(root.players.hand_with_red[op][t]) < 0) {
                return;
            }
        }
    }

    FastPrivExtraRootCtx ctx{};
    build_fast_priv_extra_root_ctx(root, rules, ctx);
    out_valid = 1U;

    const int dlr = static_cast<int>(root.round.dealer) & 3;
    const int honba_pts = std::max<int>(0, static_cast<int>(root.round.honba)) * 300;

    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        const bool op_dlr = (op == dlr);
        const bool rii = ctx.opp_riichi_eff[o];
        out_opp_dlr_3[o] = op_dlr ? 1U : 0U;
        out_opp_rii_3[o] = rii ? 1U : 0U;

        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            const int lim = (t >= kTileTypes) ? 1 : 4;
            h37[t] = static_cast<i8>(
                std::clamp(static_cast<int>(root.players.hand_with_red[op][t]), 0, lim)
            );
        }
        i8 opp_h34[kTileTypes] = {};
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int red = (rf >= 0) ? static_cast<int>(h37[rf]) : 0;
            const int cnt = std::clamp(static_cast<int>(h37[f]) + red, 0, 4);
            h37[f] = static_cast<i8>(cnt - red);
            opp_h34[f] = static_cast<i8>(cnt);
        }

        u64 wmask = 0ULL;
        u32 hm = 0U;
        u32 hp = 0U;
        u32 hs = 0U;
        u32 hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        if (wmask == 0ULL) {
            continue;
        }

        bool fur = (root.players.furiten_by_discard[op] != 0) ||
            (root.players.furiten_by_pass[op] != 0) || ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }
        if (fur) {
            continue;
        }

        const std::size_t row_off = static_cast<std::size_t>(o) * 34U;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            const i32 bp = eval_omote_ron_bp(
                tables,
                rules,
                root,
                op,
                h37,
                f,
                rii,
                ctx.is_houtei,
                ctx.omote_dora_i8
            );
            if (bp <= 0) {
                continue;
            }
            const std::size_t idx = row_off + static_cast<std::size_t>(f);
            out_tier_3x34[idx] = ron_bp_to_tier(bp);
            out_pts_3x34[idx] = static_cast<float>(win_score(bp, op_dlr) * 100 + honba_pts);
        }
    }
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
