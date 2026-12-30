#pragma once
#include "shanten.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline void compute_shanten_v71_fast_cpu(
    const Tables& tables,
    const State& state,
    const v71_detail::ContextV71& ctx,
    bool public_view,
    ShantenOutV71& out
) noexcept {
    std::memset(&out, 0, sizeof(out));
    std::memset(out.d_min, 14, kTileTypes);
    std::memset(out.d_norm, 14, kTileTypes);
    std::memset(out.d_pairs, 14, kTileTypes);
    std::memset(out.d_orph, 14, kTileTypes);
    out.full_sh = 14;
    out.min_d_sh = 14;
    if (public_view) {
        return;
    }

    const int actor = ctx.actor;
    const int meld_count = static_cast<int>(state.players.meld_counts[actor]);
    const int tsets = clamp_int(4 - meld_count, 0, 4);

    int hand[kTileTypes];
    int base_code[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    u64 held_mask = 0ULL;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(state.players.hand[actor][f]);
        hand[f] = c;
        const int g = f >= 27 ? 3 : f / 9;
        base_code[g] += c * pow5(g < 3 ? (f - g * 9) : (f - 27 + 2));
        if (c > 0) {
            held_mask |= 1ULL << static_cast<u32>(f);
            ++base_kinds;
            if (c >= 2) {
                ++base_pairs;
            }
            if (is_orphan_tile(f)) {
                ++base_okinds;
                if (c >= 2) {
                    ++base_opairs;
                }
            }
        }
    }

    ShDpFast base_dp[4];
    for (int g = 0; g < 4; ++g) {
        base_dp[g] = unpack_dp_fast_cpu(shanten_word(tables, base_code[g]));
    }
    ShDpFast pair_dp[6];
    pair_dp[0] = merge_dp_fast_cpu(base_dp[0], base_dp[1]);
    pair_dp[1] = merge_dp_fast_cpu(base_dp[0], base_dp[2]);
    pair_dp[2] = merge_dp_fast_cpu(base_dp[0], base_dp[3]);
    pair_dp[3] = merge_dp_fast_cpu(base_dp[1], base_dp[2]);
    pair_dp[4] = merge_dp_fast_cpu(base_dp[1], base_dp[3]);
    pair_dp[5] = merge_dp_fast_cpu(base_dp[2], base_dp[3]);

    ShDpFast other_dp[4];
    other_dp[0] = merge_dp_fast_cpu(pair_dp[3], base_dp[3]);
    other_dp[1] = merge_dp_fast_cpu(pair_dp[5], base_dp[0]);
    other_dp[2] = merge_dp_fast_cpu(pair_dp[2], base_dp[1]);
    other_dp[3] = merge_dp_fast_cpu(pair_dp[0], base_dp[2]);

    int full_sh = combine_at_t_fast_cpu(other_dp[0], base_dp[0], tsets) - 1;
    if (meld_count == 0) {
        const int mk = 7 - base_kinds;
        const int fp = 7 - base_pairs + (mk > 0 ? mk : 0) - 1;
        const int fo = 14 - base_okinds - (base_opairs > 0 ? 1 : 0) - 1;
        full_sh = fp < full_sh ? fp : full_sh;
        full_sh = fo < full_sh ? fo : full_sh;
    }
    out.full_sh = static_cast<i8>(full_sh);

    ShDpFast s_plus_dp[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        if (hand[f] < 4) {
            const int g = static_cast<int>(kGroupOf34[static_cast<std::size_t>(f)]);
            const int code = base_code[g] + kDeltaOf34[static_cast<std::size_t>(f)];
            s_plus_dp[f] = unpack_dp_fast_cpu(shanten_word(tables, code));
        }
    }

    if (!ctx.is_discard_node) {
        int full_uke = 0;
        int live_waits = 0;
        for (int a = 0; a < kTileTypes; ++a) {
            const int ca = hand[a];
            if (ca >= 4) {
                continue;
            }
            const int ga = static_cast<int>(kGroupOf34[static_cast<std::size_t>(a)]);
            int nsh = combine_at_t_fast_cpu(other_dp[ga], s_plus_dp[a], tsets) - 1;
            if (meld_count == 0) {
                const int mka = 7 - (base_kinds + (ca == 0 ? 1 : 0));
                const int np = 7 - (base_pairs + (ca == 1 ? 1 : 0)) + (mka > 0 ? mka : 0) - 1;
                const bool ao = ((kOrphanMask34 >> static_cast<u32>(a)) & 1ULL) != 0ULL;
                const int no = 14 - (base_okinds + ((ao && ca == 0) ? 1 : 0)) -
                    ((base_opairs + ((ao && ca == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                nsh = np < nsh ? np : nsh;
                nsh = no < nsh ? no : nsh;
            }
            const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
            if (nsh == -1) {
                out.is_own_wait_mask |= 1ULL << static_cast<u32>(a);
                live_waits += (full_sh == 0 && live > 0) ? live : 0;
            }
            if (nsh < full_sh) {
                out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                full_uke += live > 0 ? live : 0;
            }
        }
        out.max_best_ukeire = static_cast<u8>(full_uke > 255 ? 255 : full_uke);
        out.best_tenpai_wait_live = static_cast<u8>(live_waits > 255 ? 255 : live_waits);
        return;
    }

    ShDpFast s_minus_dp[kTileTypes];
    int min_d_sh = 14;
    {
        u64 hm = held_mask;
        while (hm != 0ULL) {
            const int d = std::countr_zero(hm);
            hm &= hm - 1ULL;
            const int gd = static_cast<int>(kGroupOf34[static_cast<std::size_t>(d)]);
            const int code = base_code[gd] - kDeltaOf34[static_cast<std::size_t>(d)];
            s_minus_dp[d] = unpack_dp_fast_cpu(shanten_word(tables, code));
            const int dn = combine_at_t_fast_cpu(other_dp[gd], s_minus_dp[d], tsets) - 1;
            int dp = 14;
            int dor = 14;
            if (meld_count == 0) {
                const int cd = hand[d];
                const int mkd = 7 - (base_kinds - (cd == 1 ? 1 : 0));
                dp = 7 - (base_pairs - (cd == 2 ? 1 : 0)) + (mkd > 0 ? mkd : 0) - 1;
                const bool od = ((kOrphanMask34 >> static_cast<u32>(d)) & 1ULL) != 0ULL;
                dor = 14 - (base_okinds - ((od && cd == 1) ? 1 : 0)) -
                    ((base_opairs - ((od && cd == 2) ? 1 : 0)) > 0 ? 1 : 0) - 1;
            }
            int dm = dn < dp ? dn : dp;
            dm = dor < dm ? dor : dm;
            out.d_norm[d] = static_cast<i8>(dn);
            out.d_pairs[d] = static_cast<i8>(dp);
            out.d_orph[d] = static_cast<i8>(dor);
            out.d_min[d] = static_cast<i8>(dm);
            min_d_sh = dm < min_d_sh ? dm : min_d_sh;
        }
    }
    out.min_d_sh = static_cast<i8>(min_d_sh);

    const u64 own_river = ctx.own_disc_mask[actor];
    const u8 red_seen_mask = static_cast<u8>(ctx.own_red_mask | ctx.pub_red_mask);
    int max_best_uke = 0;
    int best_tenpai_live = 0;
    u64 hm = held_mask;
    while (hm != 0ULL) {
        const int d = std::countr_zero(hm);
        hm &= hm - 1ULL;
        const int gd = static_cast<int>(kGroupOf34[static_cast<std::size_t>(d)]);
        const int dm = static_cast<int>(out.d_min[d]);
        const int cd = hand[d];
        const int pd = base_pairs - (cd == 2 ? 1 : 0);
        const int kd = base_kinds - (cd == 1 ? 1 : 0);
        const bool od = ((kOrphanMask34 >> static_cast<u32>(d)) & 1ULL) != 0ULL;
        const int opd = base_opairs - ((od && cd == 2) ? 1 : 0);
        const int okd = base_okinds - ((od && cd == 1) ? 1 : 0);
        const int base_minus_d = base_code[gd] - kDeltaOf34[static_cast<std::size_t>(d)];

        ShDpFast d_other_dp[3];
        for (int slot = 0; slot < 3; ++slot) {
            const int ga = slot < gd ? slot : (slot + 1);
            d_other_dp[slot] =
                merge_dp_fast_cpu(s_minus_dp[d], pair_dp[complement_pair_idx_cpu(gd, ga)]);
        }

        const bool need_dead_eval = (dm == min_d_sh) || (dm == 0);
        int u_live = 0;
        int u_kinds = 0;
        int u_dora = 0;
        bool has_wait = false;
        bool has_fur = false;
        for (int a = 0; a < kTileTypes; ++a) {
            const int ca_after = hand[a] - (a == d ? 1 : 0);
            if (ca_after >= 4) {
                continue;
            }
            const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
            if (!need_dead_eval && live <= 0) {
                continue;
            }
            int nsh = full_sh;
            if (a != d) {
                const int ga = static_cast<int>(kGroupOf34[static_cast<std::size_t>(a)]);
                if (ga == gd) {
                    const int code = base_minus_d + kDeltaOf34[static_cast<std::size_t>(a)];
                    const ShDpFast w_dp = unpack_dp_fast_cpu(shanten_word(tables, code));
                    nsh = combine_at_t_fast_cpu(other_dp[gd], w_dp, tsets) - 1;
                } else {
                    const int slot = ga < gd ? ga : (ga - 1);
                    nsh = combine_at_t_fast_cpu(d_other_dp[slot], s_plus_dp[a], tsets) - 1;
                }
                if (meld_count == 0) {
                    const int mk_da = 7 - (kd + (ca_after == 0 ? 1 : 0));
                    const int np = 7 - (pd + (ca_after == 1 ? 1 : 0)) + (mk_da > 0 ? mk_da : 0) - 1;
                    const bool ao = ((kOrphanMask34 >> static_cast<u32>(a)) & 1ULL) != 0ULL;
                    const int no = 14 - (okd + ((ao && ca_after == 0) ? 1 : 0)) -
                        ((opd + ((ao && ca_after == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                    nsh = np < nsh ? np : nsh;
                    nsh = no < nsh ? no : nsh;
                }
            }
            if (nsh < dm) {
                if (live > 0) {
                    u_live += live;
                    ++u_kinds;
                    int db = static_cast<int>(ctx.dora_mult[a]) * live;
                    if (is_five_type(a) &&
                        ((red_seen_mask >>
                          static_cast<u32>(kGroupOf34[static_cast<std::size_t>(a)])) &
                         1U) == 0U) {
                        ++db;
                    }
                    u_dora += db;
                }
                if (dm == min_d_sh) {
                    out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                }
            }
            if (dm == 0 && nsh == -1) {
                has_wait = true;
                if (a == d || ((own_river >> static_cast<u32>(a)) & 1ULL) != 0ULL) {
                    has_fur = true;
                }
            }
        }
        out.ukeire_live[d] = static_cast<u8>(u_live > 255 ? 255 : u_live);
        out.ukeire_kinds[d] = static_cast<u8>(u_kinds);
        out.ukeire_dora[d] = static_cast<u8>(u_dora > 255 ? 255 : u_dora);
        if (dm == min_d_sh && u_live > max_best_uke) {
            max_best_uke = u_live;
        }
        if (has_wait) {
            out.riichi_tenpai_mask |= 1ULL << static_cast<u32>(d);
            if (has_fur) {
                out.disc_tenpai_furiten_mask |= 1ULL << static_cast<u32>(d);
            }
            best_tenpai_live = u_live > best_tenpai_live ? u_live : best_tenpai_live;
        }
    }
    out.max_best_ukeire = static_cast<u8>(max_best_uke > 255 ? 255 : max_best_uke);
    out.best_tenpai_wait_live = static_cast<u8>(best_tenpai_live > 255 ? 255 : best_tenpai_live);
    out.has_clean_tenpai =
        ((out.riichi_tenpai_mask & ~out.disc_tenpai_furiten_mask) != 0ULL) ? 1U : 0U;
}

inline void v8_put_ext_bf16(u16* dst, int row, int col, float v) noexcept {
    dst[static_cast<std::size_t>(row) * kTpuV8ExtWidth + static_cast<std::size_t>(col)] =
        token_wire_detail::float_to_bfloat16_bits(v);
}

inline float v8_opp_tile_suji_danger(int f, u64 gm, int seen_f) noexcept {
    const u64 fbit = 1ULL << static_cast<u32>(f);
    if ((gm & fbit) != 0ULL) {
        return 0.0F;
    }
    if (f >= 27) {
        return (seen_f >= 4) ? 0.0F : ((seen_f == 3) ? 0.15F : ((seen_f == 2) ? 0.5F : 1.0F));
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
    }
    if (r >= 6) {
        return ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
    }
    const bool lo = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    const bool hi = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    return (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
}

// Breakthrough C (wire_version=8): 7-subset retained future safe exit & leave-one-out
// reversibility D_J(d) for held faces + Seat[34] baseline min1[1..7] and active-threat min1.
inline void encode_v8_ext16_reversibility(
    const State& state,
    int actor,
    const float opp_danger[3][kTileTypes],
    u32 active_threat_mask,
    u16* out_v8_ext_bf16
) noexcept {
    using namespace v71_detail;

    float min1[8] = {0.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F};
    float min2[8] = {0.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F};
    int min1_face[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int gen_cnt[3] = {0, 0, 0};
    u64 held_mask = 0ULL;

    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = static_cast<int>(state.players.hand[actor][f]);
        if (hc <= 0) {
            continue;
        }
        held_mask |= 1ULL << static_cast<u32>(f);
        const float d0 = opp_danger[0][f];
        const float d1 = opp_danger[1][f];
        const float d2 = opp_danger[2][f];
        if (d0 == 0.0F) {
            gen_cnt[0] += hc;
        }
        if (d1 == 0.0F) {
            gen_cnt[1] += hc;
        }
        if (d2 == 0.0F) {
            gen_cnt[2] += hc;
        }
        const float d01 = (d0 > d1) ? d0 : d1;
        const float d02 = (d0 > d2) ? d0 : d2;
        const float d12 = (d1 > d2) ? d1 : d2;
        const float d012 = (d01 > d2) ? d01 : d2;
        const float r[8] = {0.0F, d0, d1, d01, d2, d02, d12, d012};
        for (int j = 1; j <= 7; ++j) {
            const float rj = r[j];
            if (rj < min1[j]) {
                min2[j] = (hc >= 2) ? rj : min1[j];
                min1[j] = rj;
                min1_face[j] = f;
            } else if (rj < min2[j]) {
                min2[j] = rj;
            }
        }
    }

    if (held_mask == 0ULL) {
        return;
    }
    for (int j = 1; j <= 7; ++j) {
        if (min1[j] > 1.0F) {
            min1[j] = 0.0F;
            min2[j] = 0.0F;
        } else if (min2[j] > 1.0F) {
            min2[j] = min1[j];
        }
    }

    for (int j = 1; j <= 7; ++j) {
        v8_put_ext_bf16(out_v8_ext_bf16, 34, 7 + j, clampf(min1[j], 0.0F, 1.0F));
    }
    const u32 j_act = active_threat_mask & 7U;
    v8_put_ext_bf16(
        out_v8_ext_bf16,
        34,
        15,
        (j_act != 0U) ? clampf(min1[j_act], 0.0F, 1.0F) : 0.0F
    );

    u64 rem = held_mask;
    while (rem != 0ULL) {
        const int d = std::countr_zero(rem);
        rem &= (rem - 1ULL);
        const int hc = static_cast<int>(state.players.hand[actor][d]);
        for (int j = 1; j <= 7; ++j) {
            const float ret_j = (d == min1_face[j] && hc == 1) ? min2[j] : min1[j];
            const float deg_j = clampf(ret_j - min1[j], 0.0F, 1.0F);
            v8_put_ext_bf16(out_v8_ext_bf16, d, 2 + j, deg_j);
        }
        for (int o = 0; o < 3; ++o) {
            const int ret_g = gen_cnt[o] - ((opp_danger[o][d] == 0.0F) ? 1 : 0);
            v8_put_ext_bf16(
                out_v8_ext_bf16,
                d,
                10 + o,
                clampf(fdiv_exact(static_cast<float>(ret_g), 14.0F), 0.0F, 1.0F)
            );
        }
    }
}

}  // namespace hydra3::tpu_host
