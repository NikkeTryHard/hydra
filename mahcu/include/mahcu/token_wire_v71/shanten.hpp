#pragma once

namespace mahcu {

inline void compute_shanten_v71_cpu(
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
    int hand[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        hand[f] = static_cast<int>(state.players.hand[actor][f]);
    }
    const int full_sh =
        v71_detail::shanten_shapes_v71(tables, hand, meld_count, nullptr, nullptr, nullptr);
    out.full_sh = static_cast<i8>(full_sh);

    if (!ctx.is_discard_node) {
        int full_uke = 0;
        int live_waits = 0;
        for (int a = 0; a < kTileTypes; ++a) {
            if (hand[a] >= 4) {
                continue;
            }
            ++hand[a];
            const int nsh =
                v71_detail::shanten_shapes_v71(tables, hand, meld_count, nullptr, nullptr, nullptr);
            --hand[a];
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

    int min_d_sh = 14;
    for (int d = 0; d < kTileTypes; ++d) {
        if (hand[d] <= 0) {
            continue;
        }
        --hand[d];
        int dn = 14;
        int dp = 14;
        int dor = 14;
        const int dm = v71_detail::shanten_shapes_v71(tables, hand, meld_count, &dn, &dp, &dor);
        ++hand[d];
        out.d_norm[d] = static_cast<i8>(dn);
        out.d_pairs[d] = static_cast<i8>(dp);
        out.d_orph[d] = static_cast<i8>(dor);
        out.d_min[d] = static_cast<i8>(dm);
        min_d_sh = dm < min_d_sh ? dm : min_d_sh;
    }
    out.min_d_sh = static_cast<i8>(min_d_sh);

    const u64 own_river = ctx.own_disc_mask[actor];
    int max_best_uke = 0;
    int best_tenpai_live = 0;
    for (int d = 0; d < kTileTypes; ++d) {
        if (hand[d] <= 0) {
            continue;
        }
        --hand[d];
        const int dm = static_cast<int>(out.d_min[d]);
        int u_live = 0;
        int u_kinds = 0;
        int u_dora = 0;
        bool has_wait = false;
        bool has_fur = false;
        for (int a = 0; a < kTileTypes; ++a) {
            if (hand[a] >= 4) {
                continue;
            }
            int nsh = full_sh;
            if (a != d) {
                ++hand[a];
                nsh = v71_detail::shanten_shapes_v71(
                    tables,
                    hand,
                    meld_count,
                    nullptr,
                    nullptr,
                    nullptr
                );
                --hand[a];
            }
            if (nsh < dm) {
                const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
                if (live > 0) {
                    u_live += live;
                    ++u_kinds;
                    int db = static_cast<int>(ctx.dora_mult[a]) * live;
                    if (is_five_type(a) &&
                        (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(a / 9)) & 1U) ==
                            0U) {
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
        ++hand[d];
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

}  // namespace mahcu
