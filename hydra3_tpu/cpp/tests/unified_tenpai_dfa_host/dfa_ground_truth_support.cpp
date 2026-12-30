#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

mahcu::u64 kokushi_wait_mask(const std::uint8_t h34[kTileFaces]) noexcept {
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        tot += static_cast<int>(h34[t]);
    }
    if (tot != 13) {
        return 0ULL;
    }
    int osum = 0;
    int pres = 0;
    int pairs = 0;
    int miss = -1;
    for (int f : kOrphanFaces) {
        const int c = static_cast<int>(h34[f]);
        osum += c;
        pres += (c > 0) ? 1 : 0;
        pairs += (c == 2) ? 1 : 0;
        if (c == 0) {
            miss = f;
        }
    }
    if (osum != 13) {
        return 0ULL;
    }
    if (pres == 13) {
        static constexpr mahcu::u64 kOrphMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
            (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
        return kOrphMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<unsigned>(miss)) : 0ULL;
}

mahcu::u64 tenpai_mask_u8(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int mc
) noexcept {
    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    mahcu::u32 sm = 0U;
    mahcu::u32 sp = 0U;
    mahcu::u32 ss = 0U;
    for (int r = 0; r < 9; ++r) {
        hm |= static_cast<mahcu::u32>(h34[r]) << static_cast<unsigned>(r * 3);
        hp |= static_cast<mahcu::u32>(h34[9 + r]) << static_cast<unsigned>(r * 3);
        hs |= static_cast<mahcu::u32>(h34[18 + r]) << static_cast<unsigned>(r * 3);
        sm += h34[r];
        sp += h34[9 + r];
        ss += h34[18 + r];
    }
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<mahcu::u32>(h34[27 + h]) << static_cast<unsigned>(h * 3);
    }
    const mahcu::u64 cw = mahcu::swar::fast_can_win_mask(
        tb,
        hm | (sm << 27U),
        hp | (sp << 27U),
        hs | (ss << 27U),
        hz
    );
    return (mc == 0) ? (cw | kokushi_wait_mask(h34)) : cw;
}

int shanten_u8(const mahcu::Tables& tb, const std::uint8_t h34[kTileFaces], int mc) noexcept {
    mahcu::i32 c[mahcu::kTileTypes];
    for (int f = 0; f < kTileFaces; ++f) {
        c[f] = static_cast<mahcu::i32>(h34[f]);
    }
    return (mc == 0) ? mahcu::shanten_number(tb, c) : (mahcu::shanten_normal(tb, c) - 1);
}

bool is_chiitoi_tenpai(const std::uint8_t h34[kTileFaces]) noexcept {
    int pairs = 0;
    int singles = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (c == 2) {
            ++pairs;
        } else if (c == 1) {
            ++singles;
        } else if (c != 0) {
            return false;
        }
    }
    return tot == 13 && pairs == 6 && singles == 1;
}

bool is_std_tenpai_ground_truth(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces]
) noexcept {
    mahcu::i32 counts[mahcu::kTileTypes];
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        counts[t] = static_cast<mahcu::i32>(h34[t]);
        tot += counts[t];
    }
    if (tot < 1 || tot > 13 || (tot % 3) != 1) {
        return false;
    }
    const int mc = 4 - (tot - 1) / 3;
    if (mc > 0) {
        return shanten_u8(tb, h34, mc) == 0 && tenpai_mask_u8(tb, h34, mc) != 0ULL;
    }
    // For rc_o == 13, check standard-form wait directly via suit_shape_flags.
    mahcu::i32 codes[3] = {};
    mahcu::i32 sums[3] = {};
    mahcu::hand_suit_codes(counts, codes, sums);
    bool comp[10];
    bool draw[10];
    int res[10];
    for (int s = 0; s < 3; ++s) {
        const mahcu::u8 fl = mahcu::suit_shape_flags(tb, codes[s]);
        comp[s] = (fl & mahcu::kSuitComplete) != 0U;
        draw[s] = (fl & mahcu::kSuitOneDraw) != 0U;
        res[s] = sums[s] % 3;
    }
    for (int h = 0; h < 7; ++h) {
        const int c = counts[27 + h];
        comp[3 + h] = (c != 1 && c != 4);
        draw[3 + h] = (c == 1 || c == 2);
        res[3 + h] = c % 3;
    }
    int incomp = 0;
    int pairs = 0;
    for (int g = 0; g < 10; ++g) {
        incomp += comp[g] ? 0 : 1;
        pairs += (res[g] == 2) ? 1 : 0;
    }
    for (int g = 0; g < 10; ++g) {
        const int other_incomp = incomp - (comp[g] ? 0 : 1);
        const int pairs_after = pairs - (res[g] == 2 ? 1 : 0) + (res[g] == 1 ? 1 : 0);
        if (draw[g] && other_incomp == 0 && pairs_after == 1) {
            return true;
        }
    }
    return false;
}

bool ground_truth_tenpai(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int rc_o
) noexcept {
    const int mc = 4 - (rc_o - 1) / 3;
    return shanten_u8(tb, h34, mc) == 0 && tenpai_mask_u8(tb, h34, mc) != 0ULL;
}

std::uint8_t gt_chii_class(const std::uint8_t* v, int len) noexcept {
    int ones = 0;
    for (int i = 0; i < len; ++i) {
        if (v[i] >= 3U) {
            return kChiiDead;
        }
        if (v[i] == 1U) {
            ++ones;
            if (ones >= 2) {
                return kChiiDead;
            }
        }
    }
    return (ones == 0) ? kChiiAllPairs : kChiiOneSingle;
}

std::string resolve_tables_dir(int argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (std::filesystem::exists("mahcu/assets/hand_cache.bin")) {
        return "mahcu/assets";
    }
    if (std::filesystem::exists("../../mahcu/assets/hand_cache.bin")) {
        return "../../mahcu/assets";
    }
    return "mahcu/assets";
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
