#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

u64 kokushi_wait_mask(const u8 h34[kTileFaces]) noexcept {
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
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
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
        return hydra3::v8_joint_dfa::kOrphanBitMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<unsigned>(miss)) : 0ULL;
}

bool is_complete_std_14_or_open(const mahcu::Tables& tb, const u8 h34[kTileFaces]) noexcept {
    mahcu::i32 counts[mahcu::kTileTypes];
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        counts[t] = static_cast<mahcu::i32>(h34[t]);
        tot += counts[t];
    }
    if (tot < 2 || tot > 14 || (tot % 3) != 2) {
        return false;
    }
    mahcu::i32 codes[3] = {};
    mahcu::i32 sums[3] = {};
    mahcu::hand_suit_codes(counts, codes, sums);
    bool comp[4] = {};
    int res[4] = {};
    for (int s = 0; s < 3; ++s) {
        const mahcu::u8 fl = mahcu::suit_shape_flags(tb, codes[s]);
        comp[s] = (fl & mahcu::kSuitComplete) != 0U;
        res[s] = sums[s] % 3;
    }
    int h_pairs = 0;
    bool h_ok = true;
    int h_sum = 0;
    for (int h = 0; h < 7; ++h) {
        const int c = counts[27 + h];
        h_sum += c;
        if (c == 1 || c == 4) {
            h_ok = false;
        } else if (c == 2) {
            ++h_pairs;
        }
    }
    comp[3] = h_ok && (h_pairs <= 1);
    res[3] = h_sum % 3;

    int pair_groups = 0;
    for (int g = 0; g < 4; ++g) {
        if (!comp[g]) {
            return false;
        }
        if (res[g] == 2) {
            ++pair_groups;
        } else if (res[g] != 0) {
            return false;
        }
    }
    return pair_groups == 1;
}

bool is_complete_chii_14(const u8 h34[kTileFaces]) noexcept {
    int pairs = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (c == 2) {
            ++pairs;
        } else if (c != 0) {
            return false;
        }
    }
    return tot == 14 && pairs == 7;
}

bool is_complete_koku_14(const u8 h34[kTileFaces]) noexcept {
    int pairs = 0;
    int pres = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (!hydra3::v8_dfa::detail::is_orphan_face(t)) {
            if (c != 0) {
                return false;
            }
            continue;
        }
        if (c == 0 || c > 2) {
            return false;
        }
        ++pres;
        if (c == 2) {
            ++pairs;
        }
    }
    return tot == 14 && pres == 13 && pairs == 1;
}

u64 brute_wait_mask(
    const mahcu::Tables& tb,
    const u8 h34[kTileFaces],
    int rc_o,
    bool allow_chiitoi,
    bool allow_kokushi
) noexcept {
    if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return 0ULL;
    }
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return 0ULL;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != rc_o) {
        return 0ULL;
    }
    u8 h2[kTileFaces];
    std::memcpy(h2, h34, kTileFaces);
    u64 mask = 0ULL;
    for (int f = 0; f < kTileFaces; ++f) {
        if (h2[f] >= 4U) {
            continue;
        }
        ++h2[f];
        bool win = is_complete_std_14_or_open(tb, h2);
        if (!win && rc_o == 13 && allow_chiitoi) {
            win = is_complete_chii_14(h2);
        }
        if (!win && rc_o == 13 && allow_kokushi) {
            win = is_complete_koku_14(h2);
        }
        if (win) {
            mask |= (1ULL << static_cast<unsigned>(f));
        }
        --h2[f];
    }
    return mask;
}

u64 mahcu_swar_wait_mask(const mahcu::Tables& tb, const u8 h34[kTileFaces], int rc_o) noexcept {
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
    return (rc_o == 13) ? (cw | kokushi_wait_mask(h34)) : cw;
}

bool brute_seat_accepts(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 h34[kTileFaces]
) noexcept {
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return false;
        }
        if (h34[t] > 0U && !std::isfinite(spec.theta[static_cast<std::size_t>(t)])) {
            return false;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != spec.rc_o) {
        return false;
    }
    if (!spec.tenpai_required) {
        return true;
    }
    const u64 wm = brute_wait_mask(tb, h34, spec.rc_o, spec.allow_chiitoi, spec.allow_kokushi);
    return (wm != 0ULL) && ((wm & spec.genbutsu_mask) == 0ULL);
}

void enum_single_seat_rec(SingleSeatEnumCtx& ctx, int idx, int rem) {
    if (rem == 0) {
        if (brute_seat_accepts(*ctx.tb, *ctx.spec, ctx.cur.data())) {
            ctx.hands.push_back(ctx.cur);
        }
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const auto fi = static_cast<std::size_t>(face);
    const int max_c = std::min(static_cast<int>(ctx.supply[face]), rem);
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[fi] = static_cast<u8>(c);
            enum_single_seat_rec(ctx, idx + 1, rem - c);
        }
    }
    ctx.cur[fi] = 0U;
}

std::vector<std::array<u8, kTileFaces>> enumerate_valid_hands(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 supply[kTileFaces]
) {
    SingleSeatEnumCtx ctx;
    ctx.tb = &tb;
    ctx.spec = &spec;
    ctx.supply = supply;
    for (int f = 0; f < kTileFaces; ++f) {
        if (supply[f] > 0U && std::isfinite(spec.theta[static_cast<std::size_t>(f)])) {
            ctx.active_faces[ctx.n_active++] = f;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(supply[ctx.active_faces[i]]);
    }
    enum_single_seat_rec(ctx, 0, spec.rc_o);
    return ctx.hands;
}

bool check_world_conserved(
    const JointTableSpec& spec,
    const JointWorldSample& sample,
    const mahcu::Tables& tb
) noexcept {
    if (!sample.valid) {
        return false;
    }
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int sum = static_cast<int>(sample.hands[0][fi]) +
            static_cast<int>(sample.hands[1][fi]) + static_cast<int>(sample.hands[2][fi]) +
            static_cast<int>(sample.wall[fi]);
        if (sum != static_cast<int>(spec.supply[fi])) {
            return false;
        }
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        if (!brute_seat_accepts(tb, spec.seats[si], sample.hands[si].data())) {
            return false;
        }
    }
    return true;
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

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
