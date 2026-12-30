#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/action.hpp"
#include "v71_rung1_sampler_internal.hpp"

namespace hydra3::v71 {
namespace {

using detail::construct_shanten_matched_blocks;
using detail::FastRng;
using detail::first_available_cap_slot;
using detail::kFaces;
using detail::kRed5Face;
using detail::PublicTileCounts;
using detail::sample_discrete;
using detail::sigmoid_f;
using detail::sinkhorn_project_6;
using detail::try_construct_tenpai_hand;

void sample_single_belief_world(
    int k,
    const PublicTileCounts& pub,
    const std::array<std::array<float, 4>, kFaces>& b1_prob,
    const std::array<float, 3>& p_tenpai,
    const std::array<std::array<float, kFaces>, 3>& p_wait,
    const std::array<int, 3>& opp_disc,
    const std::array<int, 3>& opp_melds,
    std::uint64_t wseed,
    V71BeliefSampleResult& out
) noexcept {
    const auto ku = static_cast<std::size_t>(k);
    out.world_seeds[ku] = wseed;
    FastRng rng{wseed ^ 0x9FB21C651E98DF25ULL};

    std::array<int, kFaces> rem = pub.unseen;
    std::array<bool, 3> assigned{false, false, false};
    std::array<int, 3> placed_cnt{0, 0, 0};
    std::array<std::array<std::uint8_t, kFaces>, 3> opp_h{};

    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        if (pub.opp_need[ur] <= 0 || rng.next_f01() >= p_tenpai[ur]) {
            continue;
        }
        std::array<float, kFaces> w_b1{};
        for (int f = 0; f < kFaces; ++f) {
            w_b1[static_cast<std::size_t>(f)] = b1_prob[static_cast<std::size_t>(f)][ur + 1U];
        }
        for (int attempt = 0; attempt < 3; ++attempt) {
            const int wf = sample_discrete(p_wait[ur].data(), kFaces, rng);
            if (wf >= 0 &&
                try_construct_tenpai_hand(wf, pub.opp_need[ur], w_b1, rem, opp_h[ur], rng)) {
                assigned[ur] = true;
                placed_cnt[ur] = pub.opp_need[ur];
                ++out.tenpai_worlds[ur];
                break;
            }
        }
    }

    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        if (assigned[ur] || pub.opp_need[ur] < 4) {
            continue;
        }
        std::array<float, kFaces> w_b1{};
        for (int f = 0; f < kFaces; ++f) {
            w_b1[static_cast<std::size_t>(f)] = b1_prob[static_cast<std::size_t>(f)][ur + 1U];
        }
        placed_cnt[ur] = construct_shanten_matched_blocks(
            pub.opp_need[ur],
            opp_disc[ur],
            opp_melds[ur],
            w_b1,
            rem,
            opp_h[ur],
            rng
        );
    }

    std::array<int, 4> cap{};
    int rem_tot = 0;
    for (int f = 0; f < kFaces; ++f) {
        rem_tot += rem[static_cast<std::size_t>(f)];
    }
    int opp_rem_tot = 0;
    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        cap[ur + 1U] = assigned[ur] ? 0 : std::max(0, pub.opp_need[ur] - placed_cnt[ur]);
        opp_rem_tot += cap[ur + 1U];
    }
    cap[0] = std::max(0, rem_tot - opp_rem_tot);

    std::array<std::array<float, 4>, kFaces> q{};
    sinkhorn_project_6(rem, cap, b1_prob, q);

    std::array<int, kFaces> order{};
    for (int f = 0; f < kFaces; ++f) {
        order[static_cast<std::size_t>(f)] = f;
    }
    for (int i = kFaces - 1; i > 0; --i) {
        const int j = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(i + 1));
        std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(j)]);
    }

    std::array<std::uint8_t, kFaces> wall_h{};
    for (int f : order) {
        const auto uf = static_cast<std::size_t>(f);
        for (int copy = 0; copy < rem[uf]; ++copy) {
            std::array<float, 4> sw{};
            for (int c = 0; c < 4; ++c) {
                const auto uc = static_cast<std::size_t>(c);
                sw[uc] = (cap[uc] > 0) ? (q[uf][uc] * static_cast<float>(cap[uc])) : 0.0F;
            }
            int slot = sample_discrete(sw.data(), 4, rng);
            if (slot < 0 || cap[static_cast<std::size_t>(slot)] <= 0) {
                slot = first_available_cap_slot(cap);
            }
            if (slot >= 0) {
                --cap[static_cast<std::size_t>(slot)];
                if (slot == 0) {
                    ++wall_h[uf];
                } else {
                    ++opp_h[static_cast<std::size_t>(slot - 1)][uf];
                }
            }
        }
    }

    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        std::copy_n(opp_h[ur].begin(), kFaces, out.opp_hands_3x34.data() + (ku * 3U + ur) * kFaces);
    }
    std::copy_n(wall_h.begin(), kFaces, out.wall_bag_34.data() + ku * kFaces);

    for (int s = 0; s < 3; ++s) {
        const auto us = static_cast<std::size_t>(s);
        if (pub.unseen_aka[us] == 0) {
            continue;
        }
        const auto f5 = static_cast<std::size_t>(kRed5Face[us]);
        const std::array<float, 4> w5{
            static_cast<float>(wall_h[f5]),
            static_cast<float>(opp_h[0][f5]),
            static_cast<float>(opp_h[1][f5]),
            static_cast<float>(opp_h[2][f5]),
        };
        const int owner = sample_discrete(w5.data(), 4, rng);
        if (owner == 0) {
            out.wall_aka_3[ku * 3U + us] = 1U;
        } else if (owner >= 1 && owner <= 3) {
            out.opp_aka_3x3[(ku * 3U + static_cast<std::size_t>(owner - 1)) * 3U + us] = 1U;
        }
    }
}

}  // namespace

std::uint8_t v71_action_to_discard_tile37(int action_id, const mahcu::State& root) noexcept {
    int eff = action_id;
    if (mahcu::is_fused_riichi_action(eff)) {
        eff = mahcu::fused_riichi_discard_action(eff);
    }
    if (mahcu::is_discard_action(eff)) {
        return static_cast<std::uint8_t>(eff);
    }
    if (eff == mahcu::kActionTsumogiri) {
        const int ld = static_cast<int>(root.round.last_draw);
        return (ld >= 0 && ld < mahcu::kTileTypesWithRed) ? static_cast<std::uint8_t>(ld) : 255U;
    }
    return 255U;
}

void sample_v71_belief_worlds_host(
    const mahcu::State& root,
    int hero_seat,
    const float* b1_logits_34x4,
    const float* b2a_logits_3,
    const float* b2b_logits_3x34,
    int num_worlds,
    std::uint64_t seed,
    V71BeliefSampleResult& out
) {
    const int k_worlds = std::max(1, num_worlds);
    out.num_worlds = k_worlds;
    out.opp_hands_3x34.assign(static_cast<std::size_t>(k_worlds) * 3U * kFaces, 0U);
    out.opp_aka_3x3.assign(static_cast<std::size_t>(k_worlds) * 3U * 3U, 0U);
    out.wall_bag_34.assign(static_cast<std::size_t>(k_worlds) * kFaces, 0U);
    out.wall_aka_3.assign(static_cast<std::size_t>(k_worlds) * 3U, 0U);
    out.world_seeds.resize(static_cast<std::size_t>(k_worlds));
    out.tenpai_worlds = {};
    out.adapted_survivors = -1;

    const int hero = hero_seat & 3;
    const PublicTileCounts pub = detail::collect_public_tile_counts(root, hero);

    std::array<std::array<float, 4>, kFaces> b1_prob{};
    for (int f = 0; f < kFaces; ++f) {
        const auto uf = static_cast<std::size_t>(f);
        if (b1_logits_34x4 != nullptr) {
            const float* z = b1_logits_34x4 + uf * 4U;
            const float mz = std::max({z[0], z[1], z[2], z[3]});
            float sum = 0.0F;
            for (int c = 0; c < 4; ++c) {
                const float e = std::isfinite(z[c]) ? std::exp(z[c] - mz) : 0.0F;
                b1_prob[uf][static_cast<std::size_t>(c)] = e;
                sum += e;
            }
            const float inv = (sum > 0.0F) ? (1.0F / sum) : 0.25F;
            for (int c = 0; c < 4; ++c) {
                b1_prob[uf][static_cast<std::size_t>(c)] =
                    std::max(b1_prob[uf][static_cast<std::size_t>(c)] * inv, 1.0e-3F);
            }
        } else {
            b1_prob[uf] = {0.55F, 0.15F, 0.15F, 0.15F};
        }
    }

    std::array<float, 3> p_tenpai{};
    std::array<std::array<float, kFaces>, 3> p_wait{};
    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const int opp = (hero + 1 + r) & 3;
        const bool is_rii = root.players.riichi[opp] != 0;
        p_tenpai[ur] = is_rii ? 1.0F
                              : ((b2a_logits_3 != nullptr && std::isfinite(b2a_logits_3[ur]))
                                     ? std::clamp(sigmoid_f(b2a_logits_3[ur]), 0.0F, 0.98F)
                                     : 0.0F);
        const std::uint64_t rmask = pub.opp_river_mask[ur];
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            const bool in_river = ((rmask >> static_cast<unsigned int>(f)) & 1ULL) != 0ULL;
            float pw = 1.0F / static_cast<float>(kFaces);
            if (b2b_logits_3x34 != nullptr) {
                const float z = b2b_logits_3x34[ur * kFaces + uf];
                pw = std::isfinite(z) ? sigmoid_f(z) : 1.0e-3F;
            }
            p_wait[ur][uf] = in_river ? 0.0F : std::max(pw, 1.0e-4F);
        }
    }

    std::array<int, 3> opp_disc{};
    std::array<int, 3> opp_melds{};
    for (int r = 0; r < 3; ++r) {
        const int opp = (hero + 1 + r) & 3;
        opp_disc[static_cast<std::size_t>(r)] =
            std::clamp<int>(root.players.discard_counts[opp], 0, mahcu::kMaxRiverTiles);
        opp_melds[static_cast<std::size_t>(r)] =
            std::clamp<int>(root.players.meld_counts[opp], 0, mahcu::kMaxMelds);
    }

    FastRng master_rng{seed ^ 0xA24BAED4963EE407ULL};
    for (int k = 0; k < k_worlds; ++k) {
        sample_single_belief_world(
            k,
            pub,
            b1_prob,
            p_tenpai,
            p_wait,
            opp_disc,
            opp_melds,
            master_rng.next_u64(),
            out
        );
    }
}

float propose_v71_ringswap_world(
    const V71BeliefSampleResult& src,
    int world_idx,
    int target_rel,
    std::uint8_t non_riichi_mask,
    const float* b1_logits_34x4,
    std::uint64_t rng_seed,
    std::uint8_t* dst_opp_hands_3x34,
    std::uint8_t* dst_opp_aka_3x3,
    std::uint8_t* dst_wall_bag_34,
    std::uint8_t* dst_wall_aka_3
) noexcept {
    const auto ku = static_cast<std::size_t>(world_idx);
    std::copy_n(src.opp_hands_3x34.data() + ku * 3U * kFaces, 3U * kFaces, dst_opp_hands_3x34);
    std::copy_n(src.opp_aka_3x3.data() + ku * 3U * 3U, 3U * 3U, dst_opp_aka_3x3);
    std::copy_n(src.wall_bag_34.data() + ku * kFaces, kFaces, dst_wall_bag_34);
    std::copy_n(src.wall_aka_3.data() + ku * 3U, 3U, dst_wall_aka_3);

    if (target_rel < 0 || target_rel >= 3) {
        return 0.0F;
    }

    std::array<std::uint8_t*, 4> bags{
        dst_wall_bag_34,
        dst_opp_hands_3x34,
        dst_opp_hands_3x34 + kFaces,
        dst_opp_hands_3x34 + 2U * kFaces
    };
    std::array<std::uint8_t*, 4> akas{
        dst_wall_aka_3,
        dst_opp_aka_3x3,
        dst_opp_aka_3x3 + 3U,
        dst_opp_aka_3x3 + 6U
    };
    std::array<int, 4> sz{};
    for (int b = 0; b < 4; ++b) {
        int s = 0;
        const std::uint8_t* bp = bags[static_cast<std::size_t>(b)];
        for (int f = 0; f < kFaces; ++f) {
            s += static_cast<int>(bp[static_cast<std::size_t>(f)]);
        }
        sz[static_cast<std::size_t>(b)] = s;
    }

    const int u = target_rel + 1;
    if (sz[static_cast<std::size_t>(u)] <= 0) {
        return 0.0F;
    }

    FastRng rng{rng_seed ^ 0xD1B54A32D192ED03ULL};
    std::array<int, 3> alt_partners{};
    int n_alt = 0;
    for (int r = 0; r < 3; ++r) {
        if (r != target_rel && ((non_riichi_mask >> static_cast<unsigned int>(r)) & 1U) != 0U &&
            sz[static_cast<std::size_t>(r) + 1U] > 0) {
            alt_partners[static_cast<std::size_t>(n_alt++)] = r + 1;
        }
    }
    int v = -1;
    if (sz[0] > 0 && (n_alt == 0 || rng.next_f01() < 0.70F)) {
        v = 0;
    } else if (n_alt > 0) {
        v = alt_partners[static_cast<std::size_t>(
            rng.next_u64() % static_cast<std::uint64_t>(n_alt)
        )];
    }
    if (v < 0 || sz[static_cast<std::size_t>(v)] <= 0) {
        return 0.0F;
    }

    // Pick one uniform physical tile from bag u and one from bag v (symmetric physical-slot
    // proposal: q(w'|w) = q(w|w') = 1 / (|u| * |v|), strictly conserving all 136 tiles & red-5s).
    auto pick_phys = [&](int bag_id, int& face_out, int& red_suit_out) noexcept {
        const auto ub = static_cast<std::size_t>(bag_id);
        int idx = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(sz[ub]));
        const std::uint8_t* bp = bags[ub];
        const std::uint8_t* ap = akas[ub];
        face_out = 0;
        red_suit_out = -1;
        for (int f = 0; f < kFaces; ++f) {
            const int cnt = static_cast<int>(bp[static_cast<std::size_t>(f)]);
            if (idx < cnt) {
                face_out = f;
                for (int s = 0; s < 3; ++s) {
                    if (f == kRed5Face[static_cast<std::size_t>(s)] &&
                        ap[static_cast<std::size_t>(s)] != 0U && idx == 0) {
                        red_suit_out = s;
                    }
                }
                return;
            }
            idx -= cnt;
        }
    };

    int fx = 0;
    int rx = -1;
    int fy = 0;
    int ry = -1;
    pick_phys(u, fx, rx);
    pick_phys(v, fy, ry);
    if (fx == fy && rx == ry) {
        return 0.0F;
    }

    const auto uu = static_cast<std::size_t>(u);
    const auto uv = static_cast<std::size_t>(v);
    --bags[uu][static_cast<std::size_t>(fx)];
    ++bags[uv][static_cast<std::size_t>(fx)];
    --bags[uv][static_cast<std::size_t>(fy)];
    ++bags[uu][static_cast<std::size_t>(fy)];
    if (rx >= 0) {
        akas[uu][static_cast<std::size_t>(rx)] = 0U;
        akas[uv][static_cast<std::size_t>(rx)] = 1U;
    }
    if (ry >= 0) {
        akas[uv][static_cast<std::size_t>(ry)] = 0U;
        akas[uu][static_cast<std::size_t>(ry)] = 1U;
    }

    if (b1_logits_34x4 == nullptr || fx == fy) {
        return 0.0F;
    }
    auto log_b1 = [&](int f, int bag_id) noexcept -> float {
        const float* z = b1_logits_34x4 + static_cast<std::size_t>(f) * 4U;
        const float mz = std::max({z[0], z[1], z[2], z[3]});
        float sum = 0.0F;
        std::array<float, 4> p{};
        for (int c = 0; c < 4; ++c) {
            const float e = std::isfinite(z[c]) ? std::exp(z[c] - mz) : 0.0F;
            p[static_cast<std::size_t>(c)] = e;
            sum += e;
        }
        const float inv = (sum > 0.0F) ? (1.0F / sum) : 0.25F;
        const float pb = std::max(p[static_cast<std::size_t>(bag_id)] * inv, 1.0e-3F);
        return std::log(pb);
    };
    return (log_b1(fx, v) + log_b1(fy, u)) - (log_b1(fx, u) + log_b1(fy, v));
}

V71PonderSlotKey make_v71_ponder_key(const mahcu::State& st, int hero_seat) noexcept {
    V71PonderSlotKey k{};
    const int hero = hero_seat & 3;
    k.hero_seat = hero;
    k.round = static_cast<int>(st.round.round);
    k.honba = static_cast<int>(st.round.honba);
    k.live_wall =
        std::clamp<int>(st.round.next_deck_ix - static_cast<int>(st.round.last_deck_ix) + 1, 0, 70);
    int disc = 0;
    int melds = 0;
    std::uint8_t rii_mask = 0U;
    std::uint64_t rhash = 0xCBF29CE484222325ULL;  // FNV-1a 64-bit offset basis
    auto mix_u64 = [&](std::uint64_t v) noexcept {
        rhash ^= v;
        rhash *= 0x100000001B3ULL;
    };
    for (int p = 0; p < 4; ++p) {
        if (st.players.riichi[p] != 0) {
            rii_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(p));
        }
        const int dc = std::clamp<int>(st.players.discard_counts[p], 0, mahcu::kMaxRiverTiles);
        disc += dc;
        melds += std::clamp<int>(st.players.meld_counts[p], 0, mahcu::kMaxMelds);
        mix_u64(static_cast<std::uint64_t>(dc));
        for (int r = 0; r < dc; ++r) {
            mix_u64(static_cast<std::uint64_t>(st.players.river[p][r]));
        }
    }
    k.total_discards = disc;
    k.total_melds = melds;
    k.riichi_mask = rii_mask;
    k.river_hash = rhash;
    int dlen = 0;
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        if (st.round.dora_indicators[i] >= 0) {
            ++dlen;
        }
    }
    k.dora_len = dlen;
    for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
        k.hero_hand37[static_cast<std::size_t>(t)] = st.players.hand_with_red[hero][t];
    }
    return k;
}

int adapt_v71_pondered_worlds(
    const mahcu::State& root,
    int hero_seat,
    const V71PonderSlotKey& prev_key,
    const V71BeliefSampleResult& prev_worlds,
    std::uint64_t resample_seed,
    V71BeliefSampleResult& out_worlds
) {
    const int k_n = prev_worlds.num_worlds;
    if (k_n <= 0 || prev_key.hero_seat < 0) {
        return -1;
    }
    const int hero = hero_seat & 3;
    const V71PonderSlotKey cur = make_v71_ponder_key(root, hero);
    if (cur.hero_seat != prev_key.hero_seat || cur.round != prev_key.round ||
        cur.honba != prev_key.honba || cur.total_discards != prev_key.total_discards ||
        cur.total_melds != prev_key.total_melds || cur.dora_len != prev_key.dora_len ||
        cur.riichi_mask != prev_key.riichi_mask || cur.river_hash != prev_key.river_hash) {
        return -1;
    }

    int added_t37 = -1;
    int total_diff = 0;
    bool ok_diff = true;
    for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
        const auto ut = static_cast<std::size_t>(t);
        const int d =
            static_cast<int>(cur.hero_hand37[ut]) - static_cast<int>(prev_key.hero_hand37[ut]);
        if (d < 0 || d > 1) {
            ok_diff = false;
            break;
        }
        if (d == 1) {
            added_t37 = t;
            ++total_diff;
        }
    }
    if (!ok_diff || total_diff > 1) {
        return -1;
    }

    if (total_diff == 0) {
        if (cur.live_wall != prev_key.live_wall) {
            return -1;
        }
        out_worlds = prev_worlds;
        for (int k = 0; k < k_n; ++k) {
            if (!verify_v71_belief_world_conservation(root, hero, out_worlds, k)) {
                return -1;
            }
        }
        out_worlds.adapted_survivors = k_n;
        return k_n;
    }

    // Hero drew exactly 1 tile `added_t37` from the live wall.
    if (cur.live_wall != prev_key.live_wall - 1 || added_t37 < 0) {
        return -1;
    }
    const int df = mahcu::to_tile_type(added_t37);
    const bool is_red = mahcu::is_red_tile(added_t37);
    int rsuit = -1;
    for (int s = 0; s < 3; ++s) {
        if (df == kRed5Face[static_cast<std::size_t>(s)]) {
            rsuit = s;
        }
    }

    out_worlds = prev_worlds;
    std::vector<int> survivors;
    survivors.reserve(static_cast<std::size_t>(k_n));
    for (int k = 0; k < k_n; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        std::uint8_t& wc = out_worlds.wall_bag_34[ku * kFaces + static_cast<std::size_t>(df)];
        const std::uint8_t wa =
            (rsuit >= 0) ? out_worlds.wall_aka_3[ku * 3U + static_cast<std::size_t>(rsuit)] : 0U;
        const bool ok = is_red ? (wc >= 1U && wa >= 1U) : (wc >= 1U && (rsuit < 0 || wc > wa));
        if (ok) {
            --wc;
            if (is_red && rsuit >= 0) {
                out_worlds.wall_aka_3[ku * 3U + static_cast<std::size_t>(rsuit)] = 0U;
            }
            survivors.push_back(k);
        }
    }

    const int n_surv = static_cast<int>(survivors.size());
    if (n_surv < std::max(1, k_n / 4)) {
        return -1;
    }

    // Compact unique surviving particles into [0 .. n_surv - 1] (survivors[i] >= i always holds,
    // so forward copy never overwrites an uncopied survivor) before resampling [n_surv .. k_n - 1].
    for (int i = 0; i < n_surv; ++i) {
        const auto dst_k = static_cast<std::size_t>(i);
        const auto src_k = static_cast<std::size_t>(survivors[dst_k]);
        if (src_k == dst_k) {
            continue;
        }
        std::copy_n(
            out_worlds.opp_hands_3x34.data() + src_k * 3U * kFaces,
            3U * kFaces,
            out_worlds.opp_hands_3x34.data() + dst_k * 3U * kFaces
        );
        std::copy_n(
            out_worlds.opp_aka_3x3.data() + src_k * 3U * 3U,
            3U * 3U,
            out_worlds.opp_aka_3x3.data() + dst_k * 3U * 3U
        );
        std::copy_n(
            out_worlds.wall_bag_34.data() + src_k * kFaces,
            kFaces,
            out_worlds.wall_bag_34.data() + dst_k * kFaces
        );
        std::copy_n(
            out_worlds.wall_aka_3.data() + src_k * 3U,
            3U,
            out_worlds.wall_aka_3.data() + dst_k * 3U
        );
        out_worlds.world_seeds[dst_k] = out_worlds.world_seeds[src_k];
    }

    FastRng rng{resample_seed ^ 0xD1B54A32D192ED03ULL};
    for (int k = n_surv; k < k_n; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const auto src_k =
            static_cast<std::size_t>(rng.next_u64() % static_cast<std::uint64_t>(n_surv));
        std::copy_n(
            out_worlds.opp_hands_3x34.data() + src_k * 3U * kFaces,
            3U * kFaces,
            out_worlds.opp_hands_3x34.data() + ku * 3U * kFaces
        );
        std::copy_n(
            out_worlds.opp_aka_3x3.data() + src_k * 3U * 3U,
            3U * 3U,
            out_worlds.opp_aka_3x3.data() + ku * 3U * 3U
        );
        std::copy_n(
            out_worlds.wall_bag_34.data() + src_k * kFaces,
            kFaces,
            out_worlds.wall_bag_34.data() + ku * kFaces
        );
        std::copy_n(
            out_worlds.wall_aka_3.data() + src_k * 3U,
            3U,
            out_worlds.wall_aka_3.data() + ku * 3U
        );
        out_worlds.world_seeds[ku] = rng.next_u64();
    }
    for (int k = 0; k < k_n; ++k) {
        if (!verify_v71_belief_world_conservation(root, hero, out_worlds, k)) {
            return -1;
        }
    }
    out_worlds.adapted_survivors = n_surv;
    return n_surv;
}

}  // namespace hydra3::v71
