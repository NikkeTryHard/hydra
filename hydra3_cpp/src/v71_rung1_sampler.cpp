#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace hydra3::v71 {
namespace {

constexpr int kFaces = mahcu::kTileTypes;  // 34
constexpr std::array<int, 3> kRed5Face{4, 13, 22};

struct FastRng {
    std::uint64_t state = 1ULL;

    [[nodiscard]] std::uint64_t next_u64() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    [[nodiscard]] float next_f01() noexcept {
        return static_cast<float>(next_u64() >> 40U) * (1.0F / 16777216.0F);
    }
};

[[nodiscard]] float sigmoid_f(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(x);
    return e / (1.0F + e);
}

struct PublicTileCounts {
    std::array<int, kFaces> vis{};
    std::array<int, 3> vis_aka{};
    std::array<int, kFaces> unseen{};
    std::array<int, 3> unseen_aka{};
    std::array<int, 3> opp_need{};
    std::array<std::uint64_t, 3> opp_river_mask{};
    int total_unseen = 0;
    int expected_wall_bag = 0;
    int n_visible_dora = 0;
    int total_kans = 0;
};

[[nodiscard]] PublicTileCounts collect_public_tile_counts(
    const mahcu::State& root,
    int hero_seat
) noexcept {
    PublicTileCounts c{};
    const int hero = hero_seat & 3;
    auto add_face = [&](int f, bool is_red) noexcept {
        if (f >= 0 && f < kFaces) {
            ++c.vis[static_cast<std::size_t>(f)];
            if (is_red && f < 27) {
                c.vis_aka[static_cast<std::size_t>(f / 9)] = 1;
            }
        }
    };

    // 1. Hero's concealed hand.
    for (int f = 0; f < kFaces; ++f) {
        c.vis[static_cast<std::size_t>(f)] += static_cast<int>(root.players.hand[hero][f]);
    }
    for (int s = 0; s < 3; ++s) {
        if (root.players.hand_with_red[hero][kFaces + s] > 0) {
            c.vis_aka[static_cast<std::size_t>(s)] = 1;
        }
    }

    // 2. All 4 players' melds and uncalled river discards.
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int mc = std::clamp<int>(root.players.meld_counts[p], 0, mahcu::kMaxMelds);
        for (int slot = 0; slot < mc; ++slot) {
            const mahcu::u16 m = root.players.melds[p][slot];
            if (mahcu::meld_is_empty(m)) {
                continue;
            }
            const int tgt = mahcu::meld_target_type(m);
            const bool has_red = mahcu::meld_contains_red(m);
            if (mahcu::meld_is_chi(m)) {
                const int idx = mahcu::chi_index(mahcu::meld_action(m));
                const int lo = tgt - idx;
                for (int d = 0; d < 3; ++d) {
                    const int cf = lo + d;
                    add_face(cf, has_red && (cf == 4 || cf == 13 || cf == 22));
                }
            } else if (mahcu::meld_is_pon(m)) {
                add_face(tgt, has_red);
                add_face(tgt, false);
                add_face(tgt, false);
            } else if (mahcu::meld_is_kan(m)) {
                add_face(tgt, has_red);
                add_face(tgt, false);
                add_face(tgt, false);
                add_face(tgt, false);
            }
        }
        const int dc = std::clamp<int>(root.players.discard_counts[p], 0, mahcu::kMaxRiverTiles);
        std::uint64_t rmask = 0ULL;
        for (int r = 0; r < dc; ++r) {
            const mahcu::u16 e = root.players.river[p][r];
            if (e == mahcu::kEmptyRiver) {
                continue;
            }
            const int t37 = mahcu::river_tile(e);
            const int f = mahcu::to_tile_type(t37);
            if (f >= 0 && f < kFaces) {
                rmask |= (1ULL << static_cast<unsigned int>(f));
            }
            if (!mahcu::river_is_called_away(e)) {
                add_face(f, mahcu::is_red_tile(t37));
            }
        }
        if (p != hero) {
            const int rel = (p - hero + 4) & 3;
            c.opp_river_mask[static_cast<std::size_t>(rel - 1)] = rmask;
            const bool opp_has_drawn =
                (p == static_cast<int>(root.current_player) && root.round.target < 0);
            c.opp_need[static_cast<std::size_t>(rel - 1)] =
                std::max(0, (opp_has_drawn ? 14 : 13) - 3 * mc);
        }
        c.total_kans += std::clamp<int>(root.players.n_kan[p], 0, mahcu::kMaxKansPerRound);
    }

    // 2b. Public post-Riichi table-wide genbutsu: once an opponent declares Riichi, every discard
    //     by any seat afterward is public permanent genbutsu for that opponent (unless they Ron).
    const int n_hist = std::clamp<int>(root.round.round_step, 0, mahcu::kActionHistoryLength);
    std::array<bool, 4> seen_riichi{};
    for (int s = 0; s < n_hist; ++s) {
        const int pl = static_cast<int>(root.round.action_history[0][s]);
        const int act = static_cast<int>(root.round.action_history[1][s]);
        if (pl < 0 || pl >= 4 || act < 0) {
            continue;
        }
        if (act == mahcu::kActionRiichi) {
            seen_riichi[static_cast<std::size_t>(pl)] = true;
            continue;
        }
        if (act < 37) {
            const int f = mahcu::to_tile_type(act);
            if (f >= 0 && f < kFaces) {
                const std::uint64_t bit = 1ULL << static_cast<unsigned int>(f);
                for (int r = 0; r < 3; ++r) {
                    const int opp = (hero + 1 + r) & 3;
                    if (seen_riichi[static_cast<std::size_t>(opp)]) {
                        c.opp_river_mask[static_cast<std::size_t>(r)] |= bit;
                    }
                }
            }
        }
    }

    // 3. Revealed omote dora indicators.
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(root.round.dora_indicators[i]);
        if (ind >= 0) {
            ++c.n_visible_dora;
            add_face(mahcu::to_tile_type(ind), mahcu::is_red_tile(ind));
        }
    }

    // 4. Unseen remaining counts & exact wall-bag size.
    for (int f = 0; f < kFaces; ++f) {
        const auto uf = static_cast<std::size_t>(f);
        c.unseen[uf] = std::clamp(4 - c.vis[uf], 0, 4);
        c.total_unseen += c.unseen[uf];
    }
    for (int s = 0; s < 3; ++s) {
        const auto us = static_cast<std::size_t>(s);
        const int f5 = kRed5Face[us];
        c.unseen_aka[us] =
            (c.vis_aka[us] == 0 && c.unseen[static_cast<std::size_t>(f5)] > 0) ? 1 : 0;
    }
    const int opp_tot = c.opp_need[0] + c.opp_need[1] + c.opp_need[2];
    c.expected_wall_bag = std::max(0, c.total_unseen - opp_tot);
    return c;
}

[[nodiscard]] int sample_discrete(const float* weights, int n, FastRng& rng) noexcept {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0F && std::isfinite(weights[i])) {
            sum += static_cast<double>(weights[i]);
        }
    }
    if (sum <= 0.0) {
        return -1;
    }
    double target = static_cast<double>(rng.next_f01()) * sum;
    int last_pos = -1;
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0F && std::isfinite(weights[i])) {
            last_pos = i;
            target -= static_cast<double>(weights[i]);
            if (target <= 0.0) {
                return i;
            }
        }
    }
    return last_pos;
}

// Attempts to assemble a tile-conserved tenpai hand of size `need = 3*m + 1` waiting on `wait_f`
// from `rem[]` weighted by `w_b1[0..33]`. Returns true and writes `hand_out` + updates `rem`
// only if all `need` tiles fit legally in `rem[]`.
[[nodiscard]] bool try_construct_tenpai_hand(
    int wait_f,
    int need,
    const std::array<float, kFaces>& w_b1,
    std::array<int, kFaces>& rem,
    std::array<std::uint8_t, kFaces>& hand_out,
    FastRng& rng
) noexcept {
    if (need < 1 || ((need - 1) % 3) != 0) {
        return false;
    }
    const int melds_total = (need - 1) / 3;
    std::array<int, kFaces> avail = rem;
    std::array<std::uint8_t, kFaces> built{};
    auto take = [&](int f, int cnt) noexcept -> bool {
        if (f < 0 || f >= kFaces || avail[static_cast<std::size_t>(f)] < cnt) {
            return false;
        }
        avail[static_cast<std::size_t>(f)] -= cnt;
        built[static_cast<std::size_t>(f)] =
            static_cast<std::uint8_t>(built[static_cast<std::size_t>(f)] + cnt);
        return true;
    };

    // 1. Select wait shape around `wait_f`: sequence wait, shanpon, or tanki.
    struct WaitCand {
        int kind = 0;  // 0=seq(t1,t2), 1=shanpon(wait_f), 2=tanki(wait_f)
        int t1 = -1;
        int t2 = -1;
        float score = 0.0F;
    };

    std::array<WaitCand, 8> wc{};
    int n_wc = 0;
    if (melds_total >= 1 && wait_f < 27) {
        const int suit = wait_f / 9;
        const int r = wait_f % 9;
        auto add_seq_wait = [&](int r1, int r2, float mult) noexcept {
            if (r1 >= 0 && r2 <= 8) {
                const int f1 = suit * 9 + r1;
                const int f2 = suit * 9 + r2;
                if (avail[static_cast<std::size_t>(f1)] >= 1 &&
                    avail[static_cast<std::size_t>(f2)] >= 1) {
                    const float sc = mult * w_b1[static_cast<std::size_t>(f1)] *
                        w_b1[static_cast<std::size_t>(f2)];
                    wc[static_cast<std::size_t>(n_wc++)] = {0, f1, f2, std::max(sc, 1.0e-5F)};
                }
            }
        };
        // Ryanmen / Penchan / Kanchan waits:
        add_seq_wait(r - 2, r - 1, (r >= 3) ? 2.5F : 1.0F);
        add_seq_wait(r + 1, r + 2, (r <= 5) ? 2.5F : 1.0F);
        add_seq_wait(r - 1, r + 1, 1.2F);
    }
    if (melds_total >= 1 && avail[static_cast<std::size_t>(wait_f)] >= 2) {
        const float w = w_b1[static_cast<std::size_t>(wait_f)];
        wc[static_cast<std::size_t>(n_wc++)] = {1, wait_f, wait_f, std::max(1.2F * w * w, 1.0e-5F)};
    }
    if (avail[static_cast<std::size_t>(wait_f)] >= 1) {
        const float w = w_b1[static_cast<std::size_t>(wait_f)];
        wc[static_cast<std::size_t>(n_wc++)] = {2, wait_f, -1, std::max(0.5F * w, 1.0e-5F)};
    }
    if (n_wc == 0) {
        return false;
    }

    std::array<float, 8> w_scores{};
    for (int i = 0; i < n_wc; ++i) {
        w_scores[static_cast<std::size_t>(i)] = wc[static_cast<std::size_t>(i)].score;
    }
    const int pick_w = sample_discrete(w_scores.data(), n_wc, rng);
    if (pick_w < 0) {
        return false;
    }
    const WaitCand chosen = wc[static_cast<std::size_t>(pick_w)];
    int melds_rem = melds_total;
    bool need_pair = false;
    if (chosen.kind == 0) {
        if (!take(chosen.t1, 1) || !take(chosen.t2, 1)) {
            return false;
        }
        --melds_rem;
        need_pair = true;
    } else if (chosen.kind == 1) {
        if (!take(wait_f, 2)) {
            return false;
        }
        --melds_rem;
        need_pair = true;
    } else {
        if (!take(wait_f, 1)) {
            return false;
        }
        need_pair = false;
    }

    // 2. Sample pair (if needed).
    if (need_pair) {
        std::array<float, kFaces> p_scores{};
        for (int f = 0; f < kFaces; ++f) {
            if (avail[static_cast<std::size_t>(f)] >= 2 && (chosen.kind != 1 || f != wait_f)) {
                const float w = w_b1[static_cast<std::size_t>(f)];
                p_scores[static_cast<std::size_t>(f)] = std::max(w * w, 1.0e-6F);
            }
        }
        const int pf = sample_discrete(p_scores.data(), kFaces, rng);
        if (pf < 0 || !take(pf, 2)) {
            return false;
        }
    }

    // 3. Sample `melds_rem` complete melds (21 sequences + 34 triplets = 55 candidates).
    constexpr int kSeqs = 21;
    constexpr int kMeldCands = kSeqs + kFaces;
    for (int m = 0; m < melds_rem; ++m) {
        std::array<float, kMeldCands> ms{};
        int idx = 0;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r < 7; ++r) {
                const auto f0 = static_cast<std::size_t>(s) * 9U + static_cast<std::size_t>(r);
                if (avail[f0] >= 1 && avail[f0 + 1U] >= 1 && avail[f0 + 2U] >= 1) {
                    const float sc = 2.0F * w_b1[f0] * w_b1[f0 + 1U] * w_b1[f0 + 2U];
                    ms[static_cast<std::size_t>(idx)] = std::max(sc, 1.0e-6F);
                }
                ++idx;
            }
        }
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            if (avail[uf] >= 3) {
                const float w = w_b1[uf];
                ms[static_cast<std::size_t>(kSeqs) + uf] = std::max(w * w * w, 1.0e-6F);
            }
        }
        const int pm = sample_discrete(ms.data(), kMeldCands, rng);
        if (pm < 0) {
            return false;
        }
        if (pm < kSeqs) {
            const int s = pm / 7;
            const int r = pm % 7;
            const int f0 = s * 9 + r;
            if (!take(f0, 1) || !take(f0 + 1, 1) || !take(f0 + 2, 1)) {
                return false;
            }
        } else {
            const int f = pm - kSeqs;
            if (!take(f, 3)) {
                return false;
            }
        }
    }

    rem = avail;
    hand_out = built;
    return true;
}

// Constructs realistic shanten-matched meld/pair/taatsu structure for a non-tenpai opponent
// before Sinkhorn fills the remaining floating tiles. Eliminates the shanten~4.0 independent-tile
// OOD bias fed into priv_ema while strictly preserving exact 136-tile conservation.
[[nodiscard]] int construct_shanten_matched_blocks(
    int need,
    int opp_discards,
    int opp_melds,
    const std::array<float, kFaces>& w_b1,
    std::array<int, kFaces>& rem,
    std::array<std::uint8_t, kFaces>& hand_out,
    FastRng& rng
) noexcept {
    if (need < 4) {
        return 0;
    }
    const int max_melds = (need - 1) / 3;
    int target_melds = 0;
    if (opp_melds >= 1 || opp_discards >= 8) {
        target_melds = std::max(0, max_melds - 1);
    } else if (opp_discards >= 4) {
        target_melds = std::min(max_melds, 2);
    } else {
        target_melds = std::min(max_melds, 1);
    }
    int placed = 0;
    auto can_place = [&](int k) noexcept {
        return placed + k <= need - 1;
    };
    auto take_live = [&](int f, int cnt) noexcept {
        rem[static_cast<std::size_t>(f)] -= cnt;
        hand_out[static_cast<std::size_t>(f)] =
            static_cast<std::uint8_t>(hand_out[static_cast<std::size_t>(f)] + cnt);
        placed += cnt;
    };

    constexpr int kSeqs = 21;
    constexpr int kMeldCands = kSeqs + kFaces;
    for (int m = 0; m < target_melds && can_place(3); ++m) {
        std::array<float, kMeldCands> ms{};
        int idx = 0;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r < 7; ++r) {
                const auto f0 = static_cast<std::size_t>(s) * 9U + static_cast<std::size_t>(r);
                if (rem[f0] >= 1 && rem[f0 + 1U] >= 1 && rem[f0 + 2U] >= 1) {
                    ms[static_cast<std::size_t>(idx)] =
                        std::max(2.0F * w_b1[f0] * w_b1[f0 + 1U] * w_b1[f0 + 2U], 1.0e-6F);
                }
                ++idx;
            }
        }
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            if (rem[uf] >= 3) {
                const float w = w_b1[uf];
                ms[static_cast<std::size_t>(kSeqs) + uf] = std::max(w * w * w, 1.0e-6F);
            }
        }
        const int pm = sample_discrete(ms.data(), kMeldCands, rng);
        if (pm < 0) {
            break;
        }
        if (pm < kSeqs) {
            const int f0 = (pm / 7) * 9 + (pm % 7);
            take_live(f0, 1);
            take_live(f0 + 1, 1);
            take_live(f0 + 2, 1);
        } else {
            take_live(pm - kSeqs, 3);
        }
    }

    if (can_place(2)) {
        std::array<float, kFaces> ps{};
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            if (rem[uf] >= 2) {
                ps[uf] = std::max(w_b1[uf] * w_b1[uf], 1.0e-6F);
            }
        }
        const int pf = sample_discrete(ps.data(), kFaces, rng);
        if (pf >= 0) {
            take_live(pf, 2);
        }
    }

    constexpr int kTaatsuCands = 3 * (8 + 7);
    if (can_place(2)) {
        std::array<float, kTaatsuCands> ts{};
        std::array<int, kTaatsuCands> tf1{};
        std::array<int, kTaatsuCands> tf2{};
        int ti = 0;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r < 8; ++r) {
                const int f0 = s * 9 + r;
                const auto uf0 = static_cast<std::size_t>(f0);
                if (rem[uf0] >= 1 && rem[uf0 + 1U] >= 1) {
                    const float mult = (r >= 1 && r <= 6) ? 2.2F : 1.0F;
                    ts[static_cast<std::size_t>(ti)] =
                        std::max(mult * w_b1[uf0] * w_b1[uf0 + 1U], 1.0e-6F);
                }
                tf1[static_cast<std::size_t>(ti)] = f0;
                tf2[static_cast<std::size_t>(ti)] = f0 + 1;
                ++ti;
            }
            for (int r = 0; r < 7; ++r) {
                const int f0 = s * 9 + r;
                const auto uf0 = static_cast<std::size_t>(f0);
                if (rem[uf0] >= 1 && rem[uf0 + 2U] >= 1) {
                    ts[static_cast<std::size_t>(ti)] =
                        std::max(1.1F * w_b1[uf0] * w_b1[uf0 + 2U], 1.0e-6F);
                }
                tf1[static_cast<std::size_t>(ti)] = f0;
                tf2[static_cast<std::size_t>(ti)] = f0 + 2;
                ++ti;
            }
        }
        const int pt = sample_discrete(ts.data(), kTaatsuCands, rng);
        if (pt >= 0) {
            take_live(tf1[static_cast<std::size_t>(pt)], 1);
            take_live(tf2[static_cast<std::size_t>(pt)], 1);
        }
    }
    return placed;
}

[[nodiscard]] int first_available_cap_slot(const std::array<int, 4>& cap) noexcept {
    for (int c = 0; c < 4; ++c) {
        if (cap[static_cast<std::size_t>(c)] > 0) {
            return c;
        }
    }
    return -1;
}

void sinkhorn_project_6(
    const std::array<int, kFaces>& rem,
    const std::array<int, 4>& cap,
    const std::array<std::array<float, 4>, kFaces>& b1_prob,
    std::array<std::array<float, 4>, kFaces>& q
) noexcept {
    q = {};
    for (int f = 0; f < kFaces; ++f) {
        const auto uf = static_cast<std::size_t>(f);
        if (rem[uf] <= 0) {
            continue;
        }
        for (int c = 0; c < 4; ++c) {
            const auto uc = static_cast<std::size_t>(c);
            q[uf][uc] = (cap[uc] > 0) ? b1_prob[uf][uc] : 0.0F;
        }
    }
    for (int it = 0; it < 6; ++it) {
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            if (rem[uf] <= 0) {
                continue;
            }
            const float rs = q[uf][0] + q[uf][1] + q[uf][2] + q[uf][3];
            if (rs > 1.0e-12F) {
                const float sc = static_cast<float>(rem[uf]) / rs;
                for (float& v : q[uf]) {
                    v *= sc;
                }
            }
        }
        for (int c = 0; c < 4; ++c) {
            const auto uc = static_cast<std::size_t>(c);
            if (cap[uc] <= 0) {
                continue;
            }
            float cs = 0.0F;
            for (int f = 0; f < kFaces; ++f) {
                cs += q[static_cast<std::size_t>(f)][uc];
            }
            if (cs > 1.0e-12F) {
                const float sc = static_cast<float>(cap[uc]) / cs;
                for (int f = 0; f < kFaces; ++f) {
                    q[static_cast<std::size_t>(f)][uc] *= sc;
                }
            }
        }
    }
}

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

    const int hero = hero_seat & 3;
    const PublicTileCounts pub = collect_public_tile_counts(root, hero);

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

bool verify_v71_belief_world_conservation(
    const mahcu::State& root,
    int hero_seat,
    const V71BeliefSampleResult& worlds,
    int world_idx,
    std::string* err_out
) {
    auto fail = [&](const std::string& msg) {
        if (err_out != nullptr) {
            *err_out = msg;
        }
        return false;
    };
    if (world_idx < 0 || world_idx >= worlds.num_worlds) {
        return fail("world_idx out of range");
    }
    const int hero = hero_seat & 3;
    const PublicTileCounts pub = collect_public_tile_counts(root, hero);
    const auto ku = static_cast<std::size_t>(world_idx);

    std::array<int, kFaces> total = pub.vis;
    std::array<int, 3> aka_total = pub.vis_aka;

    for (int r = 0; r < 3; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const std::uint8_t* oh = worlds.opp_hands_3x34.data() + (ku * 3U + ur) * kFaces;
        const std::uint8_t* oa = worlds.opp_aka_3x3.data() + (ku * 3U + ur) * 3U;
        int sum_opp = 0;
        for (int f = 0; f < kFaces; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            sum_opp += static_cast<int>(oh[uf]);
            total[uf] += static_cast<int>(oh[uf]);
        }
        if (sum_opp != pub.opp_need[ur]) {
            return fail(
                "opp " + std::to_string(r) + " hand size mismatch: got " + std::to_string(sum_opp) +
                ", expected " + std::to_string(pub.opp_need[ur])
            );
        }
        for (int s = 0; s < 3; ++s) {
            const auto us = static_cast<std::size_t>(s);
            if (oa[us] > 1U) {
                return fail("opp aka > 1");
            }
            if (oa[us] == 1U && oh[static_cast<std::size_t>(kRed5Face[us])] == 0U) {
                return fail("opp owns red-5 without holding face-5");
            }
            aka_total[us] += static_cast<int>(oa[us]);
        }
    }

    const std::uint8_t* wb = worlds.wall_bag_34.data() + ku * kFaces;
    const std::uint8_t* wa = worlds.wall_aka_3.data() + ku * 3U;
    int sum_wall = 0;
    for (int f = 0; f < kFaces; ++f) {
        const auto uf = static_cast<std::size_t>(f);
        sum_wall += static_cast<int>(wb[uf]);
        total[uf] += static_cast<int>(wb[uf]);
    }
    const int deck_expected =
        (static_cast<int>(root.round.next_deck_ix) + 1) - pub.n_visible_dora - pub.total_kans;
    if (sum_wall != pub.expected_wall_bag || sum_wall != deck_expected) {
        return fail(
            "wall_bag mismatch: got " + std::to_string(sum_wall) +
            ", expected_pub=" + std::to_string(pub.expected_wall_bag) +
            ", deck_expected=" + std::to_string(deck_expected)
        );
    }
    for (int s = 0; s < 3; ++s) {
        const auto us = static_cast<std::size_t>(s);
        if (wa[us] > 1U) {
            return fail("wall aka > 1");
        }
        if (wa[us] == 1U && wb[static_cast<std::size_t>(kRed5Face[us])] == 0U) {
            return fail("wall owns red-5 without holding face-5");
        }
        aka_total[us] += static_cast<int>(wa[us]);
        if (aka_total[us] != 1) {
            return fail(
                "red-5 suit " + std::to_string(s) + " total=" + std::to_string(aka_total[us])
            );
        }
    }

    int grand_total = 0;
    for (int f = 0; f < kFaces; ++f) {
        const auto uf = static_cast<std::size_t>(f);
        if (total[uf] != 4) {
            return fail("face " + std::to_string(f) + " total=" + std::to_string(total[uf]));
        }
        grand_total += total[uf];
    }
    if (grand_total != mahcu::kPhysicalTiles) {
        return fail("grand_total=" + std::to_string(grand_total));
    }
    return true;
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
    for (int p = 0; p < 4; ++p) {
        disc += std::clamp<int>(st.players.discard_counts[p], 0, mahcu::kMaxRiverTiles);
        melds += std::clamp<int>(st.players.meld_counts[p], 0, mahcu::kMaxMelds);
    }
    k.total_discards = disc;
    k.total_melds = melds;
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
        cur.total_melds != prev_key.total_melds || cur.dora_len != prev_key.dora_len) {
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
        if (!verify_v71_belief_world_conservation(root, hero, out_worlds, 0)) {
            return -1;
        }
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

    std::vector<std::uint8_t> is_surv(static_cast<std::size_t>(k_n), 0U);
    for (int s : survivors) {
        is_surv[static_cast<std::size_t>(s)] = 1U;
    }
    FastRng rng{resample_seed ^ 0xD1B54A32D192ED03ULL};
    for (int k = 0; k < k_n; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        if (is_surv[ku] != 0U) {
            continue;
        }
        const auto src_k = static_cast<std::size_t>(
            survivors[static_cast<std::size_t>(rng.next_u64() % static_cast<std::uint64_t>(n_surv))]
        );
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
    if (!verify_v71_belief_world_conservation(root, hero, out_worlds, 0)) {
        return -1;
    }
    return n_surv;
}

}  // namespace hydra3::v71
