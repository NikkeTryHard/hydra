// Exact, Provably Unbiased Tier-0 + Tier-1 GPU AIVAT Scorer for Unmasked MJAI .json.gz Logs.
//
// Mathematical guarantees (Factorization A, unified exchangeable unseen pool U):
//   - Every control variate C_j satisfies E[C_j | G^-_{t,h}] == 0 identically:
//       * Tier 0A: Exact analytical hypergeometric Ura-Dora AIVAT (DP for single-winner,
//                  64-sample without-replacement MC for rare double/triple ron) via frozen
//                  V71GrpMarkovTable (grp_v71.bin) + exact Tenhou game-end rules.
//       * Tier 0B: Exact 20-channel pre-reveal Luck Ledger (tsumo, shanten improvement,
//                  riichi forced deal-in, drawn danger/chance, kan-dora flips) + exact
//                  kyoku-start seat-exchangeable deal contrast.
//       * Tier 1A: Frozen GPU PrivQCritic (privq14m) kyoku-start deal AIVAT (K=16 Philox
//                  uniform phantom deals, 4-seat zero-sum centered, Factorization A).
//       * Tier 1B: Frozen GPU PrivQCritic (privq14m) pre-draw-gated stratified tenpai/riichi
//                  draw AIVAT (exact critical stratum + K_B=2 Philox brick draws, 37-tile
//                  pool with red-5s, 4-seat zero-sum centered, Factorization A).
//   - Factorization A zero-leakage: PrivQCritic NEVER sees real deck or ura_dora_indicators;
//     cols 102/103 are strictly 0.0 and wall_bag/wall_red5/opp_wait_live are computed strictly
//     from the unified pre-reveal unseen pool U scaled by (wall_rem / N_unseen).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hydra3/v71/rl.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/round.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/yaku.hpp"

namespace {

using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8 = std::uint8_t;
using Sz = std::size_t;

constexpr std::array<double, 4> kW7d = {90.0, 45.0, 0.0, -135.0};
constexpr std::array<double, 4> kW9d = {90.0, 45.0, 0.0, -165.0};
constexpr std::array<double, 4> kWMr = {1.0, 2.0, 3.0, 4.0};
constexpr std::array<double, 4> kWPl = {0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0};

constexpr double kMean7d = 0.0;
constexpr double kMean9d = -7.5;
constexpr double kMeanMr = 2.5;
constexpr double kMeanPl = 0.0;

inline void ck_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

inline U64 splitmix64(U64& state) noexcept {
    U64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

inline int parse_mjai_tile(std::string_view s) noexcept {
    if (s.empty() || s == "?") {
        return -1;
    }
    if (s == "5mr")
        return 34;
    if (s == "5pr")
        return 35;
    if (s == "5sr")
        return 36;
    if (s.size() == 1U) {
        switch (s[0]) {
            case 'E':
                return 27;
            case 'S':
                return 28;
            case 'W':
                return 29;
            case 'N':
                return 30;
            case 'P':
                return 31;
            case 'F':
                return 32;
            case 'C':
                return 33;
            default:
                return -1;
        }
    }
    if (s.size() == 2U && s[0] >= '1' && s[0] <= '9') {
        const int r = s[0] - '1';
        if (s[1] == 'm')
            return r;
        if (s[1] == 'p')
            return 9 + r;
        if (s[1] == 's')
            return 18 + r;
    }
    return -1;
}

inline int tile_to_face(int t37) noexcept {
    return mahcu::to_tile_type(t37);
}

inline int dora_next_face(int f34) noexcept {
    if (f34 < 0 || f34 >= 34)
        return 0;
    if (f34 < 27) {
        const int suit = f34 / 9;
        const int rank = f34 % 9;
        return suit * 9 + ((rank + 1) % 9);
    }
    if (f34 < 31) {
        return 27 + ((f34 - 27 + 1) % 4);
    }
    return 31 + ((f34 - 31 + 1) % 3);
}

inline int ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

// Fast minimal JSON field extractors for well-formed libriichi MJAI NDJSON lines.
inline bool json_find_key(std::string_view line, std::string_view key, Sz& val_pos) noexcept {
    std::string pat;
    pat.reserve(key.size() + 3U);
    pat.push_back('"');
    pat.append(key);
    pat.append("\":");
    // Ensure we don't match inside nested "meta":{...}
    const Sz meta_pos = line.find("\"meta\":");
    const Sz limit = (meta_pos == std::string_view::npos) ? line.size() : meta_pos;
    const Sz p = line.substr(0, limit).find(pat);
    if (p == std::string_view::npos) {
        return false;
    }
    val_pos = p + pat.size();
    while (val_pos < limit && (line[val_pos] == ' ' || line[val_pos] == '\t')) {
        ++val_pos;
    }
    return val_pos < limit;
}

inline std::string_view json_get_str(std::string_view line, std::string_view key) noexcept {
    Sz p = 0;
    if (!json_find_key(line, key, p) || line[p] != '"') {
        return {};
    }
    ++p;
    const Sz end = line.find('"', p);
    if (end == std::string_view::npos) {
        return {};
    }
    return line.substr(p, end - p);
}

inline int json_get_int(std::string_view line, std::string_view key, int def = -1) noexcept {
    Sz p = 0;
    if (!json_find_key(line, key, p)) {
        return def;
    }
    bool neg = false;
    if (line[p] == '-') {
        neg = true;
        ++p;
    }
    if (p >= line.size() || line[p] < '0' || line[p] > '9') {
        return def;
    }
    int v = 0;
    while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
        v = v * 10 + (line[p] - '0');
        ++p;
    }
    return neg ? -v : v;
}

inline bool json_get_bool(std::string_view line, std::string_view key, bool def = false) noexcept {
    Sz p = 0;
    if (!json_find_key(line, key, p)) {
        return def;
    }
    if (line.substr(p, 4) == "true")
        return true;
    if (line.substr(p, 5) == "false")
        return false;
    return def;
}

inline std::vector<int> json_get_int_array(std::string_view line, std::string_view key) {
    std::vector<int> out;
    Sz p = 0;
    if (!json_find_key(line, key, p) || line[p] != '[') {
        return out;
    }
    ++p;
    while (p < line.size() && line[p] != ']') {
        while (p < line.size() && (line[p] == ' ' || line[p] == ','))
            ++p;
        if (p >= line.size() || line[p] == ']')
            break;
        bool neg = false;
        if (line[p] == '-') {
            neg = true;
            ++p;
        }
        int v = 0;
        while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
            v = v * 10 + (line[p] - '0');
            ++p;
        }
        out.push_back(neg ? -v : v);
    }
    return out;
}

inline std::vector<int> json_get_tile_array(std::string_view line, std::string_view key) {
    std::vector<int> out;
    Sz p = 0;
    if (!json_find_key(line, key, p) || line[p] != '[') {
        return out;
    }
    ++p;
    while (p < line.size() && line[p] != ']') {
        if (line[p] == '"') {
            ++p;
            const Sz e = line.find('"', p);
            if (e == std::string_view::npos)
                break;
            out.push_back(parse_mjai_tile(line.substr(p, e - p)));
            p = e + 1;
        } else {
            ++p;
        }
    }
    return out;
}

inline std::array<std::vector<int>, 4> json_get_tehais(std::string_view line) {
    std::array<std::vector<int>, 4> out;
    Sz p = 0;
    if (!json_find_key(line, "tehais", p) || line[p] != '[') {
        return out;
    }
    ++p;
    for (int s = 0; s < 4; ++s) {
        while (p < line.size() && line[p] != '[')
            ++p;
        if (p >= line.size())
            break;
        ++p;
        while (p < line.size() && line[p] != ']') {
            if (line[p] == '"') {
                ++p;
                const Sz e = line.find('"', p);
                if (e == std::string_view::npos)
                    break;
                out[s].push_back(parse_mjai_tile(line.substr(p, e - p)));
                p = e + 1;
            } else {
                ++p;
            }
        }
        if (p < line.size() && line[p] == ']')
            ++p;
    }
    return out;
}

// Exact Tenhou final rankings (initial East-1 seat 0..3 tie-break).
inline std::array<int, 4> compute_ranks_from_scores(const std::array<int, 4>& scores) noexcept {
    std::array<int, 4> ord = {0, 1, 2, 3};
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return scores[a] > scores[b];
    });
    std::array<int, 4> rk{};
    for (int r = 0; r < 4; ++r) {
        rk[ord[r]] = r;
    }
    return rk;
}

// Exact Tenhou 4-player Hanchan game-end check (South 4 / West sudden death / tobi).
inline bool check_tenhou_hanchan_end(
    int grand_kyoku,  // 0..3=E1..E4, 4..7=S1..S4, 8..11=W1..W4
    int oya,
    bool dealer_continues,
    const std::array<int, 4>& scores_after
) noexcept {
    for (int p = 0; p < 4; ++p) {
        if (scores_after[p] < 0) {
            return true;  // tobi
        }
    }
    const auto rk = compute_ranks_from_scores(scores_after);
    int best_score = scores_after[0];
    for (int p = 1; p < 4; ++p) {
        best_score = std::max(best_score, scores_after[p]);
    }
    const bool final_round = (grand_kyoku >= 7);
    const bool last_extra = (grand_kyoku >= 11);
    const bool deal_passes = (!dealer_continues) || (rk[oya] == 0);
    if (last_extra && !dealer_continues) {
        return true;
    }
    if (final_round && deal_passes && best_score >= 30000) {
        return true;
    }
    if (grand_kyoku >= 11 && rk[oya] == 0 && best_score >= 30000) {
        return true;
    }
    return false;
}

// Exact 4-metric expected utility vector {pt_7d, pt_9d, mean_rank, arena_pl_raw} from rank probs.
struct Util4 {
    double u7d = 0.0;
    double u9d = 0.0;
    double umr = 0.0;
    double upl = 0.0;

    Util4& operator+=(const Util4& o) noexcept {
        u7d += o.u7d;
        u9d += o.u9d;
        umr += o.umr;
        upl += o.upl;
        return *this;
    }

    Util4& operator-=(const Util4& o) noexcept {
        u7d -= o.u7d;
        u9d -= o.u9d;
        umr -= o.umr;
        upl -= o.upl;
        return *this;
    }

    Util4 operator-(const Util4& o) const noexcept {
        return {u7d - o.u7d, u9d - o.u9d, umr - o.umr, upl - o.upl};
    }

    Util4 operator*(double s) const noexcept {
        return {u7d * s, u9d * s, umr * s, upl * s};
    }
};

inline Util4 eval_terminal_util(const std::array<int, 4>& scores, int hero) noexcept {
    const auto rk = compute_ranks_from_scores(scores);
    const int r = rk[hero];
    return {kW7d[r], kW9d[r], kWMr[r], kWPl[r]};
}

inline Util4 eval_grp_util(
    const hydra3::v71::V71GrpMarkovTable& grp,
    int next_grand_kyoku,
    int next_honba,
    int next_kyotaku,
    const std::array<int, 4>& next_scores,
    int hero
) {
    hydra3::v71::V71KyokuState ks{};
    ks.grand_kyoku = std::clamp(next_grand_kyoku, 0, 11);
    ks.honba = std::max(0, next_honba);
    ks.kyotaku = std::max(0, next_kyotaku);
    ks.scores = next_scores;
    ks.init_wind = {0U, 1U, 2U, 3U};
    const auto marg = grp.predict_marginals(ks);
    const auto& p4 = marg[static_cast<Sz>(hero)];
    Util4 u{};
    for (int r = 0; r < 4; ++r) {
        const double pr = static_cast<double>(p4[static_cast<Sz>(r)]);
        u.u7d += pr * kW7d[r];
        u.u9d += pr * kW9d[r];
        u.umr += pr * kWMr[r];
        u.upl += pr * kWPl[r];
    }
    return u;
}

inline Util4 eval_post_kyoku_util(
    const hydra3::v71::V71GrpMarkovTable& grp,
    int cur_grand_kyoku,
    int cur_oya,
    int cur_honba,
    bool dealer_continues,
    int next_kyotaku,
    const std::array<int, 4>& scores_after,
    int hero
) {
    if (check_tenhou_hanchan_end(cur_grand_kyoku, cur_oya, dealer_continues, scores_after)) {
        // Leftover kyotaku goes to top seat on game end (if any, usually 0 on hora).
        std::array<int, 4> fin = scores_after;
        if (next_kyotaku > 0) {
            const auto rk = compute_ranks_from_scores(fin);
            for (int p = 0; p < 4; ++p) {
                if (rk[p] == 0) {
                    fin[p] += 1000 * next_kyotaku;
                    break;
                }
            }
        }
        return eval_terminal_util(fin, hero);
    }
    const int next_gk = dealer_continues ? cur_grand_kyoku : (cur_grand_kyoku + 1);
    const int next_hb = dealer_continues ? (cur_honba + 1) : 0;
    return eval_grp_util(grp, next_gk, next_hb, next_kyotaku, scores_after, hero);
}

// Exact hypergeometric probability distribution of ura-dora hits across D drawn indicators
// without replacement from unseen34[0..33] (matches v72_search_r34.cu::v72_exact_uradora_hit_dist).
inline void exact_uradora_hit_dist(
    const int unseen34[34],
    const int winner_full34[34],
    int num_ura_slots,
    double out_probs[21]
) noexcept {
    for (int i = 0; i < 21; ++i)
        out_probs[i] = 0.0;
    if (num_ura_slots <= 0) {
        out_probs[0] = 1.0;
        return;
    }
    int tot = 0;
    int bucket[5] = {};  // bucket[w] = # unseen indicator tiles giving w hits (w in 0..4)
    for (int ind = 0; ind < 34; ++ind) {
        const int u = unseen34[ind];
        if (u <= 0)
            continue;
        tot += u;
        const int df = dora_next_face(ind);
        const int w = std::clamp(winner_full34[df], 0, 4);
        bucket[w] += u;
    }
    const int D = std::min(num_ura_slots, tot);
    if (D <= 0) {
        out_probs[0] = 1.0;
        return;
    }
    // Exact DP over draws 1..D tracking multiset counts drawn from buckets 1..4:
    // Actually simpler & exact: multinomial hypergeometric DP over bucket index w=0..4!
    // dp[d][k] = sum of C(b_0, c_0)*...*C(b_w, c_w) with sum c_i = d and sum i*c_i = k.
    auto binom = [](int n, int r) -> double {
        if (r < 0 || r > n)
            return 0.0;
        double v = 1.0;
        for (int i = 1; i <= r; ++i) {
            v = v * static_cast<double>(n - r + i) / static_cast<double>(i);
        }
        return v;
    };
    double dp[6][21] = {};
    dp[0][0] = 1.0;
    for (int w = 0; w <= 4; ++w) {
        double nxt[6][21] = {};
        const int bw = bucket[w];
        for (int d = 0; d <= D; ++d) {
            for (int k = 0; k < 21; ++k) {
                if (dp[d][k] == 0.0)
                    continue;
                const int max_c = std::min(bw, D - d);
                for (int c = 0; c <= max_c; ++c) {
                    const int nk = std::min(20, k + c * w);
                    nxt[d + c][nk] += dp[d][k] * binom(bw, c);
                }
            }
        }
        std::memcpy(dp, nxt, sizeof(dp));
    }
    const double denom = binom(tot, D);
    if (denom <= 0.0) {
        out_probs[0] = 1.0;
        return;
    }
    for (int k = 0; k < 21; ++k) {
        out_probs[k] = dp[D][k] / denom;
    }
}

// Compute exact score array after a single win (tsumo or ron).
inline std::array<int, 4> apply_single_win_scores(
    const std::array<int, 4>& base_scores,
    int winner,
    int target,  // == winner for tsumo, != winner for ron
    int oya,
    int honba,
    int kyotaku,
    int basic_pts
) noexcept {
    std::array<int, 4> sc = base_scores;
    if (winner == target) {
        int tot = 0;
        if (winner == oya) {
            const int each = ceil100(basic_pts * 2) + 100 * honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner)
                    continue;
                sc[p] -= each;
                tot += each;
            }
        } else {
            const int dpay = ceil100(basic_pts * 2) + 100 * honba;
            const int npay = ceil100(basic_pts) + 100 * honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner)
                    continue;
                const int pay = (p == oya) ? dpay : npay;
                sc[p] -= pay;
                tot += pay;
            }
        }
        sc[winner] += tot + 1000 * kyotaku;
    } else {
        const int mult = (winner == oya) ? 6 : 4;
        const int pay = ceil100(basic_pts * mult) + 300 * honba;
        sc[target] -= pay;
        sc[winner] += pay + 1000 * kyotaku;
    }
    return sc;
}

// Full-hand 34-tile count (concealed hand + all melds) for dora/ura counting.
inline void get_full_hand34(const mahcu::State& st, int p, int out34[34]) noexcept {
    for (int f = 0; f < 34; ++f) {
        out34[f] = static_cast<int>(st.players.hand[p][f]);
    }
    const int mc = static_cast<int>(st.players.meld_counts[p]);
    for (int m = 0; m < mc && m < mahcu::kMaxMelds; ++m) {
        const U16 mw = st.players.melds[p][m];
        if (mahcu::meld_is_empty(mw))
            continue;
        const int target = mahcu::meld_target_type(mw);
        if (mahcu::meld_is_chi(mw)) {
            const int low = std::clamp(target - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
            for (int k = 0; k < 3; ++k) {
                if (low + k < 34)
                    ++out34[low + k];
            }
        } else if (target >= 0 && target < 34) {
            out34[target] += mahcu::meld_is_kan(mw) ? 4 : 3;
        }
    }
}

// Factorization-A privileged [39, 128] token encoder:
// NEVER reads st.round.deck or st.round.ura_dora_indicators (both must be -1).
// Populates wall_bag / wall_red5 / opp_wait_live strictly from unified pre-reveal unseen37
// scaled by (wall_rem / N_unseen) and forces col 119 & rows 35..37 col 118 == 0.0F!
inline void encode_priv_tokens_factorA(
    const mahcu::Tables& tables,
    const mahcu::State& st_in,
    const int unseen37[37],
    int n_unseen,
    int wall_rem,
    U16* out_priv_bf16
) noexcept {
    mahcu::State st = st_in;
    // Hard enforce zero deck / zero ura indicators!
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i)
        st.round.deck[i] = -1;
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d)
        st.round.ura_dora_indicators[d] = -1;
    st.round.last_deck_ix = 14;
    st.round.next_deck_ix = static_cast<mahcu::i32>(14 + std::max(0, wall_rem) - 1);

    mahcu::RuleConfig rules{};
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;
    meta.privq_factorization_a = true;
    mahcu::encode_priv_tokens_v72(tables, st, rules, meta, out_priv_bf16);

    // Overwrite wall-derived cols strictly from unified unseen37 * (wall_rem / n_unseen)
    const float scale = (n_unseen > 0)
        ? (static_cast<float>(std::max(0, wall_rem)) / static_cast<float>(n_unseen))
        : 0.0F;
    int u34[34] = {};
    for (int f = 0; f < 34; ++f)
        u34[f] = unseen37[f];
    u34[4] += unseen37[34];
    u34[13] += unseen37[35];
    u34[22] += unseen37[36];
    const int u_red5 = unseen37[34] + unseen37[35] + unseen37[36];

    auto put = [&](int row, int col, float v) {
        out_priv_bf16[row * mahcu::kPrivTokenWidthV72 + col] =
            mahcu::token_wire_detail::float_to_bfloat16_bits(v);
    };

    for (int f = 0; f < 34; ++f) {
        put(f, 115, static_cast<float>(u34[f]) * scale * 0.25F);
        put(f, 119, 0.0F);  // strictly zero ura_mult
    }
    put(38, 112, std::clamp(static_cast<float>(u_red5) * scale / 3.0F, 0.0F, 1.0F));

    mahcu::BeliefTargetsV71 bel{};
    mahcu::extract_belief_targets_v71(st, bel, &tables);
    const int actor = static_cast<int>(st.current_player);
    float sum_opp_wait_exp = 0.0F;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        float opp_wait_exp = 0.0F;
        for (int f = 0; f < 34; ++f) {
            if (((bel.b2b_waits[o] >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                opp_wait_exp += static_cast<float>(u34[f]) * scale;
            }
        }
        sum_opp_wait_exp += opp_wait_exp;
        const float wait_norm = std::clamp(opp_wait_exp / 32.0F, 0.0F, 1.0F);
        put(35 + o, 113, wait_norm);
        put(35 + o, 118, 0.0F);  // strictly zero ura_cnt
        put(35 + o, 124, !mahcu::is_furiten(st.players, op) ? wait_norm : 0.0F);
    }
    put(38, 121, std::clamp(sum_opp_wait_exp / 32.0F, 0.0F, 1.0F));
}

struct StyleCounts {
    long long rounds = 0;
    long long wins = 0;
    long long deal_ins = 0;
    long long riichi = 0;
    long long calls = 0;
    long long dama_wins = 0;
    long long open_wins = 0;
    long long exhaustive_draws = 0;
    long long tenpai_at_draw = 0;
    long long kyuushu_avail = 0;
    long long kyuushu_taken = 0;
    long long mangan_plus = 0;
    long long post_riichi_wins = 0;
    long long post_riichi_dealins = 0;
    long long post_riichi_score_delta = 0;
    long long post_call_wins = 0;
    long long post_call_dealins = 0;
    long long win_pts_sum = 0;
    long long open_win_pts_sum = 0;
    long long dama_win_pts_sum = 0;
    long long dealin_pts_sum = 0;
    long long busted_games = 0;
    long long total_games = 0;

    void merge(const StyleCounts& o) noexcept {
        rounds += o.rounds;
        wins += o.wins;
        deal_ins += o.deal_ins;
        riichi += o.riichi;
        calls += o.calls;
        dama_wins += o.dama_wins;
        open_wins += o.open_wins;
        exhaustive_draws += o.exhaustive_draws;
        tenpai_at_draw += o.tenpai_at_draw;
        kyuushu_avail += o.kyuushu_avail;
        kyuushu_taken += o.kyuushu_taken;
        mangan_plus += o.mangan_plus;
        post_riichi_wins += o.post_riichi_wins;
        post_riichi_dealins += o.post_riichi_dealins;
        post_riichi_score_delta += o.post_riichi_score_delta;
        post_call_wins += o.post_call_wins;
        post_call_dealins += o.post_call_dealins;
        win_pts_sum += o.win_pts_sum;
        open_win_pts_sum += o.open_win_pts_sum;
        dama_win_pts_sum += o.dama_win_pts_sum;
        dealin_pts_sum += o.dealin_pts_sum;
        busted_games += o.busted_games;
        total_games += o.total_games;
    }
};

struct GameRecord {
    int seed = 0;
    int split = 0;  // 0=a, 1=b, 2=c, 3=d == challenger seat == hero seat
    int final_rank = 0;
    int final_score = 25000;
    int kyokus = 0;
    int ura_events = 0;
    int ura_exact_matches = 0;
    int privq_deal_events = 0;
    int privq_draw_events = 0;

    // Tier 0A: Exact Ura-Dora AIVAT (E[V] - V(obs))
    Util4 c_ura{};

    // Tier 0B: 20 Exact Analytical Luck Ledger + Seat-Exchangeable Deal Channels (E[f] - f(obs))
    double l_own_tsumo_7d = 0.0;
    double l_opp_tsumo_7d = 0.0;
    double l_own_tsumo_mr = 0.0;
    double l_opp_tsumo_mr = 0.0;
    double l_own_imp1 = 0.0;
    double l_own_imp2 = 0.0;
    double l_own_imp3 = 0.0;
    double l_opp_imp1 = 0.0;
    double l_opp_imp2 = 0.0;
    double l_own_forced_di_7d = 0.0;
    double l_opp_forced_to_self_7d = 0.0;
    double l_opp_forced_to_other_7d = 0.0;
    double l_own_drawn_danger = 0.0;
    double l_opp_drawn_chance = 0.0;
    double l_dora_self = 0.0;
    double l_dora_opp = 0.0;
    double l_deal_sh_diff = 0.0;
    double l_deal_dora_diff = 0.0;
    double l_deal_sh_grp = 0.0;
    double l_deal_dora_grp = 0.0;

    // Tier 1A: Frozen GPU PrivQCritic Kyoku-Start Deal AIVAT (4-seat zero-sum centered)
    Util4 c_privq_deal{};
    // Tier 1B: Frozen GPU PrivQCritic Stratified Tenpai/Riichi Draw AIVAT (4-seat zero-sum centered)
    Util4 c_privq_draw{};

    StyleCounts chal_style{};
    StyleCounts champ_style{};
};

// Queued neural evaluation task for chunked GPU PrivQCritic evaluation
struct PrivQJobItem {
    int game_idx = 0;  // index into current chunk
    int kind = 0;  // 0 = deal, 1 = draw
    int hero_rel = 0;  // (hero_seat - actor) & 3
    double weight = 0.0;  // +p_h for expected terms, -1.0 for observed realization!
    std::array<U16, mahcu::kPrivTokenFloatsV72> tok{};
    std::array<U32, mahcu::kMaxEventsV72> evs{};
    int ev_len = 0;
};

struct LogFileInfo {
    std::string path;
    int seed = 0;
    int split = 0;
};

inline std::vector<std::string> read_gz_lines(const std::string& path) {
    gzFile f = gzopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("gzopen failed: " + path);
    }
    std::vector<std::string> lines;
    lines.reserve(1400);
    std::string cur;
    char buf[16384];
    while (true) {
        const char* r = gzgets(f, buf, sizeof(buf));
        if (!r)
            break;
        cur.append(r);
        if (!cur.empty() && cur.back() == '\n') {
            cur.pop_back();
            if (!cur.empty() && cur.back() == '\r')
                cur.pop_back();
            if (!cur.empty())
                lines.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty())
        lines.push_back(std::move(cur));
    gzclose(f);
    return lines;
}

// Replays one complete MJAI log, computing exact Tier-0 AIVAT + Style Telemetry,
// and optionally queuing Tier-1 GPU PrivQCritic items into `jobs`.
void process_single_game(
    const LogFileInfo& info,
    int chunk_game_idx,
    const mahcu::Tables& tables,
    const hydra3::v71::V71GrpMarkovTable& grp,
    bool collect_privq,
    int k_deal,
    int k_brick,
    U64 rng_seed_base,
    GameRecord& rec,
    std::vector<PrivQJobItem>& jobs
) {
    rec = GameRecord{};
    rec.seed = info.seed;
    rec.split = info.split;
    const int hero = info.split;  // Challenger seat = {0,1,2,3} for splits {a,b,c,d}
    U64 rng = rng_seed_base ^ (static_cast<U64>(info.seed) * 0xD6E8FEB86659FD93ULL) ^
        (static_cast<U64>(info.split) * 0xA24BAED4963EE407ULL);

    const auto lines = read_gz_lines(info.path);
    mahcu::State st{};
    int unseen37[37] = {};
    int n_unseen = 0;
    int wall_rem = 70;
    int grand_kyoku = 0;
    int oya = 0;
    int honba = 0;
    int kyotaku = 0;
    std::array<int, 4> cur_scores = {25000, 25000, 25000, 25000};
    std::array<int, 4> start_scores = {25000, 25000, 25000, 25000};
    bool in_kyoku = false;
    bool pure_first_turn[4] = {true, true, true, true};
    bool any_call_this_kyoku = false;
    bool after_kan_draw = false;
    bool prev_was_kakan = false;
    int last_discard_tile = -1;
    bool pending_riichi[4] = {};
    bool called_in_kyoku[4] = {};
    bool riichi_in_kyoku[4] = {};
    bool discarded_face[4][34] = {};
    bool temp_furiten[4] = {};
    bool riichi_furiten[4] = {};
    int turn_count = 0;
    std::array<U32, mahcu::kMaxEventsV72> ev_buf{};
    int ev_len = 0;
    int n_dora_ind = 0;

    // Pending simultaneous hora events at kyoku end (for exact single & multi-ron Ura AIVAT)
    struct HoraEvent {
        int actor = -1;
        int target = -1;
        std::array<int, 4> deltas{};
        std::vector<int> ura_markers;
        int win_tile = -1;
        bool is_chankan = false;
        bool is_rinshan = false;
        bool is_haitei = false;
        bool is_houtei = false;
        bool is_tenhou = false;
        bool is_chiihou = false;
    };

    std::vector<HoraEvent> pending_horas;
    bool kyoku_had_ryukyoku = false;
    std::array<int, 4> ryukyoku_deltas{};

    auto push_ev = [&](int abs_seat, U32 kind, int t37, int meld_lo) {
        if (ev_len >= mahcu::kMaxEventsV72)
            return;
        const bool any_rii = st.players.riichi[0] || st.players.riichi[1] || st.players.riichi[2] ||
            st.players.riichi[3];
        const U32 tb = static_cast<U32>(std::clamp(turn_count / 12, 0, 7));
        // Store absolute seat in rel_seat temporarily; remap per-actor when encoding!
        ev_buf[static_cast<Sz>(ev_len++)] = std::bit_cast<U32>(mahcu::v72_detail::make_pub_event(
            static_cast<U32>(abs_seat & 3),
            kind,
            static_cast<U32>(std::clamp(t37, 0, 36)),
            any_rii ? 1U : 0U,
            tb,
            static_cast<U32>(std::clamp(meld_lo, 0, 33))
        ));
    };

    auto encode_ev_for_actor = [&](int actor, std::array<U32, mahcu::kMaxEventsV72>& out_ev) {
        out_ev.fill(0U);
        for (int i = 0; i < ev_len; ++i) {
            const U32 w = ev_buf[static_cast<Sz>(i)];
            const U32 abs_s = w & 3U;
            const U32 rel_s = static_cast<U32>((static_cast<int>(abs_s) - actor + 4) & 3);
            out_ev[static_cast<Sz>(i)] = (w & ~3U) | rel_s;
        }
    };

    auto add_hand = [&](int p, int t37) {
        if (t37 < 0 || t37 >= 37)
            return;
        st.players.hand_with_red[p][t37] =
            static_cast<mahcu::i8>(st.players.hand_with_red[p][t37] + 1);
        const int f = tile_to_face(t37);
        st.players.hand[p][f] = static_cast<mahcu::i8>(st.players.hand[p][f] + 1);
    };

    auto sub_hand = [&](int p, int t37) {
        if (t37 < 0 || t37 >= 37)
            return;
        if (st.players.hand_with_red[p][t37] > 0) {
            st.players.hand_with_red[p][t37] =
                static_cast<mahcu::i8>(st.players.hand_with_red[p][t37] - 1);
        }
        const int f = tile_to_face(t37);
        if (st.players.hand[p][f] > 0) {
            st.players.hand[p][f] = static_cast<mahcu::i8>(st.players.hand[p][f] - 1);
        }
    };

    auto get_omote_dora34 = [&](mahcu::i8 out_dora[34]) {
        for (int f = 0; f < 34; ++f)
            out_dora[f] = 0;
        for (int d = 0; d < n_dora_ind && d < mahcu::kMaxDoraIndicators; ++d) {
            const int ind = static_cast<int>(st.round.dora_indicators[d]);
            if (ind >= 0 && ind < 37) {
                ++out_dora[dora_next_face(tile_to_face(ind))];
            }
        }
    };

    auto update_can_win_all = [&]() {
        for (int p = 0; p < 4; ++p) {
            mahcu::hand_can_win_all(tables, st.players.hand_with_red[p], st.players.can_win[p]);
            bool df = false;
            for (int f = 0; f < 34; ++f) {
                if (st.players.can_win[p][f] && discarded_face[p][f]) {
                    df = true;
                    break;
                }
            }
            st.players.furiten_by_discard[p] = df;
            st.players.furiten_by_pass[p] = temp_furiten[p] || riichi_furiten[p];
        }
    };

    // GRP leverage scalar at current kyoku state: how much an 8000-pt hero tsumo shifts pt_7d (normalized ~1.0)
    auto compute_grp_leverage = [&]() -> double {
        const Util4 base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);
        auto sc_hi = cur_scores;
        sc_hi[hero] += 8000;
        for (int p = 0; p < 4; ++p) {
            if (p != hero)
                sc_hi[p] -= (p == oya ? 4000 : 2000);
        }
        const Util4 hi_u =
            eval_post_kyoku_util(grp, grand_kyoku, oya, honba, (hero == oya), 0, sc_hi, hero);
        return std::clamp((hi_u.u7d - base_u.u7d) / 25.0, 0.25, 6.0);
    };
    double kyoku_grp_lev = 1.0;
    Util4 kyoku_base_u{};

    // Evaluate a single player's non-ura yaku & base score on winning tile t37
    auto eval_hand_no_ura = [&](int p,
                                int win_tile37,
                                bool is_tsumo,
                                bool is_riichi,
                                bool is_dbl_riichi,
                                bool is_ippatsu,
                                bool is_rinshan,
                                bool is_chankan,
                                bool is_haitei,
                                bool is_houtei,
                                bool is_tenhou,
                                bool is_chiihou,
                                int& out_han,
                                int& out_fu,
                                bool& out_ym) -> bool {
        mahcu::i8 h37[37];
        for (int i = 0; i < 37; ++i)
            h37[i] = st.players.hand_with_red[p][i];
        // yaku_evaluate expects the 13-tile (3k+1) hand WITHOUT win_tile37!
        int tot = 0;
        for (int i = 0; i < 37; ++i)
            tot += h37[i];
        const int need_pre = 13 - 3 * static_cast<int>(st.players.meld_counts[p]);
        if (tot > need_pre && win_tile37 >= 0 && win_tile37 < 37 && h37[win_tile37] > 0) {
            --h37[win_tile37];
        }
        mahcu::i8 omote[34];
        get_omote_dora34(omote);
        const mahcu::YakuValue yv = mahcu::yaku_evaluate(
            tables,
            h37,
            st.players.melds[p],
            st.players.meld_counts[p],
            win_tile37,
            is_riichi,
            !is_tsumo,  // is_ron!
            grand_kyoku / 4,
            (p - oya + 4) & 3,
            omote,
            true,  // use_red_fives!
            nullptr,
            false  // Tenhou single yakuman
        );
        const bool hand_ym = yv.has_yaku && (yv.fu == 0);
        const bool pure_ym = is_tenhou || is_chiihou;
        if (hand_ym || pure_ym) {
            out_ym = true;
            out_han = (hand_ym ? static_cast<int>(yv.fan) : 0) + (pure_ym ? 1 : 0);
            out_fu = 0;
            return true;
        }
        int sit = 0;
        if (is_dbl_riichi)
            sit += 1;  // yaku_evaluate already counts 1 for is_riichi
        if (is_ippatsu)
            sit += 1;
        if (is_rinshan)
            sit += 1;
        if (is_chankan)
            sit += 1;
        if (is_haitei)
            sit += 1;
        if (is_houtei)
            sit += 1;
        if (!yv.has_yaku && sit == 0) {
            out_ym = false;
            out_han = 0;
            out_fu = 0;
            return false;
        }
        out_ym = false;
        out_han = static_cast<int>(yv.fan) + sit;
        out_fu = std::max(20, static_cast<int>(yv.fu));
        return true;
    };

    // Finalize pending kyoku (flush Ura AIVAT + Style Telemetry)
    auto flush_kyoku = [&]() {
        if (!in_kyoku)
            return;
        // 1. Style Telemetry for hero (challenger) and 3 champions
        auto add_style = [&](int p) -> StyleCounts& {
            return (p == hero) ? rec.chal_style : rec.champ_style;
        };
        for (int p = 0; p < 4; ++p) {
            auto& sc = add_style(p);
            ++sc.rounds;
            if (riichi_in_kyoku[p])
                ++sc.riichi;
            if (called_in_kyoku[p])
                ++sc.calls;
        }
        if (kyoku_had_ryukyoku) {
            update_can_win_all();
            // Detect exhaustive draw (wall_rem == 0) vs abortive draw
            if (wall_rem <= 0) {
                for (int p = 0; p < 4; ++p) {
                    auto& sc = add_style(p);
                    ++sc.exhaustive_draws;
                    bool tp = false;
                    for (int f = 0; f < 34; ++f) {
                        if (st.players.can_win[p][f]) {
                            tp = true;
                            break;
                        }
                    }
                    if (tp)
                        ++sc.tenpai_at_draw;
                }
            }
            for (int p = 0; p < 4; ++p) {
                if (riichi_in_kyoku[p]) {
                    add_style(p).post_riichi_score_delta += ryukyoku_deltas[p] - 1000;
                }
            }
        }
        if (!pending_horas.empty()) {
            // Identify the head-bump (atamahane) winner who receives kyotaku riichi sticks.
            // For tsumo or single ron that is the sole winner; for double/triple ron it is the
            // winner closest clockwise from target (discarder), matching eval_multi below.
            int kyotaku_winner = pending_horas[0].actor;
            if (pending_horas.size() > 1U) {
                const int tgt = pending_horas[0].target;
                int best_off = 4;
                for (const auto& h : pending_horas) {
                    const int off = (h.actor - tgt + 4) & 3;
                    if (off >= 1 && off < best_off) {
                        best_off = off;
                        kyotaku_winner = h.actor;
                    }
                }
            }
            // Style stats per hora
            for (const auto& h : pending_horas) {
                const int w = h.actor;
                const int t = h.target;
                auto& sw = add_style(w);
                ++sw.wins;
                const int ky_sub = (w == kyotaku_winner) ? (1000 * kyotaku) : 0;
                const int raw_gain = h.deltas[w] - ky_sub;
                const int win_pts = std::max(0, raw_gain);
                sw.win_pts_sum += win_pts;
                if (win_pts >= (w == oya ? 12000 : 8000))
                    ++sw.mangan_plus;
                if (called_in_kyoku[w]) {
                    ++sw.open_wins;
                    ++sw.post_call_wins;
                    sw.open_win_pts_sum += win_pts;
                } else if (!riichi_in_kyoku[w]) {
                    ++sw.dama_wins;
                    sw.dama_win_pts_sum += win_pts;
                }
                if (riichi_in_kyoku[w]) {
                    ++sw.post_riichi_wins;
                }
                if (w != t && t >= 0 && t < 4) {
                    auto& stg = add_style(t);
                    ++stg.deal_ins;
                    stg.dealin_pts_sum += std::max(0, -h.deltas[t]);
                    if (called_in_kyoku[t])
                        ++stg.post_call_dealins;
                    if (riichi_in_kyoku[t])
                        ++stg.post_riichi_dealins;
                }
            }
            // Net score delta for riichi seats across all simultaneous horas
            std::array<int, 4> tot_d = {0, 0, 0, 0};
            for (const auto& h : pending_horas) {
                for (int p = 0; p < 4; ++p)
                    tot_d[p] += h.deltas[p];
            }
            for (int p = 0; p < 4; ++p) {
                if (riichi_in_kyoku[p]) {
                    add_style(p).post_riichi_score_delta += tot_d[p] - 1000;
                }
            }

            // 2. Exact Analytical Tier-0A Ura-Dora AIVAT!
            // Pre-ura-flip gate: at least one winner is in riichi and non-yakuman with han_no_ura < 13.
            bool any_riichi_non_ym = false;
            const int D = std::clamp(n_dora_ind, 1, mahcu::kMaxDoraIndicators);
            struct WinInfo {
                int w = 0;
                int t = 0;
                bool in_riichi = false;
                bool is_ym = false;
                int han0 = 0;
                int fu0 = 0;
                int full34[34] = {};
            };
            std::vector<WinInfo> winfos;
            winfos.reserve(pending_horas.size());
            for (const auto& h : pending_horas) {
                WinInfo wi{};
                wi.w = h.actor;
                wi.t = h.target;
                wi.in_riichi = st.players.riichi[h.actor];
                const bool is_ts = (h.actor == h.target);
                const bool ok = eval_hand_no_ura(
                    h.actor,
                    h.win_tile,
                    is_ts,
                    wi.in_riichi,
                    st.players.double_riichi[h.actor],
                    st.players.ippatsu[h.actor],
                    h.is_rinshan,
                    h.is_chankan,
                    h.is_haitei,
                    h.is_houtei,
                    h.is_tenhou,
                    h.is_chiihou,
                    wi.han0,
                    wi.fu0,
                    wi.is_ym
                );
                if (!ok) {
                    wi.han0 = std::max(1, wi.han0);
                    wi.fu0 = 30;
                }
                get_full_hand34(st, h.actor, wi.full34);
                // Add ron winning tile to full34 for ura counting!
                if (!is_ts && h.win_tile >= 0 && h.win_tile < 37) {
                    ++wi.full34[tile_to_face(h.win_tile)];
                }
                if (wi.in_riichi && !wi.is_ym && wi.han0 < 13) {
                    any_riichi_non_ym = true;
                }
                winfos.push_back(wi);
            }

            if (any_riichi_non_ym && !pending_horas[0].ura_markers.empty() && n_unseen >= D) {
                int unseen34[34] = {};
                for (int f = 0; f < 34; ++f)
                    unseen34[f] = unseen37[f];
                unseen34[4] += unseen37[34];
                unseen34[13] += unseen37[35];
                unseen34[22] += unseen37[36];

                const auto& obs_uras = pending_horas[0].ura_markers;
                bool dealer_cont = false;
                for (const auto& wi : winfos) {
                    if (wi.w == oya)
                        dealer_cont = true;
                }

                if (winfos.size() == 1U) {
                    const auto& wi = winfos[0];
                    int obs_k = 0;
                    for (int u : obs_uras) {
                        if (u >= 0 && u < 37) {
                            obs_k += wi.full34[dora_next_face(tile_to_face(u))];
                        }
                    }
                    obs_k = std::min(20, obs_k);

                    // Cross-check our pre-ura score calculation against actual log deltas!
                    const int obs_bp = mahcu::yaku_score(wi.han0 + obs_k, wi.fu0, false);
                    const auto pred_sc = apply_single_win_scores(
                        cur_scores,
                        wi.w,
                        wi.t,
                        oya,
                        honba,
                        kyotaku,
                        obs_bp
                    );
                    ++rec.ura_events;
                    if (pred_sc[wi.w] - cur_scores[wi.w] == pending_horas[0].deltas[wi.w]) {
                        ++rec.ura_exact_matches;
                    }

                    double probs[21] = {};
                    exact_uradora_hit_dist(
                        unseen34,
                        wi.full34,
                        static_cast<int>(obs_uras.size()),
                        probs
                    );
                    Util4 exp_u{};
                    Util4 obs_u{};
                    for (int k = 0; k < 21; ++k) {
                        if (probs[k] <= 0.0 && k != obs_k)
                            continue;
                        const int bp = mahcu::yaku_score(wi.han0 + k, wi.fu0, false);
                        const auto sc_k = apply_single_win_scores(
                            cur_scores,
                            wi.w,
                            wi.t,
                            oya,
                            honba,
                            kyotaku,
                            bp
                        );
                        const Util4 uk = eval_post_kyoku_util(
                            grp,
                            grand_kyoku,
                            oya,
                            honba,
                            dealer_cont,
                            0,
                            sc_k,
                            hero
                        );
                        if (probs[k] > 0.0) {
                            exp_u += uk * probs[k];
                        }
                        if (k == obs_k) {
                            obs_u = uk;
                        }
                    }
                    rec.c_ura += (exp_u - obs_u);
                } else {
                    // Rare double/triple ron: exact 64-sample without-replacement MC over unseen34!
                    auto eval_multi = [&](const std::vector<int>& uras) -> Util4 {
                        std::array<int, 4> sc = cur_scores;
                        // Head-bump order from target (discarder)
                        const int tgt = winfos[0].t;
                        bool gave_sticks = false;
                        for (int off = 1; off <= 3; ++off) {
                            const int seat = (tgt + off) & 3;
                            for (const auto& wi : winfos) {
                                if (wi.w != seat)
                                    continue;
                                int k = 0;
                                if (wi.in_riichi && !wi.is_ym) {
                                    for (int u : uras) {
                                        if (u >= 0 && u < 37) {
                                            k += wi.full34[dora_next_face(tile_to_face(u))];
                                        }
                                    }
                                }
                                const int bp = wi.is_ym
                                    ? mahcu::yaku_score(wi.han0, 0, false)
                                    : mahcu::yaku_score(wi.han0 + k, wi.fu0, false);
                                const int mult = (wi.w == oya) ? 6 : 4;
                                const int hb_pay = gave_sticks ? 0 : (300 * honba);
                                const int ky_pay = gave_sticks ? 0 : (1000 * kyotaku);
                                const int pay = ceil100(bp * mult) + hb_pay;
                                sc[tgt] -= pay;
                                sc[wi.w] += pay + ky_pay;
                                gave_sticks = true;
                            }
                        }
                        return eval_post_kyoku_util(
                            grp,
                            grand_kyoku,
                            oya,
                            honba,
                            dealer_cont,
                            0,
                            sc,
                            hero
                        );
                    };

                    const Util4 obs_u = eval_multi(obs_uras);
                    std::vector<int> pool;
                    pool.reserve(static_cast<Sz>(n_unseen));
                    for (int f = 0; f < 34; ++f) {
                        for (int c = 0; c < unseen34[f]; ++c)
                            pool.push_back(f);
                    }
                    constexpr int kMcUra = 64;
                    Util4 exp_u{};
                    const int du = static_cast<int>(obs_uras.size());
                    std::vector<int> draw_u(static_cast<Sz>(du));
                    for (int m = 0; m < kMcUra; ++m) {
                        // Partial Fisher-Yates of size du
                        for (int i = 0; i < du; ++i) {
                            const Sz j = static_cast<Sz>(i) +
                                (splitmix64(rng) % (pool.size() - static_cast<Sz>(i)));
                            std::swap(pool[static_cast<Sz>(i)], pool[j]);
                            draw_u[static_cast<Sz>(i)] = pool[static_cast<Sz>(i)];
                        }
                        exp_u += eval_multi(draw_u) * (1.0 / static_cast<double>(kMcUra));
                    }
                    ++rec.ura_events;
                    rec.c_ura += (exp_u - obs_u);
                }
            }
        }
        in_kyoku = false;
    };

    for (const auto& ln : lines) {
        const auto typ = json_get_str(ln, "type");
        if (typ == "start_kyoku") {
            flush_kyoku();
            mahcu::reset_state(st);
            const auto bak = json_get_str(ln, "bakaze");
            const int wind_idx = (bak == "S") ? 1 : (bak == "W" ? 2 : 0);
            const int kyoku_1 = json_get_int(ln, "kyoku", 1);
            grand_kyoku = wind_idx * 4 + (kyoku_1 - 1);
            honba = json_get_int(ln, "honba", 0);
            kyotaku = json_get_int(ln, "kyotaku", 0);
            oya = json_get_int(ln, "oya", 0);
            const auto sc_vec = json_get_int_array(ln, "scores");
            if (sc_vec.size() == 4U) {
                for (int p = 0; p < 4; ++p) {
                    cur_scores[p] = sc_vec[static_cast<Sz>(p)];
                    start_scores[p] = sc_vec[static_cast<Sz>(p)];
                    st.round.score[p] = cur_scores[p] / 100;
                }
            }
            st.round.round = static_cast<mahcu::i8>(grand_kyoku);
            st.round.honba = honba;
            st.round.kyotaku = static_cast<mahcu::i8>(kyotaku);
            st.round.dealer = static_cast<mahcu::i8>(oya);
            for (int p = 0; p < 4; ++p) {
                st.round.init_wind[p] = static_cast<mahcu::i8>(p);
                st.round.seat_wind[p] = static_cast<mahcu::i8>((p - oya + 4) & 3);
                st.players.is_hand_concealed[p] = true;
                pure_first_turn[p] = true;
                pending_riichi[p] = false;
                called_in_kyoku[p] = false;
                riichi_in_kyoku[p] = false;
                temp_furiten[p] = false;
                riichi_furiten[p] = false;
                for (int f = 0; f < 34; ++f)
                    discarded_face[p][f] = false;
            }
            any_call_this_kyoku = false;
            after_kan_draw = false;
            prev_was_kakan = false;
            last_discard_tile = -1;
            turn_count = 0;
            ev_len = 0;
            pending_horas.clear();
            kyoku_had_ryukyoku = false;
            ryukyoku_deltas = {0, 0, 0, 0};

            // Initialize exact 136-tile unseen pool
            for (int f = 0; f < 34; ++f)
                unseen37[f] = 4;
            unseen37[4] = 3;
            unseen37[13] = 3;
            unseen37[22] = 3;
            unseen37[34] = 1;
            unseen37[35] = 1;
            unseen37[36] = 1;
            n_unseen = 136;
            wall_rem = 70;

            const int dora0 = parse_mjai_tile(json_get_str(ln, "dora_marker"));
            n_dora_ind = 0;
            if (dora0 >= 0 && dora0 < 37) {
                st.round.dora_indicators[0] = static_cast<mahcu::i8>(dora0);
                n_dora_ind = 1;
                if (unseen37[dora0] > 0) {
                    --unseen37[dora0];
                    --n_unseen;
                }
                push_ev(0, mahcu::kPubEvDoraReveal, dora0, 0);
            }
            st.round.n_kan_doras = 0;

            const auto tehais = json_get_tehais(ln);
            for (int p = 0; p < 4; ++p) {
                for (int t : tehais[static_cast<Sz>(p)]) {
                    if (t >= 0 && t < 37) {
                        add_hand(p, t);
                        if (unseen37[t] > 0) {
                            --unseen37[t];
                            --n_unseen;
                        }
                    }
                }
            }
            st.current_player = static_cast<mahcu::i8>(oya);
            in_kyoku = true;
            ++rec.kyokus;

            kyoku_grp_lev = compute_grp_leverage();
            kyoku_base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);

            // Tier-0B Exact Uniform-Deal Seat-Exchangeable Contrast (E[.] == 0 identically!)
            const int d0_next = (dora0 >= 0) ? dora_next_face(tile_to_face(dora0)) : -1;
            double sh_seat[4] = {};
            double dora_seat[4] = {};
            for (int p = 0; p < 4; ++p) {
                int c34[34];
                for (int f = 0; f < 34; ++f)
                    c34[f] = static_cast<int>(st.players.hand[p][f]);
                sh_seat[p] = static_cast<double>(
                    mahcu::v71_detail::shanten_shapes_v71(tables, c34, 0, nullptr, nullptr, nullptr)
                );
                int dc = static_cast<int>(st.players.hand_with_red[p][34]) +
                    static_cast<int>(st.players.hand_with_red[p][35]) +
                    static_cast<int>(st.players.hand_with_red[p][36]);
                if (d0_next >= 0)
                    dc += c34[d0_next];
                dora_seat[p] = static_cast<double>(dc);
            }
            const double opp_sh_avg =
                (sh_seat[(hero + 1) & 3] + sh_seat[(hero + 2) & 3] + sh_seat[(hero + 3) & 3]) / 3.0;
            const double opp_dora_avg = (dora_seat[(hero + 1) & 3] + dora_seat[(hero + 2) & 3] +
                                         dora_seat[(hero + 3) & 3]) /
                3.0;
            // Sign convention: E - obs (higher hero shanten = unlucky -> positive credit; higher hero dora = lucky -> negative)
            rec.l_deal_sh_diff += (sh_seat[hero] - opp_sh_avg);
            rec.l_deal_dora_diff += (opp_dora_avg - dora_seat[hero]);
            rec.l_deal_sh_grp += (sh_seat[hero] - opp_sh_avg) * kyoku_grp_lev;
            rec.l_deal_dora_grp += (opp_dora_avg - dora_seat[hero]) * kyoku_grp_lev;

            // Tier-1A: Queue Frozen GPU PrivQCritic Kyoku-Start Deal AIVAT (1 realized + K phantom deals!)
            if (collect_privq && k_deal > 0) {
                ++rec.privq_deal_events;
                const int hero_rel = (hero - oya + 4) & 3;
                // 1) Realized deal (weight = -1.0)
                {
                    PrivQJobItem it{};
                    it.game_idx = chunk_game_idx;
                    it.kind = 0;
                    it.hero_rel = hero_rel;
                    it.weight = -1.0;
                    it.ev_len = 1;
                    encode_ev_for_actor(oya, it.evs);
                    encode_priv_tokens_factorA(tables, st, unseen37, n_unseen, 70, it.tok.data());
                    jobs.push_back(std::move(it));
                }
                // 2) K uniform Philox-shuffled phantom deals (weight = +1/K each)
                std::array<int, 136> full_deck{};
                {
                    int idx = 0;
                    for (int f = 0; f < 34; ++f) {
                        const int cnt = (f == 4 || f == 13 || f == 22) ? 3 : 4;
                        for (int c = 0; c < cnt; ++c)
                            full_deck[static_cast<Sz>(idx++)] = f;
                    }
                    full_deck[static_cast<Sz>(idx++)] = 34;
                    full_deck[static_cast<Sz>(idx++)] = 35;
                    full_deck[static_cast<Sz>(idx++)] = 36;
                }
                const double w_ph = 1.0 / static_cast<double>(k_deal);
                for (int k = 0; k < k_deal; ++k) {
                    // Partial Fisher-Yates for first 53 tiles (4*13 hands + 1 dora0)
                    for (int i = 0; i < 53; ++i) {
                        const Sz j =
                            static_cast<Sz>(i) + (splitmix64(rng) % (136U - static_cast<Sz>(i)));
                        std::swap(full_deck[static_cast<Sz>(i)], full_deck[j]);
                    }
                    mahcu::State pst = st;
                    std::memset(pst.players.hand, 0, sizeof(pst.players.hand));
                    std::memset(pst.players.hand_with_red, 0, sizeof(pst.players.hand_with_red));
                    int pu37[37] = {};
                    for (int f = 0; f < 34; ++f)
                        pu37[f] = 4;
                    pu37[4] = 3;
                    pu37[13] = 3;
                    pu37[22] = 3;
                    pu37[34] = 1;
                    pu37[35] = 1;
                    pu37[36] = 1;
                    int pos = 0;
                    for (int p = 0; p < 4; ++p) {
                        for (int c = 0; c < 13; ++c) {
                            const int t = full_deck[static_cast<Sz>(pos++)];
                            ++pst.players.hand_with_red[p][t];
                            ++pst.players.hand[p][tile_to_face(t)];
                            --pu37[t];
                        }
                    }
                    const int pd0 = full_deck[static_cast<Sz>(pos++)];
                    pst.round.dora_indicators[0] = static_cast<mahcu::i8>(pd0);
                    --pu37[pd0];

                    PrivQJobItem it{};
                    it.game_idx = chunk_game_idx;
                    it.kind = 0;
                    it.hero_rel = hero_rel;
                    it.weight = w_ph;
                    it.ev_len = 1;
                    it.evs.fill(0U);
                    it.evs[0] = std::bit_cast<U32>(mahcu::v72_detail::make_pub_event(
                        static_cast<U32>((0 - oya + 4) & 3),
                        mahcu::kPubEvDoraReveal,
                        static_cast<U32>(pd0),
                        0U,
                        0U,
                        0U
                    ));
                    encode_priv_tokens_factorA(tables, pst, pu37, 83, 70, it.tok.data());
                    jobs.push_back(std::move(it));
                }
            }
        } else if (typ == "tsumo" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
            if (actor < 0 || actor >= 4 || pai < 0 || pai >= 37 || n_unseen <= 0)
                continue;

            // Pre-draw exact state (100% G^- measurable BEFORE seeing `pai`!)
            update_can_win_all();
            int u34[34] = {};
            for (int f = 0; f < 34; ++f)
                u34[f] = unseen37[f];
            u34[4] += unseen37[34];
            u34[13] += unseen37[35];
            u34[22] += unseen37[36];
            const double inv_n = 1.0 / static_cast<double>(n_unseen);

            int h34_pre[34];
            for (int f = 0; f < 34; ++f)
                h34_pre[f] = static_cast<int>(st.players.hand[actor][f]);
            const int mc = static_cast<int>(st.players.meld_counts[actor]);
            const int sh0 = mahcu::v71_detail::shanten_shapes_v71(
                tables,
                h34_pre,
                mc,
                nullptr,
                nullptr,
                nullptr
            );
            const bool is_haitei_draw = (!after_kan_draw && wall_rem == 1);
            const bool is_tenhou_draw =
                (pure_first_turn[actor] && !any_call_this_kyoku && actor == oya && !after_kan_draw);
            const bool is_chiihou_draw =
                (pure_first_turn[actor] && !any_call_this_kyoku && actor != oya && !after_kan_draw);
            const int pai_f = tile_to_face(pai);

            // Pre-draw check: is any opponent tenpai (and non-furiten)?
            bool any_opp_tenpai = false;
            bool opp_nonfur_wait[34] = {};
            bool hero_nonfur_wait[34] = {};
            for (int q = 0; q < 4; ++q) {
                if (q == actor)
                    continue;
                const bool q_fur =
                    st.players.furiten_by_discard[q] || st.players.furiten_by_pass[q];
                for (int f = 0; f < 34; ++f) {
                    if (st.players.can_win[q][f]) {
                        any_opp_tenpai = true;
                        if (!q_fur) {
                            opp_nonfur_wait[f] = true;
                            if (q == hero)
                                hero_nonfur_wait[f] = true;
                        }
                    }
                }
            }

            // Tier-0B Exact Analytical Draw Luck Ledger (strictly 34-face redness-invariant except red5 handled cleanly via exact 37-tile loop for tsumo/forced_di!)
            // 1) Tsumo luck (when actor is tenpai: sh0 == 0)
            if (sh0 == 0) {
                double exp_ts_7d = 0.0, obs_ts_7d = 0.0;
                double exp_ts_mr = 0.0, obs_ts_mr = 0.0;
                for (int t = 0; t < 37; ++t) {
                    const int cnt = unseen37[t];
                    if (cnt <= 0 && t != pai)
                        continue;
                    const int f = tile_to_face(t);
                    if (!st.players.can_win[actor][f])
                        continue;
                    int han = 0, fu = 0;
                    bool is_ym = false;
                    if (!eval_hand_no_ura(
                            actor,
                            t,
                            true,
                            st.players.riichi[actor],
                            st.players.double_riichi[actor],
                            st.players.ippatsu[actor],
                            after_kan_draw,
                            false,
                            is_haitei_draw,
                            false,
                            is_tenhou_draw,
                            is_chiihou_draw,
                            han,
                            fu,
                            is_ym
                        )) {
                        continue;
                    }
                    const int bp = mahcu::yaku_score(han, is_ym ? 0 : fu, false);
                    const auto sc_w =
                        apply_single_win_scores(cur_scores, actor, actor, oya, honba, kyotaku, bp);
                    const Util4 du = eval_post_kyoku_util(
                                         grp,
                                         grand_kyoku,
                                         oya,
                                         honba,
                                         (actor == oya),
                                         0,
                                         sc_w,
                                         hero
                                     ) -
                        kyoku_base_u;
                    if (cnt > 0) {
                        const double p_t = static_cast<double>(cnt) * inv_n;
                        exp_ts_7d += p_t * du.u7d;
                        exp_ts_mr += p_t * du.umr;
                    }
                    if (t == pai) {
                        obs_ts_7d = du.u7d;
                        obs_ts_mr = du.umr;
                    }
                }
                if (actor == hero) {
                    rec.l_own_tsumo_7d += (exp_ts_7d - obs_ts_7d);
                    rec.l_own_tsumo_mr += (exp_ts_mr - obs_ts_mr);
                } else {
                    rec.l_opp_tsumo_7d += (exp_ts_7d - obs_ts_7d);
                    rec.l_opp_tsumo_mr += (exp_ts_mr - obs_ts_mr);
                }
            }

            // 2) Shanten-improvement luck (when sh0 >= 1)
            if (sh0 >= 1) {
                double exp_imp = 0.0;
                double obs_imp = 0.0;
                for (int f = 0; f < 34; ++f) {
                    const int cnt = u34[f];
                    if (cnt <= 0 && f != pai_f)
                        continue;
                    ++h34_pre[f];
                    const int sh1 = mahcu::v71_detail::shanten_shapes_v71(
                        tables,
                        h34_pre,
                        mc,
                        nullptr,
                        nullptr,
                        nullptr
                    );
                    --h34_pre[f];
                    const double imp = (sh1 < sh0) ? 1.0 : 0.0;
                    if (cnt > 0)
                        exp_imp += (static_cast<double>(cnt) * inv_n) * imp;
                    if (f == pai_f)
                        obs_imp = imp;
                }
                const double delta_imp = (exp_imp - obs_imp) * kyoku_grp_lev;
                if (actor == hero) {
                    if (sh0 == 1)
                        rec.l_own_imp1 += delta_imp;
                    else if (sh0 == 2)
                        rec.l_own_imp2 += delta_imp;
                    else
                        rec.l_own_imp3 += delta_imp;
                } else {
                    if (sh0 == 1)
                        rec.l_opp_imp1 += delta_imp;
                    else if (sh0 == 2)
                        rec.l_opp_imp2 += delta_imp;
                }
            }

            // 3) Forced riichi-tsumogiri deal-in luck vs non-riichi danger/chance draw luck
            if (st.players.riichi[actor]) {
                // If actor is in riichi and doesn't tsumo `t`, forced tsumogiri deals into any non-furiten waiting opp!
                double exp_fdi_self = 0.0, obs_fdi_self = 0.0;
                double exp_fdi_toself = 0.0, obs_fdi_toself = 0.0;
                double exp_fdi_toother = 0.0, obs_fdi_toother = 0.0;
                for (int t = 0; t < 37; ++t) {
                    const int cnt = unseen37[t];
                    if (cnt <= 0 && t != pai)
                        continue;
                    const int f = tile_to_face(t);
                    if (st.players.can_win[actor][f])
                        continue;  // actor tsumos instead of discarding
                    if (!opp_nonfur_wait[f])
                        continue;

                    // Compute exact deal-in delta (head-bump order from actor)
                    std::array<int, 4> sc_r = cur_scores;
                    bool any_ron = false;
                    bool hero_won_ron = false;
                    bool dealer_cont = false;
                    bool gave_sticks = false;
                    for (int off = 1; off <= 3; ++off) {
                        const int q = (actor + off) & 3;
                        const bool q_fur =
                            st.players.furiten_by_discard[q] || st.players.furiten_by_pass[q];
                        if (q_fur || !st.players.can_win[q][f])
                            continue;
                        int han = 0, fu = 0;
                        bool is_ym = false;
                        if (!eval_hand_no_ura(
                                q,
                                t,
                                false,
                                st.players.riichi[q],
                                st.players.double_riichi[q],
                                st.players.ippatsu[q],
                                false,
                                false,
                                false,
                                is_haitei_draw,
                                false,
                                false,
                                han,
                                fu,
                                is_ym
                            )) {
                            continue;
                        }
                        const int bp = mahcu::yaku_score(han, is_ym ? 0 : fu, false);
                        const int mult = (q == oya) ? 6 : 4;
                        const int hb_pay = gave_sticks ? 0 : (300 * honba);
                        const int ky_pay = gave_sticks ? 0 : (1000 * kyotaku);
                        const int pay = ceil100(bp * mult) + hb_pay;
                        sc_r[actor] -= pay;
                        sc_r[q] += pay + ky_pay;
                        gave_sticks = true;
                        any_ron = true;
                        if (q == hero)
                            hero_won_ron = true;
                        if (q == oya)
                            dealer_cont = true;
                    }
                    if (!any_ron)
                        continue;
                    const Util4 du = eval_post_kyoku_util(
                                         grp,
                                         grand_kyoku,
                                         oya,
                                         honba,
                                         dealer_cont,
                                         0,
                                         sc_r,
                                         hero
                                     ) -
                        kyoku_base_u;
                    const double p_t = static_cast<double>(cnt) * inv_n;
                    if (actor == hero) {
                        if (cnt > 0)
                            exp_fdi_self += p_t * du.u7d;
                        if (t == pai)
                            obs_fdi_self = du.u7d;
                    } else if (hero_won_ron) {
                        if (cnt > 0)
                            exp_fdi_toself += p_t * du.u7d;
                        if (t == pai)
                            obs_fdi_toself = du.u7d;
                    } else {
                        if (cnt > 0)
                            exp_fdi_toother += p_t * du.u7d;
                        if (t == pai)
                            obs_fdi_toother = du.u7d;
                    }
                }
                rec.l_own_forced_di_7d += (exp_fdi_self - obs_fdi_self);
                rec.l_opp_forced_to_self_7d += (exp_fdi_toself - obs_fdi_toself);
                rec.l_opp_forced_to_other_7d += (exp_fdi_toother - obs_fdi_toother);
            } else {
                // Non-riichi drawn danger (for hero) / opp drawn hero-wait chance (for opp)
                if (actor == hero && any_opp_tenpai) {
                    double exp_d = 0.0;
                    for (int f = 0; f < 34; ++f) {
                        if (opp_nonfur_wait[f] && u34[f] > 0) {
                            exp_d += static_cast<double>(u34[f]) * inv_n;
                        }
                    }
                    const double obs_d = opp_nonfur_wait[pai_f] ? 1.0 : 0.0;
                    rec.l_own_drawn_danger += (exp_d - obs_d) * kyoku_grp_lev;
                } else if (actor != hero) {
                    double exp_c = 0.0;
                    for (int f = 0; f < 34; ++f) {
                        if (hero_nonfur_wait[f] && u34[f] > 0) {
                            exp_c += static_cast<double>(u34[f]) * inv_n;
                        }
                    }
                    const double obs_c = hero_nonfur_wait[pai_f] ? 1.0 : 0.0;
                    rec.l_opp_drawn_chance += (exp_c - obs_c) * kyoku_grp_lev;
                }
            }

            // Tier-1B: Pre-Draw-Gated Stratified GPU PrivQCritic Draw AIVAT!
            // Gate S = (drawer is tenpai || (drawer is in riichi && any opp is tenpai)) (100% G^- measurable!)
            const bool draw_gate =
                collect_privq && (sh0 == 0 || (st.players.riichi[actor] && any_opp_tenpai));
            if (draw_gate) {
                ++rec.privq_draw_events;
                // Partition exact 37-tile unseen pool into Critical Stratum C_h vs Brick Stratum B_h
                bool is_crit[37] = {};
                int brick_tiles[37] = {};
                int brick_cnts[37] = {};
                int n_brick_types = 0;
                int brick_total = 0;
                for (int t = 0; t < 37; ++t) {
                    if (unseen37[t] <= 0)
                        continue;
                    const int f = tile_to_face(t);
                    const bool crit = (sh0 == 0 && st.players.can_win[actor][f]) ||
                        (st.players.riichi[actor] && opp_nonfur_wait[f]);
                    if (crit) {
                        is_crit[t] = true;
                    } else {
                        brick_tiles[n_brick_types] = t;
                        brick_cnts[n_brick_types] = unseen37[t];
                        ++n_brick_types;
                        brick_total += unseen37[t];
                    }
                }
                const int post_wall_rem = std::max(0, after_kan_draw ? wall_rem : (wall_rem - 1));
                const int hero_rel = (hero - actor + 4) & 3;
                std::array<U32, mahcu::kMaxEventsV72> ev_actor{};
                encode_ev_for_actor(actor, ev_actor);

                auto queue_post_draw = [&](int cand_t37, double w) {
                    mahcu::State pst = st;
                    pst.current_player = static_cast<mahcu::i8>(actor);
                    pst.round.last_draw = static_cast<mahcu::i8>(cand_t37);
                    ++pst.players.hand_with_red[actor][cand_t37];
                    ++pst.players.hand[actor][tile_to_face(cand_t37)];
                    int pu37[37];
                    std::memcpy(pu37, unseen37, sizeof(pu37));
                    if (pu37[cand_t37] > 0)
                        --pu37[cand_t37];
                    PrivQJobItem it{};
                    it.game_idx = chunk_game_idx;
                    it.kind = 1;
                    it.hero_rel = hero_rel;
                    it.weight = w;
                    it.ev_len = ev_len;
                    it.evs = ev_actor;
                    encode_priv_tokens_factorA(
                        tables,
                        pst,
                        pu37,
                        std::max(0, n_unseen - 1),
                        post_wall_rem,
                        it.tok.data()
                    );
                    jobs.push_back(std::move(it));
                };

                // 1) Realized draw (weight = -1.0)
                queue_post_draw(pai, -1.0);
                // 2) Exact Critical Stratum
                for (int t = 0; t < 37; ++t) {
                    if (is_crit[t] && unseen37[t] > 0) {
                        queue_post_draw(t, static_cast<double>(unseen37[t]) * inv_n);
                    }
                }
                // 3) Brick Stratum: K_B independent Philox samples from p(. | B_h)
                if (brick_total > 0 && k_brick > 0) {
                    const double p_brick = static_cast<double>(brick_total) * inv_n;
                    const double w_b = p_brick / static_cast<double>(k_brick);
                    for (int kb = 0; kb < k_brick; ++kb) {
                        int pick =
                            static_cast<int>(splitmix64(rng) % static_cast<U64>(brick_total));
                        int chosen_t = brick_tiles[0];
                        for (int bi = 0; bi < n_brick_types; ++bi) {
                            if (pick < brick_cnts[bi]) {
                                chosen_t = brick_tiles[bi];
                                break;
                            }
                            pick -= brick_cnts[bi];
                        }
                        queue_post_draw(chosen_t, w_b);
                    }
                }
            }

            // Now apply the actual draw to state & unseen pool
            if (unseen37[pai] > 0) {
                --unseen37[pai];
                --n_unseen;
            }
            if (!after_kan_draw && wall_rem > 0) {
                --wall_rem;
            }
            add_hand(actor, pai);
            st.current_player = static_cast<mahcu::i8>(actor);
            st.round.last_draw = static_cast<mahcu::i8>(pai);
            prev_was_kakan = false;

            // Check kyuushu kyuuhai availability for style telemetry (pure first turn)
            if (pure_first_turn[actor] && !any_call_this_kyoku && !after_kan_draw) {
                int yao_kinds = 0;
                constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
                for (int f : kOrph) {
                    if (st.players.hand[actor][f] > 0)
                        ++yao_kinds;
                }
                if (yao_kinds >= 9) {
                    if (actor == hero)
                        ++rec.chal_style.kyuushu_avail;
                    else
                        ++rec.champ_style.kyuushu_avail;
                }
            }
        } else if (typ == "reach" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            if (actor >= 0 && actor < 4) {
                pending_riichi[actor] = true;
                st.players.riichi_declared[actor] = true;
            }
        } else if (typ == "dahai" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
            const bool tsumogiri = json_get_bool(ln, "tsumogiri", false);
            if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
                sub_hand(actor, pai);
                const int f = tile_to_face(pai);
                discarded_face[actor][f] = true;
                temp_furiten[actor] = false;  // own discard clears temporary same-turn furiten
                // Check if any OTHER waiting player passed on this discard -> update temp/riichi furiten
                // (Wait: if someone rons, hora fires next; if not, anyone waiting on f becomes furiten!)
                const bool is_rii_disc = pending_riichi[actor];
                if (st.players.discard_counts[actor] < mahcu::kMaxRiverTiles) {
                    st.players.river[actor][st.players.discard_counts[actor]++] =
                        mahcu::river_pack_discard(pai, tsumogiri, is_rii_disc);
                }
                if (st.players.ippatsu[actor] && !is_rii_disc) {
                    st.players.ippatsu[actor] = false;
                }
                pure_first_turn[actor] = false;
                after_kan_draw = false;
                prev_was_kakan = false;
                last_discard_tile = pai;
                ++turn_count;
                push_ev(
                    actor,
                    is_rii_disc ? mahcu::kPubEvRiichi
                                : (tsumogiri ? mahcu::kPubEvDiscTsumo : mahcu::kPubEvDiscTed),
                    pai,
                    0
                );
                // Update pass-furiten for other seats waiting on `f` (cleared on their own discard unless riichi)
                update_can_win_all();
                for (int q = 0; q < 4; ++q) {
                    if (q == actor)
                        continue;
                    if (st.players.can_win[q][f]) {
                        temp_furiten[q] = true;
                        if (st.players.riichi[q])
                            riichi_furiten[q] = true;
                    }
                }
            }
        } else if (typ == "reach_accepted" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            if (actor >= 0 && actor < 4) {
                pending_riichi[actor] = false;
                st.players.riichi[actor] = true;
                riichi_in_kyoku[actor] = true;
                st.players.ippatsu[actor] = true;
                if (!any_call_this_kyoku && st.players.discard_counts[actor] == 1) {
                    st.players.double_riichi[actor] = true;
                }
                cur_scores[actor] -= 1000;
                ++kyotaku;
                st.round.score[actor] = cur_scores[actor] / 100;
                st.round.kyotaku = static_cast<mahcu::i8>(kyotaku);
                kyoku_base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);
            }
        } else if ((typ == "chi" || typ == "pon" || typ == "daiminkan") && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            const int target = json_get_int(ln, "target", 0);
            const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
            const auto consumed = json_get_tile_array(ln, "consumed");
            if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
                for (int ct : consumed)
                    sub_hand(actor, ct);
                st.players.is_hand_concealed[actor] = false;
                called_in_kyoku[actor] = true;
                any_call_this_kyoku = true;
                for (int p = 0; p < 4; ++p)
                    st.players.ippatsu[p] = false;

                bool has_red = mahcu::is_red_tile(pai);
                int lo = tile_to_face(pai);
                for (int ct : consumed) {
                    if (mahcu::is_red_tile(ct))
                        has_red = true;
                    lo = std::min(lo, tile_to_face(ct));
                }
                const int src = (target - actor + 4) & 3;
                int act_id = mahcu::kActionPon;
                U32 ev_kind = mahcu::kPubEvPon;
                if (typ == "chi") {
                    const int idx = std::clamp(tile_to_face(pai) - lo, 0, 2);
                    act_id = (idx == 0)
                        ? (has_red ? mahcu::kActionChiLRed : mahcu::kActionChiL)
                        : (idx == 1 ? (has_red ? mahcu::kActionChiMRed : mahcu::kActionChiM)
                                    : (has_red ? mahcu::kActionChiRRed : mahcu::kActionChiR));
                    ev_kind = mahcu::kPubEvChi;
                } else if (typ == "pon") {
                    act_id = has_red ? mahcu::kActionPonRed : mahcu::kActionPon;
                    ev_kind = mahcu::kPubEvPon;
                } else {
                    act_id = mahcu::kActionOpenKan;
                    ev_kind = mahcu::kPubEvDaiminkan;
                    after_kan_draw = true;
                }
                if (st.players.meld_counts[actor] < mahcu::kMaxMelds) {
                    st.players.melds[actor][st.players.meld_counts[actor]++] =
                        mahcu::meld_make(act_id, pai, src);
                }
                if (target >= 0 && target < 4 && st.players.discard_counts[target] > 0) {
                    const int d_ix = st.players.discard_counts[target] - 1;
                    st.players.river[target][d_ix] =
                        static_cast<U16>(st.players.river[target][d_ix] | mahcu::kRiverGrayBit);
                }
                push_ev(actor, ev_kind, pai, lo);
            }
        } else if (typ == "ankan" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            const auto consumed = json_get_tile_array(ln, "consumed");
            if (actor >= 0 && actor < 4 && !consumed.empty()) {
                for (int ct : consumed)
                    sub_hand(actor, ct);
                const int f = tile_to_face(consumed[0]);
                any_call_this_kyoku = true;
                for (int p = 0; p < 4; ++p)
                    st.players.ippatsu[p] = false;
                if (st.players.meld_counts[actor] < mahcu::kMaxMelds) {
                    st.players.melds[actor][st.players.meld_counts[actor]++] =
                        mahcu::meld_make(37 + f, consumed[0], 0);
                }
                after_kan_draw = true;
                push_ev(actor, mahcu::kPubEvAnkan, consumed[0], f);
            }
        } else if (typ == "kakan" && in_kyoku) {
            const int actor = json_get_int(ln, "actor", 0);
            const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
            if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
                sub_hand(actor, pai);
                const int f = tile_to_face(pai);
                any_call_this_kyoku = true;
                for (int p = 0; p < 4; ++p)
                    st.players.ippatsu[p] = false;
                for (int m = 0; m < st.players.meld_counts[actor]; ++m) {
                    const U16 mw = st.players.melds[actor][m];
                    if (mahcu::meld_is_pon(mw) && mahcu::meld_target_type(mw) == f) {
                        const int src = mahcu::meld_src(mw);
                        st.players.melds[actor][m] = mahcu::meld_make(37 + f, pai, src);
                        break;
                    }
                }
                after_kan_draw = true;
                prev_was_kakan = true;
                last_discard_tile = pai;
                push_ev(actor, mahcu::kPubEvKakan, pai, f);
            }
        } else if (typ == "dora" && in_kyoku) {
            const int dm = parse_mjai_tile(json_get_str(ln, "dora_marker"));
            if (dm >= 0 && dm < 37 && n_unseen > 0) {
                // Tier-0B Exact Kan-Dora Flip Luck (E - obs over exact pre-reveal unseen34!)
                int u34[34] = {};
                for (int f = 0; f < 34; ++f)
                    u34[f] = unseen37[f];
                u34[4] += unseen37[34];
                u34[13] += unseen37[35];
                u34[22] += unseen37[36];
                const double inv_n = 1.0 / static_cast<double>(n_unseen);

                int full34[4][34];
                for (int p = 0; p < 4; ++p)
                    get_full_hand34(st, p, full34[p]);
                double exp_self = 0.0, exp_opp = 0.0;
                for (int ind = 0; ind < 34; ++ind) {
                    if (u34[ind] <= 0)
                        continue;
                    const double pr = static_cast<double>(u34[ind]) * inv_n;
                    const int df = dora_next_face(ind);
                    exp_self += pr * static_cast<double>(full34[hero][df]);
                    exp_opp += pr *
                        static_cast<double>(
                                   full34[(hero + 1) & 3][df] + full34[(hero + 2) & 3][df] +
                                   full34[(hero + 3) & 3][df]
                        );
                }
                const int obs_df = dora_next_face(tile_to_face(dm));
                const double obs_self = static_cast<double>(full34[hero][obs_df]);
                const double obs_opp = static_cast<double>(
                    full34[(hero + 1) & 3][obs_df] + full34[(hero + 2) & 3][obs_df] +
                    full34[(hero + 3) & 3][obs_df]
                );
                rec.l_dora_self += (exp_self - obs_self) * kyoku_grp_lev;
                rec.l_dora_opp += (exp_opp - obs_opp) * kyoku_grp_lev;

                if (unseen37[dm] > 0) {
                    --unseen37[dm];
                    --n_unseen;
                }
                if (n_dora_ind < mahcu::kMaxDoraIndicators) {
                    st.round.dora_indicators[n_dora_ind++] = static_cast<mahcu::i8>(dm);
                    st.round.n_kan_doras = static_cast<mahcu::i8>(std::max(0, n_dora_ind - 1));
                }
                push_ev(0, mahcu::kPubEvDoraReveal, dm, 0);
            }
        } else if (typ == "hora" && in_kyoku) {
            HoraEvent he{};
            he.actor = json_get_int(ln, "actor", 0);
            he.target = json_get_int(ln, "target", he.actor);
            const auto dvec = json_get_int_array(ln, "deltas");
            if (dvec.size() == 4U) {
                for (int p = 0; p < 4; ++p)
                    he.deltas[p] = dvec[static_cast<Sz>(p)];
            }
            he.ura_markers = json_get_tile_array(ln, "ura_markers");
            const bool is_ts = (he.actor == he.target);
            he.win_tile = is_ts ? static_cast<int>(st.round.last_draw) : last_discard_tile;
            he.is_chankan = (!is_ts && prev_was_kakan);
            he.is_rinshan = (is_ts && after_kan_draw);
            he.is_haitei = (is_ts && !after_kan_draw && wall_rem == 0);
            he.is_houtei = (!is_ts && !prev_was_kakan && wall_rem == 0);
            he.is_tenhou =
                (is_ts && pure_first_turn[he.actor] && !any_call_this_kyoku && he.actor == oya &&
                 !after_kan_draw);
            he.is_chiihou =
                (is_ts && pure_first_turn[he.actor] && !any_call_this_kyoku && he.actor != oya &&
                 !after_kan_draw);
            pending_horas.push_back(std::move(he));
        } else if (typ == "ryukyoku" && in_kyoku) {
            kyoku_had_ryukyoku = true;
            const auto dvec = json_get_int_array(ln, "deltas");
            if (dvec.size() == 4U) {
                for (int p = 0; p < 4; ++p)
                    ryukyoku_deltas[p] = dvec[static_cast<Sz>(p)];
            }
            // Detect kyuushu kyuuhai (never miscount suufon_renda!)
            const auto reason = json_get_str(ln, "reason");
            const bool is_kyuushu_reason =
                (reason == "kyuushu_kyuuhai" || reason == "kyushu_kyuhai");
            const bool is_other_known_abort = (!reason.empty() && !is_kyuushu_reason);
            if (is_kyuushu_reason ||
                (!is_other_known_abort && wall_rem >= 66 && !any_call_this_kyoku &&
                 ryukyoku_deltas[0] == 0 && ryukyoku_deltas[1] == 0 && ryukyoku_deltas[2] == 0 &&
                 ryukyoku_deltas[3] == 0)) {
                const int act = static_cast<int>(st.current_player);
                if (act == hero)
                    ++rec.chal_style.kyuushu_taken;
                else
                    ++rec.champ_style.kyuushu_taken;
            }
        } else if (typ == "end_kyoku") {
            // Update cur_scores after flushing kyoku
            std::array<int, 4> d_tot = ryukyoku_deltas;
            for (const auto& h : pending_horas) {
                for (int p = 0; p < 4; ++p)
                    d_tot[p] += h.deltas[p];
            }
            flush_kyoku();
            for (int p = 0; p < 4; ++p)
                cur_scores[p] += d_tot[p];
        } else if (typ == "end_game") {
            flush_kyoku();
        }
    }

    // Final game scores & ranks: Tenhou/MahJax/RiichiEnv award any leftover kyotaku
    // on an abortive/exhaustive end_game to the top seat (preserving sum == 100,000).
    if (kyotaku > 0) {
        const int tot_sc = cur_scores[0] + cur_scores[1] + cur_scores[2] + cur_scores[3];
        if (tot_sc + kyotaku * 1000 == 100000) {
            const auto pre_rks = compute_ranks_from_scores(cur_scores);
            for (int p = 0; p < 4; ++p) {
                if (pre_rks[p] == 0) {
                    cur_scores[p] += kyotaku * 1000;
                    break;
                }
            }
            kyotaku = 0;
        }
    }
    const auto rks = compute_ranks_from_scores(cur_scores);
    rec.final_rank = rks[hero];
    rec.final_score = cur_scores[hero];
    ++rec.chal_style.total_games;
    rec.champ_style.total_games += 3;
    for (int p = 0; p < 4; ++p) {
        if (cur_scores[p] < 0) {
            if (p == hero)
                ++rec.chal_style.busted_games;
            else
                ++rec.champ_style.busted_games;
        }
    }
}

// Run chunked GPU PrivQCritic inference over queued PrivQJobItem vector and accumulate into recs
void evaluate_privq_jobs_gpu(
    const hydra3::v72::V72ModelParams& privq,
    hydra3::v72::V72ModelWorkspace& ws,
    int max_batch,
    const std::vector<PrivQJobItem>& jobs,
    std::vector<GameRecord>& recs,
    cudaStream_t stream
) {
    if (jobs.empty())
        return;
    const int n_jobs = static_cast<int>(jobs.size());
    constexpr int kTokFloats = mahcu::kPrivTokenFloatsV72;
    constexpr int kMaxEv = mahcu::kMaxEventsV72;

    U16* d_tok = nullptr;
    U32* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    ck_cuda(
        cudaMalloc(&d_tok, static_cast<Sz>(max_batch) * kTokFloats * sizeof(U16)),
        "aivat d_tok"
    );
    ck_cuda(cudaMalloc(&d_ev, static_cast<Sz>(max_batch) * kMaxEv * sizeof(U32)), "aivat d_ev");
    ck_cuda(cudaMalloc(&d_evl, static_cast<Sz>(max_batch) * sizeof(std::int32_t)), "aivat d_evl");

    std::vector<U16> h_tok(static_cast<Sz>(max_batch) * kTokFloats);
    std::vector<U32> h_ev(static_cast<Sz>(max_batch) * kMaxEv);
    std::vector<std::int32_t> h_evl(static_cast<Sz>(max_batch));
    std::vector<float> h_rk4(static_cast<Sz>(max_batch) * 16U);

    for (int beg = 0; beg < n_jobs; beg += max_batch) {
        const int b = std::min(max_batch, n_jobs - beg);
        int max_ev_len = 0;
        for (int i = 0; i < b; ++i) {
            const auto& it = jobs[static_cast<Sz>(beg + i)];
            std::memcpy(
                h_tok.data() + static_cast<Sz>(i) * kTokFloats,
                it.tok.data(),
                static_cast<Sz>(kTokFloats) * sizeof(U16)
            );
            std::memcpy(
                h_ev.data() + static_cast<Sz>(i) * kMaxEv,
                it.evs.data(),
                static_cast<Sz>(kMaxEv) * sizeof(U32)
            );
            h_evl[static_cast<Sz>(i)] = it.ev_len;
            max_ev_len = std::max(max_ev_len, it.ev_len);
        }
        ck_cuda(
            cudaMemcpyAsync(
                d_tok,
                h_tok.data(),
                static_cast<Sz>(b) * kTokFloats * sizeof(U16),
                cudaMemcpyHostToDevice,
                stream
            ),
            "aivat h2d tok"
        );
        if (privq.cfg.enable_event_gru && max_ev_len > 0) {
            ck_cuda(
                cudaMemcpyAsync(
                    d_ev,
                    h_ev.data(),
                    static_cast<Sz>(b) * kMaxEv * sizeof(U32),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "aivat h2d ev"
            );
            ck_cuda(
                cudaMemcpyAsync(
                    d_evl,
                    h_evl.data(),
                    static_cast<Sz>(b) * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "aivat h2d evl"
            );
        }

        hydra3::v72::V72ForwardInput fin{};
        fin.batch = b;
        fin.total_cands = 0;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok);
        fin.events_u32 = (privq.cfg.enable_event_gru && max_ev_len > 0) ? d_ev : nullptr;
        fin.event_lens = (privq.cfg.enable_event_gru && max_ev_len > 0) ? d_evl : nullptr;
        fin.event_seq_len = (privq.cfg.enable_event_gru && max_ev_len > 0) ? max_ev_len : 0;
        fin.event_stride = (privq.cfg.enable_event_gru && max_ev_len > 0) ? kMaxEv : 0;
        fin.skip_belief_heads = true;
        hydra3::v72::V72ForwardOutput fout{};
        hydra3::v72::v72_model_forward(privq, ws, fin, fout, false, stream);

        ck_cuda(
            cudaMemcpyAsync(
                h_rk4.data(),
                fout.rank4_logits,
                static_cast<Sz>(b) * 16U * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "aivat d2h rk4"
        );
        ck_cuda(cudaStreamSynchronize(stream), "aivat sync");

        for (int i = 0; i < b; ++i) {
            const auto& it = jobs[static_cast<Sz>(beg + i)];
            const float* lg = h_rk4.data() + static_cast<Sz>(i) * 16U;
            // Convert all 4 relative seats' rank4 logits -> utilities and apply exact 4-seat zero-sum centering!
            Util4 s_u[4];
            Util4 avg{};
            for (int s = 0; s < 4; ++s) {
                const float* row = lg + s * 4;
                const float mx = std::max({row[0], row[1], row[2], row[3]});
                double ex[4];
                double sm = 0.0;
                for (int r = 0; r < 4; ++r) {
                    ex[r] = std::exp(static_cast<double>(row[r] - mx));
                    sm += ex[r];
                }
                const double inv_s = 1.0 / std::max(sm, 1.0e-30);
                Util4 u{};
                for (int r = 0; r < 4; ++r) {
                    const double pr = ex[r] * inv_s;
                    u.u7d += pr * kW7d[r];
                    u.u9d += pr * kW9d[r];
                    u.umr += pr * kWMr[r];
                    u.upl += pr * kWPl[r];
                }
                s_u[s] = u;
                avg += u * 0.25;
            }
            // Exact 4-seat zero-sum centered utility for hero_rel!
            const Util4& hu = s_u[it.hero_rel];
            const Util4 centered{
                hu.u7d - avg.u7d + kMean7d,
                hu.u9d - avg.u9d + kMean9d,
                hu.umr - avg.umr + kMeanMr,
                hu.upl - avg.upl + kMeanPl,
            };
            auto& rec = recs[static_cast<Sz>(it.game_idx)];
            if (it.kind == 0) {
                rec.c_privq_deal += centered * it.weight;
            } else {
                rec.c_privq_draw += centered * it.weight;
            }
        }
    }

    (void)cudaFree(d_tok);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
}

void run_self_test() {
    // 1. Exact hypergeometric Ura-Dora DP vs brute-force enumeration on small pool
    int unseen34[34] = {};
    unseen34[0] = 3;  // ind 1m -> dora 2m (winner has 2 copies -> +2 hits)
    unseen34[1] = 2;  // ind 2m -> dora 3m (winner has 1 copy -> +1 hit)
    unseen34[2] = 4;  // ind 3m -> dora 4m (winner has 0 copies -> 0 hits)
    unseen34[3] = 1;  // ind 4m -> dora 5m (winner has 3 copies -> +3 hits)
    // Total 10 unseen tiles, draw D = 3 indicators -> C(10, 3) = 120 subsets
    int winner34[34] = {};
    winner34[1] = 2;
    winner34[2] = 1;
    winner34[4] = 3;
    double dp_p[21] = {};
    exact_uradora_hit_dist(unseen34, winner34, 3, dp_p);

    std::vector<int> pool;
    for (int f = 0; f < 34; ++f) {
        for (int c = 0; c < unseen34[f]; ++c)
            pool.push_back(f);
    }
    double bf_p[21] = {};
    int total_sub = 0;
    for (Sz i = 0; i < pool.size(); ++i) {
        for (Sz j = i + 1; j < pool.size(); ++j) {
            for (Sz k = j + 1; k < pool.size(); ++k) {
                const int hits = winner34[dora_next_face(pool[i])] +
                    winner34[dora_next_face(pool[j])] + winner34[dora_next_face(pool[k])];
                bf_p[hits] += 1.0;
                ++total_sub;
            }
        }
    }
    double max_err = 0.0;
    double sum_p = 0.0;
    for (int h = 0; h < 21; ++h) {
        bf_p[h] /= static_cast<double>(total_sub);
        max_err = std::max(max_err, std::abs(dp_p[h] - bf_p[h]));
        sum_p += dp_p[h];
    }
    if (max_err > 1.0e-12 || std::abs(sum_p - 1.0) > 1.0e-12) {
        throw std::runtime_error(
            "Self-test FAILED: hypergeometric ura DP max_err=" + std::to_string(max_err)
        );
    }
    std::cout << "[SELF-TEST PASS] exact_uradora_hit_dist matches 120-subset brute force (max_err="
              << max_err << ", sum_p=" << sum_p << ")\n";
}

void write_style_json(
    const std::string& path,
    const StyleCounts& ch,
    const StyleCounts& cp,
    const std::string& dir
) {
    auto emit_obj = [](std::ostream& os, const StyleCounts& s) {
        const double r = static_cast<double>(std::max(1LL, s.rounds));
        const double w = static_cast<double>(std::max(1LL, s.wins));
        const double di = static_cast<double>(std::max(1LL, s.deal_ins));
        const double ow = static_cast<double>(std::max(1LL, s.open_wins));
        const double dw = static_cast<double>(std::max(1LL, s.dama_wins));
        const double ed = static_cast<double>(std::max(1LL, s.exhaustive_draws));
        const double ka = static_cast<double>(std::max(1LL, s.kyuushu_avail));
        const double ri = static_cast<double>(std::max(1LL, s.riichi));
        const double ca = static_cast<double>(std::max(1LL, s.calls));
        const double tg = static_cast<double>(std::max(1LL, s.total_games));
        os << std::fixed << std::setprecision(6) << "{\n"
           << "    \"rounds\": " << s.rounds << ",\n"
           << "    \"win_rate\": " << (static_cast<double>(s.wins) / r) << ",\n"
           << "    \"dealin_rate\": " << (static_cast<double>(s.deal_ins) / r) << ",\n"
           << "    \"riichi_rate\": " << (static_cast<double>(s.riichi) / r) << ",\n"
           << "    \"call_rate\": " << (static_cast<double>(s.calls) / r) << ",\n"
           << "    \"tenpai_at_draw_rate\": " << (static_cast<double>(s.tenpai_at_draw) / ed)
           << ",\n"
           << "    \"kyuushu_taken_rate\": " << (static_cast<double>(s.kyuushu_taken) / ka) << ",\n"
           << "    \"kyuushu_avail\": " << s.kyuushu_avail << ",\n"
           << "    \"avg_win_pts\": " << (static_cast<double>(s.win_pts_sum) / w) << ",\n"
           << "    \"avg_open_win_pts\": " << (static_cast<double>(s.open_win_pts_sum) / ow)
           << ",\n"
           << "    \"avg_dama_win_pts\": " << (static_cast<double>(s.dama_win_pts_sum) / dw)
           << ",\n"
           << "    \"avg_dealin_pts\": " << (static_cast<double>(s.dealin_pts_sum) / di) << ",\n"
           << "    \"mangan_plus_share\": " << (static_cast<double>(s.mangan_plus) / w) << ",\n"
           << "    \"post_riichi_win_rate\": " << (static_cast<double>(s.post_riichi_wins) / ri)
           << ",\n"
           << "    \"post_riichi_dealin_rate\": "
           << (static_cast<double>(s.post_riichi_dealins) / ri) << ",\n"
           << "    \"post_riichi_avg_delta\": "
           << (static_cast<double>(s.post_riichi_score_delta) / ri) << ",\n"
           << "    \"post_call_win_rate\": " << (static_cast<double>(s.post_call_wins) / ca)
           << ",\n"
           << "    \"post_call_dealin_rate\": " << (static_cast<double>(s.post_call_dealins) / ca)
           << ",\n"
           << "    \"busted_rate\": " << (static_cast<double>(s.busted_games) / tg) << "\n"
           << "  }";
    };
    std::ofstream os(path);
    os << "{\n"
       << "  \"direction\": \"" << dir << "\",\n"
       << "  \"challenger\": ";
    emit_obj(os, ch);
    os << ",\n  \"champion\": ";
    emit_obj(os, cp);
    os << "\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string logs_dir;
        std::string direction = "1v3";
        std::string assets_dir = "/home/cachybtw/dev/hydra3/mahcu/assets";
        std::string grp_path = "/home/cachybtw/dev/hydra3/v7/v7.1/assets/grp_v71.bin";
        std::string privq_ckpt;
        std::string privq_arch = "14m";
        std::string out_csv;
        std::string out_style_json;
        int k_deal = 16;
        int k_brick = 2;
        int chunk_games = 64;
        int gpu_batch = 1024;
        bool self_test = false;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&]() -> std::string {
                if (i + 1 >= argc)
                    throw std::invalid_argument("missing arg for " + a);
                return argv[++i];
            };
            if (a == "--logs-dir")
                logs_dir = need();
            else if (a == "--direction")
                direction = need();
            else if (a == "--assets")
                assets_dir = need();
            else if (a == "--grp")
                grp_path = need();
            else if (a == "--privq")
                privq_ckpt = need();
            else if (a == "--privq-arch")
                privq_arch = need();
            else if (a == "--out-csv")
                out_csv = need();
            else if (a == "--out-style-json")
                out_style_json = need();
            else if (a == "--k-deal")
                k_deal = std::stoi(need());
            else if (a == "--k-brick")
                k_brick = std::stoi(need());
            else if (a == "--chunk-games")
                chunk_games = std::stoi(need());
            else if (a == "--gpu-batch")
                gpu_batch = std::stoi(need());
            else if (a == "--self-test")
                self_test = true;
            else
                throw std::invalid_argument("unknown arg: " + a);
        }

        if (self_test) {
            run_self_test();
            if (logs_dir.empty())
                return 0;
        }
        if (logs_dir.empty() || out_csv.empty()) {
            std::cerr << "Usage: aivat_mjai_scorer --logs-dir <dir> --out-csv <csv> [--privq "
                         "<ckpt>] [--self-test]\n";
            return 1;
        }

        mahcu::TableSet tables_owner{};
        std::string err;
        if (!mahcu::load_tables(assets_dir, tables_owner, err)) {
            throw std::runtime_error("load_tables failed: " + err);
        }
        hydra3::v71::V71GrpMarkovTable grp{};
        grp.load_h3grp1(grp_path);

        // Scan .json.gz files and parse {seed}_{key}_{a|b|c|d}.json.gz
        std::vector<LogFileInfo> files;
        for (const auto& ent : std::filesystem::directory_iterator(logs_dir)) {
            if (!ent.is_regular_file())
                continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() < 10U || fn.substr(fn.size() - 8U) != ".json.gz")
                continue;
            const std::string stem = fn.substr(0, fn.size() - 8U);  // {seed}_{key}_{split}
            const Sz u1 = stem.find('_');
            const Sz u2 = stem.rfind('_');
            if (u1 == std::string::npos || u2 == std::string::npos || u2 + 1U >= stem.size())
                continue;
            const int seed = std::stoi(stem.substr(0, u1));
            const char spc = stem[u2 + 1U];
            const int split =
                (spc == 'a') ? 0 : (spc == 'b' ? 1 : (spc == 'c' ? 2 : (spc == 'd' ? 3 : -1)));
            if (split < 0)
                continue;
            files.push_back({ent.path().string(), seed, split});
        }
        std::sort(files.begin(), files.end(), [](const LogFileInfo& a, const LogFileInfo& b) {
            return (a.seed != b.seed) ? (a.seed < b.seed) : (a.split < b.split);
        });
        std::cout << "[aivat] direction=" << direction << " files=" << files.size()
                  << " privq=" << (privq_ckpt.empty() ? "OFF(tier0-only)" : privq_ckpt) << "\n"
                  << std::flush;

        // Optional GPU PrivQCritic
        const bool use_privq = !privq_ckpt.empty();
        if (use_privq && k_brick <= 0) {
            throw std::invalid_argument("--k-brick must be > 0 when --privq is enabled");
        }
        std::unique_ptr<hydra3::v72::V72ModelParams> privq;
        std::unique_ptr<hydra3::v72::V72ModelWorkspace> ws;
        cudaStream_t stream = nullptr;
        if (use_privq) {
            auto q_cfg = hydra3::v72::v72_privq_config_from_names("auto", privq_arch);
            q_cfg.enable_dist_q_rank4 = true;
            privq = std::make_unique<hydra3::v72::V72ModelParams>();
            privq->allocate_and_init(q_cfg, 72999ULL, false);
            privq->load_safetensors(privq_ckpt, false);
            ws = std::make_unique<hydra3::v72::V72ModelWorkspace>();
            ws->allocate(q_cfg, gpu_batch, 0, true);
            ck_cuda(cudaStreamCreate(&stream), "aivat stream");
        }

        std::vector<GameRecord> all_recs(files.size());
        StyleCounts tot_chal{};
        StyleCounts tot_champ{};
        long long tot_ura_ev = 0;
        long long tot_ura_ok = 0;
        long long tot_deal_ev = 0;
        long long tot_draw_ev = 0;

        const int n_files = static_cast<int>(files.size());
        const double t0 = omp_get_wtime();

        for (int beg = 0; beg < n_files; beg += chunk_games) {
            const int cnt = std::min(chunk_games, n_files - beg);
            std::vector<GameRecord> chunk_recs(static_cast<Sz>(cnt));
            std::vector<std::vector<PrivQJobItem>> tls_jobs(static_cast<Sz>(cnt));

#pragma omp parallel for schedule(dynamic, 2)
            for (int i = 0; i < cnt; ++i) {
                process_single_game(
                    files[static_cast<Sz>(beg + i)],
                    i,
                    tables_owner.view,
                    grp,
                    use_privq,
                    k_deal,
                    k_brick,
                    0x72A1FA7001234567ULL,
                    chunk_recs[static_cast<Sz>(i)],
                    tls_jobs[static_cast<Sz>(i)]
                );
            }

            if (use_privq) {
                Sz tot_j = 0;
                for (int i = 0; i < cnt; ++i)
                    tot_j += tls_jobs[static_cast<Sz>(i)].size();
                std::vector<PrivQJobItem> flat_jobs;
                flat_jobs.reserve(tot_j);
                for (int i = 0; i < cnt; ++i) {
                    for (auto& it : tls_jobs[static_cast<Sz>(i)]) {
                        flat_jobs.push_back(std::move(it));
                    }
                    tls_jobs[static_cast<Sz>(i)].clear();
                }
                evaluate_privq_jobs_gpu(*privq, *ws, gpu_batch, flat_jobs, chunk_recs, stream);
            }

            for (int i = 0; i < cnt; ++i) {
                const auto& r = chunk_recs[static_cast<Sz>(i)];
                tot_chal.merge(r.chal_style);
                tot_champ.merge(r.champ_style);
                tot_ura_ev += r.ura_events;
                tot_ura_ok += r.ura_exact_matches;
                tot_deal_ev += r.privq_deal_events;
                tot_draw_ev += r.privq_draw_events;
                all_recs[static_cast<Sz>(beg + i)] = r;
            }
            if (((beg + cnt) % 512 == 0) || (beg + cnt == n_files)) {
                const double dt = omp_get_wtime() - t0;
                std::cout << "  [aivat " << direction << "] " << (beg + cnt) << "/" << n_files
                          << " games (" << std::fixed << std::setprecision(1)
                          << (static_cast<double>(beg + cnt) / std::max(dt, 1.0e-6)) << " g/s, "
                          << dt << "s)\n"
                          << std::flush;
            }
        }

        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }

        std::ofstream csv(out_csv);
        csv << "seed,split,final_rank,final_score,kyokus,"
               "c_ura_7d,c_ura_9d,c_ura_mr,c_ura_pl,"
               "l_own_tsumo_7d,l_opp_tsumo_7d,l_own_tsumo_mr,l_opp_tsumo_mr,"
               "l_own_imp1,l_own_imp2,l_own_imp3,l_opp_imp1,l_opp_imp2,"
               "l_own_forced_di_7d,l_opp_forced_to_self_7d,l_opp_forced_to_other_7d,"
               "l_own_drawn_danger,l_opp_drawn_chance,l_dora_self,l_dora_opp,"
               "l_deal_sh_diff,l_deal_dora_diff,l_deal_sh_grp,l_deal_dora_grp,"
               "c_privq_deal_7d,c_privq_deal_9d,c_privq_deal_mr,c_privq_deal_pl,"
               "c_privq_draw_7d,c_privq_draw_9d,c_privq_draw_mr,c_privq_draw_pl\n";
        csv << std::setprecision(9);
        for (const auto& r : all_recs) {
            csv << r.seed << ',' << r.split << ',' << r.final_rank << ',' << r.final_score << ','
                << r.kyokus << ',' << r.c_ura.u7d << ',' << r.c_ura.u9d << ',' << r.c_ura.umr << ','
                << r.c_ura.upl << ',' << r.l_own_tsumo_7d << ',' << r.l_opp_tsumo_7d << ','
                << r.l_own_tsumo_mr << ',' << r.l_opp_tsumo_mr << ',' << r.l_own_imp1 << ','
                << r.l_own_imp2 << ',' << r.l_own_imp3 << ',' << r.l_opp_imp1 << ',' << r.l_opp_imp2
                << ',' << r.l_own_forced_di_7d << ',' << r.l_opp_forced_to_self_7d << ','
                << r.l_opp_forced_to_other_7d << ',' << r.l_own_drawn_danger << ','
                << r.l_opp_drawn_chance << ',' << r.l_dora_self << ',' << r.l_dora_opp << ','
                << r.l_deal_sh_diff << ',' << r.l_deal_dora_diff << ',' << r.l_deal_sh_grp << ','
                << r.l_deal_dora_grp << ',' << r.c_privq_deal.u7d << ',' << r.c_privq_deal.u9d
                << ',' << r.c_privq_deal.umr << ',' << r.c_privq_deal.upl << ','
                << r.c_privq_draw.u7d << ',' << r.c_privq_draw.u9d << ',' << r.c_privq_draw.umr
                << ',' << r.c_privq_draw.upl << '\n';
        }
        csv.close();

        if (!out_style_json.empty()) {
            write_style_json(out_style_json, tot_chal, tot_champ, direction);
        }

        const double dt_all = omp_get_wtime() - t0;
        std::cout << "[aivat DONE] direction=" << direction << " games=" << n_files
                  << " wall=" << std::fixed << std::setprecision(2) << dt_all << "s"
                  << " ura_events=" << tot_ura_ev << " (exact_delta_match=" << tot_ura_ok << "/"
                  << tot_ura_ev << " = "
                  << (tot_ura_ev > 0 ? 100.0 * static_cast<double>(tot_ura_ok) /
                              static_cast<double>(tot_ura_ev)
                                     : 100.0)
                  << "%)"
                  << " deal_ev=" << tot_deal_ev << " draw_ev=" << tot_draw_ev << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[aivat ERROR] " << ex.what() << "\n";
        return 1;
    }
}
