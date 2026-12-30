#ifndef HYDRA3_AIVAT_MJAI_UTIL_CUH
#define HYDRA3_AIVAT_MJAI_UTIL_CUH

#include "types.cuh"

namespace hydra3::aivat {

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

}  // namespace hydra3::aivat

#endif
