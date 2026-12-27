#pragma once
// Exact Marked-Wait Partition, 2-Action 4-Cell Inclusion-Exclusion, Exact Forced-Wait
// Danger Gradient, Zero-Rejection Forced-Wait Sampling (Deep Report #6 Primitive A3),
// and 4-State Saturating Dora DFA {0,1,2,3+} + Exchangeable Red-5 Split & Zero-Rejection
// Forced-Wait High-Dora Sampling (Deep Report #6 Primitive A4) for Hydra3 v8.
//
// Design highlights:
//   - A3 (MarkedWaitPartitionWorkspace):
//       * Shares a single base-G log-scale and scaled face-count weights across G and all
//         subsets G U S (since L(G U S) subseteq L(G), overflow is impossible).
//       * compute_two_action_4cell performs incremental per-group forward DP: toggling face f
//         recomputes only group g(f), and when g(f) != g(g), Z_11 reuses Z_10's g(f) and
//         Z_01's g(g) terminal sums with zero additional suit/honor DP; Kokushi cells are
//         accumulated directly without subtraction.
//       * prepare_forced_wait / sample_forced / compute_forced_danger_grad use commutative
//         group permutation (target groups placed first) together with a subtraction-free
//         exact product Pair-DAG over reachable (u_G, u_Gp) pairs and the 59 valid
//         (agg_G, agg_Gp) inter-group states (since agg_Gp only flips Ok->Forb bits of agg_G).
//         This eliminates both floating-point cancellation loss and dead-branch rounding noise
//         even when prob_forced <= 1e-12, with automatic tropical rescaling on extreme theta.
//   - A4 (MarkedDoraWorkspace):
//       * Extends the marked DFA with the 4-state saturating dora monoid ({0,1,2,3}, min(3,a+b))
//         initialized at min(3, d_meld), plus exact exchangeable red-5 splitting at unseen
//         red-5 faces {4, 13, 22} with optional log-odds tilt delta_red.
//       * Target groups marginalize their Pair-DAG directly to base terminal buckets, avoiding
//         redundant 4-dora suit buffers; all large arrays live on the heap (~620-690 KiB total).
//       * Zero-rejection forced-wait high-dora sampling jointly draws (h34, red_mask3) on the
//         37-tile space with exact telescoping log_q matching eval_log_q_forced_hv to < 1e-13.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "v8_joint_dfa_sampler.hpp"

namespace hydra3::v8_joint_dfa {

namespace detail_v8_mwd {

inline constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
inline constexpr u32 kInvalidPair = 0xFFFFFFFFU;
inline constexpr int kNumDoraStates = 4;
inline constexpr int kRedFaces[3] = {4, 13, 22};

struct alignas(32) DoraVec {
    double v[kNumDoraStates];

    constexpr double& operator[](std::size_t i) noexcept {
        return v[i];
    }

    constexpr const double& operator[](std::size_t i) const noexcept {
        return v[i];
    }

    constexpr double* data() noexcept {
        return v;
    }

    constexpr const double* data() const noexcept {
        return v;
    }
};

static_assert(
    sizeof(DoraVec) == 32U && alignof(DoraVec) == 32U,
    "DoraVec must be 32-byte aligned for AVX2"
);

inline constexpr double kNegInf = hydra3::v8_joint_dfa::detail::kNegInf;
inline constexpr double kPosInf = hydra3::v8_joint_dfa::detail::kPosInf;

// Compact enumeration of all reachable (agg_G, agg_Gp) inter-group state pairs when
// G subseteq Gp. Because adding forbidden waits never changes deadness or structural shape
// and only flips Ok -> Forb flags, each agg_G pairs with at most 4 flip variants, yielding
// exactly 59 live pairs total (12 standard pairs x 5 chiitoi pairs - 1 both-dead pair).
inline constexpr int kNumAggFlip = 59;
inline constexpr u8 kInvalidAggFlip = 255U;

struct AggFlipTables {
    std::array<u8, kNumAggFlip> agg_g{};
    std::array<u8, kNumAggFlip> agg_gp{};
    std::array<u8, kNumAggFlip> flipped{};
    std::array<std::array<u8, 4>, kMarkedNumLiveAgg> to_idx{};

    constexpr AggFlipTables() noexcept {
        for (int a = 0; a < kMarkedNumLiveAgg; ++a) {
            for (int f = 0; f < 4; ++f) {
                to_idx[static_cast<std::size_t>(a)][static_cast<std::size_t>(f)] = kInvalidAggFlip;
            }
        }
        int cursor = 0;
        for (u8 a = 0U; a < kMarkedNumLiveAgg; ++a) {
            const u8 sa = static_cast<u8>(a / 4U);
            const u8 ca = static_cast<u8>(a % 4U);
            const bool std_can = (sa == kMSaDoneOk || sa == kMSaW0Ok || sa == kMSaCpW0Ok);
            const bool chii_can = (ca == kMCaOneOk);
            for (u8 fl = 0U; fl < 4U; ++fl) {
                if (((fl & 1U) != 0U && !std_can) || ((fl & 2U) != 0U && !chii_can)) {
                    continue;
                }
                const u8 nsa = ((fl & 1U) != 0U) ? static_cast<u8>(sa + 1U) : sa;
                const u8 nca = ((fl & 2U) != 0U) ? static_cast<u8>(ca + 1U) : ca;
                const u8 agp = static_cast<u8>(nsa * 4U + nca);
                agg_g[static_cast<std::size_t>(cursor)] = a;
                agg_gp[static_cast<std::size_t>(cursor)] = agp;
                flipped[static_cast<std::size_t>(cursor)] = (fl != 0U) ? 1U : 0U;
                to_idx[static_cast<std::size_t>(a)][static_cast<std::size_t>(fl)] =
                    static_cast<u8>(cursor);
                ++cursor;
            }
        }
        assert(cursor == kNumAggFlip);
    }
};

inline constexpr AggFlipTables kAggFlip{};

inline u8 lookup_agg_flip_idx(u8 na_g, u8 na_gp) noexcept {
    assert(na_g < kMarkedNumLiveAgg && na_gp < kMarkedNumLiveAgg);
    const u8 sa_g = static_cast<u8>(na_g / 4U);
    const u8 ca_g = static_cast<u8>(na_g % 4U);
    const u8 sa_gp = static_cast<u8>(na_gp / 4U);
    const u8 ca_gp = static_cast<u8>(na_gp % 4U);
    const u8 fl = static_cast<u8>(((sa_gp != sa_g) ? 1U : 0U) | ((ca_gp != ca_g) ? 2U : 0U));
    const u8 idx = kAggFlip.to_idx[static_cast<std::size_t>(na_g)][static_cast<std::size_t>(fl)];
    assert(idx < kNumAggFlip);
    return idx;
}

inline int face_to_group(int face) noexcept {
    return (face < 27) ? (face / 9) : 3;
}

inline int group_face_offset(int g) noexcept {
    return (g < 3) ? (g * 9) : 27;
}

inline int group_layer_count(int g) noexcept {
    return (g < 3) ? kSuitRanks : kHonorFaces;
}

inline u16 group_mask(u64 mask34, int g) noexcept {
    if (g < 3) {
        return static_cast<u16>((mask34 >> static_cast<unsigned>(g * 9)) & 0x1FFU);
    }
    return static_cast<u16>((mask34 >> 27U) & 0x7FU);
}

inline int red_suit_of_face(int face) noexcept {
    if (face == kRedFaces[0]) {
        return 0;
    }
    if (face == kRedFaces[1]) {
        return 1;
    }
    if (face == kRedFaces[2]) {
        return 2;
    }
    return -1;
}

inline int sat3_add(int a, int b) noexcept {
    const int s = a + b;
    return (s >= 3) ? 3 : s;
}

inline double clamp_prob01(double p) noexcept {
    if (!std::isfinite(p) || p <= 0.0) {
        return 0.0;
    }
    return (p >= 1.0) ? 1.0 : p;
}

// Reusable open-addressing hash map with O(1) generation-counter reset and automatic
// load-factor growth (< 0.5) for building reachable (u_G, u_Gp) Pair-DAG layers.
struct FlatPairMap {
    std::vector<u32> keys;
    std::vector<u32> vals;
    std::vector<u32> gen;
    u32 cur_gen = 1U;
    u32 mask = 0U;
    std::size_t used = 0U;

    void reset(std::size_t expected_entries) {
        std::size_t cap = 512U;
        const std::size_t need = expected_entries * 4U + 16U;
        while (cap < need) {
            cap <<= 1U;
        }
        if (keys.size() < cap) {
            keys.assign(cap, 0U);
            vals.assign(cap, 0U);
            gen.assign(cap, 0U);
            cur_gen = 1U;
        } else {
            ++cur_gen;
            if (cur_gen == 0U) {
                std::fill(gen.begin(), gen.end(), 0U);
                cur_gen = 1U;
            }
        }
        mask = static_cast<u32>(keys.size() - 1U);
        used = 0U;
    }

    static u32 hash_key(u32 key) noexcept {
        const u32 h = key * 0x9E3779B1U;
        return h ^ (h >> 16U);
    }

    void grow_and_rehash() {
        const std::size_t old_cap = keys.size();
        const std::size_t new_cap = (old_cap == 0U) ? 512U : (old_cap << 1U);
        std::vector<u32> nkeys(new_cap, 0U);
        std::vector<u32> nvals(new_cap, 0U);
        std::vector<u32> ngen(new_cap, 0U);
        const u32 nmask = static_cast<u32>(new_cap - 1U);
        for (std::size_t i = 0U; i < old_cap; ++i) {
            if (gen[i] != cur_gen) {
                continue;
            }
            const u32 k = keys[i];
            u32 slot = hash_key(k) & nmask;
            while (ngen[slot] == 1U) {
                slot = (slot + 1U) & nmask;
            }
            ngen[slot] = 1U;
            nkeys[slot] = k;
            nvals[slot] = vals[i];
        }
        keys.swap(nkeys);
        vals.swap(nvals);
        gen.swap(ngen);
        cur_gen = 1U;
        mask = nmask;
    }

    u32 find_or_insert(u32 key, u32 new_val, bool& inserted) {
        if ((used + 1U) * 2U >= keys.size()) {
            grow_and_rehash();
        }
        u32 slot = hash_key(key) & mask;
        while (true) {
            if (gen[slot] != cur_gen) {
                gen[slot] = cur_gen;
                keys[slot] = key;
                vals[slot] = new_val;
                ++used;
                inserted = true;
                return new_val;
            }
            if (keys[slot] == key) {
                inserted = false;
                return vals[slot];
            }
            slot = (slot + 1U) & mask;
        }
    }
};

// Layered product DAG of reachable (u_G, u_Gp) pairs for a single target group g.
struct TargetPairDag {
    int group_id = 0;
    int n_layers = 0;
    std::array<u32, kSuitRanks + 2> layer_off{};
    std::vector<u32> state_pairs;
    std::vector<std::array<u32, 5>> fwd;
    // Flat CSR reverse edges: rev_edges[rev_offsets[v] .. rev_offsets[v + 1]) holds packed
    // (prev_u << 3) | c incoming transitions into state v. Built once per root for O(n_layers)
    // exact reverse-sampling without any backward DAG sweeps.
    std::vector<u32> rev_offsets;
    std::vector<u32> rev_edges;
    std::vector<u32> rev_cursor;
    u32 max_rev_in_deg = 0U;

    static constexpr u32 pack_rev_edge(u32 prev_u, u8 c) noexcept {
        return (prev_u << 3U) | static_cast<u32>(c);
    }

    static constexpr u32 unpack_rev_prev(u32 e) noexcept {
        return e >> 3U;
    }

    static constexpr u8 unpack_rev_count(u32 e) noexcept {
        return static_cast<u8>(e & 7U);
    }

    u32 num_states() const noexcept {
        return layer_off[static_cast<std::size_t>(n_layers + 1)];
    }

    u32 term_begin() const noexcept {
        return layer_off[static_cast<std::size_t>(n_layers)];
    }

    u32 term_end() const noexcept {
        return layer_off[static_cast<std::size_t>(n_layers + 1)];
    }

    u32 num_terms() const noexcept {
        return term_end() - term_begin();
    }

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
    void build_table(
        const hydra3::v8_joint_dfa::
            MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
        int grp_id,
        const u8* cap_grp,
        u16 gm_g,
        u16 gm_gp,
        int rc_o,
        FlatPairMap& pmap
    ) {
        group_id = grp_id;
        n_layers = kLayers;
        layer_off.fill(0U);
        state_pairs.clear();
        fwd.clear();

        state_pairs.push_back(0U);
        layer_off[0] = 0U;
        layer_off[1] = 1U;

        for (int r = 0; r < kLayers; ++r) {
            const u32 u_beg = layer_off[static_cast<std::size_t>(r)];
            const u32 u_end = layer_off[static_cast<std::size_t>(r + 1)];
            fwd.resize(
                u_end,
                {kInvalidPair, kInvalidPair, kInvalidPair, kInvalidPair, kInvalidPair}
            );
            pmap.reset(static_cast<std::size_t>(u_end - u_beg) * 2U + 16U);

            const int cap = static_cast<int>(cap_grp[r]);
            const int g0 = static_cast<int>((gm_g >> static_cast<unsigned>(r)) & 1U);
            const int g1 = static_cast<int>((gm_gp >> static_cast<unsigned>(r)) & 1U);
            const u16 tbl_off = tbl.layer_off[r];

            for (u32 ui = u_beg; ui < u_end; ++ui) {
                const u32 pk = state_pairs[ui];
                const u16 u0 = static_cast<u16>(pk >> 16U);
                const u16 u1 = static_cast<u16>(pk & 0xFFFFU);
                const int rem = rc_o - static_cast<int>(tbl.state_tot[tbl_off + u0]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row0 = tbl.fwd[tbl_off + u0][g0];
                const bool same_trans = (u0 == u1) && (g0 == g1);
                const u16* const row1 =
                    (!same_trans && u1 != kMarkedDeadState) ? tbl.fwd[tbl_off + u1][g1] : nullptr;
                auto& dst_row = fwd[ui];
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v0 = row0[c];
                    if (v0 == kMarkedDeadState) {
                        continue;
                    }
                    const u16 v1 =
                        same_trans ? v0 : ((row1 != nullptr) ? row1[c] : kMarkedDeadState);
                    const u32 nkey = (static_cast<u32>(v0) << 16U) | static_cast<u32>(v1);
                    bool ins = false;
                    const u32 nid =
                        pmap.find_or_insert(nkey, static_cast<u32>(state_pairs.size()), ins);
                    if (ins) {
                        state_pairs.push_back(nkey);
                    }
                    dst_row[static_cast<std::size_t>(c)] = nid;
                }
            }
            layer_off[static_cast<std::size_t>(r + 2)] = static_cast<u32>(state_pairs.size());
        }

        const u32 n_states = num_states();
        const u32 n_nonterm = term_begin();
        assert(n_nonterm < (1U << 29U));
        rev_offsets.assign(static_cast<std::size_t>(n_states) + 1U, 0U);
        for (u32 ui = 0U; ui < n_nonterm; ++ui) {
            const auto& row = fwd[ui];
            for (int c = 0; c <= 4; ++c) {
                const u32 ni = row[static_cast<std::size_t>(c)];
                if (ni != kInvalidPair) {
                    ++rev_offsets[static_cast<std::size_t>(ni) + 1U];
                }
            }
        }
        u32 max_in = 0U;
        for (u32 i = 0U; i < n_states; ++i) {
            const u32 deg = rev_offsets[static_cast<std::size_t>(i) + 1U];
            if (deg > max_in) {
                max_in = deg;
            }
            rev_offsets[static_cast<std::size_t>(i) + 1U] = rev_offsets[i] + deg;
        }
        max_rev_in_deg = max_in;

        const u32 total_edges = rev_offsets[n_states];
        rev_edges.resize(total_edges);
        rev_cursor.assign(
            rev_offsets.begin(),
            rev_offsets.begin() + static_cast<std::ptrdiff_t>(n_states)
        );
        for (u32 ui = 0U; ui < n_nonterm; ++ui) {
            const auto& row = fwd[ui];
            for (int c = 0; c <= 4; ++c) {
                const u32 ni = row[static_cast<std::size_t>(c)];
                if (ni != kInvalidPair) {
                    rev_edges[rev_cursor[ni]++] = pack_rev_edge(ui, static_cast<u8>(c));
                }
            }
        }
    }

    void build(
        const MarkedGenbutsuAutomaton& aut,
        int grp_id,
        const u8* cap_grp,
        u16 gm_g,
        u16 gm_gp,
        int rc_o,
        FlatPairMap& pmap
    ) {
        if (grp_id < 3) {
            build_table(aut.suit(), grp_id, cap_grp, gm_g, gm_gp, rc_o, pmap);
        } else {
            build_table(aut.honor(), grp_id, cap_grp, gm_g, gm_gp, rc_o, pmap);
        }
    }
};

// Root-level pre-built TargetPairDag cache shared across wait_ws0, dora_ws0, wait_ws1, and
// dora_ws1. Because TargetPairDag depends solely on structural (supply, genbutsu_mask,
// req_wait_mask, rc_o) and never on theta, building once on avail_clamped covers every
// theta branch and every tropical/eff_cap restriction identically.
struct SharedTargetPairDags {
    int rc_o = 0;
    u64 genbutsu_mask = 0ULL;
    u64 req_eff_mask = 0ULL;
    u64 gp_mask = 0ULL;
    int n_target = 0;
    int perm[4] = {0, 1, 2, 3};
    std::array<u8, kTileFaces> avail_clamped{};
    std::array<TargetPairDag, 4> dags{};
    FlatPairMap pair_map{};
    bool valid = false;

    void build(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o_in,
        const u8 avail34[kTileFaces],
        u64 g_mask_in,
        u64 req_mask_in
    ) {
        valid = false;
        rc_o = rc_o_in;
        genbutsu_mask = g_mask_in & kMask34;
        req_eff_mask = (req_mask_in & kMask34) & ~genbutsu_mask;
        gp_mask = genbutsu_mask | req_eff_mask;
        n_target = 0;
        if (avail34 == nullptr || req_eff_mask == 0ULL ||
            !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o_in)) {
            return;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            avail_clamped[static_cast<std::size_t>(t)] = (avail34[t] > 4U) ? 4U : avail34[t];
        }
        for (int g = 0; g < 4; ++g) {
            if (group_mask(req_eff_mask, g) != 0U) {
                perm[n_target++] = g;
            }
        }
        int fill = n_target;
        for (int g = 0; g < 4; ++g) {
            if (group_mask(req_eff_mask, g) == 0U) {
                perm[fill++] = g;
            }
        }
        for (int pos = 0; pos < n_target; ++pos) {
            const int g = perm[pos];
            const int f_off = group_face_offset(g);
            dags[static_cast<std::size_t>(pos)].build(
                aut,
                g,
                avail_clamped.data() + f_off,
                group_mask(genbutsu_mask, g),
                group_mask(gp_mask, g),
                rc_o,
                pair_map
            );
        }
        valid = true;
    }
};

// Exact upper bound (capped at 3) on achievable total dora across all rc_o-tile hands drawn
// from supply with d_meld exposed dora and eff_red_mask3 unseen red-5 flags.
inline int max_possible_dora(
    int rc_o,
    const u8 supply[kTileFaces],
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 eff_red_mask3
) noexcept {
    if (d_meld >= 3U) {
        return 3;
    }
    int cnt_ge3 = 0;
    int cnt_2 = 0;
    int cnt_1 = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const int c = (supply[f] > 4U) ? 4 : static_cast<int>(supply[f]);
        if (c <= 0) {
            continue;
        }
        const int dm = static_cast<int>(dora_mult34[static_cast<std::size_t>(f)]);
        const int rsuit = red_suit_of_face(f);
        const bool has_red =
            (rsuit >= 0) && (((eff_red_mask3 >> static_cast<unsigned>(rsuit)) & 1U) != 0U);
        const int n_plain = has_red ? (c - 1) : c;
        if (n_plain > 0) {
            if (dm >= 3) {
                cnt_ge3 += n_plain;
            } else if (dm == 2) {
                cnt_2 += n_plain;
            } else if (dm == 1) {
                cnt_1 += n_plain;
            }
        }
        if (has_red) {
            const int dr = dm + 1;
            if (dr >= 3) {
                ++cnt_ge3;
            } else if (dr == 2) {
                ++cnt_2;
            } else if (dr == 1) {
                ++cnt_1;
            }
        }
    }
    int rem = rc_o;
    int tot = static_cast<int>(d_meld);
    if (cnt_ge3 > 0 && rem > 0) {
        return 3;
    }
    const int take2 = (cnt_2 < rem) ? cnt_2 : rem;
    tot += 2 * take2;
    rem -= take2;
    if (tot >= 3) {
        return 3;
    }
    const int take1 = (cnt_1 < rem) ? cnt_1 : rem;
    tot += take1;
    return (tot >= 3) ? 3 : tot;
}

// Non-owning view of unrescaled 4-dora forward buffers exported by MarkedDoraWorkspace
// (when delta_red == 0) so MarkedWaitPartitionWorkspace can recover exact scalar forward
// buffers via d=0..3 marginalization with zero duplicate suit/Pair-DAG forward passes.
struct DoraScalarForwardExport {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    u64 genbutsu_mask = 0ULL;
    u64 req_eff_mask = 0ULL;
    double log_scale_base = 0.0;
    const TargetPairDag* external_dags = nullptr;
    int n_target = 0;
    bool nontarget_uses_fast[4] = {};
    std::array<u8, kTileFaces> avail_clamped{};
    std::array<double, kTileFaces> theta{};
    const u8* eff_cap = nullptr;
    const double (*w0)[5] = nullptr;
    const double (*w1)[5] = nullptr;
    const DoraVec* nontarget_f[4] = {};
    const DoraVec* target_fwd_dora[4] = {};
    u32 target_n_states[4] = {};
};

inline constexpr std::size_t kGroupDpStride =
    static_cast<std::size_t>(kMarkedNumLiveAgg) * static_cast<std::size_t>(kMaxConcealed + 1);

// Evaluates the 4-group Standard U Chiitoitsu inter-group DP from 4 per-group terminal slices.
inline double eval_group_dp_from_terms(
    const MarkedGenbutsuAutomaton& aut,
    const double* const z_terms[4],
    int rc_o,
    bool allow_chii,
    double* out_group_dp
) noexcept {
    constexpr std::size_t kTCols = static_cast<std::size_t>(kMaxConcealed + 1);
    auto gdp_at = [&](int g, int agg, int t) noexcept -> double& {
        return out_group_dp
            [static_cast<std::size_t>(g) * kGroupDpStride + static_cast<std::size_t>(agg) * kTCols +
             static_cast<std::size_t>(t)];
    };
    std::memset(out_group_dp, 0, sizeof(double) * 5U * kGroupDpStride);
    const int cmode = allow_chii ? 1 : 0;
    gdp_at(0, allow_chii ? 0 : 3, 0) = 1.0;

    for (int g = 0; g < 4; ++g) {
        const double* const z_g = z_terms[g];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o];

        u8 active_q[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > 0.0) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            return 0.0;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o; ++t) {
                const double base = gdp_at(g, static_cast<int>(agg), t);
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        gdp_at(g + 1, static_cast<int>(nagg), nt) += base * z_g[q];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii)) {
            z_sc += gdp_at(4, static_cast<int>(agg), rc_o);
        }
    }
    return z_sc;
}

// Fast 2-row ping-pong version of eval_group_dp_from_terms when intermediate layers are not needed.
inline double eval_group_dp_scalar_only(
    const MarkedGenbutsuAutomaton& aut,
    const double* const z_terms[4],
    int rc_o,
    bool allow_chii
) noexcept {
    double dp[2][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
    const int cmode = allow_chii ? 1 : 0;
    dp[0][allow_chii ? 0U : 3U][0] = 1.0;

    for (int g = 0; g < 4; ++g) {
        const auto cur = static_cast<std::size_t>(g & 1);
        const auto nxt = static_cast<std::size_t>((g + 1) & 1);
        std::memset(dp[nxt], 0, sizeof(dp[nxt]));

        const double* const z_g = z_terms[g];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o];

        u8 active_q[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > 0.0) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            return 0.0;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o; ++t) {
                const double base = dp[cur][agg][t];
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        dp[nxt][nagg][nt] += base * z_g[q];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii)) {
            z_sc += dp[0][agg][rc_o];
        }
    }
    return z_sc;
}

// Computes exact Kokushi weights for all 157 shapes under base genbutsu mask G.
inline double compute_kokushi_weights_base(
    const u8 eff_cap[kTileFaces],
    const double b_pow[kTileFaces][5],
    u64 g_mask,
    double out_koku_w[kKokushiShapes]
) noexcept {
    std::memset(out_koku_w, 0, sizeof(double) * kKokushiShapes);
    int zero_cnt = 0;
    int missing_idx = -1;
    double w1[13] = {};
    for (int i = 0; i < 13; ++i) {
        const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
        if (eff_cap[f] == 0U || b_pow[f][1] <= 0.0) {
            ++zero_cnt;
            missing_idx = i;
        } else {
            w1[i] = b_pow[f][1];
        }
    }
    if (zero_cnt >= 2) {
        return 0.0;
    }

    double total = 0.0;
    if (zero_cnt == 1) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(missing_idx)];
        if (((g_mask >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            return 0.0;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        for (int p = 0; p < 13; ++p) {
            if (p == missing_idx) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap[pf] >= 2U && b_pow[pf][2] > 0.0) {
                const int p_slot = (p < missing_idx) ? p : (p - 1);
                const double w = pref[p] * suff[p + 1] * b_pow[pf][2];
                out_koku_w[1 + missing_idx * 12 + p_slot] = w;
                total += w;
            }
        }
        return total;
    }

    if ((g_mask & kOrphanBitMask) == 0ULL) {
        double prod_all = 1.0;
        for (int i = 0; i < 13; ++i) {
            prod_all *= w1[i];
        }
        out_koku_w[0] = prod_all;
        total += prod_all;
    }

    for (int m = 0; m < 13; ++m) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
        if (((g_mask >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            continue;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == m) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == m) ? 1.0 : w1[i]);
        }
        int p_slot = 0;
        for (int p = 0; p < 13; ++p) {
            if (p == m) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap[pf] >= 2U && b_pow[pf][2] > 0.0) {
                const double w = pref[p] * suff[p + 1] * b_pow[pf][2];
                out_koku_w[1 + m * 12 + p_slot] = w;
                total += w;
            }
            ++p_slot;
        }
    }
    return total;
}

inline void accumulate_kokushi_marginals(
    const double koku_w[kKokushiShapes],
    double inv_z,
    double out_e_cnt[kTileFaces]
) noexcept {
    double koku_e[13] = {};
    const double q0 = koku_w[0] * inv_z;
    if (q0 > 0.0) {
        for (int i = 0; i < 13; ++i) {
            koku_e[i] += q0;
        }
    }
    for (int m = 0; m < 13; ++m) {
        double row_sum = 0.0;
        for (int p_slot = 0; p_slot < 12; ++p_slot) {
            const double q_mp = koku_w[1 + m * 12 + p_slot] * inv_z;
            if (q_mp == 0.0) {
                continue;
            }
            const int p = (p_slot < m) ? p_slot : (p_slot + 1);
            row_sum += q_mp;
            koku_e[p] += q_mp;
        }
        if (row_sum > 0.0) {
            for (int i = 0; i < 13; ++i) {
                if (i != m) {
                    koku_e[i] += row_sum;
                }
            }
        }
    }
    for (int i = 0; i < 13; ++i) {
        out_e_cnt[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
    }
}

inline void sample_kokushi_from_weights(
    const double koku_w[kKokushiShapes],
    double z_koku,
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) noexcept {
    std::memset(out_h34, 0, kTileFaces);
    const int chosen = hydra3::v8_dfa::detail::sample_discrete(koku_w, kKokushiShapes, z_koku, rng);
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(koku_w[chosen]) - std::log(z_koku);
    }
    if (chosen == 0) {
        for (int i = 0; i < 13; ++i) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
        }
        return;
    }
    const int idx = chosen - 1;
    const int m = idx / 12;
    const int p_slot = idx % 12;
    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
    for (int i = 0; i < 13; ++i) {
        if (i != m) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = (i == p) ? 2U : 1U;
        }
    }
}

inline double dora_pred_sum(const DoraVec& fp, int cur_dg, int del) noexcept {
    if (cur_dg < 3) {
        return (del <= cur_dg) ? fp[static_cast<std::size_t>(cur_dg - del)] : 0.0;
    }
    if (del == 0) {
        return fp[3];
    }
    if (del == 1) {
        return fp[2] + fp[3];
    }
    if (del == 2) {
        return fp[1] + fp[2] + fp[3];
    }
    return fp[0] + fp[1] + fp[2] + fp[3];
}

// 4-state saturating dora forward DP over a single MarkedLayeredDfaTable.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void forward_dora_table(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    u16 group_g_mask,
    int rc_o,
    DoraVec* f_buf
) noexcept {
    f_buf[0] = DoraVec{{1.0, 0.0, 0.0, 0.0}};
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        auto* const curr = f_buf + curr_off;
        std::fill_n(curr, static_cast<std::size_t>(curr_end), DoraVec{{0.0, 0.0, 0.0, 0.0}});
        const auto* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(eff_cap[r]);
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);
        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);

        for (u16 u = 0U; u < prev_end; ++u) {
            const double fu0 = prev[u][0];
            const double fu1 = prev[u][1];
            const double fu2 = prev[u][2];
            const double fu3 = prev[u][3];
            if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                continue;
            }
            const double s23 = fu2 + fu3;
            const double s123 = fu1 + s23;
            const double s0123 = fu0 + s123;
            alignas(32) const double sh[4][4] = {
                {fu0, fu1, fu2, fu3},
                {0.0, fu0, fu1, s23},
                {0.0, 0.0, fu0, s123},
                {0.0, 0.0, 0.0, s0123},
            };
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u16* const row = tbl.fwd[prev_off + u][g];
            for (int c = 0; c <= cmax; ++c) {
                const u16 v = row[c];
                if (v == kMarkedDeadState) {
                    continue;
                }
                double* const dst = curr[v].data();
                const double wt0 = w0_r[c];
                if (wt0 > 0.0) {
                    assert(std::isfinite(wt0));
                    const double* const sv = sh[d0_r[c]];
                    for (int d = 0; d < kNumDoraStates; ++d) {
                        dst[d] += sv[d] * wt0;
                    }
                }
                if (has_w1) {
                    const double wt1 = w1_r[c];
                    if (wt1 > 0.0) {
                        assert(std::isfinite(wt1));
                        const double* const sv = sh[d1_r[c]];
                        for (int d = 0; d < kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt1;
                        }
                    }
                }
            }
        }
    }
}

// 2-stage reverse sampling from a 4-state saturating dora forward buffer for a non-target group.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void reverse_sample_dora_table(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    int group_id,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    const DoraVec* f_buf,
    u16 group_g_mask,
    u8 term_id,
    int init_grp_dora,
    u64& rng,
    u8* out_counts,
    u8& out_red_mask3,
    double* out_log_q_fb
) noexcept {
    u16 v = static_cast<u16>(term_id);
    int cur_dg = init_grp_dora;

    for (int r = kLayers - 1; r >= 0; --r) {
        const auto* const prev = f_buf + tbl.layer_off[r];
        const u8 cap = eff_cap[r];
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
        const u16 base = tbl.rev_layer_off[r][g];
        const u16 e_beg = tbl.rev_offsets[base + v];
        const u16 e_end = tbl.rev_offsets[base + v + 1U];

        double edge_w[kMarkedMaxRevInDeg] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 ei = e_beg; ei < e_end; ++ei) {
            const u16 pe = tbl.rev_edges[ei];
            const u8 ec = hydra3::v8_joint_dfa::detail::unpack_marked_rev_count(pe);
            if (ec > cap) {
                break;
            }
            const u16 ep = hydra3::v8_joint_dfa::detail::unpack_marked_rev_prev(pe);
            const auto& fp = prev[ep];
            double w_edge = 0.0;
            const double wt0 = w0_r[ec];
            if (wt0 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d0_r[ec])) * wt0;
            }
            const double wt1 = w1_r[ec];
            if (wt1 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d1_r[ec])) * wt1;
            }
            edge_w[n_cand++] = w_edge;
            total_in += w_edge;
        }

        const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
        const u16 chosen = tbl.rev_edges[e_beg + static_cast<u16>(ci)];
        const u8 ec = hydra3::v8_joint_dfa::detail::unpack_marked_rev_count(chosen);
        const u16 ep = hydra3::v8_joint_dfa::detail::unpack_marked_rev_prev(chosen);
        const auto& fp = prev[ep];

        double sub_w[8] = {};
        int sub_red[8] = {};
        int sub_dp[8] = {};
        int n_sub = 0;
        double sub_tot = 0.0;
        const double wt0 = w0_r[ec];
        if (wt0 > 0.0) {
            const int del = static_cast<int>(d0_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt0;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 0;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }
        const double wt1 = w1_r[ec];
        if (wt1 > 0.0) {
            const int del = static_cast<int>(d1_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt1;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 1;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }

        const int si = hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
        out_counts[r] = ec;
        if (sub_red[si] != 0) {
            assert(group_id < 3 && r == 4);
            out_red_mask3 =
                static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(group_id)));
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(sub_w[si]) - std::log(total_in);
        }
        v = ep;
        cur_dg = sub_dp[si];
    }
}

// 4-state saturating dora forward DP over the L1-resident UnifiedTenpaiAutomaton
// LayeredDfaTable for non-target groups with zero genbutsu bits.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void forward_dora_fast_table(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    int rc_o,
    DoraVec* f_buf
) noexcept {
    f_buf[0] = DoraVec{{1.0, 0.0, 0.0, 0.0}};
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        auto* const curr = f_buf + curr_off;
        std::fill_n(curr, static_cast<std::size_t>(curr_end), DoraVec{{0.0, 0.0, 0.0, 0.0}});
        const auto* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(eff_cap[r]);
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);

        for (u16 u = 0U; u < prev_end; ++u) {
            const double fu0 = prev[u][0];
            const double fu1 = prev[u][1];
            const double fu2 = prev[u][2];
            const double fu3 = prev[u][3];
            if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                continue;
            }
            const double s23 = fu2 + fu3;
            const double s123 = fu1 + s23;
            const double s0123 = fu0 + s123;
            alignas(32) const double sh[4][4] = {
                {fu0, fu1, fu2, fu3},
                {0.0, fu0, fu1, s23},
                {0.0, 0.0, fu0, s123},
                {0.0, 0.0, 0.0, s0123},
            };
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[prev_off + u];
            for (int c = 0; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v == hydra3::v8_dfa::kDeadState) {
                    continue;
                }
                double* const dst = curr[v].data();
                const double wt0 = w0_r[c];
                if (wt0 > 0.0) {
                    assert(std::isfinite(wt0));
                    const double* const sv = sh[d0_r[c]];
                    for (int d = 0; d < kNumDoraStates; ++d) {
                        dst[d] += sv[d] * wt0;
                    }
                }
                if (has_w1) {
                    const double wt1 = w1_r[c];
                    if (wt1 > 0.0) {
                        assert(std::isfinite(wt1));
                        const double* const sv = sh[d1_r[c]];
                        for (int d = 0; d < kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt1;
                        }
                    }
                }
            }
        }
    }
}

// 2-stage reverse sampling from a 4-state saturating dora forward buffer over the
// L1-resident UnifiedTenpaiAutomaton LayeredDfaTable.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void reverse_sample_dora_fast_table(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    int group_id,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    const DoraVec* f_buf,
    u8 term_id,
    int init_grp_dora,
    u64& rng,
    u8* out_counts,
    u8& out_red_mask3,
    double* out_log_q_fb
) noexcept {
    u8 v = term_id;
    int cur_dg = init_grp_dora;

    for (int r = kLayers - 1; r >= 0; --r) {
        const auto* const prev = f_buf + tbl.layer_off[r];
        const u8 cap = eff_cap[r];
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const u16 base = tbl.rev_layer_off[r];
        const u16 e_beg = tbl.rev_offsets[base + v];
        const u16 e_end = tbl.rev_offsets[base + v + 1U];

        double edge_w[hydra3::v8_dfa::kMaxRevInDeg] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 ei = e_beg; ei < e_end; ++ei) {
            const hydra3::v8_dfa::RevEdge e = tbl.rev_edges[ei];
            if (e.count > cap) {
                break;
            }
            const auto& fp = prev[e.prev];
            double w_edge = 0.0;
            const double wt0 = w0_r[e.count];
            if (wt0 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d0_r[e.count])) * wt0;
            }
            const double wt1 = w1_r[e.count];
            if (wt1 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d1_r[e.count])) * wt1;
            }
            edge_w[n_cand++] = w_edge;
            total_in += w_edge;
        }

        const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
        const hydra3::v8_dfa::RevEdge chosen = tbl.rev_edges[e_beg + static_cast<u16>(ci)];
        const u8 ec = chosen.count;
        const u8 ep = chosen.prev;
        const auto& fp = prev[ep];

        double sub_w[8] = {};
        int sub_red[8] = {};
        int sub_dp[8] = {};
        int n_sub = 0;
        double sub_tot = 0.0;
        const double wt0 = w0_r[ec];
        if (wt0 > 0.0) {
            const int del = static_cast<int>(d0_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt0;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 0;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }
        const double wt1 = w1_r[ec];
        if (wt1 > 0.0) {
            const int del = static_cast<int>(d1_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt1;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 1;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }

        const int si = hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
        out_counts[r] = ec;
        if (sub_red[si] != 0) {
            assert(group_id < 3 && r == 4);
            out_red_mask3 =
                static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(group_id)));
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(sub_w[si]) - std::log(total_in);
        }
        v = ep;
        cur_dg = sub_dp[si];
    }
}

}  // namespace detail_v8_mwd

struct TwoActionFourCellResult {
    double log_scale = 0.0;
    double z_00 = 0.0;
    double z_10 = 0.0;
    double z_01 = 0.0;
    double z_11 = 0.0;
    double z_fn_gn = 0.0;
    double z_fp_gn = 0.0;
    double z_fn_gp = 0.0;
    double z_fp_gp = 0.0;
    double p_fn_gn = 0.0;
    double p_fp_gn = 0.0;
    double p_fn_gp = 0.0;
    double p_fp_gp = 0.0;
    bool valid = false;
};

class MarkedWaitPartitionWorkspace {
public:
    bool prepare_forced_wait_for_mis(
        const MarkedGenbutsuAutomaton& aut,
        const UnifiedTenpaiDfa& fast_dfa,
        const detail_v8_mwd::SharedTargetPairDags& shared_dags,
        const detail_v8_mwd::DoraScalarForwardExport* dora_export,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    ) {
        reset_state();
        if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
            return false;
        }
        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chii;
        allow_koku_ = (rc_o == 13) && allow_koku;
        include_copy_mult_ = include_copy_mult;
        genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
        req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
        gp_mask_ = genbutsu_mask_ | req_eff_mask_;
        fast_dfa_ = &fast_dfa;
        forced_prepared_ = true;
        prepared_for_mis_ = true;

        if (req_eff_mask_ == 0ULL) {
            has_forced_ = false;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }

        double max_lb = detail_v8_mwd::kNegInf;
        min_lb_ = detail_v8_mwd::kPosInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            const double th = theta[static_cast<std::size_t>(t)];
            if (cap > 0U && std::isfinite(th)) {
                orig_cap_[t] = cap;
                lb_[t] = th;
                min_lb_ = (th < min_lb_) ? th : min_lb_;
                max_lb = (th > max_lb) ? th : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap_[t] = 0U;
                lb_[t] = detail_v8_mwd::kNegInf;
            }
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
            forced_prepared_ = false;
            prepared_for_mis_ = false;
            return false;
        }

        bool dags_match = shared_dags.valid && shared_dags.rc_o == rc_o_ &&
            shared_dags.genbutsu_mask == genbutsu_mask_ &&
            shared_dags.req_eff_mask == req_eff_mask_;
        if (dags_match) {
            for (int t = 0; t < kTileFaces; ++t) {
                if (avail_clamped_[t] > shared_dags.avail_clamped[static_cast<std::size_t>(t)]) {
                    dags_match = false;
                    break;
                }
            }
        }
        if (dags_match) {
            external_dags_ = shared_dags.dags.data();
            n_target_ = shared_dags.n_target;
            std::memcpy(perm_, shared_dags.perm, sizeof(perm_));
        } else {
            external_dags_ = nullptr;
            n_target_ = 0;
            for (int g = 0; g < 4; ++g) {
                if (detail_v8_mwd::group_mask(req_eff_mask_, g) != 0U) {
                    perm_[n_target_++] = g;
                }
            }
            int fill = n_target_;
            for (int g = 0; g < 4; ++g) {
                if (detail_v8_mwd::group_mask(req_eff_mask_, g) == 0U) {
                    perm_[fill++] = g;
                }
            }
        }
        assert(n_target_ >= 1);

        nontarget_uses_fast_.fill(false);
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            nontarget_uses_fast_[static_cast<std::size_t>(g)] =
                (detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
        }

        if (suit_f_base_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
            suit_f_base_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
        }

        same_lb_ = (min_lb_ == max_lb);
        if (same_lb_) {
            log_scale_base_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb_);
            log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }
        log_scale_forced_ = log_scale_base_;
        forced_rescaled_ = false;

        const bool can_reuse_dora = (dora_export != nullptr) && dora_export->valid &&
            dora_export->rc_o == rc_o_ && dora_export->include_copy_mult == include_copy_mult_ &&
            dora_export->genbutsu_mask == genbutsu_mask_ &&
            dora_export->req_eff_mask == req_eff_mask_ && external_dags_ != nullptr &&
            dora_export->external_dags == external_dags_ && dora_export->n_target == n_target_ &&
            dora_export->log_scale_base == log_scale_base_ &&
            std::memcmp(dora_export->avail_clamped.data(), avail_clamped_, kTileFaces) == 0 &&
            std::memcmp(dora_export->theta.data(), theta.data(), sizeof(double) * kTileFaces) == 0;

        if (can_reuse_dora) {
            for (int t = 0; t < kTileFaces; ++t) {
                eff_cap_forced_[t] = dora_export->eff_cap[t];
                for (int c = 0; c <= 4; ++c) {
                    b_pow_forced_[t][c] = dora_export->w0[t][c] + dora_export->w1[t][c];
                }
            }
            for (int pos = n_target_; pos < 4; ++pos) {
                const int g = perm_[pos];
                const bool is_fast = dora_export->nontarget_uses_fast[static_cast<std::size_t>(g)];
                nontarget_uses_fast_[static_cast<std::size_t>(g)] = is_fast;
                const auto* const src = dora_export->nontarget_f[static_cast<std::size_t>(g)];
                double* const dst = (g < 3) ? suit_f_base_ptr(g) : hon_f_base_;
                const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
                for (int r = 0; r <= n_layers; ++r) {
                    const u16 off = is_fast
                        ? ((g < 3) ? fast_dfa_->suit().layer_off[r]
                                   : fast_dfa_->honor().layer_off[r])
                        : ((g < 3) ? aut.suit().layer_off[r] : aut.honor().layer_off[r]);
                    const u16 end = is_fast ? ((g < 3) ? fast_dfa_->suit().layer_tot_end[r][rc_o_]
                                                       : fast_dfa_->honor().layer_tot_end[r][rc_o_])
                                            : ((g < 3) ? aut.suit().layer_tot_end[r][rc_o_]
                                                       : aut.honor().layer_tot_end[r][rc_o_]);
                    for (u16 u = 0U; u < end; ++u) {
                        const auto& v = src[off + u];
                        dst[off + u] = v[0] + v[1] + v[2] + v[3];
                    }
                }
            }
            for (int pos = 0; pos < n_target_; ++pos) {
                const u32 ns = dora_export->target_n_states[static_cast<std::size_t>(pos)];
                assert(ns == active_dag(pos).num_states());
                auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
                if (fw.size() < ns) {
                    fw.resize(ns, 0.0);
                }
                const auto* const src = dora_export->target_fwd_dora[static_cast<std::size_t>(pos)];
                for (u32 ui = 0U; ui < ns; ++ui) {
                    const auto& v = src[ui];
                    fw[ui] = v[0] + v[1] + v[2] + v[3];
                }
            }
            run_forced_bwd_from_forward(aut, false);
        } else {
            const bool weights_ok = build_scaled_weights(
                orig_cap_,
                log_scale_base_,
                same_lb_,
                eff_cap_forced_,
                b_pow_forced_
            );
            if (weights_ok) {
                for (int pos = n_target_; pos < 4; ++pos) {
                    const int g = perm_[pos];
                    const int f_off = detail_v8_mwd::group_face_offset(g);
                    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                        if (g < 3) {
                            fast_dfa_->suit().forward_dp(
                                eff_cap_forced_ + f_off,
                                b_pow_forced_ + f_off,
                                rc_o_,
                                suit_f_base_ptr(g)
                            );
                        } else {
                            fast_dfa_->honor().forward_dp(
                                eff_cap_forced_ + f_off,
                                b_pow_forced_ + f_off,
                                rc_o_,
                                hon_f_base_
                            );
                        }
                    } else {
                        const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                        if (g < 3) {
                            aut.suit().forward_dp(
                                eff_cap_forced_ + f_off,
                                b_pow_forced_ + f_off,
                                gm,
                                rc_o_,
                                suit_f_base_ptr(g)
                            );
                        } else {
                            aut.honor().forward_dp(
                                eff_cap_forced_ + f_off,
                                b_pow_forced_ + f_off,
                                gm,
                                rc_o_,
                                hon_f_base_
                            );
                        }
                    }
                }
                run_forced_forward_and_bwd(aut, false);
            } else {
                z_forced_hat_ = detail_v8_mwd::kPosInf;
            }
        }

        const bool provably_empty =
            (z_forced_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
        const bool needs_forced_tropical = !provably_empty &&
            (!std::isfinite(z_forced_hat_) || z_forced_hat_ < 1.0e-100 || z_forced_hat_ > 1.0e+100);
        if (needs_forced_tropical) {
            u8 usable_cap_f[kTileFaces] = {};
            double max_log_w_f = detail_v8_mwd::kNegInf;
            if (!run_forced_tropical_max_dp(aut, usable_cap_f, max_log_w_f)) {
                has_forced_ = false;
                z_sc_forced_hat_ = 0.0;
                z_koku_forced_hat_ = 0.0;
                z_forced_hat_ = 0.0;
                log_z_forced_ = detail_v8_mwd::kNegInf;
                prob_forced_ = 0.0;
                return true;
            }
            log_scale_forced_ = max_log_w_f / static_cast<double>(rc_o_);
            if (!build_scaled_weights(
                    usable_cap_f,
                    log_scale_forced_,
                    false,
                    eff_cap_forced_,
                    b_pow_forced_
                )) {
                has_forced_ = false;
                z_sc_forced_hat_ = 0.0;
                z_koku_forced_hat_ = 0.0;
                z_forced_hat_ = 0.0;
                log_z_forced_ = detail_v8_mwd::kNegInf;
                prob_forced_ = 0.0;
                return true;
            }
            forced_rescaled_ = true;
            run_forced_forward_and_bwd(aut, true);
        }

        if (z_forced_hat_ > 0.0 && std::isfinite(z_forced_hat_)) {
            const double lzf_hat = std::log(z_forced_hat_);
            const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
            if (std::isfinite(lzf)) {
                log_z_forced_hat_ = lzf_hat;
                log_z_forced_ = lzf;
                prob_forced_ = 0.0;
                has_forced_ = true;
                return true;
            }
        }

        has_forced_ = false;
        z_sc_forced_hat_ = 0.0;
        z_koku_forced_hat_ = 0.0;
        z_forced_hat_ = 0.0;
        log_z_forced_ = detail_v8_mwd::kNegInf;
        prob_forced_ = 0.0;
        return true;
    }

    bool prepare_forced_wait(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    ) {
        reset_state();
        if (!prepare_base_impl(
                aut,
                rc_o,
                avail34,
                theta,
                genbutsu_mask,
                allow_chii,
                allow_koku,
                include_copy_mult,
                true
            )) {
            return false;
        }

        const u64 req_eff = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
        req_eff_mask_ = req_eff;
        gp_mask_ = genbutsu_mask_ | req_eff;
        forced_prepared_ = true;
        prepared_for_mis_ = false;

        if (req_eff == 0ULL) {
            has_forced_ = false;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }

        n_target_ = 0;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff, g) != 0U) {
                perm_[n_target_++] = g;
            }
        }
        int fill = n_target_;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff, g) == 0U) {
                perm_[fill++] = g;
            }
        }
        assert(n_target_ >= 1 && fill == 4);

        log_scale_forced_ = log_scale_base_;
        forced_rescaled_ = false;
        std::memcpy(eff_cap_forced_, eff_cap_base_, sizeof(eff_cap_forced_));
        std::memcpy(b_pow_forced_, b_pow_base_, sizeof(b_pow_forced_));
        run_forced_forward_and_bwd(aut, false);

        const bool provably_empty =
            (z_forced_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
        const bool needs_forced_tropical = !provably_empty &&
            (!std::isfinite(z_forced_hat_) || z_forced_hat_ < 1.0e-100 || z_forced_hat_ > 1.0e+100);
        if (needs_forced_tropical) {
            u8 usable_cap_f[kTileFaces] = {};
            double max_log_w_f = detail_v8_mwd::kNegInf;
            if (!run_forced_tropical_max_dp(aut, usable_cap_f, max_log_w_f)) {
                has_forced_ = false;
                z_sc_forced_hat_ = 0.0;
                z_koku_forced_hat_ = 0.0;
                z_forced_hat_ = 0.0;
                log_z_forced_ = detail_v8_mwd::kNegInf;
                prob_forced_ = 0.0;
                return true;
            }
            log_scale_forced_ = max_log_w_f / static_cast<double>(rc_o_);
            if (!build_scaled_weights(
                    usable_cap_f,
                    log_scale_forced_,
                    false,
                    eff_cap_forced_,
                    b_pow_forced_
                )) {
                has_forced_ = false;
                z_sc_forced_hat_ = 0.0;
                z_koku_forced_hat_ = 0.0;
                z_forced_hat_ = 0.0;
                log_z_forced_ = detail_v8_mwd::kNegInf;
                prob_forced_ = 0.0;
                return true;
            }
            forced_rescaled_ = true;
            run_forced_forward_and_bwd(aut, true);
        }

        if (z_forced_hat_ > 0.0 && std::isfinite(z_forced_hat_)) {
            const double lzf_hat = std::log(z_forced_hat_);
            const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
            if (std::isfinite(lzf)) {
                log_z_forced_hat_ = lzf_hat;
                log_z_forced_ = lzf;
                if (!forced_rescaled_) {
                    prob_forced_ = detail_v8_mwd::clamp_prob01(z_forced_hat_ / z_base_total_hat_);
                } else {
                    prob_forced_ = detail_v8_mwd::clamp_prob01(std::exp(lzf - log_z_base_));
                }
                has_forced_ = true;
                return true;
            }
        }

        has_forced_ = false;
        z_sc_forced_hat_ = 0.0;
        z_koku_forced_hat_ = 0.0;
        z_forced_hat_ = 0.0;
        log_z_forced_ = detail_v8_mwd::kNegInf;
        prob_forced_ = 0.0;
        return true;
    }

    bool compute_two_action_4cell(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        int face_f,
        int face_g,
        TwoActionFourCellResult& out,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true
    ) {
        out = TwoActionFourCellResult{};
        reset_state();
        if (face_f < 0 || face_f >= kTileFaces || face_g < 0 || face_g >= kTileFaces) {
            return false;
        }
        if (!prepare_base_impl(
                aut,
                rc_o,
                avail34,
                theta,
                genbutsu_mask,
                allow_chii,
                allow_koku,
                include_copy_mult,
                false
            )) {
            return false;
        }

        const u64 bit_f = 1ULL << static_cast<unsigned>(face_f);
        const u64 bit_g = 1ULL << static_cast<unsigned>(face_g);
        const bool f_in_g = (genbutsu_mask_ & bit_f) != 0ULL;
        const bool g_in_g = (genbutsu_mask_ & bit_g) != 0ULL;
        const bool same_fg = (face_f == face_g);
        const int grp_f = detail_v8_mwd::face_to_group(face_f);
        const int grp_g = detail_v8_mwd::face_to_group(face_g);

        double k_fn_gn = 0.0;
        double k_fp_gn = 0.0;
        double k_fn_gp = 0.0;
        double k_fp_gp = 0.0;
        if (allow_koku_ && z_koku_base_hat_ > 0.0) {
            if (koku_w_base_[0] > 0.0) {
                const bool wf = (kOrphanBitMask & bit_f) != 0ULL;
                const bool wg = (kOrphanBitMask & bit_g) != 0ULL;
                if (!wf && !wg) {
                    k_fn_gn += koku_w_base_[0];
                } else if (wf && !wg) {
                    k_fp_gn += koku_w_base_[0];
                } else if (!wf && wg) {
                    k_fn_gp += koku_w_base_[0];
                } else {
                    k_fp_gp += koku_w_base_[0];
                }
            }
            for (int m = 0; m < 13; ++m) {
                const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                const u64 wm = 1ULL << static_cast<unsigned>(mf);
                double row_w = 0.0;
                for (int p_slot = 0; p_slot < 12; ++p_slot) {
                    row_w += koku_w_base_[1 + m * 12 + p_slot];
                }
                if (row_w == 0.0) {
                    continue;
                }
                const bool wf = (wm & bit_f) != 0ULL;
                const bool wg = (wm & bit_g) != 0ULL;
                if (!wf && !wg) {
                    k_fn_gn += row_w;
                } else if (wf && !wg) {
                    k_fp_gn += row_w;
                } else if (!wf && wg) {
                    k_fn_gp += row_w;
                } else {
                    k_fp_gp += row_w;
                }
            }
        }
        const double k_11 = k_fn_gn;
        const double k_10 = k_fn_gn + k_fn_gp;
        const double k_01 = k_fn_gn + k_fp_gn;
        const double k_00 = k_fn_gn + k_fp_gn + k_fn_gp + k_fp_gp;

        const double* base_terms[4] = {
            suit_f_base_ptr(0) + aut.suit().layer_off[kSuitRanks],
            suit_f_base_ptr(1) + aut.suit().layer_off[kSuitRanks],
            suit_f_base_ptr(2) + aut.suit().layer_off[kSuitRanks],
            hon_f_base_ + aut.honor().layer_off[kHonorFaces],
        };

        double z_alt_f[kMarkedSuitTermCap] = {};
        double z_alt_g[kMarkedSuitTermCap] = {};
        double z_alt_fg[kMarkedSuitTermCap] = {};

        const double z_sc_00 = z_sc_base_hat_;
        double z_sc_10 = z_sc_00;
        if (!f_in_g && z_sc_00 > 0.0) {
            run_single_group_terms(aut, grp_f, genbutsu_mask_ | bit_f, z_alt_f);
            const double* terms10[4] = {
                base_terms[0],
                base_terms[1],
                base_terms[2],
                base_terms[3],
            };
            terms10[grp_f] = z_alt_f;
            z_sc_10 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms10, rc_o_, allow_chii_);
        }

        double z_sc_01 = z_sc_00;
        if (same_fg) {
            z_sc_01 = z_sc_10;
        } else if (!g_in_g && z_sc_00 > 0.0) {
            run_single_group_terms(aut, grp_g, genbutsu_mask_ | bit_g, z_alt_g);
            const double* terms01[4] = {
                base_terms[0],
                base_terms[1],
                base_terms[2],
                base_terms[3],
            };
            terms01[grp_g] = z_alt_g;
            z_sc_01 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms01, rc_o_, allow_chii_);
        }

        double z_sc_11 = 0.0;
        if (z_sc_00 == 0.0) {
            z_sc_11 = 0.0;
        } else if (f_in_g) {
            z_sc_11 = z_sc_01;
        } else if (g_in_g || same_fg) {
            z_sc_11 = z_sc_10;
        } else if (grp_f != grp_g) {
            const double* terms11[4] = {
                base_terms[0],
                base_terms[1],
                base_terms[2],
                base_terms[3],
            };
            terms11[grp_f] = z_alt_f;
            terms11[grp_g] = z_alt_g;
            z_sc_11 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms11, rc_o_, allow_chii_);
        } else {
            run_single_group_terms(aut, grp_f, genbutsu_mask_ | bit_f | bit_g, z_alt_fg);
            const double* terms11[4] = {
                base_terms[0],
                base_terms[1],
                base_terms[2],
                base_terms[3],
            };
            terms11[grp_f] = z_alt_fg;
            z_sc_11 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms11, rc_o_, allow_chii_);
        }

        const double sc_fn_gn = (z_sc_11 > 0.0) ? z_sc_11 : 0.0;
        const double sc_fp_gn = (f_in_g || same_fg) ? 0.0 : std::max(0.0, z_sc_01 - z_sc_11);
        const double sc_fn_gp = (g_in_g || same_fg) ? 0.0 : std::max(0.0, z_sc_10 - z_sc_11);
        const double sc_fp_gp = (f_in_g || g_in_g)
            ? 0.0
            : (same_fg ? std::max(0.0, z_sc_00 - z_sc_10)
                       : std::max(0.0, (z_sc_00 - z_sc_10) - (z_sc_01 - z_sc_11)));

        out.log_scale = log_scale_base_;
        out.z_00 = z_sc_00 + k_00;
        out.z_10 = z_sc_10 + k_10;
        out.z_01 = z_sc_01 + k_01;
        out.z_11 = z_sc_11 + k_11;
        out.z_fn_gn = sc_fn_gn + k_fn_gn;
        out.z_fp_gn = sc_fp_gn + k_fp_gn;
        out.z_fn_gp = sc_fn_gp + k_fn_gp;
        out.z_fp_gp = sc_fp_gp + k_fp_gp;

        const double cell_sum = out.z_fn_gn + out.z_fp_gn + out.z_fn_gp + out.z_fp_gp;
        if (cell_sum <= 0.0 || !std::isfinite(cell_sum)) {
            out = TwoActionFourCellResult{};
            return false;
        }
        const double inv_s = 1.0 / cell_sum;
        out.p_fn_gn = out.z_fn_gn * inv_s;
        out.p_fp_gn = out.z_fp_gn * inv_s;
        out.p_fn_gp = out.z_fn_gp * inv_s;
        out.p_fp_gp = out.z_fp_gp * inv_s;
        out.valid = true;
        return true;
    }

    double log_z_base() const noexcept {
        return base_prepared_ ? log_z_base_ : detail_v8_mwd::kNegInf;
    }

    double log_z_forced() const noexcept {
        return (forced_prepared_ && has_forced_) ? log_z_forced_ : detail_v8_mwd::kNegInf;
    }

    double prob_forced() const noexcept {
        return (forced_prepared_ && has_forced_) ? prob_forced_ : 0.0;
    }

    bool has_forced_hand() const noexcept {
        return forced_prepared_ && has_forced_;
    }

    // Single-thread-per-workspace ownership: mutates internal `mutable` scratch vectors
    // (`rev_term_*`, `rev_edge_*`) while `const`, so callers must not invoke concurrently
    // on the same workspace instance.
    bool sample_forced(
        const MarkedGenbutsuAutomaton& aut,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept {
        if (!forced_prepared_ || !has_forced_ || out_h34 == nullptr) {
            return false;
        }
        double log_q = 0.0;
        double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;

        if (z_koku_forced_hat_ > 0.0) {
            const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_forced_hat_;
            if (z_sc_forced_hat_ <= 0.0 || u_branch >= z_sc_forced_hat_) {
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(z_koku_forced_hat_) - log_z_forced_hat_;
                }
                detail_v8_mwd::sample_kokushi_from_weights(
                    koku_w_forced_,
                    z_koku_forced_hat_,
                    rng,
                    out_h34,
                    lq_ptr
                );
                if (out_log_q_fb != nullptr) {
                    *out_log_q_fb = log_q;
                }
                return true;
            }
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_sc_forced_hat_) - log_z_forced_hat_;
            }
        }

        std::memset(out_h34, 0, kTileFaces);
        const int cmode = allow_chii_ ? 1 : 0;
        u8 cur_idx =
            detail_v8_mwd::kAggFlip.to_idx[static_cast<std::size_t>(allow_chii_ ? 0U : 3U)][0];
        int cur_t = 0;

        for (int pos = 0; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[cur_idx];
            const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[cur_idx];

            if (pos < n_target_) {
                const auto& dag = active_dag(pos);
                const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();

                int n_cand = 0;
                double sum_w = 0.0;
                for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                    const double zt = fw[ti_idx];
                    if (zt == 0.0) {
                        continue;
                    }
                    const u32 pk = dag.state_pairs[ti_idx];
                    const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                    const int nt = cur_t + static_cast<int>(ti_g.tot);
                    if (nt > rc_o_) {
                        continue;
                    }
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    const double d_nxt = d_grp_at(pos + 1, nidx, nt);
                    if (d_nxt > 0.0) {
                        const double wc = zt * d_nxt;
                        if (wc > 0.0) {
                            rev_term_ti_[static_cast<std::size_t>(n_cand)] = ti_idx;
                            rev_term_nidx_[static_cast<std::size_t>(n_cand)] = nidx;
                            rev_term_tot_[static_cast<std::size_t>(n_cand)] = ti_g.tot;
                            rev_term_w_[static_cast<std::size_t>(n_cand)] = wc;
                            ++n_cand;
                            sum_w += wc;
                        }
                    }
                }
                if (n_cand == 0 || !(sum_w > 0.0)) {
                    return false;
                }
                const int ci = (n_cand == 1) ? 0
                                             : hydra3::v8_dfa::detail::sample_discrete(
                                                   rev_term_w_.data(),
                                                   n_cand,
                                                   sum_w,
                                                   rng
                                               );
                u32 v = rev_term_ti_[static_cast<std::size_t>(ci)];
                const u8 chosen_nidx = rev_term_nidx_[static_cast<std::size_t>(ci)];
                const u8 chosen_tot = rev_term_tot_[static_cast<std::size_t>(ci)];
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(rev_term_w_[static_cast<std::size_t>(ci)]) - std::log(sum_w);
                }

                for (int r = dag.n_layers - 1; r >= 0; --r) {
                    const int face = f_off + r;
                    const u8 cap = eff_cap_forced_[face];
                    const double* const wp = b_pow_forced_[face];
                    const u32 e_beg = dag.rev_offsets[v];
                    const u32 e_end = dag.rev_offsets[v + 1U];

                    int n_e = 0;
                    double total_in = 0.0;
                    for (u32 ei = e_beg; ei < e_end; ++ei) {
                        const u32 pe = dag.rev_edges[ei];
                        const u8 ec = detail_v8_mwd::TargetPairDag::unpack_rev_count(pe);
                        if (ec > cap) {
                            continue;
                        }
                        const u32 ep = detail_v8_mwd::TargetPairDag::unpack_rev_prev(pe);
                        const double ew = fw[ep] * wp[ec];
                        if (ew > 0.0) {
                            rev_edge_w_[static_cast<std::size_t>(n_e)] = ew;
                            rev_edge_pe_[static_cast<std::size_t>(n_e)] = pe;
                            ++n_e;
                            total_in += ew;
                        }
                    }
                    if (n_e == 0 || !(total_in > 0.0)) {
                        return false;
                    }
                    const int ei_pick = (n_e == 1) ? 0
                                                   : hydra3::v8_dfa::detail::sample_discrete(
                                                         rev_edge_w_.data(),
                                                         n_e,
                                                         total_in,
                                                         rng
                                                     );
                    const u32 chosen_pe = rev_edge_pe_[static_cast<std::size_t>(ei_pick)];
                    out_h34[face] = detail_v8_mwd::TargetPairDag::unpack_rev_count(chosen_pe);
                    if (out_log_q_fb != nullptr) {
                        log_q += std::log(rev_edge_w_[static_cast<std::size_t>(ei_pick)]) -
                            std::log(total_in);
                    }
                    v = detail_v8_mwd::TargetPairDag::unpack_rev_prev(chosen_pe);
                }
                assert(v == 0U);
                cur_idx = chosen_nidx;
                cur_t += static_cast<int>(chosen_tot);
            } else {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const double* const f_grp = forced_nontarget_f_ptr(g);
                const double* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_ - cur_t);

                u8 cand_q[kMarkedSuitTermCap] = {};
                u8 cand_nidx[kMarkedSuitTermCap] = {};
                double cand_w[kMarkedSuitTermCap] = {};
                int n_cand = 0;
                double sum_w = 0.0;
                for (u16 q = 0U; q < q_end; ++q) {
                    const double zq = z_g[q];
                    if (zq == 0.0) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                    const u8 scls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                        : ti.std_cls;
                    const u8 ccls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                        : ti.chii_cls;
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    const double d_nxt = d_grp_at(pos + 1, nidx, cur_t + static_cast<int>(ti.tot));
                    if (d_nxt > 0.0) {
                        const double wc = zq * d_nxt;
                        if (wc > 0.0) {
                            cand_q[n_cand] = static_cast<u8>(q);
                            cand_nidx[n_cand] = nidx;
                            cand_w[n_cand] = wc;
                            ++n_cand;
                            sum_w += wc;
                        }
                    }
                }
                if (n_cand == 0 || !(sum_w > 0.0)) {
                    return false;
                }
                const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, sum_w, rng);
                const u8 q = cand_q[ci];
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(cand_w[ci]) - std::log(sum_w);
                }
                if (is_fast) {
                    if (g < 3) {
                        fast_dfa_->suit().reverse_sample(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_grp,
                            q,
                            rng,
                            out_h34 + f_off,
                            lq_ptr
                        );
                    } else {
                        fast_dfa_->honor().reverse_sample(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_grp,
                            q,
                            rng,
                            out_h34 + f_off,
                            lq_ptr
                        );
                    }
                } else {
                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        aut.suit().reverse_sample(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_grp,
                            gm,
                            q,
                            rng,
                            out_h34 + f_off,
                            lq_ptr
                        );
                    } else {
                        aut.honor().reverse_sample(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_grp,
                            gm,
                            q,
                            rng,
                            out_h34 + f_off,
                            lq_ptr
                        );
                    }
                }
                cur_idx = cand_nidx[ci];
                cur_t += static_cast<int>(nt_terms[q].tot);
            }
        }

        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q_forced(
        const MarkedGenbutsuAutomaton& aut,
        const u8 h34[kTileFaces]
    ) const noexcept {
        if (!forced_prepared_ || !has_forced_ || h34 == nullptr) {
            return detail_v8_mwd::kNegInf;
        }
        int tot = 0;
        double log_w_hat = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > orig_cap_[t]) {
                return detail_v8_mwd::kNegInf;
            }
            tot += static_cast<int>(c);
            if (c > 0U) {
                log_w_hat += static_cast<double>(c) * (lb_[t] - log_scale_forced_) +
                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[avail_clamped_[t]][c]
                                        : 0.0);
            }
        }
        if (tot != rc_o_) {
            return detail_v8_mwd::kNegInf;
        }
        const bool in_g =
            aut.accepts_std_or_chii_checked(h34, rc_o_, genbutsu_mask_, allow_chii_) ||
            (allow_koku_ &&
             hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask_));
        if (!in_g) {
            return detail_v8_mwd::kNegInf;
        }
        const bool in_gp = aut.accepts_std_or_chii_checked(h34, rc_o_, gp_mask_, allow_chii_) ||
            (allow_koku_ &&
             hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, gp_mask_));
        if (in_gp) {
            return detail_v8_mwd::kNegInf;
        }
        return log_w_hat - log_z_forced_hat_;
    }

    bool compute_forced_danger_grad(
        const MarkedGenbutsuAutomaton& aut,
        double out_grad_log_pf[kTileFaces]
    ) const noexcept {
        if (!forced_prepared_ || !has_forced_ || prepared_for_mis_ || !base_prepared_ ||
            out_grad_log_pf == nullptr) {
            return false;
        }
        double e_base[kTileFaces] = {};
        double e_forced[kTileFaces] = {};
        compute_base_marginals(aut, e_base);
        if (!compute_forced_marginals(aut, e_forced)) {
            return false;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            out_grad_log_pf[f] = e_forced[f] - e_base[f];
        }
        return true;
    }

private:
    bool base_prepared_ = false;
    bool forced_prepared_ = false;
    bool prepared_for_mis_ = false;
    bool has_forced_ = false;
    bool forced_rescaled_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    u64 req_eff_mask_ = 0ULL;
    u64 gp_mask_ = 0ULL;

    double min_lb_ = detail_v8_mwd::kPosInf;
    double log_scale_base_ = 0.0;
    double log_scale_forced_ = 0.0;
    double z_sc_base_hat_ = 0.0;
    double z_koku_base_hat_ = 0.0;
    double z_base_total_hat_ = 0.0;
    double log_z_base_ = detail_v8_mwd::kNegInf;

    double z_sc_forced_hat_ = 0.0;
    double z_koku_forced_hat_ = 0.0;
    double z_forced_hat_ = 0.0;
    double log_z_forced_hat_ = detail_v8_mwd::kNegInf;
    double log_z_forced_ = detail_v8_mwd::kNegInf;
    double prob_forced_ = 0.0;

    int n_target_ = 0;
    int perm_[4] = {0, 1, 2, 3};
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const detail_v8_mwd::TargetPairDag* external_dags_ = nullptr;
    std::array<bool, 4> nontarget_uses_fast_{};

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_base_[kTileFaces] = {};
    u8 eff_cap_forced_[kTileFaces] = {};
    double lb_[kTileFaces] = {};
    double b_pow_base_[kTileFaces][5] = {};
    double b_pow_forced_[kTileFaces][5] = {};
    double hon_f_base_[kMarkedHonorStateCap] = {};
    double hon_f_forced_[kMarkedHonorStateCap] = {};
    double koku_w_base_[kKokushiShapes] = {};
    double koku_w_forced_[kKokushiShapes] = {};

    std::vector<double> suit_f_base_;
    std::vector<double> suit_f_forced_;
    std::vector<double> tmp_suit_f_;
    std::vector<double> group_dp_base_;
    std::vector<double> d_grp_;
    std::array<detail_v8_mwd::TargetPairDag, 4> target_dags_{};
    std::array<std::vector<double>, 4> target_fwd_w_{};
    mutable std::vector<double> scratch_bwd_;
    mutable std::vector<u32> rev_term_ti_;
    mutable std::vector<u8> rev_term_nidx_;
    mutable std::vector<u8> rev_term_tot_;
    mutable std::vector<double> rev_term_w_;
    mutable std::vector<double> rev_edge_w_;
    mutable std::vector<u32> rev_edge_pe_;
    detail_v8_mwd::FlatPairMap pair_map_{};

    static constexpr std::size_t kGroupDpBaseStride =
        static_cast<std::size_t>(kMarkedNumLiveAgg) * static_cast<std::size_t>(kMaxConcealed + 1);
    static constexpr std::size_t kDGrpPosStride =
        static_cast<std::size_t>(detail_v8_mwd::kNumAggFlip) *
        static_cast<std::size_t>(kMaxConcealed + 1);

    const detail_v8_mwd::TargetPairDag& active_dag(int pos) const noexcept {
        return (external_dags_ != nullptr) ? external_dags_[static_cast<std::size_t>(pos)]
                                           : target_dags_[static_cast<std::size_t>(pos)];
    }

    u16 nontarget_term_off(const MarkedGenbutsuAutomaton& aut, int g) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                           : fast_dfa_->honor().layer_off[kHonorFaces];
        }
        return (g < 3) ? aut.suit().layer_off[kSuitRanks] : aut.honor().layer_off[kHonorFaces];
    }

    const hydra3::v8_dfa::TermInfo* nontarget_terms(
        const MarkedGenbutsuAutomaton& aut,
        int g
    ) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
        }
        return (g < 3) ? aut.suit().terms : aut.honor().terms;
    }

    u16 nontarget_term_end(const MarkedGenbutsuAutomaton& aut, int g, int max_tot) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][max_tot]
                           : fast_dfa_->honor().layer_tot_end[kHonorFaces][max_tot];
        }
        return (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][max_tot]
                       : aut.honor().layer_tot_end[kHonorFaces][max_tot];
    }

    void reset_state() noexcept {
        base_prepared_ = false;
        forced_prepared_ = false;
        prepared_for_mis_ = false;
        has_forced_ = false;
        forced_rescaled_ = false;
        rc_o_ = 0;
        allow_chii_ = false;
        allow_koku_ = false;
        include_copy_mult_ = true;
        same_lb_ = false;
        genbutsu_mask_ = 0ULL;
        req_eff_mask_ = 0ULL;
        gp_mask_ = 0ULL;
        min_lb_ = detail_v8_mwd::kPosInf;
        log_scale_base_ = 0.0;
        log_scale_forced_ = 0.0;
        z_sc_base_hat_ = 0.0;
        z_koku_base_hat_ = 0.0;
        z_base_total_hat_ = 0.0;
        log_z_base_ = detail_v8_mwd::kNegInf;
        z_sc_forced_hat_ = 0.0;
        z_koku_forced_hat_ = 0.0;
        z_forced_hat_ = 0.0;
        log_z_forced_hat_ = detail_v8_mwd::kNegInf;
        log_z_forced_ = detail_v8_mwd::kNegInf;
        prob_forced_ = 0.0;
        n_target_ = 0;
        fast_dfa_ = nullptr;
        external_dags_ = nullptr;
        nontarget_uses_fast_.fill(false);
    }

    double* suit_f_base_ptr(int m) noexcept {
        return suit_f_base_.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap;
    }

    const double* suit_f_base_ptr(int m) const noexcept {
        return suit_f_base_.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap;
    }

    const double* forced_nontarget_f_ptr(int g) const noexcept {
        if (!forced_rescaled_) {
            return (g < 3) ? suit_f_base_ptr(g) : hon_f_base_;
        }
        return (g < 3) ? (suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                       : hon_f_forced_;
    }

    double& d_grp_at(int pos, int idx, int t) noexcept {
        return d_grp_
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    }

    double d_grp_at(int pos, int idx, int t) const noexcept {
        return d_grp_
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    }

    double group_dp_base_at(int g, int agg, int t) const noexcept {
        return group_dp_base_
            [static_cast<std::size_t>(g) * kGroupDpBaseStride +
             static_cast<std::size_t>(agg) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    }

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        double log_scale,
        bool same_lb,
        u8 out_eff_cap[kTileFaces],
        double out_b_pow[kTileFaces][5]
    ) const noexcept {
        for (int t = 0; t < kTileFaces; ++t) {
            out_b_pow[t][0] = 1.0;
            for (int c = 1; c <= 4; ++c) {
                out_b_pow[t][c] = 0.0;
            }
            const u8 cap = cap_in[t];
            if (cap == 0U) {
                out_eff_cap[t] = 0U;
                continue;
            }
            const double bh = same_lb ? 1.0 : std::exp(lb_[t] - log_scale);
            if (!std::isfinite(bh)) {
                return false;
            }
            if (bh <= 0.0) {
                out_eff_cap[t] = 0U;
                continue;
            }
            const u8 a = avail_clamped_[t];
            double p = bh;
            u8 max_pos_c = 0U;
            for (u8 c = 1U; c <= cap; ++c) {
                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w)) {
                    return false;
                }
                if (w > 0.0) {
                    out_b_pow[t][c] = w;
                    max_pos_c = c;
                } else {
                    break;
                }
                if (c < cap) {
                    p *= bh;
                }
            }
            out_eff_cap[t] = max_pos_c;
        }
        return true;
    }

    void run_base_forward_all(const MarkedGenbutsuAutomaton& aut, bool save_group_dp) noexcept {
        for (int m = 0; m < 3; ++m) {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
            aut.suit().forward_dp(
                eff_cap_base_ + m * 9,
                b_pow_base_ + m * 9,
                gm,
                rc_o_,
                suit_f_base_ptr(m)
            );
        }
        const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
        aut.honor().forward_dp(eff_cap_base_ + 27, b_pow_base_ + 27, hgm, rc_o_, hon_f_base_);

        const double* terms[4] = {
            suit_f_base_ptr(0) + aut.suit().layer_off[kSuitRanks],
            suit_f_base_ptr(1) + aut.suit().layer_off[kSuitRanks],
            suit_f_base_ptr(2) + aut.suit().layer_off[kSuitRanks],
            hon_f_base_ + aut.honor().layer_off[kHonorFaces],
        };
        if (save_group_dp) {
            z_sc_base_hat_ = detail_v8_mwd::eval_group_dp_from_terms(
                aut,
                terms,
                rc_o_,
                allow_chii_,
                group_dp_base_.data()
            );
        } else {
            z_sc_base_hat_ =
                detail_v8_mwd::eval_group_dp_scalar_only(aut, terms, rc_o_, allow_chii_);
        }

        if (allow_koku_) {
            z_koku_base_hat_ = detail_v8_mwd::compute_kokushi_weights_base(
                eff_cap_base_,
                b_pow_base_,
                genbutsu_mask_,
                koku_w_base_
            );
        } else {
            z_koku_base_hat_ = 0.0;
        }
        z_base_total_hat_ = z_sc_base_hat_ + z_koku_base_hat_;
    }

    bool run_base_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) noexcept {
        double log_w[kTileFaces][5];
        for (int t = 0; t < kTileFaces; ++t) {
            log_w[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap_[t])) {
                    log_w[t][c] = static_cast<double>(c) * lb_[t] +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w[t][c] = detail_v8_mwd::kNegInf;
                }
            }
        }

        for (int m = 0; m < 3; ++m) {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
            aut.suit().forward_tropical_max(
                orig_cap_ + m * 9,
                log_w + m * 9,
                gm,
                rc_o_,
                suit_f_base_ptr(m)
            );
        }
        const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
        aut.honor().forward_tropical_max(orig_cap_ + 27, log_w + 27, hgm, rc_o_, hon_f_base_);

        const int cmode = allow_chii_ ? 1 : 0;
        double gdp[5][kMarkedNumLiveAgg][kMaxConcealed + 1];
        for (int g = 0; g < 5; ++g) {
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                for (int t = 0; t <= rc_o_; ++t) {
                    gdp[g][agg][t] = detail_v8_mwd::kNegInf;
                }
            }
        }
        gdp[0][allow_chii_ ? 0U : 3U][0] = 0.0;

        bool grp_possible = true;
        for (int g = 0; g < 4; ++g) {
            const double* const z_g = (g < 3)
                ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

            u8 active_q[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > detail_v8_mwd::kNegInf) {
                    active_q[n_active++] = static_cast<u8>(q);
                }
            }
            if (n_active == 0U) {
                grp_possible = false;
                break;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii_ && (agg % 4U) != 3U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = gdp[g][agg][t];
                    if (base == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 q = active_q[ai];
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int nt = t + static_cast<int>(ti.tot);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                        if (nagg != kMarkedAggBothDead) {
                            const double cand = base + z_g[q];
                            if (cand > gdp[g + 1][nagg][nt]) {
                                gdp[g + 1][nagg][nt] = cand;
                            }
                        }
                    }
                }
            }
        }

        double max_sc = detail_v8_mwd::kNegInf;
        if (grp_possible) {
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    gdp[4][agg][rc_o_] > max_sc) {
                    max_sc = gdp[4][agg][rc_o_];
                }
            }
        }

        double max_koku = detail_v8_mwd::kNegInf;
        bool koku_m_live[13] = {};
        bool koku_13_live = false;
        if (allow_koku_) {
            int zero_cnt = 0;
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                if (orig_cap_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                    ++zero_cnt;
                    missing = i;
                }
            }
            if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                koku_13_live = true;
                max_koku = s0;
            }
            if (zero_cnt <= 1) {
                for (int m = 0; m < 13; ++m) {
                    if (zero_cnt == 1 && m != missing) {
                        continue;
                    }
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                        continue;
                    }
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                        if (orig_cap_[pf] >= 2U) {
                            double s = log_w[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w[hydra3::v8_dfa::kOrphanFaces
                                                   [static_cast<std::size_t>(j)]][1];
                                }
                            }
                            koku_m_live[m] = true;
                            if (s > max_koku) {
                                max_koku = s;
                            }
                        }
                    }
                }
            }
        }

        out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
        if (!std::isfinite(out_max_log_w)) {
            return false;
        }

        std::memset(out_usable_cap, 0, kTileFaces);
        if (max_sc > detail_v8_mwd::kNegInf) {
            bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    gdp[4][agg][rc_o_] > detail_v8_mwd::kNegInf) {
                    grp_live[4][agg][rc_o_] = true;
                }
            }
            bool term_live[4][kMarkedSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const double* const z_g = (g < 3)
                    ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                    : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;
                const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
                for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                    if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        if (!grp_live[g + 1][cur_agg][cur_t]) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            if (z_g[q] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                            while (mask != 0ULL) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1ULL);
                                if (gdp[g][pa][prev_t] > detail_v8_mwd::kNegInf) {
                                    grp_live[g][pa][prev_t] = true;
                                    term_live[g][q] = true;
                                }
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 3; ++m) {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
                aut.suit().backward_usable_caps(
                    orig_cap_ + m * 9,
                    suit_f_base_ptr(m),
                    term_live[m],
                    gm,
                    rc_o_,
                    out_usable_cap + m * 9
                );
            }
            aut.honor().backward_usable_caps(
                orig_cap_ + 27,
                hon_f_base_,
                term_live[3],
                hgm,
                rc_o_,
                out_usable_cap + 27
            );
        }

        if (max_koku > detail_v8_mwd::kNegInf) {
            if (koku_13_live) {
                for (int i = 0; i < 13; ++i) {
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    if (out_usable_cap[f] < 1U) {
                        out_usable_cap[f] = 1U;
                    }
                }
            }
            for (int m = 0; m < 13; ++m) {
                if (!koku_m_live[m]) {
                    continue;
                }
                for (int i = 0; i < 13; ++i) {
                    if (i == m) {
                        continue;
                    }
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    const u8 c_need = (orig_cap_[f] >= 2U) ? 2U : 1U;
                    if (c_need > out_usable_cap[f]) {
                        out_usable_cap[f] = c_need;
                    }
                }
            }
        }
        return true;
    }

    bool prepare_base_impl(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chii,
        bool allow_koku,
        bool include_copy_mult,
        bool save_group_dp
    ) {
        if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
            return false;
        }
        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chii;
        allow_koku_ = (rc_o == 13) && allow_koku;
        include_copy_mult_ = include_copy_mult;
        genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;

        if (suit_f_base_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
            suit_f_base_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
        }
        if (save_group_dp && group_dp_base_.size() < 5U * kGroupDpBaseStride) {
            group_dp_base_.resize(5U * kGroupDpBaseStride, 0.0);
        }

        double max_lb = detail_v8_mwd::kNegInf;
        min_lb_ = detail_v8_mwd::kPosInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            const double th = theta[static_cast<std::size_t>(t)];
            if (cap > 0U && std::isfinite(th)) {
                orig_cap_[t] = cap;
                lb_[t] = th;
                min_lb_ = (th < min_lb_) ? th : min_lb_;
                max_lb = (th > max_lb) ? th : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap_[t] = 0U;
                lb_[t] = detail_v8_mwd::kNegInf;
            }
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
            return false;
        }

        same_lb_ = (min_lb_ == max_lb);
        if (same_lb_) {
            log_scale_base_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb_);
            log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool weights_ok =
            build_scaled_weights(orig_cap_, log_scale_base_, same_lb_, eff_cap_base_, b_pow_base_);
        if (weights_ok) {
            run_base_forward_all(aut, save_group_dp);
        }

        const bool provably_empty = weights_ok && (z_base_total_hat_ == 0.0) &&
            (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
        const bool needs_tropical = !provably_empty &&
            (!weights_ok || !std::isfinite(z_base_total_hat_) || z_base_total_hat_ < 1.0e-100 ||
             z_base_total_hat_ > 1.0e+100);
        if (needs_tropical) {
            u8 usable_cap[kTileFaces] = {};
            double max_valid_log_w = detail_v8_mwd::kNegInf;
            if (!run_base_tropical_max_dp(aut, usable_cap, max_valid_log_w)) {
                return false;
            }
            log_scale_base_ = max_valid_log_w / static_cast<double>(rc_o_);
            if (!build_scaled_weights(
                    usable_cap,
                    log_scale_base_,
                    false,
                    eff_cap_base_,
                    b_pow_base_
                )) {
                return false;
            }
            run_base_forward_all(aut, save_group_dp);
        }

        if (z_base_total_hat_ > 0.0 && std::isfinite(z_base_total_hat_)) {
            const double lzh = std::log(z_base_total_hat_);
            const double lz = lzh + static_cast<double>(rc_o_) * log_scale_base_;
            if (std::isfinite(lz)) {
                log_z_base_ = lz;
                base_prepared_ = true;
                return true;
            }
        }
        return false;
    }

    void run_single_group_terms(
        const MarkedGenbutsuAutomaton& aut,
        int grp_id,
        u64 mask34,
        double out_terms[kMarkedSuitTermCap]
    ) {
        if (grp_id < 3) {
            if (tmp_suit_f_.size() < kMarkedSuitStateCap) {
                tmp_suit_f_.resize(kMarkedSuitStateCap, 0.0);
            }
            const u16 gm = detail_v8_mwd::group_mask(mask34, grp_id);
            aut.suit().forward_dp(
                eff_cap_base_ + grp_id * 9,
                b_pow_base_ + grp_id * 9,
                gm,
                rc_o_,
                tmp_suit_f_.data()
            );
            const u16 off = aut.suit().layer_off[kSuitRanks];
            const u16 cnt = aut.suit().layer_tot_end[kSuitRanks][rc_o_];
            std::memcpy(
                out_terms,
                tmp_suit_f_.data() + off,
                static_cast<std::size_t>(cnt) * sizeof(double)
            );
        } else {
            double tmp_hon[kMarkedHonorStateCap] = {};
            const u16 hgm = detail_v8_mwd::group_mask(mask34, 3);
            aut.honor().forward_dp(eff_cap_base_ + 27, b_pow_base_ + 27, hgm, rc_o_, tmp_hon);
            const u16 off = aut.honor().layer_off[kHonorFaces];
            const u16 cnt = aut.honor().layer_tot_end[kHonorFaces][rc_o_];
            std::memcpy(out_terms, tmp_hon + off, static_cast<std::size_t>(cnt) * sizeof(double));
        }
    }

    void run_pair_dag_forward_scalar(int pos) {
        const auto& dag = active_dag(pos);
        auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
        fw.assign(dag.num_states(), 0.0);
        fw[0] = 1.0;

        const int f_off = detail_v8_mwd::group_face_offset(dag.group_id);
        for (int r = 0; r < dag.n_layers; ++r) {
            const int face = f_off + r;
            const int cap = static_cast<int>(eff_cap_forced_[face]);
            const double* const wp = b_pow_forced_[face];
            const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
            const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
            for (u32 ui = u_beg; ui < u_end; ++ui) {
                const double fu = fw[ui];
                if (fu == 0.0) {
                    continue;
                }
                const auto& row = dag.fwd[ui];
                for (int c = 0; c <= cap; ++c) {
                    const u32 ni = row[static_cast<std::size_t>(c)];
                    if (ni != detail_v8_mwd::kInvalidPair) {
                        fw[ni] += fu * wp[c];
                    }
                }
            }
        }
    }

    void run_forced_bwd_from_forward(const MarkedGenbutsuAutomaton& aut, bool rescaled) {
        u32 max_dag_states = 0U;
        u32 max_terms = 0U;
        u32 max_in_deg = 0U;
        for (int pos = 0; pos < n_target_; ++pos) {
            const auto& dag = active_dag(pos);
            if (dag.num_states() > max_dag_states) {
                max_dag_states = dag.num_states();
            }
            if (dag.num_terms() > max_terms) {
                max_terms = dag.num_terms();
            }
            if (dag.max_rev_in_deg > max_in_deg) {
                max_in_deg = dag.max_rev_in_deg;
            }
        }
        if (!prepared_for_mis_ && scratch_bwd_.size() < max_dag_states) {
            scratch_bwd_.resize(max_dag_states, 0.0);
        }
        if (rev_term_ti_.size() < max_terms) {
            rev_term_ti_.resize(max_terms, 0U);
            rev_term_nidx_.resize(max_terms, 0U);
            rev_term_tot_.resize(max_terms, 0U);
            rev_term_w_.resize(max_terms, 0.0);
        }
        if (rev_edge_w_.size() < max_in_deg) {
            rev_edge_w_.resize(max_in_deg, 0.0);
            rev_edge_pe_.resize(max_in_deg, 0U);
        }

        if (d_grp_.size() < 5U * kDGrpPosStride) {
            d_grp_.resize(5U * kDGrpPosStride, 0.0);
        }
        std::fill(d_grp_.begin(), d_grp_.end(), 0.0);

        for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
            const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
            const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
                d_grp_at(4, idx, rc_o_) = 1.0;
            }
        }

        const int cmode = allow_chii_ ? 1 : 0;
        const u8 init_agg = allow_chii_ ? 0U : 3U;
        const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];

        for (int pos = 3; pos >= 0; --pos) {
            const int g = perm_[pos];
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const int idx_beg = (pos == 0) ? static_cast<int>(init_idx) : 0;
            const int idx_end =
                (pos == 0) ? (static_cast<int>(init_idx) + 1) : detail_v8_mwd::kNumAggFlip;

            if (pos >= n_target_) {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const double* const f_grp = forced_nontarget_f_ptr(g);
                const double* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_);

                u8 active_scls[kMarkedSuitTermCap] = {};
                u8 active_ccls[kMarkedSuitTermCap] = {};
                u8 active_tot[kMarkedSuitTermCap] = {};
                double active_z[kMarkedSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > 0.0) {
                        const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                        active_scls[n_active] = is_fast
                            ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                            : ti.std_cls;
                        active_ccls[n_active] = is_fast
                            ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                            : ti.chii_cls;
                        active_tot[n_active] = ti.tot;
                        active_z[n_active] = z_g[q];
                        ++n_active;
                    }
                }
                if (n_active == 0U) {
                    continue;
                }
                for (int idx = idx_beg; idx < idx_end; ++idx) {
                    if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                        continue;
                    }
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 na_g = aut.fwd_agg(cmode, agg_g, active_scls[ai], active_ccls[ai]);
                        if (na_g == kMarkedAggBothDead) {
                            continue;
                        }
                        const u8 na_gp =
                            aut.fwd_agg(cmode, agg_gp, active_scls[ai], active_ccls[ai]);
                        const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                        if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                            continue;
                        }
                        const int dt = static_cast<int>(active_tot[ai]);
                        if (dt > rc_o_) {
                            continue;
                        }
                        const double za = active_z[ai];
                        if (pos == 3) {
                            const double dn = d_grp_at(4, nidx, rc_o_);
                            if (dn > 0.0) {
                                d_grp_at(3, idx, rc_o_ - dt) += za * dn;
                            }
                        } else {
                            const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                            for (int t = 0; t <= t_max; ++t) {
                                const double dn = d_grp_at(pos + 1, nidx, t + dt);
                                if (dn > 0.0) {
                                    d_grp_at(pos, idx, t) += za * dn;
                                }
                            }
                        }
                    }
                }
            } else {
                const auto& dag = active_dag(pos);
                const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();

                for (int idx = idx_beg; idx < idx_end; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                        const double zp = fw[ti_idx];
                        if (zp == 0.0) {
                            continue;
                        }
                        const u32 pk = dag.state_pairs[ti_idx];
                        const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                        const int dt = static_cast<int>(ti_g.tot);
                        if (dt > rc_o_) {
                            continue;
                        }
                        const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                        if (na_g == kMarkedAggBothDead) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti_gp =
                            terms[static_cast<u16>(pk & 0xFFFFU)];
                        const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                        const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                        if (pos == 3) {
                            const double dn = d_grp_at(4, nidx, rc_o_);
                            if (dn > 0.0) {
                                d_grp_at(3, idx, rc_o_ - dt) += zp * dn;
                            }
                        } else {
                            const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                            for (int t = 0; t <= t_max; ++t) {
                                const double dn = d_grp_at(pos + 1, nidx, t + dt);
                                if (dn > 0.0) {
                                    d_grp_at(pos, idx, t) += zp * dn;
                                }
                            }
                        }
                    }
                }
            }
        }

        z_sc_forced_hat_ = d_grp_at(0, init_idx, 0);

        std::memset(koku_w_forced_, 0, sizeof(koku_w_forced_));
        z_koku_forced_hat_ = 0.0;
        if (allow_koku_) {
            double tmp_kw[kKokushiShapes];
            const double* kw_src = koku_w_base_;
            if (rescaled || !base_prepared_) {
                detail_v8_mwd::compute_kokushi_weights_base(
                    eff_cap_forced_,
                    b_pow_forced_,
                    genbutsu_mask_,
                    tmp_kw
                );
                kw_src = tmp_kw;
            }
            if ((kOrphanBitMask & req_eff_mask_) != 0ULL && kw_src[0] > 0.0) {
                koku_w_forced_[0] = kw_src[0];
                z_koku_forced_hat_ += kw_src[0];
            }
            for (int m = 0; m < 13; ++m) {
                const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                if (((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                    continue;
                }
                for (int p_slot = 0; p_slot < 12; ++p_slot) {
                    const int s = 1 + m * 12 + p_slot;
                    if (kw_src[s] > 0.0) {
                        koku_w_forced_[s] = kw_src[s];
                        z_koku_forced_hat_ += kw_src[s];
                    }
                }
            }
        }
        z_forced_hat_ = z_sc_forced_hat_ + z_koku_forced_hat_;
    }

    void run_forced_forward_and_bwd(const MarkedGenbutsuAutomaton& aut, bool rescaled) {
        if (rescaled) {
            if (suit_f_forced_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
                suit_f_forced_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
            }
            for (int pos = n_target_; pos < 4; ++pos) {
                const int g = perm_[pos];
                const int f_off = detail_v8_mwd::group_face_offset(g);
                if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                    if (g < 3) {
                        fast_dfa_->suit().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            rc_o_,
                            suit_f_forced_.data() +
                                static_cast<std::size_t>(g) * kMarkedSuitStateCap
                        );
                    } else {
                        fast_dfa_->honor().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            rc_o_,
                            hon_f_forced_
                        );
                    }
                } else {
                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        aut.suit().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            gm,
                            rc_o_,
                            suit_f_forced_.data() +
                                static_cast<std::size_t>(g) * kMarkedSuitStateCap
                        );
                    } else {
                        aut.honor().forward_dp(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            gm,
                            rc_o_,
                            hon_f_forced_
                        );
                    }
                }
            }
        }

        for (int pos = 0; pos < n_target_; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (external_dags_ == nullptr) {
                target_dags_[static_cast<std::size_t>(pos)].build(
                    aut,
                    g,
                    eff_cap_forced_ + f_off,
                    detail_v8_mwd::group_mask(genbutsu_mask_, g),
                    detail_v8_mwd::group_mask(gp_mask_, g),
                    rc_o_,
                    pair_map_
                );
            }
            run_pair_dag_forward_scalar(pos);
        }

        run_forced_bwd_from_forward(aut, rescaled);
    }

    bool run_forced_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) {
        double log_w[kTileFaces][5];
        for (int t = 0; t < kTileFaces; ++t) {
            log_w[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap_[t])) {
                    log_w[t][c] = static_cast<double>(c) * lb_[t] +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w[t][c] = detail_v8_mwd::kNegInf;
                }
            }
        }

        if (suit_f_forced_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
            suit_f_forced_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
        }

        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                if (g < 3) {
                    fast_dfa_->suit().forward_tropical_max(
                        orig_cap_ + f_off,
                        log_w + f_off,
                        rc_o_,
                        suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                    );
                } else {
                    fast_dfa_->honor().forward_tropical_max(
                        orig_cap_ + f_off,
                        log_w + f_off,
                        rc_o_,
                        hon_f_forced_
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    aut.suit().forward_tropical_max(
                        orig_cap_ + f_off,
                        log_w + f_off,
                        gm,
                        rc_o_,
                        suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                    );
                } else {
                    aut.honor().forward_tropical_max(
                        orig_cap_ + f_off,
                        log_w + f_off,
                        gm,
                        rc_o_,
                        hon_f_forced_
                    );
                }
            }
        }

        for (int pos = 0; pos < n_target_; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (external_dags_ == nullptr) {
                target_dags_[static_cast<std::size_t>(pos)].build(
                    aut,
                    g,
                    orig_cap_ + f_off,
                    detail_v8_mwd::group_mask(genbutsu_mask_, g),
                    detail_v8_mwd::group_mask(gp_mask_, g),
                    rc_o_,
                    pair_map_
                );
            }
            const auto& dag = active_dag(pos);
            auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
            fm.assign(dag.num_states(), detail_v8_mwd::kNegInf);
            fm[0] = 0.0;
            for (int r = 0; r < dag.n_layers; ++r) {
                const int face = f_off + r;
                const int cap = static_cast<int>(orig_cap_[face]);
                const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                for (u32 ui = u_beg; ui < u_end; ++ui) {
                    const double fu = fm[ui];
                    if (fu == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    const auto& row = dag.fwd[ui];
                    for (int c = 0; c <= cap; ++c) {
                        const u32 ni = row[static_cast<std::size_t>(c)];
                        if (ni != detail_v8_mwd::kInvalidPair &&
                            log_w[face][c] > detail_v8_mwd::kNegInf) {
                            const double cand = fu + log_w[face][c];
                            if (cand > fm[ni]) {
                                fm[ni] = cand;
                            }
                        }
                    }
                }
            }
        }

        std::vector<double> f_trop(5U * kDGrpPosStride, detail_v8_mwd::kNegInf);
        auto ft_at = [&](int pos, int idx, int t) -> double& {
            return f_trop
                [static_cast<std::size_t>(pos) * kDGrpPosStride +
                 static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
                 static_cast<std::size_t>(t)];
        };
        const u8 init_agg = allow_chii_ ? 0U : 3U;
        const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
        ft_at(0, init_idx, 0) = 0.0;

        const int cmode = allow_chii_ ? 1 : 0;
        for (int pos = 0; pos < 4; ++pos) {
            const int g = perm_[pos];
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            if (pos < n_target_) {
                const auto& dag = active_dag(pos);
                const auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        const double base = ft_at(pos, idx, t);
                        if (base == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                            const double zv = fm[ti_idx];
                            if (zv == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const u32 pk = dag.state_pairs[ti_idx];
                            const hydra3::v8_dfa::TermInfo ti_g =
                                terms[static_cast<u16>(pk >> 16U)];
                            const int nt = t + static_cast<int>(ti_g.tot);
                            if (nt > rc_o_) {
                                continue;
                            }
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti_gp =
                                terms[static_cast<u16>(pk & 0xFFFFU)];
                            const u8 na_gp =
                                aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            const double cand = base + zv;
                            if (cand > ft_at(pos + 1, nidx, nt)) {
                                ft_at(pos + 1, nidx, nt) = cand;
                            }
                        }
                    }
                }
            } else {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const double* const f_grp = (g < 3)
                    ? (suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                    : hon_f_forced_;
                const double* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_);
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                        continue;
                    }
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        const double base = ft_at(pos, idx, t);
                        if (base == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            if (z_g[q] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o_) {
                                break;
                            }
                            const u8 scls = is_fast
                                ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                                : ti.std_cls;
                            const u8 ccls = is_fast
                                ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                                : ti.chii_cls;
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            if (detail_v8_mwd::kAggFlip.flipped[nidx] != 0U) {
                                const double cand = base + z_g[q];
                                if (cand > ft_at(pos + 1, nidx, nt)) {
                                    ft_at(pos + 1, nidx, nt) = cand;
                                }
                            }
                        }
                    }
                }
            }
        }

        double max_sc = detail_v8_mwd::kNegInf;
        for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
            const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
            const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
                const double v = ft_at(4, idx, rc_o_);
                if (v > max_sc) {
                    max_sc = v;
                }
            }
        }

        double max_koku = detail_v8_mwd::kNegInf;
        bool koku_13_live = false;
        bool koku_m_live[13] = {};
        if (allow_koku_) {
            int zero_cnt = 0;
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                if (orig_cap_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                    ++zero_cnt;
                    missing = i;
                }
            }
            if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL &&
                (req_eff_mask_ & kOrphanBitMask) != 0ULL) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                koku_13_live = true;
                max_koku = s0;
            }
            if (zero_cnt <= 1) {
                for (int m = 0; m < 13; ++m) {
                    if (zero_cnt == 1 && m != missing) {
                        continue;
                    }
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL ||
                        ((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                        if (orig_cap_[pf] >= 2U) {
                            double s = log_w[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w[hydra3::v8_dfa::kOrphanFaces
                                                   [static_cast<std::size_t>(j)]][1];
                                }
                            }
                            koku_m_live[m] = true;
                            if (s > max_koku) {
                                max_koku = s;
                            }
                        }
                    }
                }
            }
        }

        out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
        if (!std::isfinite(out_max_log_w)) {
            return false;
        }

        std::memset(out_usable_cap, 0, kTileFaces);
        if (max_sc > detail_v8_mwd::kNegInf) {
            std::vector<u8> grp_live(5U * kDGrpPosStride, 0U);
            auto gl_at = [&](int pos, int idx, int t) -> u8& {
                return grp_live
                    [static_cast<std::size_t>(pos) * kDGrpPosStride +
                     static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
                     static_cast<std::size_t>(t)];
            };
            for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                    !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_) &&
                    ft_at(4, idx, rc_o_) > detail_v8_mwd::kNegInf) {
                    gl_at(4, idx, rc_o_) = 1U;
                }
            }

            for (int pos = 3; pos >= 0; --pos) {
                const int g = perm_[pos];
                const int f_off = detail_v8_mwd::group_face_offset(g);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;
                if (pos >= n_target_) {
                    const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                    const double* const f_grp = (g < 3)
                        ? (suit_f_forced_.data() +
                           static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                        : hon_f_forced_;
                    const double* const z_g = f_grp + nontarget_term_off(aut, g);
                    const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                    const u16 q_end = nontarget_term_end(aut, g, rc_o_);
                    bool term_live[kMarkedSuitTermCap] = {};
                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                            continue;
                        }
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            if (ft_at(pos, idx, t) == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (u16 q = 0U; q < q_end; ++q) {
                                if (z_g[q] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                                const int nt = t + static_cast<int>(ti.tot);
                                if (nt > rc_o_) {
                                    break;
                                }
                                const u8 scls = is_fast
                                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                                    : ti.std_cls;
                                const u8 ccls = is_fast ? hydra3::v8_joint_dfa::detail::
                                                              kFastToMarkedChiiCls[ti.chii_cls]
                                                        : ti.chii_cls;
                                const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                if (gl_at(pos + 1, nidx, nt) != 0U) {
                                    gl_at(pos, idx, t) = 1U;
                                    term_live[q] = true;
                                }
                            }
                        }
                    }
                    if (is_fast) {
                        if (g < 3) {
                            fast_dfa_->suit().backward_usable_caps(
                                orig_cap_ + f_off,
                                f_grp,
                                term_live,
                                rc_o_,
                                out_usable_cap + f_off
                            );
                        } else {
                            fast_dfa_->honor().backward_usable_caps(
                                orig_cap_ + f_off,
                                f_grp,
                                term_live,
                                rc_o_,
                                out_usable_cap + f_off
                            );
                        }
                    } else {
                        const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                        if (g < 3) {
                            aut.suit().backward_usable_caps(
                                orig_cap_ + f_off,
                                f_grp,
                                term_live,
                                gm,
                                rc_o_,
                                out_usable_cap + f_off
                            );
                        } else {
                            aut.honor().backward_usable_caps(
                                orig_cap_ + f_off,
                                f_grp,
                                term_live,
                                gm,
                                rc_o_,
                                out_usable_cap + f_off
                            );
                        }
                    }
                } else {
                    const auto& dag = active_dag(pos);
                    const auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
                    std::vector<u8> state_live(dag.num_states(), 0U);
                    const u32 t_beg = dag.term_begin();
                    const u32 t_end = dag.term_end();
                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            if (ft_at(pos, idx, t) == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                                if (fm[ti_idx] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const u32 pk = dag.state_pairs[ti_idx];
                                const hydra3::v8_dfa::TermInfo ti_g =
                                    terms[static_cast<u16>(pk >> 16U)];
                                const int nt = t + static_cast<int>(ti_g.tot);
                                if (nt > rc_o_) {
                                    continue;
                                }
                                const u8 na_g =
                                    aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const hydra3::v8_dfa::TermInfo ti_gp =
                                    terms[static_cast<u16>(pk & 0xFFFFU)];
                                const u8 na_gp =
                                    aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                if (gl_at(pos + 1, nidx, nt) != 0U) {
                                    gl_at(pos, idx, t) = 1U;
                                    state_live[ti_idx] = 1U;
                                }
                            }
                        }
                    }
                    for (int r = dag.n_layers - 1; r >= 0; --r) {
                        const int face = f_off + r;
                        const int cap = static_cast<int>(orig_cap_[face]);
                        const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                        const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                        u8 max_c = out_usable_cap[face];
                        for (u32 ui = u_beg; ui < u_end; ++ui) {
                            if (fm[ui] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const auto& row = dag.fwd[ui];
                            u8 u_lv = 0U;
                            for (int c = 0; c <= cap; ++c) {
                                const u32 ni = row[static_cast<std::size_t>(c)];
                                if (ni != detail_v8_mwd::kInvalidPair && state_live[ni] != 0U) {
                                    u_lv = 1U;
                                    if (static_cast<u8>(c) > max_c) {
                                        max_c = static_cast<u8>(c);
                                    }
                                }
                            }
                            state_live[ui] = u_lv;
                        }
                        out_usable_cap[face] = max_c;
                    }
                }
            }
        }

        if (max_koku > detail_v8_mwd::kNegInf) {
            if (koku_13_live) {
                for (int i = 0; i < 13; ++i) {
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    if (out_usable_cap[f] < 1U) {
                        out_usable_cap[f] = 1U;
                    }
                }
            }
            for (int m = 0; m < 13; ++m) {
                if (!koku_m_live[m]) {
                    continue;
                }
                for (int i = 0; i < 13; ++i) {
                    if (i == m) {
                        continue;
                    }
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    const u8 c_need = (orig_cap_[f] >= 2U) ? 2U : 1U;
                    if (c_need > out_usable_cap[f]) {
                        out_usable_cap[f] = c_need;
                    }
                }
            }
        }
        return true;
    }

    void compute_base_marginals(
        const MarkedGenbutsuAutomaton& aut,
        double out_e_cnt[kTileFaces]
    ) const noexcept {
        const double inv_z = 1.0 / z_base_total_hat_;
        if (z_sc_base_hat_ > 0.0) {
            double b_grp[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    group_dp_base_at(4, agg, rc_o_) > 0.0) {
                    b_grp[4][agg][rc_o_] = inv_z;
                }
            }
            const int cmode = allow_chii_ ? 1 : 0;
            double b_term[4][kMarkedSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const double* const z_g = (g < 3)
                    ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                    : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;
                const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

                u8 active_q[kMarkedSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > 0.0) {
                        active_q[n_active++] = static_cast<u8>(q);
                    }
                }
                for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                    if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                        if (bg_next == 0.0) {
                            continue;
                        }
                        for (u16 ai = 0U; ai < n_active; ++ai) {
                            const u8 q = active_q[ai];
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                            if (mask == 0ULL) {
                                continue;
                            }
                            const double zq_bg = z_g[q] * bg_next;
                            double sum_f = 0.0;
                            while (mask != 0ULL) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1ULL);
                                const double fg = group_dp_base_at(g, static_cast<int>(pa), prev_t);
                                if (fg > 0.0) {
                                    sum_f += fg;
                                    if (g > 0) {
                                        b_grp[g][pa][prev_t] += zq_bg;
                                    }
                                }
                            }
                            if (sum_f > 0.0) {
                                b_term[g][q] += sum_f * bg_next;
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 3; ++m) {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
                aut.suit().backward_marginals(
                    eff_cap_base_ + m * 9,
                    b_pow_base_ + m * 9,
                    suit_f_base_ptr(m),
                    b_term[m],
                    gm,
                    rc_o_,
                    out_e_cnt + m * 9
                );
            }
            const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
            aut.honor().backward_marginals(
                eff_cap_base_ + 27,
                b_pow_base_ + 27,
                hon_f_base_,
                b_term[3],
                hgm,
                rc_o_,
                out_e_cnt + 27
            );
        }
        if (allow_koku_ && z_koku_base_hat_ > 0.0) {
            detail_v8_mwd::accumulate_kokushi_marginals(koku_w_base_, inv_z, out_e_cnt);
        }
    }

    bool compute_forced_marginals(
        const MarkedGenbutsuAutomaton& aut,
        double out_e_cnt[kTileFaces]
    ) const noexcept {
        if (prepared_for_mis_ || !forced_prepared_ || !has_forced_ || out_e_cnt == nullptr) {
            return false;
        }
        const double inv_zf = 1.0 / z_forced_hat_;
        if (z_sc_forced_hat_ > 0.0) {
            double f_grp[5][detail_v8_mwd::kNumAggFlip][kMaxConcealed + 1] = {};
            const u8 init_agg = allow_chii_ ? 0U : 3U;
            const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
            f_grp[0][init_idx][0] = 1.0;

            const int cmode = allow_chii_ ? 1 : 0;
            for (int pos = 0; pos < 4; ++pos) {
                const int g = perm_[pos];
                const int f_off = detail_v8_mwd::group_face_offset(g);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;

                if (pos < n_target_) {
                    const auto& dag = active_dag(pos);
                    const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
                    const u32 t_beg = dag.term_begin();
                    const u32 t_end = dag.term_end();
                    double* const b_buf = scratch_bwd_.data();
                    for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                        b_buf[ti_idx] = 0.0;
                    }

                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            const double fg = f_grp[pos][idx][t];
                            if (fg == 0.0) {
                                continue;
                            }
                            for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                                const double zp = fw[ti_idx];
                                if (zp == 0.0) {
                                    continue;
                                }
                                const u32 pk = dag.state_pairs[ti_idx];
                                const hydra3::v8_dfa::TermInfo ti_g =
                                    terms[static_cast<u16>(pk >> 16U)];
                                const int nt = t + static_cast<int>(ti_g.tot);
                                if (nt > rc_o_) {
                                    continue;
                                }
                                const u8 na_g =
                                    aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const hydra3::v8_dfa::TermInfo ti_gp =
                                    terms[static_cast<u16>(pk & 0xFFFFU)];
                                const u8 na_gp =
                                    aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                if (pos < 3) {
                                    f_grp[pos + 1][nidx][nt] += fg * zp;
                                }
                                const double dn = d_grp_at(pos + 1, nidx, nt);
                                if (dn > 0.0) {
                                    b_buf[ti_idx] += fg * dn * inv_zf;
                                }
                            }
                        }
                    }

                    for (int r = dag.n_layers - 1; r >= 0; --r) {
                        const int face = f_off + r;
                        const int cap = static_cast<int>(eff_cap_forced_[face]);
                        const double* const wp = b_pow_forced_[face];
                        const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                        const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                        double e_face = 0.0;
                        for (u32 ui = u_beg; ui < u_end; ++ui) {
                            const double fu = fw[ui];
                            if (fu == 0.0) {
                                b_buf[ui] = 0.0;
                                continue;
                            }
                            const auto& row = dag.fwd[ui];
                            const u32 ni0 = row[0];
                            double bu = (ni0 != detail_v8_mwd::kInvalidPair) ? b_buf[ni0] : 0.0;
                            double fu_e = 0.0;
                            for (int c = 1; c <= cap; ++c) {
                                const u32 ni = row[static_cast<std::size_t>(c)];
                                if (ni != detail_v8_mwd::kInvalidPair) {
                                    const double wb = wp[c] * b_buf[ni];
                                    bu += wb;
                                    fu_e += static_cast<double>(c) * wb;
                                }
                            }
                            if (fu_e > 0.0) {
                                e_face += fu * fu_e;
                            }
                            b_buf[ui] = bu;
                        }
                        out_e_cnt[face] = e_face;
                    }
                } else {
                    const double* const f_nt = forced_nontarget_f_ptr(g);
                    const double* const z_g = (g < 3) ? (f_nt + aut.suit().layer_off[kSuitRanks])
                                                      : (f_nt + aut.honor().layer_off[kHonorFaces]);
                    const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                              : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

                    double b_term[kMarkedSuitTermCap] = {};
                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                            continue;
                        }
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            const double fg = f_grp[pos][idx][t];
                            if (fg == 0.0) {
                                continue;
                            }
                            for (u16 q = 0U; q < q_end; ++q) {
                                const double zq = z_g[q];
                                if (zq == 0.0) {
                                    continue;
                                }
                                const hydra3::v8_dfa::TermInfo ti = terms[q];
                                const int nt = t + static_cast<int>(ti.tot);
                                if (nt > rc_o_) {
                                    break;
                                }
                                const u8 na_g = aut.fwd_agg(cmode, agg_g, ti.std_cls, ti.chii_cls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const u8 na_gp =
                                    aut.fwd_agg(cmode, agg_gp, ti.std_cls, ti.chii_cls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                                    continue;
                                }
                                if (pos < 3) {
                                    f_grp[pos + 1][nidx][nt] += fg * zq;
                                }
                                const double dn = d_grp_at(pos + 1, nidx, nt);
                                if (dn > 0.0) {
                                    b_term[q] += fg * dn * inv_zf;
                                }
                            }
                        }
                    }

                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        aut.suit().backward_marginals(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_nt,
                            b_term,
                            gm,
                            rc_o_,
                            out_e_cnt + f_off
                        );
                    } else {
                        aut.honor().backward_marginals(
                            eff_cap_forced_ + f_off,
                            b_pow_forced_ + f_off,
                            f_nt,
                            b_term,
                            gm,
                            rc_o_,
                            out_e_cnt + f_off
                        );
                    }
                }
            }
        }
        if (allow_koku_ && z_koku_forced_hat_ > 0.0) {
            detail_v8_mwd::accumulate_kokushi_marginals(koku_w_forced_, inv_zf, out_e_cnt);
        }
        return true;
    }
};

class MarkedDoraWorkspace {
public:
    bool prepare_forced_wait_hv_for_mis(
        const MarkedGenbutsuAutomaton& aut,
        const UnifiedTenpaiDfa& fast_dfa,
        const detail_v8_mwd::SharedTargetPairDags& shared_dags,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        const u8 dora_mult34[kTileFaces],
        u8 d_meld,
        u8 red_unseen_mask3,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true,
        double delta_red = 0.0
    ) {
        reset_state();
        if (avail34 == nullptr || dora_mult34 == nullptr ||
            !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
            return false;
        }
        if (std::isnan(delta_red) || (std::isinf(delta_red) && delta_red > 0.0)) {
            return false;
        }

        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chii;
        allow_koku_ = (rc_o == 13) && allow_koku;
        include_copy_mult_ = include_copy_mult;
        genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
        req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
        gp_mask_ = genbutsu_mask_ | req_eff_mask_;
        d_meld_ = d_meld;
        d_init_ = (static_cast<int>(d_meld) >= 3) ? 3 : static_cast<int>(d_meld);
        delta_red_ = delta_red;
        fast_dfa_ = &fast_dfa;
        theta_ = theta;
        std::memcpy(dora_mult34_, dora_mult34, kTileFaces);

        double max_lb = detail_v8_mwd::kNegInf;
        min_lb_ = detail_v8_mwd::kPosInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            const double th = theta[static_cast<std::size_t>(t)];
            if (cap > 0U && std::isfinite(th)) {
                orig_cap_[t] = cap;
                lb_[t] = th;
                min_lb_ = (th < min_lb_) ? th : min_lb_;
                max_lb = (th > max_lb) ? th : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap_[t] = 0U;
                lb_[t] = detail_v8_mwd::kNegInf;
            }
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
            return false;
        }

        eff_red_mask3_ = 0U;
        for (int m = 0; m < 3; ++m) {
            if (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
                orig_cap_[detail_v8_mwd::kRedFaces[m]] > 0U) {
                eff_red_mask3_ = static_cast<u8>(eff_red_mask3_ | (1U << static_cast<unsigned>(m)));
            }
        }

        if (req_eff_mask_ == 0ULL) {
            prepared_ = true;
            has_forced_hv_ = false;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }

        bool dags_match = shared_dags.valid && shared_dags.rc_o == rc_o_ &&
            shared_dags.genbutsu_mask == genbutsu_mask_ &&
            shared_dags.req_eff_mask == req_eff_mask_;
        if (dags_match) {
            for (int t = 0; t < kTileFaces; ++t) {
                if (avail_clamped_[t] > shared_dags.avail_clamped[static_cast<std::size_t>(t)]) {
                    dags_match = false;
                    break;
                }
            }
        }
        if (dags_match) {
            external_dags_ = shared_dags.dags.data();
            n_target_ = shared_dags.n_target;
            std::memcpy(perm_, shared_dags.perm, sizeof(perm_));
        } else {
            external_dags_ = nullptr;
            n_target_ = 0;
            for (int g = 0; g < 4; ++g) {
                if (detail_v8_mwd::group_mask(req_eff_mask_, g) != 0U) {
                    perm_[n_target_++] = g;
                }
            }
            int fill = n_target_;
            for (int g = 0; g < 4; ++g) {
                if (detail_v8_mwd::group_mask(req_eff_mask_, g) == 0U) {
                    perm_[fill++] = g;
                }
            }
        }
        n_nontarget_suits_ = 0;
        suit_slot_.fill(-1);
        nontarget_uses_fast_.fill(false);
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            if (g < 3) {
                suit_slot_[static_cast<std::size_t>(g)] = n_nontarget_suits_++;
            }
            nontarget_uses_fast_[static_cast<std::size_t>(g)] =
                (detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
        }

        const std::size_t need_suit_buf =
            static_cast<std::size_t>(n_nontarget_suits_) * kMarkedSuitStateCap;
        if (suit_f_dora_buf_.size() < need_suit_buf) {
            suit_f_dora_buf_.resize(need_suit_buf);
        }

        same_lb_ = (min_lb_ == max_lb) && (delta_red_ == 0.0);
        if (same_lb_) {
            log_scale_base_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb_);
            log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }
        log_scale_forced_ = log_scale_base_;
        forced_rescaled_ = false;

        weights_ok_base_ = build_dora_weights(orig_cap_, log_scale_base_, same_lb_);
        if (weights_ok_base_) {
            run_dora_forward_all(aut, false);
            run_forced_hv_bwd(aut);
        } else {
            z_forced_hv_hat_ = detail_v8_mwd::kPosInf;
        }

        const bool forced_provably_empty = weights_ok_base_ && (z_forced_hv_hat_ == 0.0) &&
            (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
        const bool needs_forced_tropical = !forced_provably_empty &&
            (!weights_ok_base_ || !std::isfinite(z_forced_hv_hat_) || z_forced_hv_hat_ < 1.0e-100 ||
             z_forced_hv_hat_ > 1.0e+100);
        if (needs_forced_tropical) {
            weights_ok_base_ = false;
            u8 usable_cap_hv[kTileFaces] = {};
            double max_log_w_hv = detail_v8_mwd::kNegInf;
            if (!run_forced_hv_tropical_max_dp(aut, usable_cap_hv, max_log_w_hv)) {
                prepared_ = true;
                has_forced_hv_ = false;
                z_sc_forced_hv_hat_ = 0.0;
                z_koku_forced_hv_hat_ = 0.0;
                z_forced_hv_hat_ = 0.0;
                log_z_forced_hv_ = detail_v8_mwd::kNegInf;
                prob_forced_hv_ = 0.0;
                return true;
            }
            log_scale_forced_ = max_log_w_hv / static_cast<double>(rc_o_);
            if (!build_dora_weights(usable_cap_hv, log_scale_forced_, false)) {
                prepared_ = true;
                has_forced_hv_ = false;
                z_sc_forced_hv_hat_ = 0.0;
                z_koku_forced_hv_hat_ = 0.0;
                z_forced_hv_hat_ = 0.0;
                log_z_forced_hv_ = detail_v8_mwd::kNegInf;
                prob_forced_hv_ = 0.0;
                return true;
            }
            forced_rescaled_ = true;
            run_dora_forward_all(aut, false);
            run_forced_hv_bwd(aut);
        }

        prepared_ = true;
        if (z_forced_hv_hat_ > 0.0 && std::isfinite(z_forced_hv_hat_)) {
            const double lzf_hat = std::log(z_forced_hv_hat_);
            const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
            if (std::isfinite(lzf)) {
                log_z_forced_hv_hat_ = lzf_hat;
                log_z_forced_hv_ = lzf;
                prob_forced_hv_ = 0.0;
                has_forced_hv_ = true;
                return true;
            }
        }

        has_forced_hv_ = false;
        z_sc_forced_hv_hat_ = 0.0;
        z_koku_forced_hv_hat_ = 0.0;
        z_forced_hv_hat_ = 0.0;
        log_z_forced_hv_ = detail_v8_mwd::kNegInf;
        prob_forced_hv_ = 0.0;
        return true;
    }

    detail_v8_mwd::DoraScalarForwardExport export_scalar_forward() const noexcept {
        detail_v8_mwd::DoraScalarForwardExport out{};
        if (!prepared_ || !weights_ok_base_ || forced_rescaled_ || delta_red_ != 0.0 ||
            req_eff_mask_ == 0ULL || external_dags_ == nullptr) {
            return out;
        }
        out.valid = true;
        out.rc_o = rc_o_;
        out.include_copy_mult = include_copy_mult_;
        out.genbutsu_mask = genbutsu_mask_;
        out.req_eff_mask = req_eff_mask_;
        out.log_scale_base = log_scale_base_;
        out.external_dags = external_dags_;
        out.n_target = n_target_;
        for (int g = 0; g < 4; ++g) {
            out.nontarget_uses_fast[g] = nontarget_uses_fast_[static_cast<std::size_t>(g)];
        }
        std::memcpy(out.avail_clamped.data(), avail_clamped_, kTileFaces);
        out.theta = theta_;
        out.eff_cap = eff_cap_;
        out.w0 = w0_;
        out.w1 = w1_;
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            out.nontarget_f[g] = nontarget_f_dora_ptr(g);
        }
        for (int pos = 0; pos < n_target_; ++pos) {
            const auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
            out.target_fwd_dora[pos] = fw.data();
            out.target_n_states[pos] = active_dag(pos).num_states();
        }
        return out;
    }

    bool prepare_forced_wait_hv(
        const MarkedGenbutsuAutomaton& aut,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        u64 req_wait_mask,
        const u8 dora_mult34[kTileFaces],
        u8 d_meld,
        u8 red_unseen_mask3,
        bool allow_chii = true,
        bool allow_koku = true,
        bool include_copy_mult = true,
        double delta_red = 0.0
    ) {
        reset_state();
        if (avail34 == nullptr || dora_mult34 == nullptr ||
            !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
            return false;
        }
        if (std::isnan(delta_red) || (std::isinf(delta_red) && delta_red > 0.0)) {
            return false;
        }

        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chii;
        allow_koku_ = (rc_o == 13) && allow_koku;
        include_copy_mult_ = include_copy_mult;
        genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
        req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
        gp_mask_ = genbutsu_mask_ | req_eff_mask_;
        d_meld_ = d_meld;
        d_init_ = (static_cast<int>(d_meld) >= 3) ? 3 : static_cast<int>(d_meld);
        delta_red_ = delta_red;
        fast_dfa_ = &UnifiedTenpaiDfa::global();
        theta_ = theta;
        std::memcpy(dora_mult34_, dora_mult34, kTileFaces);

        double max_lb = detail_v8_mwd::kNegInf;
        min_lb_ = detail_v8_mwd::kPosInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            const double th = theta[static_cast<std::size_t>(t)];
            if (cap > 0U && std::isfinite(th)) {
                orig_cap_[t] = cap;
                lb_[t] = th;
                min_lb_ = (th < min_lb_) ? th : min_lb_;
                max_lb = (th > max_lb) ? th : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap_[t] = 0U;
                lb_[t] = detail_v8_mwd::kNegInf;
            }
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
            return false;
        }

        eff_red_mask3_ = 0U;
        for (int m = 0; m < 3; ++m) {
            if (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
                orig_cap_[detail_v8_mwd::kRedFaces[m]] > 0U) {
                eff_red_mask3_ = static_cast<u8>(eff_red_mask3_ | (1U << static_cast<unsigned>(m)));
            }
        }

        n_target_ = 0;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff_mask_, g) != 0U) {
                perm_[n_target_++] = g;
            }
        }
        int fill = n_target_;
        for (int g = 0; g < 4; ++g) {
            if (detail_v8_mwd::group_mask(req_eff_mask_, g) == 0U) {
                perm_[fill++] = g;
            }
        }
        n_nontarget_suits_ = 0;
        suit_slot_.fill(-1);
        nontarget_uses_fast_.fill(false);
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            if (g < 3) {
                suit_slot_[static_cast<std::size_t>(g)] = n_nontarget_suits_++;
            }
            nontarget_uses_fast_[static_cast<std::size_t>(g)] =
                (fast_dfa_ != nullptr && detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
        }

        const std::size_t need_suit_buf =
            static_cast<std::size_t>(n_nontarget_suits_) * kMarkedSuitStateCap;
        if (suit_f_dora_buf_.size() < need_suit_buf) {
            suit_f_dora_buf_.resize(need_suit_buf);
        }

        same_lb_ = (min_lb_ == max_lb) && (delta_red_ == 0.0);
        if (same_lb_) {
            log_scale_base_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb_);
            log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool weights_ok = build_dora_weights(orig_cap_, log_scale_base_, same_lb_);
        weights_ok_base_ = weights_ok;
        if (weights_ok) {
            run_dora_forward_all(aut, true);
        }

        const bool provably_empty = weights_ok && (z_base_total_hat_ == 0.0) &&
            (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
        const bool needs_base_tropical = !provably_empty &&
            (!weights_ok || !std::isfinite(z_base_total_hat_) || z_base_total_hat_ < 1.0e-100 ||
             z_base_total_hat_ > 1.0e+100);
        if (needs_base_tropical) {
            weights_ok_base_ = false;
            u8 usable_cap_base[kTileFaces] = {};
            double max_log_w_base = detail_v8_mwd::kNegInf;
            if (!run_base_tropical_max_dp(aut, usable_cap_base, max_log_w_base)) {
                return false;
            }
            log_scale_base_ = max_log_w_base / static_cast<double>(rc_o_);
            if (!build_dora_weights(usable_cap_base, log_scale_base_, false)) {
                return false;
            }
            run_dora_forward_all(aut, true);
        }

        if (z_base_total_hat_ <= 0.0 || !std::isfinite(z_base_total_hat_)) {
            return false;
        }
        const double lzb_hat = std::log(z_base_total_hat_);
        const double lzb = lzb_hat + static_cast<double>(rc_o_) * log_scale_base_;
        if (!std::isfinite(lzb)) {
            return false;
        }
        log_z_base_total_ = lzb;
        prepared_ = true;

        if (req_eff_mask_ == 0ULL) {
            has_forced_hv_ = false;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }

        log_scale_forced_ = log_scale_base_;
        forced_rescaled_ = false;
        run_forced_hv_bwd(aut);

        const bool forced_provably_empty = (z_forced_hv_hat_ == 0.0) &&
            (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
        const bool needs_forced_tropical = !forced_provably_empty &&
            (!std::isfinite(z_forced_hv_hat_) || z_forced_hv_hat_ < 1.0e-100 ||
             z_forced_hv_hat_ > 1.0e+100);
        if (needs_forced_tropical) {
            weights_ok_base_ = false;
            u8 usable_cap_hv[kTileFaces] = {};
            double max_log_w_hv = detail_v8_mwd::kNegInf;
            if (!run_forced_hv_tropical_max_dp(aut, usable_cap_hv, max_log_w_hv)) {
                has_forced_hv_ = false;
                z_sc_forced_hv_hat_ = 0.0;
                z_koku_forced_hv_hat_ = 0.0;
                z_forced_hv_hat_ = 0.0;
                log_z_forced_hv_ = detail_v8_mwd::kNegInf;
                prob_forced_hv_ = 0.0;
                return true;
            }
            log_scale_forced_ = max_log_w_hv / static_cast<double>(rc_o_);
            if (!build_dora_weights(usable_cap_hv, log_scale_forced_, false)) {
                has_forced_hv_ = false;
                z_sc_forced_hv_hat_ = 0.0;
                z_koku_forced_hv_hat_ = 0.0;
                z_forced_hv_hat_ = 0.0;
                log_z_forced_hv_ = detail_v8_mwd::kNegInf;
                prob_forced_hv_ = 0.0;
                return true;
            }
            forced_rescaled_ = true;
            run_dora_forward_all(aut, false);
            run_forced_hv_bwd(aut);
        }

        if (z_forced_hv_hat_ > 0.0 && std::isfinite(z_forced_hv_hat_)) {
            const double lzf_hat = std::log(z_forced_hv_hat_);
            const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
            if (std::isfinite(lzf)) {
                log_z_forced_hv_hat_ = lzf_hat;
                log_z_forced_hv_ = lzf;
                if (!forced_rescaled_) {
                    prob_forced_hv_ =
                        detail_v8_mwd::clamp_prob01(z_forced_hv_hat_ / z_base_total_hat_);
                } else {
                    prob_forced_hv_ =
                        detail_v8_mwd::clamp_prob01(std::exp(lzf - log_z_base_total_));
                }
                has_forced_hv_ = true;
                return true;
            }
        }

        has_forced_hv_ = false;
        z_sc_forced_hv_hat_ = 0.0;
        z_koku_forced_hv_hat_ = 0.0;
        z_forced_hv_hat_ = 0.0;
        log_z_forced_hv_ = detail_v8_mwd::kNegInf;
        prob_forced_hv_ = 0.0;
        return true;
    }

    void z_dora_buckets_base(double out_z4[4]) const noexcept {
        if (out_z4 == nullptr) {
            return;
        }
        if (!prepared_) {
            out_z4[0] = 0.0;
            out_z4[1] = 0.0;
            out_z4[2] = 0.0;
            out_z4[3] = 0.0;
            return;
        }
        const double shift = static_cast<double>(rc_o_) * log_scale_base_;
        if (shift == 0.0) {
            for (int d = 0; d < 4; ++d) {
                out_z4[d] = z_base_d_hat_[d];
            }
            return;
        }
        if (log_z_base_total_ >= -680.0 && log_z_base_total_ <= 680.0) {
            if (std::fabs(shift) <= 600.0) {
                const double scale = std::exp(shift);
                if (std::isfinite(scale) && scale > 0.0) {
                    bool ok = true;
                    double tmp[4];
                    for (int d = 0; d < 4; ++d) {
                        tmp[d] = z_base_d_hat_[d] * scale;
                        if (!std::isfinite(tmp[d])) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        for (int d = 0; d < 4; ++d) {
                            out_z4[d] = tmp[d];
                        }
                        return;
                    }
                }
            }
            for (int d = 0; d < 4; ++d) {
                out_z4[d] =
                    (z_base_d_hat_[d] > 0.0) ? std::exp(std::log(z_base_d_hat_[d]) + shift) : 0.0;
            }
            return;
        }
        for (int d = 0; d < 4; ++d) {
            out_z4[d] = z_base_d_hat_[d];
        }
    }

    double log_z_base_total() const noexcept {
        return prepared_ ? log_z_base_total_ : detail_v8_mwd::kNegInf;
    }

    double log_z_forced_hv() const noexcept {
        return (prepared_ && has_forced_hv_) ? log_z_forced_hv_ : detail_v8_mwd::kNegInf;
    }

    double prob_forced_hv() const noexcept {
        return (prepared_ && has_forced_hv_) ? prob_forced_hv_ : 0.0;
    }

    bool has_forced_hv_hand() const noexcept {
        return prepared_ && has_forced_hv_;
    }

    // Single-thread-per-workspace ownership: mutates internal `mutable` scratch vectors
    // (`rev_term_*`, `rev_edge_*`) while `const`, so callers must not invoke concurrently
    // on the same workspace instance.
    bool sample_forced_hv(
        const MarkedGenbutsuAutomaton& aut,
        u64& rng,
        u8 out_h34[kTileFaces],
        u8& out_red_mask3,
        double* out_log_q_fb = nullptr
    ) const noexcept {
        out_red_mask3 = 0U;
        if (!prepared_ || !has_forced_hv_ || out_h34 == nullptr) {
            return false;
        }
        double log_q = 0.0;
        double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;

        if (z_koku_forced_hv_hat_ > 0.0) {
            const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_forced_hv_hat_;
            if (z_sc_forced_hv_hat_ <= 0.0 || u_branch >= z_sc_forced_hv_hat_) {
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(z_koku_forced_hv_hat_) - log_z_forced_hv_hat_;
                }
                detail_v8_mwd::sample_kokushi_from_weights(
                    koku_w_forced_hv_,
                    z_koku_forced_hv_hat_,
                    rng,
                    out_h34,
                    lq_ptr
                );
                if (out_log_q_fb != nullptr) {
                    *out_log_q_fb = log_q;
                }
                return true;
            }
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_sc_forced_hv_hat_) - log_z_forced_hv_hat_;
            }
        }

        std::memset(out_h34, 0, kTileFaces);
        const int cmode = allow_chii_ ? 1 : 0;
        u8 cur_idx =
            detail_v8_mwd::kAggFlip.to_idx[static_cast<std::size_t>(allow_chii_ ? 0U : 3U)][0];
        int cur_t = 0;
        int cur_d = d_init_;

        for (int pos = 0; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[cur_idx];
            const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[cur_idx];

            if (pos < n_target_) {
                const auto& dag = active_dag(pos);
                const auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();

                int n_cand = 0;
                double sum_w = 0.0;
                for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                    const DoraVec& zq = fw[ti_idx];
                    if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                        continue;
                    }
                    const u32 pk = dag.state_pairs[ti_idx];
                    const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                    const int nt = cur_t + static_cast<int>(ti_g.tot);
                    if (nt > rc_o_) {
                        continue;
                    }
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    const DoraVec& dn = d_grp_dora_at(pos + 1, nidx, nt);
                    for (int dg = 0; dg < detail_v8_mwd::kNumDoraStates; ++dg) {
                        const double zd = zq[static_cast<std::size_t>(dg)];
                        if (zd == 0.0) {
                            continue;
                        }
                        const int nd = detail_v8_mwd::sat3_add(cur_d, dg);
                        const double d_nxt = dn[static_cast<std::size_t>(nd)];
                        if (d_nxt > 0.0) {
                            const double wc = zd * d_nxt;
                            if (wc > 0.0) {
                                rev_term_ti_[static_cast<std::size_t>(n_cand)] = ti_idx;
                                rev_term_dg_[static_cast<std::size_t>(n_cand)] =
                                    static_cast<u8>(dg);
                                rev_term_nidx_[static_cast<std::size_t>(n_cand)] = nidx;
                                rev_term_tot_[static_cast<std::size_t>(n_cand)] = ti_g.tot;
                                rev_term_w_[static_cast<std::size_t>(n_cand)] = wc;
                                ++n_cand;
                                sum_w += wc;
                            }
                        }
                    }
                }
                if (n_cand == 0 || !(sum_w > 0.0)) {
                    return false;
                }

                const int ci = (n_cand == 1) ? 0
                                             : hydra3::v8_dfa::detail::sample_discrete(
                                                   rev_term_w_.data(),
                                                   n_cand,
                                                   sum_w,
                                                   rng
                                               );
                u32 v = rev_term_ti_[static_cast<std::size_t>(ci)];
                const int chosen_dg = static_cast<int>(rev_term_dg_[static_cast<std::size_t>(ci)]);
                const u8 chosen_nidx = rev_term_nidx_[static_cast<std::size_t>(ci)];
                const u8 chosen_tot = rev_term_tot_[static_cast<std::size_t>(ci)];
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(rev_term_w_[static_cast<std::size_t>(ci)]) - std::log(sum_w);
                }

                int cur_dg = chosen_dg;
                for (int r = dag.n_layers - 1; r >= 0; --r) {
                    const int face = f_off + r;
                    const u8 cap = eff_cap_[face];
                    const double* const w0_r = w0_[face];
                    const double* const w1_r = w1_[face];
                    const u8* const d0_r = d0_[face];
                    const u8* const d1_r = d1_[face];
                    const u32 e_beg = dag.rev_offsets[v];
                    const u32 e_end = dag.rev_offsets[v + 1U];

                    int n_e = 0;
                    double total_in = 0.0;
                    for (u32 ei = e_beg; ei < e_end; ++ei) {
                        const u32 pe = dag.rev_edges[ei];
                        const u8 ec = detail_v8_mwd::TargetPairDag::unpack_rev_count(pe);
                        if (ec > cap) {
                            continue;
                        }
                        const u32 ep = detail_v8_mwd::TargetPairDag::unpack_rev_prev(pe);
                        const DoraVec& fp = fw[ep];
                        double w_edge = 0.0;
                        const double wt0 = w0_r[ec];
                        if (wt0 > 0.0) {
                            w_edge += detail_v8_mwd::dora_pred_sum(
                                          fp,
                                          cur_dg,
                                          static_cast<int>(d0_r[ec])
                                      ) *
                                wt0;
                        }
                        const double wt1 = w1_r[ec];
                        if (wt1 > 0.0) {
                            w_edge += detail_v8_mwd::dora_pred_sum(
                                          fp,
                                          cur_dg,
                                          static_cast<int>(d1_r[ec])
                                      ) *
                                wt1;
                        }
                        if (w_edge > 0.0) {
                            rev_edge_w_[static_cast<std::size_t>(n_e)] = w_edge;
                            rev_edge_pe_[static_cast<std::size_t>(n_e)] = pe;
                            ++n_e;
                            total_in += w_edge;
                        }
                    }
                    if (n_e == 0 || !(total_in > 0.0)) {
                        return false;
                    }

                    const int ei_pick = (n_e == 1) ? 0
                                                   : hydra3::v8_dfa::detail::sample_discrete(
                                                         rev_edge_w_.data(),
                                                         n_e,
                                                         total_in,
                                                         rng
                                                     );
                    const u32 chosen_pe = rev_edge_pe_[static_cast<std::size_t>(ei_pick)];
                    const u8 ec = detail_v8_mwd::TargetPairDag::unpack_rev_count(chosen_pe);
                    const u32 ep = detail_v8_mwd::TargetPairDag::unpack_rev_prev(chosen_pe);
                    const DoraVec& fp = fw[ep];

                    double sub_w[8] = {};
                    int sub_red[8] = {};
                    int sub_dp[8] = {};
                    int n_sub = 0;
                    double sub_tot = 0.0;
                    const double wt0 = w0_r[ec];
                    if (wt0 > 0.0) {
                        const int del = static_cast<int>(d0_r[ec]);
                        for (int dp = 0; dp < detail_v8_mwd::kNumDoraStates; ++dp) {
                            if (detail_v8_mwd::sat3_add(dp, del) == cur_dg) {
                                const double fval = fp[static_cast<std::size_t>(dp)] * wt0;
                                if (fval > 0.0) {
                                    sub_w[n_sub] = fval;
                                    sub_red[n_sub] = 0;
                                    sub_dp[n_sub] = dp;
                                    ++n_sub;
                                    sub_tot += fval;
                                }
                            }
                        }
                    }
                    const double wt1 = w1_r[ec];
                    if (wt1 > 0.0) {
                        const int del = static_cast<int>(d1_r[ec]);
                        for (int dp = 0; dp < detail_v8_mwd::kNumDoraStates; ++dp) {
                            if (detail_v8_mwd::sat3_add(dp, del) == cur_dg) {
                                const double fval = fp[static_cast<std::size_t>(dp)] * wt1;
                                if (fval > 0.0) {
                                    sub_w[n_sub] = fval;
                                    sub_red[n_sub] = 1;
                                    sub_dp[n_sub] = dp;
                                    ++n_sub;
                                    sub_tot += fval;
                                }
                            }
                        }
                    }
                    if (n_sub == 0 || !(sub_tot > 0.0)) {
                        return false;
                    }

                    const int si = (n_sub == 1)
                        ? 0
                        : hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
                    out_h34[face] = ec;
                    if (sub_red[si] != 0) {
                        assert(g < 3 && r == 4);
                        out_red_mask3 =
                            static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(g)));
                    }
                    if (out_log_q_fb != nullptr) {
                        log_q += std::log(sub_w[si]) - std::log(total_in);
                    }
                    v = ep;
                    cur_dg = sub_dp[si];
                }
                assert(v == 0U && cur_dg == 0);
                cur_idx = chosen_nidx;
                cur_t += static_cast<int>(chosen_tot);
                cur_d = detail_v8_mwd::sat3_add(cur_d, chosen_dg);
            } else {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const auto* const f_grp = nontarget_f_dora_ptr(g);
                const auto* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_ - cur_t);

                constexpr int kMaxDoraTermCands =
                    static_cast<int>(kMarkedSuitTermCap) * detail_v8_mwd::kNumDoraStates;
                u8 cand_q[kMaxDoraTermCands] = {};
                u8 cand_dg[kMaxDoraTermCands] = {};
                u8 cand_nidx[kMaxDoraTermCands] = {};
                double cand_w[kMaxDoraTermCands] = {};
                int n_cand = 0;
                double sum_w = 0.0;

                for (u16 q = 0U; q < q_end; ++q) {
                    const auto& zq = z_g[q];
                    if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                    const u8 scls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                        : ti.std_cls;
                    const u8 ccls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                        : ti.chii_cls;
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    const int nt = cur_t + static_cast<int>(ti.tot);
                    const auto& dn = d_grp_dora_at(pos + 1, nidx, nt);
                    for (int dg = 0; dg < detail_v8_mwd::kNumDoraStates; ++dg) {
                        const double zd = zq[static_cast<std::size_t>(dg)];
                        if (zd == 0.0) {
                            continue;
                        }
                        const int nd = detail_v8_mwd::sat3_add(cur_d, dg);
                        const double d_nxt = dn[static_cast<std::size_t>(nd)];
                        if (d_nxt > 0.0) {
                            const double wc = zd * d_nxt;
                            if (wc > 0.0) {
                                cand_q[n_cand] = static_cast<u8>(q);
                                cand_dg[n_cand] = static_cast<u8>(dg);
                                cand_nidx[n_cand] = nidx;
                                cand_w[n_cand] = wc;
                                ++n_cand;
                                sum_w += wc;
                            }
                        }
                    }
                }
                if (n_cand == 0 || !(sum_w > 0.0)) {
                    return false;
                }

                const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, sum_w, rng);
                const u8 q = cand_q[ci];
                const int dg = static_cast<int>(cand_dg[ci]);
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(cand_w[ci]) - std::log(sum_w);
                }

                if (is_fast) {
                    if (g < 3) {
                        detail_v8_mwd::reverse_sample_dora_fast_table(
                            fast_dfa_->suit(),
                            g,
                            eff_cap_ + f_off,
                            w0_ + f_off,
                            w1_ + f_off,
                            d0_ + f_off,
                            d1_ + f_off,
                            f_grp,
                            q,
                            dg,
                            rng,
                            out_h34 + f_off,
                            out_red_mask3,
                            lq_ptr
                        );
                    } else {
                        detail_v8_mwd::reverse_sample_dora_fast_table(
                            fast_dfa_->honor(),
                            g,
                            eff_cap_ + f_off,
                            w0_ + f_off,
                            w1_ + f_off,
                            d0_ + f_off,
                            d1_ + f_off,
                            f_grp,
                            q,
                            dg,
                            rng,
                            out_h34 + f_off,
                            out_red_mask3,
                            lq_ptr
                        );
                    }
                } else {
                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        detail_v8_mwd::reverse_sample_dora_table(
                            aut.suit(),
                            g,
                            eff_cap_ + f_off,
                            w0_ + f_off,
                            w1_ + f_off,
                            d0_ + f_off,
                            d1_ + f_off,
                            f_grp,
                            gm,
                            q,
                            dg,
                            rng,
                            out_h34 + f_off,
                            out_red_mask3,
                            lq_ptr
                        );
                    } else {
                        detail_v8_mwd::reverse_sample_dora_table(
                            aut.honor(),
                            g,
                            eff_cap_ + f_off,
                            w0_ + f_off,
                            w1_ + f_off,
                            d0_ + f_off,
                            d1_ + f_off,
                            f_grp,
                            gm,
                            q,
                            dg,
                            rng,
                            out_h34 + f_off,
                            out_red_mask3,
                            lq_ptr
                        );
                    }
                }
                cur_idx = cand_nidx[ci];
                cur_t += static_cast<int>(nt_terms[q].tot);
                cur_d = detail_v8_mwd::sat3_add(cur_d, dg);
            }
        }

        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q_forced_hv(
        const MarkedGenbutsuAutomaton& aut,
        const u8 h34[kTileFaces],
        u8 red_mask3
    ) const noexcept {
        if (!prepared_ || !has_forced_hv_ || h34 == nullptr) {
            return detail_v8_mwd::kNegInf;
        }
        if ((red_mask3 & ~0x7U) != 0U) {
            return detail_v8_mwd::kNegInf;
        }

        int tot = 0;
        int d_tot = static_cast<int>(d_meld_);
        double log_w_hat = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > orig_cap_[t]) {
                return detail_v8_mwd::kNegInf;
            }
            tot += static_cast<int>(c);
            if (c > 0U) {
                d_tot += static_cast<int>(dora_mult34_[t]) * static_cast<int>(c);
                log_w_hat += static_cast<double>(c) * (lb_[t] - log_scale_forced_) +
                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[avail_clamped_[t]][c]
                                        : 0.0);
            }
        }
        if (tot != rc_o_) {
            return detail_v8_mwd::kNegInf;
        }

        for (int m = 0; m < 3; ++m) {
            const bool has_red = ((red_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U;
            const bool unseen_red = ((eff_red_mask3_ >> static_cast<unsigned>(m)) & 1U) != 0U;
            const int f_m = detail_v8_mwd::kRedFaces[m];
            const int x = static_cast<int>(h34[f_m]);
            const int r_m = static_cast<int>(avail_clamped_[f_m]);
            if (!unseen_red) {
                if (has_red) {
                    return detail_v8_mwd::kNegInf;
                }
                continue;
            }
            if (x == 0) {
                if (has_red) {
                    return detail_v8_mwd::kNegInf;
                }
                continue;
            }
            if (has_red) {
                if (!std::isfinite(delta_red_)) {
                    return detail_v8_mwd::kNegInf;
                }
                ++d_tot;
                log_w_hat +=
                    std::log(static_cast<double>(x) / static_cast<double>(r_m)) + delta_red_;
            } else {
                if (x >= r_m) {
                    return detail_v8_mwd::kNegInf;
                }
                log_w_hat += std::log(static_cast<double>(r_m - x) / static_cast<double>(r_m));
            }
        }

        if (d_tot < 3) {
            return detail_v8_mwd::kNegInf;
        }

        const bool in_g =
            aut.accepts_std_or_chii_checked(h34, rc_o_, genbutsu_mask_, allow_chii_) ||
            (allow_koku_ &&
             hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask_));
        if (!in_g) {
            return detail_v8_mwd::kNegInf;
        }
        const bool in_gp = aut.accepts_std_or_chii_checked(h34, rc_o_, gp_mask_, allow_chii_) ||
            (allow_koku_ &&
             hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, gp_mask_));
        if (in_gp) {
            return detail_v8_mwd::kNegInf;
        }
        return log_w_hat - log_z_forced_hv_hat_;
    }

private:
    using DoraVec = detail_v8_mwd::DoraVec;

    bool prepared_ = false;
    bool has_forced_hv_ = false;
    bool forced_rescaled_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    u64 req_eff_mask_ = 0ULL;
    u64 gp_mask_ = 0ULL;
    u8 d_meld_ = 0U;
    int d_init_ = 0;
    u8 eff_red_mask3_ = 0U;
    double delta_red_ = 0.0;

    double min_lb_ = detail_v8_mwd::kPosInf;
    double log_scale_base_ = 0.0;
    double log_scale_forced_ = 0.0;
    double z_base_d_hat_[detail_v8_mwd::kNumDoraStates] = {};
    double z_base_total_hat_ = 0.0;
    double log_z_base_total_ = detail_v8_mwd::kNegInf;

    double z_sc_forced_hv_hat_ = 0.0;
    double z_koku_forced_hv_hat_ = 0.0;
    double z_forced_hv_hat_ = 0.0;
    double log_z_forced_hv_hat_ = detail_v8_mwd::kNegInf;
    double log_z_forced_hv_ = detail_v8_mwd::kNegInf;
    double prob_forced_hv_ = 0.0;

    int n_target_ = 0;
    int n_nontarget_suits_ = 0;
    int perm_[4] = {0, 1, 2, 3};
    std::array<int, 3> suit_slot_ = {-1, -1, -1};
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const detail_v8_mwd::TargetPairDag* external_dags_ = nullptr;
    std::array<bool, 4> nontarget_uses_fast_{};
    bool weights_ok_base_ = false;

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    u8 dora_mult34_[kTileFaces] = {};
    std::array<double, kTileFaces> theta_{};
    double lb_[kTileFaces] = {};
    double w0_[kTileFaces][5] = {};
    double w1_[kTileFaces][5] = {};
    u8 d0_[kTileFaces][5] = {};
    u8 d1_[kTileFaces][5] = {};
    double koku_w_forced_hv_[kKokushiShapes] = {};

    struct alignas(32) ActiveDoraTerm {
        double c0[4];
        double c1[4];
        double c2[4];
        double c3[4];
        u8 scls_g;
        u8 ccls_g;
        u8 scls_gp;
        u8 ccls_gp;
        u8 tot;
    };

    std::vector<DoraVec> suit_f_dora_buf_;
    std::vector<DoraVec> hon_f_dora_buf_;
    std::vector<DoraVec> d_grp_dora_;
    std::array<detail_v8_mwd::TargetPairDag, 4> target_dags_{};
    std::array<std::vector<DoraVec>, 4> target_fwd_dora_{};
    std::vector<ActiveDoraTerm> active_dora_terms_;
    mutable std::vector<u32> rev_term_ti_;
    mutable std::vector<u8> rev_term_dg_;
    mutable std::vector<u8> rev_term_nidx_;
    mutable std::vector<u8> rev_term_tot_;
    mutable std::vector<double> rev_term_w_;
    mutable std::vector<double> rev_edge_w_;
    mutable std::vector<u32> rev_edge_pe_;
    detail_v8_mwd::FlatPairMap pair_map_{};

    static constexpr std::size_t kDGrpPosStride =
        static_cast<std::size_t>(detail_v8_mwd::kNumAggFlip) *
        static_cast<std::size_t>(kMaxConcealed + 1);

    const detail_v8_mwd::TargetPairDag& active_dag(int pos) const noexcept {
        return (external_dags_ != nullptr) ? external_dags_[static_cast<std::size_t>(pos)]
                                           : target_dags_[static_cast<std::size_t>(pos)];
    }

    u16 nontarget_term_off(const MarkedGenbutsuAutomaton& aut, int g) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                           : fast_dfa_->honor().layer_off[kHonorFaces];
        }
        return (g < 3) ? aut.suit().layer_off[kSuitRanks] : aut.honor().layer_off[kHonorFaces];
    }

    const hydra3::v8_dfa::TermInfo* nontarget_terms(
        const MarkedGenbutsuAutomaton& aut,
        int g
    ) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
        }
        return (g < 3) ? aut.suit().terms : aut.honor().terms;
    }

    u16 nontarget_term_end(const MarkedGenbutsuAutomaton& aut, int g, int max_tot) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            return (g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][max_tot]
                           : fast_dfa_->honor().layer_tot_end[kHonorFaces][max_tot];
        }
        return (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][max_tot]
                       : aut.honor().layer_tot_end[kHonorFaces][max_tot];
    }

    void reset_state() noexcept {
        prepared_ = false;
        has_forced_hv_ = false;
        forced_rescaled_ = false;
        rc_o_ = 0;
        allow_chii_ = false;
        allow_koku_ = false;
        include_copy_mult_ = true;
        same_lb_ = false;
        genbutsu_mask_ = 0ULL;
        req_eff_mask_ = 0ULL;
        gp_mask_ = 0ULL;
        d_meld_ = 0U;
        d_init_ = 0;
        eff_red_mask3_ = 0U;
        delta_red_ = 0.0;
        min_lb_ = detail_v8_mwd::kPosInf;
        log_scale_base_ = 0.0;
        log_scale_forced_ = 0.0;
        std::memset(z_base_d_hat_, 0, sizeof(z_base_d_hat_));
        z_base_total_hat_ = 0.0;
        log_z_base_total_ = detail_v8_mwd::kNegInf;
        z_sc_forced_hv_hat_ = 0.0;
        z_koku_forced_hv_hat_ = 0.0;
        z_forced_hv_hat_ = 0.0;
        log_z_forced_hv_hat_ = detail_v8_mwd::kNegInf;
        log_z_forced_hv_ = detail_v8_mwd::kNegInf;
        prob_forced_hv_ = 0.0;
        n_target_ = 0;
        n_nontarget_suits_ = 0;
        suit_slot_.fill(-1);
        fast_dfa_ = nullptr;
        external_dags_ = nullptr;
        nontarget_uses_fast_.fill(false);
        weights_ok_base_ = false;
        theta_.fill(0.0);
    }

    DoraVec* nontarget_f_dora_ptr(int g) noexcept {
        if (g < 3) {
            const int slot = suit_slot_[static_cast<std::size_t>(g)];
            assert(slot >= 0);
            return suit_f_dora_buf_.data() + static_cast<std::size_t>(slot) * kMarkedSuitStateCap;
        }
        return hon_f_dora_buf_.data();
    }

    const DoraVec* nontarget_f_dora_ptr(int g) const noexcept {
        if (g < 3) {
            const int slot = suit_slot_[static_cast<std::size_t>(g)];
            assert(slot >= 0);
            return suit_f_dora_buf_.data() + static_cast<std::size_t>(slot) * kMarkedSuitStateCap;
        }
        return hon_f_dora_buf_.data();
    }

    DoraVec& d_grp_dora_at(int pos, int idx, int t) noexcept {
        return d_grp_dora_
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    }

    const DoraVec& d_grp_dora_at(int pos, int idx, int t) const noexcept {
        return d_grp_dora_
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    }

    bool build_dora_weights(const u8 cap_in[kTileFaces], double log_scale, bool same_lb) noexcept {
        const double exp_dred =
            std::isfinite(delta_red_) ? ((delta_red_ == 0.0) ? 1.0 : std::exp(delta_red_)) : 0.0;
        const bool exp_dred_ok = std::isfinite(exp_dred);

        for (int t = 0; t < kTileFaces; ++t) {
            w0_[t][0] = 1.0;
            w1_[t][0] = 0.0;
            d0_[t][0] = 0U;
            d1_[t][0] = 0U;
            for (int c = 1; c <= 4; ++c) {
                w0_[t][c] = 0.0;
                w1_[t][c] = 0.0;
                d0_[t][c] = 0U;
                d1_[t][c] = 0U;
            }
            const u8 cap = cap_in[t];
            if (cap == 0U) {
                eff_cap_[t] = 0U;
                continue;
            }

            const int rsuit = detail_v8_mwd::red_suit_of_face(t);
            const bool unseen_red =
                (rsuit >= 0) && (((eff_red_mask3_ >> static_cast<unsigned>(rsuit)) & 1U) != 0U);
            const double lbh = same_lb ? 0.0 : (lb_[t] - log_scale);
            const double bh = same_lb ? 1.0 : std::exp(lbh);
            if (!std::isfinite(bh)) {
                return false;
            }
            const u8 a = avail_clamped_[t];
            const int dm = static_cast<int>(dora_mult34_[t]);

            if (!unseen_red) {
                if (bh <= 0.0) {
                    eff_cap_[t] = 0U;
                    continue;
                }
                double p = bh;
                u8 max_c = 0U;
                for (u8 c = 1U; c <= cap; ++c) {
                    const double mult =
                        include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                    const double w = p * mult;
                    if (!std::isfinite(w)) {
                        return false;
                    }
                    d0_[t][c] = static_cast<u8>(std::min(3, dm * static_cast<int>(c)));
                    if (w > 0.0) {
                        w0_[t][c] = w;
                        max_c = c;
                    } else {
                        break;
                    }
                    if (c < cap) {
                        p *= bh;
                    }
                }
                eff_cap_[t] = max_c;
            } else {
                const int r_t = static_cast<int>(a);
                const double inv_r = 1.0 / static_cast<double>(r_t);
                double p = bh;
                u8 max_c = 0U;
                for (u8 c = 1U; c <= cap; ++c) {
                    const int ci = static_cast<int>(c);
                    d0_[t][c] = static_cast<u8>(std::min(3, dm * ci));
                    d1_[t][c] = static_cast<u8>(std::min(3, dm * ci + 1));

                    const double mult =
                        include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                    const double w_base = p * mult;
                    if (!std::isfinite(w_base)) {
                        return false;
                    }
                    if (ci < r_t) {
                        w0_[t][c] = w_base * (static_cast<double>(r_t - ci) * inv_r);
                    } else {
                        w0_[t][c] = 0.0;
                    }

                    if (delta_red_ == 0.0) {
                        w1_[t][c] = w_base * (static_cast<double>(ci) * inv_r);
                    } else if (std::isfinite(delta_red_)) {
                        if (exp_dred_ok && w_base > 0.0 && exp_dred > 0.0) {
                            const double wt1 =
                                w_base * (static_cast<double>(ci) * inv_r) * exp_dred;
                            if (!std::isfinite(wt1)) {
                                return false;
                            }
                            w1_[t][c] = wt1;
                        } else {
                            const double lw1 = static_cast<double>(ci) * lbh +
                                (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c]
                                                    : 0.0) +
                                std::log(static_cast<double>(ci) * inv_r) + delta_red_;
                            if (lw1 > 700.0) {
                                return false;
                            }
                            w1_[t][c] = (lw1 < -745.0) ? 0.0 : std::exp(lw1);
                            if (!std::isfinite(w1_[t][c])) {
                                return false;
                            }
                        }
                    } else {
                        w1_[t][c] = 0.0;
                    }

                    if (w0_[t][c] > 0.0 || w1_[t][c] > 0.0) {
                        max_c = c;
                    }
                    if (c < cap) {
                        p *= bh;
                    }
                }
                eff_cap_[t] = max_c;
            }
        }
        return true;
    }

    void run_pair_dag_forward_dora(int pos) {
        const auto& dag = active_dag(pos);
        const int f_off = detail_v8_mwd::group_face_offset(dag.group_id);
        const u32 n_states = dag.num_states();
        auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
        if (fw.size() < n_states) {
            fw.resize(n_states);
        }
        std::fill_n(fw.data(), static_cast<std::size_t>(n_states), DoraVec{{0.0, 0.0, 0.0, 0.0}});
        fw[0] = DoraVec{{1.0, 0.0, 0.0, 0.0}};

        for (int r = 0; r < dag.n_layers; ++r) {
            const int face = f_off + r;
            const int cap = static_cast<int>(eff_cap_[face]);
            const double* const w0_r = w0_[face];
            const double* const w1_r = w1_[face];
            const u8* const d0_r = d0_[face];
            const u8* const d1_r = d1_[face];
            const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);
            const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
            const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];

            for (u32 ui = u_beg; ui < u_end; ++ui) {
                const auto& fu = fw[ui];
                const double fu0 = fu[0];
                const double fu1 = fu[1];
                const double fu2 = fu[2];
                const double fu3 = fu[3];
                if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                    continue;
                }
                const double s23 = fu2 + fu3;
                const double s123 = fu1 + s23;
                const double s0123 = fu0 + s123;
                alignas(32) const double sh[4][4] = {
                    {fu0, fu1, fu2, fu3},
                    {0.0, fu0, fu1, s23},
                    {0.0, 0.0, fu0, s123},
                    {0.0, 0.0, 0.0, s0123},
                };
                const auto& row = dag.fwd[ui];
                for (int c = 0; c <= cap; ++c) {
                    const u32 ni = row[static_cast<std::size_t>(c)];
                    if (ni == detail_v8_mwd::kInvalidPair) {
                        continue;
                    }
                    double* const dst = fw[ni].data();
                    const double wt0 = w0_r[c];
                    if (wt0 > 0.0) {
                        assert(std::isfinite(wt0));
                        const double* const sv = sh[d0_r[c]];
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt0;
                        }
                    }
                    if (has_w1) {
                        const double wt1 = w1_r[c];
                        if (wt1 > 0.0) {
                            assert(std::isfinite(wt1));
                            const double* const sv = sh[d1_r[c]];
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                dst[d] += sv[d] * wt1;
                            }
                        }
                    }
                }
            }
        }
    }

    void run_dora_forward_all(const MarkedGenbutsuAutomaton& aut, bool compute_base_buckets) {
        if (hon_f_dora_buf_.size() < kMarkedHonorStateCap) {
            hon_f_dora_buf_.resize(kMarkedHonorStateCap);
        }

        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                if (g < 3) {
                    detail_v8_mwd::forward_dora_fast_table(
                        fast_dfa_->suit(),
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        rc_o_,
                        nontarget_f_dora_ptr(g)
                    );
                } else {
                    detail_v8_mwd::forward_dora_fast_table(
                        fast_dfa_->honor(),
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        rc_o_,
                        hon_f_dora_buf_.data()
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    detail_v8_mwd::forward_dora_table(
                        aut.suit(),
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        gm,
                        rc_o_,
                        nontarget_f_dora_ptr(g)
                    );
                } else {
                    detail_v8_mwd::forward_dora_table(
                        aut.honor(),
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        gm,
                        rc_o_,
                        hon_f_dora_buf_.data()
                    );
                }
            }
        }

        for (int pos = 0; pos < n_target_; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (external_dags_ == nullptr) {
                target_dags_[static_cast<std::size_t>(pos)].build(
                    aut,
                    g,
                    eff_cap_ + f_off,
                    detail_v8_mwd::group_mask(genbutsu_mask_, g),
                    detail_v8_mwd::group_mask(gp_mask_, g),
                    rc_o_,
                    pair_map_
                );
            }
            run_pair_dag_forward_dora(pos);
        }

        if (!compute_base_buckets) {
            return;
        }

        DoraVec z_term_base[4][kMarkedSuitTermCap] = {};
        bool grp_base_is_fast[4] = {};
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            grp_base_is_fast[g] = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const auto* const f_grp = nontarget_f_dora_ptr(g);
            const u16 off = nontarget_term_off(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_);
            for (u16 q = 0U; q < q_end; ++q) {
                z_term_base[g][q] = f_grp[off + q];
            }
        }
        for (int pos = 0; pos < n_target_; ++pos) {
            const int g = perm_[pos];
            const auto& dag = active_dag(pos);
            const u32 t_beg = dag.term_begin();
            const u32 n_t = dag.num_terms();
            const auto* const zp = target_fwd_dora_[static_cast<std::size_t>(pos)].data() + t_beg;
            for (u32 li = 0U; li < n_t; ++li) {
                const u16 q_g = static_cast<u16>(dag.state_pairs[t_beg + li] >> 16U);
                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                    z_term_base[g][q_g][static_cast<std::size_t>(d)] +=
                        zp[li][static_cast<std::size_t>(d)];
                }
            }
        }

        DoraVec dp[2][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        const int cmode = allow_chii_ ? 1 : 0;
        dp[0][allow_chii_ ? 0U : 3U][0][static_cast<std::size_t>(d_init_)] = 1.0;

        bool sc_ok = true;
        for (int g = 0; g < 4; ++g) {
            const auto cur = static_cast<std::size_t>(g & 1);
            const auto nxt = static_cast<std::size_t>((g + 1) & 1);
            std::memset(dp[nxt], 0, sizeof(dp[nxt]));
            const bool is_fast = grp_base_is_fast[g];
            const hydra3::v8_dfa::TermInfo* const terms = is_fast
                ? ((g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms)
                : ((g < 3) ? aut.suit().terms : aut.honor().terms);
            const u16 q_end = is_fast
                ? ((g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][rc_o_]
                           : fast_dfa_->honor().layer_tot_end[kHonorFaces][rc_o_])
                : ((g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                           : aut.honor().layer_tot_end[kHonorFaces][rc_o_]);

            u8 active_q[kMarkedSuitTermCap] = {};
            u8 active_scls[kMarkedSuitTermCap] = {};
            u8 active_ccls[kMarkedSuitTermCap] = {};
            u8 active_tot[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                const auto& zq = z_term_base[g][q];
                if (zq[0] > 0.0 || zq[1] > 0.0 || zq[2] > 0.0 || zq[3] > 0.0) {
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    active_q[n_active] = static_cast<u8>(q);
                    active_scls[n_active] = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                        : ti.std_cls;
                    active_ccls[n_active] = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                        : ti.chii_cls;
                    active_tot[n_active] = ti.tot;
                    ++n_active;
                }
            }
            if (n_active == 0U) {
                sc_ok = false;
                break;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii_ && (agg % 4U) != 3U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const auto& a = dp[cur][agg][t];
                    if (a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0 && a[3] == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const int nt = t + static_cast<int>(active_tot[ai]);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = aut.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                        if (nagg == kMarkedAggBothDead) {
                            continue;
                        }
                        const auto& b = z_term_base[g][active_q[ai]];
                        auto& dst = dp[nxt][nagg][nt];
                        dst[0] += a[0] * b[0];
                        dst[1] += a[0] * b[1] + a[1] * b[0];
                        dst[2] += a[0] * b[2] + a[1] * b[1] + a[2] * b[0];
                        dst[3] += a[0] * b[3] + a[1] * (b[2] + b[3]) + a[2] * (b[1] + b[2] + b[3]) +
                            a[3] * (b[0] + b[1] + b[2] + b[3]);
                    }
                }
            }
        }

        std::memset(z_base_d_hat_, 0, sizeof(z_base_d_hat_));
        if (sc_ok) {
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_)) {
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        z_base_d_hat_[d] += dp[0][agg][rc_o_][static_cast<std::size_t>(d)];
                    }
                }
            }
        }

        if (allow_koku_) {
            double koku_w[kKokushiShapes];
            const double z_kk =
                detail_v8_mwd::compute_kokushi_weights_base(eff_cap_, w0_, genbutsu_mask_, koku_w);
            if (z_kk > 0.0) {
                int sum_all_dm = 0;
                int dm_o[13];
                for (int i = 0; i < 13; ++i) {
                    dm_o[i] = static_cast<int>(
                        dora_mult34_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]]
                    );
                    sum_all_dm += dm_o[i];
                }
                if (koku_w[0] > 0.0) {
                    const int ds = std::min(3, static_cast<int>(d_meld_) + sum_all_dm);
                    z_base_d_hat_[ds] += koku_w[0];
                }
                for (int m = 0; m < 13; ++m) {
                    for (int p_slot = 0; p_slot < 12; ++p_slot) {
                        const double w = koku_w[1 + m * 12 + p_slot];
                        if (w == 0.0) {
                            continue;
                        }
                        const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                        const int ds =
                            std::min(3, static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]);
                        z_base_d_hat_[ds] += w;
                    }
                }
            }
        }

        z_base_total_hat_ =
            z_base_d_hat_[0] + z_base_d_hat_[1] + z_base_d_hat_[2] + z_base_d_hat_[3];
    }

    void run_forced_hv_bwd(const MarkedGenbutsuAutomaton& aut) {
        u32 max_terms = 0U;
        u32 max_in_deg = 0U;
        for (int pos = 0; pos < n_target_; ++pos) {
            const auto& dag = active_dag(pos);
            if (dag.num_terms() > max_terms) {
                max_terms = dag.num_terms();
            }
            if (dag.max_rev_in_deg > max_in_deg) {
                max_in_deg = dag.max_rev_in_deg;
            }
        }
        const std::size_t need_term_cands = static_cast<std::size_t>(max_terms) *
            static_cast<std::size_t>(detail_v8_mwd::kNumDoraStates);
        if (rev_term_ti_.size() < need_term_cands) {
            rev_term_ti_.resize(need_term_cands, 0U);
            rev_term_dg_.resize(need_term_cands, 0U);
            rev_term_nidx_.resize(need_term_cands, 0U);
            rev_term_tot_.resize(need_term_cands, 0U);
            rev_term_w_.resize(need_term_cands, 0.0);
        }
        if (rev_edge_w_.size() < max_in_deg) {
            rev_edge_w_.resize(max_in_deg, 0.0);
            rev_edge_pe_.resize(max_in_deg, 0U);
        }

        if (d_grp_dora_.size() < 5U * kDGrpPosStride) {
            d_grp_dora_.resize(5U * kDGrpPosStride);
        }
        std::fill_n(d_grp_dora_.data(), d_grp_dora_.size(), DoraVec{{0.0, 0.0, 0.0, 0.0}});

        for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
            const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
            const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
                d_grp_dora_at(4, idx, rc_o_)[3] = 1.0;
            }
        }

        auto pack_active_term =
            [](const DoraVec& zq, u8 scls_g, u8 ccls_g, u8 scls_gp, u8 ccls_gp, u8 tot) noexcept
            -> ActiveDoraTerm {
            const double z0 = zq[0];
            const double z1 = zq[1];
            const double z2 = zq[2];
            const double z3 = zq[3];
            const double z23 = z2 + z3;
            const double z123 = z1 + z23;
            const double z0123 = z0 + z123;
            return ActiveDoraTerm{
                {z0, 0.0, 0.0, 0.0},
                {z1, z0, 0.0, 0.0},
                {z2, z1, z0, 0.0},
                {z3, z23, z123, z0123},
                scls_g,
                ccls_g,
                scls_gp,
                ccls_gp,
                tot,
            };
        };

        auto accum_bwd = [](double* dst, const ActiveDoraTerm& at, const DoraVec& dn) noexcept {
            const double dn0 = dn[0];
            const double dn1 = dn[1];
            const double dn2 = dn[2];
            const double dn3 = dn[3];
            const double dn_sum = dn0 + dn1 + dn2 + dn3;
            if (dn_sum == 0.0) {
                return;
            }
            if (std::isfinite(dn_sum)) {
                if (dn0 != 0.0) {
                    dst[0] += at.c0[0] * dn0;
                }
                if (dn1 != 0.0) {
                    dst[0] += at.c1[0] * dn1;
                    dst[1] += at.c1[1] * dn1;
                }
                if (dn2 != 0.0) {
                    dst[0] += at.c2[0] * dn2;
                    dst[1] += at.c2[1] * dn2;
                    dst[2] += at.c2[2] * dn2;
                }
                if (dn3 != 0.0) {
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        dst[d] += at.c3[d] * dn3;
                    }
                }
            } else {
                auto acc_pos = [](double& acc, double a, double b) noexcept {
                    if (a > 0.0 && b > 0.0) {
                        acc += a * b;
                    }
                };
                acc_pos(dst[0], at.c0[0], dn0);
                acc_pos(dst[0], at.c1[0], dn1);
                acc_pos(dst[1], at.c1[1], dn1);
                acc_pos(dst[0], at.c2[0], dn2);
                acc_pos(dst[1], at.c2[1], dn2);
                acc_pos(dst[2], at.c2[2], dn2);
                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                    acc_pos(dst[d], at.c3[d], dn3);
                }
            }
        };

        const int cmode = allow_chii_ ? 1 : 0;
        const u8 init_agg = allow_chii_ ? 0U : 3U;
        const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];

        for (int pos = 3; pos >= 0; --pos) {
            const int g = perm_[pos];
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const int idx_beg = (pos == 0) ? static_cast<int>(init_idx) : 0;
            const int idx_end =
                (pos == 0) ? (static_cast<int>(init_idx) + 1) : detail_v8_mwd::kNumAggFlip;

            active_dora_terms_.clear();
            if (pos >= n_target_) {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const auto* const f_grp = nontarget_f_dora_ptr(g);
                const auto* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_);

                for (u16 q = 0U; q < q_end; ++q) {
                    const auto& zq = z_g[q];
                    if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                    if (static_cast<int>(ti.tot) > rc_o_) {
                        continue;
                    }
                    const u8 scls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                        : ti.std_cls;
                    const u8 ccls = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                        : ti.chii_cls;
                    active_dora_terms_.push_back(
                        pack_active_term(zq, scls, ccls, scls, ccls, ti.tot)
                    );
                }
                if (active_dora_terms_.empty()) {
                    continue;
                }
                for (int idx = idx_beg; idx < idx_end; ++idx) {
                    if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                        continue;
                    }
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (const ActiveDoraTerm& at : active_dora_terms_) {
                        const u8 na_g = aut.fwd_agg(cmode, agg_g, at.scls_g, at.ccls_g);
                        if (na_g == kMarkedAggBothDead) {
                            continue;
                        }
                        const u8 na_gp = aut.fwd_agg(cmode, agg_gp, at.scls_gp, at.ccls_gp);
                        const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                        if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                            continue;
                        }
                        const int dt = static_cast<int>(at.tot);
                        if (pos == 3) {
                            if (d_grp_dora_at(4, nidx, rc_o_)[3] != 0.0) {
                                double* const dst = d_grp_dora_at(3, idx, rc_o_ - dt).data();
                                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                    dst[d] += at.c3[d];
                                }
                            }
                        } else {
                            const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                            for (int t = 0; t <= t_max; ++t) {
                                const auto& dn = d_grp_dora_at(pos + 1, nidx, t + dt);
                                accum_bwd(d_grp_dora_at(pos, idx, t).data(), at, dn);
                            }
                        }
                    }
                }
            } else {
                const auto& dag = active_dag(pos);
                const u32 t_beg = dag.term_begin();
                const u32 n_t = dag.num_terms();
                const auto* const zp =
                    target_fwd_dora_[static_cast<std::size_t>(pos)].data() + t_beg;
                for (u32 li = 0U; li < n_t; ++li) {
                    const auto& zq = zp[li];
                    if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                        continue;
                    }
                    const u32 pk = dag.state_pairs[t_beg + li];
                    const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                    if (static_cast<int>(ti_g.tot) > rc_o_) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                    active_dora_terms_.push_back(pack_active_term(
                        zq,
                        ti_g.std_cls,
                        ti_g.chii_cls,
                        ti_gp.std_cls,
                        ti_gp.chii_cls,
                        ti_g.tot
                    ));
                }
                if (active_dora_terms_.empty()) {
                    continue;
                }
                for (int idx = idx_beg; idx < idx_end; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (const ActiveDoraTerm& at : active_dora_terms_) {
                        const u8 na_g = aut.fwd_agg(cmode, agg_g, at.scls_g, at.ccls_g);
                        if (na_g == kMarkedAggBothDead) {
                            continue;
                        }
                        const u8 na_gp = aut.fwd_agg(cmode, agg_gp, at.scls_gp, at.ccls_gp);
                        const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                        const int dt = static_cast<int>(at.tot);
                        if (pos == 3) {
                            if (d_grp_dora_at(4, nidx, rc_o_)[3] != 0.0) {
                                double* const dst = d_grp_dora_at(3, idx, rc_o_ - dt).data();
                                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                    dst[d] += at.c3[d];
                                }
                            }
                        } else {
                            const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                            for (int t = 0; t <= t_max; ++t) {
                                const auto& dn = d_grp_dora_at(pos + 1, nidx, t + dt);
                                accum_bwd(d_grp_dora_at(pos, idx, t).data(), at, dn);
                            }
                        }
                    }
                }
            }
        }

        z_sc_forced_hv_hat_ = d_grp_dora_at(0, init_idx, 0)[static_cast<std::size_t>(d_init_)];

        std::memset(koku_w_forced_hv_, 0, sizeof(koku_w_forced_hv_));
        z_koku_forced_hv_hat_ = 0.0;
        if (allow_koku_) {
            double koku_w[kKokushiShapes];
            const double z_kk =
                detail_v8_mwd::compute_kokushi_weights_base(eff_cap_, w0_, genbutsu_mask_, koku_w);
            if (z_kk > 0.0) {
                int sum_all_dm = 0;
                int dm_o[13];
                for (int i = 0; i < 13; ++i) {
                    dm_o[i] = static_cast<int>(
                        dora_mult34_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]]
                    );
                    sum_all_dm += dm_o[i];
                }
                if (koku_w[0] > 0.0 && (kOrphanBitMask & req_eff_mask_) != 0ULL &&
                    (static_cast<int>(d_meld_) + sum_all_dm) >= 3) {
                    koku_w_forced_hv_[0] = koku_w[0];
                    z_koku_forced_hv_hat_ += koku_w[0];
                }
                for (int m = 0; m < 13; ++m) {
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    for (int p_slot = 0; p_slot < 12; ++p_slot) {
                        const int s = 1 + m * 12 + p_slot;
                        const double w = koku_w[s];
                        if (w == 0.0) {
                            continue;
                        }
                        const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                        if ((static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]) >= 3) {
                            koku_w_forced_hv_[s] = w;
                            z_koku_forced_hv_hat_ += w;
                        }
                    }
                }
            }
        }
        z_forced_hv_hat_ = z_sc_forced_hv_hat_ + z_koku_forced_hv_hat_;
    }

    void build_unscaled_log_weights(
        double log_w0[kTileFaces][5],
        double log_w1[kTileFaces][5],
        u8 d0_u[kTileFaces][5],
        u8 d1_u[kTileFaces][5]
    ) const noexcept {
        for (int t = 0; t < kTileFaces; ++t) {
            log_w0[t][0] = 0.0;
            log_w1[t][0] = detail_v8_mwd::kNegInf;
            d0_u[t][0] = 0U;
            d1_u[t][0] = 0U;
            const u8 a = avail_clamped_[t];
            const int r_t = static_cast<int>(a);
            const int dm = static_cast<int>(dora_mult34_[t]);
            const int rsuit = detail_v8_mwd::red_suit_of_face(t);
            const bool unseen_red =
                (rsuit >= 0) && (((eff_red_mask3_ >> static_cast<unsigned>(rsuit)) & 1U) != 0U);
            for (int c = 1; c <= 4; ++c) {
                log_w0[t][c] = detail_v8_mwd::kNegInf;
                log_w1[t][c] = detail_v8_mwd::kNegInf;
                d0_u[t][c] = static_cast<u8>(std::min(3, dm * c));
                d1_u[t][c] = static_cast<u8>(std::min(3, dm * c + 1));
                if (c > static_cast<int>(orig_cap_[t])) {
                    continue;
                }
                const double base_lw = static_cast<double>(c) * lb_[t] +
                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                if (!unseen_red) {
                    log_w0[t][c] = base_lw;
                } else {
                    if (c < r_t) {
                        log_w0[t][c] = base_lw +
                            std::log(static_cast<double>(r_t - c) / static_cast<double>(r_t));
                    }
                    if (std::isfinite(delta_red_)) {
                        log_w1[t][c] = base_lw +
                            std::log(static_cast<double>(c) / static_cast<double>(r_t)) +
                            delta_red_;
                    }
                }
            }
        }
    }

    bool run_base_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) {
        double log_w0[kTileFaces][5];
        double log_w1[kTileFaces][5];
        u8 d0_u[kTileFaces][5];
        u8 d1_u[kTileFaces][5];
        build_unscaled_log_weights(log_w0, log_w1, d0_u, d1_u);

        double log_w_max[kTileFaces][5];
        u8 eff_orig[kTileFaces] = {};
        for (int t = 0; t < kTileFaces; ++t) {
            log_w_max[t][0] = 0.0;
            u8 mc = 0U;
            for (int c = 1; c <= 4; ++c) {
                const double m = (log_w0[t][c] > log_w1[t][c]) ? log_w0[t][c] : log_w1[t][c];
                log_w_max[t][c] = m;
                if (m > detail_v8_mwd::kNegInf) {
                    mc = static_cast<u8>(c);
                }
            }
            eff_orig[t] = mc;
        }

        std::vector<double> sf(static_cast<std::size_t>(3U * kMarkedSuitStateCap));
        double hf[kMarkedHonorStateCap];
        for (int m = 0; m < 3; ++m) {
            aut.suit().forward_tropical_max(
                eff_orig + m * 9,
                log_w_max + m * 9,
                detail_v8_mwd::group_mask(genbutsu_mask_, m),
                rc_o_,
                sf.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap
            );
        }
        aut.honor().forward_tropical_max(
            eff_orig + 27,
            log_w_max + 27,
            detail_v8_mwd::group_mask(genbutsu_mask_, 3),
            rc_o_,
            hf
        );

        const int cmode = allow_chii_ ? 1 : 0;
        double gdp[5][kMarkedNumLiveAgg][kMaxConcealed + 1];
        for (int g = 0; g < 5; ++g) {
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                for (int t = 0; t <= rc_o_; ++t) {
                    gdp[g][agg][t] = detail_v8_mwd::kNegInf;
                }
            }
        }
        gdp[0][allow_chii_ ? 0U : 3U][0] = 0.0;

        for (int g = 0; g < 4; ++g) {
            const double* const z_g = (g < 3)
                ? (sf.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap +
                   aut.suit().layer_off[kSuitRanks])
                : (hf + aut.honor().layer_off[kHonorFaces]);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii_ && (agg % 4U) != 3U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = gdp[g][agg][t];
                    if (base == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        if (z_g[q] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int nt = t + static_cast<int>(ti.tot);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                        if (nagg != kMarkedAggBothDead) {
                            const double cand = base + z_g[q];
                            if (cand > gdp[g + 1][nagg][nt]) {
                                gdp[g + 1][nagg][nt] = cand;
                            }
                        }
                    }
                }
            }
        }

        double max_sc = detail_v8_mwd::kNegInf;
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                gdp[4][agg][rc_o_] > max_sc) {
                max_sc = gdp[4][agg][rc_o_];
            }
        }

        double max_koku = detail_v8_mwd::kNegInf;
        bool koku_13_live = false;
        bool koku_m_live[13] = {};
        if (allow_koku_) {
            int zero_cnt = 0;
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                if (eff_orig[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                    ++zero_cnt;
                    missing = i;
                }
            }
            if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w_max[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                koku_13_live = true;
                max_koku = s0;
            }
            if (zero_cnt <= 1) {
                for (int m = 0; m < 13; ++m) {
                    if (zero_cnt == 1 && m != missing) {
                        continue;
                    }
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                        continue;
                    }
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                        if (eff_orig[pf] >= 2U) {
                            double s = log_w_max[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w_max[hydra3::v8_dfa::kOrphanFaces
                                                       [static_cast<std::size_t>(j)]][1];
                                }
                            }
                            koku_m_live[m] = true;
                            if (s > max_koku) {
                                max_koku = s;
                            }
                        }
                    }
                }
            }
        }

        out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
        if (!std::isfinite(out_max_log_w)) {
            return false;
        }

        std::memset(out_usable_cap, 0, kTileFaces);
        if (max_sc > detail_v8_mwd::kNegInf) {
            bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    gdp[4][agg][rc_o_] > detail_v8_mwd::kNegInf) {
                    grp_live[4][agg][rc_o_] = true;
                }
            }
            bool term_live[4][kMarkedSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const double* const z_g = (g < 3)
                    ? (sf.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap +
                       aut.suit().layer_off[kSuitRanks])
                    : (hf + aut.honor().layer_off[kHonorFaces]);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;
                const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
                for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                    if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        if (!grp_live[g + 1][cur_agg][cur_t]) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            if (z_g[q] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                            while (mask != 0ULL) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1ULL);
                                if (gdp[g][pa][prev_t] > detail_v8_mwd::kNegInf) {
                                    grp_live[g][pa][prev_t] = true;
                                    term_live[g][q] = true;
                                }
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 3; ++m) {
                aut.suit().backward_usable_caps(
                    eff_orig + m * 9,
                    sf.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap,
                    term_live[m],
                    detail_v8_mwd::group_mask(genbutsu_mask_, m),
                    rc_o_,
                    out_usable_cap + m * 9
                );
            }
            aut.honor().backward_usable_caps(
                eff_orig + 27,
                hf,
                term_live[3],
                detail_v8_mwd::group_mask(genbutsu_mask_, 3),
                rc_o_,
                out_usable_cap + 27
            );
        }

        if (max_koku > detail_v8_mwd::kNegInf) {
            if (koku_13_live) {
                for (int i = 0; i < 13; ++i) {
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    if (out_usable_cap[f] < 1U) {
                        out_usable_cap[f] = 1U;
                    }
                }
            }
            for (int m = 0; m < 13; ++m) {
                if (!koku_m_live[m]) {
                    continue;
                }
                for (int i = 0; i < 13; ++i) {
                    if (i == m) {
                        continue;
                    }
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    const u8 c_need = (eff_orig[f] >= 2U) ? 2U : 1U;
                    if (c_need > out_usable_cap[f]) {
                        out_usable_cap[f] = c_need;
                    }
                }
            }
        }
        return true;
    }

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
    static void forward_tropical_dora_table(
        const hydra3::v8_joint_dfa::
            MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        u16 gm,
        int rc_o,
        DoraVec* f_buf
    ) noexcept {
        constexpr DoraVec kNegVec = {{
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
        }};
        f_buf[0] =
            DoraVec{{0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}};
        for (int r = 0; r < kLayers; ++r) {
            const u16 prev_off = tbl.layer_off[r];
            const u16 curr_off = tbl.layer_off[r + 1];
            const u16 prev_end = tbl.layer_tot_end[r][rc_o];
            const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
            DoraVec* const curr = f_buf + curr_off;
            for (u16 v = 0U; v < curr_end; ++v) {
                curr[v] = kNegVec;
            }
            const DoraVec* const prev = f_buf + prev_off;
            const int cap = static_cast<int>(cap_grp[r]);
            const int g = static_cast<int>((gm >> static_cast<unsigned>(r)) & 1U);
            for (u16 u = 0U; u < prev_end; ++u) {
                const auto& fu = prev[u];
                if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                    fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = tbl.fwd[prev_off + u][g];
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v == kMarkedDeadState) {
                        continue;
                    }
                    if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d0_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand = fu[static_cast<std::size_t>(d)] + lw0[r][c];
                                if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                    curr[v][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                    if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d1_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand = fu[static_cast<std::size_t>(d)] + lw1[r][c];
                                if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                    curr[v][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
    static void forward_tropical_dora_fast_table(
        const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        int rc_o,
        DoraVec* f_buf
    ) noexcept {
        constexpr DoraVec kNegVec = {{
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
        }};
        f_buf[0] =
            DoraVec{{0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}};
        for (int r = 0; r < kLayers; ++r) {
            const u16 prev_off = tbl.layer_off[r];
            const u16 curr_off = tbl.layer_off[r + 1];
            const u16 prev_end = tbl.layer_tot_end[r][rc_o];
            const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
            DoraVec* const curr = f_buf + curr_off;
            for (u16 v = 0U; v < curr_end; ++v) {
                curr[v] = kNegVec;
            }
            const DoraVec* const prev = f_buf + prev_off;
            const int cap = static_cast<int>(cap_grp[r]);
            for (u16 u = 0U; u < prev_end; ++u) {
                const auto& fu = prev[u];
                if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                    fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = tbl.fwd[prev_off + u];
                for (int c = 0; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v == hydra3::v8_dfa::kDeadState) {
                        continue;
                    }
                    if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d0_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand = fu[static_cast<std::size_t>(d)] + lw0[r][c];
                                if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                    curr[v][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                    if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d1_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand = fu[static_cast<std::size_t>(d)] + lw1[r][c];
                                if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                    curr[v][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    bool run_forced_hv_tropical_max_dp(
        const MarkedGenbutsuAutomaton& aut,
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) {
        constexpr DoraVec kNegVec = {{
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
            detail_v8_mwd::kNegInf,
        }};
        double log_w0[kTileFaces][5];
        double log_w1[kTileFaces][5];
        u8 d0_u[kTileFaces][5];
        u8 d1_u[kTileFaces][5];
        build_unscaled_log_weights(log_w0, log_w1, d0_u, d1_u);

        u8 eff_orig[kTileFaces] = {};
        for (int t = 0; t < kTileFaces; ++t) {
            u8 mc = 0U;
            for (int c = 1; c <= 4; ++c) {
                if (log_w0[t][c] > detail_v8_mwd::kNegInf ||
                    log_w1[t][c] > detail_v8_mwd::kNegInf) {
                    mc = static_cast<u8>(c);
                }
            }
            eff_orig[t] = mc;
        }

        if (hon_f_dora_buf_.size() < kMarkedHonorStateCap) {
            hon_f_dora_buf_.resize(kMarkedHonorStateCap);
        }

        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                if (g < 3) {
                    forward_tropical_dora_fast_table(
                        fast_dfa_->suit(),
                        eff_orig + f_off,
                        log_w0 + f_off,
                        log_w1 + f_off,
                        d0_u + f_off,
                        d1_u + f_off,
                        rc_o_,
                        nontarget_f_dora_ptr(g)
                    );
                } else {
                    forward_tropical_dora_fast_table(
                        fast_dfa_->honor(),
                        eff_orig + f_off,
                        log_w0 + f_off,
                        log_w1 + f_off,
                        d0_u + f_off,
                        d1_u + f_off,
                        rc_o_,
                        hon_f_dora_buf_.data()
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    forward_tropical_dora_table(
                        aut.suit(),
                        eff_orig + f_off,
                        log_w0 + f_off,
                        log_w1 + f_off,
                        d0_u + f_off,
                        d1_u + f_off,
                        gm,
                        rc_o_,
                        nontarget_f_dora_ptr(g)
                    );
                } else {
                    forward_tropical_dora_table(
                        aut.honor(),
                        eff_orig + f_off,
                        log_w0 + f_off,
                        log_w1 + f_off,
                        d0_u + f_off,
                        d1_u + f_off,
                        gm,
                        rc_o_,
                        hon_f_dora_buf_.data()
                    );
                }
            }
        }

        std::array<std::vector<DoraVec>, 4> dag_trop{};
        for (int pos = 0; pos < n_target_; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (external_dags_ == nullptr) {
                target_dags_[static_cast<std::size_t>(pos)].build(
                    aut,
                    g,
                    eff_orig + f_off,
                    detail_v8_mwd::group_mask(genbutsu_mask_, g),
                    detail_v8_mwd::group_mask(gp_mask_, g),
                    rc_o_,
                    pair_map_
                );
            }
            const auto& dag = active_dag(pos);
            auto& fm = dag_trop[static_cast<std::size_t>(pos)];
            fm.assign(dag.num_states(), kNegVec);
            fm[0] = DoraVec{
                {0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}
            };
            for (int r = 0; r < dag.n_layers; ++r) {
                const int face = f_off + r;
                const int cap = static_cast<int>(eff_orig[face]);
                const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                for (u32 ui = u_beg; ui < u_end; ++ui) {
                    const auto& fu = fm[ui];
                    if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                        fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    const auto& row = dag.fwd[ui];
                    for (int c = 0; c <= cap; ++c) {
                        const u32 ni = row[static_cast<std::size_t>(c)];
                        if (ni == detail_v8_mwd::kInvalidPair) {
                            continue;
                        }
                        if (log_w0[face][c] > detail_v8_mwd::kNegInf) {
                            const int del = static_cast<int>(d0_u[face][c]);
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                    const int nd = detail_v8_mwd::sat3_add(d, del);
                                    const double cand =
                                        fu[static_cast<std::size_t>(d)] + log_w0[face][c];
                                    if (cand > fm[ni][static_cast<std::size_t>(nd)]) {
                                        fm[ni][static_cast<std::size_t>(nd)] = cand;
                                    }
                                }
                            }
                        }
                        if (log_w1[face][c] > detail_v8_mwd::kNegInf) {
                            const int del = static_cast<int>(d1_u[face][c]);
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                    const int nd = detail_v8_mwd::sat3_add(d, del);
                                    const double cand =
                                        fu[static_cast<std::size_t>(d)] + log_w1[face][c];
                                    if (cand > fm[ni][static_cast<std::size_t>(nd)]) {
                                        fm[ni][static_cast<std::size_t>(nd)] = cand;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        std::vector<DoraVec> f_trop(5U * kDGrpPosStride, kNegVec);
        auto ft_at = [&](int pos, int idx, int t) -> DoraVec& {
            return f_trop
                [static_cast<std::size_t>(pos) * kDGrpPosStride +
                 static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
                 static_cast<std::size_t>(t)];
        };
        const u8 init_agg = allow_chii_ ? 0U : 3U;
        const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
        ft_at(0, init_idx, 0)[static_cast<std::size_t>(d_init_)] = 0.0;

        const int cmode = allow_chii_ ? 1 : 0;
        for (int pos = 0; pos < 4; ++pos) {
            const int g = perm_[pos];
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            if (pos < n_target_) {
                const auto& dag = active_dag(pos);
                const auto& fm = dag_trop[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        const auto& base = ft_at(pos, idx, t);
                        if (base[0] == detail_v8_mwd::kNegInf &&
                            base[1] == detail_v8_mwd::kNegInf &&
                            base[2] == detail_v8_mwd::kNegInf &&
                            base[3] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                            const auto& zv = fm[ti_idx];
                            const u32 pk = dag.state_pairs[ti_idx];
                            const hydra3::v8_dfa::TermInfo ti_g =
                                terms[static_cast<u16>(pk >> 16U)];
                            const int nt = t + static_cast<int>(ti_g.tot);
                            if (nt > rc_o_) {
                                continue;
                            }
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti_gp =
                                terms[static_cast<u16>(pk & 0xFFFFU)];
                            const u8 na_gp =
                                aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            auto& dst = ft_at(pos + 1, nidx, nt);
                            for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                                if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                    if (zv[static_cast<std::size_t>(d2)] ==
                                        detail_v8_mwd::kNegInf) {
                                        continue;
                                    }
                                    const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                    const double cand = base[static_cast<std::size_t>(d1)] +
                                        zv[static_cast<std::size_t>(d2)];
                                    if (cand > dst[static_cast<std::size_t>(nd)]) {
                                        dst[static_cast<std::size_t>(nd)] = cand;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const auto* const f_grp = nontarget_f_dora_ptr(g);
                const auto* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_);
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                        continue;
                    }
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        const auto& base = ft_at(pos, idx, t);
                        if (base[0] == detail_v8_mwd::kNegInf &&
                            base[1] == detail_v8_mwd::kNegInf &&
                            base[2] == detail_v8_mwd::kNegInf &&
                            base[3] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            const auto& zv = z_g[q];
                            const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o_) {
                                break;
                            }
                            const u8 scls = is_fast
                                ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                                : ti.std_cls;
                            const u8 ccls = is_fast
                                ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                                : ti.chii_cls;
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                                continue;
                            }
                            auto& dst = ft_at(pos + 1, nidx, nt);
                            for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                                if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                    if (zv[static_cast<std::size_t>(d2)] ==
                                        detail_v8_mwd::kNegInf) {
                                        continue;
                                    }
                                    const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                    const double cand = base[static_cast<std::size_t>(d1)] +
                                        zv[static_cast<std::size_t>(d2)];
                                    if (cand > dst[static_cast<std::size_t>(nd)]) {
                                        dst[static_cast<std::size_t>(nd)] = cand;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        double max_sc = detail_v8_mwd::kNegInf;
        for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
            const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
            const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
                const double v = ft_at(4, idx, rc_o_)[3];
                if (v > max_sc) {
                    max_sc = v;
                }
            }
        }

        double max_koku = detail_v8_mwd::kNegInf;
        bool koku_13_live = false;
        bool koku_m_live[13] = {};
        if (allow_koku_) {
            int sum_all_dm = 0;
            int dm_o[13];
            int zero_cnt = 0;
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                dm_o[i] = static_cast<int>(dora_mult34_[f]);
                sum_all_dm += dm_o[i];
                if (eff_orig[f] == 0U) {
                    ++zero_cnt;
                    missing = i;
                }
            }
            if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL &&
                (req_eff_mask_ & kOrphanBitMask) != 0ULL &&
                (static_cast<int>(d_meld_) + sum_all_dm) >= 3) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w0[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                koku_13_live = true;
                max_koku = s0;
            }
            if (zero_cnt <= 1) {
                for (int m = 0; m < 13; ++m) {
                    if (zero_cnt == 1 && m != missing) {
                        continue;
                    }
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL ||
                        ((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        if ((static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]) < 3) {
                            continue;
                        }
                        const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                        if (eff_orig[pf] >= 2U) {
                            double s = log_w0[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w0[hydra3::v8_dfa::kOrphanFaces
                                                    [static_cast<std::size_t>(j)]][1];
                                }
                            }
                            koku_m_live[m] = true;
                            if (s > max_koku) {
                                max_koku = s;
                            }
                        }
                    }
                }
            }
        }

        out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
        if (!std::isfinite(out_max_log_w)) {
            return false;
        }

        // Backward live-state sweep over (idx, t, d) to tighten out_usable_cap so unused
        // high-theta faces cannot overflow exp(lb - log_scale_forced_).
        std::memset(out_usable_cap, 0, kTileFaces);
        if (max_sc > detail_v8_mwd::kNegInf) {
            std::vector<u8> grp_live(5U * kDGrpPosStride, 0U);
            auto gl_at = [&](int pos, int idx, int t) -> u8& {
                return grp_live
                    [static_cast<std::size_t>(pos) * kDGrpPosStride +
                     static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
                     static_cast<std::size_t>(t)];
            };
            for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                    !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_) &&
                    ft_at(4, idx, rc_o_)[3] > detail_v8_mwd::kNegInf) {
                    gl_at(4, idx, rc_o_) = 8U;  // bit 3 -> d == 3
                }
            }

            for (int pos = 3; pos >= 0; --pos) {
                const int g = perm_[pos];
                const int f_off = detail_v8_mwd::group_face_offset(g);
                const hydra3::v8_dfa::TermInfo* const terms =
                    (g < 3) ? aut.suit().terms : aut.honor().terms;
                if (pos >= n_target_) {
                    const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                    const auto* const f_grp = nontarget_f_dora_ptr(g);
                    const auto* const z_g = f_grp + nontarget_term_off(aut, g);
                    const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                    const u16 q_end = nontarget_term_end(aut, g, rc_o_);
                    u8 term_dmask[kMarkedSuitTermCap] = {};
                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                            continue;
                        }
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            const auto& base = ft_at(pos, idx, t);
                            for (u16 q = 0U; q < q_end; ++q) {
                                const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                                const int nt = t + static_cast<int>(ti.tot);
                                if (nt > rc_o_) {
                                    break;
                                }
                                const u8 scls = is_fast
                                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                                    : ti.std_cls;
                                const u8 ccls = is_fast ? hydra3::v8_joint_dfa::detail::
                                                              kFastToMarkedChiiCls[ti.chii_cls]
                                                        : ti.chii_cls;
                                const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                const u8 nxt_dm = gl_at(pos + 1, nidx, nt);
                                if (nxt_dm == 0U) {
                                    continue;
                                }
                                const auto& zv = z_g[q];
                                for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                                    if (base[static_cast<std::size_t>(d1)] ==
                                        detail_v8_mwd::kNegInf) {
                                        continue;
                                    }
                                    for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                        if (zv[static_cast<std::size_t>(d2)] ==
                                            detail_v8_mwd::kNegInf) {
                                            continue;
                                        }
                                        const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                        if (((nxt_dm >> static_cast<unsigned>(nd)) & 1U) != 0U) {
                                            gl_at(pos, idx, t) = static_cast<u8>(
                                                gl_at(pos, idx, t) |
                                                (1U << static_cast<unsigned>(d1))
                                            );
                                            term_dmask[q] = static_cast<u8>(
                                                term_dmask[q] | (1U << static_cast<unsigned>(d2))
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    backward_usable_caps_dora_table(
                        aut,
                        g,
                        eff_orig + f_off,
                        log_w0 + f_off,
                        log_w1 + f_off,
                        d0_u + f_off,
                        d1_u + f_off,
                        f_grp,
                        term_dmask,
                        detail_v8_mwd::group_mask(genbutsu_mask_, g),
                        out_usable_cap + f_off
                    );
                } else {
                    const auto& dag = active_dag(pos);
                    const auto& fm = dag_trop[static_cast<std::size_t>(pos)];
                    std::vector<u8> state_dmask(dag.num_states(), 0U);
                    const u32 t_beg = dag.term_begin();
                    const u32 t_end = dag.term_end();
                    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                        const u8 agg_g =
                            detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                        if (!allow_chii_ && (agg_g % 4U) != 3U) {
                            continue;
                        }
                        const u8 agg_gp =
                            detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                        for (int t = 0; t <= rc_o_; ++t) {
                            const auto& base = ft_at(pos, idx, t);
                            for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                                const u32 pk = dag.state_pairs[ti_idx];
                                const hydra3::v8_dfa::TermInfo ti_g =
                                    terms[static_cast<u16>(pk >> 16U)];
                                const int nt = t + static_cast<int>(ti_g.tot);
                                if (nt > rc_o_) {
                                    continue;
                                }
                                const u8 na_g =
                                    aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                                if (na_g == kMarkedAggBothDead) {
                                    continue;
                                }
                                const hydra3::v8_dfa::TermInfo ti_gp =
                                    terms[static_cast<u16>(pk & 0xFFFFU)];
                                const u8 na_gp =
                                    aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                                const u8 nxt_dm = gl_at(pos + 1, nidx, nt);
                                if (nxt_dm == 0U) {
                                    continue;
                                }
                                const auto& zv = fm[ti_idx];
                                for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                                    if (base[static_cast<std::size_t>(d1)] ==
                                        detail_v8_mwd::kNegInf) {
                                        continue;
                                    }
                                    for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                        if (zv[static_cast<std::size_t>(d2)] ==
                                            detail_v8_mwd::kNegInf) {
                                            continue;
                                        }
                                        const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                        if (((nxt_dm >> static_cast<unsigned>(nd)) & 1U) != 0U) {
                                            gl_at(pos, idx, t) = static_cast<u8>(
                                                gl_at(pos, idx, t) |
                                                (1U << static_cast<unsigned>(d1))
                                            );
                                            state_dmask[ti_idx] = static_cast<u8>(
                                                state_dmask[ti_idx] |
                                                (1U << static_cast<unsigned>(d2))
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (int r = dag.n_layers - 1; r >= 0; --r) {
                        const int face = f_off + r;
                        const int cap = static_cast<int>(eff_orig[face]);
                        const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                        const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                        u8 max_c = out_usable_cap[face];
                        for (u32 ui = u_beg; ui < u_end; ++ui) {
                            const auto& fu = fm[ui];
                            const auto& row = dag.fwd[ui];
                            u8 u_dm = 0U;
                            for (int c = 0; c <= cap; ++c) {
                                const u32 ni = row[static_cast<std::size_t>(c)];
                                if (ni == detail_v8_mwd::kInvalidPair || state_dmask[ni] == 0U) {
                                    continue;
                                }
                                const u8 ndm = state_dmask[ni];
                                bool edge_live = false;
                                if (log_w0[face][c] > detail_v8_mwd::kNegInf) {
                                    const int del = static_cast<int>(d0_u[face][c]);
                                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                        if (fu[static_cast<std::size_t>(d)] >
                                                detail_v8_mwd::kNegInf &&
                                            ((ndm >> static_cast<unsigned>(
                                                         detail_v8_mwd::sat3_add(d, del)
                                                     )) &
                                             1U) != 0U) {
                                            u_dm = static_cast<u8>(
                                                u_dm | (1U << static_cast<unsigned>(d))
                                            );
                                            edge_live = true;
                                        }
                                    }
                                }
                                if (log_w1[face][c] > detail_v8_mwd::kNegInf) {
                                    const int del = static_cast<int>(d1_u[face][c]);
                                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                        if (fu[static_cast<std::size_t>(d)] >
                                                detail_v8_mwd::kNegInf &&
                                            ((ndm >> static_cast<unsigned>(
                                                         detail_v8_mwd::sat3_add(d, del)
                                                     )) &
                                             1U) != 0U) {
                                            u_dm = static_cast<u8>(
                                                u_dm | (1U << static_cast<unsigned>(d))
                                            );
                                            edge_live = true;
                                        }
                                    }
                                }
                                if (edge_live && static_cast<u8>(c) > max_c) {
                                    max_c = static_cast<u8>(c);
                                }
                            }
                            state_dmask[ui] = u_dm;
                        }
                        out_usable_cap[face] = max_c;
                    }
                }
            }
        }

        if (max_koku > detail_v8_mwd::kNegInf) {
            if (koku_13_live) {
                for (int i = 0; i < 13; ++i) {
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    if (out_usable_cap[f] < 1U) {
                        out_usable_cap[f] = 1U;
                    }
                }
            }
            for (int m = 0; m < 13; ++m) {
                if (!koku_m_live[m]) {
                    continue;
                }
                for (int i = 0; i < 13; ++i) {
                    if (i == m) {
                        continue;
                    }
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    const u8 c_need = (eff_orig[f] >= 2U) ? 2U : 1U;
                    if (c_need > out_usable_cap[f]) {
                        out_usable_cap[f] = c_need;
                    }
                }
            }
        }
        return true;
    }

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
    void backward_usable_caps_dora_impl(
        const hydra3::v8_joint_dfa::
            MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u16 gm,
        u8* out_usable_cap
    ) const noexcept {
        u8 live[2][kMaxWidth] = {};
        const u16 term_end = tbl.layer_tot_end[kLayers][rc_o_];
        bool any_live = false;
        for (u16 q = 0U; q < term_end; ++q) {
            live[kLayers & 1][q] = term_dmask[q];
            if (term_dmask[q] != 0U) {
                any_live = true;
            }
        }
        if (!any_live) {
            return;
        }
        for (int r = kLayers - 1; r >= 0; --r) {
            const u16 prev_off = tbl.layer_off[r];
            const u16 prev_end = tbl.layer_tot_end[r][rc_o_];
            const u8* const curr_lv = live[(r + 1) & 1];
            u8* const prev_lv = live[r & 1];
            const DoraVec* const f_prev = f_buf + prev_off;
            const int cap = static_cast<int>(cap_grp[r]);
            const int g = static_cast<int>((gm >> static_cast<unsigned>(r)) & 1U);
            u8 max_c = out_usable_cap[r];
            for (u16 u = 0U; u < prev_end; ++u) {
                const auto& fu = f_prev[u];
                const int rem = rc_o_ - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = tbl.fwd[prev_off + u][g];
                u8 u_dm = 0U;
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v == kMarkedDeadState || curr_lv[v] == 0U) {
                        continue;
                    }
                    const u8 ndm = curr_lv[v];
                    bool edge_live = false;
                    if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d0_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                 1U) != 0U) {
                                u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                edge_live = true;
                            }
                        }
                    }
                    if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d1_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                 1U) != 0U) {
                                u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                edge_live = true;
                            }
                        }
                    }
                    if (edge_live && static_cast<u8>(c) > max_c) {
                        max_c = static_cast<u8>(c);
                    }
                }
                prev_lv[u] = u_dm;
            }
            out_usable_cap[r] = max_c;
        }
    }

    template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
    void backward_usable_caps_dora_fast_impl(
        const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u8* out_usable_cap
    ) const noexcept {
        u8 live[2][256] = {};
        const u16 term_end = tbl.layer_tot_end[kLayers][rc_o_];
        bool any_live = false;
        for (u16 q = 0U; q < term_end; ++q) {
            live[kLayers & 1][q] = term_dmask[q];
            if (term_dmask[q] != 0U) {
                any_live = true;
            }
        }
        if (!any_live) {
            return;
        }
        for (int r = kLayers - 1; r >= 0; --r) {
            const u16 prev_off = tbl.layer_off[r];
            const u16 prev_end = tbl.layer_tot_end[r][rc_o_];
            const u8* const curr_lv = live[(r + 1) & 1];
            u8* const prev_lv = live[r & 1];
            const DoraVec* const f_prev = f_buf + prev_off;
            const int cap = static_cast<int>(cap_grp[r]);
            u8 max_c = out_usable_cap[r];
            for (u16 u = 0U; u < prev_end; ++u) {
                const auto& fu = f_prev[u];
                const int rem = rc_o_ - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = tbl.fwd[prev_off + u];
                u8 u_dm = 0U;
                for (int c = 0; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v == hydra3::v8_dfa::kDeadState || curr_lv[v] == 0U) {
                        continue;
                    }
                    const u8 ndm = curr_lv[v];
                    bool edge_live = false;
                    if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d0_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                 1U) != 0U) {
                                u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                edge_live = true;
                            }
                        }
                    }
                    if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d1_u[r][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                 1U) != 0U) {
                                u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                edge_live = true;
                            }
                        }
                    }
                    if (edge_live && static_cast<u8>(c) > max_c) {
                        max_c = static_cast<u8>(c);
                    }
                }
                prev_lv[u] = u_dm;
            }
            out_usable_cap[r] = max_c;
        }
    }

    void backward_usable_caps_dora_table(
        const MarkedGenbutsuAutomaton& aut,
        int grp_id,
        const u8* cap_grp,
        const double (*lw0)[5],
        const double (*lw1)[5],
        const u8 (*d0_u)[5],
        const u8 (*d1_u)[5],
        const DoraVec* f_buf,
        const u8* term_dmask,
        u16 gm,
        u8* out_usable_cap
    ) const noexcept {
        if (nontarget_uses_fast_[static_cast<std::size_t>(grp_id)]) {
            if (grp_id < 3) {
                backward_usable_caps_dora_fast_impl(
                    fast_dfa_->suit(),
                    cap_grp,
                    lw0,
                    lw1,
                    d0_u,
                    d1_u,
                    f_buf,
                    term_dmask,
                    out_usable_cap
                );
            } else {
                backward_usable_caps_dora_fast_impl(
                    fast_dfa_->honor(),
                    cap_grp,
                    lw0,
                    lw1,
                    d0_u,
                    d1_u,
                    f_buf,
                    term_dmask,
                    out_usable_cap
                );
            }
            return;
        }
        if (grp_id < 3) {
            backward_usable_caps_dora_impl(
                aut.suit(),
                cap_grp,
                lw0,
                lw1,
                d0_u,
                d1_u,
                f_buf,
                term_dmask,
                gm,
                out_usable_cap
            );
        } else {
            backward_usable_caps_dora_impl(
                aut.honor(),
                cap_grp,
                lw0,
                lw1,
                d0_u,
                d1_u,
                f_buf,
                term_dmask,
                gm,
                out_usable_cap
            );
        }
    }
};

}  // namespace hydra3::v8_joint_dfa
