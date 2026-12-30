#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail_v8_mwd {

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
}  // namespace detail_v8_mwd
}  // namespace hydra3::v8_joint_dfa
