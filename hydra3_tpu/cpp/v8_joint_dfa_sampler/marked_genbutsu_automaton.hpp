#pragma once

namespace hydra3::v8_joint_dfa {

using MarkedSuitDfaTable = MarkedLayeredDfaTable<
    kSuitRanks,
    kMarkedSuitStateCap,
    kMarkedSuitFwdCap,
    kMarkedSuitMaxWidth,
    kMarkedSuitEdgeCap,
    kMarkedSuitTermCap>;

using MarkedHonorDfaTable = MarkedLayeredDfaTable<
    kHonorFaces,
    kMarkedHonorStateCap,
    kMarkedHonorFwdCap,
    kMarkedHonorMaxWidth,
    kMarkedHonorEdgeCap,
    kMarkedHonorTermCap>;

class MarkedGenbutsuAutomaton {
public:
    MarkedGenbutsuAutomaton() {
        build_suit_dfa();
        build_honor_dfa();
        build_agg_tables();
    }

    static const MarkedGenbutsuAutomaton& global() {
        static const MarkedGenbutsuAutomaton instance;
        return instance;
    }

    const MarkedSuitDfaTable& suit() const noexcept {
        return suit_;
    }

    const MarkedHonorDfaTable& honor() const noexcept {
        return honor_;
    }

    MarkedSuitDfaCensus suit_census() const noexcept {
        return suit_.census();
    }

    MarkedSuitDfaCensus honor_census() const noexcept {
        return honor_.census();
    }

    u8 fwd_agg(int cmode, u8 agg, u8 scls, u8 ccls) const noexcept {
        return fwd_agg_trans_[cmode][agg][scls][ccls];
    }

    u64 rev_agg_mask(int cmode, u8 next_agg, u8 scls, u8 ccls) const noexcept {
        return rev_agg_mask_[cmode][next_agg][scls][ccls];
    }

    std::size_t used_table_bytes() const noexcept {
        return suit_.used_table_bytes() + honor_.used_table_bytes() + sizeof(fwd_agg_trans_) +
            sizeof(rev_agg_mask_);
    }

    bool accepts_std_or_chii_checked(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi
    ) const noexcept {
        const bool allow_chii = (rc_o == 13) && allow_chiitoi;
        const int cmode = allow_chii ? 1 : 0;
        u8 agg = allow_chii ? 0U : 3U;
        for (int m = 0; m < 3; ++m) {
            const u16 gm =
                static_cast<u16>((genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            const u16 tid = suit_.trace_terminal(h34 + m * 9, gm);
            if (tid == kMarkedDeadState) {
                return false;
            }
            const hydra3::v8_dfa::TermInfo ti = suit_.terms[tid];
            agg = fwd_agg_trans_[cmode][agg][ti.std_cls][ti.chii_cls];
            if (agg == kMarkedAggBothDead) {
                return false;
            }
        }
        const u16 hgm = static_cast<u16>((genbutsu_mask >> 27U) & 0x7FU);
        const u16 htid = honor_.trace_terminal(h34 + 27, hgm);
        if (htid == kMarkedDeadState) {
            return false;
        }
        const hydra3::v8_dfa::TermInfo hti = honor_.terms[htid];
        agg = fwd_agg_trans_[cmode][agg][hti.std_cls][hti.chii_cls];
        return agg != kMarkedAggBothDead && detail::is_marked_agg_accepting(agg, allow_chii);
    }

    bool accepts(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true
    ) const noexcept {
        if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        int tot = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > 4U) {
                return false;
            }
            tot += static_cast<int>(h34[t]);
        }
        if (tot != rc_o) {
            return false;
        }
        if (accepts_std_or_chii_checked(h34, rc_o, genbutsu_mask, allow_chiitoi)) {
            return true;
        }
        return (rc_o == 13) && allow_kokushi &&
            detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask);
    }

private:
    MarkedSuitDfaTable suit_{};
    MarkedHonorDfaTable honor_{};
    u8 fwd_agg_trans_[2][kMarkedNumLiveAgg][kMarkedNumStdCls][kMarkedNumChiiCls] = {};
    u64 rev_agg_mask_[2][kMarkedNumLiveAgg][kMarkedNumStdCls][kMarkedNumChiiCls] = {};

    void build_suit_dfa() {
        std::vector<u64> states[kSuitRanks + 1];
        std::vector<u8> raw_tot[kSuitRanks + 1];
        std::vector<std::array<i32, 10>> raw_trans[kSuitRanks];
        states[0].push_back(
            detail::pack_marked_suit_key(1U, 0U, 0U, 0U, 0U, 0U, kMChiiAllPairs, 0U)
        );
        raw_tot[0].push_back(0U);

        for (int r = 0; r < kSuitRanks; ++r) {
            const std::size_t n = states[r].size();
            raw_trans[r].resize(n);
            std::unordered_map<u64, i32> nxt_map;
            nxt_map.reserve(n * 4U + 32U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u64 pk = states[r][sid];
                const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
                const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
                const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
                const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
                const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
                const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
                const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
                const u8 tot = static_cast<u8>((pk >> 56U) & 15U);

                for (int g = 0; g < 2; ++g) {
                    const bool is_forb = (g == 1);
                    for (int c = 0; c <= 4; ++c) {
                        const auto sym = static_cast<std::size_t>(g * 5 + c);
                        if (static_cast<int>(tot) + c > kMaxConcealed) {
                            raw_trans[r][sid][sym] = -1;
                            continue;
                        }
                        u16 nc0 = 0U;
                        u16 ncp = 0U;
                        u16 nw0 = 0U;
                        u16 nwp = 0U;
                        u16 nw0f = 0U;
                        u16 nwpf = 0U;
                        detail::step_marked_suit_std(
                            c0,
                            cp,
                            w0,
                            wp,
                            w0f,
                            wpf,
                            c,
                            is_forb,
                            nc0,
                            ncp,
                            nw0,
                            nwp,
                            nw0f,
                            nwpf
                        );
                        const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                        if (nc0 == 0U && ncp == 0U && nw0 == 0U && nwp == 0U && nw0f == 0U &&
                            nwpf == 0U && nch == kMChiiDead) {
                            raw_trans[r][sid][sym] = -1;
                            continue;
                        }
                        const u8 ntot = static_cast<u8>(tot + c);
                        const u64 nkey =
                            detail::pack_marked_suit_key(nc0, ncp, nw0, nwp, nw0f, nwpf, nch, ntot);
                        const auto [it, ins] =
                            nxt_map.emplace(nkey, static_cast<i32>(states[r + 1].size()));
                        if (ins) {
                            states[r + 1].push_back(nkey);
                            raw_tot[r + 1].push_back(ntot);
                        }
                        raw_trans[r][sid][sym] = it->second;
                    }
                }
            }
        }

        const std::size_t fn = states[kSuitRanks].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u64 pk = states[kSuitRanks][sid];
            const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
            const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
            const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
            const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
            const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
            const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
            const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 56U) & 15U);
            raw_term_id[sid] = detail::intern_marked_terminal(
                detail::classify_marked_suit_std(c0, cp, w0, wp, w0f, wpf, tot),
                ch,
                tot,
                tmap,
                raw_terms
            );
        }
        suit_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_honor_dfa() {
        std::vector<u16> states[kHonorFaces + 1];
        std::vector<u8> raw_tot[kHonorFaces + 1];
        std::vector<std::array<i32, 10>> raw_trans[kHonorFaces];
        states[0].push_back(0U);
        raw_tot[0].push_back(0U);

        for (int j = 0; j < kHonorFaces; ++j) {
            const std::size_t n = states[j].size();
            raw_trans[j].resize(n);
            std::unordered_map<u16, i32> nxt_map;
            nxt_map.reserve(n * 4U + 16U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u16 pk = states[j][sid];
                const u8 sh = static_cast<u8>(pk & 7U);
                const u8 ch = static_cast<u8>((pk >> 3U) & 3U);
                const u8 tot = static_cast<u8>((pk >> 5U) & 15U);
                for (int g = 0; g < 2; ++g) {
                    const bool is_forb = (g == 1);
                    for (int c = 0; c <= 4; ++c) {
                        const auto sym = static_cast<std::size_t>(g * 5 + c);
                        if (static_cast<int>(tot) + c > kMaxConcealed) {
                            raw_trans[j][sid][sym] = -1;
                            continue;
                        }
                        const u8 nsh = detail::step_marked_hon_std(sh, c, is_forb);
                        const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                        if (nsh == 5U && nch == kMChiiDead) {
                            raw_trans[j][sid][sym] = -1;
                            continue;
                        }
                        const u8 ntot = static_cast<u8>(tot + c);
                        const u16 nkey = static_cast<u16>(
                            static_cast<unsigned>(nsh) | (static_cast<unsigned>(nch) << 3U) |
                            (static_cast<unsigned>(ntot) << 5U)
                        );
                        const auto [it, ins] =
                            nxt_map.emplace(nkey, static_cast<i32>(states[j + 1].size()));
                        if (ins) {
                            states[j + 1].push_back(nkey);
                            raw_tot[j + 1].push_back(ntot);
                        }
                        raw_trans[j][sid][sym] = it->second;
                    }
                }
            }
        }

        const std::size_t fn = states[kHonorFaces].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u16 pk = states[kHonorFaces][sid];
            const u8 sh = static_cast<u8>(pk & 7U);
            const u8 ch = static_cast<u8>((pk >> 3U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 5U) & 15U);
            raw_term_id[sid] = detail::intern_marked_terminal(
                detail::classify_marked_hon_std(sh),
                ch,
                tot,
                tmap,
                raw_terms
            );
        }
        honor_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_agg_tables() noexcept {
        std::memset(rev_agg_mask_, 0, sizeof(rev_agg_mask_));
        for (int cmode = 0; cmode < 2; ++cmode) {
            const bool allow_chii = (cmode == 1);
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                for (u8 sc = 0U; sc < kMarkedNumStdCls; ++sc) {
                    for (u8 cc = 0U; cc < kMarkedNumChiiCls; ++cc) {
                        const u8 nagg = detail::merge_marked_agg(agg, sc, cc, allow_chii);
                        fwd_agg_trans_[cmode][agg][sc][cc] = nagg;
                        if (nagg < kMarkedNumLiveAgg && (allow_chii || (agg % 4U) == 3U)) {
                            rev_agg_mask_[cmode][nagg][sc][cc] |=
                                (1ULL << static_cast<unsigned>(agg));
                        }
                    }
                }
            }
        }
    }
};
}  // namespace hydra3::v8_joint_dfa
