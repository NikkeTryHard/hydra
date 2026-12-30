#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

inline constexpr int kPow5[5] = {1, 5, 25, 125, 625};

inline u16 reverse_seam_mask_9(u16 mask) noexcept {
    u16 out = 0U;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            if (((mask >> static_cast<unsigned>(a * 3 + b)) & 1U) != 0U) {
                out = static_cast<u16>(out | (1U << static_cast<unsigned>(b * 3 + a)));
            }
        }
    }
    return out;
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa

namespace hydra3::v8_joint_dfa {

// 29.30 KiB 4+5 half-suit meet-in-the-middle exact genbutsu witness (Report #5 section 13,
// Theorem 91): precomputes 5^4 = 625 left 4-rank and 5^5 = 3,125 right 5-rank 64-bit seam-carry
// records (30,000 bytes total, L1-resident, zero external binary assets) to evaluate exact
// non-furiten tenpai across Standard U Chiitoitsu U Kokushi in ~30-50 nanoseconds.
class HalfSuitGenbutsuWitness {
public:
    HalfSuitGenbutsuWitness() {
        build_tables();
    }

    static const HalfSuitGenbutsuWitness& global() {
        static const HalfSuitGenbutsuWitness instance;
        return instance;
    }

    std::size_t used_table_bytes() const noexcept {
        return sizeof(left_) + sizeof(right_);
    }

    SuitWitnessResult classify_suit(const u8 x9[kSuitRanks], u16 g_mask) const noexcept {
        SuitWitnessResult res{};
        if (x9 == nullptr) {
            return res;
        }
        int tot = 0;
        for (int r = 0; r < kSuitRanks; ++r) {
            if (x9[r] > 4U) {
                return res;
            }
            tot += static_cast<int>(x9[r]);
        }
        if (tot == 0) {
            res.has_complete_0 = true;
            res.std_cls = kMStdC0;
            return res;
        }

        const int idx_l = static_cast<int>(x9[0]) + 5 * static_cast<int>(x9[1]) +
            25 * static_cast<int>(x9[2]) + 125 * static_cast<int>(x9[3]);
        const int idx_r = static_cast<int>(x9[4]) + 5 * static_cast<int>(x9[5]) +
            25 * static_cast<int>(x9[6]) + 125 * static_cast<int>(x9[7]) +
            625 * static_cast<int>(x9[8]);
        const HalfSuitEntry& l = left_[static_cast<std::size_t>(idx_l)];
        const HalfSuitEntry& r = right_[static_cast<std::size_t>(idx_r)];

        res.has_complete_0 = (l.c0 & r.c0) != 0U;
        res.has_complete_1 = ((l.c0 & r.c1) | (l.c1 & r.c0)) != 0U;
        res.has_any_wait_0 = ((l.w0 & r.c0) | (l.c0 & r.w0)) != 0U;
        res.has_any_wait_1 = ((l.w0 & r.c1) | (l.w1 & r.c0) | (l.c0 & r.w1) | (l.c1 & r.w0)) != 0U;

        if (g_mask != 0U) {
            u16 fl0 = 0U;
            u16 fl1 = 0U;
            u32 gl = static_cast<u32>(g_mask & 0x0FU);
            while (gl != 0U) {
                const int rk = std::countr_zero(gl);
                gl &= (gl - 1U);
                if (x9[rk] < 4U) {
                    const HalfSuitEntry& e =
                        left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])];
                    fl0 = static_cast<u16>(fl0 | e.c0);
                    fl1 = static_cast<u16>(fl1 | e.c1);
                }
            }
            u16 fr0 = 0U;
            u16 fr1 = 0U;
            u32 gr = static_cast<u32>((g_mask >> 4U) & 0x1FU);
            while (gr != 0U) {
                const int j = std::countr_zero(gr);
                gr &= (gr - 1U);
                if (x9[4 + j] < 4U) {
                    const HalfSuitEntry& e =
                        right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])];
                    fr0 = static_cast<u16>(fr0 | e.c0);
                    fr1 = static_cast<u16>(fr1 | e.c1);
                }
            }
            res.has_forb_wait_0 = ((fl0 & r.c0) | (l.c0 & fr0)) != 0U;
            res.has_forb_wait_1 = ((fl0 & r.c1) | (fl1 & r.c0) | (l.c0 & fr1) | (l.c1 & fr0)) != 0U;
        }

        const unsigned rm3 = static_cast<unsigned>(tot) % 3U;
        if (rm3 == 0U) {
            res.std_cls = res.has_complete_0 ? kMStdC0 : kMStdDead;
        } else if (rm3 == 1U) {
            if (!res.has_any_wait_1) {
                res.std_cls = kMStdDead;
            } else {
                res.std_cls = res.has_forb_wait_1 ? kMStdWpForb : kMStdWpOk;
            }
        } else {
            if (!res.has_complete_1 && !res.has_any_wait_0) {
                res.std_cls = kMStdDead;
            } else if (res.has_complete_1 && !res.has_any_wait_0) {
                res.std_cls = kMStdCpOnly;
            } else if (!res.has_complete_1) {
                res.std_cls = res.has_forb_wait_0 ? kMStdW0Forb : kMStdW0Ok;
            } else {
                res.std_cls = res.has_forb_wait_0 ? kMStdCpW0Forb : kMStdCpW0Ok;
            }
        }
        return res;
    }

    bool accepts(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true
    ) const noexcept {
        if (h34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        int total_tiles = 0;
        const bool track_chii = (rc_o == 13) && allow_chiitoi;
        int chii_pairs = 0;
        int chii_singles = 0;
        int chii_single_face = -1;
        bool chii_alive = track_chii;

        u8 sa = kMSaC0;
        for (int m = 0; m < 3; ++m) {
            const u8* const x9 = h34 + m * 9;
            int tot_m = 0;
            for (int r = 0; r < kSuitRanks; ++r) {
                const u8 c = x9[r];
                if (c > 4U) {
                    return false;
                }
                tot_m += static_cast<int>(c);
                if (chii_alive && c != 0U) {
                    if (c == 2U) {
                        ++chii_pairs;
                    } else if (c == 1U) {
                        ++chii_singles;
                        chii_single_face = m * 9 + r;
                        if (chii_singles > 1) {
                            chii_alive = false;
                        }
                    } else {
                        chii_alive = false;
                    }
                }
            }
            total_tiles += tot_m;
            if (sa == kMSaDead || tot_m == 0) {
                continue;
            }

            const int idx_l = static_cast<int>(x9[0]) + 5 * static_cast<int>(x9[1]) +
                25 * static_cast<int>(x9[2]) + 125 * static_cast<int>(x9[3]);
            const int idx_r = static_cast<int>(x9[4]) + 5 * static_cast<int>(x9[5]) +
                25 * static_cast<int>(x9[6]) + 125 * static_cast<int>(x9[7]) +
                625 * static_cast<int>(x9[8]);
            const HalfSuitEntry& l = left_[static_cast<std::size_t>(idx_l)];
            const HalfSuitEntry& r = right_[static_cast<std::size_t>(idx_r)];
            const u16 gm =
                static_cast<u16>((genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);

            const unsigned rm3 = static_cast<unsigned>(tot_m) % 3U;
            u8 scls = kMStdDead;
            if (rm3 == 0U) {
                scls = ((l.c0 & r.c0) != 0U) ? kMStdC0 : kMStdDead;
            } else if (rm3 == 1U) {
                const bool has_w1 =
                    ((l.w0 & r.c1) | (l.w1 & r.c0) | (l.c0 & r.w1) | (l.c1 & r.w0)) != 0U;
                if (has_w1) {
                    bool has_forb_w1 = false;
                    if (gm != 0U) {
                        u16 fl0 = 0U;
                        u16 fl1 = 0U;
                        u32 gl = static_cast<u32>(gm & 0x0FU);
                        while (gl != 0U) {
                            const int rk = std::countr_zero(gl);
                            gl &= (gl - 1U);
                            if (x9[rk] < 4U) {
                                const HalfSuitEntry& e =
                                    left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])];
                                fl0 = static_cast<u16>(fl0 | e.c0);
                                fl1 = static_cast<u16>(fl1 | e.c1);
                            }
                        }
                        u16 fr0 = 0U;
                        u16 fr1 = 0U;
                        u32 gr = static_cast<u32>((gm >> 4U) & 0x1FU);
                        while (gr != 0U) {
                            const int j = std::countr_zero(gr);
                            gr &= (gr - 1U);
                            if (x9[4 + j] < 4U) {
                                const HalfSuitEntry& e =
                                    right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])];
                                fr0 = static_cast<u16>(fr0 | e.c0);
                                fr1 = static_cast<u16>(fr1 | e.c1);
                            }
                        }
                        has_forb_w1 =
                            ((fl0 & r.c1) | (fl1 & r.c0) | (l.c0 & fr1) | (l.c1 & fr0)) != 0U;
                    }
                    scls = has_forb_w1 ? kMStdWpForb : kMStdWpOk;
                }
            } else {
                const bool has_c1 = ((l.c0 & r.c1) | (l.c1 & r.c0)) != 0U;
                const bool has_w0 = ((l.w0 & r.c0) | (l.c0 & r.w0)) != 0U;
                if (has_c1 && !has_w0) {
                    scls = kMStdCpOnly;
                } else if (has_w0) {
                    bool has_forb_w0 = false;
                    if (gm != 0U) {
                        u16 fl0 = 0U;
                        u32 gl = static_cast<u32>(gm & 0x0FU);
                        while (gl != 0U) {
                            const int rk = std::countr_zero(gl);
                            gl &= (gl - 1U);
                            if (x9[rk] < 4U) {
                                fl0 = static_cast<u16>(
                                    fl0 |
                                    left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])].c0
                                );
                            }
                        }
                        u16 fr0 = 0U;
                        u32 gr = static_cast<u32>((gm >> 4U) & 0x1FU);
                        while (gr != 0U) {
                            const int j = std::countr_zero(gr);
                            gr &= (gr - 1U);
                            if (x9[4 + j] < 4U) {
                                fr0 = static_cast<u16>(
                                    fr0 |
                                    right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])].c0
                                );
                            }
                        }
                        has_forb_w0 = ((fl0 & r.c0) | (l.c0 & fr0)) != 0U;
                    }
                    if (!has_c1) {
                        scls = has_forb_w0 ? kMStdW0Forb : kMStdW0Ok;
                    } else {
                        scls = has_forb_w0 ? kMStdCpW0Forb : kMStdCpW0Ok;
                    }
                }
            }
            sa = detail::merge_marked_std_agg(sa, scls);
        }

        u8 sh = 0U;
        for (int h = 0; h < kHonorFaces; ++h) {
            const u8 c = h34[27 + h];
            if (c > 4U) {
                return false;
            }
            total_tiles += static_cast<int>(c);
            if (chii_alive && c != 0U) {
                if (c == 2U) {
                    ++chii_pairs;
                } else if (c == 1U) {
                    ++chii_singles;
                    chii_single_face = 27 + h;
                    if (chii_singles > 1) {
                        chii_alive = false;
                    }
                } else {
                    chii_alive = false;
                }
            }
            if (sa != kMSaDead && sh != 5U) {
                const bool is_forb =
                    ((genbutsu_mask >> static_cast<unsigned>(27 + h)) & 1ULL) != 0ULL;
                sh = detail::step_marked_hon_std(sh, static_cast<int>(c), is_forb);
            }
        }
        if (total_tiles != rc_o) {
            return false;
        }
        if (sa != kMSaDead) {
            sa = detail::merge_marked_std_agg(sa, detail::classify_marked_hon_std(sh));
        }

        const bool std_any = (sa == kMSaDoneOk || sa == kMSaDoneForb);
        const bool std_forb = (sa == kMSaDoneForb);
        const bool chii_any = chii_alive && (chii_pairs == 6) && (chii_singles == 1);
        const bool chii_forb = chii_any &&
            (((genbutsu_mask >> static_cast<unsigned>(chii_single_face)) & 1ULL) != 0ULL);

        if (std_any || chii_any) {
            return !std_forb && !chii_forb;
        }
        return (rc_o == 13) && allow_kokushi &&
            detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask);
    }

private:
    std::array<HalfSuitEntry, kHalfSuitLeftCount> left_{};
    std::array<HalfSuitEntry, kHalfSuitRightCount> right_{};

    void build_tables() noexcept {
        using hydra3::v8_dfa::detail::step_melds_9;

        for (int idx = 0; idx < kHalfSuitLeftCount; ++idx) {
            int tmp = idx;
            int x[4];
            for (int r = 0; r < 4; ++r) {
                x[r] = tmp % 5;
                tmp /= 5;
            }
            u16 c0 = 1U;
            u16 c1 = 0U;
            for (int r = 0; r < 4; ++r) {
                const int c = x[r];
                const u16 nc0 = step_melds_9(c0, c);
                u16 nc1 = step_melds_9(c1, c);
                if (c >= 2) {
                    nc1 = static_cast<u16>(nc1 | step_melds_9(c0, c - 2));
                }
                c0 = nc0;
                c1 = nc1;
            }
            left_[static_cast<std::size_t>(idx)].c0 = c0;
            left_[static_cast<std::size_t>(idx)].c1 = c1;
        }

        for (int idx = 0; idx < kHalfSuitLeftCount; ++idx) {
            int tmp = idx;
            u16 w0 = 0U;
            u16 w1 = 0U;
            for (int r = 0; r < 4; ++r) {
                const int c = tmp % 5;
                tmp /= 5;
                if (c < 4) {
                    const HalfSuitEntry& e =
                        left_[static_cast<std::size_t>(idx + detail::kPow5[r])];
                    w0 = static_cast<u16>(w0 | e.c0);
                    w1 = static_cast<u16>(w1 | e.c1);
                }
            }
            left_[static_cast<std::size_t>(idx)].w0 = w0;
            left_[static_cast<std::size_t>(idx)].w1 = w1;
        }

        for (int idx = 0; idx < kHalfSuitRightCount; ++idx) {
            int tmp = idx;
            int x[5];
            for (int j = 0; j < 5; ++j) {
                x[j] = tmp % 5;
                tmp /= 5;
            }
            u16 c0 = 1U;
            u16 c1 = 0U;
            for (int j = 4; j >= 0; --j) {
                const int c = x[j];
                const u16 nc0 = step_melds_9(c0, c);
                u16 nc1 = step_melds_9(c1, c);
                if (c >= 2) {
                    nc1 = static_cast<u16>(nc1 | step_melds_9(c0, c - 2));
                }
                c0 = nc0;
                c1 = nc1;
            }
            right_[static_cast<std::size_t>(idx)].c0 = detail::reverse_seam_mask_9(c0);
            right_[static_cast<std::size_t>(idx)].c1 = detail::reverse_seam_mask_9(c1);
        }

        for (int idx = 0; idx < kHalfSuitRightCount; ++idx) {
            int tmp = idx;
            u16 w0 = 0U;
            u16 w1 = 0U;
            for (int j = 0; j < 5; ++j) {
                const int c = tmp % 5;
                tmp /= 5;
                if (c < 4) {
                    const HalfSuitEntry& e =
                        right_[static_cast<std::size_t>(idx + detail::kPow5[j])];
                    w0 = static_cast<u16>(w0 | e.c0);
                    w1 = static_cast<u16>(w1 | e.c1);
                }
            }
            right_[static_cast<std::size_t>(idx)].w0 = w0;
            right_[static_cast<std::size_t>(idx)].w1 = w1;
        }
    }
};

inline bool fast_exact_non_furiten_tenpai(
    const u8 h34[kTileFaces],
    int rc_o,
    u64 genbutsu_mask,
    bool allow_chiitoi = true,
    bool allow_kokushi = true
) noexcept {
    return HalfSuitGenbutsuWitness::global()
        .accepts(h34, rc_o, genbutsu_mask, allow_chiitoi, allow_kokushi);
}
}  // namespace hydra3::v8_joint_dfa
