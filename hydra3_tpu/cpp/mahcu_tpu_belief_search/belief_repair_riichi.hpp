#pragma once

#include "belief_features.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline bool repair_riichi_world_swar(
    const Tables& tb,
    u8 w4[4][37],
    int rmask,
    const u64 genb[3],
    u64 seed,
    int kw,
    const float* b1_4x37 = nullptr,
    const float* b2_3x34 = nullptr,
    float alpha_b1 = 0.35F,
    float alpha_b2 = 0.65F,
    float b2_logit_bias = 0.0F,
    bool b2_is_nwm = false,
    u8* mutated_opp_mask_opt = nullptr
) noexcept {
    if (rmask == 0) {
        return true;
    }
    static constexpr int kOrd6[6][3] =
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const auto* ord = kOrd6[splitmix64(seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL)) % 6U];
    const bool use_b1 = (b1_4x37 != nullptr && alpha_b1 > 0.0F);
    const bool use_b2 = (b2_3x34 != nullptr && alpha_b2 > 0.0F);
    for (int zi = 0; zi < 3; ++zi) {
        const int z = ord[zi];
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        u8 h34[34];
        const int tot = fold34(w4[z], h34), mc = clamp_int((13 - tot + 1) / 3, 0, 4);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1 || tenpai_mask_u8(tb, h34, mc) != 0ULL) {
            continue;
        }
        float log_b1_z[34] = {};
        if (use_b1) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                float raw_p = b1_row[f];
                if (rf >= 0) {
                    const int cb = static_cast<int>(w4[0][f]) + static_cast<int>(w4[1][f]) +
                        static_cast<int>(w4[2][f]) + static_cast<int>(w4[3][f]);
                    const int cr = static_cast<int>(w4[0][rf]) + static_cast<int>(w4[1][rf]) +
                        static_cast<int>(w4[2][rf]) + static_cast<int>(w4[3][rf]);
                    if (cb + cr > 0) {
                        raw_p = (static_cast<float>(cb) * b1_row[f] +
                                 static_cast<float>(cr) * b1_row[rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                const float safe_p = (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                log_b1_z[f] = std::log(safe_p);
            }
        }
        float b2_z[34] = {};
        if (use_b2) {
            const float* b2_row = b2_3x34 + static_cast<std::size_t>(z) * 34U;
            if (b2_is_nwm) {
                (void)compute_b2_cal_row(b2_row, b2_logit_bias, b2_z, true);
                for (int f = 0; f < 34; ++f) {
                    b2_z[f] = std::max(b2_z[f], 1.0e-4F);
                }
            } else {
                for (int f = 0; f < 34; ++f) {
                    const float cal_w = calibrate_b2_prob(b2_row[f], b2_logit_bias);
                    b2_z[f] = std::max(cal_w, 1.0e-4F);
                }
            }
        }
        int cur_sh = std::max(1, shanten_u8(tb, h34, mc)), prev_o = -1, prev_i = -1;
        bool done = false;
        for (int dp = 0; dp < 2 && !done; ++dp) {
            int dmask = (1 << 3);
            if (dp == 1) {
                for (int d = 0; d < 3; ++d) {
                    dmask |= (d != z && ((rmask >> d) & 1) == 0) ? (1 << d) : 0;
                }
            }
            u8 don[34] = {};
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                int sc = 0;
                for (int d = 0; d < 4; ++d) {
                    sc += (((dmask >> d) & 1) != 0) ? (w4[d][f] + ((rf >= 0) ? w4[d][rf] : 0)) : 0;
                }
                don[f] = static_cast<u8>(sc);
            }
            for (int st = 0, stall = 0; st < (dp == 0 ? 16 : 24) && stall < (dp == 0 ? 3 : 10);
                 ++st) {
                int br = 9999, bsh = 99, bo = -1, bi = -1;
                float best_cost = 1.0e30F;
                u64 bk = ~0ULL;
                SuitDecompShanten sd;
                sd.build(tb, h34, don, mc);
                auto scan_pairs = [&](int max_shm, int max_shp, int prev_shm, int prev_shp) {
                    int c_in[34];
                    int n_ci = 0;
                    unsigned in_smask = 0U;
                    for (int j = 0; j < sd.n_in; ++j) {
                        const int inf = sd.in_list[j];
                        if (sd.sh_plus[inf] <= max_shp) {
                            c_in[n_ci++] = inf;
                            in_smask |= 1U
                                << static_cast<unsigned>(SuitDecompShanten::face_suit(inf));
                        }
                    }
                    if (n_ci == 0) {
                        return;
                    }
                    for (int i = 0; i < sd.n_out; ++i) {
                        const int of = sd.out_list[i];
                        const int shm = sd.sh_minus[of];
                        if (shm > max_shm) {
                            continue;
                        }
                        const bool of_prev = (shm <= prev_shm);
                        const auto octx = sd.make_out_ctx(h34, of, in_smask);
                        for (int j = 0; j < n_ci; ++j) {
                            const int inf = c_in[j];
                            if (inf == of) {
                                continue;
                            }
                            if (of_prev && sd.sh_plus[inf] <= prev_shp) {
                                continue;
                            }
                            int sh = sd.eval_swap(tb, h34, octx, inf);
                            int pen = 0;
                            u64 cw = 0ULL;
                            if (sh == 0) {
                                --h34[of];
                                ++h34[inf];
                                cw = tenpai_mask_u8(tb, h34, mc);
                                --h34[inf];
                                ++h34[of];
                                sh = (cw == 0ULL) ? 1 : 0;
                                if (cw != 0ULL && (cw & genb[z]) != 0ULL) {
                                    pen += ((cw & ~genb[z]) == 0ULL) ? 2 : 1;
                                }
                            }
                            if (sh >= cur_sh) {
                                pen += (of == prev_i && inf == prev_o ? 4 : 0) +
                                    (don[inf] < 2U ? 2 : 0);
                            }
                            const int rc = sh * 8 + pen;
                            if (rc > br) {
                                continue;
                            }
                            const u64 km = splitmix64(
                                seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<u64>(z) << 56U) ^ (static_cast<u64>(dp) << 52U) ^
                                (static_cast<u64>(st) << 40U) ^ (static_cast<u64>(of) << 8U) ^
                                static_cast<u64>(inf)
                            );
                            float bcost = 0.0F;
                            const bool has_b2_term = (use_b2 && sh == 0 && cw != 0ULL);
                            if (has_b2_term) {
                                const u64 live_cw =
                                    ((cw & ~genb[z]) != 0ULL) ? (cw & ~genb[z]) : cw;
                                float max_bw = 1.0e-4F;
                                for (u64 m = live_cw; m != 0ULL; m &= m - 1ULL) {
                                    const int wf = std::countr_zero(m);
                                    max_bw = std::max(max_bw, b2_z[wf]);
                                }
                                bcost -= alpha_b2 * std::log(std::max(max_bw, 1.0e-4F));
                            }
                            if (use_b1) {
                                bcost -= alpha_b1 * (log_b1_z[inf] - log_b1_z[of]);
                            }
                            if (use_b1 || has_b2_term) {
                                const u64 gh = splitmix64(km ^ 0xA24BAED4963EE407ULL);
                                bcost -= kRepairGumbelTemp * gumbel01_from_hash(gh);
                            }
                            if (rc == br && bcost > best_cost + 1.0e-5F) {
                                continue;
                            }
                            const bool better = (rc < br) ||
                                (rc == br &&
                                 (bcost < best_cost - 1.0e-5F ||
                                  (std::fabs(bcost - best_cost) <= 1.0e-5F && km < bk)));
                            if (better) {
                                br = rc;
                                bsh = sh;
                                best_cost = bcost;
                                bk = km;
                                bo = of;
                                bi = inf;
                            }
                        }
                    }
                };
                // Pass 0: strictly improving swaps (sh_raw <= cur_sh - 1).
                scan_pairs(cur_sh, cur_sh - 1, -99, -99);
                // Pass 1 (rare stall): side-step swaps (sh_raw <= cur_sh).
                if (bsh >= cur_sh) {
                    scan_pairs(cur_sh + 1, cur_sh, cur_sh, cur_sh - 1);
                }
                // Pass 2 (fallback): remaining swaps only if no side-step exists.
                if (bsh > cur_sh) {
                    scan_pairs(99, 99, cur_sh + 1, cur_sh);
                }
                if (bo < 0 || bi < 0) {
                    break;
                }
                const int rfo = red_slot(bo), rfi = red_slot(bi);
                const int ot = (w4[z][bo] > 0U || rfo < 0) ? bo : rfo;
                if (w4[z][ot] == 0U) {
                    break;
                }
                int pd = -1, it = bi;
                for (int pi = 0; pi < 4 && pd < 0; ++pi) {
                    const int d = (pi == 0) ? 3 : ord[pi - 1];
                    if (((dmask >> d) & 1) == 0) {
                        continue;
                    }
                    if (w4[d][bi] > 0U) {
                        pd = d;
                        it = bi;
                    } else if (rfi >= 0 && w4[d][rfi] > 0U) {
                        pd = d;
                        it = rfi;
                    }
                }
                if (pd < 0) {
                    break;
                }
                --w4[z][ot];
                ++w4[pd][ot];
                --w4[pd][it];
                ++w4[z][it];
                if (mutated_opp_mask_opt != nullptr && pd < 3) {
                    *mutated_opp_mask_opt |= static_cast<u8>(1U << static_cast<u32>(pd));
                }
                --h34[bo];
                ++h34[bi];
                --don[bi];
                ++don[bo];
                prev_o = bo;
                prev_i = bi;
                stall = (bsh < cur_sh) ? 0 : (stall + 1);
                cur_sh = std::min(cur_sh, bsh);
                done = (bsh == 0);
                if (done) {
                    break;
                }
            }
        }
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        u8 h34[34];
        const int tot = fold34(w4[z], h34), mc = clamp_int((13 - tot + 1) / 3, 0, 4);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1 || shanten_u8(tb, h34, mc) != 0 ||
            tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            return false;
        }
    }
    return true;
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
