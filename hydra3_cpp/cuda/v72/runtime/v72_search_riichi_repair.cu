#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_search.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/swar_hand.hpp"
#include "v72_search_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(128, 4) v72_search_enforce_riichi_tenpai_kernel(
    RiichiRepairArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kw = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kw >= a.num_worlds || a.tok_pub_96 == nullptr || a.worlds_4x37 == nullptr ||
        a.tables.shanten == nullptr || a.tables.hand_bits == nullptr ||
        a.tables.suit_flags == nullptr) {
        return;
    }

    int riichi_mask = 0;
    if (__bfloat162float(a.tok_pub_96[35 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 1;
    }
    if (__bfloat162float(a.tok_pub_96[36 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 2;
    }
    if (__bfloat162float(a.tok_pub_96[37 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 4;
    }
    if (riichi_mask == 0) {
        if (lane == 0 && a.world_valid_out != nullptr) {
            a.world_valid_out[kw] = 1U;
        }
        return;
    }

    __shared__ RiichiRepairSmem s_all[4];
    RiichiRepairSmem& ws = s_all[warp];

    std::uint8_t* g_w4 = a.worlds_4x37 + static_cast<Sz>(kw) * 148U;
    for (int idx = lane; idx < 148; idx += 32) {
        ws.w4[idx / 37][idx % 37] = g_w4[idx];
    }
    __syncwarp();

    const U64 perm_h = search_sm64(a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL));
    const int p_id = static_cast<int>(perm_h % 6ULL);
    int ord0 = 0;
    int ord1 = 1;
    int ord2 = 2;
    if (p_id == 1) {
        ord0 = 0;
        ord1 = 2;
        ord2 = 1;
    } else if (p_id == 2) {
        ord0 = 1;
        ord1 = 0;
        ord2 = 2;
    } else if (p_id == 3) {
        ord0 = 1;
        ord1 = 2;
        ord2 = 0;
    } else if (p_id == 4) {
        ord0 = 2;
        ord1 = 0;
        ord2 = 1;
    } else if (p_id == 5) {
        ord0 = 2;
        ord1 = 1;
        ord2 = 0;
    }

    bool any_modified = false;
    for (int zi = 0; zi < 3; ++zi) {
        const int z = (zi == 0) ? ord0 : ((zi == 1) ? ord1 : ord2);
        if (((riichi_mask >> z) & 1) == 0) {
            continue;
        }
        __syncwarp();
        for (int f = lane; f < 34; f += 32) {
            const int rf = s_red_slot_for_face(f);
            std::uint8_t c = ws.w4[z][f];
            if (rf >= 0) {
                c = static_cast<std::uint8_t>(c + ws.w4[z][rf]);
            }
            ws.hand34[f] = c;
        }
        __syncwarp();

        int mc = 0;
        int cur_sh = 99;
        int already_ok = 1;
        if (lane == 0) {
            int tot = 0;
            for (int f = 0; f < 34; ++f) {
                tot += static_cast<int>(ws.hand34[f]);
            }
            mc = (13 - tot + 1) / 3;
            mc = (mc < 0) ? 0 : ((mc > 4) ? 4 : mc);
            if (tot > 0 && (tot % 3) == 1) {
                already_ok = s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, -1, -1) ? 1 : 0;
                if (already_ok == 0) {
                    cur_sh = s_opp_shanten(a.tables, ws.hand34, mc);
                    if (cur_sh <= 0) {
                        cur_sh = 1;
                    }
                }
            }
        }
        mc = __shfl_sync(0xFFFFFFFFU, mc, 0);
        cur_sh = __shfl_sync(0xFFFFFFFFU, cur_sh, 0);
        already_ok = __shfl_sync(0xFFFFFFFFU, already_ok, 0);
        if (already_ok != 0) {
            continue;
        }

        // Repair opponent z strictly via tile-conserving swaps:
        //   d_pass 0: wall bag (zone 3) only (leaves non-riichi sampled hands untouched).
        //   d_pass 1: joint pool of wall bag + all non-riichi opponents (breaks wall depletion
        //             or split-donor plateaus without ever breaking another riichi opponent!).
        int prev_out = -1;
        int prev_in = -1;
        int done_now = 0;
        for (int d_pass = 0; d_pass < 2 && done_now == 0; ++d_pass) {
            int donor_mask = (1 << 3);
            if (d_pass == 1) {
                for (int d = 0; d < 3; ++d) {
                    if (d != z && ((riichi_mask >> d) & 1) == 0) {
                        donor_mask |= (1 << d);
                    }
                }
            }
            for (int f = lane; f < 34; f += 32) {
                const int rf = s_red_slot_for_face(f);
                int sum_c = 0;
                bool any_unfb = false;
                for (int d = 0; d < 4; ++d) {
                    if (((donor_mask >> d) & 1) == 0) {
                        continue;
                    }
                    const std::uint8_t c_reg = ws.w4[d][f];
                    const std::uint8_t c_red = (rf >= 0) ? ws.w4[d][rf] : 0U;
                    sum_c += static_cast<int>(c_reg) + static_cast<int>(c_red);
                    if (a.forbid_4x37_opt == nullptr) {
                        if ((c_reg + c_red) > 0U) {
                            any_unfb = true;
                        }
                    } else {
                        if (c_reg > 0U && a.forbid_4x37_opt[z * 37 + f] == 0U) {
                            any_unfb = true;
                        }
                        if (rf >= 0 && c_red > 0U && a.forbid_4x37_opt[z * 37 + rf] == 0U) {
                            any_unfb = true;
                        }
                    }
                }
                ws.donor34[f] = static_cast<std::uint8_t>(sum_c);
                ws.forbid34[f] = (sum_c > 0 && !any_unfb) ? 1U : 0U;
            }
            __syncwarp();

            const int max_steps = (d_pass == 0) ? 16 : 24;
            const int stall_lim = (d_pass == 0) ? 3 : 10;
            int stall = 0;
            for (int step = 0; step < max_steps; ++step) {
                int best_sh = 99;
                int best_rank = 9999;
                int best_out = -1;
                int best_in = -1;
                int used_fb = 0;

                for (int allow_fb = 0; allow_fb < 2; ++allow_fb) {
                    if (allow_fb == 1) {
                        if (a.forbid_4x37_opt == nullptr) {
                            break;
                        }
                        // Only relax forbid when no strictly-improving non-forbidden swap exists
                        // on the joint pass (or if no non-forbidden swap exists at all).
                        if (best_out >= 0 && (d_pass == 0 || best_sh < cur_sh)) {
                            break;
                        }
                    }
                    int l_rank = 9999;
                    int l_sh = 99;
                    U64 l_key = ~0ULL;
                    int l_out = -1;
                    int l_in = -1;

                    for (int out_f = 0; out_f < 34; ++out_f) {
                        if (ws.hand34[out_f] == 0U) {
                            continue;
                        }
                        for (int pass_l = 0; pass_l < 2; ++pass_l) {
                            const int in_f = lane + pass_l * 32;
                            if (in_f >= 34 || in_f == out_f) {
                                continue;
                            }
                            if (ws.donor34[in_f] == 0U || ws.hand34[in_f] >= 4U) {
                                continue;
                            }
                            if (allow_fb == 0 && ws.forbid34[in_f] != 0U) {
                                continue;
                            }
                            int sh_c = s_opp_shanten_swapped(a.tables, ws.hand34, mc, out_f, in_f);
                            if (sh_c == 0 &&
                                !s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, out_f, in_f)) {
                                sh_c = 1;
                            }
                            int pen = 0;
                            if (sh_c >= cur_sh) {
                                if (out_f == prev_in && in_f == prev_out) {
                                    pen += 4;
                                }
                                if (ws.donor34[in_f] < 2U) {
                                    pen += 2;
                                }
                            }
                            const int r_c = sh_c * 8 + pen;
                            const U64 k_mix = search_sm64(
                                a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<U64>(z) << 56U) ^ (static_cast<U64>(d_pass) << 52U) ^
                                (static_cast<U64>(step) << 40U) ^ (static_cast<U64>(out_f) << 8U) ^
                                static_cast<U64>(in_f)
                            );
                            if (r_c < l_rank || (r_c == l_rank && k_mix < l_key)) {
                                l_rank = r_c;
                                l_sh = sh_c;
                                l_key = k_mix;
                                l_out = out_f;
                                l_in = in_f;
                            }
                        }
                    }

                    // Warp-parallel exact min reduction over (l_rank, l_key)
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const int o_rank = __shfl_xor_sync(0xFFFFFFFFU, l_rank, off);
                        const int o_sh = __shfl_xor_sync(0xFFFFFFFFU, l_sh, off);
                        const U64 o_key = __shfl_xor_sync(0xFFFFFFFFU, l_key, off);
                        const int o_out = __shfl_xor_sync(0xFFFFFFFFU, l_out, off);
                        const int o_in = __shfl_xor_sync(0xFFFFFFFFU, l_in, off);
                        if (o_rank < l_rank || (o_rank == l_rank && o_key < l_key)) {
                            l_rank = o_rank;
                            l_sh = o_sh;
                            l_key = o_key;
                            l_out = o_out;
                            l_in = o_in;
                        }
                    }
                    if (l_out >= 0 && (best_out < 0 || l_rank < best_rank)) {
                        best_rank = l_rank;
                        best_sh = l_sh;
                        best_out = l_out;
                        best_in = l_in;
                        used_fb = allow_fb;
                    }
                }

                if (best_out < 0 || best_in < 0) {
                    break;
                }
                __syncwarp();
                if (lane == 0) {
                    const int rf_out = s_red_slot_for_face(best_out);
                    int out_t37 = best_out;
                    if (ws.w4[z][best_out] == 0U && rf_out >= 0 && ws.w4[z][rf_out] > 0U) {
                        out_t37 = rf_out;
                    }
                    const int rf_in = s_red_slot_for_face(best_in);
                    int pick_d = -1;
                    int in_t37 = best_in;
                    // Prefer wall bag (3) first, then non-riichi opponents in permuted order.
                    for (int pi = 0; pi < 4; ++pi) {
                        const int d =
                            (pi == 0) ? 3 : ((pi == 1) ? ord0 : ((pi == 2) ? ord1 : ord2));
                        if (((donor_mask >> d) & 1) == 0) {
                            continue;
                        }
                        const bool reg_a = (ws.w4[d][best_in] > 0U);
                        const bool red_a = (rf_in >= 0 && ws.w4[d][rf_in] > 0U);
                        if (!reg_a && !red_a) {
                            continue;
                        }
                        const bool reg_ok = reg_a &&
                            (used_fb != 0 || a.forbid_4x37_opt == nullptr ||
                             a.forbid_4x37_opt[z * 37 + best_in] == 0U);
                        const bool red_ok = red_a &&
                            (used_fb != 0 || a.forbid_4x37_opt == nullptr ||
                             a.forbid_4x37_opt[z * 37 + rf_in] == 0U);
                        if (reg_ok) {
                            pick_d = d;
                            in_t37 = best_in;
                            break;
                        }
                        if (red_ok) {
                            pick_d = d;
                            in_t37 = rf_in;
                            break;
                        }
                    }
                    if (pick_d >= 0) {
                        ws.w4[z][out_t37] = static_cast<std::uint8_t>(ws.w4[z][out_t37] - 1U);
                        ws.w4[pick_d][out_t37] =
                            static_cast<std::uint8_t>(ws.w4[pick_d][out_t37] + 1U);
                        ws.w4[pick_d][in_t37] =
                            static_cast<std::uint8_t>(ws.w4[pick_d][in_t37] - 1U);
                        ws.w4[z][in_t37] = static_cast<std::uint8_t>(ws.w4[z][in_t37] + 1U);

                        ws.hand34[best_out] = static_cast<std::uint8_t>(ws.hand34[best_out] - 1U);
                        ws.hand34[best_in] = static_cast<std::uint8_t>(ws.hand34[best_in] + 1U);
                        ws.donor34[best_in] = static_cast<std::uint8_t>(ws.donor34[best_in] - 1U);
                        ws.donor34[best_out] = static_cast<std::uint8_t>(ws.donor34[best_out] + 1U);

                        auto refresh_fb = [&](int ff) {
                            const int rff = s_red_slot_for_face(ff);
                            int sc = 0;
                            bool any_u = false;
                            for (int dd = 0; dd < 4; ++dd) {
                                if (((donor_mask >> dd) & 1) == 0) {
                                    continue;
                                }
                                const std::uint8_t cr = ws.w4[dd][ff];
                                const std::uint8_t cd = (rff >= 0) ? ws.w4[dd][rff] : 0U;
                                sc += static_cast<int>(cr) + static_cast<int>(cd);
                                if (a.forbid_4x37_opt == nullptr) {
                                    if ((cr + cd) > 0U) {
                                        any_u = true;
                                    }
                                } else {
                                    if (cr > 0U && a.forbid_4x37_opt[z * 37 + ff] == 0U) {
                                        any_u = true;
                                    }
                                    if (rff >= 0 && cd > 0U &&
                                        a.forbid_4x37_opt[z * 37 + rff] == 0U) {
                                        any_u = true;
                                    }
                                }
                            }
                            ws.forbid34[ff] = (sc > 0 && !any_u) ? 1U : 0U;
                        };
                        refresh_fb(best_out);
                        refresh_fb(best_in);
                    }
                }
                any_modified = true;
                prev_out = best_out;
                prev_in = best_in;
                if (best_sh < cur_sh) {
                    cur_sh = best_sh;
                    stall = 0;
                } else {
                    ++stall;
                }
                done_now = (best_sh == 0) ? 1 : 0;
                __syncwarp();
                if (done_now != 0 || stall >= stall_lim) {
                    break;
                }
            }
        }
    }

    if (any_modified) {
        for (int idx = lane; idx < 148; idx += 32) {
            g_w4[idx] = ws.w4[idx / 37][idx % 37];
        }
    }
    if (a.world_valid_out != nullptr) {
        // Final legality validation gate: verify EVERY declared-riichi opponent achieved legal
        // tenpai (shanten == 0 && >=1 non-exhausted wait); mark unrepairable worlds invalid (0).
        __syncwarp();
        if (lane == 0) {
            std::uint8_t all_ok = 1U;
            for (int z = 0; z < 3; ++z) {
                if (((riichi_mask >> z) & 1) == 0) {
                    continue;
                }
                int tot = 0;
                for (int f = 0; f < 34; ++f) {
                    const int rf = s_red_slot_for_face(f);
                    const std::uint8_t c =
                        static_cast<std::uint8_t>(ws.w4[z][f] + ((rf >= 0) ? ws.w4[z][rf] : 0U));
                    ws.hand34[f] = c;
                    tot += static_cast<int>(c);
                }
                const int mc = max(0, min(4, (13 - tot + 1) / 3));
                const int sh_f = (tot > 0 && (tot % 3) == 1)
                    ? s_opp_shanten_swapped(a.tables, ws.hand34, mc, -1, -1)
                    : 1;
                if (tot <= 0 || (tot % 3) != 1 || sh_f != 0 ||
                    !s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, -1, -1)) {
                    all_ok = 0U;
                    break;
                }
            }
            a.world_valid_out[kw] = all_ok;
        }
    }
}

}  // namespace hydra3::v72
