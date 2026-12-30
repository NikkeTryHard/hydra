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

__global__ void __launch_bounds__(128, 4) v72_search_inject_worlds_kernel(InjectWorldsArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kw = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kw >= a.num_worlds) {
        return;
    }

    __shared__ WorldWarpSmem s_all[4];
    WorldWarpSmem& ws = s_all[warp];

    const auto* pub_u4 = reinterpret_cast<const uint4*>(a.tok_pub_96);
    Bf16* dst128_bf = a.tok_priv_104_out + static_cast<Sz>(kw) * 39U * kTokPrivW;
    auto* dst_u4 = reinterpret_cast<uint4*>(dst128_bf);
    auto* dst128 = reinterpret_cast<std::uint16_t*>(dst128_bf);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Broadcast public [39, 128] into [39, 144] cols 0..127 & zero cols 128..143 (all 32 lanes)
    constexpr int kPubU4 = kTokPubW / 8;  // 16
    constexpr int kPrivU4 = kTokPrivW / 8;  // 18
    for (int idx = lane; idx < 39 * kPrivU4; idx += 32) {
        const int row = idx / kPrivU4;
        const int c4 = idx % kPrivU4;
        dst_u4[idx] = (c4 < kPubU4) ? pub_u4[row * kPubU4 + c4] : z4;
    }

    // 2. Unpack sampled world [4, 37] -> folded 34-face opponent hands + unseen wall bag + red masks
    const std::uint8_t* w4 = a.worlds_4x37 + static_cast<Sz>(kw) * 148U;
    for (int f = lane; f < 37; f += 32) {
        ws.wall_rem37[f] = w4[3 * 37 + f];
    }
    for (int f = lane; f < 34; f += 32) {
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        for (int z = 0; z < 3; ++z) {
            std::uint8_t c = w4[z * 37 + f];
            if (red_f >= 0) {
                c = static_cast<std::uint8_t>(c + w4[z * 37 + red_f]);
            }
            ws.opp_hand[z][f] = c;
        }
        std::uint8_t wc = w4[3 * 37 + f];
        if (red_f >= 0) {
            wc = static_cast<std::uint8_t>(wc + w4[3 * 37 + red_f]);
        }
        ws.wall_bag[f] = wc;
        ws.ura_mult[f] = 0U;
        ws.hero_hand[f] = static_cast<std::uint8_t>(
            fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 0]) + 0.5F)
        );
    }
    if (lane < 3) {
        ws.opp_red_mask[lane] = static_cast<std::uint8_t>(
            ((w4[lane * 37 + 34] > 0U) ? 1U : 0U) | ((w4[lane * 37 + 35] > 0U) ? 2U : 0U) |
            ((w4[lane * 37 + 36] > 0U) ? 4U : 0U)
        );
        ws.opp_riichi[lane] =
            (__bfloat162float(a.tok_pub_96[(35 + lane) * kTokPubW + 94]) > 0.5F) ? 1U : 0U;
        ws.opp_concealed[lane] =
            (__bfloat162float(a.tok_pub_96[(35 + lane) * kTokPubW + 95]) > 0.5F) ? 1U : 0U;
    }
    __syncwarp();

    // 2b. Split unseen zone-3 bag into live wall vs unseen dead wall without replacement,
    //     subtracting sampled dead-wall tiles from wall_bag/wall_red5 and sampling n_dora ura-dora!
    if (lane == 3) {
        int wrem_tot = 0;
        for (int f = 0; f < 37; ++f) {
            wrem_tot += static_cast<int>(ws.wall_rem37[f]);
        }
        const int pub_live = static_cast<int>(
            fmaxf(0.0F, __bfloat162float(a.tok_pub_96[38 * kTokPubW + 89]) * 70.0F + 0.5F)
        );
        const int live_wall = (pub_live > wrem_tot) ? wrem_tot : ((pub_live > 70) ? 70 : pub_live);
        const int dead_rem = (wrem_tot > live_wall) ? (wrem_tot - live_wall) : 0;
        int n_dora = 0;
        for (int f = 0; f < 34; ++f) {
            n_dora += static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 8]) * 4.0F + 0.5F)
            );
        }
        if (n_dora < 1) {
            n_dora = 1;
        }
        if (n_dora > 5) {
            n_dora = 5;
        }
        int wred = static_cast<int>(ws.wall_rem37[34] > 0U) +
            static_cast<int>(ws.wall_rem37[35] > 0U) + static_cast<int>(ws.wall_rem37[36] > 0U);
        if (!a.privq_factorization_a) {
            int pool_rem = wrem_tot;
            U64 st = search_sm64(a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL));
            for (int k = 0; k < dead_rem && pool_rem > 0; ++k) {
                st = search_sm64(st);
                int pick = static_cast<int>(st % static_cast<U64>(pool_rem));
                int chosen_t37 = 0;
                for (int t = 0; t < 37; ++t) {
                    const int cnt = static_cast<int>(ws.wall_rem37[t]);
                    if (pick < cnt) {
                        chosen_t37 = t;
                        break;
                    }
                    pick -= cnt;
                }
                if (ws.wall_rem37[chosen_t37] > 0U) {
                    ws.wall_rem37[chosen_t37] =
                        static_cast<std::uint8_t>(ws.wall_rem37[chosen_t37] - 1U);
                    --pool_rem;
                    const int face = (chosen_t37 == 34)
                        ? 4
                        : ((chosen_t37 == 35) ? 13 : ((chosen_t37 == 36) ? 22 : chosen_t37));
                    if (ws.wall_bag[face] > 0U) {
                        ws.wall_bag[face] = static_cast<std::uint8_t>(ws.wall_bag[face] - 1U);
                    }
                    if (chosen_t37 >= 34 && wred > 0) {
                        --wred;
                    }
                    if (k < n_dora) {
                        const int dora_f = s_dora_next_face(face);
                        ws.ura_mult[dora_f] = static_cast<std::uint8_t>(ws.ura_mult[dora_f] + 1U);
                    }
                }
            }
        }
        ws.wall_rem = live_wall;
        ws.wall_red5 = wred;
    }
    __syncwarp();

    // 3. Exact SWAR fast_can_win_mask + opp stats for all 3 opponents in parallel (lanes 0..2!)
    if (lane < 3) {
        const int z = lane;
        U32 hm = 0U;
        U32 hp = 0U;
        U32 hs = 0U;
        U32 hz = 0U;
        U32 sm = 0U;
        U32 sp = 0U;
        U32 ss = 0U;
        int tot = 0;
        for (int r = 0; r < 9; ++r) {
            const U32 cm = ws.opp_hand[z][r];
            const U32 cp = ws.opp_hand[z][9 + r];
            const U32 cs = ws.opp_hand[z][18 + r];
            hm |= cm << static_cast<U32>(r * 3);
            hp |= cp << static_cast<U32>(r * 3);
            hs |= cs << static_cast<U32>(r * 3);
            sm += cm;
            sp += cp;
            ss += cs;
        }
        for (int r = 0; r < 7; ++r) {
            const U32 cz = ws.opp_hand[z][27 + r];
            hz |= cz << static_cast<U32>(r * 3);
            tot += static_cast<int>(cz);
        }
        tot += static_cast<int>(sm + sp + ss);
        int mc = (13 - tot + 1) / 3;
        ws.opp_mc[z] = static_cast<std::uint8_t>((mc < 0) ? 0 : ((mc > 4) ? 4 : mc));
        U64 cw = (a.tables.hand_bits != nullptr && a.tables.suit_flags != nullptr)
            ? mahcu::swar::fast_can_win_mask(
                  a.tables,
                  hm | (sm << 27U),
                  hp | (sp << 27U),
                  hs | (ss << 27U),
                  hz
              )
            : 0ULL;
        if (ws.opp_mc[z] == 0U) {
            cw |= s_kokushi_wait_mask(hm, hp, hs, hz);
        }
        ws.cw[z] = cw;
        const int opp_sh = (a.tables.shanten != nullptr)
            ? s_opp_shanten(a.tables, ws.opp_hand[z], static_cast<int>(ws.opp_mc[z]))
            : 3;
        int wait_live = 0;
        int opp_dora = 0;
        int ura_cnt = 0;
        bool opp_furiten = false;
        for (int f = 0; f < 34; ++f) {
            const int dm = static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 7]) * 4.0F + 0.5F)
            );
            // Mirror packet_v72.cu:1799-1828: include opponent open-meld & closed-kan tiles
            // (public col 47 + z = meld_cnt_seat[op][f] * 0.25) in opp_dora and ura_cnt.
            const int meld_f = static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 47 + z]) * 4.0F + 0.5F)
            );
            const int tot_f = static_cast<int>(ws.opp_hand[z][f]) + meld_f;
            opp_dora += tot_f * dm;
            if (!a.privq_factorization_a) {
                ura_cnt += tot_f * static_cast<int>(ws.ura_mult[f]);
            }
            if (((cw >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                wait_live += static_cast<int>(ws.wall_bag[f]);
                // Mirror packet_v72.cu furiten = river (col 64+z) | permanent Riichi pass-furiten
                // via genbutsu (col 28+6*z) | same-cycle pass-furiten (col 96+z).
                const bool river_f = __bfloat162float(a.tok_pub_96[f * kTokPubW + 64 + z]) > 0.1F;
                const bool genb_f =
                    __bfloat162float(a.tok_pub_96[f * kTokPubW + 28 + z * 6]) > 0.5F;
                const bool pass_f = __bfloat162float(a.tok_pub_96[f * kTokPubW + 96 + z]) > 0.5F;
                if (river_f || genb_f || pass_f) {
                    opp_furiten = true;
                }
            }
        }
        int red_cnt = __popc(static_cast<U32>(ws.opp_red_mask[z]) & 7U);
        const Bf16* opp_row = a.tok_pub_96 + (35 + z) * kTokPubW;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (__bfloat162float(opp_row[68 + m * 6]) > 0.5F) {
                ++red_cnt;
            }
        }
        int deal_in_nf = 0;
        if (!opp_furiten && cw != 0ULL) {
            for (int f = 0; f < 34; ++f) {
                if (((cw >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                    deal_in_nf += static_cast<int>(ws.hero_hand[f]);
                }
            }
        }
        ws.opp_furiten[z] = opp_furiten ? 1U : 0U;
        ws.opp_sh[z] = static_cast<std::int8_t>(opp_sh);
        ws.opp_dora[z] = static_cast<std::uint8_t>(opp_dora);
        ws.opp_red[z] = static_cast<std::uint8_t>(red_cnt);
        ws.opp_ura[z] = static_cast<std::uint8_t>(ura_cnt);
        ws.opp_wait_live[z] = static_cast<std::uint16_t>(wait_live);
        ws.opp_deal_in_nf[z] = static_cast<std::uint8_t>(deal_in_nf);
    }
    __syncwarp();

    if (lane == 0) {
        int hdi = 0;
        int hdi_nf = 0;
        const U64 any_cw = ws.cw[0] | ws.cw[1] | ws.cw[2];
        const U64 any_nf = ((ws.opp_furiten[0] == 0U) ? ws.cw[0] : 0ULL) |
            ((ws.opp_furiten[1] == 0U) ? ws.cw[1] : 0ULL) |
            ((ws.opp_furiten[2] == 0U) ? ws.cw[2] : 0ULL);
        for (int f = 0; f < 34; ++f) {
            const U64 fb = 1ULL << static_cast<U32>(f);
            if ((any_cw & fb) != 0ULL) {
                hdi += static_cast<int>(ws.hero_hand[f]);
            }
            if ((any_nf & fb) != 0ULL) {
                hdi_nf += static_cast<int>(ws.hero_hand[f]);
            }
        }
        ws.hero_deal_in = hdi;
        ws.hero_nf_deal_in = hdi_nf;
        ws.total_opp_tenpai =
            (ws.cw[0] != 0ULL ? 1 : 0) + (ws.cw[1] != 0ULL ? 1 : 0) + (ws.cw[2] != 0ULL ? 1 : 0);
    }
    __syncwarp();

    // 4. Write tile rows 0..33 cols 128..143 via TWO 16-byte uint4 stores (matches packet_v72.cu)
    const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
    const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
    const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
    for (int f = lane; f < 34; f += 32) {
        const U64 fb = 1ULL << static_cast<U32>(f);
        const std::uint16_t h0 = f2bf_u16(static_cast<float>(ws.opp_hand[0][f]) * 0.25F);
        const std::uint16_t h1 = f2bf_u16(static_cast<float>(ws.opp_hand[1][f]) * 0.25F);
        const std::uint16_t h2 = f2bf_u16(static_cast<float>(ws.opp_hand[2][f]) * 0.25F);
        const std::uint16_t wb = f2bf_u16(static_cast<float>(ws.wall_bag[f]) * 0.25F);
        const bool bw0 = (ws.cw[0] & fb) != 0ULL;
        const bool bw1 = (ws.cw[1] & fb) != 0ULL;
        const bool bw2 = (ws.cw[2] & fb) != 0ULL;
        const std::uint16_t w0 = f2bf_u16(bw0 ? 1.0F : 0.0F);
        const std::uint16_t w1 = f2bf_u16(bw1 ? 1.0F : 0.0F);
        const std::uint16_t w2 = f2bf_u16(bw2 ? 1.0F : 0.0F);
        const std::uint16_t ur = a.privq_factorization_a
            ? static_cast<std::uint16_t>(0U)
            : f2bf_u16(static_cast<float>(ws.ura_mult[f]) * 0.25F);

        const bool nf0 = bw0 && (ws.opp_furiten[0] == 0U);
        const bool nf1 = bw1 && (ws.opp_furiten[1] == 0U);
        const bool nf2 = bw2 && (ws.opp_furiten[2] == 0U);
        int max_dw = 0;
        if (nf0 && dr0 > max_dw) {
            max_dw = dr0;
        }
        if (nf1 && dr1 > max_dw) {
            max_dw = dr1;
        }
        if (nf2 && dr2 > max_dw) {
            max_dw = dr2;
        }
        const bool any_rii_w = (bw0 && ws.opp_riichi[0] != 0U) || (bw1 && ws.opp_riichi[1] != 0U) ||
            (bw2 && ws.opp_riichi[2] != 0U);
        const bool any_dama_w = (bw0 && ws.opp_riichi[0] == 0U && ws.opp_concealed[0] != 0U) ||
            (bw1 && ws.opp_riichi[1] == 0U && ws.opp_concealed[1] != 0U) ||
            (bw2 && ws.opp_riichi[2] == 0U && ws.opp_concealed[2] != 0U);

        auto* r4 = reinterpret_cast<uint4*>(dst128 + f * kTokPrivW + kTokPubW);
        r4[0] =
            make_uint4(pack2_u16(h0, h1), pack2_u16(h2, wb), pack2_u16(w0, w1), pack2_u16(w2, ur));
        r4[1] = make_uint4(
            pack2_u16(f2bf_u16(nf0 ? 1.0F : 0.0F), f2bf_u16(nf1 ? 1.0F : 0.0F)),
            pack2_u16(f2bf_u16(nf2 ? 1.0F : 0.0F), f2bf_u16((nf0 || nf1 || nf2) ? 1.0F : 0.0F)),
            pack2_u16(
                f2bf_u16(clamp01(static_cast<float>(max_dw) * 0.125F)),
                f2bf_u16(any_rii_w ? 1.0F : 0.0F)
            ),
            pack2_u16(f2bf_u16(any_dama_w ? 1.0F : 0.0F), 0U)
        );
    }

    // 5. Opponent seat rows 35..37 cols 128..143 (lanes 0..2)
    if (lane < 3) {
        const int z = lane;
        std::uint16_t* r = dst128 + (35 + z) * kTokPrivW;
        const int opp_sh = static_cast<int>(ws.opp_sh[z]);
        const int wait_live = static_cast<int>(ws.opp_wait_live[z]);
        const bool tenpai = ws.cw[z] != 0ULL;
        const bool fur = ws.opp_furiten[z] != 0U;
        const int red_cnt = static_cast<int>(ws.opp_red[z]);
        const int opp_dora = static_cast<int>(ws.opp_dora[z]);
        const int ura_cnt = static_cast<int>(ws.opp_ura[z]);
        r[kTokPubW + 0] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(opp_sh), 7.0F)));
        r[kTokPubW + 1] = f2bf_u16(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)));
        r[kTokPubW + 2] = f2bf_u16(tenpai ? 1.0F : 0.0F);
        r[kTokPubW + 3] = f2bf_u16(fur ? 1.0F : 0.0F);
        r[kTokPubW + 4] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(red_cnt), 3.0F)));
        r[kTokPubW + 5] = f2bf_u16(clamp01(static_cast<float>(opp_dora) * 0.125F));
        r[kTokPubW + 6] = a.privq_factorization_a
            ? static_cast<std::uint16_t>(0U)
            : f2bf_u16(clamp01(static_cast<float>(ura_cnt) * 0.125F));
        r[kTokPubW + 7] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
        r[kTokPubW + 8] =
            f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.opp_deal_in_nf[z]), 14.0F)));
        r[kTokPubW + 9] = f2bf_u16(opp_sh == 1 ? 1.0F : 0.0F);
        r[kTokPubW + 10] =
            f2bf_u16((tenpai && ws.opp_riichi[z] == 0U && ws.opp_concealed[z] != 0U) ? 1.0F : 0.0F);
        r[kTokPubW + 11] = f2bf_u16(clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F));
        r[kTokPubW + 12] =
            !fur ? f2bf_u16(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F))) : 0U;
    }

    // 6. Hero seat row 34 & Match row 38 cols 128..143 (lane 3)
    if (lane == 3) {
        std::uint16_t* r34 = dst128 + 34 * kTokPrivW;
        std::uint16_t* r38 = dst128 + 38 * kTokPrivW;
        int n_ii = 0;
        int n_dama = 0;
        bool any_ft = false;
        int sum_dr = 0;
        int max_dr = 0;
        int min_sh = 14;
        int sum_wl = 0;
        int sum_r5 = 0;
#pragma unroll
        for (int z = 0; z < 3; ++z) {
            const int sh = static_cast<int>(ws.opp_sh[z]);
            const bool tp = ws.cw[z] != 0ULL;
            const int dr = static_cast<int>(ws.opp_dora[z]) + static_cast<int>(ws.opp_red[z]);
            if (sh == 1) {
                ++n_ii;
            }
            if (tp && ws.opp_riichi[z] == 0U && ws.opp_concealed[z] != 0U) {
                ++n_dama;
            }
            if (tp && ws.opp_furiten[z] != 0U) {
                any_ft = true;
            }
            sum_dr += dr;
            if (dr > max_dr) {
                max_dr = dr;
            }
            if (sh < min_sh) {
                min_sh = sh;
            }
            sum_wl += static_cast<int>(ws.opp_wait_live[z]);
            sum_r5 += static_cast<int>(ws.opp_red[z]);
        }
        r34[kTokPubW + 0] =
            f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
        r34[kTokPubW + 4] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
        r34[kTokPubW + 8] = f2bf_u16(ws.hero_nf_deal_in > 0 ? 1.0F : 0.0F);
        r34[kTokPubW + 9] = f2bf_u16(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
        r34[kTokPubW + 10] = f2bf_u16(clamp01(static_cast<float>(sum_dr) * 0.125F));
        r34[kTokPubW + 11] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(max_dr), 6.0F)));
        r34[kTokPubW + 12] = f2bf_u16(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
        r34[kTokPubW + 13] = f2bf_u16(any_ft ? 1.0F : 0.0F);

        r38[kTokPubW + 0] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.wall_red5), 3.0F)));
        r38[kTokPubW + 1] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
        r38[kTokPubW + 2] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        r38[kTokPubW + 8] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(min_sh), 7.0F)));
        r38[kTokPubW + 9] = f2bf_u16(clamp01(static_cast<float>(sum_wl) * (1.0F / 32.0F)));
        r38[kTokPubW + 10] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(sum_r5), 3.0F)));
        r38[kTokPubW + 11] = f2bf_u16(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
        r38[kTokPubW + 12] = f2bf_u16(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
        r38[kTokPubW + 13] = f2bf_u16(any_ft ? 1.0F : 0.0F);
    }
}

}  // namespace hydra3::v72
