// Warp-cooperative v7.2 13-tile claim-lookahead device helper.
#pragma once

#include "common_detail.cuh"
#include "stage2b_detail.cuh"

namespace mahcu::cuda_detail {

// Warp-cooperative exact equivalent of compute_v72_claim_lookahead (bit-exact with CPU, STACK: 0).
// Parallelizes Pass 1 (34 discards), Pass 2 (1-wave compacted post-call tenpai waits or 34 ukeire
// draws with 75%-SMEM-cached s_plus), Pass 3 (1-wave compacted yaku_ready tie-breaks with exact
// lowest-d tie-break), and output stores.
__device__ __forceinline__ void compute_v72_claim_lookahead_warp(
    const PacketV72Config& cfg,
    Stage2BWarpScratch& ws,
    u16* dst72,
    int round_wind,
    int lane
) noexcept {
    auto& cl = ws.u.claim;
    const int actor_mc = ws.actor_mc;

    for (int f = lane; f < kTileTypes; f += 32) {
        cl.claim_tile_uke[f] = 0U;
        cl.best_tile_sh[f] = 0xFFU;
    }
    if (lane < kMaxMelds) {
        cl.claim_melds[lane] = (lane < actor_mc) ? ws.melds[lane] : kEmptyMeld;
    }
    if (lane < 4) {
        cl.slot_sh_gain[lane] = 0.0F;
        cl.slot_uke_norm[lane] = 0.0F;
        cl.slot_yaku_ready[lane] = 0.0F;
    }
    if (lane == 0) {
        cl.base_sh = stage2b_detail::full_shanten_13(cfg.tables, ws.base_h37, actor_mc);
        cl.best_pon_mask = 0ULL;
        cl.best_chi_mask = 0ULL;
        cl.best_chi_sh = 99;
        cl.best_chi_uke = -1;
        cl.best_chi_yaku = -1.0F;
    }
    __syncwarp();

    for (int slot = 0; slot < 4; ++slot) {
        const u32 fl = ws.flags;
        int act = -1;
        if (slot == 0) {
            act = ((fl & kS2bFlagCanPon) != 0U)
                ? kActionPon
                : (((fl & kS2bFlagCanPonRed) != 0U) ? kActionPonRed : -1);
        } else if (slot == 1) {
            act = ((fl & kS2bFlagCanChiL) != 0U)
                ? kActionChiL
                : (((fl & kS2bFlagCanChiLRed) != 0U) ? kActionChiLRed : -1);
        } else if (slot == 2) {
            act = ((fl & kS2bFlagCanChiM) != 0U)
                ? kActionChiM
                : (((fl & kS2bFlagCanChiMRed) != 0U) ? kActionChiMRed : -1);
        } else {
            act = ((fl & kS2bFlagCanChiR) != 0U)
                ? kActionChiR
                : (((fl & kS2bFlagCanChiRRed) != 0U) ? kActionChiRRed : -1);
        }
        if (act < 0) {
            continue;
        }

        const int claim_target = ws.claim_target;
        const int tgt_face = to_tile_type(claim_target);
        int rm1 = -1;
        int cnt1 = 0;
        int rm2 = -1;
        int cnt2 = 0;
        if (slot == 0) {
            if (act == kActionPon) {
                rm1 = tgt_face;
                cnt1 = 2;
            } else {
                if (!is_five_type(tgt_face)) {
                    continue;
                }
                rm1 = tgt_face;
                cnt1 = 1;
                rm2 = to_red(tgt_face);
                cnt2 = 1;
            }
        } else {
            if (tgt_face < 0 || tgt_face >= 27) {
                continue;
            }
            const int cidx = slot - 1;
            const int rank = tgt_face % 9;
            const int lo_rank = rank - cidx;
            if (lo_rank < 0 || lo_rank > 6) {
                continue;
            }
            const int base_f = tgt_face - cidx;
            const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
            const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
            if (is_red_chi_action(act)) {
                rm1 = hand_has_red_of(ws.base_h37, f1) ? to_red(f1) : f1;
                rm2 = hand_has_red_of(ws.base_h37, f2) ? to_red(f2) : f2;
            } else {
                rm1 = f1;
                rm2 = f2;
            }
            cnt1 = 1;
            cnt2 = 1;
        }
        if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(ws.base_h37[rm1]) < cnt1) {
            continue;
        }
        if (cnt2 > 0 &&
            (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(ws.base_h37[rm2]) < cnt2)) {
            continue;
        }

        for (int t = lane; t < kTileTypesWithRed; t += 32) {
            i8 v = ws.base_h37[t];
            if (t == rm1) {
                v = static_cast<i8>(v - cnt1);
            }
            if (cnt2 > 0 && t == rm2) {
                v = static_cast<i8>(v - cnt2);
            }
            cl.slot_h37[t] = v;
        }
        if (lane == 0) {
            const int hero = ws.actor & 3;
            const int lp = ws.last_player;
            const int pon_src =
                (lp >= 0 && lp < kPlayers && lp != hero) ? ((lp - hero + kPlayers) & 3) : 1;
            cl.claim_melds[actor_mc] =
                meld_make(act, claim_target, (slot == 0) ? pon_src : (kPlayers - 1));
        }
        __syncwarp();

        u64 forbid = 1ULL << static_cast<u32>(tgt_face);
        if (slot > 0) {
            const int prohib = meld_prohibitive_tile_type_after_chi(act, claim_target);
            if (prohib >= 0 && prohib < kTileTypes) {
                forbid |= 1ULL << static_cast<u32>(prohib);
            }
        }
        const int new_mc = actor_mc + 1;
        const int new_tsets = stage2b_clamp_i32(4 - new_mc, 0, 4);

        // Compute base post-call group codes & 3-group complement merges across lanes 0..3.
        if (lane < 4) {
            int code = (lane == 3) ? static_cast<int>(kSuitCodeCount) : 0;
            const int base_f = lane * 9;
            const int span = (lane == 3) ? 7 : 9;
            for (int r = 0; r < span; ++r) {
                const int raw_c = stage2b_detail::h37_face_cnt(cl.slot_h37, base_f + r);
                const int c = stage2b_clamp_i32(raw_c, 0, 4);
                code += c * pow5(lane == 3 ? (r + 2) : r);
            }
            cl.bc[lane] = code;
            cl.bd[lane] = stage2b_detail::unpack_dp32(shanten_word(cfg.tables, code));
        }
        __syncwarp();
        if (lane == 0) {
            cl.bd01 = stage2b_detail::merge_dp32(cl.bd[0], cl.bd[1]);
        } else if (lane == 1) {
            cl.bd23 = stage2b_detail::merge_dp32(cl.bd[2], cl.bd[3]);
        }
        __syncwarp();
        if (lane < 4) {
            if (lane == 0) {
                cl.bm_no[0] = stage2b_detail::merge_dp32(cl.bd[1], cl.bd23);
            } else if (lane == 1) {
                cl.bm_no[1] = stage2b_detail::merge_dp32(cl.bd[0], cl.bd23);
            } else if (lane == 2) {
                cl.bm_no[2] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[3]);
            } else {
                cl.bm_no[3] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[2]);
            }
        }
        __syncwarp();

        // Pass 1: 32-lane parallel exact minimum regular post-call shanten across legal discards.
        int sh_d0 = 99;
        int sh_d1 = 99;
        for (int pass = 0; pass < 2; ++pass) {
            const int d = pass * 32 + lane;
            int sh_d = 99;
            if (d < kTileTypes && (((forbid >> static_cast<u32>(d)) & 1ULL) == 0ULL) &&
                stage2b_detail::h37_face_cnt(cl.slot_h37, d) > 0) {
                const int gd = (d >= 27) ? 3 : (d / 9);
                const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(cfg.tables, cl.bc[gd] - pow5(sub_r)));
                sh_d = stage2b_detail::combine_dp32(dg, cl.bm_no[gd], new_tsets) - 1;
            }
            if (pass == 0) {
                sh_d0 = sh_d;
            } else {
                sh_d1 = sh_d;
            }
        }
        int min_post_sh = (sh_d0 < sh_d1) ? sh_d0 : sh_d1;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const int ov = __shfl_xor_sync(kV72FullWarpMask, min_post_sh, off);
            if (ov < min_post_sh) {
                min_post_sh = ov;
            }
        }
        u64 min_sh_mask = 0ULL;
        if (min_post_sh < 99) {
            const u32 m_lo = __ballot_sync(kV72FullWarpMask, sh_d0 == min_post_sh);
            const u32 m_hi = __ballot_sync(
                                 kV72FullWarpMask,
                                 (lane + 32 < kTileTypes) && (sh_d1 == min_post_sh)
                             ) &
                3U;
            min_sh_mask = static_cast<u64>(m_lo) | (static_cast<u64>(m_hi) << 32U);
        }

        // Pass 2: 32-lane parallel exact live ukeire ONLY for discards achieving min_post_sh.
        int best_d = -1;
        int best_uke = -1;
        u64 best_uke_mask = 0ULL;
        const u8 slot_sh_u8 = static_cast<u8>(stage2b_clamp_i32(min_post_sh + 1, 0, 14));

        if (min_sh_mask != 0ULL) {
            if (min_post_sh <= 0) {
                const int n_min = __popcll(static_cast<unsigned long long>(min_sh_mask));
                int lane_best_u = -1;
                u64 lane_best_m = 0ULL;
                i8* const lh = cl.lane_h37[lane];
                for (int k = lane; k < n_min; k += 32) {
                    const int d = stage2b_select_bit64(min_sh_mask, k);
                    const int d_rm = (is_five_type(d) && cl.slot_h37[d] <= 0) ? to_red(d) : d;
                    if (cl.slot_h37[d_rm] <= 0) {
                        continue;
                    }
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        lh[t] = cl.slot_h37[t];
                    }
                    lh[d_rm] = static_cast<i8>(lh[d_rm] - 1);
                    const u64 d_wm = stage2b_detail::open_wait_mask_13(cfg.tables, lh);
                    u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                    int d_uke = 0;
                    while (wrem != 0ULL) {
                        const int w = __ffsll(static_cast<long long>(wrem)) - 1;
                        wrem &= (wrem - 1ULL);
                        d_uke += ws.live_or_unseen[w];
                    }
                    const u8 uke_u8 = static_cast<u8>(stage2b_clamp_i32(d_uke, 0, 255));
                    const u8 prev_sh = cl.best_tile_sh[d];
                    if (slot_sh_u8 < prev_sh ||
                        (slot_sh_u8 == prev_sh && uke_u8 > cl.claim_tile_uke[d])) {
                        cl.best_tile_sh[d] = slot_sh_u8;
                        cl.claim_tile_uke[d] = uke_u8;
                    }
                    if (d_uke > lane_best_u) {
                        lane_best_u = d_uke;
                        lane_best_m = 1ULL << static_cast<u32>(d);
                    } else if (d_uke == lane_best_u) {
                        lane_best_m |= 1ULL << static_cast<u32>(d);
                    }
                }
                int max_u = lane_best_u;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const int ov = __shfl_xor_sync(kV72FullWarpMask, max_u, off);
                    if (ov > max_u) {
                        max_u = ov;
                    }
                }
                if (max_u >= 0) {
                    best_uke = max_u;
                    u64 bm = (lane_best_u == best_uke) ? lane_best_m : 0ULL;
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        bm |= __shfl_xor_sync(kV72FullWarpMask, bm, off);
                    }
                    best_uke_mask = bm;
                    best_d = __ffsll(static_cast<long long>(best_uke_mask)) - 1;
                }
                __syncwarp();
            } else {
                // Precompute s_plus[0..33] once per slot (eliminates 75% of tables.shanten reads).
                for (int u = lane; u < kTileTypes; u += 32) {
                    if (ws.live_or_unseen[u] > 0 &&
                        stage2b_detail::h37_face_cnt(cl.slot_h37, u) < 4) {
                        const int gu = (u >= 27) ? 3 : (u / 9);
                        const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                        cl.s_plus[u] = shanten_word(cfg.tables, cl.bc[gu] + pow5(ur));
                    } else {
                        cl.s_plus[u] = 0U;
                    }
                }
                __syncwarp();

                u64 d_rem = min_sh_mask;
                while (d_rem != 0ULL) {
                    const int d = __ffsll(static_cast<long long>(d_rem)) - 1;
                    d_rem &= (d_rem - 1ULL);
                    const int d_rm = (is_five_type(d) && cl.slot_h37[d] <= 0) ? to_red(d) : d;
                    if (cl.slot_h37[d_rm] <= 0) {
                        continue;
                    }
                    const int gd = (d >= 27) ? 3 : (d / 9);
                    const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                    if (lane < 4) {
                        const int c_val = (lane == gd) ? (cl.bc[lane] - pow5(sub_r)) : cl.bc[lane];
                        cl.dc[lane] = c_val;
                        cl.dd[lane] = (lane == gd)
                            ? stage2b_detail::unpack_dp32(shanten_word(cfg.tables, c_val))
                            : cl.bd[lane];
                    }
                    __syncwarp();
                    if (lane == 0) {
                        cl.dd01 =
                            (gd < 2) ? stage2b_detail::merge_dp32(cl.dd[0], cl.dd[1]) : cl.bd01;
                    } else if (lane == 1) {
                        cl.dd23 =
                            (gd >= 2) ? stage2b_detail::merge_dp32(cl.dd[2], cl.dd[3]) : cl.bd23;
                    }
                    __syncwarp();
                    if (lane < 4) {
                        if (lane == 0) {
                            cl.dm_no[0] = stage2b_detail::merge_dp32(cl.dd[1], cl.dd23);
                        } else if (lane == 1) {
                            cl.dm_no[1] = stage2b_detail::merge_dp32(cl.dd[0], cl.dd23);
                        } else if (lane == 2) {
                            cl.dm_no[2] = stage2b_detail::merge_dp32(cl.dd01, cl.dd[3]);
                        } else {
                            cl.dm_no[3] = stage2b_detail::merge_dp32(cl.dd01, cl.dd[2]);
                        }
                    }
                    __syncwarp();

                    int d_uke = 0;
                    for (int u = lane; u < kTileTypes; u += 32) {
                        const int lu = ws.live_or_unseen[u];
                        const int cnt_after =
                            stage2b_detail::h37_face_cnt(cl.slot_h37, u) - (u == d ? 1 : 0);
                        if (lu <= 0 || cnt_after >= 4) {
                            continue;
                        }
                        const int gu = (u >= 27) ? 3 : (u / 9);
                        stage2b_detail::Stage2BShDp32 ug{};
                        if (u == d) {
                            ug = cl.bd[gd];
                        } else if (gu != gd) {
                            ug = stage2b_detail::unpack_dp32(cl.s_plus[u]);
                        } else {
                            const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                            ug = stage2b_detail::unpack_dp32(
                                shanten_word(cfg.tables, cl.dc[gu] + pow5(ur))
                            );
                        }
                        const int new_sh =
                            stage2b_detail::combine_dp32(ug, cl.dm_no[gu], new_tsets) - 1;
                        if (new_sh < min_post_sh) {
                            d_uke += lu;
                        }
                    }
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        d_uke += __shfl_xor_sync(kV72FullWarpMask, d_uke, off);
                    }
                    if (lane == 0) {
                        const u8 uke_u8 = static_cast<u8>(stage2b_clamp_i32(d_uke, 0, 255));
                        const u8 prev_sh = cl.best_tile_sh[d];
                        if (slot_sh_u8 < prev_sh ||
                            (slot_sh_u8 == prev_sh && uke_u8 > cl.claim_tile_uke[d])) {
                            cl.best_tile_sh[d] = slot_sh_u8;
                            cl.claim_tile_uke[d] = uke_u8;
                        }
                    }
                    if (best_d < 0 || d_uke > best_uke) {
                        best_d = d;
                        best_uke = d_uke;
                        best_uke_mask = 1ULL << static_cast<u32>(d);
                    } else if (d_uke == best_uke) {
                        best_uke_mask |= 1ULL << static_cast<u32>(d);
                    }
                    // Warp barrier before next iteration overwrites cl.dc/cl.dd/cl.dm_no.
                    __syncwarp();
                }
            }
        }

        // Pass 3: 1-wave compacted parallel exact/structural open-yaku readiness (S_3-exact mask).
        if (best_d >= 0) {
            const int n_tie = __popcll(static_cast<unsigned long long>(best_uke_mask));
            float lane_y = -1.0F;
            u64 lane_mask = 0ULL;
            i8* const lh = cl.lane_h37[lane];
            for (int k = lane; k < n_tie; k += 32) {
                const int cand_d = stage2b_select_bit64(best_uke_mask, k);
                const int d_rm =
                    (is_five_type(cand_d) && cl.slot_h37[cand_d] <= 0) ? to_red(cand_d) : cand_d;
                if (cl.slot_h37[d_rm] <= 0) {
                    continue;
                }
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    lh[t] = cl.slot_h37[t];
                }
                lh[d_rm] = static_cast<i8>(lh[d_rm] - 1);
                float d_yaku = 0.0F;
                if (min_post_sh <= 0) {
                    const u64 cand_wm = stage2b_detail::open_wait_mask_13(cfg.tables, lh);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        cfg.tables,
                        lh,
                        cl.claim_melds,
                        new_mc,
                        false,
                        cand_wm,
                        ws.live_or_unseen,
                        round_wind,
                        ws.actor_sw,
                        ws.omote_dora,
                        cfg.rules.use_red_fives,
                        cfg.rules.enable_single_double_yakuman,
                        nullptr
                    );
                    d_yaku = dw.dama_yaku_live_frac;
                } else {
                    d_yaku = stage2b_detail::open_yaku_readiness_non_tenpai(
                        lh,
                        cl.claim_melds,
                        new_mc,
                        round_wind,
                        ws.actor_sw
                    );
                }
                accumulate_best_f32_mask(d_yaku, cand_d, lane_y, lane_mask);
            }
            float best_y = lane_y;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float oy = __shfl_xor_sync(kV72FullWarpMask, best_y, off);
                if (oy > best_y) {
                    best_y = oy;
                }
            }
            const u64 my_win = (lane_mask != 0ULL && lane_y == best_y) ? lane_mask : 0ULL;
            u32 win_lo = static_cast<u32>(my_win);
            u32 win_hi = static_cast<u32>(my_win >> 32U);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                win_lo |= __shfl_xor_sync(kV72FullWarpMask, win_lo, off);
                win_hi |= __shfl_xor_sync(kV72FullWarpMask, win_hi, off);
            }
            if (lane == 0) {
                const float yaku_ready = (best_y < 0.0F) ? 0.0F : best_y;
                u64 slot_best_mask = static_cast<u64>(win_lo) | (static_cast<u64>(win_hi) << 32U);
                if (slot_best_mask == 0ULL) {
                    slot_best_mask = 1ULL << static_cast<u32>(best_d);
                }
                cl.slot_sh_gain[slot] = v72_clamp_f32(
                    stage2b_detail::fmul_rn(static_cast<float>(cl.base_sh - min_post_sh), 0.5F),
                    -1.0F,
                    1.5F
                );
                cl.slot_uke_norm[slot] = v72_clamp_f32(
                    stage2b_detail::fmul_rn(static_cast<float>(best_uke), 1.0F / 32.0F),
                    0.0F,
                    2.0F
                );
                cl.slot_yaku_ready[slot] = yaku_ready;
                if (slot == 0) {
                    cl.best_pon_mask = slot_best_mask;
                } else {
                    const S3Cmp chi_cmp = compare_claim_slot_v72(
                        ClaimSlotKeyV72{min_post_sh, best_uke, yaku_ready},
                        ClaimSlotKeyV72{cl.best_chi_sh, cl.best_chi_uke, cl.best_chi_yaku}
                    );
                    if (chi_cmp == S3Cmp::kBetter) {
                        cl.best_chi_sh = min_post_sh;
                        cl.best_chi_uke = best_uke;
                        cl.best_chi_yaku = yaku_ready;
                        cl.best_chi_mask = slot_best_mask;
                    } else if (chi_cmp == S3Cmp::kTie) {
                        cl.best_chi_mask |= slot_best_mask;
                    }
                }
            }
        }
        // Warp barrier before next slot overwrites cl.slot_h37, cl.claim_melds, cl.bc/bd/bm_no.
        __syncwarp();
    }

    if (lane == 0) {
        u16* const r34 = dst72 + 34 * kTokenWidthV72;
        r34[116] = f2bf(cl.slot_sh_gain[0]);
        r34[117] = f2bf(cl.slot_uke_norm[0]);
        r34[118] = f2bf(cl.slot_yaku_ready[0]);
        r34[119] = f2bf(cl.slot_sh_gain[1]);
        r34[120] = f2bf(cl.slot_uke_norm[1]);
        r34[121] = f2bf(cl.slot_yaku_ready[1]);
        r34[122] = f2bf(cl.slot_sh_gain[2]);
        r34[123] = f2bf(cl.slot_uke_norm[2]);
        r34[124] = f2bf(cl.slot_yaku_ready[2]);
        r34[125] = f2bf(cl.slot_sh_gain[3]);
        r34[126] = f2bf(cl.slot_uke_norm[3]);
        r34[127] = f2bf(cl.slot_yaku_ready[3]);
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        if ((cl.best_pon_mask & fbit) != 0ULL) {
            dst72[f * kTokenWidthV72 + 123] = f2bf(1.0F);
        }
        if ((cl.best_chi_mask & fbit) != 0ULL) {
            dst72[f * kTokenWidthV72 + 124] = f2bf(1.0F);
        }
        if (cl.claim_tile_uke[f] > 0U) {
            dst72[f * kTokenWidthV72 + 125] = f2bf(v72_clamp_f32(
                __fmul_rn(static_cast<float>(cl.claim_tile_uke[f]), 1.0F / 32.0F),
                0.0F,
                2.0F
            ));
        }
    }
}

}  // namespace mahcu::cuda_detail
