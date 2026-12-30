#pragma once

namespace mahcu {

MAHCU_HD MAHCU_STAGE2B_INLINE ClaimLookaheadV72Out compute_v72_claim_lookahead(
    const Tables& tables,
    const ClaimLookaheadV72In& in,
    i8* hand37_scratch,
    const u16* cur_melds,
    u16* melds_scratch,
    const int* live_cnt,
    const i8* omote_dora,
    u8* out_tile_uke34,
    const float* tile_danger34 = nullptr
) noexcept {
    ClaimLookaheadV72Out out{};
    for (int f = 0; f < kTileTypes; ++f) {
        out_tile_uke34[f] = 0U;
    }
    const bool any_claim = in.can_pon || in.can_pon_red || in.can_chi_l || in.can_chi_l_red ||
        in.can_chi_m || in.can_chi_m_red || in.can_chi_r || in.can_chi_r_red;
    if (!any_claim || !tables.valid() || in.target < 0 || in.target >= kTileTypesWithRed ||
        in.actor_mc < 0 || in.actor_mc >= kMaxMelds) {
        return out;
    }

    const int base_sh = stage2b_detail::full_shanten_13(tables, hand37_scratch, in.actor_mc);
    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < in.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }
    const int new_mc = in.actor_mc + 1;
    const int new_tsets = clamp_int(4 - new_mc, 0, 4);
    const int tgt_face = to_tile_type(in.target);
    const int hero = in.actor & 3;
    const int pon_src = (in.last_player >= 0 && in.last_player < kPlayers && in.last_player != hero)
        ? ((in.last_player - hero + kPlayers) & 3)
        : 1;

    int best_chi_sh = 99;
    int best_chi_uke = -1;
    float best_chi_yaku = -1.0F;
    // Register-only 4-bit-per-tile best post-call shanten (0xF = unset) guarding col 125 so
    // worse-shanten Chi never overwrites better-shanten Pon (ZERO local arrays -> STACK: 0).
    u64 best_tile_sh_lo = ~0ULL;
    u64 best_tile_sh_mid = ~0ULL;
    u32 best_tile_sh_hi = 0xFFU;
    auto get_tile_sh = [&](int d) noexcept -> u32 {
        if (d < 16) {
            return static_cast<u32>((best_tile_sh_lo >> static_cast<u32>(d * 4)) & 0xFU);
        }
        if (d < 32) {
            return static_cast<u32>((best_tile_sh_mid >> static_cast<u32>((d - 16) * 4)) & 0xFU);
        }
        return (best_tile_sh_hi >> static_cast<u32>((d - 32) * 4)) & 0xFU;
    };
    auto set_tile_sh = [&](int d, u32 v4) noexcept {
        if (d < 16) {
            const u32 sh = static_cast<u32>(d * 4);
            best_tile_sh_lo = (best_tile_sh_lo & ~(0xFULL << sh)) | (static_cast<u64>(v4) << sh);
        } else if (d < 32) {
            const u32 sh = static_cast<u32>((d - 16) * 4);
            best_tile_sh_mid = (best_tile_sh_mid & ~(0xFULL << sh)) | (static_cast<u64>(v4) << sh);
        } else {
            const u32 sh = static_cast<u32>((d - 32) * 4);
            best_tile_sh_hi = (best_tile_sh_hi & ~(0xFU << sh)) | (v4 << sh);
        }
    };

    for (int slot = 0; slot < 4; ++slot) {
        int act = -1;
        if (slot == 0) {
            act = in.can_pon ? kActionPon : (in.can_pon_red ? kActionPonRed : -1);
        } else if (slot == 1) {
            act = in.can_chi_l ? kActionChiL : (in.can_chi_l_red ? kActionChiLRed : -1);
        } else if (slot == 2) {
            act = in.can_chi_m ? kActionChiM : (in.can_chi_m_red ? kActionChiMRed : -1);
        } else {
            act = in.can_chi_r ? kActionChiR : (in.can_chi_r_red ? kActionChiRRed : -1);
        }
        if (act < 0) {
            continue;
        }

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
                rm1 = hand_has_red_of(hand37_scratch, f1) ? to_red(f1) : f1;
                rm2 = hand_has_red_of(hand37_scratch, f2) ? to_red(f2) : f2;
            } else {
                rm1 = f1;
                rm2 = f2;
            }
            cnt1 = 1;
            cnt2 = 1;
        }
        if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm1]) < cnt1) {
            continue;
        }
        if (cnt2 > 0 &&
            (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm2]) < cnt2)) {
            continue;
        }

        hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
        if (cnt2 > 0) {
            hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
        }
        melds_scratch[in.actor_mc] =
            meld_make(act, in.target, (slot == 0) ? pon_src : (kPlayers - 1));

        u64 forbid = 1ULL << static_cast<u32>(tgt_face);
        if (slot > 0) {
            const int prohib = meld_prohibitive_tile_type_after_chi(act, in.target);
            if (prohib >= 0 && prohib < kTileTypes) {
                forbid |= 1ULL << static_cast<u32>(prohib);
            }
        }

        // Compute base post-call group codes & 3-group complement merges (ZERO local arrays!).
        int bc0 = 0;
        int bc1 = 0;
        int bc2 = 0;
        int bc3 = static_cast<int>(kSuitCodeCount);
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37_scratch, f), 0, 4);
            if (f < 9) {
                bc0 += c * pow5(f);
            } else if (f < 18) {
                bc1 += c * pow5(f - 9);
            } else if (f < 27) {
                bc2 += c * pow5(f - 18);
            } else {
                bc3 += c * pow5(f - 27 + 2);
            }
        }
        const stage2b_detail::Stage2BShDp32 bd0 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc0));
        const stage2b_detail::Stage2BShDp32 bd1 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc1));
        const stage2b_detail::Stage2BShDp32 bd2 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc2));
        const stage2b_detail::Stage2BShDp32 bd3 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc3));
        const stage2b_detail::Stage2BShDp32 bd01 = stage2b_detail::merge_dp32(bd0, bd1);
        const stage2b_detail::Stage2BShDp32 bd23 = stage2b_detail::merge_dp32(bd2, bd3);
        const stage2b_detail::Stage2BShDp32 bm_no0 = stage2b_detail::merge_dp32(bd1, bd23);
        const stage2b_detail::Stage2BShDp32 bm_no1 = stage2b_detail::merge_dp32(bd0, bd23);
        const stage2b_detail::Stage2BShDp32 bm_no2 = stage2b_detail::merge_dp32(bd01, bd3);
        const stage2b_detail::Stage2BShDp32 bm_no3 = stage2b_detail::merge_dp32(bd01, bd2);

        // Pass 1: exact minimum regular post-call shanten across all kuikae-legal discards,
        // plus minimum kuikae-legal exit risk R_a when tile_danger34 is provided.
        int min_post_sh = 99;
        u64 min_sh_mask = 0ULL;
        bool has_legal_exit = false;
        float min_exit_risk = 1.0F;
        for (int d = 0; d < kTileTypes; ++d) {
            if (((forbid >> static_cast<u32>(d)) & 1ULL) != 0ULL) {
                continue;
            }
            if (stage2b_detail::h37_face_cnt(hand37_scratch, d) <= 0) {
                continue;
            }
            if (tile_danger34 != nullptr) {
                const float rd = v72_clamp_f32(tile_danger34[d], 0.0F, 1.0F);
                if (!has_legal_exit || rd < min_exit_risk) {
                    min_exit_risk = rd;
                    has_legal_exit = true;
                }
            }
            int sh_d = 99;
            if (d < 9) {
                const auto dg = stage2b_detail::unpack_dp32(shanten_word(tables, bc0 - pow5(d)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no0, new_tsets) - 1;
            } else if (d < 18) {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc1 - pow5(d - 9)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no1, new_tsets) - 1;
            } else if (d < 27) {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc2 - pow5(d - 18)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no2, new_tsets) - 1;
            } else {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc3 - pow5(d - 27 + 2)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no3, new_tsets) - 1;
            }
            if (sh_d < min_post_sh) {
                min_post_sh = sh_d;
                min_sh_mask = 1ULL << static_cast<u32>(d);
            } else if (sh_d == min_post_sh) {
                min_sh_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Pass 2: exact live ukeire ONLY for discards achieving min_post_sh.
        int best_d = -1;
        int best_uke = -1;
        u64 best_uke_mask = 0ULL;
        const u32 slot_sh_u4 = static_cast<u32>(clamp_int(min_post_sh + 1, 0, 14));
        u64 d_rem = min_sh_mask;
        while (d_rem != 0ULL) {
            const int d = stage2b_detail::ctz64(d_rem);
            d_rem &= (d_rem - 1ULL);
            const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
            if (hand37_scratch[d_rm] <= 0) {
                continue;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);

            int d_uke = 0;
            if (min_post_sh <= 0) {
                const u64 d_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                while (wrem != 0ULL) {
                    const int w = stage2b_detail::ctz64(wrem);
                    wrem &= (wrem - 1ULL);
                    d_uke += live_cnt[w];
                }
            } else {
                const int dc0 = (d < 9) ? (bc0 - pow5(d)) : bc0;
                const int dc1 = (d >= 9 && d < 18) ? (bc1 - pow5(d - 9)) : bc1;
                const int dc2 = (d >= 18 && d < 27) ? (bc2 - pow5(d - 18)) : bc2;
                const int dc3 = (d >= 27) ? (bc3 - pow5(d - 27 + 2)) : bc3;
                const auto dd0 =
                    (d < 9) ? stage2b_detail::unpack_dp32(shanten_word(tables, dc0)) : bd0;
                const auto dd1 = (d >= 9 && d < 18)
                    ? stage2b_detail::unpack_dp32(shanten_word(tables, dc1))
                    : bd1;
                const auto dd2 = (d >= 18 && d < 27)
                    ? stage2b_detail::unpack_dp32(shanten_word(tables, dc2))
                    : bd2;
                const auto dd3 =
                    (d >= 27) ? stage2b_detail::unpack_dp32(shanten_word(tables, dc3)) : bd3;
                const auto dd01 = (d < 18) ? stage2b_detail::merge_dp32(dd0, dd1) : bd01;
                const auto dd23 = (d >= 18) ? stage2b_detail::merge_dp32(dd2, dd3) : bd23;
                const auto dm_no0 = stage2b_detail::merge_dp32(dd1, dd23);
                const auto dm_no1 = stage2b_detail::merge_dp32(dd0, dd23);
                const auto dm_no2 = stage2b_detail::merge_dp32(dd01, dd3);
                const auto dm_no3 = stage2b_detail::merge_dp32(dd01, dd2);
                for (int u = 0; u < kTileTypes; ++u) {
                    const int lu = live_cnt[u];
                    if (lu <= 0 || stage2b_detail::h37_face_cnt(hand37_scratch, u) >= 4) {
                        continue;
                    }
                    int new_sh = 99;
                    if (u < 9) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc0 + pow5(u)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no0, new_tsets) - 1;
                    } else if (u < 18) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc1 + pow5(u - 9)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no1, new_tsets) - 1;
                    } else if (u < 27) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc2 + pow5(u - 18)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no2, new_tsets) - 1;
                    } else {
                        const auto ug = stage2b_detail::unpack_dp32(
                            shanten_word(tables, dc3 + pow5(u - 27 + 2))
                        );
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no3, new_tsets) - 1;
                    }
                    if (new_sh < min_post_sh) {
                        d_uke += lu;
                    }
                }
            }

            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
            const u8 uke_u8 = static_cast<u8>(clamp_int(d_uke, 0, 255));
            const u32 prev_sh = get_tile_sh(d);
            if (slot_sh_u4 < prev_sh || (slot_sh_u4 == prev_sh && uke_u8 > out_tile_uke34[d])) {
                set_tile_sh(d, slot_sh_u4);
                out_tile_uke34[d] = uke_u8;
            }
            if (best_d < 0 || d_uke > best_uke) {
                best_d = d;
                best_uke = d_uke;
                best_uke_mask = 1ULL << static_cast<u32>(d);
            } else if (d_uke == best_uke) {
                best_uke_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Pass 3: exact or structural open-yaku readiness with S_3-invariant equal-key mask.
        if (best_d >= 0) {
            float yaku_ready = -1.0F;
            u64 slot_best_mask = 0ULL;
            u64 tie_rem = best_uke_mask;
            while (tie_rem != 0ULL) {
                const int cand_d = stage2b_detail::ctz64(tie_rem);
                tie_rem &= (tie_rem - 1ULL);
                const int d_rm =
                    (is_five_type(cand_d) && hand37_scratch[cand_d] <= 0) ? to_red(cand_d) : cand_d;
                if (hand37_scratch[d_rm] <= 0) {
                    continue;
                }
                hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);
                float d_yaku = 0.0F;
                if (min_post_sh <= 0) {
                    const u64 cand_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        tables,
                        hand37_scratch,
                        melds_scratch,
                        new_mc,
                        false,
                        cand_wm,
                        live_cnt,
                        in.round_wind,
                        in.seat_wind,
                        omote_dora,
                        in.use_red_fives,
                        in.single_double_yakuman,
                        nullptr
                    );
                    d_yaku = dw.dama_yaku_live_frac;
                } else {
                    d_yaku = stage2b_detail::open_yaku_readiness_non_tenpai(
                        hand37_scratch,
                        melds_scratch,
                        new_mc,
                        in.round_wind,
                        in.seat_wind
                    );
                }
                hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
                accumulate_best_f32_mask(d_yaku, cand_d, yaku_ready, slot_best_mask);
            }
            if (yaku_ready < 0.0F) {
                yaku_ready = 0.0F;
            }
            if (slot_best_mask == 0ULL) {
                slot_best_mask = 1ULL << static_cast<u32>(best_d);
            }
            best_d = stage2b_detail::ctz64(slot_best_mask);

            float opt_safety = 0.0F;
            if (tile_danger34 != nullptr) {
                u64 srem = slot_best_mask & ((1ULL << 34U) - 1ULL);
                while (srem != 0ULL) {
                    const int sd = stage2b_detail::ctz64(srem);
                    srem &= (srem - 1ULL);
                    const float saf = v72_clamp_f32(
                        stage2b_detail::fsub_rn(1.0F, v72_clamp_f32(tile_danger34[sd], 0.0F, 1.0F)),
                        0.0F,
                        1.0F
                    );
                    if (saf > opt_safety) {
                        opt_safety = saf;
                    }
                }
            }
            const float slot_exit_risk =
                (tile_danger34 != nullptr && has_legal_exit) ? min_exit_risk : 0.0F;

            ClaimSlotV72Out so{};
            so.shanten_gain = v72_clamp_f32(
                stage2b_detail::fmul_rn(static_cast<float>(base_sh - min_post_sh), 0.5F),
                -1.0F,
                1.5F
            );
            so.best_ukeire_norm = v72_clamp_f32(
                stage2b_detail::fmul_rn(static_cast<float>(best_uke), 1.0F / 32.0F),
                0.0F,
                2.0F
            );
            so.yaku_ready = yaku_ready;

            if (slot == 0) {
                out.slot0 = so;
                out.best_pon_d = best_d;
                out.best_pon_mask = slot_best_mask;
                out.slot_best_mask[0] = slot_best_mask;
                out.slot_opt_safety[0] = opt_safety;
                out.slot_min_exit_risk[0] = slot_exit_risk;
            } else {
                if (slot == 1) {
                    out.slot1 = so;
                    out.slot_best_mask[1] = slot_best_mask;
                    out.slot_opt_safety[1] = opt_safety;
                    out.slot_min_exit_risk[1] = slot_exit_risk;
                } else if (slot == 2) {
                    out.slot2 = so;
                    out.slot_best_mask[2] = slot_best_mask;
                    out.slot_opt_safety[2] = opt_safety;
                    out.slot_min_exit_risk[2] = slot_exit_risk;
                } else {
                    out.slot3 = so;
                    out.slot_best_mask[3] = slot_best_mask;
                    out.slot_opt_safety[3] = opt_safety;
                    out.slot_min_exit_risk[3] = slot_exit_risk;
                }
                const S3Cmp chi_cmp = compare_claim_slot_v72(
                    ClaimSlotKeyV72{min_post_sh, best_uke, yaku_ready},
                    ClaimSlotKeyV72{best_chi_sh, best_chi_uke, best_chi_yaku}
                );
                if (chi_cmp == S3Cmp::kBetter) {
                    best_chi_sh = min_post_sh;
                    best_chi_uke = best_uke;
                    best_chi_yaku = yaku_ready;
                    out.best_chi_mask = slot_best_mask;
                    out.best_chi_d = best_d;
                } else if (chi_cmp == S3Cmp::kTie) {
                    out.best_chi_mask |= slot_best_mask;
                    out.best_chi_d = stage2b_detail::ctz64(out.best_chi_mask);
                }
            }
        }

        // Restore hand37_scratch and melds_scratch in place for the next slot.
        hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] + cnt1);
        if (cnt2 > 0) {
            hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] + cnt2);
        }
        melds_scratch[in.actor_mc] = kEmptyMeld;
    }

    return out;
}

}  // namespace mahcu
