// Shared v7.1 action-descriptor packing helpers.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "../game_view.hpp"
#include "core_types_detail.cuh"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {

__device__ __forceinline__ u32 pack_i8x4(int a, int b, int c, int d) {
    return static_cast<u32>(static_cast<u8>(static_cast<i8>(a))) |
        (static_cast<u32>(static_cast<u8>(static_cast<i8>(b))) << 8U) |
        (static_cast<u32>(static_cast<u8>(static_cast<i8>(c))) << 16U) |
        (static_cast<u32>(static_cast<u8>(static_cast<i8>(d))) << 24U);
}

// Encodes one legal v7.1 action (0..124, excluding 72) into a 16-byte uint4 using
// exact codebase descriptor column layout: [2]=source(4), [3]=face, [4]=red, [5]=from_draw, [6]=1.
__device__ __forceinline__ uint4 encode_v71_desc_u4(const KeptV71& k, int act, u64& touched_mask) {
    using namespace token_wire_detail;
    if (is_fused_riichi_action(act)) {
        const int t37 = (act == kActionRiichiTsumogiri) ? static_cast<int>(k.last_draw)
                                                        : (act - kActionRiichiDiscardFirst);
        const int f = tile_face(t37);
        const int red = is_red_tile_id(t37) ? 1 : 0;
        const int fd = (act == kActionRiichiTsumogiri) ? 1 : 0;
        if (f >= 0 && f < kTileTypes) {
            touched_mask |= 1ULL << static_cast<u32>(f);
        }
        return make_uint4(
            pack_i8x4(act, kKindRiichiDiscard, kAbsentSeat, f),
            pack_i8x4(red, fd, 1, f),
            pack_i8x4(-1, -1, -1, red),
            pack_i8x4(0, 0, 0, 0)
        );
    }
    const int actor = static_cast<int>(k.cur);
    const int tgt = static_cast<int>(k.target);
    const int lp = static_cast<int>(k.last_player);
    const int ld = static_cast<int>(k.last_draw);
    const bool kan_decl = (k.flags & kKfKanDecl) != 0U;
    const bool r_phase = ((k.flags0 >> static_cast<u32>(4 + actor)) & 1U) != 0U;
    const int tgt_f = tile_face(tgt);
    const bool tgt_red = is_red_tile_id(tgt);
    const bool h_disc = act < kTileTypesWithRed;
    const bool ts_disc = act == kActionTsumogiri;
    const bool s_kan = act >= kTileTypesWithRed && act < kActionTsumogiri;
    const int kf = act - kTileTypesWithRed;
    const bool tsumo = act == kActionTsumo;
    const bool ron = act == kActionRon;
    const bool pon = act == kActionPon || act == kActionPonRed;
    const bool okan = act == kActionOpenKan;
    const bool chi = act >= kActionChiL && act <= kActionChiRRed;
    const bool claim = pon || okan || chi || ron;
    const bool has_pon = (kf >= 0 && kf < kTileTypes) &&
        (((kf < 32 ? (k.pon_lo >> static_cast<u32>(kf)) : (k.pon_hi >> static_cast<u32>(kf - 32))) &
          1U) != 0U);
    int kind = kKindAcceptAbortiveDraw;
    if (act == kActionKyuushu) {
        kind = kKindAbortNineTerminals;
    } else if (act == kActionPass) {
        kind = kKindPass;
    } else if (chi) {
        kind = kKindChi;
    } else if (okan) {
        kind = kKindDaiminkan;
    } else if (pon) {
        kind = kKindPon;
    } else if (ron) {
        kind = kKindRon;
    } else if (tsumo) {
        kind = kKindTsumo;
    } else if (s_kan) {
        kind = has_pon ? kKindKakan : kKindAnkan;
    } else if (h_disc || ts_disc) {
        kind = r_phase ? kKindRiichiDiscard : (ts_disc ? kKindTsumogiri : kKindDiscard);
    }
    const int src = claim ? ((lp - actor) & 3) : kAbsentSeat;
    const bool kakan = s_kan && kind == kKindKakan;
    const bool ankan = s_kan && kind == kKindAnkan;
    const int prim = h_disc ? act : (ts_disc || tsumo ? ld : (kakan ? kf : (claim ? tgt : -1)));
    const int pf = tile_face(prim);
    auto own_red_f = [&](int face) -> bool {
        return is_five_face(face) && ((k.own_red_mask >> static_cast<u32>(face / 9)) & 1U) != 0U;
    };
    const bool kak_red = kakan && own_red_f(kf) && (static_cast<int>(k.hand[kf]) - 1 == 0);
    const int p_red = h_disc ? (is_red_tile_id(act) ? 1 : 0)
        : (ts_disc || tsumo) ? (is_red_tile_id(ld) ? 1 : 0)
        : kakan              ? (kak_red ? 1 : 0)
        : claim              ? (tgt_red ? 1 : 0)
                             : 0;
    const int fd = ts_disc
        ? 1
        : (claim ? ((ron && kan_decl) ? 0 : (((k.flags & kKfOffDrawn) != 0U) ? 1 : 0)) : 0);
    const int decl_r = kind == kKindRiichiDiscard ? 1 : 0;
    const int cslot = chi ? (act - kActionChiL) : 0;
    const int c0 = tgt_f + chi_first_offset(cslot);
    const int c1 = tgt_f + chi_second_offset(cslot);
    const bool c_red = act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed;
    const int r0 = h_disc ? tile_face(act)
        : ts_disc         ? tile_face(ld)
        : s_kan           ? kf
        : chi             ? c0
        : (pon || okan)   ? tgt_f
                          : -1;
    const int r1 = ankan ? kf : (chi ? c1 : ((pon || okan) ? tgt_f : -1));
    const int r2 = ankan ? kf : (okan ? tgt_f : -1);
    const int r3 = ankan ? kf : -1;
    const int rr0 = h_disc ? (is_red_tile_id(act) ? 1 : 0)
        : ts_disc          ? (is_red_tile_id(ld) ? 1 : 0)
        : kakan            ? (kak_red ? 1 : 0)
        : ankan            ? (own_red_f(kf) ? 1 : 0)
        : chi              ? ((c_red && own_red_f(c0)) ? 1 : 0)
        : pon              ? ((act == kActionPonRed && own_red_f(tgt_f)) ? 1 : 0)
        : okan             ? ((!tgt_red && own_red_f(tgt_f)) ? 1 : 0)
                           : 0;
    const int rr1 = (chi && c_red && own_red_f(c1)) ? 1 : 0;
    const int c_int =
        (kind == kKindChi || kind == kKindPon || kind == kKindDaiminkan || kind == kKindRon) ? 1
                                                                                             : 0;
    if (src >= 0 && src < kPlayers) {
        touched_mask |= 1ULL << static_cast<u32>(34 + src);
    }
    if (pf >= 0 && pf < kTileTypes) {
        touched_mask |= 1ULL << static_cast<u32>(pf);
    }
    if (r0 >= 0 && r0 < kTileTypes) {
        touched_mask |= 1ULL << static_cast<u32>(r0);
    }
    if (r1 >= 0 && r1 < kTileTypes) {
        touched_mask |= 1ULL << static_cast<u32>(r1);
    }
    return make_uint4(
        pack_i8x4(act, kind, src, pf),
        pack_i8x4(p_red, fd, decl_r, r0),
        pack_i8x4(r1, r2, r3, rr0),
        pack_i8x4(rr1, 0, 0, c_int)
    );
}

}  // namespace mahcu::cuda_detail
