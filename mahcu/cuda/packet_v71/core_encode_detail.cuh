// Shared v7.1 token-column encoders (tile, seat, and match quarters).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "../game_view.hpp"
#include "core_types_detail.cuh"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {

__device__ __constant__ u16 d_kRecencyStepLut[256] = MAHCU_V71_RECENCY_STEP_LUT_INIT;
__device__ __constant__ u16 d_kRecencyTurnLut[32] = MAHCU_V71_RECENCY_TURN_LUT_INIT;

__device__ __forceinline__ void encode_tile_quarter(
    const KeptV71& k,
    const ShantenOutV71& sh,
    int f,
    int q,
    u16* row
) {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const bool pub_v = (k.flags & kKfPubView) != 0U;
    const bool active = (k.flags & kKfActive) != 0U;
    const bool is_disc = (k.flags & kKfDiscard) != 0U;
    const int actor = static_cast<int>(k.cur);
    const int hc = pub_v ? 0 : static_cast<int>(k.hand[f]);
    const bool held_disc = !pub_v && is_disc && hc > 0;
    const bool drawn_f = ((k.flags & kKfDrawnPres) != 0U) && static_cast<int>(k.drawn_face) == f;

    if (q == 0) {
        const bool own_red =
            !pub_v && is_five_face(f) && ((k.own_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U;
        const int seen = static_cast<int>(k.tiles_seen[f]);
        const bool pub_red =
            is_five_face(f) && ((k.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U;
        const int rw = (static_cast<int>(k.round) / 4) % 4;
        const int sw = static_cast<int>(k.seat_wind[actor]);
        float yak = 0.0F;
        if (f >= 31) {
            yak = 0.5F;
        } else if (f >= 27) {
            const int w = f - 27;
            yak = (w == rw && w == sw) ? 1.0F : ((w == rw || w == sw) ? 0.5F : 0.0F);
        }
        const bool disc_leg = !pub_v && active &&
            (kept_legal_v71(k, f) || (is_five_face(f) && kept_legal_v71(k, red_tile(f))) ||
             (drawn_f && kept_legal_v71(k, kActionTsumogiri)));
        const int tgt = static_cast<int>(k.target);
        row[0] = f2bf(static_cast<float>(hc));
        row[1] = f2bf(own_red ? 1.0F : 0.0F);
        row[2] = f2bf(drawn_f ? 1.0F : 0.0F);
        row[3] = f2bf((drawn_f && ((k.flags & kKfDrawnRed) != 0U)) ? 1.0F : 0.0F);
        row[4] = f2bf(static_cast<float>(seen) * 0.25F);
        row[5] = f2bf(static_cast<float>(4 - seen) * 0.25F);
        row[6] = f2bf(pub_red ? 1.0F : 0.0F);
        row[7] = f2bf(fmin_f32(1.25F, static_cast<float>(k.dora_mult[f]) * 0.25F));
        row[8] = f2bf(static_cast<float>(k.dora_ind_cnt[f]) * 0.25F);
        row[9] = f2bf(yak);
        row[10] = f2bf((!is_disc && active && tgt >= 0 && tile_face(tgt) == f) ? 1.0F : 0.0F);
        row[11] = f2bf((held_disc && !disc_leg) ? 1.0F : 0.0F);
        row[12] = f2bf(seen == 4 ? 1.0F : 0.0F);
        row[13] = f2bf(seen == 3 ? 1.0F : 0.0F);
        row[14] =
            f2bf(((k.own_disc_mask[actor] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        row[15] = f2bf(disc_leg ? 1.0F : 0.0F);
        return;
    }
    if (q == 1) {
        row[16] =
            f2bf((!pub_v && ((sh.is_own_wait_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        row[17] =
            f2bf((!pub_v && ((sh.is_effective_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        if (held_disc) {
            const int bm = 7 - static_cast<int>(sh.d_min[f]);
            const int bn = 7 - static_cast<int>(sh.d_norm[f]);
            row[18] = f2bf(fdiv_exact(static_cast<float>(bm > 0 ? bm : 0), 7.0F));
            row[19] = f2bf(fdiv_exact(static_cast<float>(bn > 0 ? bn : 0), 7.0F));
            const bool mc0 = k.meld_counts[actor] == 0;
            const int bp = 7 - static_cast<int>(sh.d_pairs[f]);
            const int bo = 7 - static_cast<int>(sh.d_orph[f]);
            row[20] = mc0 ? f2bf(fdiv_exact(static_cast<float>(bp > 0 ? bp : 0), 7.0F)) : 0U;
            row[21] = mc0 ? f2bf(fdiv_exact(static_cast<float>(bo > 0 ? bo : 0), 7.0F)) : 0U;
            row[22] = f2bf(sh.d_min[f] == sh.min_d_sh ? 1.0F : 0.0F);
            row[23] =
                f2bf(((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            row[24] = f2bf(fmin_f32(1.5F, static_cast<float>(sh.ukeire_live[f]) * (1.0F / 32.0F)));
            row[25] = f2bf(fmin_f32(1.0F, static_cast<float>(sh.ukeire_kinds[f]) * (1.0F / 16.0F)));
            row[26] = f2bf(
                (sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
                 sh.ukeire_live[f] == sh.max_best_ukeire)
                    ? 1.0F
                    : 0.0F
            );
            row[27] = f2bf(
                ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F
            );
        } else {
#pragma unroll
            for (int c = 18; c < 28; ++c) {
                row[c] = 0U;
            }
        }
        const int o1 = (actor + 1) & 3;
        const int d1 = static_cast<int>(k.discard_counts[o1]);
        row[28] = f2bf(((k.genbutsu[o1] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        row[29] = f2bf(suji_value(k.genbutsu[o1], f));
        row[30] = (k.last_disc_slot[o1][f] != 0xFFU)
            ? d_kRecencyTurnLut
                  [clamp_int(d1 - 1 - static_cast<int>(k.last_disc_slot[o1][f]), 0, 31)]
            : 0U;
        row[31] = (k.last_ted_slot[o1][f] != 0xFFU)
            ? d_kRecencyTurnLut[clamp_int(d1 - 1 - static_cast<int>(k.last_ted_slot[o1][f]), 0, 31)]
            : 0U;
        return;
    }
    if (q == 2) {
        const int o1 = (actor + 1) & 3;
        const int o2 = (actor + 2) & 3;
        const int o3 = (actor + 3) & 3;
        const int d2 = static_cast<int>(k.discard_counts[o2]);
        const int d3 = static_cast<int>(k.discard_counts[o3]);
        row[32] = f2bf(static_cast<int>(k.riichi_decl_face[o1]) == f ? 1.0F : 0.0F);
        row[33] = f2bf(static_cast<int>(k.last_tedashi_face[o1]) == f ? 1.0F : 0.0F);
        row[34] = f2bf(((k.genbutsu[o2] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        row[35] = f2bf(suji_value(k.genbutsu[o2], f));
        row[36] = (k.last_disc_slot[o2][f] != 0xFFU)
            ? d_kRecencyTurnLut
                  [clamp_int(d2 - 1 - static_cast<int>(k.last_disc_slot[o2][f]), 0, 31)]
            : 0U;
        row[37] = (k.last_ted_slot[o2][f] != 0xFFU)
            ? d_kRecencyTurnLut[clamp_int(d2 - 1 - static_cast<int>(k.last_ted_slot[o2][f]), 0, 31)]
            : 0U;
        row[38] = f2bf(static_cast<int>(k.riichi_decl_face[o2]) == f ? 1.0F : 0.0F);
        row[39] = f2bf(static_cast<int>(k.last_tedashi_face[o2]) == f ? 1.0F : 0.0F);
        row[40] = f2bf(((k.genbutsu[o3] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        row[41] = f2bf(suji_value(k.genbutsu[o3], f));
        row[42] = (k.last_disc_slot[o3][f] != 0xFFU)
            ? d_kRecencyTurnLut
                  [clamp_int(d3 - 1 - static_cast<int>(k.last_disc_slot[o3][f]), 0, 31)]
            : 0U;
        row[43] = (k.last_ted_slot[o3][f] != 0xFFU)
            ? d_kRecencyTurnLut[clamp_int(d3 - 1 - static_cast<int>(k.last_ted_slot[o3][f]), 0, 31)]
            : 0U;
        row[44] = f2bf(static_cast<int>(k.riichi_decl_face[o3]) == f ? 1.0F : 0.0F);
        row[45] = f2bf(static_cast<int>(k.last_tedashi_face[o3]) == f ? 1.0F : 0.0F);
        const u32 mp = k.meld_cnt_packed[f];
        row[46] = f2bf(static_cast<float>((mp >> static_cast<u32>(actor * 3)) & 7U) * 0.25F);
        row[47] = f2bf(static_cast<float>((mp >> static_cast<u32>(o1 * 3)) & 7U) * 0.25F);
        return;
    }
    const int o2 = (actor + 2) & 3;
    const int o3 = (actor + 3) & 3;
    const u32 mp = k.meld_cnt_packed[f];
    const u32 mf = k.meld_face_flags[f];
    row[48] = f2bf(static_cast<float>((mp >> static_cast<u32>(o2 * 3)) & 7U) * 0.25F);
    row[49] = f2bf(static_cast<float>((mp >> static_cast<u32>(o3 * 3)) & 7U) * 0.25F);
    row[50] = f2bf((mf & 1U) != 0U ? 1.0F : 0.0F);
    row[51] = f2bf((mf & 2U) != 0U ? 1.0F : 0.0F);
    row[52] = f2bf((mf & 4U) != 0U ? 1.0F : 0.0F);
    row[53] = f2bf((mf & 8U) != 0U ? 1.0F : 0.0F);
    row[54] = f2bf((mf & 16U) != 0U ? 1.0F : 0.0F);
    row[55] = f2bf((mf & 32U) != 0U ? 1.0F : 0.0F);
#pragma unroll
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int s = (actor + rel) & 3;
        row[56 + rel] = f2bf(((mf >> static_cast<u32>(6 + s)) & 1U) != 0U ? 1.0F : 0.0F);
    }
    row[60] = (k.meld_max_call_pos[f] > 0U)
        ? d_kRecencyStepLut[clamp_int(
              static_cast<int>(k.cur_step) - static_cast<int>(k.meld_max_call_pos[f]),
              0,
              255
          )]
        : 0U;
    const int da = static_cast<int>(k.discard_counts[actor]);
    row[61] = (k.last_disc_slot[actor][f] != 0xFFU)
        ? d_kRecencyTurnLut[clamp_int(da - 1 - static_cast<int>(k.last_disc_slot[actor][f]), 0, 31)]
        : 0U;
    if (held_disc) {
        row[62] = f2bf(fmin_f32(2.0F, static_cast<float>(sh.ukeire_dora[f]) * 0.125F));
        const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
        row[63] = f2bf(fmin_f32(
            1.5F,
            fdiv_exact(static_cast<float>(sh.ukeire_live[f]), static_cast<float>(du))
        ));
    } else {
        row[62] = 0U;
        row[63] = 0U;
    }
}

__device__ __forceinline__ void encode_seat_quarter(const KeptV71& k, int rel, int q, u16* row) {
    using namespace v71_detail;
    const int actor = static_cast<int>(k.cur);
    const int seat = (actor + rel) & 3;
    const int s_pts = k.score[seat] * 100;
    const int a_pts = k.score[actor] * 100;
    const int dcnt = static_cast<int>(k.discard_counts[seat]);
    const int dden = dcnt > 0 ? dcnt : 1;
    const u32 su = static_cast<u32>(seat);
    const u32 sf = k.seat_flags[seat];

    if (q == 0) {
        const int sw = static_cast<int>(k.seat_wind[seat]) & 3;
        const int iw = static_cast<int>(k.init_wind[seat]) & 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[i] = f2bf(rel == i ? 1.0F : 0.0F);
            row[4 + i] = f2bf(sw == i ? 1.0F : 0.0F);
            row[8 + i] = f2bf(iw == i ? 1.0F : 0.0F);
        }
        row[12] = f2bf(clampf(fdiv_exact(static_cast<float>(s_pts), 100000.0F), -0.5F, 1.5F));
        row[13] = f2bf(clampf(static_cast<float>(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        row[14] = f2bf(clampf(static_cast<float>(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        row[15] = f2bf(clampf(static_cast<float>(s_pts - a_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        return;
    }
    if (q == 1) {
        const int rw = (static_cast<int>(k.round) / 4) % 4;
        row[16] = f2bf(clampf(static_cast<float>(s_pts - a_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        row[17] = f2bf(clampf(static_cast<float>(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        row[18] = f2bf(s_pts >= 30000 ? 1.0F : 0.0F);
        row[19] = f2bf(s_pts < 1000 ? 1.0F : 0.0F);
        const int rk = static_cast<int>(k.rank_of[seat]) - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[20 + i] = f2bf(rk == i ? 1.0F : 0.0F);
        }
        row[24] = f2bf((rel != 0 && k.init_wind[seat] < k.init_wind[actor]) ? 1.0F : 0.0F);
        row[25] = f2bf(static_cast<int>(k.seat_wind[seat]) == rw ? 1.0F : 0.0F);
        row[26] = f2bf(((k.flags0 >> su) & 1U) != 0U ? 1.0F : 0.0F);
        row[27] = f2bf(((k.flags0 >> (4U + su)) & 1U) != 0U ? 1.0F : 0.0F);
        row[28] = f2bf(((k.flags0 >> (8U + su)) & 1U) != 0U ? 1.0F : 0.0F);
        row[29] = f2bf(((k.flags0 >> (12U + su)) & 1U) != 0U ? 1.0F : 0.0F);
        row[30] = f2bf((sf & 1U) != 0U ? 1.0F : 0.0F);
        row[31] = f2bf(((k.flags0 >> (24U + su)) & 1U) != 0U ? 1.0F : 0.0F);
        return;
    }
    if (q == 2) {
        row[32] = f2bf(static_cast<float>(k.meld_counts[seat]) * 0.25F);
        row[33] = f2bf(
            static_cast<float>(
                static_cast<int>(k.meld_counts[seat]) - static_cast<int>(k.ankan_cnt[seat])
            ) *
            0.25F
        );
        row[34] = f2bf(static_cast<float>(k.n_kan[seat]) * 0.25F);
        row[35] = f2bf(fmin_f32(2.0F, static_cast<float>(k.doras_owned[seat]) * 0.125F));
        row[36] = f2bf(fdiv_exact(static_cast<float>(k.aka_owned[seat]), 3.0F));
        row[37] = f2bf(fdiv_exact(static_cast<float>(dcnt), 24.0F));
        row[38] =
            f2bf(fdiv_exact(static_cast<float>(k.tedashi_cnt[seat]), static_cast<float>(dden)));
        const bool r_acc = ((k.flags0 >> su) & 1U) != 0U;
        row[39] = (r_acc && k.riichi_disc_slot[seat] >= 0)
            ? f2bf(fdiv_exact(
                  static_cast<float>(
                      clamp_int(dcnt - 1 - static_cast<int>(k.riichi_disc_slot[seat]), 0, 18)
                  ),
                  18.0F
              ))
            : 0U;
        row[40] = f2bf(static_cast<int>(k.last_player) == seat ? 1.0F : 0.0F);
        row[41] = f2bf((sf & 2U) != 0U ? 1.0F : 0.0F);
        row[42] = f2bf((sf & 4U) != 0U ? 1.0F : 0.0F);
        row[43] = k.last_public[seat] > 0U
            ? d_kRecencyStepLut[clamp_int(
                  static_cast<int>(k.cur_step) - static_cast<int>(k.last_public[seat]),
                  0,
                  255
              )]
            : 0U;
        row[44] = k.last_call[seat] > 0U
            ? d_kRecencyStepLut[clamp_int(
                  static_cast<int>(k.cur_step) - static_cast<int>(k.last_call[seat]),
                  0,
                  255
              )]
            : 0U;
        row[45] = f2bf(
            fdiv_exact(static_cast<float>(k.suit_disc_cnt[seat][0]), static_cast<float>(dden))
        );
        row[46] = f2bf(
            fdiv_exact(static_cast<float>(k.suit_disc_cnt[seat][1]), static_cast<float>(dden))
        );
        row[47] = f2bf(
            fdiv_exact(static_cast<float>(k.suit_disc_cnt[seat][2]), static_cast<float>(dden))
        );
        return;
    }
    const bool pub_v = (k.flags & kKfPubView) != 0U;
    const bool active = (k.flags & kKfActive) != 0U;
    row[48] =
        f2bf(fdiv_exact(static_cast<float>(k.suit_disc_cnt[seat][3]), static_cast<float>(dden)));
    row[49] = f2bf((sf & 16U) != 0U ? 1.0F : 0.0F);
    row[50] = f2bf((sf & 32U) != 0U ? 1.0F : 0.0F);
    row[51] = f2bf((sf & 64U) != 0U ? 1.0F : 0.0F);
    row[52] = (rel != 0 && !pub_v)
        ? f2bf(fdiv_exact(static_cast<float>(k.genbutsu_in_hand[seat]), 14.0F))
        : 0U;
    if (rel == 0 && !pub_v) {
        const u32 au = static_cast<u32>(actor);
        const bool r_self = ((k.flags0 >> au) & 1U) != 0U;
        const bool fp = ((k.flags0 >> (20U + au)) & 1U) != 0U;
        row[53] = f2bf(((k.flags0 >> (16U + au)) & 1U) != 0U ? 1.0F : 0.0F);
        row[54] = f2bf((fp && !r_self) ? 1.0F : 0.0F);
        row[55] = f2bf((fp && r_self) ? 1.0F : 0.0F);
        row[56] = f2bf(
            (active && (kept_legal_v71(k, kActionTsumo) || kept_legal_v71(k, kActionRon))) ? 1.0F
                                                                                           : 0.0F
        );
        row[57] = f2bf((active && ((k.rule_bits & 32U) != 0U)) ? 1.0F : 0.0F);
        row[58] = f2bf((active && kept_legal_v71(k, kActionKyuushu)) ? 1.0F : 0.0F);
        row[59] = f2bf((active && ((k.rule_bits & 16U) != 0U)) ? 1.0F : 0.0F);
    } else {
#pragma unroll
        for (int c = 53; c < 60; ++c) {
            row[c] = 0U;
        }
    }
    row[60] = f2bf((sf & 8U) != 0U ? 1.0F : 0.0F);
    row[61] = 0U;
    row[62] = 0U;
    row[63] = 0U;
}

__device__ __forceinline__ void encode_match_quarter(
    const KeptV71& k,
    const ShantenOutV71& sh,
    int q,
    u16* row
) {
    using namespace v71_detail;
    const int actor = static_cast<int>(k.cur);
    const int a_pts = k.score[actor] * 100;
    const int s1_pts = k.score[k.order[0]] * 100;
    const int s4_pts = k.score[k.order[3]] * 100;
    const int ar = static_cast<int>(k.rank_of[actor]) - 1;
    const int s_abv = ar > 0 ? k.score[k.order[ar - 1]] * 100 : a_pts;
    const int s_blw = ar < 3 ? k.score[k.order[ar + 1]] * 100 : a_pts;
    const int tbonus = static_cast<int>(k.kyotaku) * 1000 + k.honba * 300;
    const int lw = clamp_int(k.next_deck_ix - static_cast<int>(k.last_deck_ix) + 1, 0, 70);

    if (q == 0) {
        const int ridx = static_cast<int>(k.round);
        const int rw = (ridx / 4) % 4;
        const int rlim = static_cast<int>(k.round_limit);
        row[0] = f2bf(rw == 0 ? 1.0F : 0.0F);
        row[1] = f2bf(rw == 1 ? 1.0F : 0.0F);
        row[2] = f2bf(rw >= 2 ? 1.0F : 0.0F);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[3 + i] = f2bf((ridx & 3) == i ? 1.0F : 0.0F);
        }
        row[7] = f2bf(clampf(
            fdiv_exact(static_cast<float>(ridx), static_cast<float>(rlim > 0 ? rlim : 1)),
            0.0F,
            1.5F
        ));
        row[8] = f2bf(rlim >= 7 ? 1.0F : 0.0F);
        row[9] = f2bf(ridx == rlim ? 1.0F : 0.0F);
        row[10] = f2bf(ridx > rlim ? 1.0F : 0.0F);
        row[11] = f2bf(ridx >= rlim + 4 ? 1.0F : 0.0F);
        row[12] = f2bf(clampf(static_cast<float>(k.honba) * 0.125F, 0.0F, 2.0F));
        row[13] = f2bf(clampf(static_cast<float>(k.kyotaku) * 0.25F, 0.0F, 2.5F));
        row[14] = f2bf(clampf(static_cast<float>(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
        row[15] = f2bf(fdiv_exact(static_cast<float>(lw), 70.0F));
        return;
    }
    if (q == 1) {
        const bool after_kan = (k.flags & kKfAfterKan) != 0U;
        const bool pub_v = (k.flags & kKfPubView) != 0U;
        const bool active = (k.flags & kKfActive) != 0U;
        const bool is_disc = (k.flags & kKfDiscard) != 0U;
        const int tot_kan = static_cast<int>(k.n_kan[0]) + static_cast<int>(k.n_kan[1]) +
            static_cast<int>(k.n_kan[2]) + static_cast<int>(k.n_kan[3]);
        const int p_kan = (k.n_kan[0] > 0 ? 1 : 0) + (k.n_kan[1] > 0 ? 1 : 0) +
            (k.n_kan[2] > 0 ? 1 : 0) + (k.n_kan[3] > 0 ? 1 : 0);
        const int tot_meld = static_cast<int>(k.meld_counts[0]) +
            static_cast<int>(k.meld_counts[1]) + static_cast<int>(k.meld_counts[2]) +
            static_cast<int>(k.meld_counts[3]);
        const int n_rii = __popc(k.flags0 & 0xFU);
        row[16] = f2bf(lw < 4 ? 1.0F : 0.0F);
        row[17] = f2bf((lw == 0 && !after_kan) ? 1.0F : 0.0F);
        row[18] = f2bf(after_kan ? 1.0F : 0.0F);
        row[19] = f2bf((tot_meld == 0 && k.discard_counts[actor] == 0 && lw >= 66) ? 1.0F : 0.0F);
        row[20] = f2bf(static_cast<float>(tot_kan) * 0.25F);
        row[21] = f2bf((tot_kan == 4 && p_kan >= 2) ? 1.0F : 0.0F);
        const bool ph0 = active && (is_disc || (!pub_v && kept_legal_v71(k, kActionTsumo)));
        const bool ph2 = active && !ph0 && ((k.flags & kKfKanDecl) != 0U);
        const bool ph1 = active && !ph0 && !ph2;
        row[22] = f2bf(ph0 ? 1.0F : 0.0F);
        row[23] = f2bf(ph1 ? 1.0F : 0.0F);
        row[24] = f2bf(ph2 ? 1.0F : 0.0F);
        row[25] = f2bf(static_cast<float>(n_rii) * 0.25F);
        row[26] = f2bf(fdiv_exact(static_cast<float>(k.dora_count), 5.0F));
        row[27] = f2bf(clampf(
            fdiv_exact(
                static_cast<float>(
                    static_cast<int>(k.dora_count) * 4 + 3 - static_cast<int>(k.doras_seen)
                ),
                23.0F
            ),
            0.0F,
            1.0F
        ));
        row[28] = f2bf(clampf(static_cast<float>(a_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        row[29] = f2bf(clampf(static_cast<float>(a_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        row[30] = f2bf(clampf(static_cast<float>(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
        row[31] = f2bf(s1_pts >= 30000 ? 1.0F : 0.0F);
        return;
    }
    if (q == 2) {
        const bool is_dlr = actor == static_cast<int>(k.dealer);
        row[32] = f2bf(clampf(static_cast<float>(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
        row[33] = f2bf(clampf(static_cast<float>(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
        row[34] = f2bf(clampf(static_cast<float>(s1_pts - a_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
        row[35] = f2bf(clampf(static_cast<float>(s1_pts - a_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
        row[36] = f2bf(clampf(static_cast<float>(s_abv - a_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
        row[37] = f2bf(clampf(static_cast<float>(s_abv - a_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
        row[38] = f2bf(clampf(static_cast<float>(a_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
        row[39] = f2bf(clampf(static_cast<float>(a_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
        row[40] = f2bf(clampf(static_cast<float>(a_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
        row[41] = f2bf(clampf(static_cast<float>(a_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
        row[42] = f2bf((ar > 0 && (s_abv - a_pts) <= 1000 + tbonus) ? 1.0F : 0.0F);
        row[43] =
            f2bf((ar > 0 && (s_abv - a_pts) <= (is_dlr ? 12000 : 8000) + tbonus) ? 1.0F : 0.0F);
        row[44] =
            f2bf((ar > 0 && (s_abv - a_pts) <= (is_dlr ? 18000 : 12000) + tbonus) ? 1.0F : 0.0F);
        row[45] = f2bf((ar < 3 && (a_pts - s4_pts) <= 8000) ? 1.0F : 0.0F);
        const bool pub_v = (k.flags & kKfPubView) != 0U;
        const int sh_slot = clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1;
        row[46] = f2bf((!pub_v && sh_slot == 0) ? 1.0F : 0.0F);
        row[47] = f2bf((!pub_v && sh_slot == 1) ? 1.0F : 0.0F);
        return;
    }
    const bool pub_v = (k.flags & kKfPubView) != 0U;
    const bool active = (k.flags & kKfActive) != 0U;
    const bool is_disc = (k.flags & kKfDiscard) != 0U;
    const int sh_slot = clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1;
#pragma unroll
    for (int i = 2; i < 8; ++i) {
        row[46 + i] = f2bf((!pub_v && sh_slot == i) ? 1.0F : 0.0F);
    }
    row[54] =
        !pub_v ? f2bf(fmin_f32(1.5F, static_cast<float>(sh.max_best_ukeire) * (1.0F / 32.0F))) : 0U;
    row[55] = !pub_v
        ? f2bf(fmin_f32(1.5F, static_cast<float>(sh.best_tenpai_wait_live) * (1.0F / 16.0F)))
        : 0U;
    row[56] = f2bf((!pub_v && is_disc && sh.riichi_tenpai_mask != 0ULL) ? 1.0F : 0.0F);
    row[57] = f2bf((!pub_v && is_disc && sh.has_clean_tenpai != 0U) ? 1.0F : 0.0F);
    const int tgt = static_cast<int>(k.target);
    row[58] = f2bf((!is_disc && active && tgt >= 0 && is_red_tile(tgt)) ? 1.0F : 0.0F);
    row[59] = f2bf((k.rule_bits & 1U) != 0U ? 1.0F : 0.0F);
    row[60] = f2bf((k.rule_bits & 2U) != 0U ? 1.0F : 0.0F);
    row[61] = f2bf((k.rule_bits & 4U) != 0U ? 1.0F : 0.0F);
    row[62] = f2bf((k.rule_bits & 8U) != 0U ? 1.0F : 0.0F);
    row[63] = f2bf(pub_v ? 1.0F : 0.0F);
}

}  // namespace mahcu::cuda_detail
