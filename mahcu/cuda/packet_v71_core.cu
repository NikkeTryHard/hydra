// Zero-spill warp-cooperative v7.1 [39, 64] BF16 token + 125-action fused-Riichi
// descriptor kernel, plus zero-spill 160-float privileged & B1/B2 belief extractor.
//
// Stage 2 of the 2-kernel v7.1 packet pipeline (`packet_v71_shanten` ->
// `packet_v71_core`). Uses 8 warps/block (`__launch_bounds__(256, 4)`), 8x33
// zero-bank-conflict SMEM row staging, constant-cache `u16` recency LUTs,
// power-of-2 reciprocal scales + exact `__fdiv_rn`, Tile col 0 raw 0..4 / col 1
// raw 0..1, genbutsu accumulation BEFORE skipping gray river tiles, and 34-face
// kakan river matching. Both kernels strictly keep `STACK: 0`.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fast_state.hpp"
#include "game_view.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kCoreWarpsPerBlock = 8;
constexpr unsigned int kCoreBlockThreads = static_cast<unsigned int>(kCoreWarpsPerBlock * 32);
constexpr int kTokRowU32StrideV71 = 33;  // 32 active u32 (64 u16) + 1 pad -> gcd(33,32)=1

__device__ __constant__ u16 d_kRecencyStepLut[256] = MAHCU_V71_RECENCY_STEP_LUT_INIT;
__device__ __constant__ u16 d_kRecencyTurnLut[32] = MAHCU_V71_RECENCY_TURN_LUT_INIT;

__device__ __forceinline__ u16 f2bf(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

constexpr u8 kKfActive = 1U << 0U;
constexpr u8 kKfDiscard = 1U << 1U;
constexpr u8 kKfDrawnPres = 1U << 2U;
constexpr u8 kKfDrawnRed = 1U << 3U;
constexpr u8 kKfKanDecl = 1U << 4U;
constexpr u8 kKfOffDrawn = 1U << 5U;
constexpr u8 kKfAfterKan = 1U << 6U;
constexpr u8 kKfPubView = 1U << 7U;

struct KeptV71 {
    u64 genbutsu[kPlayers];
    u64 own_disc_mask[kPlayers];
    i32 score[kPlayers];
    i32 honba;
    i32 next_deck_ix;
    u32 legal[3];
    u32 pon_lo;
    u32 pon_hi;
    u32 flags0;
    u16 meld_cnt_packed[kTileTypes];  // 3 bits/seat (0..4)
    u16 meld_face_flags[kTileTypes];  // b0..3 kind, b4 called, b5 tsumo, b6..9 src_abs
    u8 last_disc_slot[kPlayers][kTileTypes];
    u8 last_ted_slot[kPlayers][kTileTypes];
    u8 hand[kTileTypes];
    u8 tiles_seen[kTileTypes];
    u8 dora_mult[kTileTypes];
    u8 dora_ind_cnt[kTileTypes];
    u8 meld_max_call_pos[kTileTypes];
    i8 init_wind[kPlayers];
    i8 seat_wind[kPlayers];
    i8 meld_counts[kPlayers];
    i8 n_kan[kPlayers];
    i8 discard_counts[kPlayers];
    u8 ankan_cnt[kPlayers];
    u8 doras_owned[kPlayers];
    u8 aka_owned[kPlayers];
    u8 tedashi_cnt[kPlayers];
    u8 last_public[kPlayers];
    u8 last_call[kPlayers];
    u8 suit_disc_cnt[kPlayers][4];
    i8 riichi_disc_slot[kPlayers];
    i8 riichi_decl_face[kPlayers];
    i8 last_tedashi_face[kPlayers];
    u8 seat_flags[kPlayers];  // b0 r_called, b1 l_ted, b2 l_dora, b3 nag, b4 tan, b5 yak, b6 1suit
    u8 order[kPlayers];
    u8 rank_of[kPlayers];
    u8 genbutsu_in_hand[kPlayers];
    i8 cur;
    i8 dealer;
    i8 last_draw;
    i8 last_player;
    i8 target;
    i8 round;
    i8 round_limit;
    i8 kyotaku;
    i8 last_deck_ix;
    i8 drawn_face;
    u8 own_red_mask;
    u8 pub_red_mask;
    u8 cur_step;
    u8 dora_count;
    u8 doras_seen;
    u8 flags;
    u8 rule_bits;  // b0 kiriage, b1 west, b2 tobi, b3 agariyame, b4 any_call, b5 any_riichi
    u8 pad[5];
};

struct Phase1PostV71 {
    u8 discard_pos[kPlayers * kMaxRiverTiles];
    u8 crea_pos[kPlayers * kMaxMelds];
    u8 kakan_pos[kPlayers * kMaxMelds];
    u8 meld_call[kPlayers * kMaxMelds];
    u8 meld_flags[kPlayers * kMaxMelds];
    u8 meld_src[kPlayers * kMaxMelds];
    i8 meld_target[kPlayers * kMaxMelds];
    i8 meld_low[kPlayers * kMaxMelds];
    i8 meld_chi_idx[kPlayers * kMaxMelds];
    u8 meld_act[kPlayers * kMaxMelds];
    u8 meld_called_drawn[kPlayers * kMaxMelds];
    u8 riichi_disc_pos[kPlayers];
    u8 river_pub_red[kPlayers];
};

struct Phase1V71 {
    fast::GameView view;

    union {
        u16 hist[kActionHistoryLength];
        u32 pub_cnt[kTileTypes];
    } u_hist;

    union {
        u32 hw[fast::kHotWords];
        Phase1PostV71 post;
    } u_post;

    u8 can_after_kan;
};

struct Phase2V71 {
    u32 tok_u32[8][kTokRowU32StrideV71];
    u32 comp_dec_idx;
    u32 comp_act_off;
    u32 comp_legal_cnt;
};

struct alignas(16) CoreWarpScratch {
    KeptV71 k;

    union {
        Phase1V71 p1;
        Phase2V71 p2;
    } u;
};

static_assert(sizeof(CoreWarpScratch) % 16U == 0U, "CoreWarpScratch alignment");
static_assert(sizeof(CoreWarpScratch) <= 2176U, "CoreWarpScratch SMEM budget");

struct CoreFastLoader {
    fast::DeviceBatch batch;

    __device__ __forceinline__ void load(int game, Phase1V71& p1, int lane) const {
        // `u_hist.hist` and `u_post.hw` are disjoint during `load_view_from_fast`.
        fast::load_view_from_fast(batch, game, p1.view, p1.u_hist.hist, p1.u_post.hw, lane);
        if (lane == 0) {
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            p1.can_after_kan = static_cast<u8>((f1 >> 29U) & 1U);
        }
    }
};

struct CoreStateLoader {
    const State* states;

    __device__ __forceinline__ void load(int game, Phase1V71& p1, int lane) const {
        fast::load_view_from_state(states[game], p1.view, p1.u_hist.hist, lane);
        if (lane == 0) {
            p1.can_after_kan = states[game].round.can_after_kan ? 1U : 0U;
        }
    }
};

__device__ __forceinline__ bool kept_legal_v71(const KeptV71& k, int act) {
    return act >= 0 && act < kMaxActions &&
        ((k.legal[act >> 5] >> static_cast<u32>(act & 31)) & 1U) != 0U;
}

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

template <typename Loader, bool kCompact>
__global__ __launch_bounds__(kCoreBlockThreads, 4) void packet_v71_core_kernel(
    Loader loader,
    const ShantenOutV71* MAHCU_RESTRICT shanten_in,
    CompactArchiveViews archive,
    PacketV71DenseViews dense,
    RuleConfig rules,
    const u8* MAHCU_RESTRICT public_view_mask,
    int games
) {
    using namespace token_wire_detail;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kCoreWarpsPerBlock + warp;
    if (game >= games) {
        return;
    }
    __shared__ alignas(16) unsigned char raw_smem[kCoreWarpsPerBlock * sizeof(CoreWarpScratch)];
    auto& ws = *reinterpret_cast<CoreWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(CoreWarpScratch)
    );
    auto& p1 = ws.u.p1;
    auto& k = ws.k;

    // Phase 0: load GameView + action history + can_after_kan.
    loader.load(game, p1, lane);
    __syncwarp();

    if constexpr (kCompact) {
        if (p1.view.terminated != 0U || p1.view.truncated != 0U) {
            if (lane == 0 && archive.turn_dec_map != nullptr) {
                archive.turn_dec_map[game] = -1;
            }
            return;
        }
    }

    // Phase 1a: decode 16 melds, zero discard_pos and per-face/seat accumulators.
    auto& post = p1.u_post.post;
    for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
        post.discard_pos[i] = 0U;
    }
    for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
        k.last_disc_slot[i / kTileTypes][i % kTileTypes] = 0xFFU;
        k.last_ted_slot[i / kTileTypes][i % kTileTypes] = 0xFFU;
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        k.hand[f] = static_cast<u8>(p1.view.hand[f]);
        k.dora_mult[f] = 0U;
        k.dora_ind_cnt[f] = 0U;
        k.meld_cnt_packed[f] = 0U;
        k.meld_face_flags[f] = 0U;
        k.meld_max_call_pos[f] = 0U;
    }
    bool lane_kakan = false;
    if (lane < kPlayers * kMaxMelds) {
        post.crea_pos[lane] = 0U;
        post.kakan_pos[lane] = 0U;
        post.meld_called_drawn[lane] = 0U;
        const u16 w = p1.view.melds[lane];
        if (w == kEmptyMeld) {
            post.meld_flags[lane] = 1U;  // empty
            post.meld_act[lane] = 0U;
            post.meld_target[lane] = -1;
            post.meld_src[lane] = 0U;
            post.meld_low[lane] = 0;
            post.meld_chi_idx[lane] = -1;
        } else {
            const int act = static_cast<int>(w & 0x7FU);
            const int tgt = static_cast<int>((w >> 7U) & 0x3FU);
            const int src = static_cast<int>((w >> 13U) & 3U);
            const bool tred = ((w >> 15U) & 1U) != 0U;
            const bool chi = act >= kActionChiL && act <= kActionChiRRed;
            const bool pon = act == kActionPon || act == kActionPonRed;
            const bool okan = act == kActionOpenKan;
            const bool skan = act >= kTileTypesWithRed && act < kActionTsumogiri;
            const bool ankan = skan && src == 0;
            const bool kakan = skan && src != 0;
            const int cidx = (act == kActionChiL || act == kActionChiLRed) ? 0
                : (act == kActionChiM || act == kActionChiMRed)            ? 1
                : (act == kActionChiR || act == kActionChiRRed)            ? 2
                                                                           : -1;
            const bool cred = tred || act == kActionPonRed || act == kActionChiLRed ||
                act == kActionChiMRed || act == kActionChiRRed ||
                ((okan || skan) && is_five_face(tgt));
            post.meld_flags[lane] = static_cast<u8>(
                (chi ? 2U : 0U) | (pon ? 4U : 0U) | (okan ? 8U : 0U) | (ankan ? 16U : 0U) |
                (kakan ? 32U : 0U) | (cred ? 64U : 0U) | (tred ? 128U : 0U)
            );
            post.meld_act[lane] = static_cast<u8>(act);
            post.meld_target[lane] = static_cast<i8>(tgt);
            post.meld_src[lane] = static_cast<u8>(src);
            post.meld_low[lane] = static_cast<i8>(tgt - cidx);
            post.meld_chi_idx[lane] = static_cast<i8>(cidx);
            lane_kakan = kakan;
        }
    }
    if (lane < kPlayers) {
        k.score[lane] = p1.view.score[lane];
        k.init_wind[lane] = p1.view.init_wind[lane];
        k.seat_wind[lane] = p1.view.seat_wind[lane];
        k.meld_counts[lane] = p1.view.meld_counts[lane];
        k.n_kan[lane] = p1.view.n_kan[lane];
        k.discard_counts[lane] = p1.view.discard_counts[lane];
        k.last_public[lane] = 0U;
        k.last_call[lane] = 0U;
        k.ankan_cnt[lane] = 0U;
        k.doras_owned[lane] = 0U;
        k.aka_owned[lane] = 0U;
        k.tedashi_cnt[lane] = 0U;
        k.riichi_disc_slot[lane] = -1;
        k.riichi_decl_face[lane] = -1;
        k.last_tedashi_face[lane] = -1;
        k.seat_flags[lane] = 8U;  // nagashi_intact = true initially
        k.own_disc_mask[lane] = 0ULL;
        post.riichi_disc_pos[lane] = 0U;
        post.river_pub_red[lane] = 0U;
        k.suit_disc_cnt[lane][0] = 0U;
        k.suit_disc_cnt[lane][1] = 0U;
        k.suit_disc_cnt[lane][2] = 0U;
        k.suit_disc_cnt[lane][3] = 0U;
    }
    const u32 kakan_mask = __ballot_sync(fast::kFullWarp, lane_kakan);
    __syncwarp();

    // Phase 1b: 32-lane ballot history scan (zero local arrays!).
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    int db0 = 0, db1 = 0, db2 = 0, db3 = 0;
    int cb0 = 0, cb1 = 0, cb2 = 0, cb3 = 0;
    int cur_step = 0;
    for (int base = 0; base < kActionHistoryLength; base += 32) {
        const int step = base + lane;
        const u16 h = (step < kActionHistoryLength) ? p1.u_hist.hist[step] : 0U;
        if (__ballot_sync(fast::kFullWarp, h != 0U) == 0U) {
            continue;
        }
        const int pl = fast::view_hist_player(h);
        const int act = fast::view_hist_action(h);
        const bool valid = pl >= 0 && pl < kPlayers;
        const bool is_disc = valid && act >= 0 && act < kTileTypesWithRed;
        const bool is_chi = valid && act >= kActionChiL && act <= kActionChiRRed;
        const bool is_pon = valid && (act == kActionPon || act == kActionPonRed);
        const bool is_okan = valid && act == kActionOpenKan;
        const bool is_skan = valid && act >= kTileTypesWithRed && act < kActionTsumogiri;
        bool is_kak_step = false;
        if (kakan_mask != 0U) {
            u32 km = kakan_mask;
            while (km != 0U) {
                const int m = __ffs(static_cast<int>(km)) - 1;
                km &= km - 1U;
                const bool hit =
                    valid && (pl == (m >> 2)) && (act == static_cast<int>(post.meld_act[m]));
                const u32 hm = __ballot_sync(fast::kFullWarp, hit);
                if (hit) {
                    is_kak_step = true;
                }
                if (hm != 0U && lane == 0) {
                    post.kakan_pos[m] = static_cast<u8>(base + (31 - __clz(hm)) + 1);
                }
            }
        }
        const bool is_crea = is_chi || is_pon || is_okan || (is_skan && !is_kak_step);
        const bool is_call = is_chi || is_pon || is_okan || is_skan;
        const u32 mv = __ballot_sync(fast::kFullWarp, valid);
        if (mv != 0U) {
            cur_step = base + (31 - __clz(mv)) + 1;
        }
        const u32 p0 = __ballot_sync(fast::kFullWarp, valid && ((pl & 1) != 0));
        const u32 p1b = __ballot_sync(fast::kFullWarp, valid && ((pl & 2) != 0));
        const u32 md = __ballot_sync(fast::kFullWarp, is_disc);
        const u32 mc = __ballot_sync(fast::kFullWarp, is_crea);
        const u32 mcall = __ballot_sync(fast::kFullWarp, is_call);
        auto scan_seat = [&](int s, u32 mp, int& db, int& cb) {
            if (mp == 0U) {
                return;
            }
            const u32 sd = mp & md;
            const u32 sc = mp & mc;
            const u32 sl = mp & mcall;
            if (lane == 0) {
                k.last_public[s] = static_cast<u8>(base + (31 - __clz(mp)) + 1);
                if (sl != 0U) {
                    k.last_call[s] = static_cast<u8>(base + (31 - __clz(sl)) + 1);
                }
            }
            if ((sd & (1U << static_cast<u32>(lane))) != 0U) {
                const int slot = db + __popc(sd & lt_mask);
                if (slot < kMaxRiverTiles) {
                    post.discard_pos[s * kMaxRiverTiles + slot] = static_cast<u8>(step + 1);
                }
            }
            if ((sc & (1U << static_cast<u32>(lane))) != 0U) {
                const int slot = cb + __popc(sc & lt_mask);
                if (slot < kMaxMelds) {
                    post.crea_pos[s * kMaxMelds + slot] = static_cast<u8>(step + 1);
                }
            }
            db += __popc(sd);
            cb += __popc(sc);
        };
        scan_seat(0, mv & ~p1b & ~p0, db0, cb0);
        scan_seat(1, mv & ~p1b & p0, db1, cb1);
        scan_seat(2, mv & p1b & ~p0, db2, cb2);
        scan_seat(3, mv & p1b & p0, db3, cb3);
    }
    __syncwarp();

    // Phase 1c: resolve meld calls (kakan matched by 34-face!), dora, river & genbutsu.
    for (int f = lane; f < kTileTypes; f += 32) {
        p1.u_hist.pub_cnt[f] = 0U;
    }
    __syncwarp();
    if (lane == 0) {
        const bool pub_v = (public_view_mask != nullptr && public_view_mask[game] != 0U);
        const bool active = p1.view.terminated == 0U && p1.view.truncated == 0U;
        const bool is_disc = active &&
            (p1.view.legal[0] != 0U || (p1.view.legal[1] & 0x1FU) != 0U ||
             (p1.view.legal[2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
        const bool holds_draw = active &&
            (is_disc || ((p1.view.legal[2] & (1U << static_cast<u32>(kActionTsumo - 64))) != 0U));
        const int ld = static_cast<int>(p1.view.last_draw);
        const bool dpres = !pub_v && holds_draw && ld >= 0 && ld < kTileTypesWithRed;
        const int lp = static_cast<int>(p1.view.last_player);
        bool off_drawn = false;
        if (lp >= 0 && lp < kPlayers) {
            const int dcnt_lp = static_cast<int>(p1.view.discard_counts[lp]);
            if (dcnt_lp > 0) {
                const int rix = clamp_int(dcnt_lp - 1, 0, kMaxRiverTiles - 1);
                const u16 e = p1.view.river[lp * kMaxRiverTiles + rix];
                off_drawn = e != kEmptyRiver && ((e & kRiverTsumogiriBit) != 0U);
            }
        }
        k.honba = p1.view.honba;
        k.next_deck_ix = p1.view.next_deck_ix;
        k.legal[0] = p1.view.legal[0];
        k.legal[1] = p1.view.legal[1];
        k.legal[2] = p1.view.legal[2];
        k.pon_lo = p1.view.pon_lo;
        k.pon_hi = p1.view.pon_hi;
        k.flags0 = p1.view.flags0;
        k.cur = p1.view.cur;
        k.dealer = p1.view.dealer;
        k.last_draw = p1.view.last_draw;
        k.last_player = p1.view.last_player;
        k.target = p1.view.target;
        k.round = p1.view.round;
        k.round_limit = p1.view.round_limit;
        k.kyotaku = p1.view.kyotaku;
        k.last_deck_ix = p1.view.last_deck_ix;
        k.drawn_face = dpres ? static_cast<i8>(tile_face(ld)) : static_cast<i8>(-1);
        // Keep real actor red mask for descriptors; token/dora paths mask on `!pub_v`.
        k.own_red_mask = static_cast<u8>(
            (p1.view.red[0] > 0U ? 1U : 0U) | (p1.view.red[1] > 0U ? 2U : 0U) |
            (p1.view.red[2] > 0U ? 4U : 0U)
        );
        k.pub_red_mask = 0U;
        k.cur_step = static_cast<u8>(cur_step);
        k.dora_count = 0U;
        k.flags = static_cast<u8>(
            (active ? kKfActive : 0U) | (is_disc ? kKfDiscard : 0U) | (dpres ? kKfDrawnPres : 0U) |
            ((dpres && ld >= kTileTypes) ? kKfDrawnRed : 0U) |
            (p1.view.kan_declared != 0U ? kKfKanDecl : 0U) | (off_drawn ? kKfOffDrawn : 0U) |
            (p1.can_after_kan != 0U ? kKfAfterKan : 0U) | (pub_v ? kKfPubView : 0U)
        );
        const bool any_call = ((p1.view.legal[1] >> 5U) != 0U) ||
            ((p1.view.legal[2] & 0x0FF87FU) != 0U);  // self_kan(37..70) | pon/okan/chi(75..83)
        k.rule_bits = static_cast<u8>(
            (rules.enable_kiriage_mangan ? 1U : 0U) | (rules.enable_west_round ? 2U : 0U) |
            (rules.enable_tobi ? 4U : 0U) | (rules.enable_agariyame ? 8U : 0U) |
            (any_call ? 16U : 0U)
        );
        // Open dora indicators (at most 5).
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(p1.view.dora[i]);
            if (ind >= 0) {
                ++k.dora_count;
                const int iface = tile_face(ind);
                ++k.dora_ind_cnt[iface];
                ++p1.u_hist.pub_cnt[iface];
                ++k.dora_mult[dora_of_indicator(iface)];
                if (is_red_tile_id(ind)) {
                    k.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(iface / 9));
                }
            }
        }
    }
    __syncwarp();

    // Resolve each meld's called-tile river match (16 lanes in parallel).
    if (lane < kPlayers * kMaxMelds) {
        const u8 mf = post.meld_flags[lane];
        if ((mf & 1U) == 0U) {
            const bool kakan = (mf & 32U) != 0U;
            const u8 call_p =
                (kakan && post.kakan_pos[lane] > 0U) ? post.kakan_pos[lane] : post.crea_pos[lane];
            post.meld_call[lane] = call_p;
            const bool ankan = (mf & 16U) != 0U;
            if (!ankan) {
                const int seat = lane >> 2;
                const int src = static_cast<int>(post.meld_src[lane]);
                const int src_abs = (seat + src) & 3;
                const bool chi = (mf & 2U) != 0U;
                const bool pon = (mf & 4U) != 0U;
                const bool okan = (mf & 8U) != 0U;
                const bool tred = (mf & 128U) != 0U;
                const int mt = static_cast<int>(post.meld_target[lane]);
                const int target_tile = tred ? red_tile(mt) : mt;
                const int exp_t = chi ? (3 + static_cast<int>(post.meld_chi_idx[lane]))
                                      : ((pon || kakan) ? 1 : (okan ? 2 : 0));
                int best_slot = -1;
                int best_pos = 0;
                const int dcnt = static_cast<int>(k.discard_counts[src_abs]);
                for (int rs = 0; rs < dcnt && rs < kMaxRiverTiles; ++rs) {
                    const u16 e = p1.view.river[src_abs * kMaxRiverTiles + rs];
                    if (e == kEmptyRiver || (e & kRiverGrayBit) == 0U) {
                        continue;
                    }
                    const int rt = static_cast<int>(e & kRiverTileMask);
                    const int rtype = static_cast<int>((e >> kRiverMeldTypeShift) & 7U);
                    const int pos =
                        static_cast<int>(post.discard_pos[src_abs * kMaxRiverTiles + rs]);
                    const bool ok = kakan ? (tile_face(rt) == mt) : (rt == target_tile);
                    if (ok && rtype == exp_t && pos > 0 &&
                        (call_p == 0U || pos < static_cast<int>(call_p)) && pos > best_pos) {
                        best_pos = pos;
                        best_slot = rs;
                    }
                }
                if (best_slot >= 0) {
                    const u16 e = p1.view.river[src_abs * kMaxRiverTiles + best_slot];
                    post.meld_called_drawn[lane] = ((e & kRiverTsumogiriBit) != 0U) ? 1U : 0U;
                }
            }
        }
    }
    __syncwarp();

    // River scan per seat (4 lanes) + genbutsu (4 lanes) — BEFORE skipping gray tiles!
    if (lane < kPlayers) {
        const int seat = lane;
        const int dcnt = static_cast<int>(k.discard_counts[seat]);
        u64 own_m = 0ULL;
        u8 pred_mask = 0U;
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            const u16 e = p1.view.river[seat * kMaxRiverTiles + s];
            if (e == kEmptyRiver) {
                continue;
            }
            const int tile = static_cast<int>(e & kRiverTileMask);
            const int f = tile_face(tile);
            if (f < 0 || f >= kTileTypes) {
                continue;
            }
            const bool rii = (e & kRiverRiichiBit) != 0U;
            const bool gray = (e & kRiverGrayBit) != 0U;
            const bool ts = (e & kRiverTsumogiriBit) != 0U;
            own_m |= 1ULL << static_cast<u32>(f);
            k.last_disc_slot[seat][f] = static_cast<u8>(s);
            if (!ts) {
                ++k.tedashi_cnt[seat];
                k.last_ted_slot[seat][f] = static_cast<u8>(s);
                k.last_tedashi_face[seat] = static_cast<i8>(f);
            }
            ++k.suit_disc_cnt[seat][f >= 27 ? 3 : f / 9];
            if (rii) {
                k.riichi_disc_slot[seat] = static_cast<i8>(s);
                post.riichi_disc_pos[seat] = post.discard_pos[seat * kMaxRiverTiles + s];
                k.riichi_decl_face[seat] = static_cast<i8>(f);
                if (gray) {
                    k.seat_flags[seat] |= 1U;
                }
            }
            if (gray || !is_terminal_or_honor(f)) {
                k.seat_flags[seat] &= static_cast<u8>(~8U);
            }
            if (s == dcnt - 1) {
                if (!ts) {
                    k.seat_flags[seat] |= 2U;
                }
                if (k.dora_mult[f] > 0U || is_red_tile_id(tile)) {
                    k.seat_flags[seat] |= 4U;
                }
            }
            if (!gray) {
                atomicAdd(&p1.u_hist.pub_cnt[f], 1U);
                if (is_red_tile_id(tile)) {
                    pred_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                }
            }
        }
        k.own_disc_mask[seat] = own_m;
        post.river_pub_red[seat] = pred_mask;
    }
    __syncwarp();

    // Post-riichi genbutsu + meld aggregation (lane 0 for 16 melds & rank order — < 60 ops!).
    if (lane < kPlayers) {
        const int opp = lane;
        u64 g = k.own_disc_mask[opp];
        const bool r_or_d =
            (((k.flags0 >> static_cast<u32>(opp)) | (k.flags0 >> static_cast<u32>(4 + opp))) &
             1U) != 0U;
        const int rpos = static_cast<int>(post.riichi_disc_pos[opp]);
        if (r_or_d && rpos > 0) {
            for (int p = 0; p < kPlayers; ++p) {
                const int dcnt = static_cast<int>(k.discard_counts[p]);
                for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
                    if (static_cast<int>(post.discard_pos[p * kMaxRiverTiles + s]) > rpos) {
                        const u16 e = p1.view.river[p * kMaxRiverTiles + s];
                        if (e != kEmptyRiver) {
                            const int f = tile_face(static_cast<int>(e & kRiverTileMask));
                            if (f >= 0 && f < kTileTypes) {
                                g |= 1ULL << static_cast<u32>(f);
                            }
                        }
                    }
                }
            }
        }
        k.genbutsu[opp] = g;
    }
    if (lane == 0) {
        for (int p = 0; p < kPlayers; ++p) {
            k.pub_red_mask |= post.river_pub_red[p];
        }
        const int rw = (static_cast<int>(k.round) / 4) % 4;
        for (int seat = 0; seat < kPlayers; ++seat) {
            int open_cnt = 0;
            bool all_simple = true;
            u32 suit_m = 0U;
            for (int slot = 0; slot < kMaxMelds; ++slot) {
                const int idx = seat * 4 + slot;
                const u8 mf = post.meld_flags[idx];
                if ((mf & 1U) != 0U) {
                    continue;
                }
                const bool chi = (mf & 2U) != 0U;
                const bool pon = (mf & 4U) != 0U;
                const bool okan = (mf & 8U) != 0U;
                const bool ankan = (mf & 16U) != 0U;
                const bool kakan = (mf & 32U) != 0U;
                const bool cred = (mf & 64U) != 0U;
                const bool tred = (mf & 128U) != 0U;
                const int mt = static_cast<int>(post.meld_target[idx]);
                const int mlow = static_cast<int>(post.meld_low[idx]);
                const int cidx = static_cast<int>(post.meld_chi_idx[idx]);
                const int cnt = (chi || pon) ? 3 : 4;
                const int src_abs =
                    ankan ? kAbsentSeat : ((seat + static_cast<int>(post.meld_src[idx])) & 3);
                const u8 call_p = post.meld_call[idx];
                const bool c_drawn = post.meld_called_drawn[idx] != 0U;
                k.ankan_cnt[seat] += ankan ? 1U : 0U;
                open_cnt += ankan ? 0 : 1;
                if (!chi && mt >= 27) {
                    const int w = mt - 27;
                    if (mt >= 31 || w == rw || w == static_cast<int>(k.seat_wind[seat])) {
                        k.seat_flags[seat] |= 32U;
                    }
                }
                for (int ts = 0; ts < cnt; ++ts) {
                    const int f = chi ? (mlow + ts) : mt;
                    if (f < 0 || f >= kTileTypes) {
                        continue;
                    }
                    ++p1.u_hist.pub_cnt[f];
                    k.meld_cnt_packed[f] =
                        static_cast<u16>(k.meld_cnt_packed[f] + (1U << static_cast<u32>(seat * 3)));
                    k.doras_owned[seat] = static_cast<u8>(k.doras_owned[seat] + k.dora_mult[f]);
                    const bool rslot = chi ? is_five_face(f) : (ankan || tred ? ts == 0 : ts == 1);
                    if (cred && rslot) {
                        if (f < 27) {
                            k.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                        }
                        ++k.doras_owned[seat];
                        ++k.aka_owned[seat];
                    }
                    u16 ff = static_cast<u16>(chi ? 1U : (pon ? 2U : ((okan || kakan) ? 4U : 8U)));
                    const bool is_called = chi ? (ts == cidx) : (!ankan && ts == 0);
                    if (is_called) {
                        ff |= 16U;
                        if (c_drawn) {
                            ff |= 32U;
                        }
                        if (src_abs < kPlayers) {
                            ff |= static_cast<u16>(1U << static_cast<u32>(6 + src_abs));
                        }
                    }
                    k.meld_face_flags[f] |= ff;
                    if (call_p > k.meld_max_call_pos[f]) {
                        k.meld_max_call_pos[f] = call_p;
                    }
                    if (!ankan) {
                        all_simple = all_simple && is_tanyao_tile(f);
                        if (f < 27) {
                            suit_m |= 1U << static_cast<u32>(f / 9);
                        }
                    }
                }
            }
            if (open_cnt > 0 && all_simple) {
                k.seat_flags[seat] |= 16U;
            }
            if (open_cnt > 0 && suit_m != 0U && (suit_m & (suit_m - 1U)) == 0U) {
                k.seat_flags[seat] |= 64U;
            }
        }
        // Rank order (Kamicha init_wind tie-break).
        for (int i = 0; i < kPlayers; ++i) {
            k.order[i] = static_cast<u8>(i);
        }
        for (int i = 1; i < kPlayers; ++i) {
            const u8 key = k.order[i];
            int j = i - 1;
            while (j >= 0) {
                const u8 pr = k.order[j];
                const bool bef = k.score[key] > k.score[pr] ||
                    (k.score[key] == k.score[pr] && k.init_wind[key] < k.init_wind[pr]);
                if (!bef) {
                    break;
                }
                k.order[j + 1] = pr;
                --j;
            }
            k.order[j + 1] = key;
        }
        for (int r = 0; r < kPlayers; ++r) {
            k.rank_of[k.order[r]] = static_cast<u8>(r + 1);
        }
    }
    __syncwarp();

    // Finalize tiles_seen, doras_seen, actor doras_owned, genbutsu_in_hand.
    const bool pub_v = (k.flags & kKfPubView) != 0U;
    int d_seen_part = 0;
    int a_dora_part = 0;
    int gh0 = 0, gh1 = 0, gh2 = 0, gh3 = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int hc = pub_v ? 0 : static_cast<int>(k.hand[f]);
        const int seen = hc + static_cast<int>(p1.u_hist.pub_cnt[f]);
        const int cl = seen > 4 ? 4 : seen;
        k.tiles_seen[f] = static_cast<u8>(cl);
        d_seen_part += cl * static_cast<int>(k.dora_mult[f]);
        a_dora_part += hc * static_cast<int>(k.dora_mult[f]);
        const u64 bit = 1ULL << static_cast<u32>(f);
        gh0 += (k.genbutsu[0] & bit) != 0ULL ? hc : 0;
        gh1 += (k.genbutsu[1] & bit) != 0ULL ? hc : 0;
        gh2 += (k.genbutsu[2] & bit) != 0ULL ? hc : 0;
        gh3 += (k.genbutsu[3] & bit) != 0ULL ? hc : 0;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        d_seen_part += __shfl_xor_sync(fast::kFullWarp, d_seen_part, off);
        a_dora_part += __shfl_xor_sync(fast::kFullWarp, a_dora_part, off);
        gh0 += __shfl_xor_sync(fast::kFullWarp, gh0, off);
        gh1 += __shfl_xor_sync(fast::kFullWarp, gh1, off);
        gh2 += __shfl_xor_sync(fast::kFullWarp, gh2, off);
        gh3 += __shfl_xor_sync(fast::kFullWarp, gh3, off);
    }
    if (lane == 0) {
        const u32 own_rm = pub_v ? 0U : static_cast<u32>(k.own_red_mask);
        const int r_seen = __popc(own_rm | static_cast<u32>(k.pub_red_mask));
        const int r_own = __popc(own_rm);
        k.doras_seen = static_cast<u8>(d_seen_part + r_seen);
        k.doras_owned[k.cur] =
            static_cast<u8>(static_cast<int>(k.doras_owned[k.cur]) + a_dora_part + r_own);
        k.aka_owned[k.cur] = static_cast<u8>(static_cast<int>(k.aka_owned[k.cur]) + r_own);
        k.genbutsu_in_hand[0] = static_cast<u8>(gh0);
        k.genbutsu_in_hand[1] = static_cast<u8>(gh1);
        k.genbutsu_in_hand[2] = static_cast<u8>(gh2);
        k.genbutsu_in_hand[3] = static_cast<u8>(gh3);
    }
    __syncwarp();  // Phase 1 finished; union switches to Phase 2!

    const ShantenOutV71& sh = shanten_in[game];
    // Build v7.1 legal action bitmask (128 bits: 0..86 without 72 + fused 87..124).
    const bool active = (k.flags & kKfActive) != 0U;
    const bool expand_rii = active && kept_legal_v71(k, kActionRiichi);
    const u32 m0 = k.legal[0];
    const u32 m1 = k.legal[1];
    const u32 m2 = (k.legal[2] & 0x7FFFFFU) & ~(1U << static_cast<u32>(kActionRiichi - 64));
    u32 r0 = 0U;  // fused 87..118 (t37 = 0..31)
    u32 r1 = 0U;  // fused 119..124 (t37 = 32..36, 124=tsumo)
    if (expand_rii) {
        const int t0 = lane;
        const bool ok0 = kept_legal_v71(k, t0) &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t0))) & 1ULL) != 0ULL;
        r0 = __ballot_sync(fast::kFullWarp, ok0);
        bool ok1 = false;
        if (lane < 5) {
            const int t37 = 32 + lane;
            ok1 = kept_legal_v71(k, t37) &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL;
        } else if (lane == 5) {
            const int ld = static_cast<int>(k.last_draw);
            ok1 = kept_legal_v71(k, kActionTsumogiri) && ld >= 0 && ld < kTileTypesWithRed &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL;
        }
        r1 = __ballot_sync(fast::kFullWarp, ok1);
    }
    if (lane == 0 && !pub_v && ((r0 | r1) != 0U)) {
        k.rule_bits |= 32U;
    }
    __syncwarp();

    if constexpr (kCompact) {
        if (lane == 0) {
            const u32 lcnt =
                static_cast<u32>(__popc(m0) + __popc(m1) + __popc(m2) + __popc(r0) + __popc(r1));
            const u32 dec_idx = atomicAdd(archive.d_dec_cursor, 1U);
            const u32 act_off = atomicAdd(archive.d_act_cursor, lcnt);
            if (archive.d_turn_active != nullptr) {
                atomicAdd(archive.d_turn_active, 1U);
            }
            ws.u.p2.comp_dec_idx = dec_idx;
            ws.u.p2.comp_act_off = act_off;
            ws.u.p2.comp_legal_cnt = lcnt;
            if (archive.turn_dec_map != nullptr) {
                archive.turn_dec_map[game] =
                    (dec_idx < archive.cap_dec && act_off + lcnt <= archive.cap_act)
                    ? static_cast<std::int32_t>(dec_idx)
                    : -1;
            }
            if (dec_idx < archive.cap_dec && act_off + lcnt <= archive.cap_act) {
                archive.offsets[dec_idx] = act_off;
                archive.legal_count[dec_idx] = static_cast<u8>(lcnt);
                if (archive.slot != nullptr) {
                    archive.slot[dec_idx] = static_cast<u16>(game);
                }
                if (archive.seat != nullptr) {
                    archive.seat[dec_idx] = static_cast<u8>(k.cur);
                }
                if (archive.round_id != nullptr) {
                    archive.round_id[dec_idx] = static_cast<u8>(k.round);
                }
                if (archive.step_flags != nullptr) {
                    const u8 rstart = (k.cur_step == 0U) ? 1U : 0U;
                    const u8 rdecl =
                        (((k.flags0 >> static_cast<u32>(4 + k.cur)) & 1U) != 0U) ? 2U : 0U;
                    const u32 r_any = (k.flags0 | (k.flags0 >> 4U)) & 0xFU;
                    const u8 opp_r = ((r_any & ~(1U << static_cast<u32>(k.cur))) != 0U) ? 4U : 0U;
                    archive.step_flags[dec_idx] = static_cast<u8>(rstart | rdecl | opp_r);
                }
            }
        }
        __syncwarp();
        if (ws.u.p2.comp_dec_idx >= archive.cap_dec ||
            ws.u.p2.comp_act_off + ws.u.p2.comp_legal_cnt > archive.cap_act) {
            return;
        }
    }

    // Phase 2: 8x33 SMEM staging for [39, 64] BF16 token writeout (312 x uint4).
    auto* tok_dst = reinterpret_cast<uint4*>(
        (kCompact ? archive.tokens : dense.tokens_bf16) +
        static_cast<std::size_t>(kCompact ? ws.u.p2.comp_dec_idx : static_cast<u32>(game)) *
            static_cast<std::size_t>(kTokenFloatsV71)
    );
#pragma unroll 1
    for (int base = 0; base < 32; base += 8) {
        const int r = lane >> 2;
        const int q = lane & 3;
        encode_tile_quarter(k, sh, base + r, q, reinterpret_cast<u16*>(ws.u.p2.tok_u32[r]));
        __syncwarp();
        for (int i = lane; i < 64; i += 32) {
            const int row = i >> 3;
            const int c = (i & 7) * 4;
            __stcs(
                &tok_dst[base * 8 + i],
                make_uint4(
                    ws.u.p2.tok_u32[row][c + 0],
                    ws.u.p2.tok_u32[row][c + 1],
                    ws.u.p2.tok_u32[row][c + 2],
                    ws.u.p2.tok_u32[row][c + 3]
                )
            );
        }
        __syncwarp();
    }
    if (lane < 8) {
        const int r = lane >> 2;
        encode_tile_quarter(k, sh, 32 + r, lane & 3, reinterpret_cast<u16*>(ws.u.p2.tok_u32[r]));
    } else if (lane < 24) {
        const int t = lane - 8;
        const int rel = t >> 2;
        encode_seat_quarter(k, rel, t & 3, reinterpret_cast<u16*>(ws.u.p2.tok_u32[2 + rel]));
    } else if (lane < 28) {
        encode_match_quarter(k, sh, lane - 24, reinterpret_cast<u16*>(ws.u.p2.tok_u32[6]));
    }
    __syncwarp();
    for (int i = lane; i < 56; i += 32) {
        const int row = i >> 3;
        const int c = (i & 7) * 4;
        __stcs(
            &tok_dst[256 + i],
            make_uint4(
                ws.u.p2.tok_u32[row][c + 0],
                ws.u.p2.tok_u32[row][c + 1],
                ws.u.p2.tok_u32[row][c + 2],
                ws.u.p2.tok_u32[row][c + 3]
            )
        );
    }
    __syncwarp();

    // Phase 3: v7.1 action descriptors (compact CSR or dense [125, 16] i8).
    if constexpr (kCompact) {
        auto* sh_leg = reinterpret_cast<u8*>(ws.u.p2.tok_u32);
        const u32 c0 = static_cast<u32>(__popc(m0));
        const u32 c1 = static_cast<u32>(__popc(m1));
        const u32 c2 = static_cast<u32>(__popc(m2));
        const u32 c3 = static_cast<u32>(__popc(r0));
        if (((m0 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[__popc(m0 & lt_mask)] = static_cast<u8>(lane);
        }
        if (((m1 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[c0 + static_cast<u32>(__popc(m1 & lt_mask))] = static_cast<u8>(32 + lane);
        }
        if (lane < (kMaxActions - 64) && (((m2 >> static_cast<u32>(lane)) & 1U) != 0U)) {
            sh_leg[c0 + c1 + static_cast<u32>(__popc(m2 & lt_mask))] = static_cast<u8>(64 + lane);
        }
        if (((r0 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[c0 + c1 + c2 + static_cast<u32>(__popc(r0 & lt_mask))] =
                static_cast<u8>(kActionRiichiDiscardFirst + lane);
        }
        if (lane < 6 && (((r1 >> static_cast<u32>(lane)) & 1U) != 0U)) {
            sh_leg[c0 + c1 + c2 + c3 + static_cast<u32>(__popc(r1 & lt_mask))] =
                static_cast<u8>(kActionRiichiDiscardFirst + 32 + lane);
        }
        __syncwarp();
        auto* dst_u4 = reinterpret_cast<uint4*>(
            archive.desc_i8 + static_cast<std::size_t>(ws.u.p2.comp_act_off) * 16U
        );
        u64 touched = (1ULL << 34U) | (1ULL << 38U);
        for (u32 idx = static_cast<u32>(lane); idx < ws.u.p2.comp_legal_cnt; idx += 32U) {
            dst_u4[idx] = encode_v71_desc_u4(k, static_cast<int>(sh_leg[idx]), touched);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            touched |= __shfl_xor_sync(fast::kFullWarp, touched, off);
        }
        if (lane == 0 && archive.max_readout != nullptr) {
            archive.max_readout[ws.u.p2.comp_dec_idx] = static_cast<u8>(__popcll(touched));
        }
    } else if (dense.desc_i8 != nullptr) {
        auto* dst_u4 = reinterpret_cast<uint4*>(
            dense.desc_i8 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kActionDescriptorIntsV71)
        );
        const uint4 ill = make_uint4(0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU);
        u64 dummy = 0ULL;
        for (int act = lane; act < kNumActionsV71; act += 32) {
            bool leg = false;
            if (act < 32) {
                leg = ((m0 >> static_cast<u32>(act)) & 1U) != 0U;
            } else if (act < 64) {
                leg = ((m1 >> static_cast<u32>(act - 32)) & 1U) != 0U;
            } else if (act < kMaxActions) {
                leg = ((m2 >> static_cast<u32>(act - 64)) & 1U) != 0U;
            } else if (act < kActionRiichiDiscardFirst + 32) {
                leg = ((r0 >> static_cast<u32>(act - kActionRiichiDiscardFirst)) & 1U) != 0U;
            } else {
                leg = ((r1 >> static_cast<u32>(act - kActionRiichiDiscardFirst - 32)) & 1U) != 0U;
            }
            dst_u4[act] = leg ? encode_v71_desc_u4(k, act, dummy) : ill;
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-spill warp-cooperative 160-float privileged + B1/B2a/B2b extractor.
// ---------------------------------------------------------------------------
struct alignas(16) PrivWarpScratch {
    u32 hw[fast::kHotWords];
    u32 pub_cnt[kTileTypes];
    u32 dora_mult[kTileTypes];
    u32 ura_mult[kTileTypes];
    u32 meld_ura[kPlayers];
    u32 pub_red_mask;
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red[kPlayers];
    u64 cw[kPlayers];
    int actor;
    int ura_cnt;
    int last_player;
    u8 kan_declared;
    u8 pad[3];
};

template <bool kFromFast>
__global__ __launch_bounds__(kCoreBlockThreads, 4) void extract_v71_priv_and_belief_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    Tables tables,
    PrivBeliefV71Views views,
    int games
) {
    using namespace v71_detail;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kCoreWarpsPerBlock + warp;
    if (game >= games) {
        return;
    }
    __shared__ alignas(16) unsigned char raw_smem[kCoreWarpsPerBlock * sizeof(PrivWarpScratch)];
    auto& ws = *reinterpret_cast<PrivWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(PrivWarpScratch)
    );
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.pub_cnt[f] = 0U;
        ws.dora_mult[f] = 0U;
        ws.ura_mult[f] = 0U;
    }
    if (lane < kPlayers) {
        ws.meld_ura[lane] = 0U;
    }
    if (lane == 0) {
        ws.pub_red_mask = 0U;
        ws.ura_cnt = 0;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        const u32 base = fast::aosoa_idx(game, fast::kHotWords, 0);
        ws.hw[lane] = batch.hot[base + (static_cast<u32>(lane) << 5U)];
        if (lane < fast::kHotWords - 32) {
            ws.hw[32 + lane] = batch.hot[base + (static_cast<u32>(32 + lane) << 5U)];
        }
        __syncwarp();
        const u32 dmeta = ws.hw[fast::kDiscAndMeta];
        const u32 hi = ws.hw[fast::kHiMasksAndYaku];
        if (lane == 0) {
            const u32 f1 = ws.hw[fast::kFlags1];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
            ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
        }
        if (lane < kPlayers) {
            const u32 hz = ws.hw[fast::kHandZ0 + lane];
            ws.hand_red[lane] = static_cast<u8>(__popc((hz >> 21U) & 7U));
            ws.cw[lane] = static_cast<u64>(ws.hw[fast::kCanWinLo0 + lane]) |
                (static_cast<u64>((hi >> static_cast<u32>(lane * 2)) & 3U) << 32U);
        }
        for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
            const int p = i / kTileTypes;
            const int f = i - p * kTileTypes;
            const int g = f >= 27 ? 3 : f / 9;
            ws.hand[p][f] =
                static_cast<u8>((ws.hw[g * 4 + p] >> static_cast<u32>((f - g * 9) * 3)) & 7U);
        }
        if (lane < kMaxDoraIndicators) {
            const int ind = static_cast<int>(batch.cold[game].dora_indicators[lane]);
            if (ind >= 0) {
                const int f = to_tile_type(ind);
                atomicAdd(&ws.pub_cnt[f], 1U);
                atomicAdd(&ws.dora_mult[dora_of_indicator(f)], 1U);
                if (is_red_tile(ind)) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
            const int ura = static_cast<int>(batch.cold[game].ura_dora_indicators[lane]);
            if (ura >= 0) {
                atomicAdd(&ws.ura_cnt, 1);
                atomicAdd(&ws.ura_mult[dora_of_indicator(to_tile_type(ura))], 1U);
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU)) {
                const u16 e = batch.river[fast::aosoa_idx(game, kPlayers * kMaxRiverTiles, i)];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    const int f = to_tile_type(t);
                    atomicAdd(&ws.pub_cnt[f], 1U);
                    if (is_red_tile(t)) {
                        atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                    }
                }
            }
        }
        __syncwarp();
        if (lane < kPlayers * kMaxMelds) {
            const u16 w = batch.melds[fast::aosoa_idx(game, kPlayers * kMaxMelds, lane)];
            if (w != kEmptyMeld) {
                const int p = lane >> 2;
                const int tgt = meld_target_type(w);
                if (meld_is_chi(w)) {
                    const int lo = clamp_int(tgt - chi_index(meld_action(w)), 0, 31);
                    atomicAdd(&ws.pub_cnt[lo], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 1], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 2], 1U);
                    atomicAdd(
                        &ws.meld_ura[p],
                        ws.ura_mult[lo] + ws.ura_mult[lo + 1] + ws.ura_mult[lo + 2]
                    );
                } else {
                    const u32 c = meld_is_kan(w) ? 4U : 3U;
                    atomicAdd(&ws.pub_cnt[tgt], c);
                    atomicAdd(&ws.meld_ura[p], c * ws.ura_mult[tgt]);
                }
                if (meld_contains_red(w) && tgt < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    } else {
        const State& st = states[game];
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.kan_declared = st.round.kan_declared != 0 ? 1U : 0U;
        }
        if (lane < kPlayers) {
            ws.hand_red[lane] = static_cast<u8>(
                st.players.hand_with_red[lane][34] + st.players.hand_with_red[lane][35] +
                st.players.hand_with_red[lane][36]
            );
            u64 cm = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (st.players.can_win[lane][f]) {
                    cm |= 1ULL << static_cast<u32>(f);
                }
            }
            ws.cw[lane] = cm;
        }
        for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
            ws.hand[i / kTileTypes][i % kTileTypes] =
                static_cast<u8>(st.players.hand[i / kTileTypes][i % kTileTypes]);
        }
        if (lane < kMaxDoraIndicators) {
            const int ind = static_cast<int>(st.round.dora_indicators[lane]);
            if (ind >= 0) {
                const int f = to_tile_type(ind);
                atomicAdd(&ws.pub_cnt[f], 1U);
                atomicAdd(&ws.dora_mult[dora_of_indicator(f)], 1U);
                if (is_red_tile(ind)) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
            const int ura = static_cast<int>(st.round.ura_dora_indicators[lane]);
            if (ura >= 0) {
                atomicAdd(&ws.ura_cnt, 1);
                atomicAdd(&ws.ura_mult[dora_of_indicator(to_tile_type(ura))], 1U);
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>(st.players.discard_counts[p])) {
                const u16 e = st.players.river[p][s];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    const int f = to_tile_type(t);
                    atomicAdd(&ws.pub_cnt[f], 1U);
                    if (is_red_tile(t)) {
                        atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                    }
                }
            }
        }
        __syncwarp();
        if (lane < kPlayers * kMaxMelds) {
            const u16 w = st.players.melds[lane >> 2][lane & 3];
            if (w != kEmptyMeld) {
                const int p = lane >> 2;
                const int tgt = meld_target_type(w);
                if (meld_is_chi(w)) {
                    const int lo = clamp_int(tgt - chi_index(meld_action(w)), 0, 31);
                    atomicAdd(&ws.pub_cnt[lo], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 1], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 2], 1U);
                    atomicAdd(
                        &ws.meld_ura[p],
                        ws.ura_mult[lo] + ws.ura_mult[lo + 1] + ws.ura_mult[lo + 2]
                    );
                } else {
                    const u32 c = meld_is_kan(w) ? 4U : 3U;
                    atomicAdd(&ws.pub_cnt[tgt], c);
                    atomicAdd(&ws.meld_ura[p], c * ws.ura_mult[tgt]);
                }
                if (meld_contains_red(w) && tgt < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }
    __syncwarp();

    // Refresh kan declarer's waits during Chankan (`kan_declared != 0`): at least 1 meld exists.
    if (lane == 0 && ws.kan_declared != 0U && ws.last_player >= 0 && ws.last_player < kPlayers &&
        ws.last_player != ws.actor) {
        const int lp = ws.last_player;
        if constexpr (kFromFast) {
            ws.cw[lp] = fast::fast_can_win_mask(
                tables,
                ws.hw[0 * 4 + lp],
                ws.hw[1 * 4 + lp],
                ws.hw[2 * 4 + lp],
                ws.hw[3 * 4 + lp]
            );
        } else {
            u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
            u32 sm = 0U, sp = 0U, ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm = static_cast<u32>(ws.hand[lp][r]);
                const u32 cp = static_cast<u32>(ws.hand[lp][9 + r]);
                const u32 cs = static_cast<u32>(ws.hand[lp][18 + r]);
                hm |= cm << static_cast<u32>(r * 3);
                hp |= cp << static_cast<u32>(r * 3);
                hs |= cs << static_cast<u32>(r * 3);
                sm += cm;
                sp += cp;
                ss += cs;
            }
            for (int h = 0; h < 7; ++h) {
                hz |= static_cast<u32>(ws.hand[lp][27 + h]) << static_cast<u32>(h * 3);
            }
            ws.cw[lp] = fast::fast_can_win_mask(
                tables,
                hm | (sm << 27U),
                hp | (sp << 27U),
                hs | (ss << 27U),
                hz
            );
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (views.b1_owner_u8 != nullptr) {
        u8* dst = views.b1_owner_u8 + static_cast<std::size_t>(game) * kTileTypes;
        for (int f = lane; f < kTileTypes; f += 32) {
            const int seen = clamp_int(
                static_cast<int>(ws.hand[actor][f]) + static_cast<int>(ws.pub_cnt[f]),
                0,
                4
            );
            if (seen >= 4) {
                dst[f] = 255U;
            } else {
                const int c1 = static_cast<int>(ws.hand[(actor + 1) & 3][f]);
                const int c2 = static_cast<int>(ws.hand[(actor + 2) & 3][f]);
                const int c3 = static_cast<int>(ws.hand[(actor + 3) & 3][f]);
                if (c1 == 0 && c2 == 0 && c3 == 0) {
                    dst[f] = 0U;
                } else {
                    u8 best = 1U;
                    int bc = c1;
                    if (c2 > bc) {
                        best = 2U;
                        bc = c2;
                    }
                    if (c3 > bc) {
                        best = 3U;
                    }
                    dst[f] = best;
                }
            }
        }
    }
    if (lane < 3) {
        const int opp = (actor + 1 + lane) & 3;
        const u64 wm = ws.cw[opp];
        if (views.b2a_tenpai_u8 != nullptr) {
            views.b2a_tenpai_u8
                [static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(lane)] =
                wm != 0ULL ? 1U : 0U;
        }
        if (views.b2b_waits_u64 != nullptr) {
            views.b2b_waits_u64
                [static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(lane)] = wm;
        }
    }
    if (views.priv_f32 != nullptr) {
        float* dst = views.priv_f32 + static_cast<std::size_t>(game) * kPrivFeatDimV71;
        for (int f = lane; f < kTileTypes; f += 32) {
            const int c0 = static_cast<int>(ws.hand[actor][f]);
            const int c1 = static_cast<int>(ws.hand[(actor + 1) & 3][f]);
            const int c2 = static_cast<int>(ws.hand[(actor + 2) & 3][f]);
            const int c3 = static_cast<int>(ws.hand[(actor + 3) & 3][f]);
            dst[0 * kTileTypes + f] = static_cast<float>(c1) * 0.25F;
            dst[1 * kTileTypes + f] = static_cast<float>(c2) * 0.25F;
            dst[2 * kTileTypes + f] = static_cast<float>(c3) * 0.25F;
            const int rem =
                clamp_int(4 - (c0 + c1 + c2 + c3) - static_cast<int>(ws.pub_cnt[f]), 0, 4);
            dst[102 + f] = static_cast<float>(rem) * 0.25F;
        }
        if (lane < kPlayers) {
            const int seat = (actor + lane) & 3;
            int uh = static_cast<int>(ws.meld_ura[seat]);
            for (int f = 0; f < kTileTypes; ++f) {
                uh += static_cast<int>(ws.hand[seat][f]) * static_cast<int>(ws.ura_mult[f]);
            }
            dst[136 + lane] = fmin_f32(2.0F, static_cast<float>(uh) * 0.125F);
        }
        if (lane == 0) {
            dst[140] = fdiv_exact(static_cast<float>(ws.ura_cnt), 5.0F);
            const int all_hr = static_cast<int>(ws.hand_red[0]) + static_cast<int>(ws.hand_red[1]) +
                static_cast<int>(ws.hand_red[2]) + static_cast<int>(ws.hand_red[3]);
            const int wred = clamp_int(3 - all_hr - __popc(ws.pub_red_mask & 7U), 0, 3);
            dst[159] = fdiv_exact(static_cast<float>(wred), 3.0F);
        }
        if (lane >= 1 && lane <= 3) {
            const int opp = (actor + lane) & 3;
            const int base = 141 + (lane - 1) * 6;
            int odora = 0;
            int lw = 0;
            int di = 0;
            const u64 wm = ws.cw[opp];
            for (int f = 0; f < kTileTypes; ++f) {
                odora += static_cast<int>(ws.hand[opp][f]) * static_cast<int>(ws.dora_mult[f]);
                if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    const int seen = clamp_int(
                        static_cast<int>(ws.hand[actor][f]) + static_cast<int>(ws.pub_cnt[f]),
                        0,
                        4
                    );
                    lw += 4 - seen;
                    di += static_cast<int>(ws.hand[actor][f]);
                }
            }
            bool fur = false;
            if constexpr (kFromFast) {
                const u32 f0 = ws.hw[fast::kFlags0];
                fur = (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) &
                       1U) != 0U;
            } else {
                fur = is_furiten(states[game].players, opp);
            }
            dst[base + 0] = fdiv_exact(static_cast<float>(ws.hand_red[opp]), 3.0F);
            dst[base + 1] = fmin_f32(2.0F, static_cast<float>(odora) * 0.125F);
            dst[base + 2] = wm != 0ULL ? 1.0F : 0.0F;
            dst[base + 3] = fmin_f32(1.5F, static_cast<float>(lw) * (1.0F / 16.0F));
            dst[base + 4] = fur ? 1.0F : 0.0F;
            dst[base + 5] = fdiv_exact(static_cast<float>(di), 14.0F);
        }
    }
}

}  // namespace

void launch_packet_v71_core_compact_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const CompactArchiveViews& archive,
    const RuleConfig& rules,
    const u8* public_view_mask,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreFastLoader, true>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreFastLoader{batch},
            shanten_in,
            archive,
            PacketV71DenseViews{},
            rules,
            public_view_mask,
            batch.games
        );
}

void launch_packet_v71_core_dense_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreFastLoader, false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreFastLoader{batch},
            shanten_in,
            CompactArchiveViews{},
            views,
            rules,
            views.public_view_mask,
            batch.games
        );
}

void launch_packet_v71_core_dense_state(
    const State* states,
    int games,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreStateLoader, false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreStateLoader{states},
            shanten_in,
            CompactArchiveViews{},
            views,
            rules,
            views.public_view_mask,
            games
        );
}

void launch_extract_v71_priv_and_belief_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    extract_v71_priv_and_belief_kernel<true>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            batch,
            nullptr,
            tables,
            views,
            batch.games
        );
}

void launch_extract_v71_priv_and_belief_state(
    const State* states,
    int games,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    extract_v71_priv_and_belief_kernel<false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            fast::DeviceBatch{},
            states,
            tables,
            views,
            games
        );
}

}  // namespace mahcu::cuda_detail
