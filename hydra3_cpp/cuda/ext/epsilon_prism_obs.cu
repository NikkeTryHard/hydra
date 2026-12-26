// Clean-room 100% GPU Epsilon-Prism v760 state/event tokenizer, ScoreLadder,
// suit canonicalizer, and parallel 7-nibble relational bias matrix builder.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace hydra3::ext::epsilon_detail {

using namespace mahcu;

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16_pre(float x) noexcept {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ int eps_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ int eps_dora_next(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31)
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

__device__ __forceinline__ bool eps_is_term_or_hon(int f34) noexcept {
    if (f34 >= 27)
        return true;
    const int r = f34 % 9;
    return (r == 0 || r == 8);
}

__device__ __forceinline__ bool eps_above(int sw, int aw, int sl, int al) noexcept {
    return (sw > sl) || (sw == sl && aw < al);
}

__device__ __forceinline__ int eps_score_ladder_grade(
    const i32 scores[4],
    const u8 abs_seat[4],
    int rel_dealer,
    int honba,
    int kyotaku,
    int winner,
    int loser,
    bool is_tsumo,
    bool loser_pays
) noexcept {
    if (eps_above(scores[winner], abs_seat[winner], scores[loser], abs_seat[loser])) {
        return 1;  // NOT_NEEDED
    }
    constexpr int kBases[12] = {240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000};
    const bool dwin = (winner == rel_dealer);
    for (int g = 0; g < 12; ++g) {
        const int base = kBases[g];
        const int ron = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * honba;
        const int tg =
            (dwin ? (3 * eps_ceil100(2 * base)) : (eps_ceil100(2 * base) + 2 * eps_ceil100(base))) +
            300 * honba;
        const int tl = eps_ceil100(base * ((dwin || loser == rel_dealer) ? 2 : 1)) + 100 * honba;
        const int win_d = (is_tsumo ? tg : ron) + 1000 * kyotaku;
        const int los_d = (!loser_pays) ? 0 : (is_tsumo ? tl : ron);
        if (eps_above(
                scores[winner] + win_d,
                abs_seat[winner],
                scores[loser] - los_d,
                abs_seat[loser]
            )) {
            return g + 2;
        }
    }
    return 14;  // UNREACHABLE
}

struct RawEv {
    u8 kind;  // 0=DISC, 1=CHI, 2=PON, 3=DMK, 4=ANKAN, 5=KAKAN
    u8 author;  // rel seat 0..3
    u8 tile;  // physical 0..33
    u8 flags;  // bit0=aka, bit1=tsumo, bit2=riichi_decl
    i8 called_by;
    i8 called_tile;
    i8 source;
    u8 aka_src;
    u8 disc_idx;
    i16 link_raw;
};

struct PubEv {
    u8 kind;  // 0..6 (6=DORA_INDICATOR)
    u8 author;
    u8 tile;
    u8 flags;
    i8 called_by;
    i8 called_tile;
    i8 source;
    u8 aka_src;
    u8 disc_idx;
    i16 link_pos;
};

struct ObsWorkSmem {
    RawEv raw[108];
    PubEv pub[kMaxEv];
    i16 raw_to_pos[108];
    i16 riichi_raw[4];
    i16 riichi_pos[4];
    i16 last_disc_pos[4];
    u8 disc_cnt[4];
    u8 meld_cnt_p[4];
    u8 kan_cnt_p[4];
    u8 open_yakuhai[4];
    u8 open_suit_mask[4];
    u8 open_has_term[4];
    u8 open_has_chi[4];
    u8 open_dora[4];
    u8 nagashi_ok[4];
    u8 menzen_p[4];
    u8 riichi_lvl[4];
    u8 pon_raw_idx[4][34];
    u8 pon_meld_slot[4][34];
    u8 pon_called_tile[4][34];
    i8 pon_src[4][34];
    u8 pon_aka_src[4][34];
    u8 ind_t37[5];
    u8 safety[4][34];
    u8 cur_wait[34];
    u8 cur_ukeire[34];
    int kan_raw[4];
    u8 kan_kind_list[4];
    u8 rii_pend[4];
    u64 riv[4];
    u64 aft_r[4];
    u64 cyc[4];
    u64 hand_k[3];
    u64 ind_k[3];
    int meld_f[3];
    int ev_f[3];
    int order[3];
    int ind_after[4];
    u8 fixed_self[34];
    EpsParsedState ps;
};

struct CompactArgs {
    fast::DeviceBatch batch;
    const u8* lane_mask;
    int* active_lanes;
    u32* active_count;
};

__global__ void __launch_bounds__(256, 4) eps_compact_active_kernel(CompactArgs a) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= a.batch.games)
        return;
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;
    if (a.lane_mask != nullptr && a.lane_mask[g] == 0U)
        return;
    const u32 slot = atomicAdd(a.active_count, 1U);
    a.active_lanes[slot] = g;
}

__device__ __forceinline__ int eps_tile_rel_23(int q, int k) noexcept {
    if (q == k)
        return 0;
    if (q < 27 && k < 27) {
        if (q / 9 == k / 9) {
            const int d = k - q;
            return (d < 0) ? (d + 9) : (d + 8);
        }
        return (q % 9 == k % 9) ? 17 : 18;
    }
    if (q < 27 || k < 27)
        return 22;
    if (q < 31 && k < 31)
        return 19;
    if (q >= 31 && k >= 31)
        return 20;
    return 21;
}

struct RelBuildArgs {
    const i32* rel_attr;  // [B, kMaxSeq, 9]
    const i32* ev_cnt;  // [B]
    i16* rel_codes;  // [B, kMaxSeq, kMaxSeq, 2]
    int B;
    int S;
};

// Grid: (B * S), Block: 160 -> 1 thread per key k in [0..S-1] for each (b, q)!
__global__ void __launch_bounds__(160, 4) eps_build_relations_kernel(RelBuildArgs a) {
    const int bq = static_cast<int>(blockIdx.x);
    if (bq >= a.B * a.S)
        return;
    const int b = bq / a.S;
    const int q = bq - b * a.S;
    const int k = static_cast<int>(threadIdx.x);
    if (k >= a.S)
        return;

    const i32* base = a.rel_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;
    const i32* aq = base + static_cast<std::size_t>(q) * 9U;
    const i32* ak = base + static_cast<std::size_t>(k) * 9U;

    const int tq = (q == 0) ? 0 : ((q < 5) ? 1 : ((q < kFixed) ? 2 : 3));
    const int tk = (k == 0) ? 0 : ((k < 5) ? 1 : ((k < kFixed) ? 2 : 3));

    const int s0 = 4 * tq + tk;
    int s1 = 0, s2 = 0;
    if (aq[0] > 0 && ak[0] > 0) {
        const int r = eps_tile_rel_23(aq[0] - 1, ak[0] - 1);
        if (r < 15)
            s1 = r + 1;
        else
            s2 = r - 14;
    }
    const int oq = aq[1], ok = ak[1];
    int s3 = 0;
    if (oq > 0 && ok > 0)
        s3 = 1 + ((ok - oq + 4) & 3);
    else if (oq == 0 && ok > 0)
        s3 = 4 + ok;
    else if (oq > 0 && ok == 0)
        s3 = 8 + oq;

    auto phase = [](int ev, int rk) -> int {
        return (rk > 0) ? (1 + ((ev >= rk) ? 1 : 0) + ((ev > rk) ? 1 : 0)) : 0;
    };
    int s4 = 0;
    if (tk == 3) {
        const int after_last = (aq[4] > 0 && ak[2] > aq[4]) ? 1 : 0;
        s4 = 1 + phase(ak[2], ak[3]) + 4 * after_last;
    } else if (tq == 3 && tk == 1) {
        s4 = 9 + phase(aq[2], ak[3]);
    }

    int s5 = 0;
    if (tq == 3 && tk == 3) {
        const int d = ak[2] - aq[2];
        const int mag = (d < 0) ? -d : d;
        const int stp = ((mag >= 1) ? 1 : 0) + ((mag >= 2) ? 1 : 0) + ((mag >= 4) ? 1 : 0) +
            ((mag >= 8) ? 1 : 0);
        const int sgn = (d > 0) ? 1 : ((d < 0) ? -1 : 0);
        s5 = 5 + sgn * stp;
    } else if (tq != 3 && tk == 3) {
        const int age = base[2] - ak[2];
        s5 = 10 + ((age >= 5) ? 1 : 0) + ((age >= 9) ? 1 : 0) + ((age >= 17) ? 1 : 0);
    }

    int s6 = 0;
    if (tq == 3 && tk == 3) {
        const bool fwd = (aq[5] > 0 && aq[5] == ak[2]);
        const bool bwd = (!fwd && ak[5] > 0 && ak[5] == aq[2]);
        s6 = (fwd ? 1 : 0) + (bwd ? 2 : 0);
    } else if (tq == 1 && tk == 2 && oq >= 2) {
        s6 = 3 + ak[6 + (oq - 2)];
    } else if (tq == 2 && tk == 1 && ok >= 2) {
        s6 = 7 + aq[6 + (ok - 2)];
    }

    const u16 w0 =
        static_cast<u16>((s0 & 0xF) | ((s1 & 0xF) << 4) | ((s2 & 0xF) << 8) | ((s3 & 0xF) << 12));
    const u16 w1 = static_cast<u16>((s4 & 0xF) | ((s5 & 0xF) << 4) | ((s6 & 0xF) << 8));
    const std::size_t off =
        ((static_cast<std::size_t>(b) * kMaxSeq + static_cast<std::size_t>(q)) * kMaxSeq +
         static_cast<std::size_t>(k)) *
        2U;
    a.rel_codes[off + 0U] = static_cast<i16>(w0);
    a.rel_codes[off + 1U] = static_cast<i16>(w1);
}

}  // namespace

__global__ void __launch_bounds__(64, 4) eps_parse_state_tokens_kernel(EpsParseAndStateArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.active_b)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int g = a.buf.active_lanes[b];

    __shared__ ObsWorkSmem sm;
    if (tid < 34) {
        sm.cur_wait[tid] = 0U;
        sm.cur_ukeire[tid] = 0U;
        for (int r = 0; r < 4; ++r) {
            sm.pon_raw_idx[r][tid] = 0xFFU;
            sm.pon_meld_slot[r][tid] = 0xFFU;
            sm.pon_called_tile[r][tid] = 0xFFU;
            sm.pon_src[r][tid] = -1;
            sm.pon_aka_src[r][tid] = 0U;
            sm.safety[r][tid] = 0U;
        }
    }
    if (tid < 4) {
        sm.riichi_raw[tid] = -1;
        sm.riichi_pos[tid] = -1;
        sm.last_disc_pos[tid] = -1;
        sm.disc_cnt[tid] = 0U;
        sm.meld_cnt_p[tid] = 0U;
        sm.kan_cnt_p[tid] = 0U;
        sm.open_yakuhai[tid] = 0U;
        sm.open_suit_mask[tid] = 0U;
        sm.open_has_term[tid] = 0U;
        sm.open_has_chi[tid] = 0U;
        sm.open_dora[tid] = 0U;
        sm.nagashi_ok[tid] = 1U;
        sm.menzen_p[tid] = 1U;
        sm.riichi_lvl[tid] = 0U;
    }
    __syncthreads();

    if (tid == 0) {
        const fast::ColdMeta& cm = a.batch.cold[g];
        const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
        const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
        const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const int self = static_cast<int>((f1 >> 8U) & 3U);
        const int dealer = static_cast<int>((f1 >> 10U) & 3U);
        const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
        const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
        const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
        const int round_step = static_cast<int>((rp >> 16U) & 0xFFU);
        const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
        const int n_ind =
            (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
        // kFlags1 bit 28 = kan_declared; kRoundPack bit 31 = can_robbing_kan.
        const bool robbing = ((((f1 >> 28U) | (rp >> 31U)) & 1U) != 0U) && (target >= 0);
        const bool after_kan = ((f1 >> 29U) & 1U) != 0U;

        EpsParsedState& ps = sm.ps;
        ps = EpsParsedState{};
        ps.self_seat = static_cast<u8>(self);
        ps.rel_dealer = static_cast<u8>((dealer - self + 4) & 3);
        ps.kyoku = static_cast<u8>(cm.round);
        ps.round_wind = static_cast<u8>(cm.round / 4);
        ps.honba = static_cast<u8>(clamp_int(cm.honba, 0, 16));
        ps.kyotaku = static_cast<u8>(clamp_int(cm.kyotaku, 0, 16));
        ps.remaining_wall = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
        ps.n_ind = static_cast<u8>(n_ind);
        ps.last_draw_t37 = static_cast<i8>(last_draw);

        ps.em0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
        ps.em1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
        ps.em2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
        ps.pm0 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 0)];
        ps.pm1 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 1)];
        ps.pm2 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 2)];

        const u32 hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + self)];
        const u32 hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + self)];
        const u32 hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + self)];
        const u32 hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + self)];
        for (int f = 0; f < 34; ++f) {
            ps.hand[f] = static_cast<u8>(mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f));
            ps.visible[f] = 0U;
            ps.dora_mult[f] = 0U;
        }
        ps.hand_aka_mask = static_cast<u8>((hz >> 21U) & 7U);
        for (int m = 0; m < 4; ++m) {
            ps.mahcu_melds[m] = a.batch.melds[fast::aosoa_idx(g, 16, self * 4 + m)];
        }
        for (int r = 0; r < 4; ++r) {
            const int abs_p = (self + r) & 3;
            ps.scores[r] = cm.score[abs_p] * 100;
            ps.abs_seat[r] = static_cast<u8>(cm.init_wind[abs_p] & 3);
            const bool r_acc = ((f0 >> static_cast<u32>(abs_p)) & 1U) != 0U;
            // During claim windows on a riichi declaration discard (`target >= 0`), accept_riichi
            // has not fired yet, so `riichi_declared` (bits 4..7) carries the live riichi flag!
            const bool r_decl = (target >= 0) && (((f0 >> static_cast<u32>(4 + abs_p)) & 1U) != 0U);
            const bool r_dbl = ((f0 >> static_cast<u32>(8 + abs_p)) & 1U) != 0U;
            sm.riichi_lvl[r] = (r_acc || r_decl) ? (r_dbl ? 2U : 1U) : 0U;
        }
        ps.self_riichi = sm.riichi_lvl[0];
        ps.self_ippatsu = (((f0 >> static_cast<u32>(12 + self)) & 1U) != 0U) ? 1U : 0U;
        ps.temp_furiten = (((f0 >> static_cast<u32>(20 + self)) & 1U) != 0U) ? 1U : 0U;

        u8 ind_aka_mask = 0U;
        for (int d = 0; d < n_ind; ++d) {
            const int di = static_cast<int>(cm.dora_indicators[d]);
            sm.ind_t37[d] = (di >= 0 && di < 37) ? static_cast<u8>(di) : 0xFFU;
            if (di >= 0 && di < 37) {
                const int df = to_tile_type(di);
                ++ps.visible[df];
                ++ps.dora_mult[eps_dora_next(df)];
                if (di >= 34)
                    ind_aka_mask |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
        }

        // Replay batch.history -> raw_ev[0..n_raw-1]
        int n_raw = 0;
        for (int i = 0; i < 4; ++i) {
            sm.kan_raw[i] = -1;
            sm.kan_kind_list[i] = 0U;
            sm.rii_pend[i] = 0U;
            sm.riv[i] = 0ULL;
            sm.aft_r[i] = 0ULL;
            sm.cyc[i] = 0ULL;
            sm.ind_after[i] = -1;
        }
        int n_kans_total = 0;
        int last_disc_raw = -1;
        int last_disc_t37 = -1;
        int last_disc_rel = -1;
        u8 vis_aka_mask = ind_aka_mask;
        int discarded_seat_mask = 0;

        const int steps = (round_step < kActionHistoryLength) ? round_step : kActionHistoryLength;
        for (int stp = 0; stp < steps && n_raw < 106; ++stp) {
            const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
            const int p = static_cast<int>((hw >> 9U) & 3U);
            const int act = static_cast<int>(hw & 0x7FU);
            const int tg = static_cast<int>((hw >> 7U) & 3U) - 1;
            const int rel = (p - self + 4) & 3;

            if (act == kActionRiichi) {
                sm.rii_pend[p] = 1U;
            } else if (act >= 0 && act < kTileTypesWithRed) {
                const int f = to_tile_type(act);
                const bool aka = (act >= 34);
                const bool tsumo_g = (tg == 1);
                const bool rii_d = (sm.rii_pend[p] != 0U);
                sm.rii_pend[p] = 0U;

                RawEv re{};
                re.kind = 0U;
                re.author = static_cast<u8>(rel);
                re.tile = static_cast<u8>(f);
                re.flags =
                    static_cast<u8>((aka ? 1U : 0U) | (tsumo_g ? 2U : 0U) | (rii_d ? 4U : 0U));
                re.called_by = -1;
                re.called_tile = -1;
                re.source = -1;
                re.aka_src = 0U;
                re.disc_idx = sm.disc_cnt[rel]++;
                re.link_raw = -1;
                if (rii_d) {
                    sm.riichi_raw[rel] = static_cast<i16>(n_raw);
                    if (sm.riichi_lvl[rel] == 1U && re.disc_idx == 0U && ps.call_made == 0U) {
                        sm.riichi_lvl[rel] = 2U;
                    }
                }
                if (!eps_is_term_or_hon(f)) {
                    sm.nagashi_ok[rel] = 0U;
                }
                discarded_seat_mask |= (1 << rel);
                if (rel == 0) {
                    ps.own_river_mask |= (1ULL << static_cast<u32>(f));
                }
                ++ps.visible[f];
                if (aka)
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                last_disc_raw = n_raw;
                last_disc_t37 = act;
                last_disc_rel = rel;
                sm.raw[n_raw++] = re;
            } else if (
                act == kActionPon || act == kActionPonRed || act == kActionOpenKan ||
                is_chi_action(act)
            ) {
                ps.call_made = 1U;
                const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
                const bool tgt_aka = (last_disc_t37 >= 34);
                if (last_disc_raw >= 0) {
                    sm.raw[last_disc_raw].called_by = static_cast<i8>(rel);
                    sm.nagashi_ok[sm.raw[last_disc_raw].author] = 0U;
                }
                RawEv re{};
                re.author = static_cast<u8>(rel);
                re.called_by = -1;
                re.called_tile = static_cast<i8>(tgt_f);
                re.source = static_cast<i8>(last_disc_rel);
                re.link_raw = static_cast<i16>(last_disc_raw);
                sm.menzen_p[rel] = 0U;

                if (is_chi_action(act)) {
                    const int ci = chi_index(act);
                    const int lo = tgt_f - ci;
                    const bool red =
                        (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                    re.kind = 1U;
                    re.tile = static_cast<u8>(lo);
                    re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                    for (int k = 0; k < 3; ++k) {
                        if (lo + k != tgt_f)
                            ++ps.visible[lo + k];
                    }
                    if (red && lo < 27)
                        vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                    sm.open_has_chi[rel] = 1U;
                    sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                    if (lo % 9 == 0 || (lo + 2) % 9 == 8)
                        sm.open_has_term[rel] = 1U;
                    if (rel == 0 && ps.meld_cnt < 4U) {
                        const int mi = ps.meld_cnt++;
                        ps.meld_kind[mi] = 0U;
                        ps.meld_base[mi] = static_cast<u8>(lo);
                        ps.meld_called[mi] = static_cast<u8>(tgt_f);
                        ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                        ps.meld_aka_src[mi] = re.aka_src;
                    }
                    ++sm.meld_cnt_p[rel];
                } else if (act == kActionPon || act == kActionPonRed) {
                    const bool red = (act == kActionPonRed);
                    re.kind = 2U;
                    re.tile = static_cast<u8>(tgt_f);
                    re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                    ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 2U);
                    if (red && is_five_type(tgt_f))
                        vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    if (tgt_f < 27)
                        sm.open_suit_mask[rel] |=
                            static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    if (eps_is_term_or_hon(tgt_f))
                        sm.open_has_term[rel] = 1U;
                    sm.pon_raw_idx[rel][tgt_f] = static_cast<u8>(n_raw);
                    sm.pon_called_tile[rel][tgt_f] = static_cast<u8>(tgt_f);
                    sm.pon_src[rel][tgt_f] = static_cast<i8>(last_disc_rel);
                    sm.pon_aka_src[rel][tgt_f] = re.aka_src;
                    if (rel == 0 && ps.meld_cnt < 4U) {
                        const int mi = ps.meld_cnt++;
                        sm.pon_meld_slot[rel][tgt_f] = static_cast<u8>(mi);
                        ps.meld_kind[mi] = 1U;
                        ps.meld_base[mi] = static_cast<u8>(tgt_f);
                        ps.meld_called[mi] = static_cast<u8>(tgt_f);
                        ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                        ps.meld_aka_src[mi] = re.aka_src;
                    }
                    ++sm.meld_cnt_p[rel];
                } else {
                    re.kind = 3U;  // DAIMINKAN
                    re.tile = static_cast<u8>(tgt_f);
                    re.aka_src = tgt_aka ? 1U : (is_five_type(tgt_f) ? 2U : 0U);
                    ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 3U);
                    if (is_five_type(tgt_f))
                        vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    if (tgt_f < 27)
                        sm.open_suit_mask[rel] |=
                            static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    if (eps_is_term_or_hon(tgt_f))
                        sm.open_has_term[rel] = 1U;
                    if (rel == 0 && ps.meld_cnt < 4U) {
                        const int mi = ps.meld_cnt++;
                        ps.meld_kind[mi] = 2U;
                        ps.meld_base[mi] = static_cast<u8>(tgt_f);
                        ps.meld_called[mi] = static_cast<u8>(tgt_f);
                        ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                        ps.meld_aka_src[mi] = re.aka_src;
                    }
                    ++sm.meld_cnt_p[rel];
                    ++sm.kan_cnt_p[rel];
                    if (n_kans_total < 4) {
                        sm.kan_raw[n_kans_total] = n_raw;
                        sm.kan_kind_list[n_kans_total++] = 3U;
                    }
                }
                sm.raw[n_raw++] = re;
            } else if (is_self_kan_action(act)) {
                ps.call_made = 1U;
                const int kf = act - kTileTypesWithRed;
                const bool is_kk = (sm.pon_raw_idx[rel][kf] != 0xFFU);
                RawEv re{};
                re.author = static_cast<u8>(rel);
                re.tile = static_cast<u8>(kf);
                re.called_by = -1;
                if (is_kk) {
                    re.kind = 5U;  // KAKAN
                    re.called_tile = static_cast<i8>(sm.pon_called_tile[rel][kf]);
                    re.source = sm.pon_src[rel][kf];
                    const u8 orig_as = sm.pon_aka_src[rel][kf];
                    re.aka_src = (is_five_type(kf) && orig_as == 0U) ? 3U : orig_as;
                    re.link_raw = static_cast<i16>(sm.pon_raw_idx[rel][kf]);
                    ++ps.visible[kf];
                    if (is_five_type(kf))
                        vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    if (rel == 0 && sm.pon_meld_slot[rel][kf] < 4U) {
                        const int mi = sm.pon_meld_slot[rel][kf];
                        ps.meld_kind[mi] = 4U;
                        ps.meld_aka_src[mi] = re.aka_src;
                    }
                } else {
                    re.kind = 4U;  // ANKAN
                    re.called_tile = -1;
                    re.source = -1;
                    re.aka_src = is_five_type(kf) ? 2U : 0U;
                    re.link_raw = -1;
                    ps.visible[kf] = static_cast<u8>(ps.visible[kf] + 4U);
                    if (is_five_type(kf))
                        vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    if (kf < 27)
                        sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    if (eps_is_term_or_hon(kf))
                        sm.open_has_term[rel] = 1U;
                    if (rel == 0 && ps.meld_cnt < 4U) {
                        const int mi = ps.meld_cnt++;
                        ps.meld_kind[mi] = 3U;
                        ps.meld_base[mi] = static_cast<u8>(kf);
                        ps.meld_called[mi] = static_cast<u8>(kf);
                        ps.meld_src[mi] = -1;
                        ps.meld_aka_src[mi] = re.aka_src;
                    }
                    ++sm.meld_cnt_p[rel];
                }
                ++sm.kan_cnt_p[rel];
                if (n_kans_total < 4) {
                    sm.kan_raw[n_kans_total] = n_raw;
                    sm.kan_kind_list[n_kans_total++] = re.kind;
                }
                sm.raw[n_raw++] = re;
            }
        }

        // Open yakuhai han & open dora per seat (final dora_mult!)
        for (int i = 0; i < n_raw; ++i) {
            const RawEv& re = sm.raw[i];
            if (re.kind == 0U)
                continue;
            const int r = static_cast<int>(re.author);
            const int f = static_cast<int>(re.tile);
            const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
            const int rw_t = 27 + static_cast<int>(ps.round_wind);
            if (re.kind == 1U) {
                sm.open_dora[r] = static_cast<u8>(
                    sm.open_dora[r] + ps.dora_mult[f] + ps.dora_mult[f + 1] + ps.dora_mult[f + 2] +
                    ((re.aka_src > 0U) ? 1U : 0U)
                );
            } else if (re.kind == 2U) {
                sm.open_dora[r] = static_cast<u8>(
                    sm.open_dora[r] + 3U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
                );
                const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
                sm.open_yakuhai[r] = static_cast<u8>(sm.open_yakuhai[r] + static_cast<u8>(yh));
            } else if (re.kind == 3U || re.kind == 4U) {
                sm.open_dora[r] = static_cast<u8>(
                    sm.open_dora[r] + 4U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
                );
                const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
                sm.open_yakuhai[r] = static_cast<u8>(sm.open_yakuhai[r] + static_cast<u8>(yh));
            } else if (re.kind == 5U) {
                // Kakan adds 1 tile (+ optional added aka) to the PON already counted above
                sm.open_dora[r] = static_cast<u8>(
                    sm.open_dora[r] + ps.dora_mult[f] + ((re.aka_src == 3U) ? 1U : 0U)
                );
            }
        }

        // Unseen counts & unseen_aka_mask
        for (int f = 0; f < 34; ++f) {
            const int u = 4 - static_cast<int>(ps.visible[f]) - static_cast<int>(ps.hand[f]);
            ps.unseen[f] = static_cast<u8>((u > 0) ? u : 0);
        }
        ps.unseen_aka_mask = static_cast<u8>((~(vis_aka_mask | ps.hand_aka_mask)) & 7U);
        ps.self_discards = sm.disc_cnt[0];

        // TileSafety scan across raw DISCARD events (TileSafety.java)
        for (int e = 0; e < n_raw; ++e) {
            if (sm.raw[e].kind != 0U)
                continue;
            const int au = static_cast<int>(sm.raw[e].author);
            const u64 bit = 1ULL << static_cast<u32>(sm.raw[e].tile);
            for (int s = 0; s < 4; ++s) {
                if (s == au)
                    continue;
                sm.cyc[s] |= bit;
                if (sm.riichi_raw[s] >= 0 && sm.riichi_raw[s] < e) {
                    sm.aft_r[s] |= bit;
                }
            }
            sm.riv[au] |= bit;
            sm.cyc[au] = 0ULL;
        }
        for (int r = 1; r <= 3; ++r) {
            for (int f = 0; f < 34; ++f) {
                const u64 bit = 1ULL << static_cast<u32>(f);
                sm.safety[r][f] = ((sm.riv[r] & bit) != 0ULL)
                    ? 1U
                    : (((sm.aft_r[r] & bit) != 0ULL) ? 2U
                                                     : (((sm.cyc[r] & bit) != 0ULL) ? 3U : 0U));
            }
        }

        // Suit canonicalization (exact 5 tie-breaking keys, §2.2)
        for (int s = 0; s < 3; ++s) {
            sm.hand_k[s] = 0ULL;
            sm.ind_k[s] = 0ULL;
            sm.meld_f[s] = 9999;
            sm.ev_f[s] = 9999;
            sm.order[s] = s;
        }
        for (int s = 0; s < 3; ++s) {
            int sum = 0;
            u64 bits = 0ULL;
            for (int r = 0; r < 9; ++r) {
                const int c = static_cast<int>(ps.hand[s * 9 + r]);
                sum += c;
                bits |= (static_cast<u64>(c & 7) << static_cast<u32>(1 + 3 * (8 - r)));
            }
            sm.hand_k[s] = (static_cast<u64>(sum) << 28U) | bits |
                (((ps.hand_aka_mask >> static_cast<u32>(s)) & 1U) ? 1ULL : 0ULL);
            u64 ik = 0ULL;
            for (int i = 0; i < n_ind; ++i) {
                const int t = static_cast<int>(sm.ind_t37[i]);
                if (t < 37) {
                    const int f = to_tile_type(t);
                    if (f < 27 && f / 9 == s) {
                        ik |= (static_cast<u64>(16 | (f % 9)) << static_cast<u32>(5 * (4 - i) + 1));
                    }
                    if (t == 34 + s)
                        ik |= 1ULL;
                }
            }
            sm.ind_k[s] = ik;
        }
        for (int e = 0; e < n_raw; ++e) {
            const int f = static_cast<int>(sm.raw[e].tile);
            if (f < 27) {
                const int s = f / 9;
                if (e < sm.ev_f[s])
                    sm.ev_f[s] = e;
                if (sm.raw[e].kind != 0U && e < sm.meld_f[s])
                    sm.meld_f[s] = e;
            }
        }
        auto suit_less = [&](int a_s, int b_s) -> bool {
            if (sm.hand_k[a_s] != sm.hand_k[b_s])
                return sm.hand_k[a_s] > sm.hand_k[b_s];
            if (sm.meld_f[a_s] != sm.meld_f[b_s])
                return sm.meld_f[a_s] < sm.meld_f[b_s];
            if (sm.ind_k[a_s] != sm.ind_k[b_s])
                return sm.ind_k[a_s] > sm.ind_k[b_s];
            if (sm.ev_f[a_s] != sm.ev_f[b_s])
                return sm.ev_f[a_s] < sm.ev_f[b_s];
            return a_s < b_s;
        };
        if (suit_less(sm.order[1], sm.order[0])) {
            const int t = sm.order[0];
            sm.order[0] = sm.order[1];
            sm.order[1] = t;
        }
        if (suit_less(sm.order[2], sm.order[1])) {
            const int t = sm.order[1];
            sm.order[1] = sm.order[2];
            sm.order[2] = t;
        }
        if (suit_less(sm.order[1], sm.order[0])) {
            const int t = sm.order[0];
            sm.order[0] = sm.order[1];
            sm.order[1] = t;
        }
        for (int k = 0; k < 3; ++k)
            ps.canon_suit[sm.order[k]] = static_cast<u8>(k);
        for (int p = 0; p < 34; ++p) {
            const int c = (p < 27) ? (static_cast<int>(ps.canon_suit[p / 9]) * 9 + (p % 9)) : p;
            ps.canon_tile[p] = static_cast<u8>(c);
            ps.phys_tile[c] = static_cast<u8>(p);
        }

        // Interleave kan-dora events -> pub[0..E-1]
        const int n_kd = (n_ind > 1) ? (n_ind - 1) : 0;
        for (int k = 0; k < n_kd && k < n_kans_total; ++k) {
            const int ke = sm.kan_raw[k];
            if (sm.kan_kind_list[k] == 4U) {
                sm.ind_after[k] = ke;
            } else {
                const u8 au = sm.raw[ke].author;
                int found = n_raw - 1;
                for (int j = ke + 1; j < n_raw; ++j) {
                    if (sm.raw[j].author == au) {
                        found = j;
                        break;
                    }
                }
                sm.ind_after[k] = found;
            }
        }
        int E = 0;
        for (int e = 0; e < n_raw && E < kMaxEv; ++e) {
            sm.raw_to_pos[e] = static_cast<i16>(E);
            PubEv pe{};
            pe.kind = sm.raw[e].kind;
            pe.author = sm.raw[e].author;
            pe.tile = sm.raw[e].tile;
            pe.flags = sm.raw[e].flags;
            pe.called_by = sm.raw[e].called_by;
            pe.called_tile = sm.raw[e].called_tile;
            pe.source = sm.raw[e].source;
            pe.aka_src = sm.raw[e].aka_src;
            pe.disc_idx = sm.raw[e].disc_idx;
            pe.link_pos = (sm.raw[e].link_raw >= 0) ? sm.raw_to_pos[sm.raw[e].link_raw] : -1;
            if (pe.kind == 0U) {
                sm.last_disc_pos[pe.author] = static_cast<i16>(E);
                if ((pe.flags & 4U) != 0U)
                    sm.riichi_pos[pe.author] = static_cast<i16>(E);
            }
            sm.pub[E++] = pe;
            for (int k = 0; k < n_kd; ++k) {
                if (sm.ind_after[k] == e && E < kMaxEv) {
                    PubEv de{};
                    de.kind = 6U;  // DORA_INDICATOR
                    de.tile = (sm.ind_t37[k + 1] < 37U)
                        ? static_cast<u8>(to_tile_type(static_cast<int>(sm.ind_t37[k + 1])))
                        : 0U;
                    de.called_by = -1;
                    de.called_tile = -1;
                    de.source = -1;
                    de.link_pos = (sm.kan_raw[k] >= 0) ? sm.raw_to_pos[sm.kan_raw[k]] : -1;
                    sm.pub[E++] = de;
                }
            }
        }
        a.buf.event_count[b] = E;
        atomicMax(a.buf.max_ev_len, static_cast<u32>(E));

        // Decision kind & last event fields
        const bool can_disc_turn = (target < 0);
        if (can_disc_turn) {
            if (last_draw >= 0) {
                ps.decision_kind = 0U;  // TURN
                ps.last_ev_kind = 1U;  // DRAW
                ps.last_ev_seat = 0;
                ps.last_ev_tile = static_cast<i8>(to_tile_type(last_draw));
                ps.last_ev_aka = (last_draw >= 34) ? 1U : 0U;
                ps.last_ev_rinshan = after_kan ? 1U : 0U;
                ps.last_kan_kind = 0U;
            } else {
                ps.decision_kind = 3U;  // POST_CALL_DAHAI
                ps.last_ev_kind = 0U;
                ps.last_ev_seat = -1;
                ps.last_ev_tile = -1;
                ps.last_ev_aka = 0U;
                ps.last_ev_rinshan = 0U;
                ps.last_kan_kind = 0U;
            }
        } else {
            ps.decision_kind = robbing ? 2U : 1U;  // CHANKAN vs RESPONSE
            ps.last_ev_kind = robbing ? 3U : 2U;  // KAN_ATTEMPT vs DISCARD
            ps.last_ev_seat = (last_p >= 0) ? static_cast<i8>((last_p - self + 4) & 3) : -1;
            ps.last_ev_tile = static_cast<i8>(to_tile_type(target));
            ps.last_ev_aka = (target >= 34) ? 1U : 0U;
            ps.last_ev_rinshan = 0U;
            if (robbing) {
                // Distinguish Kokushi Ankan Chankan (4U -> 1U=ANKAN) from Kakan Chankan
                // (5U -> 2U=KAKAN) using the actual recorded kan event kind.
                const u8 lk = (n_kans_total > 0) ? sm.kan_kind_list[n_kans_total - 1]
                                                 : ((n_raw > 0) ? sm.raw[n_raw - 1].kind : 5U);
                ps.last_kan_kind = (lk == 4U) ? 1U : ((lk == 3U) ? 3U : 2U);
            } else {
                ps.last_kan_kind = 0U;
            }
        }

        // Current 13-tile hand waits / ukeire (when hand_size + 3*melds == 13)
        int h_sum = 0;
        for (int f = 0; f < 34; ++f)
            h_sum += static_cast<int>(ps.hand[f]);
        const bool is_13 = (h_sum + static_cast<int>(ps.meld_cnt) * 3 == 13);
        int cur_sh_13 = 9;
        for (int f = 0; f < 34; ++f)
            sm.fixed_self[f] = 0U;
        for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
            const int f = static_cast<int>(ps.meld_base[mi]);
            if (ps.meld_kind[mi] == 0U) {
                ++sm.fixed_self[f];
                ++sm.fixed_self[f + 1];
                ++sm.fixed_self[f + 2];
            } else {
                sm.fixed_self[f] =
                    static_cast<u8>(sm.fixed_self[f] + ((ps.meld_kind[mi] == 1U) ? 3U : 4U));
            }
        }
        bool fur_disc = false;
        if (is_13) {
            cur_sh_13 = mortal_detail::mortal_shanten_swar(
                a.tables,
                hm,
                hp,
                hs,
                hz,
                4 - static_cast<int>(ps.meld_cnt)
            );
            for (int f = 0; f < 34; ++f) {
                if (static_cast<int>(ps.hand[f]) + static_cast<int>(sm.fixed_self[f]) >= 4)
                    continue;
                u32 tm = hm, tp = hp, ts = hs, tz = hz;
                mortal_detail::mortal_swar_add(tm, tp, ts, tz, f, 1);
                const int nsh = mortal_detail::mortal_shanten_swar(
                    a.tables,
                    tm,
                    tp,
                    ts,
                    tz,
                    4 - static_cast<int>(ps.meld_cnt)
                );
                if (nsh < cur_sh_13) {
                    sm.cur_ukeire[f] = 1U;
                    if (cur_sh_13 == 0 && nsh == -1) {
                        sm.cur_wait[f] = 1U;
                        if (((ps.own_river_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                            fur_disc = true;
                        }
                    }
                }
            }
        }

        // Write ROUND token (21 cats + 1 scalar + relation[0])
        i32* rc = a.buf.round_cat + static_cast<std::size_t>(b) * kRoundCatW;
        const int w_dl = static_cast<int>(ps.remaining_wall) - ((ps.decision_kind == 2U) ? 1 : 0);
        const int ahead = (ps.decision_kind == 1U || ps.decision_kind == 2U)
            ? ((4 - static_cast<int>(ps.last_ev_seat)) & 3)
            : 4;
        const int draws_left = (w_dl < ahead) ? 0 : ((w_dl - ahead) / 4 + 1);
        const bool west_poss =
            (ps.kyoku >= 7U && ps.kyoku < 11U && ps.scores[0] < 30000 && ps.scores[1] < 30000 &&
             ps.scores[2] < 30000 && ps.scores[3] < 30000);
        rc[0] = static_cast<i32>(ps.decision_kind) + 1;
        rc[1] = static_cast<i32>(ps.round_wind) + 1;
        rc[2] = static_cast<i32>(ps.kyoku) + 1;
        rc[3] = static_cast<i32>(ps.honba);
        rc[4] = static_cast<i32>(ps.kyotaku);
        rc[5] = clamp_int(draws_left, 0, 18);
        rc[6] = clamp_int(n_kans_total, 0, 4);
        rc[7] = (ps.remaining_wall == 0U) ? 1 : 0;
        rc[8] = (discarded_seat_mask != 0xF) ? 1 : 0;
        rc[9] = static_cast<i32>(ps.call_made);
        rc[10] = west_poss ? 1 : 0;
        rc[11] = fur_disc ? 1 : 0;
        rc[12] = (ps.temp_furiten != 0U && ps.self_riichi == 0U) ? 1 : 0;
        rc[13] = (ps.temp_furiten != 0U && ps.self_riichi != 0U) ? 1 : 0;
        rc[14] = static_cast<i32>(ps.last_ev_kind);
        rc[15] = (ps.last_ev_seat >= 0) ? (static_cast<i32>(ps.last_ev_seat) + 1) : 0;
        rc[16] =
            (ps.last_ev_tile >= 0) ? (static_cast<i32>(ps.canon_tile[ps.last_ev_tile]) + 1) : 0;
        rc[17] = static_cast<i32>(ps.last_ev_aka);
        rc[18] = static_cast<i32>(ps.last_ev_rinshan);
        rc[19] = static_cast<i32>(ps.last_kan_kind);
        rc[20] = (n_ind - 1 < n_kans_total) ? 1 : 0;  // DEFERRED_DORA
        a.buf.round_scalar[b] = bf16_pre(static_cast<float>(ps.remaining_wall) / 70.0F);

        i32* rel_b = a.buf.relation_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;
        for (int i = 0; i < 9; ++i)
            rel_b[i] = 0;
        rel_b[2] = E + 1;

        // Write SEAT tokens (4 x 21 cats + 4 x 2 scalars + relation[1..4])
        for (int r = 0; r < 4; ++r) {
            i32* sc = a.buf.seat_cat +
                (static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(r)) * kSeatCatW;
            int rk = 0;
            for (int q = 0; q < 4; ++q) {
                if (q != r &&
                    eps_above(ps.scores[q], ps.abs_seat[q], ps.scores[r], ps.abs_seat[r])) {
                    ++rk;
                }
            }
            int open_suit = 0;
            if (sm.meld_cnt_p[r] > 0U) {
                const int smask = static_cast<int>(sm.open_suit_mask[r]);
                if (smask == 0)
                    open_suit = 4;  // HONORS
                else if (__popc(static_cast<u32>(smask)) == 1) {
                    const int s_phys = __ffs(smask) - 1;
                    open_suit = static_cast<int>(ps.canon_suit[s_phys]) + 1;
                }
            }
            sc[0] = r + 1;
            sc[1] = ((r - static_cast<int>(ps.rel_dealer) + 4) & 3) + 1;
            sc[2] = rk + 1;
            sc[3] = static_cast<i32>(sm.riichi_lvl[r]) + 1;
            sc[4] = (((f0 >> static_cast<u32>(12 + ((self + r) & 3))) & 1U) != 0U) ? 1 : 0;
            sc[5] = static_cast<i32>(sm.menzen_p[r]);
            sc[6] = (sm.disc_cnt[r] == 0U) ? 1 : 0;
            sc[7] = clamp_int(static_cast<int>(sm.meld_cnt_p[r]), 0, 4);
            sc[8] = clamp_int(static_cast<int>(sm.kan_cnt_p[r]), 0, 4);
            sc[9] = clamp_int(static_cast<int>(sm.disc_cnt[r]), 0, 86);
            sc[10] = clamp_int(static_cast<int>(sm.open_yakuhai[r]), 0, 5);
            sc[11] = open_suit;
            sc[12] = (sm.meld_cnt_p[r] > 0U && sm.open_has_term[r] == 0U) ? 1 : 0;
            sc[13] = (sm.meld_cnt_p[r] > 0U && sm.open_has_chi[r] == 0U) ? 1 : 0;
            sc[14] = clamp_int(static_cast<int>(sm.open_dora[r]), 0, 23);
            sc[15] = static_cast<i32>(sm.nagashi_ok[r]);
            if (r == 0) {
                for (int k = 16; k < 21; ++k)
                    sc[k] = 0;
            } else {
                sc[16] = eps_score_ladder_grade(
                    ps.scores,
                    ps.abs_seat,
                    ps.rel_dealer,
                    ps.honba,
                    ps.kyotaku,
                    0,
                    r,
                    false,
                    true
                );
                sc[17] = eps_score_ladder_grade(
                    ps.scores,
                    ps.abs_seat,
                    ps.rel_dealer,
                    ps.honba,
                    ps.kyotaku,
                    0,
                    r,
                    false,
                    false
                );
                sc[18] = eps_score_ladder_grade(
                    ps.scores,
                    ps.abs_seat,
                    ps.rel_dealer,
                    ps.honba,
                    ps.kyotaku,
                    0,
                    r,
                    true,
                    true
                );
                sc[19] = eps_score_ladder_grade(
                    ps.scores,
                    ps.abs_seat,
                    ps.rel_dealer,
                    ps.honba,
                    ps.kyotaku,
                    r,
                    0,
                    false,
                    true
                );
                sc[20] = eps_score_ladder_grade(
                    ps.scores,
                    ps.abs_seat,
                    ps.rel_dealer,
                    ps.honba,
                    ps.kyotaku,
                    r,
                    0,
                    true,
                    true
                );
            }
            float* ss = a.buf.seat_scalar +
                (static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(r)) * 2U;
            ss[0] = bf16_pre(static_cast<float>(ps.scores[r]) / 100000.0F);
            ss[1] = bf16_pre(static_cast<float>(ps.scores[r] - ps.scores[0]) / 10000.0F);

            i32* rp_row = rel_b + static_cast<std::size_t>(1 + r) * 9U;
            for (int i = 0; i < 9; ++i)
                rp_row[i] = 0;
            rp_row[1] = r + 1;
            rp_row[3] = static_cast<i32>(sm.riichi_pos[r]) + 1;
            rp_row[4] = static_cast<i32>(sm.last_disc_pos[r]) + 1;
        }
        a.parsed_out[b] = ps;
    }
    __syncthreads();

    // Parallel write of TILE tokens (34 threads -> indices 5..38) and EVENT tokens (64 threads)
    const EpsParsedState& ps = sm.ps;
    const int E = a.buf.event_count[b];
    i32* rel_b = a.buf.relation_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;

    if (tid < 34) {
        const int c = tid;
        const int p = static_cast<int>(ps.phys_tile[c]);
        const int suit5 = (p == 4) ? 0 : ((p == 13) ? 1 : ((p == 22) ? 2 : -1));
        i32* tc = a.buf.tile_cat +
            (static_cast<std::size_t>(b) * 34U + static_cast<std::size_t>(c)) * kTileCatW;
        tc[0] = c + 1;
        tc[1] = static_cast<i32>(ps.hand[p]);
        tc[2] =
            (suit5 >= 0 && (((ps.hand_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[3] = (ps.last_ev_kind == 1U && ps.last_ev_seat == 0 && ps.last_ev_tile == p) ? 1 : 0;
        tc[4] = clamp_int(static_cast<int>(ps.visible[p]), 0, 4);
        tc[5] = clamp_int(static_cast<int>(ps.unseen[p]), 0, 4);
        tc[6] = clamp_int(static_cast<int>(ps.dora_mult[p]), 0, 4);
        tc[7] =
            (suit5 >= 0 && (((ps.unseen_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[8] = (((ps.own_river_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
        tc[9] = static_cast<i32>(sm.safety[1][p]);
        tc[10] = static_cast<i32>(sm.safety[2][p]);
        tc[11] = static_cast<i32>(sm.safety[3][p]);
        const int rw_t = 27 + static_cast<int>(ps.round_wind);
        for (int r = 0; r < 4; ++r) {
            const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
            tc[12 + r] = (p >= 31) ? 1 : (((p == sw_t) ? 1 : 0) + ((p == rw_t) ? 1 : 0));
        }
        tc[16] = static_cast<i32>(sm.cur_wait[p]);
        tc[17] = static_cast<i32>(sm.cur_ukeire[p]);

        i32* rt = rel_b + static_cast<std::size_t>(5 + c) * 9U;
        rt[0] = c + 1;
        rt[1] = 0;
        rt[2] = 0;
        rt[3] = 0;
        rt[4] = 0;
        rt[5] = 0;
        rt[6] = static_cast<i32>(sm.safety[1][p]);
        rt[7] = static_cast<i32>(sm.safety[2][p]);
        rt[8] = static_cast<i32>(sm.safety[3][p]);
    }

    for (int pos = tid; pos < E; pos += 64) {
        const PubEv& pe = sm.pub[pos];
        const bool is_ind = (pe.kind == 6U);
        const bool is_disc = (pe.kind == 0U);
        const bool is_meld = (!is_ind && !is_disc);
        i32* ec = a.buf.event_cat +
            (static_cast<std::size_t>(b) * kMaxEv + static_cast<std::size_t>(pos)) * kEventCatW;
        ec[0] = static_cast<i32>(pe.kind) + 1;
        ec[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        ec[2] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        ec[3] = (is_disc && ((pe.flags & 1U) != 0U)) ? 1 : 0;
        ec[4] = (is_disc && ((pe.flags & 2U) != 0U)) ? 1 : 0;
        ec[5] = (is_disc && ((pe.flags & 4U) != 0U)) ? 1 : 0;
        ec[6] = (is_disc && pe.called_by >= 0) ? (static_cast<i32>(pe.called_by) + 1) : 0;
        ec[7] = (is_meld && pe.called_tile >= 0)
            ? (static_cast<i32>(ps.canon_tile[pe.called_tile]) + 1)
            : 0;
        ec[8] = (is_meld && pe.source >= 0) ? (static_cast<i32>(pe.source) + 1) : 0;
        ec[9] = is_meld ? (static_cast<i32>(pe.aka_src) + 1) : 0;
        ec[10] = is_disc ? (static_cast<i32>(pe.disc_idx) + 1) : 0;
        ec[11] =
            (!is_ind && sm.riichi_pos[pe.author] >= 0 && sm.riichi_pos[pe.author] < pos) ? 1 : 0;

        a.buf.event_scalar[static_cast<std::size_t>(b) * kMaxEv + static_cast<std::size_t>(pos)] =
            bf16_pre(static_cast<float>(E - 1 - pos) / 128.0F);

        i32* re = rel_b + static_cast<std::size_t>(kFixed + pos) * 9U;
        re[0] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        re[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        re[2] = pos + 1;
        re[3] = is_ind ? 0 : (static_cast<i32>(sm.riichi_pos[pe.author]) + 1);
        re[4] = is_ind ? 0 : (static_cast<i32>(sm.last_disc_pos[pe.author]) + 1);
        re[5] = static_cast<i32>(pe.link_pos) + 1;
        re[6] = 0;
        re[7] = 0;
        re[8] = 0;
    }
}

void launch_epsilon_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
) {
    const unsigned int blks = (static_cast<unsigned int>(batch.games) + 255U) / 256U;
    if (blks == 0U)
        return;
    eps_compact_active_kernel<<<blks, 256U, 0U, stream>>>(
        {batch, d_lane_mask, d_active_lanes, d_active_count}
    );
    ck(cudaGetLastError(), "eps compact_active launch");
}

void launch_epsilon_build_relations(
    const EpsilonBatchDeviceBuf& buf,
    int active_b,
    int max_ev,
    cudaStream_t stream
) {
    if (active_b <= 0)
        return;
    const int S = kFixed + max_ev;
    eps_build_relations_kernel<<<static_cast<unsigned int>(active_b * S), 160U, 0U, stream>>>(
        {buf.relation_attr, buf.event_count, buf.rel_codes, active_b, S}
    );
    ck(cudaGetLastError(), "eps build_relations launch");
}

// Helper pointer allocated lazily inside EpsilonPrismGpuEngine::Impl
void launch_epsilon_parse_state(const EpsParseAndStateArgs& a, cudaStream_t stream) {
    if (a.active_b <= 0)
        return;
    eps_parse_state_tokens_kernel<<<static_cast<unsigned int>(a.active_b), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "eps parse_state launch");
}

}  // namespace hydra3::ext::epsilon_detail
