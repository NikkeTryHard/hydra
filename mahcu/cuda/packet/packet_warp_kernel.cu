// Zero-spill warp-cooperative actor-token and action-descriptor kernel.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../game_view.hpp"
#include "../packet.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"
#include "packet_encode_detail.cuh"
#include "packet_launch_utils.cuh"
#include "packet_state_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <typename Loader, bool kCompactArchive = false, bool kUseSideband = false>
// Five blocks per SM (40 warps, 83.3% occupancy) caps the register file at
// 65,536 / (5 x 256) = 51.2 registers per thread, which is 48 or fewer after
// allocation granularity. Static shared memory already fits: 91,520 of 102,400
// bytes. The cold AoS StateViewLoader+Sideband fallback uses 4 blocks/SM on
// sm_90a so every instantiation remains strictly STACK: 0 on both architectures.
__global__
__launch_bounds__(kPacketBlockThreads, (std::is_same_v<Loader, fast::StateViewLoader> && kUseSideband) ? 4 : 5) void packet_warp_kernel(
    Loader loader,
    std::uint16_t* MAHCU_RESTRICT out_tokens,
    std::int32_t* MAHCU_RESTRICT out_descriptors,
    CompactArchiveViews archive,
    MahcuV8Sideband sideband,
    int games
) {
    using namespace token_wire_detail;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kPacketWarpsPerBlock + warp;
    __shared__ alignas(16) unsigned char raw_smem[kPacketWarpsPerBlock * sizeof(PacketScratch)];
    auto& ws = *reinterpret_cast<PacketScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(PacketScratch)
    );
    __shared__ u32 s_cta_dec[kPacketWarpsPerBlock];
    __shared__ u32 s_cta_act[kPacketWarpsPerBlock];
    __shared__ u32 s_cta_lc[kPacketWarpsPerBlock];
    Phase1Buf& p1 = ws.buf.p1;
    fast::GameView& view = p1.view;

    // Phase 0: load GameView. The fast path stages the AoSoA hot words block-
    // cooperatively (`hc.cand` scratch, kHotWords words per game), then the
    // per-warp pass unpacks them; `hc` is later reused for `p1.hc.hist`.
    if constexpr (std::is_same_v<Loader, fast::FastViewLoader>) {
        auto* ws_all = reinterpret_cast<PacketScratch*>(raw_smem);
        const int tid = static_cast<int>(threadIdx.x);
        const int g_base = static_cast<int>(blockIdx.x) * kPacketWarpsPerBlock;

        // Step 1: 8 games x 40 hot words staged as coalesced u32 loads
        // (320 words over the 256 threads).
        for (int idx = tid; idx < kPacketWarpsPerBlock * fast::kHotWords;
             idx += static_cast<int>(kPacketBlockThreads)) {
            const int g_off = idx & 7;
            const int f = idx >> 3;
            const int g = g_base + g_off;
            if (g < games) {
                reinterpret_cast<u32*>(ws_all[g_off].buf.p1.hc.cand)[f] =
                    loader.batch.hot[fast::aosoa_idx(g, fast::kHotWords, f)];
            }
        }
        __syncthreads();

        // Step 2: unpack the staged words into the view. Every `hw` read below
        // MUST complete before the `hc.hist` zeroing at the end of this block,
        // because `hc.hist` and `hc.cand` alias in the union.
        if (game < games) {
            const u32* hw = reinterpret_cast<const u32*>(ws.buf.p1.hc.cand);
            const u32 rpack = hw[fast::kRoundPack];
            bool early_done = false;
            if constexpr (kCompactArchive) {
                if (((rpack >> 28U) & 3U) != 0U) {
                    if (lane < kPlayers) {
                        view.discard_counts[lane] = 0;
                    }
                    if (lane == 0) {
                        ws.kept.flags = 0U;
                        view.terminated = 1U;
                        view.truncated = 0U;
                        if (archive.turn_dec_map != nullptr) {
                            archive.turn_dec_map[game] = -1;
                        }
                    }
                    early_done = true;
                }
            }
            if (!early_done) {
                const u32 flags1 = hw[fast::kFlags1];
                const u32 dmeta = hw[fast::kDiscAndMeta];
                const int cur = static_cast<int>((flags1 >> 8U) & 3U);
                const int rstep = static_cast<int>((rpack >> 16U) & 0xFFU);

                for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
                    view.river[i] = kEmptyRiver;
                }

                const u32 hz = hw[fast::kHandZ0 + cur];
                for (int f = lane; f < kTileTypes; f += 32) {
                    const int grp = f >= 27 ? 3 : f / 9;
                    const int idx = f - grp * 9;
                    const u32 w = hw[grp * 4 + cur];
                    view.hand[f] = static_cast<i8>((w >> static_cast<u32>(idx * 3)) & 7U);
                }

                const fast::ColdMeta& cm = loader.batch.cold[game];
                if (lane < kPlayers) {
                    const u32 hzp = hw[fast::kHandZ0 + lane];
                    view.score[lane] = cm.score[lane];
                    view.init_wind[lane] = cm.init_wind[lane];
                    view.seat_wind[lane] = cm.seat_wind[lane];
                    view.meld_counts[lane] = static_cast<i8>((hzp >> 24U) & 7U);
                    view.n_kan[lane] = static_cast<i8>((hzp >> 27U) & 7U);
                    view.discard_counts[lane] =
                        static_cast<i8>((dmeta >> static_cast<u32>(lane * 5)) & 0x1FU);
                }
                if (lane < kMaxDoraIndicators) {
                    view.dora[lane] = cm.dora_indicators[lane];
                }
                if (lane < 3) {
                    view.red[lane] = static_cast<u8>((hz >> static_cast<u32>(21 + lane)) & 1U);
                }
                if (lane == 0) {
                    ws.kept.flags = static_cast<u8>(rstep);
                    view.legal[0] = hw[fast::kEnvMask0];
                    view.legal[1] = hw[fast::kEnvMask1];
                    view.legal[2] = hw[fast::kEnvMask2];
                    view.can_win_lo = hw[fast::kCanWinLo0 + cur];
                    view.can_win_hi = (hw[fast::kHiMasksAndYaku] >> static_cast<u32>(cur * 2)) & 3U;
                    view.flags0 = hw[fast::kFlags0];
                    view.honba = cm.honba;
                    view.next_deck_ix = static_cast<i32>(static_cast<i8>(rpack & 0xFFU));
                    view.cur = static_cast<i8>(cur);
                    view.dealer = static_cast<i8>((flags1 >> 10U) & 3U);
                    view.last_player = static_cast<i8>(static_cast<int>((flags1 >> 12U) & 7U) - 1);
                    view.last_draw = static_cast<i8>(static_cast<int>((flags1 >> 15U) & 0x3FU) - 1);
                    view.target = static_cast<i8>(static_cast<int>((flags1 >> 21U) & 0x3FU) - 1);
                    view.round = cm.round;
                    view.round_limit = cm.round_limit;
                    view.kyotaku = cm.kyotaku;
                    view.last_deck_ix = static_cast<i8>((rpack >> 8U) & 0xFFU);
                    view.terminated = static_cast<u8>((rpack >> 28U) & 1U);
                    view.truncated = static_cast<u8>((rpack >> 29U) & 1U);
                    view.kan_declared = static_cast<u8>((flags1 >> 28U) & 1U);
                }
                // All `hw` reads for this warp are done; `__syncwarp()` makes that
                // visible before the aliasing `hc.hist` stores below.
                __syncwarp();
                for (int s = lane; s < kActionHistoryLength; s += 32) {
                    p1.hc.hist[s] = 0U;
                }
            }
        }
        __syncthreads();

        if constexpr (kCompactArchive) {
            bool any_active = false;
#pragma unroll
            for (int g_off = 0; g_off < kPacketWarpsPerBlock; ++g_off) {
                if (g_base + g_off < games && ws_all[g_off].buf.p1.view.terminated == 0U &&
                    ws_all[g_off].buf.p1.view.truncated == 0U) {
                    any_active = true;
                }
            }
            if (!any_active) {
                return;
            }
            // Batch all 8 warps' archive cursor reservations into a single
            // CTA-level atomicAdd per counter (8x less global atomic traffic).
            if (tid == 0) {
                u32 n_act = 0U;
                u32 sum_lc = 0U;
#pragma unroll
                for (int g_off = 0; g_off < kPacketWarpsPerBlock; ++g_off) {
                    const int g = g_base + g_off;
                    if (g < games && ws_all[g_off].buf.p1.view.terminated == 0U &&
                        ws_all[g_off].buf.p1.view.truncated == 0U) {
                        const auto& vw = ws_all[g_off].buf.p1.view;
                        const u32 lc = static_cast<u32>(
                            __popc(vw.legal[0]) + __popc(vw.legal[1]) + __popc(vw.legal[2])
                        );
                        s_cta_lc[g_off] = lc;
                        ++n_act;
                        sum_lc += lc;
                    } else {
                        s_cta_lc[g_off] = 0xFFFFFFFFU;
                    }
                }
                const u32 dec_base = atomicAdd(archive.d_dec_cursor, n_act);
                const u32 act_base = atomicAdd(archive.d_act_cursor, sum_lc);
                if (archive.d_turn_active != nullptr) {
                    atomicAdd(archive.d_turn_active, n_act);
                }
                u32 d_cur = dec_base;
                u32 a_cur = act_base;
#pragma unroll
                for (int g_off = 0; g_off < kPacketWarpsPerBlock; ++g_off) {
                    const u32 lc = s_cta_lc[g_off];
                    if (lc != 0xFFFFFFFFU) {
                        s_cta_dec[g_off] = d_cur++;
                        s_cta_act[g_off] = a_cur;
                        a_cur += lc;
                    }
                }
            }
        }

        if (tid < kPacketWarpsPerBlock * kPlayers * kMaxMelds) {
            const int g_off = tid & 7;
            const int m_idx = tid >> 3;
            const int g = g_base + g_off;
            if (g < games &&
                (!kCompactArchive ||
                 (ws_all[g_off].buf.p1.view.terminated == 0U &&
                  ws_all[g_off].buf.p1.view.truncated == 0U))) {
                ws_all[g_off].buf.p1.view.melds[m_idx] =
                    loader.batch.melds[fast::aosoa_idx(g, kPlayers * kMaxMelds, m_idx)];
            }
        }
        for (int idx = tid; idx < kPacketWarpsPerBlock * kPlayers * kMaxRiverTiles;
             idx += static_cast<int>(kPacketBlockThreads)) {
            const int g_off = idx & 7;
            const int r_idx = idx >> 3;
            const int g = g_base + g_off;
            const int p = r_idx / kMaxRiverTiles;
            const int s = r_idx - p * kMaxRiverTiles;
            if (g < games && s < static_cast<int>(ws_all[g_off].buf.p1.view.discard_counts[p])) {
                ws_all[g_off].buf.p1.view.river[r_idx] =
                    loader.batch.river[fast::aosoa_idx(g, kPlayers * kMaxRiverTiles, r_idx)];
            }
        }
        int max_rstep = 0;
#pragma unroll
        for (int g_off = 0; g_off < kPacketWarpsPerBlock; ++g_off) {
            if (g_base + g_off < games) {
                const int r = static_cast<int>(ws_all[g_off].kept.flags);
                if (r > max_rstep) {
                    max_rstep = r;
                }
            }
        }
        for (int idx = tid; idx < kPacketWarpsPerBlock * max_rstep;
             idx += static_cast<int>(kPacketBlockThreads)) {
            const int g_off = idx & 7;
            const int step = idx >> 3;
            const int g = g_base + g_off;
            if (g < games && step < static_cast<int>(ws_all[g_off].kept.flags)) {
                const u32 h = loader.batch.history[fast::aosoa_idx(g, kActionHistoryLength, step)];
                ws_all[g_off].buf.p1.hc.hist[step] = fast::view_hist_encode(
                    static_cast<int>((h >> 9U) & 3U),
                    static_cast<int>(h & 0x7FU),
                    static_cast<int>((h >> 7U) & 3U) - 1
                );
            }
        }
        __syncthreads();
        if (game >= games) {
            return;
        }
        if constexpr (kCompactArchive) {
            if (view.terminated != 0U || view.truncated != 0U) {
                if (lane == 0 && archive.turn_dec_map != nullptr) {
                    archive.turn_dec_map[game] = -1;
                }
                return;
            }
        }

        const int cur = static_cast<int>(view.cur);
        const int mcnt_cur = static_cast<int>(view.meld_counts[cur]);
        const bool is_pon_slot = lane < kMaxMelds && lane < mcnt_cur;
        const u16 cur_meld = view.melds[cur * 4 + (lane & 3)];
        const bool pon_here = is_pon_slot && meld_is_pon(cur_meld);
        const int pon_type = pon_here ? meld_target_type(cur_meld) : 0;
        u32 pon_lo = (pon_here && pon_type < 32) ? (1U << static_cast<u32>(pon_type)) : 0U;
        u32 pon_hi = (pon_here && pon_type >= 32) ? (1U << static_cast<u32>(pon_type - 32)) : 0U;
        for (int off = 2; off >= 1; off >>= 1) {
            pon_lo |= __shfl_xor_sync(fast::kFullWarp, pon_lo, off);
            pon_hi |= __shfl_xor_sync(fast::kFullWarp, pon_hi, off);
        }
        if (lane == 0) {
            view.pon_lo = pon_lo;
            view.pon_hi = pon_hi;
        }
        __syncwarp();
    } else {
        if (game >= games) {
            return;
        }
        loader.load(game, view, p1.hc.hist, nullptr, lane);
        __syncwarp();
    }

    // Phase 1a: decode all 16 melds in parallel and zero history position tables.
    for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
        p1.discard_pos[i] = 0U;
    }
    bool lane_is_kakan = false;
    if (lane < kPlayers * kMaxMelds) {
        p1.creation_pos[lane] = 0U;
        p1.kakan_pos[lane] = 0U;
        const u16 word = view.melds[lane];
        if (word == kEmptyMeld) {
            p1.meld_flags[lane] = kMeldFlagEmpty;
            p1.meld_kind[lane] = 0U;
            p1.meld_count[lane] = 0U;
            p1.meld_target[lane] = -1;
            p1.meld_low[lane] = 0;
            p1.meld_chi_idx[lane] = -1;
            p1.meld_action[lane] = 0U;
        } else {
            const int m_act = static_cast<int>(word & 0x7FU);
            const int m_target = static_cast<int>((word >> 7U) & 0x3FU);
            const int m_src = static_cast<int>((word >> 13U) & 3U);
            const bool m_tred = ((word >> 15U) & 1U) != 0U;
            const bool m_chi = m_act >= kActionChiL && m_act <= kActionChiRRed;
            const bool m_pon = m_act == kActionPon || m_act == kActionPonRed;
            const bool m_okan = m_act == kActionOpenKan;
            const bool m_skan = m_act >= kTileTypesWithRed && m_act < kActionTsumogiri;
            const bool m_ankan = m_skan && m_src == 0;
            const bool m_kakan = m_skan && m_src != 0;
            const bool m_kan = m_okan || m_skan;
            int chi_idx = -1;
            if (m_act == kActionChiL || m_act == kActionChiLRed) {
                chi_idx = 0;
            } else if (m_act == kActionChiM || m_act == kActionChiMRed) {
                chi_idx = 1;
            } else if (m_act == kActionChiR || m_act == kActionChiRRed) {
                chi_idx = 2;
            }
            const int kind = m_chi
                ? kKindChi
                : (m_pon ? kKindPon
                         : (m_okan ? kKindDaiminkan
                                   : (m_ankan ? kKindAnkan : (m_kakan ? kKindKakan : 0))));
            const int cnt = (m_chi || m_pon) ? 3 : (m_kan ? 4 : 0);
            const bool contains_red = m_tred || m_act == kActionPonRed || m_act == kActionChiLRed ||
                m_act == kActionChiMRed || m_act == kActionChiRRed ||
                (m_kan && is_five_face(m_target));
            u8 mf = 0U;
            if (m_chi) {
                mf |= kMeldFlagChi;
            }
            if (m_pon) {
                mf |= kMeldFlagPon;
            }
            if (m_okan) {
                mf |= kMeldFlagOpenKan;
            }
            if (m_ankan) {
                mf |= kMeldFlagAnkan;
            }
            if (m_kakan) {
                mf |= kMeldFlagKakan;
            }
            if (contains_red) {
                mf |= kMeldFlagContainsRed;
            }
            if (m_tred) {
                mf |= kMeldFlagTargetRed;
            }
            p1.meld_flags[lane] = mf;
            p1.meld_kind[lane] = static_cast<u8>(kind);
            p1.meld_count[lane] = static_cast<u8>(cnt);
            p1.meld_target[lane] = static_cast<i8>(m_target);
            p1.meld_low[lane] = static_cast<i8>(m_target - chi_idx);
            p1.meld_chi_idx[lane] = static_cast<i8>(chi_idx);
            p1.meld_action[lane] = static_cast<u8>(m_act);
            lane_is_kakan = m_kakan;
        }
    }
    // Last-seen history positions are written straight into `ws.kept` during
    // Phase 1b; clear them first so an empty history still yields zeros.
    if (lane < kPlayers) {
        ws.kept.last_public[lane] = 0U;
        ws.kept.last_discard[lane] = 0U;
        ws.kept.last_call[lane] = 0U;
        ws.kept.last_riichi[lane] = 0U;
    }
    const u32 kakan_mask = __ballot_sync(fast::kFullWarp, lane_is_kakan);
    __syncwarp();

    // Phase 1b: single fused 32-lane parallel scan over all 200 action-history steps.
    // The per-seat cursors and last-seen positions live in scalar registers and
    // in `ws.kept`; indexing an `int[kPlayers]` local from a loop that the
    // compiler could not fully scalarise is what forced a 96-byte local frame.
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    int db0 = 0, db1 = 0, db2 = 0, db3 = 0;
    int cb0 = 0, cb1 = 0, cb2 = 0, cb3 = 0;

    for (int base = 0; base < kActionHistoryLength; base += 32) {
        const int step = base + lane;
        const u16 h = (step < kActionHistoryLength) ? p1.hc.hist[step] : 0U;
        if (__ballot_sync(fast::kFullWarp, h != 0U) == 0U) {
            continue;
        }
        const int p = fast::view_hist_player(h);
        const int act = fast::view_hist_action(h);
        const bool valid = (p >= 0 && p < kPlayers);
        const bool is_disc = valid && (act >= 0 && act < kTileTypesWithRed);
        const bool is_chi = valid && (act >= kActionChiL && act <= kActionChiRRed);
        const bool is_pon = valid && (act == kActionPon || act == kActionPonRed);
        const bool is_okan = valid && (act == kActionOpenKan);
        const bool is_skan = valid && (act >= kTileTypesWithRed && act < kActionTsumogiri);
        const bool is_rii = valid && (act == kActionRiichi);

        bool is_kakan_step = false;
        if (kakan_mask != 0U) {
            u32 km = kakan_mask;
            while (km != 0U) {
                const int m = __ffs(static_cast<int>(km)) - 1;
                km &= km - 1U;
                const bool hit =
                    valid && (p == (m >> 2)) && (act == static_cast<int>(p1.meld_action[m]));
                const u32 hmask = __ballot_sync(fast::kFullWarp, hit);
                if (hit) {
                    is_kakan_step = true;
                }
                if (hmask != 0U && lane == 0) {
                    p1.kakan_pos[m] = static_cast<u8>(base + (31 - __clz(hmask)) + 1);
                }
            }
        }
        const bool is_crea = is_chi || is_pon || is_okan || (is_skan && !is_kakan_step);
        const bool is_call = is_chi || is_pon || is_okan || is_skan;

        // Four per-seat masks from three ballots: the seat index is two bits, so
        // two bit-plane ballots plus the validity mask reconstruct `m_pub` for
        // every seat at once, and each predicate mask is one whole-warp ballot
        // intersected with a seat mask. That is 7 ballots per 32-step window
        // where the old four-way `scan_seat` paid 20. Every mask below is the
        // exact lane set the per-seat ballots produced, so the recorded positions
        // and cursor arithmetic are bit-identical.
        const u32 m_valid = __ballot_sync(fast::kFullWarp, valid);
        const u32 bp0 = __ballot_sync(fast::kFullWarp, valid && ((p & 1) != 0));
        const u32 bp1 = __ballot_sync(fast::kFullWarp, valid && ((p & 2) != 0));
        const u32 s0 = m_valid & ~(bp0 | bp1);
        const u32 s1 = bp0 & ~bp1;
        const u32 s2 = bp1 & ~bp0;
        const u32 s3 = bp0 & bp1;
        const u32 m_disc = __ballot_sync(fast::kFullWarp, is_disc);
        const u32 m_crea = __ballot_sync(fast::kFullWarp, is_crea);
        const u32 m_call = __ballot_sync(fast::kFullWarp, is_call);
        const u32 m_rii = __ballot_sync(fast::kFullWarp, is_rii);

        // Seat cursors stay warp-uniform scalars (one per seat, held by every
        // lane) so a seat absent from a window never loses its position.
        const u32 d0 = m_disc & s0;
        const u32 d1 = m_disc & s1;
        const u32 d2 = m_disc & s2;
        const u32 d3 = m_disc & s3;
        const u32 c0 = m_crea & s0;
        const u32 c1 = m_crea & s1;
        const u32 c2 = m_crea & s2;
        const u32 c3 = m_crea & s3;

        // Last-seen positions: the highest lane index in each mask is the latest
        // step in the window, exactly what `31 - __clz` gave per seat.
        if (lane == 0) {
            auto note_seat = [&](int q, u32 s) {
                if (s == 0U) {
                    return;
                }
                ws.kept.last_public[q] = static_cast<u8>(base + (31 - __clz(s)) + 1);
                const u32 sd = m_disc & s;
                if (sd != 0U) {
                    ws.kept.last_discard[q] = static_cast<u8>(base + (31 - __clz(sd)) + 1);
                }
                const u32 sl = m_call & s;
                if (sl != 0U) {
                    ws.kept.last_call[q] = static_cast<u8>(base + (31 - __clz(sl)) + 1);
                }
                const u32 sr = m_rii & s;
                if (sr != 0U) {
                    ws.kept.last_riichi[q] = static_cast<u8>(base + (31 - __clz(sr)) + 1);
                }
            };
            note_seat(0, s0);
            note_seat(1, s1);
            note_seat(2, s2);
            note_seat(3, s3);
        }

        // Per-lane slot assignment: a lane only ever writes its own seat's slot,
        // at the rank of its own lane inside that seat's predicate mask.
        const u32 s_self = (p <= 0) ? s0 : ((p == 1) ? s1 : ((p == 2) ? s2 : s3));
        if (is_disc) {
            const int db = (p <= 0) ? db0 : ((p == 1) ? db1 : ((p == 2) ? db2 : db3));
            const int slot = db + __popc((m_disc & s_self) & lt_mask);
            if (slot < kMaxRiverTiles) {
                p1.discard_pos[p * kMaxRiverTiles + slot] = static_cast<u8>(step + 1);
            }
        }
        if (is_crea) {
            const int cb = (p <= 0) ? cb0 : ((p == 1) ? cb1 : ((p == 2) ? cb2 : cb3));
            const int slot = cb + __popc((m_crea & s_self) & lt_mask);
            if (slot < kMaxMelds) {
                p1.creation_pos[p * kMaxMelds + slot] = static_cast<u8>(step + 1);
            }
        }
        db0 += __popc(d0);
        db1 += __popc(d1);
        db2 += __popc(d2);
        db3 += __popc(d3);
        cb0 += __popc(c0);
        cb1 += __popc(c1);
        cb2 += __popc(c2);
        cb3 += __popc(c3);
    }
    __syncwarp();

    // Phase 1c: resolve called-copy river exposures in parallel across lanes 0..15.
    if (lane < kPlayers * kMaxMelds) {
        const u8 mf = p1.meld_flags[lane];
        if ((mf & kMeldFlagEmpty) != 0U) {
            p1.meld_call[lane] = 0U;
            p1.meld_called_exp[lane] = 0U;
            p1.meld_source_abs[lane] = static_cast<u8>(kAbsentSeat);
            p1.meld_called_drawn[lane] = 0U;
        } else {
            const int seat = lane >> 2;
            const bool is_kakan = (mf & kMeldFlagKakan) != 0U;
            const int kpos = static_cast<int>(p1.kakan_pos[lane]);
            const int cpos = static_cast<int>(p1.creation_pos[lane]);
            const int call_raw = (is_kakan && kpos > 0) ? kpos : cpos;
            p1.meld_call[lane] = static_cast<u8>(call_raw);

            int source_abs = kAbsentSeat;
            int called_exp = 0;
            u8 called_drawn = 0U;
            const bool is_chi = (mf & kMeldFlagChi) != 0U;
            const bool is_pon = (mf & kMeldFlagPon) != 0U;
            const bool is_okan = (mf & kMeldFlagOpenKan) != 0U;
            const bool may_call = is_chi || is_pon || is_okan || is_kakan;
            if (may_call) {
                const int m_src = static_cast<int>((view.melds[lane] >> 13U) & 3U);
                source_abs = (seat + m_src) & 3;
                const int m_target = static_cast<int>(p1.meld_target[lane]);
                const bool m_tred = (mf & kMeldFlagTargetRed) != 0U;
                const int target_tile = m_tred ? red_tile(m_target) : m_target;
                const int expected_type = is_chi ? (3 + static_cast<int>(p1.meld_chi_idx[lane]))
                                                 : ((is_pon || is_kakan) ? 1 : (is_okan ? 2 : 0));
                int best_slot = -1;
                int best_pos = 0;
                const int rbase = source_abs * kMaxRiverTiles;
                // Only the first `discard_counts[source_abs]` river slots can hold
                // a discard: everything past it is `kEmptyRiver` with a zero
                // `discard_pos`, so the old full 24-slot sweep skipped those
                // entries anyway. Bounding the sweep by the real discard count
                // trims the loop without changing which slot wins.
                const int src_discards = static_cast<int>(view.discard_counts[source_abs]);
                const int rlim = src_discards < kMaxRiverTiles ? src_discards : kMaxRiverTiles;
                for (int rslot = 0; rslot < rlim; ++rslot) {
                    const u16 entry = view.river[rbase + rslot];
                    if (entry == kEmptyRiver || (entry & kRiverGrayBit) == 0U) {
                        continue;
                    }
                    const int rtile = static_cast<int>(entry & kRiverTileMask);
                    const int rtype = static_cast<int>((entry >> kRiverMeldTypeShift) & 7U);
                    const int pos = static_cast<int>(p1.discard_pos[rbase + rslot]);
                    if (rtile != target_tile || rtype != expected_type || pos <= 0) {
                        continue;
                    }
                    if (call_raw > 0 && pos >= call_raw) {
                        continue;
                    }
                    if (pos > best_pos) {
                        best_pos = pos;
                        best_slot = rslot;
                    }
                }
                if (best_slot >= 0) {
                    called_exp = best_pos;
                    called_drawn =
                        ((view.river[rbase + best_slot] & kRiverTsumogiriBit) != 0U) ? 1U : 0U;
                }
            }
            p1.meld_called_exp[lane] = static_cast<u8>(called_exp);
            p1.meld_source_abs[lane] = static_cast<u8>(source_abs);
            p1.meld_called_drawn[lane] = called_drawn;
        }
    }

    // Copy small persistent state fields into `ws.kept` before union reuse.
    if (lane < kPlayers) {
        ws.kept.score[lane] = view.score[lane];
        ws.kept.init_wind[lane] = view.init_wind[lane];
        ws.kept.seat_wind[lane] = view.seat_wind[lane];
        ws.kept.meld_counts[lane] = view.meld_counts[lane];
        ws.kept.n_kan[lane] = view.n_kan[lane];
        ws.kept.riichi_decl[lane] = -1;
    }
    for (int f = lane; f < (kTileTypes + 1) / 2; f += 32) {
        const int f0 = f * 2;
        const int f1 = f0 + 1;
        const u8 lo = static_cast<u8>(static_cast<u32>(view.hand[f0]) & 0xFU);
        const u8 hi =
            (f1 < kTileTypes) ? static_cast<u8>(static_cast<u32>(view.hand[f1]) & 0xFU) : 0U;
        ws.kept.hand[f] = static_cast<u8>(lo | static_cast<u8>(hi << 4U));
    }
    if (lane < 3) {
        ws.kept.legal[lane] = view.legal[lane];
        ws.kept.red[lane] = view.red[lane];
    }
    if (lane < kMaxDoraIndicators) {
        ws.kept.dora[lane] = view.dora[lane];
    }
    if (lane == 0) {
        ws.kept.honba = view.honba;
        ws.kept.next_deck_ix = view.next_deck_ix;
        ws.kept.pon_lo = view.pon_lo;
        ws.kept.pon_hi = view.pon_hi;
        ws.kept.flags0 = view.flags0;
        ws.kept.cur = view.cur;
        ws.kept.dealer = view.dealer;
        ws.kept.last_draw = view.last_draw;
        ws.kept.last_player = view.last_player;
        ws.kept.target = view.target;
        ws.kept.round = view.round;
        ws.kept.kyotaku = view.kyotaku;
        ws.kept.last_deck_ix = view.last_deck_ix;
        const bool active = (view.terminated == 0U) && (view.truncated == 0U);
        const bool any_disc = (view.legal[0] != 0U) || ((view.legal[1] & 0x1FU) != 0U) ||
            ((view.legal[2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
        const bool is_disc_node = active && any_disc;
        const bool holds_draw = active &&
            (is_disc_node || ((view.legal[2] & (1U << static_cast<u32>(kActionTsumo - 64))) != 0U));
        const int ldraw = static_cast<int>(view.last_draw);
        const bool drawn_pres = holds_draw && (ldraw >= 0 && ldraw < kTileTypesWithRed);
        u8 kflags = 0U;
        if (active) {
            kflags |= kKeptActive;
        }
        if (is_disc_node) {
            kflags |= kKeptDiscardNode;
        }
        if (drawn_pres) {
            kflags |= kKeptDrawnPresent;
            if (ldraw >= kTileTypes) {
                kflags |= kKeptDrawnRed;
            }
        }
        if (view.kan_declared != 0U) {
            kflags |= kKeptKanDeclared;
        }
        ws.kept.drawn_face = static_cast<i8>(drawn_pres ? tile_face(ldraw) : -1);

        const int lp = static_cast<int>(view.last_player);
        const int src_seat = lp < 0 ? 0 : (lp > 3 ? 3 : lp);
        const int dcnt = static_cast<int>(view.discard_counts[src_seat]);
        int ridx = dcnt - 1;
        if (ridx < 0) {
            ridx = 0;
        }
        if (ridx > kMaxRiverTiles - 1) {
            ridx = kMaxRiverTiles - 1;
        }
        const u16 disc = view.river[src_seat * kMaxRiverTiles + ridx];
        const bool valid_disc = (lp >= 0) && (dcnt > 0) && (disc != kEmptyRiver);
        if (valid_disc && ((disc & kRiverTsumogiriBit) != 0U)) {
            kflags |= kKeptOfferedDrawn;
        }
        if constexpr (kCompactArchive) {
            if (ws.kept.flags == 0U) {
                kflags |= kKeptRoundStart;
            }
        }
        if constexpr (kUseSideband) {
            if (sideband.public_view_mask_g != nullptr && sideband.public_view_mask_g[game] != 0U) {
                kflags |= kKeptPublicView;
            }
        }
        ws.kept.flags = kflags;
    }
    __syncwarp();

    // Phase 1d: compact all active public candidates (river, melds, dora) into p1.hc.cand[].
    int n_cand = 0;

    // 1) River candidates (indices 0..95)
    for (int base = 0; base < kPlayers * kMaxRiverTiles; base += 32) {
        const int idx = base + lane;
        const u16 entry = view.river[idx];
        bool ok = false;
        u64 packed = 0ULL;
        if (entry != kEmptyRiver) {
            const int tile = static_cast<int>(entry & kRiverTileMask);
            const int face = tile_face(tile);
            const bool riichi = (entry & kRiverRiichiBit) != 0U;
            const bool gray = (entry & kRiverGrayBit) != 0U;
            if (face >= 0 && face < kTileTypes && riichi) {
                ws.kept.riichi_decl[idx / kMaxRiverTiles] =
                    static_cast<i8>(face | (gray ? 0x40 : 0));
            }
            if (!gray && face >= 0 && face < kTileTypes) {
                ok = true;
                const int seat = idx / kMaxRiverTiles;
                const bool red = tile >= kTileTypes;
                const bool drawn = (entry & kRiverTsumogiriBit) != 0U;
                const int kind =
                    riichi ? kKindRiichiDiscard : (drawn ? kKindTsumogiri : kKindDiscard);
                packed = pack_public_candidate(
                    face,
                    static_cast<int>(p1.discard_pos[idx]),
                    0,
                    3,
                    seat,
                    kAbsentSeat,
                    kind,
                    drawn,
                    red,
                    idx
                );
            }
        }
        const u32 amask = __ballot_sync(fast::kFullWarp, ok);
        if (ok) {
            p1.hc.cand[n_cand + __popc(amask & lt_mask)] = packed;
        }
        n_cand += __popc(amask);
    }

    // 2) Meld candidates (indices 96..159)
    for (int base = 0; base < kPlayers * kMaxMelds * 4; base += 32) {
        const int j = base + lane;
        const int m = j >> 2;
        const int tslot = j & 3;
        const u8 mf = p1.meld_flags[m];
        bool ok = false;
        u64 packed = 0ULL;
        if ((mf & kMeldFlagEmpty) == 0U && tslot < static_cast<int>(p1.meld_count[m])) {
            const bool is_chi = (mf & kMeldFlagChi) != 0U;
            const int face = is_chi ? (static_cast<int>(p1.meld_low[m]) + tslot)
                                    : static_cast<int>(p1.meld_target[m]);
            if (face >= 0 && face < kTileTypes) {
                ok = true;
                const int seat = m >> 2;
                const bool is_pon = (mf & kMeldFlagPon) != 0U;
                const bool is_okan = (mf & kMeldFlagOpenKan) != 0U;
                const bool is_ankan = (mf & kMeldFlagAnkan) != 0U;
                const bool is_kakan = (mf & kMeldFlagKakan) != 0U;
                const bool called = is_chi ? (tslot == static_cast<int>(p1.meld_chi_idx[m]))
                                           : ((is_pon || is_okan || is_kakan) && tslot == 0);
                const bool red_slot = is_chi
                    ? token_wire_detail::is_five_face(face)
                    : (is_ankan
                           ? (tslot == 0)
                           : (((mf & kMeldFlagTargetRed) != 0U) ? (tslot == 0) : (tslot == 1)));
                const bool red = ((mf & kMeldFlagContainsRed) != 0U) && red_slot;
                const int call_v = static_cast<int>(p1.meld_call[m]);
                const int exp_v = called ? static_cast<int>(p1.meld_called_exp[m]) : call_v;
                const int src_v = called ? static_cast<int>(p1.meld_source_abs[m]) : kAbsentSeat;
                const bool drn_v = called && (p1.meld_called_drawn[m] != 0U);
                packed = pack_public_candidate(
                    face,
                    exp_v,
                    call_v,
                    4,
                    seat,
                    src_v,
                    static_cast<int>(p1.meld_kind[m]),
                    drn_v,
                    red,
                    kPlayers * kMaxRiverTiles + j
                );
            }
        }
        const u32 amask = __ballot_sync(fast::kFullWarp, ok);
        if (ok) {
            p1.hc.cand[n_cand + __popc(amask & lt_mask)] = packed;
        }
        n_cand += __popc(amask);
    }

    // 3) Dora indicator candidates (indices 160..164)
    {
        bool ok = false;
        u64 packed = 0ULL;
        if (lane < kMaxDoraIndicators) {
            const int ind = static_cast<int>(ws.kept.dora[lane]);
            if (ind >= 0) {
                const int face = tile_face(ind);
                if (face >= 0 && face < kTileTypes) {
                    ok = true;
                    packed = pack_public_candidate(
                        face,
                        lane + 1,
                        0,
                        5,
                        kAbsentSeat,
                        kAbsentSeat,
                        13,
                        false,
                        ind >= kTileTypes,
                        kPlayers * kMaxRiverTiles + kPlayers * kMaxMelds * 4 + lane
                    );
                }
            }
        }
        const u32 amask = __ballot_sync(fast::kFullWarp, ok);
        if (ok) {
            p1.hc.cand[n_cand + __popc(amask & lt_mask)] = packed;
        }
        n_cand += __popc(amask);
    }
    __syncwarp();

    // Phase 1e: each lane gathers top-4 sorted public copies for face `lane`
    // (0..31); lanes 0..1 accumulate faces 32..33 in the `ws.kept.top32_33`
    // shared accumulators inside the same scan, so the old second full `n_cand`
    // pass at 2/32 lane efficiency is gone. `insert_top4` is an order-independent
    // min-4 selection, so folding the high faces in by candidate order cannot
    // change the selected keys or the tie-break-free counts.
    int pub_cnt = 0;
    int pub_red = 0;
    u64 top0 = kEmptyTopKey;
    u64 top1 = kEmptyTopKey;
    u64 top2 = kEmptyTopKey;
    u64 top3 = kEmptyTopKey;

    if (lane < 2) {
        ws.kept.pub_cnt32_33[lane] = 0U;
        ws.kept.pub_red32_33[lane] = 0U;
        ws.kept.top32_33[lane][0] = kEmptyTopKey;
        ws.kept.top32_33[lane][1] = kEmptyTopKey;
        ws.kept.top32_33[lane][2] = kEmptyTopKey;
        ws.kept.top32_33[lane][3] = kEmptyTopKey;
    }
    __syncwarp();

#pragma unroll 1
    for (int i = 0; i < n_cand; ++i) {
        const u64 entry = p1.hc.cand[i];
        const int face = static_cast<int>(entry >> 58U);
        if (face == lane) {
            const u64 key = entry & kSortKeyMask;
            ++pub_cnt;
            pub_red += static_cast<int>((key >> 8U) & 1U);
            insert_top4(top0, top1, top2, top3, key);
        } else if (face >= 32 && (face - 32) == lane) {
            // Sparse: only the two dragon faces land here (~6% of candidates).
            const u64 key = entry & kSortKeyMask;
            u64* hi = ws.kept.top32_33[face - 32];
            u64 h0 = hi[0];
            u64 h1 = hi[1];
            u64 h2 = hi[2];
            u64 h3 = hi[3];
            insert_top4(h0, h1, h2, h3, key);
            hi[0] = h0;
            hi[1] = h1;
            hi[2] = h2;
            hi[3] = h3;
            ws.kept.pub_cnt32_33[lane] = static_cast<u8>(ws.kept.pub_cnt32_33[lane] + 1U);
            ws.kept.pub_red32_33[lane] =
                static_cast<u8>(ws.kept.pub_red32_33[lane] + static_cast<u8>((key >> 8U) & 1U));
        }
    }
    __syncwarp();

    // Phase 2a: union-reuse shared memory for token rows 0..31, encoded 16 at a
    // time by lane pairs (lane 2r and 2r+1 own row r, each half the columns).
    // Two passes cover all 32 face rows; each pass flushes 96 x uint4.
    if constexpr (kCompactArchive) {
        if (lane == 0) {
            u32 dec_idx = 0U;
            u32 act_off = 0U;
            u32 legal_cnt = 0U;
            if constexpr (std::is_same_v<Loader, fast::FastViewLoader>) {
                dec_idx = s_cta_dec[warp];
                act_off = s_cta_act[warp];
                legal_cnt = s_cta_lc[warp];
            } else {
                legal_cnt = static_cast<u32>(
                    __popc(ws.kept.legal[0]) + __popc(ws.kept.legal[1]) + __popc(ws.kept.legal[2])
                );
                dec_idx = atomicAdd(archive.d_dec_cursor, 1U);
                act_off = atomicAdd(archive.d_act_cursor, legal_cnt);
                if (archive.d_turn_active != nullptr) {
                    atomicAdd(archive.d_turn_active, 1U);
                }
            }
            ws.buf.p2.comp_dec_idx = dec_idx;
            ws.buf.p2.comp_act_off = act_off;
            ws.buf.p2.comp_legal_cnt = legal_cnt;
            const bool fits =
                (dec_idx < archive.cap_dec) && (act_off + legal_cnt <= archive.cap_act);
            if (archive.turn_dec_map != nullptr) {
                archive.turn_dec_map[game] = fits ? static_cast<i32>(dec_idx) : -1;
            }
            if (fits) {
                archive.offsets[dec_idx] = act_off;
                archive.legal_count[dec_idx] = static_cast<u8>(legal_cnt);
                archive.slot[dec_idx] = static_cast<u16>(game);
                archive.seat[dec_idx] = static_cast<u8>(ws.kept.cur);
                if (archive.round_id != nullptr) {
                    archive.round_id[dec_idx] = static_cast<u8>(ws.kept.round);
                }
                if (archive.step_flags != nullptr) {
                    const u8 rstart = ((ws.kept.flags & kKeptRoundStart) != 0U) ? 1U : 0U;
                    const u8 rdecl =
                        (((ws.kept.flags0 >> static_cast<u32>(4 + ws.kept.cur)) & 1U) != 0U) ? 2U
                                                                                             : 0U;
                    const u32 r_any = (ws.kept.flags0 | (ws.kept.flags0 >> 4U)) & 0xFU;
                    const u8 opp_r =
                        ((r_any & ~(1U << static_cast<u32>(ws.kept.cur))) != 0U) ? 4U : 0U;
                    archive.step_flags[dec_idx] = static_cast<u8>(rstart | rdecl | opp_r);
                }
            }
        }
        __syncwarp();
        if (ws.buf.p2.comp_dec_idx >= archive.cap_dec ||
            ws.buf.p2.comp_act_off + ws.buf.p2.comp_legal_cnt > archive.cap_act) {
            return;
        }
    }
    auto* tok_dst = reinterpret_cast<uint4*>(
        (kCompactArchive ? archive.tokens : out_tokens) +
        static_cast<std::size_t>(
            kCompactArchive ? ws.buf.p2.comp_dec_idx : static_cast<u32>(game)
        ) * static_cast<std::size_t>(kTokenFloats)
    );
#pragma unroll 1
    for (int base = 0; base < 32; base += 16) {
        const int r = lane >> 1;
        const int half = lane & 1;
        const int src_lane = base + r;
        const int r_pub_cnt = __shfl_sync(fast::kFullWarp, pub_cnt, src_lane);
        const int r_pub_red = __shfl_sync(fast::kFullWarp, pub_red, src_lane);
        const u64 r_t0 = __shfl_sync(fast::kFullWarp, top0, src_lane);
        const u64 r_t1 = __shfl_sync(fast::kFullWarp, top1, src_lane);
        const u64 r_t2 = __shfl_sync(fast::kFullWarp, top2, src_lane);
        const u64 r_t3 = __shfl_sync(fast::kFullWarp, top3, src_lane);
        encode_tile_row_half<kUseSideband>(
            ws.kept,
            src_lane,
            r_pub_cnt,
            r_pub_red,
            r_t0,
            r_t1,
            r_t2,
            r_t3,
            half,
            reinterpret_cast<u16*>(ws.buf.p2.tok_u32[r])
        );
        __syncwarp();
        for (int i = lane; i < 96; i += 32) {
            const int row = i / 6;
            const int c = (i - row * 6) * 4;
            __stcs(
                &tok_dst[base * 6 + i],
                make_uint4(
                    ws.buf.p2.tok_u32[row][c + 0],
                    ws.buf.p2.tok_u32[row][c + 1],
                    ws.buf.p2.tok_u32[row][c + 2],
                    ws.buf.p2.tok_u32[row][c + 3]
                )
            );
        }
        __syncwarp();
    }

    // Phase 2b: rows 32..38 (faces 32..33, seats 34..37, match 38), flush 42 x uint4.
    if (lane < 7) {
        auto* row_u16 = reinterpret_cast<u16*>(ws.buf.p2.tok_u32[lane]);
        if (lane < 2) {
            encode_tile_row<kUseSideband>(
                ws.kept,
                32 + lane,
                static_cast<int>(ws.kept.pub_cnt32_33[lane]),
                static_cast<int>(ws.kept.pub_red32_33[lane]),
                ws.kept.top32_33[lane][0],
                ws.kept.top32_33[lane][1],
                ws.kept.top32_33[lane][2],
                ws.kept.top32_33[lane][3],
                row_u16
            );
        } else if (lane < 6) {
            encode_seat_row<kUseSideband>(ws.kept, lane - 2, row_u16);
        } else {
            encode_match_row<kUseSideband>(ws.kept, row_u16);
        }
    }
    __syncwarp();

    if constexpr (kUseSideband) {
        if (sideband.seat_ext_g_4x27 != nullptr && lane < 27) {
            const float* base_ext = sideband.seat_ext_g_4x27 +
                static_cast<std::size_t>(game) * static_cast<std::size_t>(kPlayers * 27);
#pragma unroll 1
            for (int rel = 0; rel < kPlayers; ++rel) {
                reinterpret_cast<u16*>(ws.buf.p2.tok_u32[2 + rel])[21 + lane] =
                    f32_to_bf16(base_ext[rel * 27 + lane]);
            }
        }
        auto* match_u16 = reinterpret_cast<u16*>(ws.buf.p2.tok_u32[6]);
        const int rgame = sideband.rule_vec_broadcast ? 0 : game;
        if (lane < kRuleVector12Width && sideband.rule_vec_g_12 != nullptr) {
            match_u16[16 + lane] =
                f32_to_bf16(sideband.rule_vec_g_12
                                [static_cast<std::size_t>(rgame) *
                                     static_cast<std::size_t>(kRuleVector12Width) +
                                 static_cast<std::size_t>(lane)]);
        }
        if (lane < 8 && sideband.phase_vec_g_8 != nullptr) {
            match_u16[28 + lane] = f32_to_bf16(
                sideband.phase_vec_g_8
                    [static_cast<std::size_t>(game) * 8U + static_cast<std::size_t>(lane)]
            );
        }
        if (lane == 0 && ((ws.kept.flags & kKeptPublicView) != 0U)) {
            match_u16[36] = f32_to_bf16(1.0F);
        }
        if (lane < kRuleVectorExt5Width && sideband.rule_ext_g_5 != nullptr) {
            match_u16[37 + lane] =
                f32_to_bf16(sideband.rule_ext_g_5
                                [static_cast<std::size_t>(rgame) *
                                     static_cast<std::size_t>(kRuleVectorExt5Width) +
                                 static_cast<std::size_t>(lane)]);
        }
        __syncwarp();
    }

    for (int i = lane; i < 42; i += 32) {
        const int row = i / 6;
        const int c = (i - row * 6) * 4;
        __stcs(
            &tok_dst[192 + i],
            make_uint4(
                ws.buf.p2.tok_u32[row][c + 0],
                ws.buf.p2.tok_u32[row][c + 1],
                ws.buf.p2.tok_u32[row][c + 2],
                ws.buf.p2.tok_u32[row][c + 3]
            )
        );
    }

    if constexpr (kCompactArchive) {
        // Phase 3 (compacted int8 CSR): extract ascending legal action ids into
        // shared memory, then pack each legal action's 16 columns into one 16-byte
        // uint4 store while tracking the unique touched-token bitmask.
        __syncwarp();
        auto* sh_legal = reinterpret_cast<u8*>(ws.buf.p2.tok_u32);
        const u32 m0 = ws.kept.legal[0];
        const u32 m1 = ws.kept.legal[1];
        const u32 m2 = ws.kept.legal[2];
        const u32 c0 = static_cast<u32>(__popc(m0));
        const u32 c1 = static_cast<u32>(__popc(m1));
        const u32 lt = (1U << static_cast<u32>(lane)) - 1U;
        if (((m0 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_legal[__popc(m0 & lt)] = static_cast<u8>(lane);
        }
        if (((m1 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_legal[c0 + static_cast<u32>(__popc(m1 & lt))] = static_cast<u8>(32 + lane);
        }
        if (lane < (kMaxActions - 64) && (((m2 >> static_cast<u32>(lane)) & 1U) != 0U)) {
            sh_legal[c0 + c1 + static_cast<u32>(__popc(m2 & lt))] = static_cast<u8>(64 + lane);
        }
        __syncwarp();

        auto pack_i8x4 = [](int4 q) -> u32 {
            return static_cast<u32>(static_cast<u8>(static_cast<i8>(q.x))) |
                (static_cast<u32>(static_cast<u8>(static_cast<i8>(q.y))) << 8U) |
                (static_cast<u32>(static_cast<u8>(static_cast<i8>(q.z))) << 16U) |
                (static_cast<u32>(static_cast<u8>(static_cast<i8>(q.w))) << 24U);
        };
        const u32 comp_dec_idx = ws.buf.p2.comp_dec_idx;
        const u32 comp_act_off = ws.buf.p2.comp_act_off;
        const u32 comp_legal_cnt = ws.buf.p2.comp_legal_cnt;
        auto* desc_i8_dst = reinterpret_cast<uint4*>(
            archive.desc_i8 + static_cast<std::size_t>(comp_act_off) * static_cast<std::size_t>(16)
        );
        u64 touched = (1ULL << 34U) | (1ULL << 38U);
#pragma unroll 1
        for (u32 idx = static_cast<u32>(lane); idx < comp_legal_cnt; idx += 32U) {
            const int action = static_cast<int>(sh_legal[idx]);
            const int4 q0 = encode_descriptor_quad(ws.kept, action, 0);
            const int4 q1 = encode_descriptor_quad(ws.kept, action, 1);
            const int4 q2 = encode_descriptor_quad(ws.kept, action, 2);
            const int4 q3 = encode_descriptor_quad(ws.kept, action, 3);
            desc_i8_dst[idx] =
                make_uint4(pack_i8x4(q0), pack_i8x4(q1), pack_i8x4(q2), pack_i8x4(q3));
            if (q0.z >= 0 && q0.z < kPlayers) {
                touched |= (1ULL << static_cast<u32>(34 + q0.z));
            }
            if (q0.w >= 0 && q0.w < kTileTypes) {
                touched |= (1ULL << static_cast<u32>(q0.w));
            }
            if (q1.w >= 0 && q1.w < kTileTypes) {
                touched |= (1ULL << static_cast<u32>(q1.w));
            }
            if (q2.x >= 0 && q2.x < kTileTypes) {
                touched |= (1ULL << static_cast<u32>(q2.x));
            }
            if (q2.y >= 0 && q2.y < kTileTypes) {
                touched |= (1ULL << static_cast<u32>(q2.y));
            }
            if (q2.z >= 0 && q2.z < kTileTypes) {
                touched |= (1ULL << static_cast<u32>(q2.z));
            }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            touched |= __shfl_xor_sync(fast::kFullWarp, touched, off);
        }
        if (lane == 0 && archive.max_readout != nullptr) {
            archive.max_readout[comp_dec_idx] = static_cast<u8>(__popcll(touched));
        }
        return;
    }

    // Phase 3: action descriptors. One action per lane, 4 straight-line quads
    // each (no `sub` divergence), staged in shared at stride 20 u32 and flushed
    // with fully coalesced 16-byte streaming stores. 87 actions / 24 per batch =
    // 4 warp iterations instead of the 11 a lane-per-quad mapping needs.
    auto* desc_dst = reinterpret_cast<int4*>(
        out_descriptors +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kActionDescriptorInts)
    );
    // 16 i32 per action = four int4 quads.
    constexpr int kDescActions = kActionDescriptorInts / (4 * kDescQuadsPerAction);  // 87
    auto* sh_act = reinterpret_cast<int4*>(reinterpret_cast<char*>(&ws.buf) + kPhase3AlignPad);
    __syncwarp();  // Phase 2's token-row flush must finish before `buf` is reused
#pragma unroll 1
    for (int base = 0; base < kDescActions; base += kDescActionsPerBatch) {
        const int remain = kDescActions - base;
        const int batch_n = remain < kDescActionsPerBatch ? remain : kDescActionsPerBatch;
        if (lane < batch_n) {
            const int action = base + lane;
            int4* staged = sh_act + lane * kDescStageStrideQuads;
            staged[0] = encode_descriptor_quad(ws.kept, action, 0);
            staged[1] = encode_descriptor_quad(ws.kept, action, 1);
            staged[2] = encode_descriptor_quad(ws.kept, action, 2);
            staged[3] = encode_descriptor_quad(ws.kept, action, 3);
        }
        __syncwarp();
        // Flush eight actions (32 quads) per warp instruction. The low three bits
        // of the lane select the action within the batch, and the next bits select
        // the quad, so every phase of eight lanes covers all 32 banks, and the
        // 512 bytes written by one instruction are contiguous.
#pragma unroll 1
        for (int ab = 0; ab < batch_n; ab += 8) {
            const int local_a = ab + (lane & 7);
            const int sub = lane >> 3;
            if (local_a < batch_n) {
                __stcs(
                    &desc_dst[(base + local_a) * kDescQuadsPerAction + sub],
                    sh_act[local_a * kDescStageStrideQuads + sub]
                );
            }
        }
        __syncwarp();
    }
}

}  // namespace

void launch_packet_state(
    const State* states,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    int games,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::StateViewLoader, false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    packet_warp_kernel<fast::StateViewLoader, false, false>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::StateViewLoader{states},
            tokens,
            descriptors,
            CompactArchiveViews{},
            MahcuV8Sideband{},
            games
        );
}

void launch_packet_state_v8(
    const State* states,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    MahcuV8Sideband sideband,
    int games,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::StateViewLoader, false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_warp_kernel<fast::StateViewLoader, false, true>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::StateViewLoader{states},
            tokens,
            descriptors,
            CompactArchiveViews{},
            sideband,
            games
        );
}

void launch_packet_fast(
    fast::DeviceBatch batch,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::FastViewLoader, false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    packet_warp_kernel<fast::FastViewLoader, false, false>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::FastViewLoader{batch},
            tokens,
            descriptors,
            CompactArchiveViews{},
            MahcuV8Sideband{},
            batch.games
        );
}

void launch_packet_fast_v8(
    fast::DeviceBatch batch,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    MahcuV8Sideband sideband,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::FastViewLoader, false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_warp_kernel<fast::FastViewLoader, false, true>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::FastViewLoader{batch},
            tokens,
            descriptors,
            CompactArchiveViews{},
            sideband,
            batch.games
        );
}

void launch_packet_compact_fast(
    fast::DeviceBatch batch,
    CompactArchiveViews archive,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::FastViewLoader, true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_warp_kernel<fast::FastViewLoader, true, false>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::FastViewLoader{batch},
            nullptr,
            nullptr,
            archive,
            MahcuV8Sideband{},
            batch.games
        );
}

void launch_packet_compact_fast_v8(
    fast::DeviceBatch batch,
    CompactArchiveViews archive,
    MahcuV8Sideband sideband,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            packet_warp_kernel<fast::FastViewLoader, true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kPacketWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kPacketWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_warp_kernel<fast::FastViewLoader, true, true>
        <<<blocks, kPacketBlockThreads, 0, stream>>>(
            fast::FastViewLoader{batch},
            nullptr,
            nullptr,
            archive,
            sideband,
            batch.games
        );
}

}  // namespace mahcu::cuda_detail
