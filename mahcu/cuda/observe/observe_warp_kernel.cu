// Warp-cooperative observation encoder kernel and its two launch entry points.
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "../observe.hpp"
#include "observe_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <typename Loader>
__global__ __launch_bounds__(kObsBlockThreads, 5) void observe_warp_kernel(
    Loader loader,
    Observation* MAHCU_RESTRICT out_global,
    int games,
    Tables tables
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;

    __shared__ alignas(16) unsigned char raw_smem[kWarpsPerBlock * sizeof(WarpScratch)];
    auto& ws = *reinterpret_cast<WarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(WarpScratch)
    );
    ObsView& view = ws.view;
    auto& out = *reinterpret_cast<Observation*>(ws.obs_bytes);

    if constexpr (Loader::kBlockCoop) {
        // Block-cooperative AoSoA-32 staging. The eight warps of the block own
        // games `g_base .. g_base + 7`, which sit in eight consecutive AoSoA
        // lanes, so eight adjacent threads over a fixed field word touch 32
        // contiguous bytes instead of eight separate 4-byte stripes. Every
        // access is guarded by `g < games`; no thread leaves before the last
        // `__syncthreads()`, so a tail block keeps all 256 threads alive.
        auto* ws_all = reinterpret_cast<WarpScratch*>(raw_smem);
        const int tid = static_cast<int>(threadIdx.x);
        const int g_base = static_cast<int>(blockIdx.x) * kWarpsPerBlock;

        // Step 1: eight-game coalesced `hot` staging into each warp's obs_bytes,
        // plus the two block-uniform fills Step 3 relies on: the `seen`
        // counters (atomically bumped later) and the `action_history` -1
        // sentinel (Step 3 overwrites the live steps). Both land before the
        // barrier, so no later phase has to order them against Step 3.
        for (int idx = tid; idx < kWarpsPerBlock * fast::kHotWords;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx & 7;
            const int f = idx >> 3;
            const int g = g_base + g_off;
            if (g < games) {
                reinterpret_cast<u32*>(ws_all[g_off].obs_bytes)[f] =
                    loader.batch.hot[fast::aosoa_idx(g, fast::kHotWords, f)];
            }
        }
        for (int idx = tid; idx < kWarpsPerBlock * kAhWords;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx / kAhWords;
            const int w = idx - g_off * kAhWords;
            reinterpret_cast<u32*>(ws_all[g_off].obs_bytes)[kAhWordBegin + w] = 0xFFFFFFFFU;
        }
        for (int idx = tid; idx < kWarpsPerBlock * kTileTypes;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx / kTileTypes;
            ws_all[g_off].s.seen[idx - g_off * kTileTypes] = 0U;
        }
        __syncthreads();

        // Step 2: per-warp view extraction from the staged words, then the
        // single-pass seed of everything Step 3 does not write.
        if (game < games) {
            extract_obs_fast(
                reinterpret_cast<const u32*>(ws.obs_bytes),
                loader.batch.cold[game],
                view,
                lane
            );
            __syncwarp();
            zero_and_seed_obs<Loader::kBlockCoop>(out, ws.s.seen, lane);
            __syncwarp();
        }

        // Step 3: eight-game coalesced meld, river, and history streaming. The
        // per-game scalars come from `batch.hot` again instead of the view:
        // Step 2 zeroes `obs_bytes` and writes `view` concurrently, so reading
        // either here would need a second `__syncthreads()`. These loads hit
        // the line Step 1 already pulled.
        constexpr int kMeldSlots = kPlayers * kMaxMelds;
        constexpr int kRiverSlots = kPlayers * kMaxRiverTiles;
        const u32* MAHCU_RESTRICT hot = loader.batch.hot;
        const int g_off_t = tid & 7;
        const int li = tid >> 3;

        if (li < kMeldSlots) {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 cw_word = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
                const int cur = static_cast<int>((cw_word >> 8U) & 3U);
                WarpScratch& ws_g = ws_all[g_off_t];
                const u16 meld = loader.batch.melds[fast::aosoa_idx(g, kMeldSlots, li)];
                const int seat = li >> 2;
                const int mslot = li & 3;
                const int row = (seat - cur + kPlayers) & 3;
                auto& out_g = *reinterpret_cast<Observation*>(ws_g.obs_bytes);
                emit_meld(meld, row, mslot, out_g, ws_g.s.seen);
            }
        }

        {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 dm = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
                for (int r_idx = li; r_idx < kRiverSlots; r_idx += 32) {
                    const int p = r_idx / kMaxRiverTiles;
                    const int s = r_idx - p * kMaxRiverTiles;
                    if (s < static_cast<int>((dm >> static_cast<u32>(p * 5)) & 0x1FU)) {
                        const u16 entry =
                            loader.batch.river[fast::aosoa_idx(g, kRiverSlots, r_idx)];
                        count_river_entry(entry, ws_all[g_off_t].s.seen);
                    }
                }
            }
        }

        {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 f1 = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
                const u32 rp = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
                const int cur = static_cast<int>((f1 >> 8U) & 3U);
                const int rstep = static_cast<int>((rp >> 16U) & 0xFFU);
                WarpScratch& ws_g = ws_all[g_off_t];
                auto& out_g = *reinterpret_cast<Observation*>(ws_g.obs_bytes);
                for (int step = li; step < rstep; step += 32) {
                    const u16 h =
                        loader.batch.history[fast::aosoa_idx(g, kActionHistoryLength, step)];
                    const int p = static_cast<int>((h >> 9U) & 3U);
                    const int tsumo = static_cast<int>((h >> 7U) & 3U) - 1;
                    out_g.action_history[0][step] = static_cast<i8>((p - cur + kPlayers) & 3);
                    out_g.action_history[1][step] = static_cast<i8>(h & 0x7FU);
                    out_g.action_history[2][step] = static_cast<i8>(tsumo);
                }
            }
        }
        __syncthreads();

        if (game >= games) {
            return;
        }
    } else {
        if (game >= games) {
            return;
        }
        // Phase 0: reduce the source to the slim view. Hot words are staged in
        // `obs_bytes` and consumed before that buffer is zeroed below.
        loader.load_meta(game, view, reinterpret_cast<u32*>(ws.obs_bytes), lane);
        __syncwarp();
        zero_and_seed_obs<Loader::kBlockCoop>(out, ws.s.seen, lane);
        __syncwarp();
    }

    const int cur = static_cast<int>(view.cur);
    const u32 cur_u = static_cast<u32>(cur);
    const bool mask_discard = (view.legal[0] != 0U) || ((view.legal[1] & 0x1FU) != 0U) ||
        ((view.legal[2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
    const bool is_discard_node = (view.terminated == 0U) && mask_discard;

    // Phase 1: direct fields and the discard_shanten sentinels.
    for (int f = lane; f < kTileTypes; f += 32) {
        const i8 hc = view.hand[f];
        out.hand[f] = hc;
        out.can_win[f] = static_cast<u8>(
            f < 32 ? ((view.can_win_lo >> static_cast<u32>(f)) & 1U)
                   : ((view.can_win_hi >> static_cast<u32>(f - 32)) & 1U)
        );
        out.discard_shanten[f][0] = kShantenNotInHand;
        out.discard_shanten[f][1] = kShantenNotInHand;
        out.discard_shanten[f][2] = kShantenNotInHand;
    }

    if (lane < kPlayers) {
        const int seat = (cur + lane) & 3;
        const u32 su = static_cast<u32>(seat);
        out.scores[lane] = view.score[seat];
        out.ippatsu[lane] = static_cast<u8>((view.flags0 >> (12U + su)) & 1U);
        out.riichi[lane] = static_cast<u8>((view.flags0 >> su) & 1U);
        out.is_hand_concealed[lane] = static_cast<u8>((view.flags0 >> (24U + su)) & 1U);
    }

    if (lane < kMaxDoraIndicators) {
        out.dora_indicators[lane] = view.dora[lane];
    }

    if (lane < 3) {
        out.is_red[lane * 9 + 4] = view.red[lane] > 0U ? 1U : 0U;
    }

    if (lane == 0) {
        out.is_discard_node = is_discard_node ? 1U : 0U;
        const bool holds_draw = (view.terminated == 0U) &&
            (is_discard_node ||
             ((view.legal[2] & (1U << static_cast<u32>(kActionTsumo - 64))) != 0U));
        out.last_draw = holds_draw ? view.last_draw : static_cast<i8>(-1);
        const u32 fur_bit = ((view.flags0 >> (16U + cur_u)) | (view.flags0 >> (20U + cur_u))) & 1U;
        out.furiten = static_cast<u8>(fur_bit);
        out.round = view.round;
        out.round_limit = view.round_limit;
        out.honba = view.honba;
        out.kyotaku = view.kyotaku;
        out.prevalent_wind = static_cast<i8>(view.round / kPlayers);
        out.seat_wind = view.seat_wind[cur];
        out.wall_remaining =
            clamp_int(view.next_deck_ix - static_cast<int>(view.last_deck_ix) + 1, 0, 70);
        out.target = view.target;
        out.last_player = view.last_player >= 0
            ? static_cast<i8>((static_cast<int>(view.last_player) - cur + kPlayers) & 3)
            : static_cast<i8>(-1);
    }

    // `discard_can_win` already holds its -1 sentinels from the single-pass
    // seed, so only the faces Phase 3c actually evaluates are written again.
    // The fast path's Phase 0 already fenced its own scratch above and its
    // Phase 2 writes only `seen`, so it needs no second warp fence here.
    if constexpr (!Loader::kBlockCoop) {
        __syncwarp();
    }

    // Phase 2: stream melds, history, and river straight from the source into
    // the observation, accumulating `seen` with atomics on the fly.
    if constexpr (!Loader::kBlockCoop) {
        loader.stream_melds(game, view, out, ws.s.seen, lane);
        loader.stream_hist(game, view, out, lane);
        loader.stream_river(game, view, ws.s.seen, lane);
    }
    if (lane < kMaxDoraIndicators) {
        const int indicator = static_cast<int>(view.dora[lane]);
        if (indicator >= 0) {
            atomicAdd(&ws.s.seen[to_tile_type(indicator)], 1U);
        }
    }

    // Flush tiles_seen now: `ws.s.seen` is aliased with the Phase 3 scratch
    // below, so it must be drained before the first write to `ws.s.p3`. The
    // fast path's counters start at zero (Step 1) and Step 3 adds only melds,
    // river and dora, so the concealed hand is added here instead of being
    // seeded before Step 3 could race it.
    __syncwarp();
    for (int f = lane; f < kTileTypes; f += 32) {
        out.tiles_seen[f] = static_cast<i8>(ws.s.seen[f] + static_cast<u32>(view.hand[f]));
    }
    __syncwarp();

    // Phase 3a: base group codes, SWAR hand words, and packed full-hand stats.
    if (lane < 4) {
        if (lane < 3) {
            int code = 0;
            u32 word = 0U;
            u32 sum = 0U;
            const int base_f = lane * 9;
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                const int c = static_cast<int>(view.hand[base_f + r]);
                code += c * pow5(r);
                word |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                sum += static_cast<u32>(c);
            }
            word |= sum << 27U;
            ws.s.p3.base_code[lane] = code;
            ws.s.p3.hand_words[lane] = word;
            ws.s.p3.packed_sh[lane] =
                fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
        } else {
            int code = static_cast<int>(kSuitCodeCount);
            u32 word = 0U;
#pragma unroll
            for (int h = 0; h < 7; ++h) {
                const int c = static_cast<int>(view.hand[27 + h]);
                code += c * pow5(h + 2);
                word |= static_cast<u32>(c) << static_cast<u32>(h * 3);
            }
            ws.s.p3.base_code[3] = code;
            ws.s.p3.hand_words[3] = word;
            ws.s.p3.packed_sh[3] = fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
        }
    }

    u32 stats = 0U;
    auto accum_stats = [&](int f) {
        const int c = static_cast<int>(view.hand[f]);
        u32 s = static_cast<u32>(c);
        if (c >= 2) {
            s += 1U << 5U;
        }
        if (c > 0) {
            s += 1U << 9U;
        }
        if (is_orphan_tile(f)) {
            if (c >= 2) {
                s += 1U << 14U;
            }
            if (c > 0) {
                s += 1U << 18U;
            }
            s += static_cast<u32>(c) << 22U;
        }
        stats += s;
    };
    accum_stats(lane);
    if (lane + 32 < kTileTypes) {
        accum_stats(lane + 32);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        stats += __shfl_xor_sync(fast::kFullWarp, stats, off);
    }
    const int total_tiles = static_cast<int>(stats & 0x1FU);
    const int base_pairs = static_cast<int>((stats >> 5U) & 0xFU);
    const int base_kinds = static_cast<int>((stats >> 9U) & 0x1FU);
    const int base_orph_pairs = static_cast<int>((stats >> 14U) & 0xFU);
    const int base_orph_kinds = static_cast<int>((stats >> 18U) & 0xFU);
    const int base_orph_sum = static_cast<int>((stats >> 22U) & 0xFU);

    const u32 pres_lo = __ballot_sync(fast::kFullWarp, view.hand[lane] > 0);
    const u32 pres_hi =
        __ballot_sync(fast::kFullWarp, (lane + 32 < kTileTypes) && (view.hand[lane + 32] > 0));
    const u64 present_base = static_cast<u64>(pres_lo) | (static_cast<u64>(pres_hi & 3U) << 32U);

    __syncwarp();

    // Phase 3a1: issue the `tables.shanten` rows Phase 3c consumes *before* the
    // DP below runs. Each load is a random L2 hit (~200 cycles); parking them
    // here lets the three-group merge and the full-hand combine cover that
    // latency instead of leaving Phase 3c stalled on the long scoreboard. The
    // group/rank arithmetic below mirrors Phase 3c exactly.
    u32 pref_sh0 = 0U;
    u32 pref_sh1 = 0U;
    if (view.hand[lane] != 0) {
        const int g0 = (lane >= 27) ? 3 : (lane / 9);
        const int idx0 = lane - g0 * 9;
        const int delta0 = (g0 < 3) ? pow5(idx0) : pow5(idx0 + 2);
        pref_sh0 = fast::table_ldg(
            tables.shanten + static_cast<std::size_t>(ws.s.p3.base_code[g0] - delta0)
        );
    }
    if (lane + 32 < kTileTypes && view.hand[lane + 32] != 0) {
        const int f1 = lane + 32;
        const int g1 = (f1 >= 27) ? 3 : (f1 / 9);
        const int idx1 = f1 - g1 * 9;
        const int delta1 = (g1 < 3) ? pow5(idx1) : pow5(idx1 + 2);
        pref_sh1 = fast::table_ldg(
            tables.shanten + static_cast<std::size_t>(ws.s.p3.base_code[g1] - delta1)
        );
    }

    // Phase 3b: precompute 3-of-4 group DPs in parallel on lanes 0..3, plus full-hand shanten.
    if (lane < 4) {
        const int g = lane;
        u8 a0[5], a1[5], b0[5], b1[5], tmp0[5], tmp1[5], c0[5], c1[5];
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 1) & 3], a0, a1);
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 2) & 3], b0, b1);
        merge_shanten_dp(a0, a1, b0, b1, tmp0, tmp1);
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 3) & 3], c0, c1);
        merge_shanten_dp(tmp0, tmp1, c0, c1, ws.s.p3.other0[g], ws.s.p3.other1[g]);

        if (g == 0) {
            u8 g0_0[5], g0_1[5];
            unpack_shanten_row(ws.s.p3.packed_sh[0], g0_0, g0_1);
            const int target_sets = (total_tiles / 3) < 4 ? (total_tiles / 3) : 4;
            const int full_norm =
                combine_shanten_at_T(ws.s.p3.other0[0], ws.s.p3.other1[0], g0_0, g0_1, target_sets);
            const int missing_k = 7 - base_kinds;
            const int full_pairs = 7 - base_pairs + (missing_k > 0 ? missing_k : 0);
            const int full_orph = 14 - base_orph_kinds - (base_orph_pairs > 0 ? 1 : 0);
            int best = full_norm < full_pairs ? full_norm : full_pairs;
            best = full_orph < best ? full_orph : best;
            out.shanten_count = static_cast<i8>(best - 1);
        }
    }
    __syncwarp();

    // Phase 3c: per-face discard_shanten and discard_can_win across all 34 faces.
    const int after_tiles = total_tiles > 0 ? total_tiles - 1 : 0;
    const int target_sets_after = (after_tiles / 3) < 4 ? (after_tiles / 3) : 4;

    for (int f = lane; f < kTileTypes; f += 32) {
        const int c = static_cast<int>(view.hand[f]);
        if (c == 0) {
            continue;
        }
        const int g = (f >= 27) ? 3 : (f / 9);
        const int idx = f - g * 9;
        // Already issued in Phase 3a1; `pref_sh1` covers the `lane + 32` pass.
        const u32 packed = (f == lane) ? pref_sh0 : pref_sh1;
        u8 w0[5], w1[5];
        unpack_shanten_row(packed, w0, w1);
        const int d_norm =
            combine_shanten_at_T(ws.s.p3.other0[g], ws.s.p3.other1[g], w0, w1, target_sets_after) -
            1;

        const int p_after = base_pairs - (c == 2 ? 1 : 0);
        const int k_after = base_kinds - (c == 1 ? 1 : 0);
        const int mk_after = 7 - k_after;
        const int d_pairs = 7 - p_after + (mk_after > 0 ? mk_after : 0) - 1;

        const bool orph = is_orphan_tile(f);
        const int op_after = base_orph_pairs - ((orph && c == 2) ? 1 : 0);
        const int ok_after = base_orph_kinds - ((orph && c == 1) ? 1 : 0);
        const int d_orph = 14 - ok_after - (op_after > 0 ? 1 : 0) - 1;

        out.discard_shanten[f][0] = static_cast<i8>(d_norm);
        out.discard_shanten[f][1] = static_cast<i8>(d_pairs);
        out.discard_shanten[f][2] = static_cast<i8>(d_orph);

        if (is_discard_node) {
            u64 cw = 0ULL;
            if (d_norm <= 0 || d_pairs <= 0) {
                u32 hm = ws.s.p3.hand_words[0];
                u32 hp = ws.s.p3.hand_words[1];
                u32 hs = ws.s.p3.hand_words[2];
                u32 hz = ws.s.p3.hand_words[3];
                const u32 sub = (1U << static_cast<u32>(idx * 3)) + ((g < 3) ? (1U << 27U) : 0U);
                if (g == 0) {
                    hm -= sub;
                } else if (g == 1) {
                    hp -= sub;
                } else if (g == 2) {
                    hs -= sub;
                } else {
                    hz -= sub;
                }
                cw = fast::fast_can_win_mask(tables, hm, hp, hs, hz);
            }
            if (d_orph <= 0) {
                const int osum_after = base_orph_sum - (orph ? 1 : 0);
                const int omiss_after = 13 - ok_after;
                if (osum_after == 13 && omiss_after <= 1) {
                    if (omiss_after == 0) {
                        cw |= kOrphanBitMask;
                    } else {
                        const u64 present_after = (c == 1)
                            ? (present_base & ~(1ULL << static_cast<u32>(f)))
                            : present_base;
                        cw |= kOrphanBitMask & ~present_after;
                    }
                }
            }
            // `discard_can_win` rows are 34 bytes at face stride 34, so their
            // base byte is 0-mod-4 for odd faces and 2-mod-4 for even ones.
            // One uniform address expression covers both: a single `u16` at
            // `row + head` (bytes 32..33 for odd faces, 0..1 for even) plus
            // eight aligned `u32` stores for the other 32 bytes. That replaces
            // 34 sub-word stores per evaluated face with nine, and the eight
            // in-flight words of the ~14 active lanes land on distinct banks
            // because the 34-byte stride advances 8.5 words at a time.
            const int row_byte = kDcwByteBegin + f * kTileTypes;
            const int head = (f & 1) != 0 ? 32 : 0;
            const int body = (f & 1) != 0 ? 0 : 2;
            u8* const row = reinterpret_cast<u8*>(&out) + row_byte;
            *reinterpret_cast<u16*>(row + head) = static_cast<u16>(
                ((cw >> static_cast<u32>(head)) & 1ULL) |
                (((cw >> static_cast<u32>(head + 1)) & 1ULL) << 8)
            );
            u32* const row_words =
                reinterpret_cast<u32*>(reinterpret_cast<u8*>(&out) + row_byte + body);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                row_words[i] = spread_nibble(
                    static_cast<u32>((cw >> static_cast<u32>(body + 4 * i)) & 0xFULL)
                );
            }
        }
    }

    // Phase 4: coalesced 16-byte streaming writeback.
    __syncwarp();
    const auto* src_v = reinterpret_cast<const uint4*>(ws.obs_bytes);
    auto* dst_v = reinterpret_cast<uint4*>(out_global + game);
    constexpr int kObsVecs = static_cast<int>(sizeof(Observation) / sizeof(uint4));
    for (int i = lane; i < kObsVecs; i += 32) {
        __stcs(&dst_v[i], src_v[i]);
    }
}

}  // namespace

void launch_observe_state(
    const State* states,
    Observation* observations,
    int games,
    Tables tables,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            observe_warp_kernel<StateObsLoader>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    observe_warp_kernel<<<blocks, kObsBlockThreads, 0, stream>>>(
        StateObsLoader{states},
        observations,
        games,
        tables
    );
}

void launch_observe_fast(
    fast::DeviceBatch batch,
    Observation* observations,
    Tables tables,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            observe_warp_kernel<FastObsLoader>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    observe_warp_kernel<<<blocks, kObsBlockThreads, 0, stream>>>(
        FastObsLoader{batch},
        observations,
        batch.games,
        tables
    );
}

}  // namespace mahcu::cuda_detail
