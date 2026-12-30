// Fused v7.2 dense packet append kernel and CudaBatch entry point.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {
namespace {

struct EarlyCompactDescEvArgs {
    const std::int8_t* MAHCU_RESTRICT dense_desc;
    std::int8_t* MAHCU_RESTRICT compact_desc;
    std::uint32_t* MAHCU_RESTRICT offsets_out;
    std::uint8_t* MAHCU_RESTRICT lc_out;
    std::uint32_t* MAHCU_RESTRICT d_tc2;
    int games;
    std::uint32_t cap_cands;
    int ev_cap;
    std::uint8_t compute_evlen;
};

// Early descriptor compaction + bit-exact event_lens max reduction (4 warps/CTA, STACK: 0).
// Runs immediately after v7.1 core so [total_cands, max_evlen] D2H + event record overlap
// behind ~1.8 ms of v7.2 public/tenpai/dama + v7.3 + v7.2 priv + B2 GPU work.
template <bool kFromFast>
__global__ void __launch_bounds__(128, 6) early_compact_desc_evlen_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    EarlyCompactDescEvArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }

    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<std::size_t>(g) * static_cast<std::size_t>(kNumActionsV71) * 16U
    );
    const u32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    constexpr u32 kFull = 0xFFFFFFFFU;

    const auto probe = [&](int p_chunk) -> u32 {
        const int act = p_chunk * 32 + lane;
        const bool ok = (act < kNumActionsV71) &&
            (a.dense_desc
                 [(static_cast<std::size_t>(g) * static_cast<std::size_t>(kNumActionsV71) +
                   static_cast<std::size_t>(act)) *
                  16U] >= 0);
        return __ballot_sync(kFull, ok);
    };
    const u32 m0 = probe(0);
    const u32 m1 = probe(1);
    const u32 m2 = probe(2);
    const u32 m3 = probe(3);
    const u32 c0 = static_cast<u32>(__popc(m0));
    const u32 c1 = static_cast<u32>(__popc(m1));
    const u32 c2 = static_cast<u32>(__popc(m2));
    const u32 c3 = static_cast<u32>(__popc(m3));
    const u32 lc = c0 + c1 + c2 + c3;

    int n_ev_loc = 0;
    if (a.compute_evlen != 0U) {
        int rstep = 0;
        int n_dora = 1;
        if constexpr (kFromFast) {
            (void)states;
            const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
            rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
        } else {
            (void)batch;
            const State& st = states[g];
            rstep = clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            n_dora = clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
        }
        if (lane == 0) {
            for (int d = 0; d < n_dora; ++d) {
                int di = -1;
                if constexpr (kFromFast) {
                    di = static_cast<int>(batch.cold[g].dora_indicators[d]);
                } else {
                    di = static_cast<int>(states[g].round.dora_indicators[d]);
                }
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++n_ev_loc;
                }
            }
        }
        if (rstep > 0) {
            for (int stp = lane; stp < rstep; stp += 32) {
                int act = 0;
                if constexpr (kFromFast) {
                    const u16 w = batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
                    act = static_cast<int>(w & 0x7FU);
                } else {
                    act = static_cast<int>(states[g].round.action_history[1][stp]) & 0x7F;
                }
                if ((act >= 0 && act < kTileTypesWithRed) || act == kActionRiichi ||
                    is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)) {
                    ++n_ev_loc;
                }
            }
        } else if (lane < kPlayers) {
            const int p_seat = lane;
            int dcp = 0;
            int mcp = 0;
            if constexpr (kFromFast) {
                const u32 dm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
                const u32 hz =
                    batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p_seat)];
                dcp = static_cast<int>((dm >> static_cast<u32>(p_seat * 5)) & 31U);
                mcp = static_cast<int>((hz >> 24U) & 7U);
            } else {
                dcp = static_cast<int>(states[g].players.discard_counts[p_seat]);
                mcp = static_cast<int>(states[g].players.meld_counts[p_seat]);
            }
            for (int s_slot = 0; s_slot < dcp && s_slot < kMaxRiverTiles; ++s_slot) {
                u16 rv = kEmptyRiver;
                if constexpr (kFromFast) {
                    rv = batch.river[fast::aosoa_idx(g, 96, p_seat * kMaxRiverTiles + s_slot)];
                } else {
                    rv = states[g].players.river[p_seat][s_slot];
                }
                if (river_tile(rv) >= 0) {
                    n_ev_loc += river_is_riichi(rv) ? 2 : 1;
                }
            }
            for (int m_slot = 0; m_slot < mcp && m_slot < kMaxMelds; ++m_slot) {
                u16 mw = kEmptyMeld;
                if constexpr (kFromFast) {
                    mw = batch.melds[fast::aosoa_idx(g, 16, p_seat * kMaxMelds + m_slot)];
                } else {
                    mw = states[g].players.melds[p_seat][m_slot];
                }
                if (!meld_is_empty(mw)) {
                    ++n_ev_loc;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n_ev_loc += __shfl_xor_sync(kFull, n_ev_loc, off);
        }
    }

    u32 base = 0U;
    if (lane == 0) {
        if (a.compute_evlen != 0U) {
            const int n_ev = (n_ev_loc < a.ev_cap) ? n_ev_loc : a.ev_cap;
            if (n_ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<u32>(n_ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFull, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }

    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const auto emit = [&](int p_chunk, u32 mask_p, u32 pref) {
        if (((mask_p >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const int act = p_chunk * 32 + lane;
            const u32 idx = base + pref + static_cast<u32>(__popc(mask_p & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
    };
    emit(0, m0, 0U);
    emit(1, m1, c0);
    emit(2, m2, c0 + c1);
    emit(3, m3, c0 + c1 + c2);
}

}  // namespace

void CudaBatch::encode_packet_v72_dense_async(
    const PacketV72DenseViews& views,
    void* cuda_stream,
    int active_games_opt
) {
    Impl& impl = *impl_;
    if (!impl.fast_valid && (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr)) {
        throw std::runtime_error(
            "encode_packet_v72_dense_async b2_wait_u64/b2_danger_u64 requires fast-valid CudaBatch"
        );
    }
    const int n_act =
        (active_games_opt >= 0 && active_games_opt < impl.games) ? active_games_opt : impl.games;
    if (n_act <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    // 1. Produce v7.1 [39, 64] BF16 tokens + [125, 16] i8 descriptors for lanes [0..n_act-1]
    PacketV71DenseViews v71v{};
    v71v.tokens_bf16 = views.tok_v71_bf16;
    v71v.desc_i8 = views.desc_i8;
    if (n_act == impl.games) {
        encode_packet_v71_dense_async(v71v, s);
    } else {
        impl.ensure_shanten_v71();
        if (impl.fast_valid) {
            fast::DeviceBatch fb = impl.fast_batch;
            fb.games = n_act;
            cuda_detail::launch_packet_v71_shanten_fast(
                fb,
                impl.tables,
                impl.device_shanten_v71,
                v71v.public_view_mask,
                s
            );
            check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
            cuda_detail::launch_packet_v71_core_dense_fast(
                fb,
                impl.device_shanten_v71,
                v71v,
                impl.config.rules,
                s
            );
            check(cudaGetLastError(), "packet_v71_core_dense_fast_kernel");
        } else {
            impl.ensure_states_synced(s);
            cuda_detail::launch_packet_v71_shanten_state(
                impl.states,
                n_act,
                impl.tables,
                impl.device_shanten_v71,
                v71v.public_view_mask,
                s
            );
            check(cudaGetLastError(), "packet_v71_shanten_state_kernel");
            cuda_detail::launch_packet_v71_core_dense_state(
                impl.states,
                n_act,
                impl.device_shanten_v71,
                v71v,
                impl.config.rules,
                s
            );
            check(cudaGetLastError(), "packet_v71_core_dense_state_kernel");
        }
    }

    // 2. Extend to lossless v7.2 [39, 128] public wire + strictly public PublicEventV72[<=max_events]
    const int eff_max_events = (views.max_events > 1) ? views.max_events : kMaxEventsV72;
    const bool early_compact =
        (views.compact_desc_i8 != nullptr && views.compact_offsets != nullptr &&
         views.compact_lc != nullptr && views.d_tc2_out != nullptr &&
         views.compact_cap_cands > 0U && views.desc_i8 != nullptr);
    if (early_compact) {
        const bool want_evlen = (views.events_u32 != nullptr && views.event_lens != nullptr);
        check(cudaMemsetAsync(views.d_tc2_out, 0, 2U * sizeof(std::uint32_t), s), "early zero tc2");
        const EarlyCompactDescEvArgs eca{
            views.desc_i8,
            views.compact_desc_i8,
            views.compact_offsets,
            views.compact_lc,
            views.d_tc2_out,
            n_act,
            views.compact_cap_cands,
            eff_max_events,
            want_evlen ? static_cast<std::uint8_t>(1U) : static_cast<std::uint8_t>(0U)
        };
        const unsigned int ec_blocks = static_cast<unsigned int>((n_act + 3) / 4);
        if (impl.fast_valid) {
            fast::DeviceBatch fb_ec = impl.fast_batch;
            fb_ec.games = n_act;
            early_compact_desc_evlen_kernel<true><<<ec_blocks, 128U, 0U, s>>>(fb_ec, nullptr, eca);
        } else {
            impl.ensure_states_synced(s);
            early_compact_desc_evlen_kernel<false>
                <<<ec_blocks, 128U, 0U, s>>>(fast::DeviceBatch{}, impl.states, eca);
        }
        check(cudaGetLastError(), "early_compact_desc_evlen_kernel");
        if (views.h_tc2_pinned != nullptr) {
            check(
                cudaMemcpyAsync(
                    views.h_tc2_pinned,
                    views.d_tc2_out,
                    2U * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToHost,
                    s
                ),
                "early d2h tc2"
            );
        }
        if (views.tc2_ready_event != nullptr) {
            check(
                cudaEventRecord(static_cast<cudaEvent_t>(views.tc2_ready_event), s),
                "early rec tc2"
            );
        }
    }

    cuda_detail::PacketV72Config pcfg{};
    pcfg.games = n_act;
    pcfg.rules = impl.config.rules;
    pcfg.tables = impl.tables;
    pcfg.max_events = eff_max_events;
    cuda_detail::PacketV72PublicViews pubv{};
    pubv.tok_v71_bf16 = views.tok_v71_bf16;
    pubv.out_tok72_bf16 = views.tok_v72_pub_bf16;
    pubv.out_events_u32 = views.events_u32;
    pubv.out_event_lens = views.event_lens;

    const bool want_reading =
        (views.reading_opp_f32 != nullptr || views.reading_tile_f32 != nullptr);
    const bool want_v73 =
        (views.tok_ext_bf16 != nullptr || views.cand_feat_bf16 != nullptr ||
         views.enable_s3_equiv || want_reading);
    cuda_detail::PacketV73Config v73cfg{};
    cuda_detail::PacketV73Views v73v{};
    if (want_v73) {
        v73cfg.games = n_act;
        v73cfg.max_events = eff_max_events;
        v73cfg.enable_s3_equiv = views.enable_s3_equiv;
        v73cfg.emit_reading_targets = want_reading;
        v73cfg.rules = impl.config.rules;
        v73cfg.tables = impl.tables;
        v73v.tok_v72_pub_bf16 = views.tok_v72_pub_bf16;
        if (early_compact) {
            v73v.desc_i8 = views.compact_desc_i8;
            v73v.offsets = views.compact_offsets;
            v73v.legal_count = views.compact_lc;
        } else {
            v73v.desc_i8 = views.desc_i8;
        }
        v73v.out_tok_ext_bf16 = views.tok_ext_bf16;
        v73v.out_cand_feat_bf16 = views.cand_feat_bf16;
        v73v.out_reading_opp_f32 = views.reading_opp_f32;
        v73v.out_reading_tile_f32 = views.reading_tile_f32;
    }

    const bool want_priv = (views.tok_v72_priv_bf16 != nullptr || views.b1_cd1_4x37 != nullptr);
    cuda_detail::PacketV72PrivViews privv{};
    privv.tok_v72_bf16 = views.tok_v72_pub_bf16;
    privv.out_priv72_bf16 = views.tok_v72_priv_bf16;
    privv.out_b1_cd1_4x37 = views.b1_cd1_4x37;
    privv.out_b1_row_sums_4 = views.b1_row_sums_4;
    privv.out_b1_col_sums_37 = views.b1_col_sums_37;

    if (impl.fast_valid) {
        fast::DeviceBatch fb = impl.fast_batch;
        fb.games = n_act;
        cuda_detail::launch_packet_v72_public_fast(fb, pcfg, pubv, s);
        check(cudaGetLastError(), "packet_v72_public_fast");
        if (want_v73) {
            cuda_detail::launch_packet_v73_public_fast_ex(
                fb,
                v73cfg,
                v73v,
                impl.device_shanten_v71,
                views.event_lens,
                s
            );
            check(cudaGetLastError(), "packet_v73_public_fast");
        }
        if (want_priv) {
            cuda_detail::launch_packet_v72_priv_fast(fb, impl.tables, pcfg, privv, s);
            check(cudaGetLastError(), "packet_v72_priv_fast");
        }
        if (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr) {
            cuda_detail::launch_extract_v72_b2_wait_danger(
                fb,
                impl.tables,
                impl.config.rules,
                views.b2_wait_u64,
                views.b2_danger_u64,
                s
            );
            check(cudaGetLastError(), "extract_v72_b2_wait_danger");
        }
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_packet_v72_public_state(impl.states, pcfg, pubv, s);
        check(cudaGetLastError(), "packet_v72_public_state");
        if (want_v73) {
            cuda_detail::launch_packet_v73_public_state_ex(
                impl.states,
                v73cfg,
                v73v,
                impl.device_shanten_v71,
                views.event_lens,
                s
            );
            check(cudaGetLastError(), "packet_v73_public_state");
        }
        if (want_priv) {
            cuda_detail::launch_packet_v72_priv_state(impl.states, impl.tables, pcfg, privv, s);
            check(cudaGetLastError(), "packet_v72_priv_state");
        }
        if (views.b2_wait_u64 != nullptr || views.b2_danger_u64 != nullptr) {
            cuda_detail::launch_extract_v72_b2_wait_danger_state(
                impl.states,
                n_act,
                impl.tables,
                impl.config.rules,
                views.b2_wait_u64,
                views.b2_danger_u64,
                s
            );
            check(cudaGetLastError(), "extract_v72_b2_wait_danger_state");
        }
    }
}

}  // namespace mahcu
