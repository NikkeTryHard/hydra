// DrawCV-37 physical unseen-count capture kernels and CudaBatch entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {
namespace {

// Opt-in VR-3 DrawCV-37 physical U_k[0..36] + draw metadata extraction (named struct args, STACK: 0).
struct ExtractDrawCv37Args {
    u8* MAHCU_RESTRICT u37_u8;
    i8* MAHCU_RESTRICT obs_tile_i8;
    u8* MAHCU_RESTRICT is_new_draw_u8;
    u8* MAHCU_RESTRICT draw_seat_u8;
    u8* MAHCU_RESTRICT is_rinshan_u8;
    const u8* MAHCU_RESTRICT kyoku_done_b_opt;
    const u8* MAHCU_RESTRICT term_done_b_opt;
    u32* MAHCU_RESTRICT last_draw_key_b_io;
    const u32* MAHCU_RESTRICT deals_opt;
    int games;
    u8 use_red_fives;
    u8 cfg_per_seat;
    u8 enable_kan_dora;
};

constexpr int kDrawCv37WarpsPerBlock = 4;
constexpr int kDrawCv37BlockThreads = kDrawCv37WarpsPerBlock * 32;

template <bool kFromFast>
__global__ void __launch_bounds__(kDrawCv37BlockThreads, 4) mahcu_extract_draw_cv37_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    ExtractDrawCv37Args a
) {
    __shared__ u32 s_u37[kDrawCv37WarpsPerBlock][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * kDrawCv37WarpsPerBlock + warp_in_blk;
    if (g >= a.games) {
        return;
    }

    bool terminated = false;
    bool draw_next = false;
    bool after_kan = false;
    int actor = 0;
    int last_draw = -1;
    int target = -1;
    int next_deck_ix = kFirstDrawIndex;
    int n_kan_doras = 0;
    int total_kans = 0;
    u32 draw_key = 0U;
    bool per_seat = false;

    if constexpr (kFromFast) {
        (void)states;
        const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
        const u32 hz0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 0)];
        const u32 hz1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 1)];
        const u32 hz2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 2)];
        const u32 hz3 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + 3)];
        terminated = ((rp >> 28U) & 1U) != 0U;
        draw_next = ((f1 >> 27U) & 1U) != 0U;
        after_kan = ((f1 >> 29U) & 1U) != 0U;
        actor = static_cast<int>((f1 >> 8U) & 3U);
        last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
        target = static_cast<int>((f1 >> 21U) & 63U) - 1;
        next_deck_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        n_kan_doras = clamp_int(static_cast<int>((rp >> 24U) & 7U), 0, 4);
        total_kans = clamp_int(
            static_cast<int>(
                ((hz0 >> 27U) & 7U) + ((hz1 >> 27U) & 7U) + ((hz2 >> 27U) & 7U) +
                ((hz3 >> 27U) & 7U)
            ),
            0,
            kMaxKansPerRound
        );
        const u32 deal = batch.cold[g].deal;
        draw_key = ((deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
        per_seat =
            (a.cfg_per_seat != 0U) || (batch.deck[fast::deck_idx(g, kDeckPerSeatFlagOff)] != 0U);
    } else {
        (void)batch;
        const State& st = states[g];
        terminated = st.terminated;
        draw_next = st.round.draw_next;
        after_kan = st.round.can_after_kan;
        actor = static_cast<int>(st.current_player) & 3;
        last_draw = static_cast<int>(st.round.last_draw);
        target = static_cast<int>(st.round.target);
        next_deck_ix = static_cast<int>(st.round.next_deck_ix);
        n_kan_doras = clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 4);
        total_kans = clamp_int(
            static_cast<int>(st.players.n_kan[0]) + static_cast<int>(st.players.n_kan[1]) +
                static_cast<int>(st.players.n_kan[2]) + static_cast<int>(st.players.n_kan[3]),
            0,
            kMaxKansPerRound
        );
        const u32 deal = (a.deals_opt != nullptr)
            ? a.deals_opt[g]
            : static_cast<u32>(static_cast<u8>(st.round.round));
        const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(st.round.next_deck_ix))) |
            (static_cast<u32>(static_cast<u8>(st.round.last_deck_ix)) << 8U);
        draw_key = ((deal & 0xFFFFU) << 16U) | rp16;
        per_seat = (st.round.per_seat_queues != 0U);
    }

    const bool kd = (a.kyoku_done_b_opt != nullptr) && (a.kyoku_done_b_opt[g] != 0U);
    const bool td = (a.term_done_b_opt != nullptr) && (a.term_done_b_opt[g] != 0U);
    const bool dup_draw =
        (a.last_draw_key_b_io != nullptr) && (draw_key == a.last_draw_key_b_io[g]);
    const bool is_new = (!terminated) && (!kd) && (!td) && (!draw_next) && (target < 0) &&
        (last_draw >= 0) && (last_draw < kTileTypesWithRed) && (!dup_draw);

    if (!is_new) {
        if (a.u37_u8 != nullptr) {
            u8* const dst = a.u37_u8 +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed);
            dst[lane] = 0U;
            if (lane < 5) {
                dst[32 + lane] = 0U;
            }
        }
        if (lane == 0) {
            if (a.obs_tile_i8 != nullptr) {
                a.obs_tile_i8[g] = static_cast<i8>(-1);
            }
            if (a.is_new_draw_u8 != nullptr) {
                a.is_new_draw_u8[g] = 0U;
            }
            if (a.draw_seat_u8 != nullptr) {
                a.draw_seat_u8[g] = 0U;
            }
            if (a.is_rinshan_u8 != nullptr) {
                a.is_rinshan_u8[g] = 0U;
            }
            if ((kd || td) && a.last_draw_key_b_io != nullptr) {
                a.last_draw_key_b_io[g] = draw_key;
            }
        }
        return;
    }

    const bool use_red = (a.use_red_fives != 0U);
    const int obs_t37 = use_red ? last_draw : to_tile_type(last_draw);

    if (a.u37_u8 != nullptr) {
        s_u37[warp_in_blk][lane] = 0U;
        if (lane < 5) {
            s_u37[warp_in_blk][32 + lane] = 0U;
        }
        __syncwarp();

        const int hi_ix = per_seat ? kFirstDrawIndex : next_deck_ix;
        const int hi_c = (hi_ix < kPhysicalTiles - 1) ? hi_ix : (kPhysicalTiles - 1);
        const bool en_kd = (a.enable_kan_dora != 0U);

        for (int ix = lane; ix <= hi_c; ix += 32) {
            if (deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, en_kd)) {
                int raw_t = -1;
                if constexpr (kFromFast) {
                    raw_t = static_cast<int>(batch.deck[fast::deck_idx(g, ix)]);
                } else {
                    raw_t = static_cast<int>(states[g].round.deck[ix]);
                }
                if (raw_t >= 0 && raw_t < kTileTypesWithRed) {
                    const int t = use_red ? raw_t : to_tile_type(raw_t);
                    atomicAdd(&s_u37[warp_in_blk][t], 1U);
                }
            }
        }
        __syncwarp();

        if (lane == 0 && obs_t37 >= 0 && obs_t37 < kTileTypesWithRed) {
            s_u37[warp_in_blk][obs_t37] += 1U;
        }
        __syncwarp();

        u8* const dst =
            a.u37_u8 + static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed);
        dst[lane] = static_cast<u8>(s_u37[warp_in_blk][lane]);
        if (lane < 5) {
            dst[32 + lane] = static_cast<u8>(s_u37[warp_in_blk][32 + lane]);
        }
    }

    if (lane == 0) {
        if (a.obs_tile_i8 != nullptr) {
            a.obs_tile_i8[g] = static_cast<i8>(obs_t37);
        }
        if (a.is_new_draw_u8 != nullptr) {
            a.is_new_draw_u8[g] = 1U;
        }
        if (a.draw_seat_u8 != nullptr) {
            a.draw_seat_u8[g] = static_cast<u8>(actor);
        }
        if (a.is_rinshan_u8 != nullptr) {
            a.is_rinshan_u8[g] = after_kan ? 1U : 0U;
        }
        if (a.last_draw_key_b_io != nullptr) {
            a.last_draw_key_b_io[g] = draw_key;
        }
    }
}

struct SyncDrawCv37KeysArgs {
    u32* MAHCU_RESTRICT last_draw_key_b;
    const u8* MAHCU_RESTRICT mask_b_opt;
    const u32* MAHCU_RESTRICT deals_opt;
    int games;
};

template <bool kFromFast>
__global__ void __launch_bounds__(256, 4) mahcu_sync_draw_cv37_keys_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    SyncDrawCv37KeysArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    if (a.mask_b_opt != nullptr && a.mask_b_opt[g] == 0U) {
        return;
    }
    u32 draw_key = 0U;
    if constexpr (kFromFast) {
        (void)states;
        const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const u32 deal = batch.cold[g].deal;
        draw_key = ((deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);
    } else {
        (void)batch;
        const State& st = states[g];
        const u32 deal = (a.deals_opt != nullptr)
            ? a.deals_opt[g]
            : static_cast<u32>(static_cast<u8>(st.round.round));
        const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(st.round.next_deck_ix))) |
            (static_cast<u32>(static_cast<u8>(st.round.last_deck_ix)) << 8U);
        draw_key = ((deal & 0xFFFFU) << 16U) | rp16;
    }
    a.last_draw_key_b[g] = draw_key;
}

}  // namespace

void CudaBatch::extract_draw_cv37_async(
    const DrawCv37BatchOut& out,
    void* cuda_stream,
    int active_games_opt
) {
    if (!out.enabled()) {
        return;
    }
    Impl& impl = *impl_;
    if (active_games_opt == 0) {
        return;
    }
    const int n_act =
        (active_games_opt > 0 && active_games_opt < impl.games) ? active_games_opt : impl.games;
    if (n_act <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const unsigned int blocks = (static_cast<unsigned int>(n_act) +
                                 static_cast<unsigned int>(kDrawCv37WarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kDrawCv37WarpsPerBlock);
    const ExtractDrawCv37Args args{
        out.u37_u8,
        out.obs_tile_i8,
        out.is_new_draw_u8,
        out.draw_seat_u8,
        out.is_rinshan_u8,
        out.kyoku_done_b_opt,
        out.term_done_b_opt,
        out.last_draw_key_b_io,
        impl.deals,
        n_act,
        impl.config.rules.use_red_fives ? static_cast<u8>(1U) : static_cast<u8>(0U),
        impl.config.per_seat_draw_queues ? static_cast<u8>(1U) : static_cast<u8>(0U),
        impl.config.rules.enable_kan_dora ? static_cast<u8>(1U) : static_cast<u8>(0U),
    };
    if (impl.fast_valid) {
        fast::DeviceBatch fb = impl.fast_batch;
        fb.games = n_act;
        mahcu_extract_draw_cv37_kernel<true>
            <<<blocks, kDrawCv37BlockThreads, 0U, s>>>(fb, nullptr, args);
    } else {
        if (impl.states == nullptr) {
            throw std::runtime_error("extract_draw_cv37_async requires initialized CudaBatch");
        }
        impl.ensure_states_synced(s);
        mahcu_extract_draw_cv37_kernel<false>
            <<<blocks, kDrawCv37BlockThreads, 0U, s>>>(fast::DeviceBatch{}, impl.states, args);
    }
    check(cudaGetLastError(), "mahcu_extract_draw_cv37_kernel");
}

void CudaBatch::sync_draw_cv37_keys_async(
    std::uint32_t* d_last_draw_key_b,
    const std::uint8_t* d_mask_b_opt,
    void* cuda_stream
) {
    if (d_last_draw_key_b == nullptr) {
        return;
    }
    Impl& impl = *impl_;
    if (impl.games <= 0) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const unsigned int blocks = impl.extract_blocks();
    const SyncDrawCv37KeysArgs args{
        d_last_draw_key_b,
        d_mask_b_opt,
        impl.deals,
        impl.games,
    };
    if (impl.fast_valid) {
        mahcu_sync_draw_cv37_keys_kernel<true>
            <<<blocks, 256U, 0U, s>>>(impl.fast_batch, nullptr, args);
    } else {
        if (impl.states == nullptr) {
            throw std::runtime_error("sync_draw_cv37_keys_async requires initialized CudaBatch");
        }
        impl.ensure_states_synced(s);
        mahcu_sync_draw_cv37_keys_kernel<false>
            <<<blocks, 256U, 0U, s>>>(fast::DeviceBatch{}, impl.states, args);
    }
    check(cudaGetLastError(), "mahcu_sync_draw_cv37_keys_kernel");
}

}  // namespace mahcu
