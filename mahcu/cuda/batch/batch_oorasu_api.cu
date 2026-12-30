// All-Last (Oorasu) decision metadata extraction kernel and CudaBatch entry point.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {
namespace {

struct ExtractOorasuArgs {
    const std::uint32_t* MAHCU_RESTRICT rows;
    const std::uint16_t* MAHCU_RESTRICT slot;
    const std::uint8_t* MAHCU_RESTRICT seat;
    MahcuOorasuMeta* MAHCU_RESTRICT out;
    std::uint32_t* MAHCU_RESTRICT any_active;
    int n_rows;
    bool enable_kiriage_mangan;
};

__global__ void extract_v71_oorasu_meta_kernel(fast::DeviceBatch batch, ExtractOorasuArgs a) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= a.n_rows) {
        return;
    }
    const std::uint32_t row = (a.rows != nullptr) ? a.rows[i] : static_cast<std::uint32_t>(i);
    const int g = static_cast<int>(a.slot[row]);
    MahcuOorasuMeta m{};
    if (g < 0 || g >= batch.games) {
        a.out[i] = m;
        return;
    }
    const fast::ColdMeta& cm = batch.cold[g];
    const u32 f0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const u32 m2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    const int seat = static_cast<int>(a.seat[row] & 3U);
    const int dlr = static_cast<int>((f1 >> 10U) & 3U);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int rnd = static_cast<int>(cm.round);
    const int rlim = static_cast<int>(cm.round_limit);
    const bool is_al = (rnd >= rlim);
    const bool can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
    const bool can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const int lw = clamp_int(next_ix - last_ix + 1, 0, 70);
    const bool rii = ((f0 >> static_cast<u32>(seat)) & 1U) != 0U;

    m.valid = 1U;
    m.is_all_last = is_al ? 1U : 0U;
    m.seat = static_cast<u8>(seat);
    m.dealer = static_cast<u8>(dlr);
    m.round_num = static_cast<u8>(rnd < 0 ? 0 : (rnd > 255 ? 255 : rnd));
    m.kyotaku = static_cast<u8>(cm.kyotaku < 0 ? 0 : (cm.kyotaku > 255 ? 255 : cm.kyotaku));
    m.honba = static_cast<u8>(cm.honba < 0 ? 0 : (cm.honba > 255 ? 255 : cm.honba));
    m.live_wall = static_cast<u8>(lw);
    m.riichi_accepted = rii ? 1U : 0U;
    m.can_ron = can_ron ? 1U : 0U;
    m.can_tsumo = can_tsumo ? 1U : 0U;
    m.ron_target_seat = (can_ron && last_p >= 0 && last_p < 4) ? static_cast<u8>(last_p) : 255U;
    for (int p = 0; p < kPlayers; ++p) {
        m.init_wind4[p] = static_cast<u8>(cm.init_wind[p] & 3);
        m.scores4[p] = cm.score[p] * 100;
    }
    if (is_al && (can_ron || can_tsumo)) {
        bool pure_first_turn = false;
        if (can_tsumo && !can_ron) {
            int total_melds = 0;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz_p = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
                total_melds += static_cast<int>((hz_p >> 24U) & 7U);
            }
            pure_first_turn = ((kFirstDrawIndex - next_ix) <= kPlayers) && (total_melds == 0);
        }
        const bool hand_yak = (cm.fu[seat][kWinCurrentTile] == 0);
        const bool is_yak = hand_yak || pure_first_turn;
        const bool ippatsu = (((f0 >> static_cast<u32>(12 + seat)) & 1U) != 0U) && rii;
        const bool dbl_rii = ((f0 >> static_cast<u32>(8 + seat)) & 1U) != 0U;
        const bool robbing = ((f1 >> 28U) & 1U) != 0U;
        const bool after_kan = ((f1 >> 29U) & 1U) != 0U;
        const bool haitei = ((f1 >> 30U) & 1U) != 0U;
        i32 fan = cm.fan[seat][kWinCurrentTile];
        if (can_tsumo && !can_ron) {
            if (hand_yak) {
                fan += pure_first_turn ? 1 : 0;
            } else if (pure_first_turn) {
                fan = 1;
            }
        }
        const i32 fu = is_yak ? 0 : cm.fu[seat][kWinCurrentTile];
        if (!is_yak) {
            if (can_ron) {
                fan += (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) + (robbing ? 1 : 0) +
                    ((haitei && !robbing) ? 1 : 0);
            } else {
                fan += (after_kan ? 1 : 0) + (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) +
                    ((haitei && !after_kan) ? 1 : 0);
            }
        }
        const i32 b0 = yaku_score(fan, fu, a.enable_kiriage_mangan);
        const i32 b1 = is_yak ? b0 : yaku_score(fan + 1, fu, a.enable_kiriage_mangan);
        if (can_ron) {
            m.ron_pts = win_score(b0, seat == dlr) * 100;
            m.ron_pts_ura1 = win_score(b1, seat == dlr) * 100;
        }
        if (can_tsumo) {
            m.tsumo_basic_pts = b0;
            m.tsumo_basic_ura1 = b1;
        }
        m.win_han = static_cast<u8>(fan < 0 ? 0 : (fan > 255 ? 255 : fan));
        m.win_fu = static_cast<u8>(fu < 0 ? 0 : (fu > 255 ? 255 : fu));
        m.win_yakuman = is_yak ? 1U : 0U;
        if (a.any_active != nullptr && (m.ron_pts > 0 || m.tsumo_basic_pts > 0)) {
            atomicOr(a.any_active, 1U);
        }
    }
    a.out[i] = m;
}

}  // namespace

void CudaBatch::extract_v71_oorasu_meta_async(
    const std::uint32_t* d_rows,
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    int n_rows,
    MahcuOorasuMeta* d_out,
    std::uint32_t* d_any_active,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_v71_oorasu_meta_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (n_rows <= 0 || d_slot == nullptr || d_seat == nullptr || d_out == nullptr) {
        return;
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (d_any_active != nullptr) {
        check(cudaMemsetAsync(d_any_active, 0, sizeof(std::uint32_t), s), "zero oorasu any");
    }
    const auto blocks = static_cast<unsigned int>((n_rows + 255) / 256);
    const ExtractOorasuArgs args{
        d_rows,
        d_slot,
        d_seat,
        d_out,
        d_any_active,
        n_rows,
        impl.config.rules.enable_kiriage_mangan
    };
    extract_v71_oorasu_meta_kernel<<<blocks, 256U, 0U, s>>>(impl.fast_batch, args);
    check(cudaGetLastError(), "extract_v71_oorasu_meta_kernel");
}

}  // namespace mahcu
