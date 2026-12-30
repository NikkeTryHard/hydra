#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

inline int MahCuTpuPool::tv_heldout_mode(int crn_group, int total_lanes) noexcept {
    return (crn_group == 4) ? ((total_lanes >= 32) ? 1 : ((total_lanes >= 8) ? 2 : 0))
                            : ((total_lanes >= 8) ? 3 : ((total_lanes >= 2) ? 4 : 0));
}

inline bool MahCuTpuPool::tv_lane_selected(
    const CohortBuffers& bf,
    int g,
    int base,
    int ho_mode,
    float c_tv,
    float p_calib,
    u64 step_seed,
    const u8* hero_mask,
    bool uniform_train,
    float* out_weight
) noexcept {
    if (bf.legal_counts.ptr[g] < 2) {
        return false;
    }
    if (hero_mask != nullptr && hero_mask[g] == 0U) {
        return false;
    }
    const int gl = base + g;
    bool is_ho = false;
    if (ho_mode == 1) {
        is_ho = (((gl >> 2) & 7) == 0);
    } else if (ho_mode == 2) {
        is_ho = ((gl >> 2) == 0);
    } else if (ho_mode == 3) {
        is_ho = ((gl & 7) == 0);
    } else if (ho_mode == 4) {
        is_ho = (gl == 0);
    }
    const float w_t = uniform_train ? 1.0F : bf.tv_weight_f32.ptr[g];
    const float p_t = is_ho ? p_calib : std::min(1.0F, c_tv * w_t);
    if (p_t <= 0.0F) {
        return false;
    }
    u64 z = step_seed + (static_cast<u64>(g) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31U);
    const float u = static_cast<float>(z >> 40U) * (1.0F / 16777216.0F);
    if (u < p_t) {
        if (out_weight != nullptr) {
            *out_weight = w_t;
        }
        return true;
    }
    return false;
}

inline void MahCuTpuPool::zero_draw_cv37_lane(CohortBuffers& bf, int g) noexcept {
    if (bf.draw_u37_u8.ptr != nullptr) {
        std::memset(
            bf.draw_u37_u8.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed),
            0,
            static_cast<std::size_t>(kTileTypesWithRed)
        );
        bf.draw_obs_tile37.ptr[g] = static_cast<i8>(-1);
        bf.draw_is_new.ptr[g] = 0U;
        bf.draw_seat.ptr[g] = 0U;
        bf.draw_is_rinshan.ptr[g] = 0U;
    }
}

inline void MahCuTpuPool::zero_aivat_lane_outputs(CohortBuffers& bf, int g) noexcept {
    const std::size_t off =
        static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
    const std::size_t bytes = 4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float);
    if (bf.aivat_step_delta.ptr != nullptr) {
        std::memset(bf.aivat_step_delta.ptr + off, 0, bytes);
    }
    if (bf.aivat_kyoku_ch20.ptr != nullptr) {
        std::memset(bf.aivat_kyoku_ch20.ptr + off, 0, bytes);
    }
    if (bf.aivat_delta28.ptr != nullptr) {
        const std::size_t off28 =
            static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivat28Channels);
        const std::size_t bytes28 = 4U * static_cast<std::size_t>(kAivat28Channels) * sizeof(float);
        std::memset(bf.aivat_delta28.ptr + off28, 0, bytes28);
        std::memset(bf.aivat_kyoku_ch28.ptr + off28, 0, bytes28);
    }
}

}  // namespace hydra3::tpu_host
