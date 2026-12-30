#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../detail/v8_ptx_guards.cuh"
#endif

#ifndef HYDRA3_V8_ATTN_HD
#if defined(__CUDACC__)
#define HYDRA3_V8_ATTN_HD __host__ __device__
#else
#define HYDRA3_V8_ATTN_HD
#endif
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr int kAttnSeqLen = 39;
inline constexpr int kAttnSeqPad = 48;
inline constexpr int kAttnHeadDim = 64;
inline constexpr int kAttnKvHeads = 12;
inline constexpr int kAttnGraphEdgeTypes = 16;
inline constexpr int kAttnGraphEdgeTypesDirected = 24;
inline constexpr int kAttnWarps = 3;  // ceil(39 / 16) = 3 warps (96 threads)
inline constexpr int kAttnNTiles = 5;  // ceil(39 / 8)  = 5 tiles (cols 0..39)
inline constexpr int kAttnKSteps = 4;  // 64 / 16 = 4
inline constexpr int kAttnPSteps = 3;  // 48 / 16 = 3
inline constexpr int kAttnOTiles = 8;  // 64 / 8  = 8
inline constexpr int kAttnVecCols = 8;  // 64 BF16 / 8 BF16 per uint4 = 8
inline constexpr unsigned int kAttnFullMask = 0xFFFFFFFFU;
inline constexpr float kAttnLog2e = 1.4426950408889634f;
inline constexpr float kAttnLn2 = 0.6931471805599453f;
inline constexpr float kAttnInvSqrtD = 0.125f;  // 1 / sqrt(64)

// Exact verified edge counts for the 16-edge 39x39 Mahjong static graph bias
// (sum = 1,521 = 39 * 39; symmetric across (i, j)).
inline constexpr std::array<int, kAttnGraphEdgeTypes> kExpectedGraphEdgeCounts = {
    39,  // 0:  self_loop
    48,  // 1:  same_suit_adj_rank_1_ryanmen_penchan
    42,  // 2:  same_suit_gap_2_kanchan
    36,  // 3:  same_suit_gap_3_suji_defense
    90,  // 4:  same_suit_gap_ge4_flush_honitsu
    54,  // 5:  cross_suit_same_rank_sanshoku
    96,  // 6:  cross_suit_adj_rank_sanshoku_bridge
    12,  // 7:  cross_suit_terminals_chanta_kokushi (1 vs 9 across suits)
    12,  // 8:  wind_wind_yakuhai_suushii
    6,  // 9:  dragon_dragon_sangen
    108,  // 10: honor_terminal_or_wind_dragon (84 + 24)
    68,  // 11: tile_to_self_seat_34
    204,  // 12: tile_to_opp_seats_35_37
    68,  // 13: tile_to_match_token_38
    12,  // 14: seat_to_seat_turn_order_rank
    626,  // 15: seat_to_match_and_other_distant (8 + 324 + 294)
};

// Pure host+device 16-edge classifier over the 39 Hydra Mahjong tokens:
//   0..26  : suited tiles (suit = t / 9 in {0:m, 1:p, 2:s}, rank = t % 9)
//   27..30 : winds (E, S, W, N)
//   31..33 : dragons (White, Green, Red)
//   34     : self seat token
//   35..37 : opponent seat tokens
//   38     : match context token
HYDRA3_V8_ATTN_HD constexpr std::uint8_t graph_edge_type_39x39(int i, int j) noexcept {
    if (i == j) {
        return 0U;
    }
    const bool i_tile = (i < 34);
    const bool j_tile = (j < 34);
    if (i_tile != j_tile) {
        const int other = i_tile ? j : i;
        if (other == 34) {
            return 11U;
        }
        if (other <= 37) {
            return 12U;
        }
        return 13U;
    }
    if (!i_tile) {
        if (i <= 37 && j <= 37) {
            return 14U;
        }
        return 15U;
    }

    const bool i_suited = (i < 27);
    const bool j_suited = (j < 27);
    if (i_suited && j_suited) {
        const int si = i / 9;
        const int sj = j / 9;
        const int ri = i - si * 9;
        const int rj = j - sj * 9;
        const int dr = (ri >= rj) ? (ri - rj) : (rj - ri);
        if (si == sj) {
            if (dr == 1) {
                return 1U;
            }
            if (dr == 2) {
                return 2U;
            }
            if (dr == 3) {
                return 3U;
            }
            return 4U;
        }
        if (dr == 0) {
            return 5U;
        }
        if (dr == 1) {
            return 6U;
        }
        const bool i_term = (ri == 0 || ri == 8);
        const bool j_term = (rj == 0 || rj == 8);
        if (i_term && j_term) {
            return 7U;
        }
        return 15U;
    }

    if (!i_suited && !j_suited) {
        const bool i_wind = (i <= 30);
        const bool j_wind = (j <= 30);
        if (i_wind && j_wind) {
            return 8U;
        }
        if (!i_wind && !j_wind) {
            return 9U;
        }
        return 10U;
    }

    const int suited = i_suited ? i : j;
    const int rank = suited % 9;
    if (rank == 0 || rank == 8) {
        return 10U;
    }
    return 15U;
}

// Pure host+device 24-edge directed, S_3 suit-equivariant 39x39 Mahjong graph edge classifier
// (bit-exact replica of build_edge_type_39x39_directed in hydra3_tpu/config.py).
HYDRA3_V8_ATTN_HD constexpr std::uint8_t graph_edge_type_39x39_directed24(int i, int j) noexcept {
    if (i == j) {
        return 0U;
    }
    if (i < 27 && j < 27) {
        const int si = i / 9;
        const int ri = i - si * 9;
        const int sj = j / 9;
        const int rj = j - sj * 9;
        if (si == sj) {
            const int diff = rj - ri;
            if (diff == 1) {
                return 1U;
            }
            if (diff == -1) {
                return 2U;
            }
            if (diff == 2) {
                return 3U;
            }
            if (diff == -2) {
                return 4U;
            }
            if (diff == 3 || diff == -3) {
                return 5U;
            }
            return 6U;
        }
        if (ri == rj) {
            return 7U;
        }
        const int adr = (ri >= rj) ? (ri - rj) : (rj - ri);
        if (adr == 1) {
            return 8U;
        }
        if ((ri == 0 || ri == 8) && (rj == 0 || rj == 8)) {
            return 9U;
        }
        return 10U;
    }
    if (i >= 27 && i <= 33 && j >= 27 && j <= 33) {
        if (i <= 30 && j <= 30) {
            return 11U;
        }
        if (i >= 31 && j >= 31) {
            return 12U;
        }
        return 13U;
    }
    if (i < 27 && j >= 27 && j <= 33) {
        const int ri = i % 9;
        return (ri == 0 || ri == 8) ? 14U : 16U;
    }
    if (i >= 27 && i <= 33 && j < 27) {
        const int rj = j % 9;
        return (rj == 0 || rj == 8) ? 15U : 16U;
    }
    if (i < 34 && j >= 34) {
        if (j == 34) {
            return 17U;
        }
        if (j <= 37) {
            return 19U;
        }
        return 21U;
    }
    if (i >= 34 && j < 34) {
        if (i == 34) {
            return 18U;
        }
        if (i <= 37) {
            return 20U;
        }
        return 22U;
    }
    return 23U;
}

// Conflict-free XOR swizzle for 48x64 BF16 tiles (8 uint4 chunks per row).
HYDRA3_V8_ATTN_HD constexpr int swiz_d64(int row, int chunk) noexcept {
    return chunk ^ (row & 7);
}

// Conflict-free XOR swizzle for 48x48 BF16 tiles (6 8-BF16 chunks per row).
// Maps {0<->1, 2<->3, 4<->5}, staying strictly within [0, 5].
HYDRA3_V8_ATTN_HD constexpr int swiz_p48(int row, int tile) noexcept {
    return tile ^ ((row >> 2) & 1);
}

// Per-head QK-Clip rescale factor eta = min(1, sqrt(tau / max(s_max_qk, tau))).
HYDRA3_V8_ATTN_HD inline float compute_qk_clip_eta(float s_max_qk, float tau) noexcept {
    if (tau <= 0.0f || !(s_max_qk > tau)) {
        return 1.0f;
    }
    return std::sqrt(tau / s_max_qk);
}

// Signed-int monotonic float encoding helper for non-negative atomicMax (#466 H1).
HYDRA3_V8_ATTN_HD inline int encode_nonneg_f32_for_atomic_max(float value) noexcept {
    const float clamped = (value > 0.0f) ? value : 0.0f;
    int bits = 0;
    std::memcpy(&bits, &clamped, sizeof(bits));
    return bits;
}
}  // namespace hydra3::kernels::v8::detail
