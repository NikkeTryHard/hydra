#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"
#include "v74_deferred_ops_detail.cuh"

namespace hydra3::v72 {
using namespace v74_detail;

__global__ void v74_vr3_opp_cv_4cat_kernel(Vr3OppCv4CatArgs a);
__global__ void v74_draw_cv37_trace_kernel(Vr3DrawCv37TraceArgs a);
__global__ void v74_draw_cv37_loss_bwd_kernel(Vr3DrawCv37LossBwdArgs a);
__global__ void v74_d3_capture_s34_kernel(D3CaptureS34Args a, int game_offset, int chunk_games);
__global__ void v74_d3_reset_finished_lanes_kernel(D3ResetFinishedLanesArgs a);
__global__ void v74_multi_util_payoffs_kernel(A4MultiUtilPayoffArgs a);
__global__ void v74_style_shaping_step_kernel(StyleShapingBonusArgs a);
__global__ void v74_style_shaping_trace_kernel(StyleShapingBonusArgs a);

void launch_v74_vr3_opp_cv_4cat(const Vr3OppCv4CatArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0 || a.actor_seat_tb == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games * kV74OppCvCategories + kThreads - 1) / kThreads);
    v74_vr3_opp_cv_4cat_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_vr3_opp_cv_4cat");
}

void launch_v74_draw_cv37_trace(const Vr3DrawCv37TraceArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.d_hat_b37_4 == nullptr || a.obs_tile37_b == nullptr ||
        a.u37_b37 == nullptr || a.draw_seat_b == nullptr || a.draw_valid_b == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_draw_cv37_trace_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_draw_cv37_trace");
}

void launch_v74_draw_cv37_loss_bwd(const Vr3DrawCv37LossBwdArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.d_hat_b37_4 == nullptr || a.obs_tile37_b == nullptr ||
        a.u37_b37 == nullptr || a.draw_seat_b == nullptr || a.draw_valid_b == nullptr ||
        a.target_dv4_b4 == nullptr || a.d_d_hat_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_draw_cv37_loss_bwd_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_draw_cv37_loss_bwd");
}

D3OorasuArchive v74_d3_archive_alloc(int capacity, bool with_prof_id4) {
    D3OorasuArchive ar{};
    if (capacity <= 0) {
        return ar;
    }
    ar.capacity = capacity;
    ck_v74(cudaMalloc(&ar.d_states, static_cast<Sz>(capacity) * sizeof(mahcu::State)), "d3 states");
    ck_v74(cudaMalloc(&ar.d_write_cursor, sizeof(U32)), "d3 write_cursor");
    ck_v74(cudaMalloc(&ar.d_total_replayed, sizeof(U32)), "d3 total_replayed");
    ck_v74(cudaMemset(ar.d_write_cursor, 0, sizeof(U32)), "d3 zero cursor");
    ck_v74(cudaMemset(ar.d_total_replayed, 0, sizeof(U32)), "d3 zero replayed");
    if (with_prof_id4) {
        const Sz bytes = static_cast<Sz>(capacity) * 4U * sizeof(std::int32_t);
        ck_v74(cudaMalloc(&ar.d_prof_id4_opt, bytes), "d3 prof_id4");
        ck_v74(cudaMemset(ar.d_prof_id4_opt, 0, bytes), "d3 zero prof_id4");
    }
    return ar;
}

void v74_d3_archive_free(D3OorasuArchive& archive) {
    if (archive.d_states != nullptr) {
        (void)cudaFree(archive.d_states);
    }
    if (archive.d_prof_id4_opt != nullptr) {
        (void)cudaFree(archive.d_prof_id4_opt);
    }
    if (archive.d_write_cursor != nullptr) {
        (void)cudaFree(archive.d_write_cursor);
    }
    if (archive.d_total_replayed != nullptr) {
        (void)cudaFree(archive.d_total_replayed);
    }
    archive = D3OorasuArchive{};
}

void v74_d3_archive_clear_async(const D3OorasuArchive& archive, cudaStream_t stream) {
    if (archive.d_write_cursor != nullptr) {
        ck_v74(cudaMemsetAsync(archive.d_write_cursor, 0, sizeof(U32), stream), "d3 clear cursor");
    }
    if (archive.d_total_replayed != nullptr) {
        ck_v74(
            cudaMemsetAsync(archive.d_total_replayed, 0, sizeof(U32), stream),
            "d3 clear replayed"
        );
    }
}

void launch_v74_d3_capture_s34(const D3CaptureS34Args& a, cudaStream_t stream) {
    if (a.games <= 0 || a.live_states == nullptr || a.archive.capacity <= 0 ||
        a.archive.d_states == nullptr || a.archive.d_write_cursor == nullptr) {
        return;
    }
    // Chunk by archive capacity so slot indices within any single launch are strictly disjoint.
    for (int off = 0; off < a.games; off += a.archive.capacity) {
        const int chunk = std::min(a.archive.capacity, a.games - off);
        const unsigned int blks =
            static_cast<unsigned int>((chunk + kWarpsPerBlk - 1) / kWarpsPerBlk);
        v74_d3_capture_s34_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(
            a,
            off,
            chunk
        );
        ck_v74(cudaGetLastError(), "v74_d3_capture_s34");
    }
}

void launch_v74_d3_reset_finished_lanes(const D3ResetFinishedLanesArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.live_states == nullptr || a.archive.capacity <= 0 ||
        a.archive.d_states == nullptr || a.archive.d_write_cursor == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_d3_reset_finished_lanes_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(
        a
    );
    ck_v74(cudaGetLastError(), "v74_d3_reset_finished_lanes");
}

void launch_v74_multi_util_payoffs(const A4MultiUtilPayoffArgs& a, cudaStream_t stream) {
    if (a.games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.games + 255) / 256);
    v74_multi_util_payoffs_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_multi_util_payoffs");
}

void launch_v74_style_shaping_bonus(const StyleShapingBonusArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0) {
        return;
    }
    if (a.actor_seat_tb == nullptr) {
        if (a.bonus4_out_tb4 == nullptr) {
            return;
        }
        const unsigned int blks = static_cast<unsigned int>((a.horizon * a.games + 255) / 256);
        v74_style_shaping_step_kernel<<<blks, 256U, 0U, stream>>>(a);
        ck_v74(cudaGetLastError(), "v74_style_shaping_step");
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.games + kThreads - 1) / kThreads);
    v74_style_shaping_trace_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_style_shaping_trace");
}

}  // namespace hydra3::v72
