// 100% GPU candidate-parallel, lock-free cached, zero-spill (STACK: 0) Mortal v4 SPTable
// calculator matching libriichi::algo::sp::SPCalculator (calc_tegawari=false,
// calc_shanten_down=false) and emitting observation channels 889..1011.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"
#include "mortal_sp_args.cuh"
#include "mortal_sp_common.cuh"
#include "mortal_sp_kernel_api.cuh"

namespace hydra3::ext::mortal_detail {

struct MortalSpWorkspace {
    SpCacheKey* d_cache_keys = nullptr;
    SpCacheVal* d_cache_vals = nullptr;
    SpSlotState* d_slots = nullptr;
    SpTask* d_tasks_hi = nullptr;
    SpTask* d_tasks_lo = nullptr;
    u16* d_hi_slots = nullptr;
    u16* d_lo_slots = nullptr;
    u16* d_lo_sh2_slots = nullptr;
    u16* d_lo_sh1_slots = nullptr;
    SpCacheVal* d_wave_res = nullptr;
    u32* d_wave_task_idx = nullptr;
    // [0]=n_hi, [1]=n_lo(sh==0 on Hopper), [2]=wave_total, [3]=work_cursor,
    // [4]=n_lo_sh2 (Hopper), [5]=n_lo_sh1 (Hopper), [6]=hi_group_slots (Hopper)
    u32* d_cnts = nullptr;
    u32* h_cnts = nullptr;  // pinned [2], non-Hopper only
    u32 host_launch_gen = 0U;
    std::size_t cache_slots = kL2SpCacheSlots;
    std::size_t num_sub_tables = 1U;
    u32 cache_mask = static_cast<u32>(kL2SpCacheSlots - 1ULL);
    unsigned int sm_count_u = 48U;
    unsigned int hi_workers = 48U * kHiWorkersPerSm;
    unsigned int lo_workers = 48U * kLoWorkersPerSm;
    unsigned int unified_workers = 48U * kHopperUnifiedWorkersPerSm;
    bool is_hopper = false;
    int max_b = 0;

    MortalSpWorkspace() = default;
    MortalSpWorkspace(const MortalSpWorkspace&) = delete;
    MortalSpWorkspace& operator=(const MortalSpWorkspace&) = delete;

    void allocate(int max_batch) {
        if (max_batch <= 0 || max_batch > 65535) {
            throw std::invalid_argument(
                "MortalSpWorkspace: max_batch must be in [1, 65535], got " +
                std::to_string(max_batch)
            );
        }
        max_b = max_batch;
        int dev = 0;
        int sm_count = 48;
        int cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                sm_count = 48;
            }
            if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                cc_major = 0;
            }
        } else {
            (void)cudaGetLastError();
        }
        sm_count_u = static_cast<unsigned int>(sm_count > 0 ? sm_count : 48);
        is_hopper = (cc_major == 9);

        const std::size_t b = static_cast<std::size_t>(max_b);
        auto mal = [](auto*& p, std::size_t n, bool zero) {
            const std::size_t bytes = n * sizeof(*p);
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMalloc failed");
            }
            if (zero && cudaMemset(p, 0, bytes) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMemset failed");
            }
        };

        if (is_hopper) {
            // Guarantees num_sub_tables >= (# active cached tiers) for every max_batch in
            // [1, 65535], and full 96 sub-tables (1.38 GiB on 96 GB GH200) for B >= 377.
            const std::size_t hi_grp_sz = static_cast<std::size_t>(kHopperHiGroupSlots);
            const std::size_t want_subs =
                std::min<std::size_t>(b, (b + hi_grp_sz - 1U) / hi_grp_sz + 2U);
            num_sub_tables =
                std::min<std::size_t>(kHopperMaxSubTables, std::max<std::size_t>(1U, want_subs));
            cache_slots = num_sub_tables * kHopperSubCacheSlots;
            cache_mask = kHopperSubCacheMask;
            unsigned int hopper_wps = kHopperUnifiedWorkersPerSm;
            if (const char* env_wps = std::getenv("HYDRA3_MORTAL_HOPPER_WORKERS_PER_SM");
                env_wps != nullptr && env_wps[0] != '\0') {
                char* end = nullptr;
                const long parsed = std::strtol(env_wps, &end, 10);
                if (end != env_wps && *end == '\0' && parsed >= 1L && parsed <= 32L) {
                    hopper_wps = static_cast<unsigned int>(parsed);
                }
            }
            unified_workers = sm_count_u * hopper_wps;

            mal(d_cache_keys, cache_slots, true);
            mal(d_cache_vals, cache_slots, false);
            mal(d_slots, b, false);
            mal(d_tasks_hi, b * kMaxHiTasksPerSlot, false);
            mal(d_tasks_lo, b * kMaxCandsPerSlot, false);
            mal(d_hi_slots, b, false);
            mal(d_lo_slots, b, false);
            mal(d_lo_sh2_slots, b, false);
            mal(d_lo_sh1_slots, b, false);
            mal(d_wave_res, b * kMaxHiTasksPerSlot, false);
            mal(d_wave_task_idx, b * kMaxHiTasksPerSlot, false);
            mal(d_cnts, 7U, true);
            h_cnts = nullptr;
        } else {
            hi_workers = sm_count_u * kHiWorkersPerSm;
            lo_workers = sm_count_u * kLoWorkersPerSm;
            cache_slots = kL2SpCacheSlots;
            num_sub_tables = 1U;
            cache_mask = static_cast<u32>(cache_slots - 1ULL);

            const std::size_t max_wave_tasks = static_cast<std::size_t>(std::max(
                kHiMicroWaveSlots * kMaxHiTasksPerSlot,
                kLoMicroWaveSlots * kMaxCandsPerSlot
            ));
            mal(d_cache_keys, cache_slots, true);
            mal(d_cache_vals, cache_slots, false);
            mal(d_slots, b, false);
            mal(d_tasks_hi, b * kMaxHiTasksPerSlot, false);
            mal(d_tasks_lo, b * kMaxCandsPerSlot, false);
            mal(d_hi_slots, b, false);
            mal(d_lo_slots, b, false);
            mal(d_wave_res,
                static_cast<std::size_t>(kHiMicroWaveSlots) * kMaxHiTasksPerSlot,
                false);
            mal(d_wave_task_idx, max_wave_tasks, false);
            mal(d_cnts, 4U, true);
            if (cudaMallocHost(&h_cnts, 2U * sizeof(u32)) != cudaSuccess) {
                throw std::runtime_error("MortalSpWorkspace: cudaMallocHost failed");
            }
            h_cnts[0] = 0U;
            h_cnts[1] = 0U;
        }
        host_launch_gen = 0U;
    }

    ~MortalSpWorkspace() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(d_cache_keys);
        fr(d_cache_vals);
        fr(d_slots);
        fr(d_tasks_hi);
        fr(d_tasks_lo);
        fr(d_hi_slots);
        fr(d_lo_slots);
        fr(d_lo_sh2_slots);
        fr(d_lo_sh1_slots);
        fr(d_wave_res);
        fr(d_wave_task_idx);
        fr(d_cnts);
        if (h_cnts != nullptr) {
            (void)cudaFreeHost(h_cnts);
            h_cnts = nullptr;
        }
    }
};

MortalSpWorkspace* create_mortal_sp_workspace(int max_batch) {
    auto* ws = new MortalSpWorkspace();
    try {
        ws->allocate(max_batch);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_mortal_sp_workspace(MortalSpWorkspace* ws) {
    delete ws;
}

void launch_mortal_sp_tables(
    const MortalExtractedState* d_ext,
    const mahcu::Tables& tables,
    int active_count,
    MortalSpWorkspace& sp_ws,
    float* d_obs_nchw,
    cudaStream_t stream
) {
    if (active_count <= 0)
        return;
    if (active_count > sp_ws.max_b) {
        throw std::invalid_argument("launch_mortal_sp_tables: active_count > max_batch");
    }
    auto ck_sp = [](cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    };
    auto bump_gen = [&]() {
        ++sp_ws.host_launch_gen;
        if (sp_ws.host_launch_gen >= 0x7FFFFFF0U) {
            ck_sp(
                cudaMemsetAsync(
                    sp_ws.d_cache_keys,
                    0,
                    sp_ws.cache_slots * sizeof(SpCacheKey),
                    stream
                ),
                "mortal sp zero cache keys"
            );
            sp_ws.host_launch_gen = 1U;
        }
    };

    if (sp_ws.is_hopper) {
        ck_sp(
            cudaMemsetAsync(sp_ws.d_cnts, 0, 7U * sizeof(u32), stream),
            "mortal sp zero hopper cnts"
        );
        launch_mortal_sp_prep(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_hi_slots,
             sp_ws.d_cnts,
             sp_ws.d_tasks_lo,
             sp_ws.d_lo_slots,
             sp_ws.d_cnts + 1,
             sp_ws.d_lo_sh2_slots,
             sp_ws.d_cnts + 4,
             sp_ws.d_lo_sh1_slots,
             sp_ws.d_cnts + 5,
             d_obs_nchw,
             active_count},
            static_cast<unsigned int>(active_count),
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp prep launch");

        bump_gen();

        launch_mortal_sp_hopper_build_unified(
            {sp_ws.d_slots,
             sp_ws.d_hi_slots,
             sp_ws.d_cnts,
             sp_ws.d_lo_sh2_slots,
             sp_ws.d_cnts + 4,
             sp_ws.d_lo_sh1_slots,
             sp_ws.d_cnts + 5,
             sp_ws.d_lo_slots,
             sp_ws.d_cnts + 1,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_cnts + 6,
             static_cast<u32>(sp_ws.num_sub_tables)},
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper build unified");

        launch_mortal_sp_hopper_unified_worker(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_wave_res,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.d_cnts + 6,
             sp_ws.host_launch_gen},
            sp_ws.unified_workers,
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper unified worker");

        const unsigned int max_red_blks =
            static_cast<unsigned int>(active_count) * static_cast<unsigned int>(kMaxCandsPerSlot);
        const unsigned int red_grid = std::min(max_red_blks, sp_ws.sm_count_u * 16U);
        launch_mortal_sp_hopper_hi_reduce(
            {sp_ws.d_slots, sp_ws.d_hi_slots, sp_ws.d_cnts, sp_ws.d_wave_res},
            red_grid,
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp hopper hi reduce");

        launch_mortal_sp_write_obs(
            {d_ext, sp_ws.d_slots, d_obs_nchw, active_count},
            static_cast<unsigned int>(active_count),
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp write obs");
        return;
    }

    ck_sp(cudaMemsetAsync(sp_ws.d_cnts, 0, 2U * sizeof(u32), stream), "mortal sp zero cnts");
    launch_mortal_sp_prep(
        {d_ext,
         tables,
         sp_ws.d_slots,
         sp_ws.d_tasks_hi,
         sp_ws.d_hi_slots,
         sp_ws.d_cnts,
         sp_ws.d_tasks_lo,
         sp_ws.d_lo_slots,
         sp_ws.d_cnts + 1,
         nullptr,
         nullptr,
         nullptr,
         nullptr,
         d_obs_nchw,
         active_count},
        static_cast<unsigned int>(active_count),
        stream
    );
    ck_sp(cudaGetLastError(), "mortal sp prep launch");
    ck_sp(
        cudaMemcpyAsync(
            sp_ws.h_cnts,
            sp_ws.d_cnts,
            2U * sizeof(u32),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "mortal sp d2h cnts"
    );
    ck_sp(cudaStreamSynchronize(stream), "mortal sp sync cnts");
    const int n_hi = static_cast<int>(sp_ws.h_cnts[0]);
    const int n_lo = static_cast<int>(sp_ws.h_cnts[1]);
    if (n_hi < 0 || n_hi > active_count || n_lo < 0 || n_lo > active_count) {
        throw std::runtime_error(
            "launch_mortal_sp_tables: invalid slot counts n_hi=" + std::to_string(n_hi) +
            " n_lo=" + std::to_string(n_lo) + " active_count=" + std::to_string(active_count)
        );
    }

    // Micro-wave cur_sh == 3 slots (<=12 slots/wave, L2-resident 128K cache, zero overflow!).
    for (int w0 = 0; w0 < n_hi; w0 += kHiMicroWaveSlots) {
        const int nw = std::min(kHiMicroWaveSlots, n_hi - w0);
        bump_gen();
        launch_mortal_sp_build_wave(
            {sp_ws.d_slots,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             w0,
             nw,
             1},
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp build hi wave");
        launch_mortal_sp_worker(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_hi_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             sp_ws.d_wave_res,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.cache_mask,
             sp_ws.host_launch_gen,
             w0,
             1},
            sp_ws.hi_workers,
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp worker hi wave");
        launch_mortal_sp_hi_reduce(
            {sp_ws.d_slots, sp_ws.d_hi_slots, sp_ws.d_wave_res, w0, nw},
            static_cast<unsigned int>(nw * kMaxCandsPerSlot),
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp hi reduce");
    }

    // Micro-wave cur_sh <= 2 slots (<=96 slots/wave, L2-resident 128K cache, zero overflow!).
    for (int w0 = 0; w0 < n_lo; w0 += kLoMicroWaveSlots) {
        const int nw = std::min(kLoMicroWaveSlots, n_lo - w0);
        bump_gen();
        launch_mortal_sp_build_wave(
            {sp_ws.d_slots,
             sp_ws.d_lo_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             w0,
             nw,
             0},
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp build lo wave");
        launch_mortal_sp_worker(
            {d_ext,
             tables,
             sp_ws.d_slots,
             sp_ws.d_tasks_hi,
             sp_ws.d_tasks_lo,
             sp_ws.d_lo_slots,
             sp_ws.d_wave_task_idx,
             sp_ws.d_cnts + 2,
             sp_ws.d_cnts + 3,
             nullptr,
             sp_ws.d_cache_keys,
             sp_ws.d_cache_vals,
             sp_ws.cache_mask,
             sp_ws.host_launch_gen,
             w0,
             0},
            sp_ws.lo_workers,
            stream
        );
        ck_sp(cudaGetLastError(), "mortal sp worker lo wave");
    }

    launch_mortal_sp_write_obs(
        {d_ext, sp_ws.d_slots, d_obs_nchw, active_count},
        static_cast<unsigned int>(active_count),
        stream
    );
    ck_sp(cudaGetLastError(), "mortal sp write obs");
}

}  // namespace hydra3::ext::mortal_detail
