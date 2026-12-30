#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

void run_v72_eval_refill_aivat_sanitizer_smoke(const std::string& assets_dir, std::uint64_t seed) {
    mahcu::TableSet tbl{};
    std::string err;
    if (!mahcu::load_tables(assets_dir, tbl, err)) {
        throw std::runtime_error("eval refill smoke load_tables failed: " + err);
    }
    constexpr int kB = 8;
    constexpr int kRefill = 4;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, kB, seed, false);
    batch.reset();

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "eval smoke stream");

    struct BufGuard {
        cudaStream_t st = nullptr;
        int* refill_lanes = nullptr;
        U64* refill_seeds = nullptr;
        U64* refill_rng_keys = nullptr;
        std::uint8_t* refill_swap = nullptr;
        U64* lane_seeds = nullptr;
        U64* lane_rng_keys = nullptr;
        std::uint8_t* lane_swap = nullptr;
        std::uint8_t* latched_done = nullptr;
        std::uint16_t* lane_hanchan_flags = nullptr;
        mahcu::AivatLaneState* aivat_states = nullptr;

        ~BufGuard() noexcept {
            (void)cudaFree(aivat_states);
            (void)cudaFree(lane_hanchan_flags);
            (void)cudaFree(latched_done);
            (void)cudaFree(lane_swap);
            (void)cudaFree(lane_rng_keys);
            (void)cudaFree(lane_seeds);
            (void)cudaFree(refill_swap);
            (void)cudaFree(refill_rng_keys);
            (void)cudaFree(refill_seeds);
            (void)cudaFree(refill_lanes);
            if (st != nullptr) {
                (void)cudaStreamDestroy(st);
            }
        }
    } g{stream};

    ck(cudaMalloc(&g.refill_lanes, static_cast<Sz>(kRefill) * sizeof(int)), "smoke refill_lanes");
    ck(cudaMalloc(&g.refill_seeds, static_cast<Sz>(kRefill) * sizeof(U64)), "smoke refill_seeds");
    ck(cudaMalloc(&g.refill_rng_keys, static_cast<Sz>(kRefill) * sizeof(U64)),
       "smoke refill_rng_keys");
    ck(cudaMalloc(&g.refill_swap, static_cast<Sz>(kRefill) * sizeof(std::uint8_t)),
       "smoke refill_swap");
    ck(cudaMalloc(&g.lane_seeds, static_cast<Sz>(kB) * sizeof(U64)), "smoke lane_seeds");
    ck(cudaMalloc(&g.lane_rng_keys, static_cast<Sz>(kB) * sizeof(U64)), "smoke lane_rng_keys");
    ck(cudaMalloc(&g.lane_swap, static_cast<Sz>(kB) * sizeof(std::uint8_t)), "smoke lane_swap");
    ck(cudaMalloc(&g.latched_done, static_cast<Sz>(kB) * sizeof(std::uint8_t)),
       "smoke latched_done");
    ck(cudaMalloc(&g.lane_hanchan_flags, static_cast<Sz>(kB) * sizeof(std::uint16_t)),
       "smoke lane_hanchan_flags");
    ck(cudaMalloc(&g.aivat_states, static_cast<Sz>(kB) * sizeof(mahcu::AivatLaneState)),
       "smoke aivat_states");

    ck(cudaMemsetAsync(g.lane_seeds, 0, static_cast<Sz>(kB) * sizeof(U64), stream), "zero seeds");
    ck(cudaMemsetAsync(g.lane_rng_keys, 0, static_cast<Sz>(kB) * sizeof(U64), stream), "zero keys");
    ck(cudaMemsetAsync(g.lane_swap, 0, static_cast<Sz>(kB), stream), "zero swap");
    ck(cudaMemsetAsync(g.latched_done, 1, static_cast<Sz>(kB), stream), "init done");
    ck(cudaMemsetAsync(
           g.lane_hanchan_flags,
           1,
           static_cast<Sz>(kB) * sizeof(std::uint16_t),
           stream
       ),
       "init flags");

    const std::array<int, kRefill> h_lanes{0, 1, 2, 3};
    const std::array<U64, kRefill> h_seeds{seed + 1U, seed + 2U, seed + 3U, seed + 4U};
    const std::array<U64, kRefill> h_keys{seed + 11U, seed + 12U, seed + 13U, seed + 14U};
    const std::array<std::uint8_t, kRefill> h_swap{0U, 1U, 0U, 1U};
    ck(cudaMemcpyAsync(
           g.refill_lanes,
           h_lanes.data(),
           sizeof(h_lanes),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d lanes");
    ck(cudaMemcpyAsync(
           g.refill_seeds,
           h_seeds.data(),
           sizeof(h_seeds),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d seeds");
    ck(cudaMemcpyAsync(
           g.refill_rng_keys,
           h_keys.data(),
           sizeof(h_keys),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d keys");
    ck(cudaMemcpyAsync(
           g.refill_swap,
           h_swap.data(),
           sizeof(h_swap),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d swap");

    batch.reset_with_seeds_async(g.lane_seeds, stream);
    batch.aivat_reset_async(g.aivat_states, nullptr, stream);
    mahcu::fast::DeviceBatch fast_fb{};
    mahcu::Tables fast_tbl{};
    batch.get_fast_device_handles(&fast_fb, &fast_tbl);

    v72_eval_prepare_refill_kernel<<<1U, 256U, 0U, stream>>>(
        {g.refill_lanes,
         g.refill_seeds,
         g.refill_rng_keys,
         g.refill_swap,
         kRefill,
         g.lane_seeds,
         g.lane_rng_keys,
         g.lane_swap,
         g.latched_done,
         g.lane_hanchan_flags,
         fast_fb.cold_queue,
         fast_fb.cold_count,
         g.aivat_states}
    );
    ck(cudaGetLastError(), "eval smoke prepare refill");
    mahcu::fast::launch_fast_reset_fallback(fast_fb, seed, fast_tbl, ecfg, stream);
    ck(cudaGetLastError(), "eval smoke refill reset");
    batch.mark_fast_dirty();
    batch.aivat_observe_post_step_async(g.aivat_states, stream);
    ck(cudaStreamSynchronize(stream), "eval smoke sync");
}

}  // namespace hydra3::v72
