#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "batch_detail.cuh"
#include "batch_impl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu {

void CudaBatch::Impl::launch_kan_and_reset_concurrent(cudaStream_t target_stream) {
    cudaStream_t s = (target_stream != nullptr) ? target_stream : stream;
    check(cudaEventRecord(ev_fork, s), "ev_fork record");
    check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "aux wait fork");
    check(cudaStreamWaitEvent(aux2_stream, ev_fork, 0), "aux2 wait fork");
    fast::launch_fast_kan_with_rules(fast_batch, tables, config.rules, aux_stream);
    check(cudaGetLastError(), "fast_kan_kernel");
    // The yaku commit shares no lane with kan or reset work (a lane carries
    // exactly one cold mode), so it gets its own stream and the cold step
    // below waits for both joins.
    fast::launch_fast_yaku_discard(fast_batch, tables, config, aux2_stream);
    check(cudaGetLastError(), "fast_yaku_discard_kernel");
    check(cudaEventRecord(ev_join, aux_stream), "ev_join record");
    check(cudaEventRecord(ev_join2, aux2_stream), "ev_join2 record");
    fast::launch_fast_round_reset(fast_batch, tables, base_seed, config, s);
    check(cudaGetLastError(), "fast_round_reset_kernel");
    check(cudaStreamWaitEvent(s, ev_join, 0), "stream wait join");
    check(cudaStreamWaitEvent(s, ev_join2, 0), "stream wait join2");
}

void CudaBatch::Impl::launch_observe_and_packet(bool do_observe, bool do_packet) {
    if (do_observe && do_packet) {
        check(cudaEventRecord(ev_fork, stream), "ev_fork obs/pkt");
        check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "aux wait obs/pkt");
        cuda_detail::launch_observe_fast(fast_batch, observations, tables, aux_stream);
        check(cudaGetLastError(), "observe_fast_kernel");
        check(cudaEventRecord(ev_join, aux_stream), "ev_join obs/pkt");
        cuda_detail::launch_packet_fast(fast_batch, token_bits, descriptors, stream);
        check(cudaGetLastError(), "packet_fast_kernel");
        check(cudaStreamWaitEvent(stream, ev_join, 0), "stream wait obs/pkt");
    } else if (do_observe) {
        cuda_detail::launch_observe_fast(fast_batch, observations, tables, stream);
        check(cudaGetLastError(), "observe_fast_kernel");
    } else if (do_packet) {
        cuda_detail::launch_packet_fast(fast_batch, token_bits, descriptors, stream);
        check(cudaGetLastError(), "packet_fast_kernel");
    }
}

void CudaBatch::Impl::run_fast_self_play(int decisions) {
    ensure_fast();
    if (!fast_valid) {
        fast::launch_pack_states(states, deals, base_seed, fast_batch, stream);
        check(cudaGetLastError(), "pack_states");
        fast_valid = true;
    }
    const int kBurst = (decisions >= 128) ? 96 : 32;
    const u32 num_warps = static_cast<u32>((games + 31) / 32);
    const u32 drain_threshold = (num_warps / 64U) > 16U ? (num_warps / 64U) : 16U;
    const int initial_rounds = (decisions + kBurst - 1) / kBurst + 1;
    bool first = true;
    for (int r = 0; r < initial_rounds; ++r) {
        check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
        fast::launch_fast_hot_burst_with_rules(
            fast_batch,
            tables,
            decisions,
            kBurst,
            base_seed,
            first,
            config.rules,
            stream,
            config.per_seat_draw_queues
        );
        check(cudaGetLastError(), "self_play_hot_kernel");
        launch_kan_and_reset_concurrent();
        fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
        check(cudaGetLastError(), "self_play_cold_kernel");
        first = false;
    }
    while (true) {
        check(
            cudaMemcpyAsync(
                h_unfinished,
                fast_batch.unfinished,
                sizeof(u32),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "copy unfinished"
        );
        check(cudaStreamSynchronize(stream), "sync unfinished");
        const u32 rem_warps = *h_unfinished;
        if (rem_warps == 0U) {
            break;
        }
        if (rem_warps <= drain_threshold) {
            fast::launch_fast_drain_stragglers(
                fast_batch,
                tables,
                config,
                base_seed,
                decisions,
                stream
            );
            check(cudaGetLastError(), "drain_stragglers_kernel");
            break;
        }
        check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
        fast::launch_fast_hot_burst_with_rules(
            fast_batch,
            tables,
            decisions,
            kBurst,
            base_seed,
            false,
            config.rules,
            stream,
            config.per_seat_draw_queues
        );
        check(cudaGetLastError(), "self_play_hot_kernel");
        launch_kan_and_reset_concurrent();
        fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, decisions, stream);
        check(cudaGetLastError(), "self_play_cold_kernel");
    }
    fast_dirty = true;
}

void CudaBatch::Impl::run_fast_self_play_per_decision(
    int decisions,
    bool do_observe,
    bool do_packet
) {
    ensure_fast();
    if (do_observe) {
        ensure_observations();
    }
    if (do_packet) {
        ensure_packet();
    }
    if (!fast_valid) {
        fast::launch_pack_states(states, deals, base_seed, fast_batch, stream);
        check(cudaGetLastError(), "pack_states");
        fast_valid = true;
    }
    if (decisions <= 0) {
        return;
    }
    // d = 0: initialize RNG & step 1 decision directly on stream
    check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
    fast::launch_fast_hot_burst_with_rules(
        fast_batch,
        tables,
        1,
        1,
        base_seed,
        true,
        config.rules,
        stream,
        config.per_seat_draw_queues
    );
    check(cudaGetLastError(), "self_play_hot_kernel");
    launch_kan_and_reset_concurrent();
    fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, 1, stream);
    check(cudaGetLastError(), "self_play_cold_kernel");
    launch_observe_and_packet(do_observe, do_packet);

    if (decisions > 1) {
        const int gkey = (do_observe ? 1 : 0) | (do_packet ? 2 : 0);
        if (per_dec_graphs[gkey] == nullptr) {
            cudaGraph_t graph = nullptr;
            check(
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                "begin graph capture"
            );
            check(cudaMemsetAsync(fast_counters, 0, 6U * sizeof(u32), stream), "zero counters");
            fast::launch_fast_hot_burst_with_rules(
                fast_batch,
                tables,
                -1,
                1,
                base_seed,
                false,
                config.rules,
                stream,
                config.per_seat_draw_queues
            );
            check(cudaGetLastError(), "self_play_hot_kernel");
            launch_kan_and_reset_concurrent();
            fast::launch_fast_cold_step(fast_batch, tables, config, base_seed, -1, stream);
            check(cudaGetLastError(), "self_play_cold_kernel");
            launch_observe_and_packet(do_observe, do_packet);
            check(cudaStreamEndCapture(stream, &graph), "end graph capture");
            check(cudaGraphInstantiate(&per_dec_graphs[gkey], graph, 0), "graph instantiate");
            check(cudaGraphDestroy(graph), "graph destroy");
        }
        for (int d = 1; d < decisions; ++d) {
            check(cudaGraphLaunch(per_dec_graphs[gkey], stream), "graph launch");
        }
    }
    fast_dirty = true;
}

}  // namespace mahcu
