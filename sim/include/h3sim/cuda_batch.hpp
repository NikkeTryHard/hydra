// Host-facing CUDA batch API. The implementation lives in batch.cu; this
// header deliberately exposes no CUDA types so benchmarks and bindings can
// include it without nvcc.
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/engine.hpp"
#include "h3sim/observation.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace h3sim {

class CudaBatch {
  public:
    CudaBatch(const Tables &tables, EngineConfig config, int games, u64 base_seed,
              bool warp_layout = false);
    ~CudaBatch();
    CudaBatch(const CudaBatch &) = delete;
    CudaBatch &operator=(const CudaBatch &) = delete;
    CudaBatch(CudaBatch &&) noexcept;
    CudaBatch &operator=(CudaBatch &&) noexcept;

    [[nodiscard]] int games() const;

    // Deal the first wall of every game and put each lane in a decision state.
    void reset();

    // Run `decisions` actions per lane with the built-in self-play policy.
    void self_play(int decisions);

    // Lockstep step with host-supplied actions and generated round walls.
    // Terminated lanes are restarted before their next action.
    void step(const i32 *actions);

    // Parity entry points: the caller supplies every wall exactly as in the
    // CPU reference, so state transitions can be compared field by field.
    void reset_with_ids(const u8 *physical_ids, const int *dealers);
    void step_with_ids(const i32 *actions, const u8 *next_physical_ids);

    // Copy the current observations of all lanes to host memory.
    void observe(Observation *out);

    // Encode the actor token wire (bf16 bit patterns) and action descriptors
    // for every lane on the device. download_packet copies both to host.
    void encode_packet();
    void download_packet(std::uint16_t *tokens, std::int32_t *descriptors) const;

    // Small metadata reads used by the policy loop.
    void download_legal_masks(u8 *out);
    void download_current_players(i8 *out);
    void download_terminated(u8 *out);

    // Full state download, for parity and debugging.
    void download_states(State *out);

    // Timing helper: reset, warm up, then time `decisions` self-play actions
    // per lane. Returns seconds and the decision count actually executed.
    double time_self_play(int decisions, int warmup, int observe_each, int packet_each,
                          u64 *decision_count);

    // Phase-cooperative look-ahead: parallelise the yaku, wait masks and
    // claim rows across lanes. Refreshes the cached look-ahead fields of every
    // lane; the default self-play step still computes them inline.
    void lookahead();
    double time_lookahead(int repeats, u64 *decision_count);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace h3sim
