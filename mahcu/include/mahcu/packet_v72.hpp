// Warp-cooperative zero-spill GPU launchers for Hydra3 v7.2 [39, 128] public wire,
// strictly public 4-byte PublicEventV72[<=72] event stream, stem-privileged [39, 144]
// critic wire (order-invariant unordered wall bag), and [4, 37] B1_CD1 true ownership targets.
// Strictly isolated from v7.1: extends v7.1 [39, 64] tokens without modifying any v7.1 kernel.
#pragma once

#include <cstdint>

#include "mahcu/common.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v72.hpp"

namespace mahcu::fast {
struct DeviceBatch;
}

namespace mahcu::cuda_detail {

struct PacketV72PublicViews {
    const u16* tok_v71_bf16 = nullptr;  // [B, 39, 64] input from v7.1 packet core
    u16* out_tok72_bf16 = nullptr;  // [B, 39, 128] output lossless v7.2 public tokens
    u32* out_events_u32 = nullptr;  // optional [B, 72] packed PublicEventV72
    i32* out_event_lens = nullptr;  // optional [B] valid event counts [0..72]
};

struct PacketV72PrivViews {
    const u16* tok_v72_bf16 = nullptr;  // [B, 39, 128] input public tokens
    u16* out_priv72_bf16 = nullptr;  // [B, 39, 144] output stem-privileged tokens
    // Optional unified [4, 37] B1_CD1 belief targets {Opp1, Opp2, Opp3, WallBag}:
    float* out_b1_cd1_4x37 = nullptr;  // optional [B, 4, 37] exact hidden tile counts
    float* out_b1_row_sums_4 = nullptr;  // optional [B, 4] hidden tile totals per zone
    float* out_b1_col_sums_37 = nullptr;  // optional [B, 37] hidden tile totals per face37
};

struct PacketV72Config {
    int games = 0;
    RuleConfig rules{};
    V72EncodeMeta meta{};
    // ADR-V72-038 (VR-1B): strip face-down ura-dora & unify live+dead wall into unseen pool U.
    bool privq_factorization_a = false;
    // Stage 2B (wire_version=6): device Tables required by v72_tenpai_dama_yaku_kernel.
    Tables tables{};
    // Runtime event buffer stride (72 for v7.2, 96 for v7.3 wire_version=7).
    int max_events = kMaxEventsV72;
};

// Thread-local scoped override so CudaBatch::encode_packet_v72_dense_async honors VR-1B
// Factorization-A without altering CudaBatch's public ABI (default false, strictly thread-local).
bool get_packet_v72_priv_factorization_a_tls() noexcept;
void set_packet_v72_priv_factorization_a_tls(bool enabled) noexcept;

struct ScopedPacketV72PrivFactorizationA {
    bool prev = false;

    explicit ScopedPacketV72PrivFactorizationA(bool enabled) noexcept
        : prev(get_packet_v72_priv_factorization_a_tls()) {
        set_packet_v72_priv_factorization_a_tls(enabled);
    }

    ~ScopedPacketV72PrivFactorizationA() {
        set_packet_v72_priv_factorization_a_tls(prev);
    }

    ScopedPacketV72PrivFactorizationA(const ScopedPacketV72PrivFactorizationA&) = delete;
    ScopedPacketV72PrivFactorizationA& operator=(const ScopedPacketV72PrivFactorizationA&) = delete;
};

void launch_packet_v72_public_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
);

void launch_packet_v72_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
);

void launch_packet_v72_priv_state(
    const State* states,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
);

void launch_packet_v72_priv_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
);

}  // namespace mahcu::cuda_detail
