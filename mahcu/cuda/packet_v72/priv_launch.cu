// Privileged v7.2 wire TLS toggle and launch entry points.
#include <cuda_runtime.h>

#include "common_detail.cuh"
#include "launch_detail.hpp"

namespace mahcu::cuda_detail {
namespace {
thread_local bool g_tls_privq_factorization_a = false;

}  // namespace

bool get_packet_v72_priv_factorization_a_tls() noexcept {
    return g_tls_privq_factorization_a;
}

void set_packet_v72_priv_factorization_a_tls(bool enabled) noexcept {
    g_tls_privq_factorization_a = enabled;
}

void launch_packet_v72_priv_state(
    const State* states,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    PacketV72Config eff_cfg = cfg;
    eff_cfg.privq_factorization_a =
        cfg.privq_factorization_a || cfg.meta.privq_factorization_a || g_tls_privq_factorization_a;
    launch_v72_wire_extend_priv_impl(
        false,
        fast::DeviceBatch{},
        states,
        tables,
        eff_cfg,
        views,
        blocks,
        static_cast<cudaStream_t>(stream)
    );
}

void launch_packet_v72_priv_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    PacketV72Config eff_cfg = cfg;
    eff_cfg.privq_factorization_a =
        cfg.privq_factorization_a || cfg.meta.privq_factorization_a || g_tls_privq_factorization_a;
    launch_v72_wire_extend_priv_impl(
        true,
        batch,
        nullptr,
        tables,
        eff_cfg,
        views,
        blocks,
        static_cast<cudaStream_t>(stream)
    );
}

}  // namespace mahcu::cuda_detail
