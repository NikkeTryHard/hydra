#include "v71_ddp_dma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "v71/runtime/ddp_dma_kernels.cuh"

namespace hydra3::v71::ddp_detail {

namespace {

constexpr std::size_t kInlineRanks = 16U;

struct ScopedDevRestore {
    int prev = 0;
    bool active = false;

    ScopedDevRestore() noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedDevRestore() noexcept {
        if (active) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedDevRestore(const ScopedDevRestore&) = delete;
    ScopedDevRestore& operator=(const ScopedDevRestore&) = delete;
    ScopedDevRestore(ScopedDevRestore&&) = delete;
    ScopedDevRestore& operator=(ScopedDevRestore&&) = delete;
};

void compute_ring_slices(
    std::size_t numel,
    std::size_t world,
    std::size_t* off,
    std::size_t* len,
    std::size_t& max_len
) noexcept {
    max_len = 0U;
    const std::size_t q4 = numel / 4U;
    const bool align4 = (q4 >= world);
    for (std::size_t s = 0U; s < world; ++s) {
        const std::size_t lo = align4 ? (((s * q4) / world) * 4U) : ((s * numel) / world);
        const std::size_t hi = (s + 1U == world)
            ? numel
            : (align4 ? ((((s + 1U) * q4) / world) * 4U) : (((s + 1U) * numel) / world));
        off[s] = lo;
        len[s] = hi - lo;
        max_len = std::max(max_len, len[s]);
    }
}

}  // namespace

bool env_requests_dma_backend() noexcept {
    const char* const raw = std::getenv("HYDRA3_DDP_BACKEND");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    std::string val(raw);
    for (char& ch : val) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return (val == "dma") || (val == "dma_p2p");
}

DdpDmaBackend::~DdpDmaBackend() noexcept {
    cleanup();
}

void DdpDmaBackend::cleanup() noexcept {
    const ScopedDevRestore dev_guard;
    for (std::size_t r = 0U; r < devs_.size(); ++r) {
        (void)cudaSetDevice(devs_[r]);
        if (r < tmp_bufs_.size() && tmp_bufs_[r] != nullptr) {
            (void)cudaFree(tmp_bufs_[r]);
            tmp_bufs_[r] = nullptr;
        }
        for (std::size_t ps = 0U; ps < kPackSlots; ++ps) {
            if (r < pack_bufs_[ps].size() && pack_bufs_[ps][r] != nullptr) {
                (void)cudaFree(pack_bufs_[ps][r]);
                pack_bufs_[ps][r] = nullptr;
            }
            const std::size_t pidx = ps * world_ + r;
            if (world_ >= 2U && pidx < ev_pack.size() && ev_pack[pidx] != nullptr) {
                (void)cudaEventDestroy(ev_pack[pidx]);
                ev_pack[pidx] = nullptr;
            }
        }
        if (world_ >= 2U) {
            for (std::size_t slot = 0U; slot < kEventRing; ++slot) {
                for (std::size_t h = 0U; h < max_tx_hops_; ++h) {
                    const std::size_t idx = (slot * world_ + r) * max_tx_hops_ + h;
                    if (idx < ev_tx.size() && ev_tx[idx] != nullptr) {
                        (void)cudaEventDestroy(ev_tx[idx]);
                        ev_tx[idx] = nullptr;
                    }
                }
                for (std::size_t h = 0U; h + 1U < world_; ++h) {
                    const std::size_t idx = (slot * world_ + r) * (world_ - 1U) + h;
                    if (idx < ev_add.size() && ev_add[idx] != nullptr) {
                        (void)cudaEventDestroy(ev_add[idx]);
                        ev_add[idx] = nullptr;
                    }
                }
                const std::size_t bidx = slot * world_ + r;
                if (bidx < ev_bc.size() && ev_bc[bidx] != nullptr) {
                    (void)cudaEventDestroy(ev_bc[bidx]);
                    ev_bc[bidx] = nullptr;
                }
            }
        }
    }
    ev_tx.clear();
    ev_add.clear();
    ev_bc.clear();
    ev_pack.clear();
    tmp_bufs_.clear();
    tmp_cap_ = 0U;
    for (auto& pb : pack_bufs_) {
        pb.clear();
    }
    pack_cap_ = 0U;
    pack_slot_used_.fill(false);
    next_pack_slot_ = 0U;
    devs_.clear();
    world_ = 0U;
    max_tx_hops_ = 0U;
    has_prev_ar_ = false;
    prev_ring_ = 0U;
    next_ring_ = 0U;
}

bool DdpDmaBackend::init(std::span<const int> device_ids, bool enable_peer_access) {
    cleanup();
    const std::size_t w = device_ids.size();
    if (w < 2U) {
        return false;
    }
    const ScopedDevRestore dev_guard;
    if (enable_peer_access) {
        for (std::size_t i = 0U; i < w; ++i) {
            if (cudaSetDevice(device_ids[i]) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            for (std::size_t j = 0U; j < w; ++j) {
                if (i == j) {
                    continue;
                }
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, device_ids[i], device_ids[j]) != cudaSuccess ||
                    can == 0) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
        }
        for (std::size_t i = 0U; i < w; ++i) {
            cuda_check(cudaSetDevice(device_ids[i]), "ddp dma p2p set dev");
            for (std::size_t j = 0U; j < w; ++j) {
                if (i == j) {
                    continue;
                }
                const cudaError_t err = cudaDeviceEnablePeerAccess(device_ids[j], 0U);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    return false;
                }
                (void)cudaGetLastError();
            }
        }
    }

    devs_.assign(device_ids.begin(), device_ids.end());
    world_ = w;
    max_tx_hops_ = 2U * (w - 1U);
    tmp_bufs_.assign(w, nullptr);
    tmp_cap_ = 0U;
    for (auto& pb : pack_bufs_) {
        pb.assign(w, nullptr);
    }
    pack_cap_ = 0U;
    pack_slot_used_.fill(false);
    next_pack_slot_ = 0U;
    ev_tx.assign(kEventRing * w * max_tx_hops_, nullptr);
    ev_add.assign(kEventRing * w * (w - 1U), nullptr);
    ev_bc.assign(kEventRing * w, nullptr);
    ev_pack.assign(kPackSlots * w, nullptr);

    try {
        for (std::size_t r = 0U; r < w; ++r) {
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma init ev dev");
            for (std::size_t ps = 0U; ps < kPackSlots; ++ps) {
                cuda_check(
                    cudaEventCreateWithFlags(&pack_ev(ps, r), cudaEventDisableTiming),
                    "ddp dma create pack ev"
                );
            }
            for (std::size_t slot = 0U; slot < kEventRing; ++slot) {
                for (std::size_t h = 0U; h < max_tx_hops_; ++h) {
                    cuda_check(
                        cudaEventCreateWithFlags(&tx_ev(slot, r, h), cudaEventDisableTiming),
                        "ddp dma create tx ev"
                    );
                }
                for (std::size_t h = 0U; h + 1U < w; ++h) {
                    cuda_check(
                        cudaEventCreateWithFlags(&add_ev(slot, r, h), cudaEventDisableTiming),
                        "ddp dma create add ev"
                    );
                }
                cuda_check(
                    cudaEventCreateWithFlags(&bc_ev(slot, r), cudaEventDisableTiming),
                    "ddp dma create bc ev"
                );
            }
        }
    } catch (...) {
        cleanup();
        throw;
    }
    has_prev_ar_ = false;
    prev_ring_ = 0U;
    next_ring_ = 0U;
    return true;
}

void DdpDmaBackend::ensure_tmp(std::size_t slice_elems) {
    if (slice_elems <= tmp_cap_ && tmp_bufs_.size() == world_) {
        return;
    }
    // Synchronize before reallocating scratch so no in-flight ring hops touch old memory.
    for (std::size_t r = 0U; r < world_; ++r) {
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma realloc sync dev");
        cuda_check(cudaDeviceSynchronize(), "ddp dma realloc sync");
        if (tmp_bufs_[r] != nullptr) {
            cuda_check(cudaFree(tmp_bufs_[r]), "ddp dma free old tmp");
            tmp_bufs_[r] = nullptr;
        }
    }
    tmp_cap_ = 0U;
    constexpr std::size_t kSmallFloor = 262144U;
    constexpr std::size_t kProdFloor = std::size_t{8U} * 1024U * 1024U;
    const std::size_t new_cap = (slice_elems > kSmallFloor) ? std::max(slice_elems, kProdFloor)
                                                            : std::max(slice_elems, kSmallFloor);
    const std::size_t bytes = new_cap * sizeof(float);
    for (std::size_t r = 0U; r < world_; ++r) {
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma alloc tmp dev");
        cuda_check(cudaMalloc(&tmp_bufs_[r], bytes), "ddp dma alloc tmp");
    }
    tmp_cap_ = new_cap;
    has_prev_ar_ = false;
}

void DdpDmaBackend::ensure_pack(std::size_t total_elems) {
    if (total_elems <= pack_cap_ && pack_bufs_[0].size() == world_) {
        return;
    }
    for (std::size_t r = 0U; r < world_; ++r) {
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma pack realloc sync dev");
        cuda_check(cudaDeviceSynchronize(), "ddp dma pack realloc sync");
        for (std::size_t ps = 0U; ps < kPackSlots; ++ps) {
            if (r < pack_bufs_[ps].size() && pack_bufs_[ps][r] != nullptr) {
                cuda_check(cudaFree(pack_bufs_[ps][r]), "ddp dma free old pack");
                pack_bufs_[ps][r] = nullptr;
            }
        }
    }
    pack_cap_ = 0U;
    const std::size_t new_cap = std::max<std::size_t>(total_elems, 65536U);
    const std::size_t bytes = new_cap * sizeof(float);
    for (std::size_t r = 0U; r < world_; ++r) {
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma alloc pack dev");
        for (std::size_t ps = 0U; ps < kPackSlots; ++ps) {
            cuda_check(cudaMalloc(&pack_bufs_[ps][r], bytes), "ddp dma alloc pack");
        }
    }
    pack_cap_ = new_cap;
    pack_slot_used_.fill(false);
}

void DdpDmaBackend::allreduce_sum_f32(
    std::span<float* const> bufs,
    std::size_t numel,
    std::span<const cudaStream_t> streams
) {
    if (world_ < 2U || numel == 0U) {
        return;
    }
    const ScopedDevRestore dev_guard;
    std::array<std::size_t, kInlineRanks> off_arr{};
    std::array<std::size_t, kInlineRanks> len_arr{};
    std::vector<std::size_t> off_heap;
    std::vector<std::size_t> len_heap;
    std::size_t* s_off = off_arr.data();
    std::size_t* s_len = len_arr.data();
    if (world_ > kInlineRanks) {
        off_heap.resize(world_);
        len_heap.resize(world_);
        s_off = off_heap.data();
        s_len = len_heap.data();
    }
    std::size_t max_len = 0U;
    compute_ring_slices(numel, world_, s_off, s_len, max_len);
    ensure_tmp(max_len);

    const std::size_t cur = next_ring_;
    next_ring_ = (next_ring_ + 1U) % kEventRing;

    // Reduce-Scatter: (world - 1) hops. Copy Engine transfers use 0 SMs; add kernel runs ~10 us.
    for (std::size_t step = 0U; step + 1U < world_; ++step) {
        for (std::size_t r = 0U; r < world_; ++r) {
            const std::size_t nxt = (r + 1U) % world_;
            const std::size_t s_idx = (r + world_ - step) % world_;
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma rs tx dev");
            if (step == 0U) {
                if (has_prev_ar_) {
                    cuda_check(
                        cudaStreamWaitEvent(streams[r], add_ev(prev_ring_, nxt, world_ - 2U), 0U),
                        "ddp dma wait prev tmp"
                    );
                }
            } else {
                cuda_check(
                    cudaStreamWaitEvent(streams[r], add_ev(cur, r, step - 1U), 0U),
                    "ddp dma wait own add"
                );
                cuda_check(
                    cudaStreamWaitEvent(streams[r], add_ev(cur, nxt, step - 1U), 0U),
                    "ddp dma wait nxt tmp"
                );
            }
            if (s_len[s_idx] > 0U) {
                cuda_check(
                    cudaMemcpyAsync(
                        tmp_bufs_[nxt],
                        bufs[r] + s_off[s_idx],
                        s_len[s_idx] * sizeof(float),
                        cudaMemcpyDefault,
                        streams[r]
                    ),
                    "ddp dma rs memcpy"
                );
            }
            cuda_check(cudaEventRecord(tx_ev(cur, r, step), streams[r]), "ddp dma rec rs tx");
        }
        for (std::size_t r = 0U; r < world_; ++r) {
            const std::size_t prev = (r + world_ - 1U) % world_;
            const std::size_t r_idx = (r + world_ - step - 1U) % world_;
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma rs add dev");
            cuda_check(
                cudaStreamWaitEvent(streams[r], tx_ev(cur, prev, step), 0U),
                "ddp dma wait prev tx"
            );
            if (s_len[r_idx] > 0U) {
                launch_v71_ddp_add_f32_inplace(
                    bufs[r] + s_off[r_idx],
                    tmp_bufs_[r],
                    s_len[r_idx],
                    streams[r]
                );
            }
            cuda_check(cudaEventRecord(add_ev(cur, r, step), streams[r]), "ddp dma rec rs add");
        }
    }

    // AllGather: (world - 1) hops direct into destination slices (0 SMs).
    for (std::size_t step = 0U; step + 1U < world_; ++step) {
        const std::size_t ag_hop = (world_ - 1U) + step;
        for (std::size_t r = 0U; r < world_; ++r) {
            const std::size_t nxt = (r + 1U) % world_;
            const std::size_t prev = (r + world_ - 1U) % world_;
            const std::size_t s_idx = (r + 1U + world_ - step) % world_;
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma ag dev");
            if (step == 0U) {
                cuda_check(
                    cudaStreamWaitEvent(streams[r], add_ev(cur, r, world_ - 2U), 0U),
                    "ddp dma ag wait final add"
                );
            } else {
                cuda_check(
                    cudaStreamWaitEvent(streams[r], tx_ev(cur, prev, ag_hop - 1U), 0U),
                    "ddp dma ag wait prev ag"
                );
            }
            // Explicit WAR edge: ensure `nxt` finished reading slice `s_idx` in RS hop `step`.
            cuda_check(
                cudaStreamWaitEvent(streams[r], tx_ev(cur, nxt, step), 0U),
                "ddp dma ag wait nxt read"
            );
            if (s_len[s_idx] > 0U) {
                cuda_check(
                    cudaMemcpyAsync(
                        bufs[nxt] + s_off[s_idx],
                        bufs[r] + s_off[s_idx],
                        s_len[s_idx] * sizeof(float),
                        cudaMemcpyDefault,
                        streams[r]
                    ),
                    "ddp dma ag memcpy"
                );
            }
            cuda_check(cudaEventRecord(tx_ev(cur, r, ag_hop), streams[r]), "ddp dma rec ag tx");
        }
    }

    // Final fence: ensure every rank's stream waits for its last incoming AllGather slice.
    const std::size_t last_hop = max_tx_hops_ - 1U;
    for (std::size_t r = 0U; r < world_; ++r) {
        const std::size_t prev = (r + world_ - 1U) % world_;
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma finish dev");
        cuda_check(
            cudaStreamWaitEvent(streams[r], tx_ev(cur, prev, last_hop), 0U),
            "ddp dma wait final ag"
        );
    }

    has_prev_ar_ = true;
    prev_ring_ = cur;
}

void DdpDmaBackend::allreduce_bucket_sum_f32(
    std::span<float* const> base_bufs,
    std::span<const V71DdpBucketSpec> spans,
    std::span<const cudaStream_t> streams
) {
    if (world_ < 2U || spans.empty()) {
        return;
    }
    std::size_t nz_count = 0U;
    std::size_t total_numel = 0U;
    V71DdpBucketSpec single_sp{};
    for (const V71DdpBucketSpec& sp : spans) {
        if (sp.numel > 0U) {
            ++nz_count;
            total_numel += sp.numel;
            single_sp = sp;
        }
    }
    if (nz_count == 0U) {
        return;
    }
    std::array<float*, kInlineRanks> slice_arr{};
    std::vector<float*> slice_heap;
    float** slice_ptrs = slice_arr.data();
    if (world_ > kInlineRanks) {
        slice_heap.resize(world_, nullptr);
        slice_ptrs = slice_heap.data();
    }
    if (nz_count == 1U) {
        for (std::size_t r = 0U; r < world_; ++r) {
            slice_ptrs[r] = base_bufs[r] + single_sp.off_elems;
        }
        allreduce_sum_f32(std::span<float* const>(slice_ptrs, world_), single_sp.numel, streams);
        return;
    }
    if (total_numel <= kCoalesceMaxElems) {
        const ScopedDevRestore dev_guard;
        ensure_pack(total_numel);
        const std::size_t ps = next_pack_slot_;
        next_pack_slot_ = (next_pack_slot_ + 1U) % kPackSlots;
        for (std::size_t r = 0U; r < world_; ++r) {
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma pack dev");
            if (pack_slot_used_[ps]) {
                cuda_check(
                    cudaStreamWaitEvent(streams[r], pack_ev(ps, r), 0U),
                    "ddp dma wait pack slot"
                );
            }
            std::size_t dst_off = 0U;
            for (const V71DdpBucketSpec& sp : spans) {
                if (sp.numel == 0U) {
                    continue;
                }
                cuda_check(
                    cudaMemcpyAsync(
                        pack_bufs_[ps][r] + dst_off,
                        base_bufs[r] + sp.off_elems,
                        sp.numel * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        streams[r]
                    ),
                    "ddp dma pack span"
                );
                dst_off += sp.numel;
            }
        }
        allreduce_sum_f32(pack_bufs_[ps], total_numel, streams);
        for (std::size_t r = 0U; r < world_; ++r) {
            cuda_check(cudaSetDevice(devs_[r]), "ddp dma unpack dev");
            std::size_t src_off = 0U;
            for (const V71DdpBucketSpec& sp : spans) {
                if (sp.numel == 0U) {
                    continue;
                }
                cuda_check(
                    cudaMemcpyAsync(
                        base_bufs[r] + sp.off_elems,
                        pack_bufs_[ps][r] + src_off,
                        sp.numel * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        streams[r]
                    ),
                    "ddp dma unpack span"
                );
                src_off += sp.numel;
            }
            cuda_check(cudaEventRecord(pack_ev(ps, r), streams[r]), "ddp dma rec pack done");
        }
        pack_slot_used_[ps] = true;
        return;
    }
    for (const V71DdpBucketSpec& sp : spans) {
        if (sp.numel == 0U) {
            continue;
        }
        for (std::size_t r = 0U; r < world_; ++r) {
            slice_ptrs[r] = base_bufs[r] + sp.off_elems;
        }
        allreduce_sum_f32(std::span<float* const>(slice_ptrs, world_), sp.numel, streams);
    }
}

void DdpDmaBackend::broadcast_bytes(
    std::span<void* const> bufs,
    std::size_t bytes,
    int root,
    std::span<const cudaStream_t> streams
) {
    if (world_ < 2U || bytes == 0U) {
        return;
    }
    const ScopedDevRestore dev_guard;
    const auto ru = static_cast<std::size_t>(root);
    const std::size_t cur = next_ring_;
    next_ring_ = (next_ring_ + 1U) % kEventRing;

    cuda_check(cudaSetDevice(devs_[ru]), "ddp dma bc root dev");
    cuda_check(cudaEventRecord(bc_ev(cur, ru), streams[ru]), "ddp dma bc rec root");
    for (std::size_t r = 0U; r < world_; ++r) {
        if (r == ru) {
            continue;
        }
        cuda_check(cudaSetDevice(devs_[r]), "ddp dma bc dst dev");
        cuda_check(cudaStreamWaitEvent(streams[r], bc_ev(cur, ru), 0U), "ddp dma bc wait root");
        cuda_check(
            cudaMemcpyAsync(bufs[r], bufs[ru], bytes, cudaMemcpyDefault, streams[r]),
            "ddp dma bc memcpy"
        );
        cuda_check(cudaEventRecord(bc_ev(cur, r), streams[r]), "ddp dma bc rec dst");
    }
    cuda_check(cudaSetDevice(devs_[ru]), "ddp dma bc root post dev");
    for (std::size_t r = 0U; r < world_; ++r) {
        if (r == ru) {
            continue;
        }
        cuda_check(cudaStreamWaitEvent(streams[ru], bc_ev(cur, r), 0U), "ddp dma bc root wait dst");
    }
}

}  // namespace hydra3::v71::ddp_detail
