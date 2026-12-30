#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

// Thin direct-pointer C++ TV Host Ring bridge (W57-2):
// Binds caller-owned pending pool and verified train/calib ring buffers ONCE (and on _grow_pool)
// so capture_uniform_direct() performs 1 direct memcpy from CohortBuffers -> pending pool slot
// (0 scratch arrays, 0 NumPy fancy-index scatters) and commit_slots_direct() performs 1 direct
// memcpy from pending pool slot -> verified ring row (0 mmap/munmap gather, 0 take_along_axis).
class TvHostRingBridge {
public:
    explicit TvHostRingBridge(const float* default_u4 = nullptr);
    void set_default_u4(const float u4[4]) noexcept;
    void unbind() noexcept;
    void bind_pending_pool(const TvPendingPoolPointers& ptrs);
    void bind_verified_rings(
        const TvVerifiedRingPointers& v_ptrs,
        const TvVerifiedRingPointers& u_ptrs,
        const float* default_u4 = nullptr
    );
    template <typename CopyRunner>
    [[nodiscard]] int capture_direct_with_runner(
        const MahCuTpuPool& pool,
        const TvDirectCaptureArgs& args,
        CopyRunner&& run_copy
    ) const;
    [[nodiscard]] int capture_direct(
        const MahCuTpuPool& pool,
        const TvDirectCaptureArgs& args
    ) const;
    [[nodiscard]] int capture_uniform_direct(
        const MahCuTpuPool& pool,
        TvDirectCaptureArgs args
    ) const;
    int commit_slots_direct(
        const i32* src_slots,
        const i32* dst_indices,
        int n_rows,
        bool to_calib,
        const i8* rank4_per_row,
        int dst_start_ptr = -1
    ) const;
    [[nodiscard]] int pool_cap() const noexcept;
    [[nodiscard]] int v_cap() const noexcept;
    [[nodiscard]] int u_cap() const noexcept;
    [[nodiscard]] int max_events() const noexcept;
    [[nodiscard]] bool is_pool_bound() const noexcept;
    [[nodiscard]] bool is_rings_bound() const noexcept;
    [[nodiscard]] bool is_packed_tok_pub() const noexcept;

private:
    TvPendingPoolPointers pool_{};
    TvVerifiedRingPointers v_ring_{};
    TvVerifiedRingPointers u_ring_{};
    bool pool_bound_ = false;
    bool rings_bound_ = false;
    std::array<float, 4> default_u4_ = {
        hydra3::vgrp::kDefaultPayoffPl120[0],
        hydra3::vgrp::kDefaultPayoffPl120[1],
        hydra3::vgrp::kDefaultPayoffPl120[2],
        hydra3::vgrp::kDefaultPayoffPl120[3]
    };
};

// Direct 1-copy capture from MahCuTpuPool::buffers(cohort) -> bound pending pool slots.
// `run_copy(n_sel, do_copy)` allows Python bindings to keep the GIL held for small captures
// (avoiding GIL-hijack stalls from background H2D threads) while releasing it for large batches.
template <typename CopyRunner>
inline int TvHostRingBridge::capture_direct_with_runner(
    const MahCuTpuPool& pool,
    const TvDirectCaptureArgs& args,
    CopyRunner&& run_copy
) const {
    if (!pool_bound_) {
        throw std::logic_error(
            "TvHostRingBridge::capture_direct: pending pool must be bound first"
        );
    }
    const CohortBuffers& bf = pool.buffers(args.cohort);
    if (pool_.packed_tok_pub && !bf.packed_tok_pub) {
        throw std::invalid_argument(
            "TvHostRingBridge::capture_direct: packed pending pool requires "
            "packed_tok_pub=true MahCuTpuPool"
        );
    }
    const int batch = pool.batch_per_cohort();
    if (pool.max_events() != pool_.max_events) {
        throw std::invalid_argument(
            "TvHostRingBridge::capture_direct: pool max_events does not match bound pending "
            "pool"
        );
    }
    if (args.ch_local == nullptr) {
        throw std::invalid_argument("TvHostRingBridge::capture_direct: ch_local must not be null");
    }
    if (args.n_free_avail < 0) {
        throw std::invalid_argument(
            "TvHostRingBridge::capture_direct: n_free_avail must be non-negative"
        );
    }
    if (args.n_free_avail > 0 && args.free_slots == nullptr) {
        throw std::invalid_argument(
            "TvHostRingBridge::capture_direct: free_slots must not be null when n_free_avail > "
            "0"
        );
    }
    if (args.out_gids == nullptr || args.out_used_slots == nullptr) {
        throw std::invalid_argument(
            "TvHostRingBridge::capture_direct: out_gids and out_used_slots must not be null"
        );
    }

    const int base = args.cohort * batch;
    const int ho_mode = MahCuTpuPool::tv_heldout_mode(args.crn_group, args.total_lanes);

    // Pass 1: exact selection into small stack buffer (atomic -1 return on slot exhaustion).
    constexpr int kStackCap = 1024;
    int stack_g[kStackCap];
    float stack_w[kStackCap];
    std::vector<int> heap_g;
    std::vector<float> heap_w;
    int* sel_g = stack_g;
    float* sel_w = stack_w;
    if (batch > kStackCap) {
        heap_g.resize(static_cast<std::size_t>(batch));
        heap_w.resize(static_cast<std::size_t>(batch));
        sel_g = heap_g.data();
        sel_w = heap_w.data();
    }

    int n_sel = 0;
    for (int g = 0; g < batch; ++g) {
        float lane_w = 1.0F;
        if (MahCuTpuPool::tv_lane_selected(
                bf,
                g,
                base,
                ho_mode,
                args.c_tv,
                args.p_calib,
                args.step_seed,
                args.hero_mask,
                args.uniform_train,
                &lane_w
            )) {
            sel_g[n_sel] = g;
            sel_w[n_sel] = lane_w;
            ++n_sel;
        }
    }
    if (n_sel == 0) {
        return 0;
    }
    if (n_sel > args.n_free_avail) {
        return -1;
    }
    if (args.out_cap >= 0 && n_sel > args.out_cap) {
        throw std::length_error(
            "TvHostRingBridge::capture_direct: out_gids/out_used_slots capacity exceeded"
        );
    }

    // Pass 2: direct 1-copy bf.* -> pool_*[slot] (0 intermediate scratch buffers).
    const bool has_ext = wire_has_tok_ext(pool.wire_version());
    const bool has_cf = wire_has_cand_feat(pool.wire_version());
    const std::size_t evu = static_cast<std::size_t>(pool_.max_events);
    constexpr std::size_t kTokFloats = static_cast<std::size_t>(kTpuTokenFloatsV72);
    constexpr std::size_t kPrivFloats =
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
    constexpr std::size_t kExtFloats = static_cast<std::size_t>(kTpuTokExtFloatsV73);
    constexpr std::size_t kCfCols = static_cast<std::size_t>(kTpuCandFeatColsV73);

    auto do_copy = [&]() {
        for (int k = 0; k < n_sel; ++k) {
            const int g = sel_g[k];
            const int slot_pos = args.pop_from_back ? (args.n_free_avail - 1 - k) : k;
            const i32 slot = args.free_slots[slot_pos];
            if (slot < 0 || slot >= pool_.cap) {
                throw std::out_of_range(
                    "TvHostRingBridge::capture_direct: free_slots entry out of [0, pool_cap)"
                );
            }
            const int ch = static_cast<int>(args.ch_local[g]);
            if (ch < 0 || ch >= 32) {
                throw std::out_of_range(
                    "TvHostRingBridge::capture_direct: ch_local[g] must be in [0, 32)"
                );
            }
            const std::size_t gu = static_cast<std::size_t>(g);
            const std::size_t su = static_cast<std::size_t>(slot);
            const std::size_t chu = static_cast<std::size_t>(ch);

            if (pool_.packed_tok_pub) {
                copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                    pool_.tok_tile_u32 + su * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words)
                );
                copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                    pool_.tok_meta_u16 + su * static_cast<std::size_t>(kTokMetaU16Elems),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems)
                );
            } else if (bf.packed_tok_pub) {
                unpack_actor_tokens_v72_packed_ref(
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                    pool_.tok_pub + su * kTokFloats,
                    false
                );
            } else {
                std::memcpy(
                    pool_.tok_pub + su * kTokFloats,
                    bf.tok_pub.ptr + gu * kTokFloats,
                    kTokFloats * sizeof(u16)
                );
            }
            std::memcpy(
                pool_.priv_extra + su * kPrivFloats,
                bf.priv_extra.ptr + gu * kPrivFloats,
                kPrivFloats * sizeof(u16)
            );
            std::memcpy(pool_.events + su * evu, bf.events_u32.ptr + gu * evu, evu * sizeof(u32));
            pool_.event_lens[su] = bf.event_lens.ptr[gu];
            std::memcpy(pool_.ch_desc + su * 16U, bf.desc_bk.ptr + (gu * 32U + chu) * 16U, 16U);
            const i8 seat_i8 = static_cast<i8>(bf.actor_seat.ptr[gu]);
            pool_.seat[su] = seat_i8;
            if (pool_.weight != nullptr) {
                pool_.weight[su] = sel_w[k];
            }
            if (pool_.u4 != nullptr) {
                if (args.u4_act != nullptr) {
                    std::memcpy(pool_.u4 + su * 4U, args.u4_act + gu * 4U, 4U * sizeof(float));
                } else if (
                    args.u4_seat_prof != nullptr && args.mu_u4_table != nullptr && args.mu_k > 0
                ) {
                    const int seat_mod = static_cast<int>(seat_i8) & 3;
                    const int prof = static_cast<int>(
                        args.u4_seat_prof[gu * 4U + static_cast<std::size_t>(seat_mod)]
                    );
                    if (prof < 0 || prof >= args.mu_k) {
                        throw std::out_of_range(
                            "TvHostRingBridge::capture_direct: u4_seat_prof out of [0, mu_k)"
                        );
                    }
                    std::memcpy(
                        pool_.u4 + su * 4U,
                        args.mu_u4_table + static_cast<std::size_t>(prof) * 4U,
                        4U * sizeof(float)
                    );
                } else {
                    std::memcpy(pool_.u4 + su * 4U, default_u4_.data(), 4U * sizeof(float));
                }
            }
            if (pool_.tok_ext != nullptr) {
                if (has_ext && bf.tok_ext.ptr != nullptr) {
                    std::memcpy(
                        pool_.tok_ext + su * kExtFloats,
                        bf.tok_ext.ptr + gu * kExtFloats,
                        kExtFloats * sizeof(u16)
                    );
                } else {
                    std::memset(pool_.tok_ext + su * kExtFloats, 0, kExtFloats * sizeof(u16));
                }
            }
            if (pool_.ch_cand_feat != nullptr) {
                if (has_cf && bf.cand_feat.ptr != nullptr) {
                    std::memcpy(
                        pool_.ch_cand_feat + su * kCfCols,
                        bf.cand_feat.ptr + (gu * 32U + chu) * kCfCols,
                        kCfCols * sizeof(u16)
                    );
                } else {
                    std::memset(pool_.ch_cand_feat + su * kCfCols, 0, kCfCols * sizeof(u16));
                }
            }
            args.out_gids[k] = static_cast<i32>(g);
            args.out_used_slots[k] = slot;
        }
    };
    run_copy(n_sel, do_copy);
    return n_sel;
}

}  // namespace hydra3::tpu_host
