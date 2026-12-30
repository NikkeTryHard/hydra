#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

TvHostRingBridge::TvHostRingBridge(const float* default_u4) {
    if (default_u4 != nullptr) {
        set_default_u4(default_u4);
    }
}

void TvHostRingBridge::set_default_u4(const float u4[4]) noexcept {
    for (int i = 0; i < 4; ++i) {
        default_u4_[static_cast<std::size_t>(i)] = u4[i];
    }
}

void TvHostRingBridge::unbind() noexcept {
    pool_ = TvPendingPoolPointers{};
    v_ring_ = TvVerifiedRingPointers{};
    u_ring_ = TvVerifiedRingPointers{};
    pool_bound_ = false;
    rings_bound_ = false;
}

void TvHostRingBridge::bind_pending_pool(const TvPendingPoolPointers& ptrs) {
    if (ptrs.cap <= 0 || ptrs.max_events <= 0) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_pending_pool: cap and max_events must be positive"
        );
    }
    const bool tok_ok = ptrs.packed_tok_pub
        ? (ptrs.tok_tile_u32 != nullptr && ptrs.tok_meta_u16 != nullptr)
        : (ptrs.tok_pub != nullptr);
    if (!tok_ok || ptrs.priv_extra == nullptr || ptrs.events == nullptr ||
        ptrs.event_lens == nullptr || ptrs.ch_desc == nullptr || ptrs.seat == nullptr) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_pending_pool: core pending pool pointers must not be null"
        );
    }
    if (rings_bound_ && ptrs.max_events != v_ring_.max_events) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_pending_pool: max_events mismatch with bound verified rings"
        );
    }
    if (rings_bound_ && ptrs.packed_tok_pub != v_ring_.packed_tok_pub) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_pending_pool: packed_tok_pub mismatch with bound verified "
            "rings"
        );
    }
    const std::size_t capu = static_cast<std::size_t>(ptrs.cap);
    const std::size_t evu = static_cast<std::size_t>(ptrs.max_events);
    if (ptrs.packed_tok_pub) {
        advise_hugepage(
            ptrs.tok_tile_u32,
            capu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
        advise_hugepage(
            ptrs.tok_meta_u16,
            capu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
    } else {
        advise_hugepage(
            ptrs.tok_pub,
            capu * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
        );
    }
    advise_hugepage(
        ptrs.priv_extra,
        capu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    advise_hugepage(ptrs.events, capu * evu * sizeof(u32));
    advise_hugepage(ptrs.event_lens, capu * sizeof(i32));
    advise_hugepage(ptrs.ch_desc, capu * 16U * sizeof(i8));
    advise_hugepage(ptrs.seat, capu * sizeof(i8));
    if (ptrs.weight != nullptr) {
        advise_hugepage(ptrs.weight, capu * sizeof(float));
    }
    if (ptrs.u4 != nullptr) {
        advise_hugepage(ptrs.u4, capu * 4U * sizeof(float));
    }
    if (ptrs.tok_ext != nullptr) {
        advise_hugepage(
            ptrs.tok_ext,
            capu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (ptrs.ch_cand_feat != nullptr) {
        advise_hugepage(
            ptrs.ch_cand_feat,
            capu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
        );
    }
    pool_ = ptrs;
    pool_bound_ = true;
}

void TvHostRingBridge::bind_verified_rings(
    const TvVerifiedRingPointers& v_ptrs,
    const TvVerifiedRingPointers& u_ptrs,
    const float* default_u4
) {
    auto validate_ring = [](const TvVerifiedRingPointers& r, const char* tag) {
        if (r.cap <= 0 || r.max_events <= 0) {
            throw std::invalid_argument(
                std::string("TvHostRingBridge::bind_verified_rings: ") + tag +
                " cap and max_events must be positive"
            );
        }
        const bool tok_ok = r.packed_tok_pub
            ? (r.tok_tile_u32 != nullptr && r.tok_meta_u16 != nullptr)
            : (r.tok_pub != nullptr);
        if (!tok_ok || r.priv_extra == nullptr || r.events == nullptr || r.event_lens == nullptr ||
            r.ch_desc == nullptr) {
            throw std::invalid_argument(
                std::string("TvHostRingBridge::bind_verified_rings: ") + tag +
                " core ring pointers must not be null"
            );
        }
    };
    validate_ring(v_ptrs, "v_ring");
    validate_ring(u_ptrs, "u_ring");
    if (v_ptrs.max_events != u_ptrs.max_events) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_verified_rings: v_ring and u_ring max_events must match"
        );
    }
    if (v_ptrs.packed_tok_pub != u_ptrs.packed_tok_pub) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_verified_rings: v_ring and u_ring packed_tok_pub must "
            "match"
        );
    }
    if (pool_bound_ && v_ptrs.max_events != pool_.max_events) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_verified_rings: max_events mismatch with bound pending pool"
        );
    }
    if (pool_bound_ && v_ptrs.packed_tok_pub != pool_.packed_tok_pub) {
        throw std::invalid_argument(
            "TvHostRingBridge::bind_verified_rings: packed_tok_pub mismatch with bound pending "
            "pool"
        );
    }
    auto advise_ring = [](const TvVerifiedRingPointers& r) noexcept {
        const std::size_t capu = static_cast<std::size_t>(r.cap);
        const std::size_t evu = static_cast<std::size_t>(r.max_events);
        if (r.packed_tok_pub) {
            advise_hugepage(
                r.tok_tile_u32,
                capu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
            advise_hugepage(
                r.tok_meta_u16,
                capu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
        } else {
            advise_hugepage(
                r.tok_pub,
                capu * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
        advise_hugepage(
            r.priv_extra,
            capu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        advise_hugepage(r.events, capu * evu * sizeof(u32));
        advise_hugepage(r.event_lens, capu * sizeof(i32));
        advise_hugepage(r.ch_desc, capu * 16U * sizeof(i8));
        if (r.ret != nullptr) {
            advise_hugepage(r.ret, capu * sizeof(float));
        }
        if (r.rk4 != nullptr) {
            advise_hugepage(r.rk4, capu * 16U * sizeof(float));
        }
        if (r.seat != nullptr) {
            advise_hugepage(r.seat, capu * sizeof(i8));
        }
        if (r.rank4 != nullptr) {
            advise_hugepage(r.rank4, capu * 4U * sizeof(i8));
        }
        if (r.weight != nullptr) {
            advise_hugepage(r.weight, capu * sizeof(float));
        }
        if (r.u4 != nullptr) {
            advise_hugepage(r.u4, capu * 4U * sizeof(float));
        }
        if (r.tok_ext != nullptr) {
            advise_hugepage(
                r.tok_ext,
                capu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (r.ch_cand_feat != nullptr) {
            advise_hugepage(
                r.ch_cand_feat,
                capu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
            );
        }
    };
    advise_ring(v_ptrs);
    advise_ring(u_ptrs);
    v_ring_ = v_ptrs;
    u_ring_ = u_ptrs;
    rings_bound_ = true;
    if (default_u4 != nullptr) {
        set_default_u4(default_u4);
    }
}

// Direct 1-copy capture from MahCuTpuPool::buffers(cohort) -> bound pending pool slots.
// Returns number of captured lanes `n_sel >= 0`, or `-1` (with ZERO pool mutations) if
// `n_sel > args.n_free_avail` so the caller can grow + rebind the pending pool and retry.
int TvHostRingBridge::capture_direct(
    const MahCuTpuPool& pool,
    const TvDirectCaptureArgs& args
) const {
    return capture_direct_with_runner(pool, args, [](int, auto&& do_copy) {
        do_copy();
    });
}

int TvHostRingBridge::capture_uniform_direct(
    const MahCuTpuPool& pool,
    TvDirectCaptureArgs args
) const {
    args.uniform_train = true;
    return capture_direct(pool, args);
}

// Direct 1-copy commit from pending pool slots -> verified train (v_*) or calib (u_*) ring.
// Supports explicit `dst_indices[n_rows]` OR sequential ring wrap via `dst_indices == nullptr`
// and `dst_start_ptr >= 0` (matching _write_ring_batch wrap-around semantics identically).
// Returns number of rows actually written into the destination ring.
int TvHostRingBridge::commit_slots_direct(
    const i32* src_slots,
    const i32* dst_indices,
    int n_rows,
    bool to_calib,
    const i8* rank4_per_row,
    int dst_start_ptr
) const {
    if (n_rows < 0) {
        throw std::invalid_argument(
            "TvHostRingBridge::commit_slots_direct: n_rows must be non-negative"
        );
    }
    if (n_rows == 0) {
        return 0;
    }
    if (!pool_bound_ || !rings_bound_) {
        throw std::logic_error(
            "TvHostRingBridge::commit_slots_direct: pending pool and verified rings must be "
            "bound first"
        );
    }
    if (src_slots == nullptr || rank4_per_row == nullptr) {
        throw std::invalid_argument(
            "TvHostRingBridge::commit_slots_direct: src_slots and rank4_per_row must not be "
            "null"
        );
    }
    if (dst_indices == nullptr && dst_start_ptr < 0) {
        throw std::invalid_argument(
            "TvHostRingBridge::commit_slots_direct: dst_indices or non-negative dst_start_ptr "
            "is required"
        );
    }

    const TvVerifiedRingPointers& dst = to_calib ? u_ring_ : v_ring_;
    if (dst.packed_tok_pub != pool_.packed_tok_pub) {
        throw std::logic_error(
            "TvHostRingBridge::commit_slots_direct: packed_tok_pub mismatch between pending "
            "pool and verified ring"
        );
    }
    const int k_begin = (dst_indices == nullptr && n_rows > dst.cap) ? (n_rows - dst.cap) : 0;
    const std::size_t evu = static_cast<std::size_t>(dst.max_events);
    constexpr std::size_t kTokFloats = static_cast<std::size_t>(kTpuTokenFloatsV72);
    constexpr std::size_t kPrivFloats =
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
    constexpr std::size_t kExtFloats = static_cast<std::size_t>(kTpuTokExtFloatsV73);
    constexpr std::size_t kCfCols = static_cast<std::size_t>(kTpuCandFeatColsV73);

    for (int k = k_begin; k < n_rows; ++k) {
        const i32 s = src_slots[k];
        if (s < 0 || s >= pool_.cap) {
            throw std::out_of_range(
                "TvHostRingBridge::commit_slots_direct: src_slots entry out of [0, pool_cap)"
            );
        }
        const i32 d = (dst_indices != nullptr)
            ? dst_indices[k]
            : static_cast<i32>(
                  (static_cast<std::int64_t>(dst_start_ptr) + static_cast<std::int64_t>(k)) %
                  static_cast<std::int64_t>(dst.cap)
              );
        if (d < 0 || d >= dst.cap) {
            throw std::out_of_range(
                "TvHostRingBridge::commit_slots_direct: dst index out of [0, ring_cap)"
            );
        }
        const std::size_t su = static_cast<std::size_t>(s);
        const std::size_t du = static_cast<std::size_t>(d);

        if (dst.packed_tok_pub) {
            copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                dst.tok_tile_u32 + du * static_cast<std::size_t>(kTokTileU32Words),
                pool_.tok_tile_u32 + su * static_cast<std::size_t>(kTokTileU32Words)
            );
            copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                dst.tok_meta_u16 + du * static_cast<std::size_t>(kTokMetaU16Elems),
                pool_.tok_meta_u16 + su * static_cast<std::size_t>(kTokMetaU16Elems)
            );
        } else {
            std::memcpy(
                dst.tok_pub + du * kTokFloats,
                pool_.tok_pub + su * kTokFloats,
                kTokFloats * sizeof(u16)
            );
        }
        std::memcpy(
            dst.priv_extra + du * kPrivFloats,
            pool_.priv_extra + su * kPrivFloats,
            kPrivFloats * sizeof(u16)
        );
        std::memcpy(dst.events + du * evu, pool_.events + su * evu, evu * sizeof(u32));
        dst.event_lens[du] = pool_.event_lens[su];
        std::memcpy(dst.ch_desc + du * 16U, pool_.ch_desc + su * 16U, 16U);

        if (dst.tok_ext != nullptr) {
            if (pool_.tok_ext != nullptr) {
                std::memcpy(
                    dst.tok_ext + du * kExtFloats,
                    pool_.tok_ext + su * kExtFloats,
                    kExtFloats * sizeof(u16)
                );
            } else {
                std::memset(dst.tok_ext + du * kExtFloats, 0, kExtFloats * sizeof(u16));
            }
        }
        if (dst.ch_cand_feat != nullptr) {
            if (pool_.ch_cand_feat != nullptr) {
                std::memcpy(
                    dst.ch_cand_feat + du * kCfCols,
                    pool_.ch_cand_feat + su * kCfCols,
                    kCfCols * sizeof(u16)
                );
            } else {
                std::memset(dst.ch_cand_feat + du * kCfCols, 0, kCfCols * sizeof(u16));
            }
        }

        const i8 seat_raw = pool_.seat[su];
        if (dst.seat != nullptr) {
            dst.seat[du] = seat_raw;
        }
        if (dst.weight != nullptr) {
            dst.weight[du] = (pool_.weight != nullptr) ? pool_.weight[su] : 1.0F;
        }

        const i8* r4 = rank4_per_row + static_cast<std::size_t>(k) * 4U;
        if (dst.rank4 != nullptr) {
            std::memcpy(dst.rank4 + du * 4U, r4, 4U);
        }

        const int seat = static_cast<int>(seat_raw) & 3;
        int rel_r[4];
        for (int j = 0; j < 4; ++j) {
            rel_r[j] = std::clamp<int>(static_cast<int>(r4[(seat + j) & 3]), 0, 3);
        }
        if (dst.rk4 != nullptr) {
            float* rk_dst = dst.rk4 + du * 16U;
            std::memset(rk_dst, 0, 16U * sizeof(float));
            for (int j = 0; j < 4; ++j) {
                rk_dst[j * 4 + rel_r[j]] = 1.0F;
            }
        }
        if (pool_.u4 != nullptr && dst.u4 != nullptr) {
            const float* u4_row = pool_.u4 + su * 4U;
            std::memcpy(dst.u4 + du * 4U, u4_row, 4U * sizeof(float));
            if (dst.ret != nullptr) {
                dst.ret[du] = u4_row[rel_r[0]];
            }
        } else {
            if (dst.u4 != nullptr) {
                std::memcpy(dst.u4 + du * 4U, default_u4_.data(), 4U * sizeof(float));
            }
            if (dst.ret != nullptr) {
                dst.ret[du] = default_u4_[static_cast<std::size_t>(rel_r[0])];
            }
        }
    }
    return n_rows - k_begin;
}

int TvHostRingBridge::pool_cap() const noexcept {
    return pool_.cap;
}

int TvHostRingBridge::v_cap() const noexcept {
    return v_ring_.cap;
}

int TvHostRingBridge::u_cap() const noexcept {
    return u_ring_.cap;
}

int TvHostRingBridge::max_events() const noexcept {
    return pool_bound_ ? pool_.max_events : (rings_bound_ ? v_ring_.max_events : 0);
}

bool TvHostRingBridge::is_pool_bound() const noexcept {
    return pool_bound_;
}

bool TvHostRingBridge::is_rings_bound() const noexcept {
    return rings_bound_;
}

bool TvHostRingBridge::is_packed_tok_pub() const noexcept {
    return pool_bound_ ? pool_.packed_tok_pub : (rings_bound_ && v_ring_.packed_tok_pub);
}

}  // namespace hydra3::tpu_host
