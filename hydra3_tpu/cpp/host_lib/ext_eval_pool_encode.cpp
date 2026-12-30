#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::encode_mortal_and_hero_slots_locked(
    const ExtCohort& coh,
    const ext_pool_detail::MortalEncodeTarget& mt,
    const ext_pool_detail::HeroEncodeTarget& ht,
    bool packed,
    bool agari_guard
) {
    const int n_nn = mt.n_nn;
    const int n_hero = ht.n_hero;
    if (n_nn <= 0 && n_hero <= 0) {
        return;
    }
    if (n_nn > 0) {
        ensure_mortal_caches_locked();
    }

    // Parallelize shanten/turn classification (when n_nn >= 64) and selectively split either
    // all sh==3 hands (small batch < split_thr) OR up to 4 extreme `len_div3 == 4 &&
    // t_rem >= 15` monsters to eliminate 19 ms single-core spikes while preserving ~80%
    // inter-candidate cache sharing on normal sh==3 hands.
    mortal_sh3_slots_.clear();
    mortal_non_sh3_order_.clear();
    mortal_sh3_tasks_.clear();
    if (n_nn > 0) {
        mortal_bucket_tag_.resize(static_cast<std::size_t>(n_nn));
        mortal_sp_key_.resize(static_cast<std::size_t>(n_nn));
        auto classify_range = [&](int lo, int hi) noexcept {
            for (int slot = lo; slot < hi; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = mt.lanes[slot];
                int rt_sh = 0;
                int t_rem = 0;
                int len_div3 = 0;
                mortal_classify_sp_slot(
                    coh.states[static_cast<std::size_t>(g)],
                    tables_,
                    rt_sh,
                    t_rem,
                    len_div3
                );
                if (rt_sh == 3 && t_rem >= 4) {
                    mortal_bucket_tag_[su] = static_cast<std::uint8_t>(128 + std::min(t_rem, 127));
                    mortal_sp_key_[su] = static_cast<std::uint16_t>(
                        (static_cast<unsigned int>(std::clamp(len_div3, 0, 4)) << 8U) |
                        static_cast<unsigned int>(std::clamp(t_rem, 0, 255))
                    );
                } else {
                    std::uint8_t b = 4U;
                    if (rt_sh == 3 && t_rem == 3) {
                        b = 0U;
                    } else if (rt_sh == 2 && t_rem >= 10) {
                        b = 1U;
                    } else if (rt_sh == 2 && t_rem >= 2) {
                        b = 2U;
                    } else if (rt_sh == 1 && t_rem >= 1) {
                        b = 3U;
                    }
                    mortal_bucket_tag_[su] = b;
                    mortal_sp_key_[su] = 0U;
                }
            }
        };
        if (n_nn >= 64) {
            pool_.parallel_for_dynamic(n_nn, 16, classify_range);
        } else {
            classify_range(0, n_nn);
        }

        int non_sh3_cnt[5] = {0, 0, 0, 0, 0};
        for (int slot = 0; slot < n_nn; ++slot) {
            const std::uint8_t tag = mortal_bucket_tag_[static_cast<std::size_t>(slot)];
            if (tag >= 128U) {
                mortal_sh3_slots_.push_back(slot);
            } else if (tag < 5U) {
                ++non_sh3_cnt[tag];
            }
        }

        const int n_sh3_raw = static_cast<int>(mortal_sh3_slots_.size());
        if (n_sh3_raw > 1) {
            std::sort(
                mortal_sh3_slots_.begin(),
                mortal_sh3_slots_.end(),
                [&](int sa, int sb) noexcept {
                    const std::uint16_t ka = mortal_sp_key_[static_cast<std::size_t>(sa)];
                    const std::uint16_t kb = mortal_sp_key_[static_cast<std::size_t>(sb)];
                    if (ka != kb) {
                        return ka > kb;
                    }
                    return sa < sb;
                }
            );
        }

        const int split_thr = std::max(8, num_threads_ / 2);
        constexpr std::uint16_t kExtremeMonsterKey = (4U << 8U) | 10U;
        constexpr int kMaxExtremeMonsterSplits = 8;
        int n_sh3_split = 0;
        if (n_sh3_raw < split_thr) {
            n_sh3_split = n_sh3_raw;
        } else {
            while (n_sh3_split < n_sh3_raw && n_sh3_split < kMaxExtremeMonsterSplits &&
                   mortal_sp_key_[static_cast<std::size_t>(
                       mortal_sh3_slots_[static_cast<std::size_t>(n_sh3_split)]
                   )] >= kExtremeMonsterKey) {
                ++n_sh3_split;
            }
        }

        const int n_sh3_prepended = n_sh3_raw - n_sh3_split;
        const int n_non_sh3_total = n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] +
            non_sh3_cnt[2] + non_sh3_cnt[3] + non_sh3_cnt[4];
        mortal_non_sh3_order_.resize(static_cast<std::size_t>(n_non_sh3_total));
        for (int i = 0; i < n_sh3_prepended; ++i) {
            mortal_non_sh3_order_[static_cast<std::size_t>(i)] =
                mortal_sh3_slots_[static_cast<std::size_t>(n_sh3_split + i)];
        }
        mortal_sh3_slots_.resize(static_cast<std::size_t>(n_sh3_split));

        int off[5] = {
            n_sh3_prepended,
            n_sh3_prepended + non_sh3_cnt[0],
            n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1],
            n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] + non_sh3_cnt[2],
            n_sh3_prepended + non_sh3_cnt[0] + non_sh3_cnt[1] + non_sh3_cnt[2] + non_sh3_cnt[3],
        };
        for (int slot = 0; slot < n_nn; ++slot) {
            const std::uint8_t b = mortal_bucket_tag_[static_cast<std::size_t>(slot)];
            if (b < 5U) {
                mortal_non_sh3_order_[static_cast<std::size_t>(off[b]++)] = slot;
            }
        }
    }

    const int n_sh3 = static_cast<int>(mortal_sh3_slots_.size());
    if (n_sh3 > 0) {
        if (mortal_sh3_jobs_.size() < static_cast<std::size_t>(n_sh3)) {
            mortal_sh3_jobs_.resize(static_cast<std::size_t>(n_sh3));
        }
        pool_.parallel_for_dynamic(n_sh3, 1, [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                const int slot = mortal_sh3_slots_[static_cast<std::size_t>(j)];
                const int dst_slot = (mt.dst_slots != nullptr) ? mt.dst_slots[slot] : slot;
                const auto du = static_cast<std::size_t>(dst_slot);
                const int g = mt.lanes[slot];
                std::uint8_t* mask_dst = mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                mortal_sh3_prep_job(
                    coh.states[static_cast<std::size_t>(g)],
                    tables_,
                    dst_slot,
                    g,
                    mask_dst,
                    mortal_sh3_jobs_[static_cast<std::size_t>(j)]
                );
            }
        });

        mortal_sh3_order_.resize(static_cast<std::size_t>(n_sh3));
        for (int j = 0; j < n_sh3; ++j) {
            mortal_sh3_order_[static_cast<std::size_t>(j)] = j;
        }
        std::sort(mortal_sh3_order_.begin(), mortal_sh3_order_.end(), [&](int a, int b) noexcept {
            const MortalSh3Job& ja = mortal_sh3_jobs_[static_cast<std::size_t>(a)];
            const MortalSh3Job& jb = mortal_sh3_jobs_[static_cast<std::size_t>(b)];
            if (ja.len_div3 != jb.len_div3) {
                return ja.len_div3 > jb.len_div3;
            }
            if (ja.T != jb.T) {
                return ja.T > jb.T;
            }
            if (ja.depth1_split != jb.depth1_split) {
                return ja.depth1_split;
            }
            if (ja.nc != jb.nc) {
                return ja.nc > jb.nc;
            }
            return ja.slot < jb.slot;
        });

        int d1_needed = 0;
        for (int ord = 0; ord < n_sh3; ++ord) {
            const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
            MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
            if (!job.fallback_only && job.n_left > 0 && job.nc > 0 && job.depth1_split) {
                job.depth1_cand_base = d1_needed;
                d1_needed += job.nc;
            }
        }
        if (mortal_sh3_d1_cands_.size() < static_cast<std::size_t>(d1_needed)) {
            mortal_sh3_d1_cands_.resize(static_cast<std::size_t>(d1_needed));
        }
        if (d1_needed > 0) {
            mortal_sh3_d1_owners_.resize(static_cast<std::size_t>(d1_needed));
            for (int ord = 0; ord < n_sh3; ++ord) {
                const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
                const MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                if (!job.fallback_only && job.n_left > 0 && job.nc > 0 && job.depth1_split) {
                    for (int ci = 0; ci < job.nc; ++ci) {
                        mortal_sh3_d1_owners_[static_cast<std::size_t>(job.depth1_cand_base + ci)] =
                            ext_pool_detail::MortalSh3D1Owner{j, ci};
                    }
                }
            }
            // Parallelize depth-1 draw precomputation across disjoint 64B-aligned
            // `MortalSh3Depth1Cand` & `job.cands[ci]` slots (100% DRF & deterministic).
            auto prep_d1_range = [&](int lo, int hi) noexcept {
                for (int idx = lo; idx < hi; ++idx) {
                    const ext_pool_detail::MortalSh3D1Owner& ow =
                        mortal_sh3_d1_owners_[static_cast<std::size_t>(idx)];
                    mortal_sh3_prep_depth1_cand(
                        tables_,
                        mortal_sh3_jobs_[static_cast<std::size_t>(ow.job_idx)],
                        ow.cand_idx,
                        mortal_sh3_d1_cands_[static_cast<std::size_t>(idx)]
                    );
                }
            };
            if (d1_needed >= 8) {
                pool_.parallel_for_dynamic(d1_needed, 1, prep_d1_range);
            } else {
                prep_d1_range(0, d1_needed);
            }
        }

        for (int ord = 0; ord < n_sh3; ++ord) {
            const int j = mortal_sh3_order_[static_cast<std::size_t>(ord)];
            const MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
            if (job.fallback_only || job.n_left <= 0 || job.nc <= 0) {
                continue;
            }
            if (job.depth1_split) {
                for (int ci = 0; ci < job.nc; ++ci) {
                    const auto d1_idx = static_cast<std::size_t>(job.depth1_cand_base + ci);
                    const MortalSh3Depth1Cand& d1 = mortal_sh3_d1_cands_[d1_idx];
                    for (int ii = 0; ii < d1.n_items; ++ii) {
                        mortal_sh3_tasks_.push_back(MortalSh3Task{j, ci, ii});
                    }
                }
            } else {
                for (int ci = 0; ci < job.nc; ++ci) {
                    mortal_sh3_tasks_.push_back(MortalSh3Task{j, ci, -1});
                }
            }
        }
    }

    const int n_sh3_tasks = static_cast<int>(mortal_sh3_tasks_.size());
    const int n_non_sh3 = static_cast<int>(mortal_non_sh3_order_.size());
    const int total_items = n_sh3_tasks + n_non_sh3 + n_hero;
    if (total_items > 0) {
        for (auto& tag : worker_sh3_tag_) {
            tag.last_job = -1;
        }
        pool_.parallel_for_indexed(total_items, 1, [&](int wid, int lo, int hi) {
            MortalThreadCache* m_cache =
                (n_nn > 0) ? mortal_caches_[static_cast<std::size_t>(wid)].get() : nullptr;
            int& last_sh3_job = worker_sh3_tag_[static_cast<std::size_t>(wid)].last_job;
            for (int idx = lo; idx < hi; ++idx) {
                if (idx < n_sh3_tasks) {
                    const MortalSh3Task& task = mortal_sh3_tasks_[static_cast<std::size_t>(idx)];
                    mortal_sh3_run_task(
                        tables_,
                        *m_cache,
                        mortal_sh3_jobs_[static_cast<std::size_t>(task.job_idx)],
                        mortal_sh3_d1_cands_.data(),
                        task,
                        last_sh3_job
                    );
                } else if (idx < n_sh3_tasks + n_non_sh3) {
                    last_sh3_job = -1;
                    const int slot =
                        mortal_non_sh3_order_[static_cast<std::size_t>(idx - n_sh3_tasks)];
                    const int dst_slot = (mt.dst_slots != nullptr) ? mt.dst_slots[slot] : slot;
                    const auto du = static_cast<std::size_t>(dst_slot);
                    const int g = mt.lanes[slot];
                    std::uint8_t* mask_dst =
                        mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                    if (packed) {
                        std::uint32_t* bin_dst =
                            mt.obs_bin + du * static_cast<std::size_t>(kMortalPackedBinU32s);
                        float* cont_dst =
                            mt.obs_cont + du * static_cast<std::size_t>(kMortalPackedContFloats);
                        encode_mortal_packed_single(
                            coh.states[static_cast<std::size_t>(g)],
                            tables_,
                            *m_cache,
                            bin_dst,
                            cont_dst,
                            mask_dst,
                            false,
                            false,
                            agari_guard
                        );
                    } else {
                        float* obs_dst =
                            mt.obs_unpacked + du * static_cast<std::size_t>(kMortalObsFloats);
                        encode_mortal_single_ext(
                            coh.states[static_cast<std::size_t>(g)],
                            tables_,
                            *m_cache,
                            obs_dst,
                            mask_dst,
                            false,
                            false,
                            true,
                            agari_guard
                        );
                    }
                } else {
                    const int h_idx = idx - n_sh3_tasks - n_non_sh3;
                    const int dst_slot = (ht.dst_slots != nullptr) ? ht.dst_slots[h_idx] : h_idx;
                    const auto du = static_cast<std::size_t>(dst_slot);
                    const int g = ht.lanes[h_idx];
                    const std::uint8_t pol = (ht.slot_policy != nullptr) ? ht.slot_policy[du] : 1U;
                    const int slot_wv = (pol == 2U) ? ht.wire_version_b : ht.wire_version;
                    const auto h_evu = static_cast<std::size_t>(ht.max_events);
                    mahcu::u16* const ext_slot_ptr = (ht.tok_ext != nullptr)
                        ? (ht.tok_ext +
                           du * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73))
                        : nullptr;
                    mahcu::u16* const cf_slot_ptr = (ht.cand_feat != nullptr)
                        ? (ht.cand_feat +
                           du * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73))
                        : nullptr;
                    mahcu::u16* const pass_ext =
                        hydra3::tpu_host::wire_has_tok_ext(slot_wv) ? ext_slot_ptr : nullptr;
                    mahcu::u16* const pass_cf =
                        hydra3::tpu_host::wire_has_cand_feat(slot_wv) ? cf_slot_ptr : nullptr;
                    if (ext_slot_ptr != nullptr && pass_ext == nullptr) {
                        std::memset(
                            ext_slot_ptr,
                            0,
                            static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) *
                                sizeof(mahcu::u16)
                        );
                    }
                    if (cf_slot_ptr != nullptr && pass_cf == nullptr) {
                        std::memset(
                            cf_slot_ptr,
                            0,
                            static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) *
                                sizeof(mahcu::u16)
                        );
                    }
                    mahcu::u32* const ev_slot_ptr = ht.events_u32 + du * h_evu;
                    ext_pool_detail::encode_v72_single_slot(
                        tables_,
                        coh.states[static_cast<std::size_t>(g)],
                        rules_,
                        meta_,
                        ht.tok_pad128 + du * 39U * 128U,
                        ev_slot_ptr,
                        ht.event_lens + du,
                        ht.desc_bk + du * 32U * 16U,
                        ht.cand_actions + du * 32U,
                        ht.legal_counts + du,
                        slot_wv,
                        pass_ext,
                        pass_cf,
                        &cand_overflow_total_
                    );
                    const std::size_t slot_evu =
                        static_cast<std::size_t>(hydra3::tpu_host::max_events_for_wire(slot_wv));
                    if (h_evu > slot_evu) {
                        std::memset(
                            ev_slot_ptr + slot_evu,
                            0,
                            (h_evu - slot_evu) * sizeof(mahcu::u32)
                        );
                    }
                }
            }
        });
    }

    if (n_sh3 > 0) {
        pool_.parallel_for_dynamic(n_sh3, 1, [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                MortalSh3Job& job = mortal_sh3_jobs_[static_cast<std::size_t>(j)];
                const auto du = static_cast<std::size_t>(job.slot);
                const mahcu::State& st = coh.states[static_cast<std::size_t>(job.lane)];
                std::uint8_t* mask_dst = mt.mask46 + du * static_cast<std::size_t>(kMortalActSpace);
                if (packed) {
                    std::uint32_t* bin_dst =
                        mt.obs_bin + du * static_cast<std::size_t>(kMortalPackedBinU32s);
                    float* cont_dst =
                        mt.obs_cont + du * static_cast<std::size_t>(kMortalPackedContFloats);
                    mortal_sh3_finalize_job_packed(
                        st,
                        tables_,
                        job,
                        mortal_sh3_d1_cands_.data(),
                        bin_dst,
                        cont_dst,
                        mask_dst,
                        agari_guard
                    );
                } else {
                    float* obs_dst =
                        mt.obs_unpacked + du * static_cast<std::size_t>(kMortalObsFloats);
                    mortal_sh3_finalize_job_unpacked(
                        st,
                        tables_,
                        job,
                        mortal_sh3_d1_cands_.data(),
                        obs_dst,
                        mask_dst,
                        agari_guard
                    );
                }
            }
        });
    }
}

void ExtEvalPool::pack_epsilon_2d_locked(
    const EpsilonBatchBuffers& eb,
    int b_pad,
    Eps2DPack& out,
    int n_valid,
    bool sparse_tail
) {
    pack_epsilon_2d_with_executor(
        eb,
        b_pad,
        out,
        [&](int total, const auto& fn) {
            if (total <= 2) {
                fn(0, total);
            } else {
                pool_.parallel_for_dynamic(total, 2, fn);
            }
        },
        n_valid,
        sparse_tail
    );
}

void ExtEvalPool::pack_eps_flat_locked(const EpsilonBatchBuffers& eb, int b_pad, EpsFlatPack& out) {
    const EpsFlatLayout L =
        compute_eps_flat_layout(b_pad, eb.max_ev, eb.max_tr, eb.max_act, eb.rel_attr_only);
    out.ensure(L);
    out.valid = (b_pad > 0);
    if (b_pad <= 0) {
        return;
    }
    eps_copy_tasks_.clear();
    constexpr std::size_t kChunkBytes = 262144U;
    auto push_seg = [&]<typename T>(T* dst_base, const T* src, EpsFlatSlice sl) {
        const std::size_t raw = sl.end - sl.start;
        const std::size_t pad = ext_pool_detail::align128_elems(raw) - raw;
        auto* dst_b = reinterpret_cast<std::byte*>(dst_base + sl.start);
        const auto* src_b = reinterpret_cast<const std::byte*>(src);
        const std::size_t total_bytes = raw * sizeof(T);
        const std::size_t pad_bytes = pad * sizeof(T);
        if (total_bytes == 0U && pad_bytes == 0U) {
            return;
        }
        if (total_bytes == 0U) {
            eps_copy_tasks_.push_back(
                ext_pool_detail::EpsCopyChunk{nullptr, nullptr, 0U, dst_b, pad_bytes}
            );
            return;
        }
        for (std::size_t off = 0U; off < total_bytes; off += kChunkBytes) {
            const std::size_t len = std::min(kChunkBytes, total_bytes - off);
            const bool is_last = (off + len == total_bytes);
            eps_copy_tasks_.push_back(
                ext_pool_detail::EpsCopyChunk{
                    dst_b + off,
                    src_b + off,
                    len,
                    is_last ? (dst_b + total_bytes) : nullptr,
                    is_last ? pad_bytes : 0U,
                }
            );
        }
    };

    push_seg(out.flat_i32.ptr, eb.round_cat.data(), L.round_cat);
    push_seg(out.flat_i32.ptr, eb.seat_cat.data(), L.seat_cat);
    push_seg(out.flat_i32.ptr, eb.tile_cat.data(), L.tile_cat);
    push_seg(out.flat_i32.ptr, eb.event_cat.data(), L.event_cat);
    push_seg(out.flat_i32.ptr, eb.n_events.data(), L.n_events);
    push_seg(out.flat_i32.ptr, eb.trans_cat.data(), L.trans_cat);
    push_seg(out.flat_i32.ptr, eb.trans_code.data(), L.trans_code);
    push_seg(out.flat_i32.ptr, eb.n_trans.data(), L.n_trans);
    push_seg(out.flat_i32.ptr, eb.action_col.data(), L.action_col);
    push_seg(out.flat_i32.ptr, eb.n_actions.data(), L.n_actions);

    push_seg(out.flat_f32.ptr, eb.round_scalar.data(), L.round_scalar);
    push_seg(out.flat_f32.ptr, eb.seat_scalar.data(), L.seat_scalar);
    push_seg(out.flat_f32.ptr, eb.event_scalar.data(), L.event_scalar);
    push_seg(out.flat_f32.ptr, eb.trans_scalar.data(), L.trans_scalar);
    push_seg(out.flat_f32.ptr, eb.discard_exact.data(), L.discard_exact);
    push_seg(out.flat_f32.ptr, eb.action_exact.data(), L.action_exact);
    push_seg(out.flat_f32.ptr, eb.prior.data(), L.prior);

    if (eb.rel_attr_only) {
        push_seg(out.flat_i16.ptr, eb.rel_attr.data(), L.rel);
    } else {
        push_seg(out.flat_i16.ptr, eb.rel_codes.data(), L.rel);
    }

    const int n_tasks = static_cast<int>(eps_copy_tasks_.size());
    auto run_range = [&](int lo, int hi) noexcept {
        for (int i = lo; i < hi; ++i) {
            const ext_pool_detail::EpsCopyChunk& c = eps_copy_tasks_[static_cast<std::size_t>(i)];
            if (c.copy_bytes > 0U) {
                std::memcpy(c.dst, c.src, c.copy_bytes);
            }
            if (c.pad_bytes > 0U) {
                std::memset(c.pad_dst, 0, c.pad_bytes);
            }
        }
    };
    if (n_tasks <= 2) {
        run_range(0, n_tasks);
    } else {
        pool_.parallel_for_dynamic(n_tasks, 1, run_range);
    }
}

}  // namespace hydra3::tpu_ext
