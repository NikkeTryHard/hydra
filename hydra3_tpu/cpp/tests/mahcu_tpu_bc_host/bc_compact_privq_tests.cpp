#include "tests/mahcu_tpu_bc_host/host_tests.hpp"

#ifdef HYDRA3_HAS_BC_RUST
namespace hydra3_tpu_tests::mahcu_tpu_bc_host {

void verify_compact_privq_for_version(
    const std::string& tables_dir,
    const std::filesystem::path& train_dir,
    const std::filesystem::path& val_dir,
    const std::vector<RefPrivqRow>& ref_rows,
    std::size_t expected_raw_total,
    std::size_t expected_forced_total,
    int wire_version,
    int max_events
) {
    constexpr int kActorBatch = 256;
    constexpr int kPrivqBatch = 16;
    constexpr int kMaxCands = 32;
    const bool is_v73 = (wire_version >= mahcu::kWireVersionV73);

    // Baseline inline prefetcher to establish exact inline raw & critic_keep counts.
    BcTpuPrefetcherConfig base_cfg{};
    base_cfg.tables_dir = tables_dir;
    base_cfg.train_dirs = {train_dir.string()};
    base_cfg.val_dirs = {val_dir.string()};
    base_cfg.batch_size = kActorBatch;
    base_cfg.wire_version = wire_version;
    base_cfg.max_events = max_events;
    base_cfg.max_cands = kMaxCands;
    base_cfg.reservoir_decisions = 2048U;
    base_cfg.chunk_decisions = 512U;
    base_cfg.rust_workers = 4;
    base_cfg.encode_workers = 8;
    base_cfg.seed = 742026ULL;
    base_cfg.tenhou_00a9_only = true;
    base_cfg.privq_factorization_a = true;
    base_cfg.critic_subsample_kyoku = true;
    base_cfg.is_val = false;
    base_cfg.epochs = 2;
    base_cfg.drop_forced = false;
    base_cfg.privq_batch_size = 0;

    std::size_t inline_raw_total = 0U;
    std::size_t inline_critic_kept = 0U;
    {
        BcTpuPrefetcher inline_pf(base_cfg);
        while (true) {
            const int sid = inline_pf.pop_batch_slot();
            if (sid < 0) {
                break;
            }
            const auto& sl = inline_pf.slot_buffers(sid);
            if (sl.priv_extra_u16.ptr == nullptr) {
                throw std::runtime_error("Inline mode must allocate priv_extra_u16");
            }
            if (sl.dropped_forced != 0ULL) {
                throw std::runtime_error("Inline mode with drop_forced=false must report 0 drops");
            }
            inline_raw_total += static_cast<std::size_t>(sl.valid_count);
            for (int i = 0; i < sl.valid_count; ++i) {
                if (sl.critic_mask_f32.ptr[i] > 0.5F) {
                    ++inline_critic_kept;
                }
            }
            inline_pf.release_slot(sid);
        }
        inline_pf.close();
    }
    if (inline_raw_total != expected_raw_total) {
        throw std::runtime_error("Inline baseline raw total mismatch");
    }

    // Compacted mode: drop_forced=true + privq_batch_size=16.
    BcTpuPrefetcherConfig ccfg = base_cfg;
    ccfg.drop_forced = true;
    ccfg.privq_batch_size = kPrivqBatch;

    BcTpuPrefetcher pf(ccfg);
    if (!pf.drop_forced() || pf.privq_batch_size() != kPrivqBatch) {
        throw std::runtime_error("Compacted prefetcher getters mismatch");
    }

    std::size_t actor_valid = 0U;
    std::uint64_t total_dropped_forced = 0ULL;
    std::uint64_t actor_mm = 0ULL;
    std::size_t pq_valid = 0U;
    std::uint64_t pq_mm = 0ULL;
    int pq_batches = 0;
    int pq_partial_batches = 0;

    const auto pub_bytes = static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(mahcu::u16);
    const auto priv_bytes =
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(mahcu::u16);

    auto inspect_privq_slot = [&](int pq_sid) {
        const auto& pq_sl = pf.privq_slot_buffers(pq_sid);
        if (pq_sl.valid_count <= 0 || pq_sl.valid_count > kPrivqBatch) {
            throw std::runtime_error("PrivQ slot valid_count out of range");
        }
        if (pq_sl.valid_count < kPrivqBatch) {
            ++pq_partial_batches;
        }
        if (pq_sl.priv_extra_u16.ptr == nullptr) {
            throw std::runtime_error("PrivQ slot missing priv_extra_u16");
        }
        if (is_v73) {
            if (pq_sl.tok_ext_u16.ptr == nullptr || pq_sl.cand_feat_u16.ptr == nullptr) {
                throw std::runtime_error("PrivQ slot missing v7.3 slabs");
            }
        } else {
            if (pq_sl.tok_ext_u16.ptr != nullptr || pq_sl.cand_feat_u16.ptr != nullptr) {
                throw std::runtime_error("PrivQ slot unexpectedly allocated v7.3 slabs");
            }
        }
        pq_mm += pq_sl.mismatches;
        pq_valid += static_cast<std::size_t>(pq_sl.valid_count);

        for (int i = 0; i < pq_sl.valid_count; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            if (pq_sl.critic_mask_f32.ptr[iu] != 1.0F) {
                throw std::runtime_error("PrivQ valid row critic_mask_f32 != 1.0");
            }
            const int ch = pq_sl.chosen_idx_i32.ptr[iu];
            if (ch < 0 || ch >= kMaxCands ||
                pq_sl.cand_mask_u8.ptr
                        [iu * static_cast<std::size_t>(kMaxCands) + static_cast<std::size_t>(ch)] !=
                    1U) {
                throw std::runtime_error("PrivQ valid row chosen_idx not legal in cand_mask_u8");
            }
            for (int r = 0; r < 4; ++r) {
                if (pq_sl.final_rank4_u8.ptr[iu * 4U + static_cast<std::size_t>(r)] >= 4U) {
                    throw std::runtime_error("PrivQ valid row final_rank4_u8 out of {0..3}");
                }
            }
            const mahcu::u16* got_pub =
                pq_sl.tok_pub_u16.ptr + iu * static_cast<std::size_t>(kTpuTokenFloatsV72);
            const mahcu::u16* got_priv = pq_sl.priv_extra_u16.ptr +
                iu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            bool matched_ref = false;
            for (const auto& ref : ref_rows) {
                if (std::memcmp(got_pub, ref.tok_pub.data(), pub_bytes) == 0 &&
                    std::memcmp(got_priv, ref.priv_extra.data(), priv_bytes) == 0) {
                    matched_ref = true;
                    break;
                }
            }
            if (!matched_ref) {
                throw std::runtime_error(
                    "PrivQ row tok_pub_u16 / priv_extra_u16 bit parity mismatch against reference"
                );
            }
        }
        check_privq_padded_tail(
            pq_sl,
            pq_sl.valid_count,
            kPrivqBatch,
            max_events,
            kMaxCands,
            is_v73
        );
        ++pq_batches;
        pf.release_privq_slot(pq_sid);
    };

    while (true) {
        const int sid = pf.pop_batch_slot();
        if (sid < 0) {
            break;
        }
        const auto& sl = pf.slot_buffers(sid);
        if (sl.priv_extra_u16.ptr != nullptr) {
            throw std::runtime_error(
                "Actor slot must omit priv_extra_u16 when privq_batch_size > 0"
            );
        }
        for (int i = 0; i < sl.valid_count; ++i) {
            if (sl.forced_u8.ptr[i] != 0U) {
                throw std::runtime_error("Actor slot contained forced row under drop_forced=true");
            }
            if (sl.actor_weight_f32.ptr[i] <= 0.0F) {
                throw std::runtime_error("Non-forced Actor row must have actor_weight_f32 > 0");
            }
            const std::uint8_t* b1 = sl.b1_target_u8.ptr + static_cast<std::size_t>(i) * 4U * 37U;
            int b1_sum = 0;
            for (std::size_t j = 0U; j < 4U * 37U; ++j) {
                b1_sum += static_cast<int>(b1[j]);
            }
            if (b1_sum <= 0 || b1_sum > 136) {
                throw std::runtime_error(
                    "Compacted Actor row b1_target_u8 [4, 37] missing or out of conservation range"
                );
            }
        }
        check_padded_tail(sl, sl.valid_count, kActorBatch, max_events, kMaxCands, is_v73);
        actor_valid += static_cast<std::size_t>(sl.valid_count);
        total_dropped_forced += sl.dropped_forced;
        actor_mm += sl.mismatches;
        pf.release_slot(sid);

        while (true) {
            const int pq_sid = pf.pop_privq_batch_slot(false);
            if (pq_sid < 0) {
                break;
            }
            inspect_privq_slot(pq_sid);
        }
    }

    // Drain any remaining compacted PrivQ batches (including final partial tail) after Actor EOF.
    while (true) {
        const int pq_sid = pf.pop_privq_batch_slot(true);
        if (pq_sid < 0) {
            break;
        }
        inspect_privq_slot(pq_sid);
    }
    pf.close();

    if (actor_mm != 0ULL || pq_mm != 0ULL) {
        throw std::runtime_error("Non-zero mismatches in compacted PrivQ mode");
    }
    if (total_dropped_forced != static_cast<std::uint64_t>(expected_forced_total) ||
        total_dropped_forced == 0ULL) {
        throw std::runtime_error(
            "dropped_forced mismatch: got=" + std::to_string(total_dropped_forced) +
            " exp=" + std::to_string(expected_forced_total)
        );
    }
    if (actor_valid + static_cast<std::size_t>(total_dropped_forced) != expected_raw_total) {
        throw std::runtime_error(
            "actor_valid + dropped_forced != expected_raw_total: " + std::to_string(actor_valid) +
            " + " + std::to_string(total_dropped_forced) +
            " != " + std::to_string(expected_raw_total)
        );
    }
    if (pq_valid != inline_critic_kept) {
        throw std::runtime_error(
            "PrivQ valid row total mismatch vs inline: got=" + std::to_string(pq_valid) +
            " exp=" + std::to_string(inline_critic_kept)
        );
    }
    if (pq_batches <= 1 || pq_partial_batches != 1) {
        throw std::runtime_error(
            "Expected multiple full PrivQ batches plus 1 final partial tail batch"
        );
    }
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_bc_host
#endif  // HYDRA3_HAS_BC_RUST
