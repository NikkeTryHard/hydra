#include "tests/mahcu_tpu_bc_host/host_tests.hpp"

#ifdef HYDRA3_HAS_BC_RUST
namespace hydra3_tpu_tests::mahcu_tpu_bc_host {

void verify_wire_parity_for_version(
    const std::string& tables_dir,
    const std::filesystem::path& single_dir,
    const H3BcReplayV72Result& rep,
    const mahcu::Tables& tables,
    int wire_version,
    int max_events
) {
    constexpr int B = 64;
    constexpr int K = 32;
    const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    mahcu::V72EncodeMeta meta{};
    meta.privq_factorization_a = true;

    BcTpuPrefetcherConfig cfg{};
    cfg.tables_dir = tables_dir;
    cfg.train_dirs = {single_dir.string()};
    cfg.val_dirs = {};
    cfg.batch_size = B;
    cfg.wire_version = wire_version;
    cfg.max_events = max_events;
    cfg.max_cands = K;
    cfg.reservoir_decisions = 0U;
    cfg.chunk_decisions = 128U;
    cfg.rust_workers = 1;
    cfg.encode_workers = 4;
    cfg.seed = 742026ULL;
    cfg.tenhou_00a9_only = true;
    cfg.privq_factorization_a = true;
    cfg.critic_subsample_kyoku = false;
    cfg.is_val = false;
    cfg.epochs = 1;

    BcTpuPrefetcher pf(cfg);
    const auto sum = pf.manifest_summary();
    if (sum.train_games != 1U || sum.val_games != 0U) {
        throw std::runtime_error("Unexpected manifest_summary on single-game parity test");
    }

    const int slot_id = pf.pop_batch_slot();
    if (slot_id < 0) {
        throw std::runtime_error("Expected at least 1 batch on single-game parity test");
    }
    const auto& sl = pf.slot_buffers(slot_id);
    const auto n_ref = static_cast<int>(rep.decisions_len);
    if (sl.valid_count != n_ref) {
        throw std::runtime_error("valid_count mismatch vs direct Rust replay");
    }
    if (sl.mismatches != 0ULL) {
        throw std::runtime_error("Non-zero chosen_action_id mismatches on realistic MJAI game");
    }
    if (wire_version >= mahcu::kWireVersionV73) {
        if (sl.tok_ext_u16.ptr == nullptr || sl.cand_feat_u16.ptr == nullptr) {
            throw std::runtime_error("v7.3 slabs missing for wire_version=7");
        }
    } else {
        if (sl.tok_ext_u16.ptr != nullptr || sl.cand_feat_u16.ptr != nullptr) {
            throw std::runtime_error("v7.3 slabs unexpectedly allocated for wire_version=6");
        }
    }

    std::vector<mahcu::u16> ref_pub(static_cast<std::size_t>(mahcu::kTokenFloatsV72));
    std::vector<mahcu::u16> ref_priv(static_cast<std::size_t>(mahcu::kPrivTokenFloatsV72));
    std::vector<mahcu::i8> ref_desc(125U * 16U);

    for (int i = 0; i < n_ref; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const H3BcV72RawDecision& raw = rep.decisions[i];
        mahcu::State st{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables, rules);

        mahcu::encode_actor_tokens_v72(tables, st, rules, meta, false, ref_pub.data());
        mahcu::encode_priv_tokens_v72(tables, st, rules, meta, ref_priv.data());

        const mahcu::u16* got_pub =
            sl.tok_pub_u16.ptr + iu * static_cast<std::size_t>(kTpuTokenFloatsV72);
        if (std::memcmp(
                got_pub,
                ref_pub.data(),
                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(mahcu::u16)
            ) != 0) {
            throw std::runtime_error(
                "tok_pub_u16 bit mismatch at row " + std::to_string(i) +
                " wire_version=" + std::to_string(wire_version)
            );
        }

        const mahcu::u16* got_priv = sl.priv_extra_u16.ptr +
            iu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
        for (int tok = 0; tok < mahcu::kTokenCountV72; ++tok) {
            const mahcu::u16* ref_row =
                ref_priv.data() + static_cast<std::size_t>(tok) * mahcu::kPrivTokenWidthV72 + 128U;
            const mahcu::u16* got_row =
                got_priv + static_cast<std::size_t>(tok) * kTpuPrivExtraColsV72;
            if (std::memcmp(ref_row, got_row, 16U * sizeof(mahcu::u16)) != 0) {
                throw std::runtime_error(
                    "priv_extra_u16 bit mismatch at row " + std::to_string(i) + " tok " +
                    std::to_string(tok)
                );
            }
        }

        const std::uint32_t* got_ev = sl.events_u32.ptr + iu * static_cast<std::size_t>(max_events);
        mahcu::PublicEventV72 ref_ev_tmp[mahcu::kMaxEventsV73];
        const int ref_ev_len = (wire_version >= mahcu::kWireVersionV73)
            ? mahcu::encode_public_events_v73(st, ref_ev_tmp)
            : mahcu::encode_public_events_v72(st, ref_ev_tmp);
        if (sl.event_lens_i32.ptr[iu] != ref_ev_len) {
            throw std::runtime_error("event_lens_i32 mismatch at row " + std::to_string(i));
        }
        for (int e = 0; e < ref_ev_len; ++e) {
            std::uint32_t exp_bits = 0U;
            std::memcpy(&exp_bits, &ref_ev_tmp[e], sizeof(std::uint32_t));
            if (got_ev[e] != exp_bits) {
                throw std::runtime_error("events_u32 mismatch at row " + std::to_string(i));
            }
        }
        for (int e = ref_ev_len; e < max_events; ++e) {
            if (got_ev[e] != 0U) {
                throw std::runtime_error("events_u32 tail not zero at row " + std::to_string(i));
            }
        }

        mahcu::ShantenOutV71 sh{};
        mahcu::v71_detail::ContextV71 ctx{};
        mahcu::v71_detail::prepare_context_v71(st, false, ctx);
        compute_shanten_v71_fast_cpu(tables, st, ctx, false, sh);
        const int lc = mahcu::encode_action_descriptors_v71(
            st,
            sh.riichi_tenpai_mask,
            nullptr,
            ref_desc.data()
        );
        const int lc_lim = std::min(lc, K);

        const std::int8_t* got_desc = sl.cand_desc_i8.ptr + iu * static_cast<std::size_t>(K) * 16U;
        if (lc_lim > 0 &&
            std::memcmp(got_desc, ref_desc.data(), static_cast<std::size_t>(lc_lim) * 16U) != 0) {
            throw std::runtime_error("cand_desc_i8 mismatch at row " + std::to_string(i));
        }
        const int ch = sl.chosen_idx_i32.ptr[iu];
        if (ch < 0 || ch >= lc_lim) {
            throw std::runtime_error("chosen_idx_i32 out of bounds at row " + std::to_string(i));
        }
        if (static_cast<std::uint8_t>(got_desc[ch * 16]) != raw.chosen_action_id) {
            throw std::runtime_error(
                "chosen_idx_i32 action_id mismatch at row " + std::to_string(i)
            );
        }
        const bool exp_forced = (raw.forced != 0U) || (lc_lim <= 1);
        if ((sl.forced_u8.ptr[iu] != 0U) != exp_forced) {
            throw std::runtime_error("forced_u8 mismatch at row " + std::to_string(i));
        }
        if (exp_forced && sl.actor_weight_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("forced row must have actor_weight_f32 == 0");
        }
        if (!exp_forced && sl.actor_weight_f32.ptr[iu] <= 0.0F) {
            throw std::runtime_error("non-forced row must have actor_weight_f32 > 0");
        }

        const int hero = static_cast<int>(raw.pub.seat) & 3;
        for (int rel = 0; rel < 4; ++rel) {
            const std::uint8_t exp_rk = raw.term_ranks4[(hero + rel) & 3];
            const std::uint8_t got_rk =
                sl.final_rank4_u8.ptr[iu * 4U + static_cast<std::size_t>(rel)];
            if (got_rk != exp_rk) {
                throw std::runtime_error("final_rank4_u8 relative rotation mismatch");
            }
        }
        if (std::fabs(sl.kyoku_dpts_f32.ptr[iu] - static_cast<float>(raw.kyoku_delta_pts)) >
            1.0e-5F) {
            throw std::runtime_error("kyoku_dpts_f32 mismatch");
        }
        if (sl.critic_mask_f32.ptr[iu] != 1.0F) {
            throw std::runtime_error(
                "critic_mask_f32 expected 1.0 when critic_subsample_kyoku=false"
            );
        }

        int b1_sum = 0;
        const std::uint8_t* b1 = sl.b1_target_u8.ptr + iu * 4U * 37U;
        for (std::size_t j = 0U; j < 4U * 37U; ++j) {
            b1_sum += static_cast<int>(b1[j]);
        }
        if (b1_sum <= 0 || b1_sum > 136) {
            throw std::runtime_error(
                "b1_target_u8 [4, 37] sum out of valid tile conservation range"
            );
        }

        const std::uint8_t* bw = sl.b2_wait_u8.ptr + iu * 3U * 34U;
        const std::uint8_t* bd = sl.b2_danger_u8.ptr + iu * 3U * 34U;
        for (std::size_t j = 0U; j < 3U * 34U; ++j) {
            if (bw[j] > 1U || bd[j] > 1U) {
                throw std::runtime_error("b2_wait_u8 / b2_danger_u8 must be binary {0, 1}");
            }
            if (bd[j] > bw[j]) {
                throw std::runtime_error("b2_danger_u8 cannot exceed b2_wait_u8");
            }
        }
    }

    check_padded_tail(sl, n_ref, B, max_events, K, wire_version >= mahcu::kWireVersionV73);
    pf.release_slot(slot_id);
    if (pf.pop_batch_slot() != -1) {
        throw std::runtime_error("Expected clean EOF after draining single-game corpus");
    }
    pf.close();
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_bc_host
#endif  // HYDRA3_HAS_BC_RUST
