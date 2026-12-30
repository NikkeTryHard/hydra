#include "tests/mahcu_tpu_bc_host/host_tests.hpp"

#ifdef HYDRA3_HAS_BC_RUST
namespace hydra3_tpu_tests::mahcu_tpu_bc_host {

void write_file_text(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to write test file: " + path.string());
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs) {
        throw std::runtime_error("Short write to test file: " + path.string());
    }
}

std::string tenhou_filename(int idx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "2024010100gm-00a9-0000-%08d.jsonl", idx);
    return std::string(buf);
}

void check_padded_tail(const BcTpuSlotBuffers& sl, int valid_count, int B, int E, int K, bool v73) {
    const auto kcu = static_cast<std::size_t>(K);
    const auto evu = static_cast<std::size_t>(E);
    for (int i = valid_count; i < B; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        if (sl.actor_weight_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("Padded row has non-zero actor_weight_f32");
        }
        if (sl.critic_mask_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("Padded row has non-zero critic_mask_f32");
        }
        if (sl.forced_u8.ptr[iu] != 1U) {
            throw std::runtime_error("Padded row forced_u8 != 1");
        }
        if (sl.chosen_idx_i32.ptr[iu] != 0) {
            throw std::runtime_error("Padded row chosen_idx_i32 != 0");
        }
        if (sl.kyoku_dpts_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("Padded row kyoku_dpts_f32 != 0");
        }
        if (sl.event_lens_i32.ptr[iu] != 0) {
            throw std::runtime_error("Padded row event_lens_i32 != 0");
        }
        if (sl.cand_mask_u8.ptr[iu * kcu] != 1U) {
            throw std::runtime_error("Padded row cand_mask_u8[i, 0] != 1");
        }
        for (int k = 1; k < K; ++k) {
            if (sl.cand_mask_u8.ptr[iu * kcu + static_cast<std::size_t>(k)] != 0U) {
                throw std::runtime_error("Padded row cand_mask_u8[i, k>0] != 0");
            }
        }
        for (int r = 0; r < 4; ++r) {
            if (sl.final_rank4_u8.ptr[iu * 4U + static_cast<std::size_t>(r)] >= 4U) {
                throw std::runtime_error("Padded row final_rank4_u8 out of {0..3}");
            }
        }
        for (std::size_t j = 0U; j < evu; ++j) {
            if (sl.events_u32.ptr[iu * evu + j] != 0U) {
                throw std::runtime_error("Padded row has non-zero events_u32");
            }
        }
        for (std::size_t j = 0U; j < 4U * 37U; ++j) {
            if (sl.b1_target_u8.ptr[iu * 4U * 37U + j] != 0U) {
                throw std::runtime_error("Padded row has non-zero b1_target_u8");
            }
        }
        for (std::size_t j = 0U; j < 3U * 34U; ++j) {
            if (sl.b2_wait_u8.ptr[iu * 3U * 34U + j] != 0U ||
                sl.b2_danger_u8.ptr[iu * 3U * 34U + j] != 0U) {
                throw std::runtime_error("Padded row has non-zero b2 targets");
            }
        }
        if (v73) {
            for (std::size_t j = 0U; j < static_cast<std::size_t>(kTpuTokExtFloatsV73); ++j) {
                if (sl.tok_ext_u16.ptr[iu * static_cast<std::size_t>(kTpuTokExtFloatsV73) + j] !=
                    0U) {
                    throw std::runtime_error("Padded row has non-zero tok_ext_u16");
                }
            }
        }
    }
}

void check_privq_padded_tail(
    const BcTpuPrivqSlotBuffers& sl,
    int valid_count,
    int B_pq,
    int E,
    int K,
    bool v73
) {
    const auto kcu = static_cast<std::size_t>(K);
    const auto evu = static_cast<std::size_t>(E);
    const auto pub_n = static_cast<std::size_t>(kTpuTokenFloatsV72);
    const auto priv_n = static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
    const auto ext_n = static_cast<std::size_t>(kTpuTokExtFloatsV73);
    const auto cf_n = kcu * static_cast<std::size_t>(kTpuCandFeatColsV73);

    for (int i = valid_count; i < B_pq; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        if (sl.critic_mask_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("PrivQ padded row has non-zero critic_mask_f32");
        }
        if (sl.chosen_idx_i32.ptr[iu] != 0) {
            throw std::runtime_error("PrivQ padded row chosen_idx_i32 != 0");
        }
        if (sl.kyoku_dpts_f32.ptr[iu] != 0.0F) {
            throw std::runtime_error("PrivQ padded row kyoku_dpts_f32 != 0");
        }
        if (sl.event_lens_i32.ptr[iu] != 0) {
            throw std::runtime_error("PrivQ padded row event_lens_i32 != 0");
        }
        for (int r = 0; r < 4; ++r) {
            if (sl.final_rank4_u8.ptr[iu * 4U + static_cast<std::size_t>(r)] != 255U) {
                throw std::runtime_error("PrivQ padded row final_rank4_u8 != 255");
            }
        }
        for (std::size_t k = 0U; k < kcu; ++k) {
            if (sl.cand_mask_u8.ptr[iu * kcu + k] != 0U) {
                throw std::runtime_error("PrivQ padded row cand_mask_u8 != 0");
            }
        }
        for (std::size_t j = 0U; j < kcu * 16U; ++j) {
            if (sl.cand_desc_i8.ptr[iu * kcu * 16U + j] != 0) {
                throw std::runtime_error("PrivQ padded row cand_desc_i8 != 0");
            }
        }
        for (std::size_t j = 0U; j < evu; ++j) {
            if (sl.events_u32.ptr[iu * evu + j] != 0U) {
                throw std::runtime_error("PrivQ padded row events_u32 != 0");
            }
        }
        for (std::size_t j = 0U; j < pub_n; ++j) {
            if (sl.tok_pub_u16.ptr[iu * pub_n + j] != 0U) {
                throw std::runtime_error("PrivQ padded row tok_pub_u16 != 0");
            }
        }
        for (std::size_t j = 0U; j < priv_n; ++j) {
            if (sl.priv_extra_u16.ptr[iu * priv_n + j] != 0U) {
                throw std::runtime_error("PrivQ padded row priv_extra_u16 != 0");
            }
        }
        if (v73) {
            for (std::size_t j = 0U; j < ext_n; ++j) {
                if (sl.tok_ext_u16.ptr[iu * ext_n + j] != 0U) {
                    throw std::runtime_error("PrivQ padded row tok_ext_u16 != 0");
                }
            }
            for (std::size_t j = 0U; j < cf_n; ++j) {
                if (sl.cand_feat_u16.ptr[iu * cf_n + j] != 0U) {
                    throw std::runtime_error("PrivQ padded row cand_feat_u16 != 0");
                }
            }
        }
    }
}

std::vector<RefPrivqRow> build_nonforced_ref_rows(
    const H3BcReplayV72Result& rep,
    const mahcu::Tables& tables
) {
    const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    mahcu::V72EncodeMeta meta{};
    meta.privq_factorization_a = true;
    const auto pub_n = static_cast<std::size_t>(mahcu::kTokenFloatsV72);
    const auto priv_full_n = static_cast<std::size_t>(mahcu::kPrivTokenFloatsV72);
    const auto priv_ex_n = static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
    std::vector<mahcu::u16> ref_priv_full(priv_full_n);
    std::vector<RefPrivqRow> out;

    for (std::size_t i = 0U; i < rep.decisions_len; ++i) {
        const H3BcV72RawDecision& raw = rep.decisions[i];
        if (raw.forced != 0U) {
            continue;
        }
        mahcu::State st{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables, rules);
        RefPrivqRow row{};
        row.tok_pub.resize(pub_n);
        row.priv_extra.resize(priv_ex_n);
        mahcu::encode_actor_tokens_v72(tables, st, rules, meta, false, row.tok_pub.data());
        mahcu::encode_priv_tokens_v72(tables, st, rules, meta, ref_priv_full.data());
        for (int tok = 0; tok < mahcu::kTokenCountV72; ++tok) {
            std::memcpy(
                row.priv_extra.data() + static_cast<std::size_t>(tok) * kTpuPrivExtraColsV72,
                ref_priv_full.data() + static_cast<std::size_t>(tok) * mahcu::kPrivTokenWidthV72 +
                    128U,
                16U * sizeof(mahcu::u16)
            );
        }
        out.push_back(std::move(row));
    }
    return out;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_bc_host
#endif  // HYDRA3_HAS_BC_RUST
