// Pure-CPU verification test for Hydra3 TPU Human-BC Prefetcher (`BcTpuPrefetcher`):
//   1. Bit-exact wire parity (v7.2 wire_version=6 & v7.3 wire_version=7) vs reference
//      `mahcu::encode_actor_tokens_v72`, `mahcu::encode_priv_tokens_v72`,
//      `encode_public_events_v72/v73`, and `encode_action_descriptors_v71`.
//   2. Zero chosen-action mismatches, exact actor-relative rank rotation, kyoku_dpts_f32 raw
//      points, forced_u8 & actor_weight_f32 masking, B1 [4, 37] conservation, B2 [3, 34] 0/1
//      unpacking, and NaN-free tail padding.
//   3. Multi-epoch train split + validation split + `critic_subsample_kyoku` count invariants.
//   4. Async 3-slot ring buffer throughput & immediate `close()` cancellation safety.
//   5. Upstream `drop_forced=true` + dense compacted PrivQ ring buffer (`privq_batch_size=16`)
//      invariants, bit-exact wire parity (v7.2 & v7.3), validation overrides, and early cancel.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HYDRA3_HAS_BC_RUST

#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu_tpu_bc.hpp"

using namespace hydra3::tpu_host;

namespace {

constexpr const char* kRealisticMjaiGame = R"json({"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","5mr","5m","E","S"],["E","E","4m","6m","8m","4p","6p","8p","4s","6s","8s","N","C"],["1m","3m","7m","1p","3p","7p","1s","3s","7s","S","N","P","F"],["2m","4m","9m","2p","4p","9p","2s","4s","9s","W","N","P","F"]]}
{"type":"tsumo","actor":0,"pai":"W"}
{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}
{"type":"pon","actor":1,"target":0,"pai":"E","consumed":["E","E"]}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"S"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"W","tsumogiri":false}
{"type":"reach_accepted","actor":0}
{"type":"tsumo","actor":1,"pai":"P"}
{"type":"dahai","actor":1,"pai":"P","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"F"}
{"type":"dahai","actor":2,"pai":"S","tsumogiri":false}
{"type":"hora","actor":0,"target":2,"pai":"S","scores":[36000,25000,14000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";

constexpr const char* kTwoKyokuMjaiWithForced =
    R"json({"type":"start_game","names":["Alice","Bob","Carol","Dave"]}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"N","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["8m","9m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","F"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}
{"type":"tsumo","actor":0,"pai":"1m"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}
{"type":"reach_accepted","actor":0}
{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}
{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"W"}
{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"9p"}
{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}
{"type":"tsumo","actor":1,"pai":"E"}
{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}
{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[8000,-8000,0,0]}
{"type":"end_kyoku"}
{"type":"start_kyoku","bakaze":"E","kyoku":2,"honba":0,"kyoutaku":0,"oya":1,"scores":[33000,17000,25000,25000],"dora_marker":"2p","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","8s","9s","E"],["2p","3p","4p","5p","6p","7p","2s","3s","4s","7m","8m","9m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","7s","8s","9s","N"]]}
{"type":"tsumo","actor":1,"pai":"9p"}
{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"W"}
{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}
{"type":"ryukyoku","reason":"fanpai","scores":[33000,17000,25000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(const char* tag) {
        const auto stamp =
            static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir = std::filesystem::temp_directory_path() /
            (std::string("hydra3_tpu_bc_test_") + tag + "_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDirGuard() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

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

struct ReplayGuard {
    H3BcReplayV72Result res{};

    ~ReplayGuard() {
        h3_bc_replay_v72_free(&res);
    }
};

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

struct RefPrivqRow {
    std::vector<mahcu::u16> tok_pub;
    std::vector<mahcu::u16> priv_extra;
};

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

}  // namespace

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    mahcu::TableSet table_set{};
    std::string tbl_err;
    if (!mahcu::load_tables(tables_dir, table_set, tbl_err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), tbl_err.c_str());
        return 1;
    }

    const std::string mjai(kRealisticMjaiGame);
    ReplayGuard rep_guard{};
    if (h3_bc_replay_v72_bytes(
            reinterpret_cast<const std::uint8_t*>(mjai.data()),
            mjai.size(),
            &rep_guard.res
        ) != 0) {
        std::fprintf(stderr, "FAIL: h3_bc_replay_v72_bytes: %s\n", h3_bc_last_error());
        return 1;
    }
    if (rep_guard.res.decisions_len == 0U) {
        std::fprintf(stderr, "FAIL: direct replay yielded 0 decisions\n");
        return 1;
    }
    const auto decs_per_game = rep_guard.res.decisions_len;

    // 1. Exact wire parity for wire_version=6 (v7.2) and wire_version=7 (v7.3)
    {
        TempDirGuard tmp("parity");
        const auto single_dir = tmp.dir / "single";
        write_file_text(single_dir / tenhou_filename(1), mjai);
        verify_wire_parity_for_version(
            tables_dir,
            single_dir,
            rep_guard.res,
            table_set.view,
            mahcu::kWireVersionV72,
            mahcu::kMaxEventsV72
        );
        verify_wire_parity_for_version(
            tables_dir,
            single_dir,
            rep_guard.res,
            table_set.view,
            mahcu::kWireVersionV73,
            mahcu::kMaxEventsV73
        );
        std::printf(
            "[TEST 1] Bit-exact wire parity (v7.2 & v7.3, %zu decs/game, 0 mismatches): PASS\n",
            decs_per_game
        );
    }

    // 2. Multi-epoch train + explicit val split + critic_subsample_kyoku + async 3-slot throughput
    {
        TempDirGuard tmp("fleet");
        const auto train_dir = tmp.dir / "train";
        const auto val_dir = tmp.dir / "val";
        constexpr int kTrainGames = 64;
        constexpr int kValGames = 12;
        for (int g = 0; g < kTrainGames; ++g) {
            write_file_text(train_dir / tenhou_filename(1000 + g), mjai);
        }
        for (int g = 0; g < kValGames; ++g) {
            write_file_text(val_dir / tenhou_filename(2000 + g), mjai);
        }

        // Train 2 epochs with reservoir shuffle & kyoku critic subsampling
        BcTpuPrefetcherConfig tcfg{};
        tcfg.tables_dir = tables_dir;
        tcfg.train_dirs = {train_dir.string()};
        tcfg.val_dirs = {val_dir.string()};
        tcfg.batch_size = 256;
        tcfg.wire_version = mahcu::kWireVersionV73;
        tcfg.max_events = mahcu::kMaxEventsV73;
        tcfg.max_cands = 32;
        tcfg.reservoir_decisions = 2048U;
        tcfg.chunk_decisions = 512U;
        tcfg.rust_workers = 4;
        tcfg.encode_workers = 8;
        tcfg.seed = 742026ULL;
        tcfg.tenhou_00a9_only = true;
        tcfg.privq_factorization_a = true;
        tcfg.critic_subsample_kyoku = true;
        tcfg.is_val = false;
        tcfg.epochs = 2;

        const auto t0 = std::chrono::steady_clock::now();
        BcTpuPrefetcher train_pf(tcfg);
        const auto tsum = train_pf.manifest_summary();
        if (tsum.train_games != static_cast<std::size_t>(kTrainGames) ||
            tsum.val_games != static_cast<std::size_t>(kValGames)) {
            throw std::runtime_error("Train/val split count mismatch in manifest_summary");
        }

        std::size_t train_seen = 0U;
        std::uint64_t train_mm = 0ULL;
        double critic_kept = 0.0;
        int batches = 0;
        while (true) {
            const int sid = train_pf.pop_batch_slot();
            if (sid < 0) {
                break;
            }
            const auto& sl = train_pf.slot_buffers(sid);
            train_seen += static_cast<std::size_t>(sl.valid_count);
            train_mm += sl.mismatches;
            for (int i = 0; i < sl.valid_count; ++i) {
                critic_kept += static_cast<double>(sl.critic_mask_f32.ptr[i]);
            }
            check_padded_tail(sl, sl.valid_count, tcfg.batch_size, tcfg.max_events, 32, true);
            train_pf.release_slot(sid);
            ++batches;
        }
        train_pf.close();
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const std::size_t exp_train = static_cast<std::size_t>(kTrainGames) * decs_per_game * 2U;
        if (train_seen != exp_train || train_mm != 0ULL) {
            throw std::runtime_error(
                "Train count/mismatch failure: seen=" + std::to_string(train_seen) +
                " exp=" + std::to_string(exp_train) + " mm=" + std::to_string(train_mm)
            );
        }
        const double exp_critic = static_cast<double>(kTrainGames * 2);
        if (std::fabs(critic_kept - exp_critic) > 1.0e-3) {
            throw std::runtime_error(
                "critic_subsample_kyoku kept mismatch: got=" + std::to_string(critic_kept) +
                " exp=" + std::to_string(exp_critic)
            );
        }
        std::printf(
            "[TEST 2] 2-epoch async 3-slot train (%zu decs, %d batches, %.0f dec/s, 0 mm, "
            "critic_kept=%.0f/%.0f): PASS\n",
            train_seen,
            batches,
            static_cast<double>(train_seen) / std::max(elapsed_s, 1.0e-6),
            critic_kept,
            exp_critic
        );

        // Validation split check (is_val=true -> 1 pass, critic_mask=1, actor_weight=1 on non-forced)
        BcTpuPrefetcherConfig vcfg = tcfg;
        vcfg.is_val = true;
        vcfg.epochs = 1;
        BcTpuPrefetcher val_pf(vcfg);
        std::size_t val_seen = 0U;
        std::uint64_t val_mm = 0ULL;
        while (true) {
            const int sid = val_pf.pop_batch_slot();
            if (sid < 0) {
                break;
            }
            const auto& sl = val_pf.slot_buffers(sid);
            val_seen += static_cast<std::size_t>(sl.valid_count);
            val_mm += sl.mismatches;
            for (int i = 0; i < sl.valid_count; ++i) {
                if (sl.critic_mask_f32.ptr[i] != 1.0F) {
                    throw std::runtime_error("Val decision must have critic_mask_f32 == 1.0");
                }
                const float exp_aw = (sl.forced_u8.ptr[i] != 0U) ? 0.0F : 1.0F;
                if (sl.actor_weight_f32.ptr[i] != exp_aw) {
                    throw std::runtime_error("Val actor_weight_f32 mismatch");
                }
            }
            val_pf.release_slot(sid);
        }
        val_pf.close();
        const std::size_t exp_val = static_cast<std::size_t>(kValGames) * decs_per_game;
        if (val_seen != exp_val || val_mm != 0ULL) {
            throw std::runtime_error("Val split count or mismatch failure");
        }
        std::printf("[TEST 3] Validation split (%zu decs, 0 mm): PASS\n", val_seen);

        // Early cancel & idempotent close safety while producer has slots queued/in-flight
        BcTpuPrefetcherConfig ccfg = tcfg;
        ccfg.epochs = 4;
        ccfg.batch_size = 64;
        BcTpuPrefetcher cancel_pf(ccfg);
        const int first_slot = cancel_pf.pop_batch_slot();
        if (first_slot < 0) {
            throw std::runtime_error("Expected first batch before early close()");
        }
        cancel_pf.close();
        cancel_pf.close();
        if (cancel_pf.pop_batch_slot() != -1) {
            throw std::runtime_error("pop_batch_slot() after close() must return -1");
        }
        std::printf("[TEST 4] Early cancel & idempotent close(): PASS\n");
    }

    // 5. drop_forced=true + dense compacted PrivQ ring buffer (wire_version=6 & 7) + early cancel
    {
        const std::string forced_mjai(kTwoKyokuMjaiWithForced);
        ReplayGuard forced_rep{};
        if (h3_bc_replay_v72_bytes(
                reinterpret_cast<const std::uint8_t*>(forced_mjai.data()),
                forced_mjai.size(),
                &forced_rep.res
            ) != 0) {
            throw std::runtime_error(
                std::string("h3_bc_replay_v72_bytes(forced) failed: ") + h3_bc_last_error()
            );
        }
        std::size_t forced_per_game = 0U;
        for (std::size_t i = 0U; i < forced_rep.res.decisions_len; ++i) {
            if (forced_rep.res.decisions[i].forced != 0U) {
                ++forced_per_game;
            }
        }
        if (forced_per_game == 0U || forced_rep.res.decisions_len <= forced_per_game) {
            throw std::runtime_error(
                "Synthetic forced test game must have forced & non-forced rows"
            );
        }
        const auto ref_rows = build_nonforced_ref_rows(forced_rep.res, table_set.view);

        TempDirGuard tmp("compact_privq");
        const auto train_dir = tmp.dir / "train";
        const auto val_dir = tmp.dir / "val";
        // 45 games * 2 kyokus * 2 epochs = 180 critic_keep rows = 11 * 16 + 4 (exercises tail pad).
        constexpr int kCompactGames = 45;
        constexpr int kCompactValGames = 6;
        for (int g = 0; g < kCompactGames; ++g) {
            write_file_text(train_dir / tenhou_filename(3000 + g), forced_mjai);
        }
        for (int g = 0; g < kCompactValGames; ++g) {
            write_file_text(val_dir / tenhou_filename(4000 + g), forced_mjai);
        }

        // Constructor validation checks
        {
            BcTpuPrefetcherConfig bad_neg{};
            bad_neg.tables_dir = tables_dir;
            bad_neg.train_dirs = {train_dir.string()};
            bad_neg.privq_batch_size = -1;
            bool threw_neg = false;
            try {
                (void)BcTpuPrefetcher(bad_neg);
            } catch (const std::invalid_argument&) {
                threw_neg = true;
            }
            if (!threw_neg) {
                throw std::runtime_error("Expected invalid_argument for privq_batch_size < 0");
            }

            BcTpuPrefetcherConfig bad_sub{};
            bad_sub.tables_dir = tables_dir;
            bad_sub.train_dirs = {train_dir.string()};
            bad_sub.critic_subsample_kyoku = false;
            bad_sub.privq_batch_size = 16;
            bool threw_sub = false;
            try {
                (void)BcTpuPrefetcher(bad_sub);
            } catch (const std::invalid_argument&) {
                threw_sub = true;
            }
            if (!threw_sub) {
                throw std::runtime_error(
                    "Expected invalid_argument for privq_batch_size > 0 without subsample"
                );
            }

            // is_val=true must override drop_forced=false and privq_batch_size=0 (inline scoring)
            BcTpuPrefetcherConfig val_ov{};
            val_ov.tables_dir = tables_dir;
            val_ov.train_dirs = {train_dir.string()};
            val_ov.val_dirs = {val_dir.string()};
            val_ov.batch_size = 128;
            val_ov.wire_version = mahcu::kWireVersionV73;
            val_ov.max_events = mahcu::kMaxEventsV73;
            val_ov.critic_subsample_kyoku = false;
            val_ov.is_val = true;
            val_ov.drop_forced = true;
            val_ov.privq_batch_size = 16;
            BcTpuPrefetcher val_pf(val_ov);
            if (val_pf.drop_forced() || val_pf.privq_batch_size() != 0) {
                throw std::runtime_error("is_val=true must force drop_forced=false & privq=0");
            }
            const int vsid = val_pf.pop_batch_slot();
            if (vsid < 0) {
                throw std::runtime_error("Expected val batch under is_val override check");
            }
            const auto& vsl = val_pf.slot_buffers(vsid);
            if (vsl.priv_extra_u16.ptr == nullptr || vsl.dropped_forced != 0ULL) {
                throw std::runtime_error("is_val=true must keep inline priv_extra_u16 & 0 drops");
            }
            val_pf.release_slot(vsid);
            val_pf.close();
        }

        const std::size_t exp_raw =
            static_cast<std::size_t>(kCompactGames) * forced_rep.res.decisions_len * 2U;
        const std::size_t exp_forced =
            static_cast<std::size_t>(kCompactGames) * forced_per_game * 2U;

        verify_compact_privq_for_version(
            tables_dir,
            train_dir,
            val_dir,
            ref_rows,
            exp_raw,
            exp_forced,
            mahcu::kWireVersionV72,
            mahcu::kMaxEventsV72
        );
        verify_compact_privq_for_version(
            tables_dir,
            train_dir,
            val_dir,
            ref_rows,
            exp_raw,
            exp_forced,
            mahcu::kWireVersionV73,
            mahcu::kMaxEventsV73
        );

        // Early close() cancellation safety while compacted PrivQ ring is active
        BcTpuPrefetcherConfig cancel_cfg{};
        cancel_cfg.tables_dir = tables_dir;
        cancel_cfg.train_dirs = {train_dir.string()};
        cancel_cfg.val_dirs = {val_dir.string()};
        cancel_cfg.batch_size = 64;
        cancel_cfg.wire_version = mahcu::kWireVersionV73;
        cancel_cfg.max_events = mahcu::kMaxEventsV73;
        cancel_cfg.reservoir_decisions = 1024U;
        cancel_cfg.chunk_decisions = 256U;
        cancel_cfg.rust_workers = 4;
        cancel_cfg.encode_workers = 4;
        cancel_cfg.critic_subsample_kyoku = true;
        cancel_cfg.drop_forced = true;
        cancel_cfg.privq_batch_size = 16;
        cancel_cfg.epochs = 4;
        BcTpuPrefetcher cancel_pf(cancel_cfg);
        const int sid0 = cancel_pf.pop_batch_slot();
        if (sid0 < 0) {
            throw std::runtime_error("Expected initial Actor batch before compacted early close()");
        }
        cancel_pf.close();
        cancel_pf.close();
        if (cancel_pf.pop_batch_slot() != -1 || cancel_pf.pop_privq_batch_slot(false) != -1 ||
            cancel_pf.pop_privq_batch_slot(true) != -1) {
            throw std::runtime_error("Pop methods after close() must return -1");
        }

        std::printf(
            "[TEST 5] drop_forced=true + dense PrivQ ring (B_pq=16, v7.2 & v7.3, %zu forced "
            "dropped, 180 critic rows bit-exact, early close): PASS\n",
            exp_forced
        );
    }

    // 6. Offered-win yaku population (1-han 30-fu Oorasu 4th-place Ron & Tsumo -> NO Fake Yakuman)
    //    + belt-and-suspenders fan=0/fu=0 guard + red-5 Kakan meld_target_is_red parity.
    {
        const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
        mahcu::V72EncodeMeta meta{};
        meta.privq_factorization_a = true;
        auto bf = [](mahcu::u16 bits) noexcept -> float {
            return mahcu::v72_detail::bf16_bits_to_float(bits);
        };

        // Oorasu (South 4, round=7), dealer=3, hero=0 non-dealer in deep 4th place (10,000 pts).
        // Open Tanyao hand: open Chi 2m-3m-4m + 5m6m7m 2p3p4p 3s3s 6s7s, waiting on 8s (face 25).
        // Zero dora (indicator East=27 -> dora South=28), zero red fives -> exact 1-han 30-fu!
        H3BcV72RawDecision raw_ron{};
        raw_ron.pub.valid = 1U;
        raw_ron.pub.seat = 0U;
        raw_ron.pub.round_index = 7U;
        raw_ron.pub.dealer = 3U;
        raw_ron.pub.honba = 0U;
        raw_ron.pub.kyotaku = 0U;
        raw_ron.pub.live_wall = 20U;
        raw_ron.pub.dora_len = 1U;
        raw_ron.pub.dora[0] = 27;
        for (int i = 1; i < 5; ++i) {
            raw_ron.pub.dora[i] = -1;
        }
        raw_ron.pub.scores[0] = 10000;
        raw_ron.pub.scores[1] = 28000;
        raw_ron.pub.scores[2] = 30000;
        raw_ron.pub.scores[3] = 32000;
        for (int p = 0; p < 4; ++p) {
            raw_ron.pub.init_wind[p] = static_cast<std::uint8_t>(p);
            raw_ron.pub.seat_wind[p] = static_cast<std::uint8_t>((p + 1) & 3);
        }
        raw_ron.pub.meld_len[0] = 1U;
        raw_ron.pub.meld_kind[0][0] = 4U;  // Chi 2m-3m-4m
        raw_ron.pub.meld_faces[0][0][0] = 1U;
        raw_ron.pub.meld_faces[0][0][1] = 2U;
        raw_ron.pub.meld_faces[0][0][2] = 3U;
        raw_ron.pub.meld_called_slot[0][0] = 0;
        raw_ron.pub.meld_source_abs[0][0] = 3U;
        const int base_tiles[10] = {4, 5, 6, 10, 11, 12, 20, 20, 23, 24};
        for (int t : base_tiles) {
            raw_ron.pub.hero_hand_with_red[t] += 1U;
            raw_ron.all_hands_with_red[0][t] += 1U;
        }
        raw_ron.pub.last_draw = -1;
        raw_ron.pub.last_player = 2;
        raw_ron.pub.target_tile = 25;  // 8s discarded by seat 2
        raw_ron.pub.legal_mask[mahcu::kActionRon] = 1U;
        raw_ron.pub.legal_mask[mahcu::kActionPass] = 1U;

        mahcu::State st_ron{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_ron, st_ron, &table_set.view, rules);
        if (st_ron.players.has_yaku[0][mahcu::kWinCurrentTile] != 1 ||
            st_ron.players.fan[0][mahcu::kWinCurrentTile] != 1 ||
            st_ron.players.fu[0][mahcu::kWinCurrentTile] != 30) {
            throw std::runtime_error(
                "Offered Ron yaku mismatch: has_yaku=" +
                std::to_string(st_ron.players.has_yaku[0][mahcu::kWinCurrentTile]) +
                " fan=" + std::to_string(st_ron.players.fan[0][mahcu::kWinCurrentTile]) +
                " fu=" + std::to_string(st_ron.players.fu[0][mahcu::kWinCurrentTile])
            );
        }
        std::vector<mahcu::u16> tok_ron(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(table_set.view, st_ron, rules, meta, false, tok_ron.data());
        const float ron_han = bf(tok_ron[34U * mahcu::kTokenWidthV72 + 112U]);
        const float ron_pts = bf(tok_ron[34U * mahcu::kTokenWidthV72 + 113U]);
        const float ron_ends = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 112U]);
        const float ron_esc = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 113U]);
        const float ron_still4 = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 116U]);
        if (std::fabs(ron_han - 0.125F) > 1.0e-3F || std::fabs(ron_pts - 0.0625F) > 1.0e-3F ||
            ron_pts >= 0.2F || ron_ends != 1.0F || ron_esc != 0.0F || ron_still4 != 1.0F) {
            throw std::runtime_error(
                "Offered Ron wire mismatch: han=" + std::to_string(ron_han) +
                " pts=" + std::to_string(ron_pts) + " ends=" + std::to_string(ron_ends) +
                " esc=" + std::to_string(ron_esc) + " still4=" + std::to_string(ron_still4)
            );
        }

        // Offered Tsumo on 8s (300/500 = 1,100 pts -> pts_norm=0.06875, is_cert_bottom=1.0).
        H3BcV72RawDecision raw_tsumo = raw_ron;
        std::memset(raw_tsumo.pub.legal_mask, 0, sizeof(raw_tsumo.pub.legal_mask));
        raw_tsumo.pub.hero_hand_with_red[25] += 1U;
        raw_tsumo.all_hands_with_red[0][25] += 1U;
        raw_tsumo.pub.last_draw = 25;
        raw_tsumo.pub.last_player = 3;
        raw_tsumo.pub.target_tile = -1;
        raw_tsumo.pub.legal_mask[mahcu::kActionTsumo] = 1U;
        raw_tsumo.pub.legal_mask[mahcu::kActionTsumogiri] = 1U;

        mahcu::State st_tsumo{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_tsumo, st_tsumo, &table_set.view, rules);
        if (st_tsumo.players.has_yaku[0][mahcu::kWinCurrentTile] != 1 ||
            st_tsumo.players.fan[0][mahcu::kWinCurrentTile] != 1 ||
            st_tsumo.players.fu[0][mahcu::kWinCurrentTile] != 30) {
            throw std::runtime_error(
                "Offered Tsumo yaku mismatch: has_yaku=" +
                std::to_string(st_tsumo.players.has_yaku[0][mahcu::kWinCurrentTile]) +
                " fan=" + std::to_string(st_tsumo.players.fan[0][mahcu::kWinCurrentTile]) +
                " fu=" + std::to_string(st_tsumo.players.fu[0][mahcu::kWinCurrentTile])
            );
        }
        std::vector<mahcu::u16> tok_tsumo(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(
            table_set.view,
            st_tsumo,
            rules,
            meta,
            false,
            tok_tsumo.data()
        );
        const float ts_han = bf(tok_tsumo[34U * mahcu::kTokenWidthV72 + 112U]);
        const float ts_pts = bf(tok_tsumo[34U * mahcu::kTokenWidthV72 + 113U]);
        const float ts_cb = bf(tok_tsumo[38U * mahcu::kTokenWidthV72 + 114U]);
        const float ts_still4 = bf(tok_tsumo[38U * mahcu::kTokenWidthV72 + 116U]);
        if (std::fabs(ts_han - 0.125F) > 1.0e-3F || std::fabs(ts_pts - 0.06875F) > 2.0e-3F ||
            ts_pts >= 0.2F || ts_cb != 1.0F || ts_still4 != 1.0F) {
            throw std::runtime_error(
                "Offered Tsumo wire mismatch: han=" + std::to_string(ts_han) +
                " pts=" + std::to_string(ts_pts) + " cert_bottom=" + std::to_string(ts_cb) +
                " still4=" + std::to_string(ts_still4)
            );
        }

        // Belt-and-suspenders guard: unpopulated (tables=nullptr -> fan=0, fu=0) must output 0,
        // never Fake Yakuman (2.0+).
        mahcu::State st_unpop{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_ron, st_unpop);
        std::vector<mahcu::u16> tok_unpop(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(
            table_set.view,
            st_unpop,
            rules,
            meta,
            false,
            tok_unpop.data()
        );
        if (bf(tok_unpop[34U * mahcu::kTokenWidthV72 + 113U]) != 0.0F) {
            throw std::runtime_error("Unpopulated fan=0/fu=0 leaked non-zero offered-win pts_norm");
        }

        // Red-5 Kakan meld_target_is_red parity vs live mahcu::added_kan.
        H3BcV72RawDecision raw_kakan = raw_ron;
        raw_kakan.pub.meld_kind[0][0] = 8U;  // Kakan of 5m containing red 5m
        raw_kakan.pub.meld_faces[0][0][0] = 4U;
        raw_kakan.pub.meld_faces[0][0][1] = 4U;
        raw_kakan.pub.meld_faces[0][0][2] = 4U;
        raw_kakan.pub.meld_faces[0][0][3] = 4U;
        raw_kakan.pub.meld_red[0][0][0] = 1U;
        raw_kakan.pub.meld_source_abs[0][0] = 2U;
        mahcu::State st_kakan{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_kakan, st_kakan, &table_set.view, rules);
        const mahcu::u16 kmw = st_kakan.players.melds[0][0];
        if (mahcu::meld_target_is_red(kmw) || !mahcu::meld_contains_red(kmw) ||
            mahcu::meld_target_tile(kmw) != 4) {
            throw std::runtime_error("Red-5 Kakan meld_target_is_red parity mismatch");
        }

        std::printf(
            "[TEST 6] Oorasu 1-30 Ron (pts_norm=%.4f, still4=%.0f) & Tsumo (pts_norm=%.4f, "
            "cert_bottom=%.0f, still4=%.0f) + unpop guard + red-5 Kakan parity: PASS\n",
            ron_pts,
            ron_still4,
            ts_pts,
            ts_cb,
            ts_still4
        );
    }

    std::printf("ALL BcTpuPrefetcher host tests PASSED.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unhandled exception: %s\n", e.what());
    return 1;
}

#else

int main() {
    std::printf("SKIP: HYDRA3_HAS_BC_RUST not enabled.\n");
    return 0;
}

#endif
