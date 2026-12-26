#pragma once
// CPU-maxxed, GIL-free, 3-slot double-buffered Human-BC prefetcher for Hydra3 TPU v6e-1.
// Bridges Rust `libhydra3_bc.a` (`H3BcV72RawDecision`) through `v72_bc_raw_to_mahcu_state`
// into the exact `-O3 -march=native` pure-CPU wire encoders in `mahcu_tpu_wire.hpp`,
// guaranteeing 100.0% bit-exact train-vs-RL-vs-Eval wire parity and zero-copy 4 KiB-aligned
// NumPy slabs for async `jax.device_put`.

#ifdef HYDRA3_HAS_BC_RUST

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hydra3/hydra3_bc.h"
#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_pool.hpp"
#include "v72_bc_state_bridge.hpp"

namespace hydra3::tpu_host {

struct BcTpuPrefetcherConfig {
    std::string tables_dir;
    std::vector<std::string> train_dirs;
    std::vector<std::string> val_dirs;
    std::string manifest_cache;
    int batch_size = 8192;
    int wire_version = mahcu::kWireVersionV72;
    int max_events = mahcu::kMaxEventsV72;
    int max_cands = 32;
    std::size_t reservoir_decisions = 2097152U;
    std::size_t chunk_decisions = 65536U;
    int rust_workers = 14;
    int encode_workers = 16;
    std::uint64_t seed = 742026ULL;
    bool tenhou_00a9_only = true;
    bool privq_factorization_a = true;
    bool critic_subsample_kyoku = true;
    bool is_val = false;
    int epochs = 1;
    bool drop_forced = false;
    int privq_batch_size = 0;
    // 0=Off, 1=MpOnly (2x), 2=RyuuiisouGuardedS3 (6x).
    int augment_mode = 0;
};

struct BcTpuManifestSummary {
    std::size_t train_games = 0U;
    std::size_t val_games = 0U;
};

struct BcTpuSlotBuffers {
    AlignedSlab<std::uint16_t> tok_pub_u16;
    AlignedSlab<std::uint16_t> priv_extra_u16;
    AlignedSlab<std::uint16_t> tok_ext_u16;
    AlignedSlab<std::uint16_t> cand_feat_u16;
    AlignedSlab<std::uint32_t> events_u32;
    AlignedSlab<std::int32_t> event_lens_i32;
    AlignedSlab<std::int8_t> cand_desc_i8;
    AlignedSlab<std::uint8_t> cand_mask_u8;
    AlignedSlab<std::int32_t> chosen_idx_i32;
    AlignedSlab<float> actor_weight_f32;
    AlignedSlab<std::uint8_t> forced_u8;
    AlignedSlab<std::uint8_t> final_rank4_u8;
    AlignedSlab<float> kyoku_dpts_f32;
    AlignedSlab<float> critic_mask_f32;
    AlignedSlab<std::uint8_t> b1_target_u8;
    AlignedSlab<std::uint8_t> b2_wait_u8;
    AlignedSlab<std::uint8_t> b2_danger_u8;

    int valid_count = 0;
    std::uint64_t mismatches = 0ULL;
    std::uint64_t dropped_forced = 0ULL;
    double rust_ms = 0.0;
    double encode_ms = 0.0;

    void allocate(
        int batch_size,
        int wire_version,
        int max_events,
        int max_cands,
        bool alloc_priv_extra = true
    ) {
        const auto b = static_cast<std::size_t>(batch_size);
        const auto ev = static_cast<std::size_t>(max_events);
        const auto kc = static_cast<std::size_t>(max_cands);

        tok_pub_u16.allocate(b * static_cast<std::size_t>(kTpuTokenFloatsV72));
        if (alloc_priv_extra) {
            priv_extra_u16.allocate(
                b * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
            );
        } else {
            priv_extra_u16.reset();
        }
        if (wire_has_tok_ext(wire_version)) {
            tok_ext_u16.allocate(b * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            cand_feat_u16.allocate(b * kc * static_cast<std::size_t>(kTpuCandFeatColsV73));
        } else {
            cand_feat_u16.reset();
        }
        events_u32.allocate(b * ev);
        event_lens_i32.allocate(b);
        cand_desc_i8.allocate(b * kc * 16U);
        cand_mask_u8.allocate(b * kc);
        chosen_idx_i32.allocate(b);
        actor_weight_f32.allocate(b);
        forced_u8.allocate(b);
        final_rank4_u8.allocate(b * 4U);
        kyoku_dpts_f32.allocate(b);
        critic_mask_f32.allocate(b);
        b1_target_u8.allocate(b * 4U * 37U);
        b2_wait_u8.allocate(b * 3U * 34U);
        b2_danger_u8.allocate(b * 3U * 34U);

        valid_count = 0;
        mismatches = 0ULL;
        dropped_forced = 0ULL;
        rust_ms = 0.0;
        encode_ms = 0.0;
    }
};

struct BcTpuPrivqSlotBuffers {
    AlignedSlab<std::uint16_t> tok_pub_u16;
    AlignedSlab<std::uint16_t> priv_extra_u16;
    AlignedSlab<std::uint16_t> tok_ext_u16;
    AlignedSlab<std::uint16_t> cand_feat_u16;
    AlignedSlab<std::uint32_t> events_u32;
    AlignedSlab<std::int32_t> event_lens_i32;
    AlignedSlab<std::int8_t> cand_desc_i8;
    AlignedSlab<std::uint8_t> cand_mask_u8;
    AlignedSlab<std::int32_t> chosen_idx_i32;
    AlignedSlab<std::uint8_t> final_rank4_u8;
    AlignedSlab<float> kyoku_dpts_f32;
    AlignedSlab<float> critic_mask_f32;

    int valid_count = 0;
    std::uint64_t mismatches = 0ULL;
    double encode_ms = 0.0;

    void allocate(int batch_size, int wire_version, int max_events, int max_cands) {
        const auto b = static_cast<std::size_t>(batch_size);
        const auto ev = static_cast<std::size_t>(max_events);
        const auto kc = static_cast<std::size_t>(max_cands);

        tok_pub_u16.allocate(b * static_cast<std::size_t>(kTpuTokenFloatsV72));
        priv_extra_u16.allocate(
            b * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(wire_version)) {
            tok_ext_u16.allocate(b * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            cand_feat_u16.allocate(b * kc * static_cast<std::size_t>(kTpuCandFeatColsV73));
        } else {
            cand_feat_u16.reset();
        }
        events_u32.allocate(b * ev);
        event_lens_i32.allocate(b);
        cand_desc_i8.allocate(b * kc * 16U);
        cand_mask_u8.allocate(b * kc);
        chosen_idx_i32.allocate(b);
        final_rank4_u8.allocate(b * 4U);
        kyoku_dpts_f32.allocate(b);
        critic_mask_f32.allocate(b);

        valid_count = 0;
        mismatches = 0ULL;
        encode_ms = 0.0;
    }
};

namespace bc_detail {

struct ResolvedCorpusArgs {
    std::string root_dir;
    std::string allow_dirs_csv;
    std::string val_dirs_csv;
};

inline std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (std::size_t i = 0U; i < items.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += items[i];
    }
    return out;
}

inline std::filesystem::path normalize_dir_path(const std::filesystem::path& raw) {
    namespace fs = std::filesystem;
    fs::path p = fs::weakly_canonical(raw).lexically_normal();
    while (!p.has_filename() && p.has_parent_path() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

inline std::filesystem::path common_parent_path(const std::vector<std::filesystem::path>& paths) {
    if (paths.empty()) {
        return {};
    }
    std::vector<std::filesystem::path> comps;
    for (const auto& part : paths[0]) {
        comps.push_back(part);
    }
    for (std::size_t i = 1U; i < paths.size(); ++i) {
        std::size_t k = 0U;
        for (const auto& part : paths[i]) {
            if (k >= comps.size() || comps[k] != part) {
                break;
            }
            ++k;
        }
        comps.resize(k);
    }
    std::filesystem::path out;
    for (const auto& part : comps) {
        out /= part;
    }
    return out;
}

inline ResolvedCorpusArgs resolve_corpus_dirs(
    const std::vector<std::string>& train_dirs,
    const std::vector<std::string>& val_dirs
) {
    if (train_dirs.empty()) {
        throw std::invalid_argument("BcTpuPrefetcher: train_dirs must contain at least one path");
    }
    namespace fs = std::filesystem;
    if (train_dirs.size() == 1U && val_dirs.empty()) {
        return {normalize_dir_path(fs::path(train_dirs[0])).string(), {}, {}};
    }

    std::vector<fs::path> existing_train;
    existing_train.reserve(train_dirs.size());
    for (const auto& d : train_dirs) {
        existing_train.push_back(normalize_dir_path(fs::path(d)));
    }

    bool all_val_existing_dirs = !val_dirs.empty();
    std::vector<fs::path> existing_val;
    for (const auto& v : val_dirs) {
        const fs::path vp(v);
        if (vp.is_absolute() || fs::is_directory(vp)) {
            existing_val.push_back(normalize_dir_path(vp));
        } else {
            all_val_existing_dirs = false;
            break;
        }
    }

    if (train_dirs.size() == 1U && !all_val_existing_dirs) {
        return {existing_train[0].string(), {}, join_csv(val_dirs)};
    }

    std::vector<fs::path> all_paths = existing_train;
    if (all_val_existing_dirs) {
        all_paths.insert(all_paths.end(), existing_val.begin(), existing_val.end());
    }
    fs::path root = common_parent_path(all_paths);
    if (root.empty()) {
        root = existing_train[0].parent_path();
    }

    std::vector<std::string> allow_rels;
    bool root_is_train = false;
    for (const auto& tp : existing_train) {
        if (tp == root) {
            root_is_train = true;
            break;
        }
        allow_rels.push_back(fs::relative(tp, root).generic_string());
    }

    std::vector<std::string> val_rels;
    if (all_val_existing_dirs) {
        for (const auto& vp : existing_val) {
            val_rels.push_back(fs::relative(vp, root).generic_string());
        }
    } else {
        val_rels = val_dirs;
    }

    return {
        root.string(),
        root_is_train ? std::string{} : join_csv(allow_rels),
        join_csv(val_rels)
    };
}

class ManifestGuard {
public:
    ManifestGuard() = default;

    explicit ManifestGuard(H3BcManifest* p) noexcept : ptr_(p) {}

    ~ManifestGuard() {
        reset();
    }

    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;

    ManifestGuard(ManifestGuard&& o) noexcept : ptr_(o.ptr_) {
        o.ptr_ = nullptr;
    }

    ManifestGuard& operator=(ManifestGuard&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            o.ptr_ = nullptr;
        }
        return *this;
    }

    void reset(H3BcManifest* p = nullptr) noexcept {
        if (ptr_ != nullptr) {
            h3_bc_manifest_free(ptr_);
        }
        ptr_ = p;
    }

    [[nodiscard]] H3BcManifest* get() const noexcept {
        return ptr_;
    }

private:
    H3BcManifest* ptr_ = nullptr;
};

}  // namespace bc_detail

class BcTpuPrefetcher {
public:
    static constexpr int kSlots = 3;
    static constexpr int kPrivqSlots = 4;
    static constexpr std::uint64_t kEpochSeedStep = 0x9E3779B97F4A7C15ULL;

    explicit BcTpuPrefetcher(BcTpuPrefetcherConfig cfg)
        : cfg_(std::move(cfg)),
          batch_size_(cfg_.batch_size),
          wire_version_(cfg_.wire_version),
          max_events_(cfg_.max_events),
          max_cands_(cfg_.max_cands),
          drop_forced_(cfg_.is_val ? false : cfg_.drop_forced),
          privq_batch_size_(cfg_.is_val ? 0 : cfg_.privq_batch_size),
          augment_mode_(cfg_.is_val ? 0 : cfg_.augment_mode),
          eff_chunk_dec_(std::max<std::size_t>(1U, cfg_.chunk_decisions)),
          encode_pool_(std::max(1, cfg_.encode_workers)) {
        if (batch_size_ <= 0) {
            throw std::invalid_argument("BcTpuPrefetcher: batch_size must be > 0");
        }
        if (wire_version_ != mahcu::kWireVersionV72 && wire_version_ != mahcu::kWireVersionV73 &&
            wire_version_ != kTpuWireVersionV8) {
            throw std::invalid_argument(
                "BcTpuPrefetcher: wire_version must be 6 (v7.2), 7 (v7.3), or 8 (v6_ext16)"
            );
        }
        if (max_events_ <= 0) {
            throw std::invalid_argument("BcTpuPrefetcher: max_events must be > 0");
        }
        if (max_cands_ <= 0 || max_cands_ > mahcu::kActionDescriptorCountV71) {
            throw std::invalid_argument("BcTpuPrefetcher: max_cands must be in [1, 125]");
        }
        if (!cfg_.is_val && cfg_.epochs <= 0) {
            throw std::invalid_argument("BcTpuPrefetcher: epochs must be >= 1");
        }
        if (cfg_.privq_batch_size < 0) {
            throw std::invalid_argument("privq_batch_size must be >= 0");
        }
        if (!cfg_.is_val && cfg_.privq_batch_size > 0 && !cfg_.critic_subsample_kyoku) {
            throw std::invalid_argument(
                "privq_batch_size > 0 requires critic_subsample_kyoku=true"
            );
        }
        if (cfg_.augment_mode < 0 || cfg_.augment_mode > 2) {
            throw std::invalid_argument("BcTpuPrefetcher: augment_mode must be in [0, 2]");
        }

        std::string tbl_err;
        if (!mahcu::load_tables(cfg_.tables_dir, table_set_, tbl_err)) {
            throw std::runtime_error(
                "BcTpuPrefetcher: failed to load MahCu tables from " + cfg_.tables_dir + ": " +
                tbl_err
            );
        }
        tables_ = table_set_.view;
        rules_ = mahcu::RuleConfig::tenhou_houou();
        meta_ = mahcu::V72EncodeMeta{};
        meta_.privq_factorization_a = cfg_.privq_factorization_a;

        const bc_detail::ResolvedCorpusArgs cargs =
            bc_detail::resolve_corpus_dirs(cfg_.train_dirs, cfg_.val_dirs);
        H3BcManifestSummary msum{};
        manifest_.reset(h3_bc_index_corpus_filtered(
            cargs.root_dir.c_str(),
            cfg_.seed,
            0U,
            cfg_.manifest_cache.empty() ? nullptr : cfg_.manifest_cache.c_str(),
            cargs.allow_dirs_csv.empty() ? nullptr : cargs.allow_dirs_csv.c_str(),
            cargs.val_dirs_csv.empty() ? nullptr : cargs.val_dirs_csv.c_str(),
            cfg_.tenhou_00a9_only ? 1 : 0,
            &msum
        ));
        if (manifest_.get() == nullptr) {
            throw std::runtime_error(
                std::string("BcTpuPrefetcher: h3_bc_index_corpus_filtered failed: ") +
                h3_bc_last_error()
            );
        }
        summary_.train_games = msum.train_count;
        summary_.val_games = msum.val_count;

        if (!cfg_.is_val && summary_.train_games == 0U) {
            throw std::runtime_error("BcTpuPrefetcher: corpus manifest contains 0 training games");
        }

        const bool alloc_actor_priv_extra = (privq_batch_size_ == 0);
        for (int s = 0; s < kSlots; ++s) {
            slots_[static_cast<std::size_t>(s)].allocate(
                batch_size_,
                wire_version_,
                max_events_,
                max_cands_,
                alloc_actor_priv_extra
            );
            slot_state_[static_cast<std::size_t>(s)] = SlotState::kFree;
        }
        if (privq_batch_size_ > 0) {
            for (int s = 0; s < kPrivqSlots; ++s) {
                pq_slots_[static_cast<std::size_t>(s)]
                    .allocate(privq_batch_size_, wire_version_, max_events_, max_cands_);
                pq_slot_state_[static_cast<std::size_t>(s)] = SlotState::kFree;
            }
        }

        if (cfg_.is_val && summary_.val_games == 0U) {
            actor_eof_ = true;
            prod_eof_ = true;
            return;
        }

        chunk_buf_.resize(eff_chunk_dec_);
        producer_ = std::thread([this]() {
            produce_loop();
        });
    }

    ~BcTpuPrefetcher() noexcept {
        close();
    }

    BcTpuPrefetcher(const BcTpuPrefetcher&) = delete;
    BcTpuPrefetcher& operator=(const BcTpuPrefetcher&) = delete;

    [[nodiscard]] BcTpuManifestSummary manifest_summary() const noexcept {
        return summary_;
    }

    [[nodiscard]] int batch_size() const noexcept {
        return batch_size_;
    }

    [[nodiscard]] int wire_version() const noexcept {
        return wire_version_;
    }

    [[nodiscard]] int max_events() const noexcept {
        return max_events_;
    }

    [[nodiscard]] int max_cands() const noexcept {
        return max_cands_;
    }

    [[nodiscard]] bool drop_forced() const noexcept {
        return drop_forced_;
    }

    [[nodiscard]] int privq_batch_size() const noexcept {
        return privq_batch_size_;
    }

    [[nodiscard]] int augment_mode() const noexcept {
        return augment_mode_;
    }

    [[nodiscard]] const BcTpuSlotBuffers& slot_buffers(int slot_id) const {
        if (slot_id < 0 || slot_id >= kSlots) {
            throw std::out_of_range("BcTpuPrefetcher: invalid slot_id");
        }
        return slots_[static_cast<std::size_t>(slot_id)];
    }

    [[nodiscard]] const BcTpuPrivqSlotBuffers& privq_slot_buffers(int slot_id) const {
        if (slot_id < 0 || slot_id >= kPrivqSlots) {
            throw std::out_of_range("BcTpuPrefetcher: invalid privq slot_id");
        }
        return pq_slots_[static_cast<std::size_t>(slot_id)];
    }

    // Blocks until next encoded ring slot is ready. Returns slot_id in [0, kSlots),
    // or -1 on clean EOF / closed prefetcher. Caller MUST call release_slot(slot_id).
    int pop_batch_slot() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return stop_ || ready_count_ > 0 || actor_eof_ || prod_eof_ ||
                static_cast<bool>(prod_err_);
        });
        if (stop_) {
            return -1;
        }
        if (ready_count_ > 0) {
            const int slot_id = ready_queue_[static_cast<std::size_t>(ready_head_)];
            ready_head_ = (ready_head_ + 1) % kSlots;
            --ready_count_;
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kInUse;
            return slot_id;
        }
        if (prod_err_) {
            std::exception_ptr err = prod_err_;
            prod_err_ = nullptr;
            lk.unlock();
            std::rethrow_exception(err);
        }
        return -1;
    }

    void release_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= kSlots) {
            throw std::out_of_range("BcTpuPrefetcher::release_slot: slot_id out of range");
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
                return;
            }
            if (slot_state_[static_cast<std::size_t>(slot_id)] != SlotState::kInUse) {
                throw std::logic_error("BcTpuPrefetcher::release_slot: slot is not currently held");
            }
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
        }
        cv_.notify_all();
    }

    // Pops next compacted PrivQ ring slot (FIFO). When wait=false, returns -1 immediately if no
    // slot is ready (rethrowing prod_err_ if present). When wait=true, blocks until a slot is
    // ready, EOF, close, or producer error. Caller MUST call release_privq_slot(slot_id).
    int pop_privq_batch_slot(bool wait = false) {
        if (privq_batch_size_ <= 0) {
            return -1;
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (wait) {
            cv_.wait(lk, [this]() {
                return stop_ || pq_ready_count_ > 0 || prod_eof_ || static_cast<bool>(prod_err_);
            });
        }
        if (stop_) {
            return -1;
        }
        if (pq_ready_count_ > 0) {
            const int slot_id = pq_ready_queue_[static_cast<std::size_t>(pq_ready_head_)];
            pq_ready_head_ = (pq_ready_head_ + 1) % kPrivqSlots;
            --pq_ready_count_;
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kInUse;
            return slot_id;
        }
        if (prod_err_) {
            std::exception_ptr err = prod_err_;
            prod_err_ = nullptr;
            lk.unlock();
            std::rethrow_exception(err);
        }
        return -1;
    }

    void release_privq_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= kPrivqSlots) {
            throw std::out_of_range("BcTpuPrefetcher::release_privq_slot: slot_id out of range");
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
                return;
            }
            if (pq_slot_state_[static_cast<std::size_t>(slot_id)] != SlotState::kInUse) {
                throw std::logic_error(
                    "BcTpuPrefetcher::release_privq_slot: slot is not currently held"
                );
            }
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
        }
        cv_.notify_all();
    }

    void close() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        {
            std::lock_guard<std::mutex> slk(stream_mu_);
            if (active_stream_ != nullptr) {
                h3_bc_v72_stream_cancel(active_stream_);
            }
        }
        cv_.notify_all();
        if (producer_.joinable()) {
            producer_.join();
        }
        close_epoch_stream();
        manifest_.reset();
    }

private:
    enum class SlotState : std::uint8_t {
        kFree = 0U,
        kFilling = 1U,
        kReady = 2U,
        kInUse = 3U,
    };

    [[nodiscard]] bool is_stopped() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stop_;
    }

    [[nodiscard]] bool has_free_actor_slot_locked() const noexcept {
        for (int s = 0; s < kSlots; ++s) {
            if (slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
                return true;
            }
        }
        return false;
    }

    int try_acquire_free_actor_slot_locked() noexcept {
        for (int off = 0; off < kSlots; ++off) {
            const int s = (next_write_hint_ + off) % kSlots;
            if (slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
                slot_state_[static_cast<std::size_t>(s)] = SlotState::kFilling;
                next_write_hint_ = (s + 1) % kSlots;
                return s;
            }
        }
        return -1;
    }

    [[nodiscard]] bool has_free_privq_slot_locked() const noexcept {
        for (int s = 0; s < kPrivqSlots; ++s) {
            if (pq_slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
                return true;
            }
        }
        return false;
    }

    int try_acquire_free_privq_slot_locked() noexcept {
        for (int off = 0; off < kPrivqSlots; ++off) {
            const int s = (pq_next_write_hint_ + off) % kPrivqSlots;
            if (pq_slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
                pq_slot_state_[static_cast<std::size_t>(s)] = SlotState::kFilling;
                pq_next_write_hint_ = (s + 1) % kPrivqSlots;
                return s;
            }
        }
        return -1;
    }

    int acquire_free_privq_slot() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return stop_ || has_free_privq_slot_locked();
        });
        if (stop_) {
            return -1;
        }
        return try_acquire_free_privq_slot_locked();
    }

    int try_acquire_free_privq_slot() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            return -1;
        }
        return try_acquire_free_privq_slot_locked();
    }

    void return_unused_slot(int slot_id) noexcept {
        if (slot_id < 0 || slot_id >= kSlots) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
        }
        cv_.notify_all();
    }

    void return_unused_privq_slot(int slot_id) noexcept {
        if (slot_id < 0 || slot_id >= kPrivqSlots) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
        }
        cv_.notify_all();
    }

    void publish_ready_slot(int slot_id) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
                return;
            }
            const int tail = (ready_head_ + ready_count_) % kSlots;
            ready_queue_[static_cast<std::size_t>(tail)] = slot_id;
            ++ready_count_;
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kReady;
        }
        cv_.notify_all();
    }

    void publish_ready_privq_slot(int slot_id) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
                return;
            }
            const int tail = (pq_ready_head_ + pq_ready_count_) % kPrivqSlots;
            pq_ready_queue_[static_cast<std::size_t>(tail)] = slot_id;
            ++pq_ready_count_;
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kReady;
        }
        cv_.notify_all();
    }

    bool open_epoch_stream(int epoch) {
        H3BcV72StreamOpts opts{};
        opts.use_val = cfg_.is_val ? 1 : 0;
        opts.chunk_decisions = eff_chunk_dec_;
        opts.num_workers =
            (cfg_.rust_workers > 0) ? static_cast<std::size_t>(cfg_.rust_workers) : 0U;
        opts.start_game = 0U;
        opts.start_decision = 0U;
        opts.player_weights_path_or_null = nullptr;
        if (cfg_.is_val) {
            opts.has_shuffle_seed = 0;
            opts.shuffle_seed = 0ULL;
            opts.reservoir_decisions = 0U;
            opts.actor_weight_min = 1.0F;
            opts.actor_weight_max = 1.0F;
            opts.critic_subsample_kyoku = 0;
            opts.augment_mode = 0;
        } else {
            opts.has_shuffle_seed = 1;
            opts.shuffle_seed = cfg_.seed + static_cast<std::uint64_t>(epoch) * kEpochSeedStep;
            const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            const std::size_t res_cap = (summary_.train_games <= (max_sz / 512U))
                ? (summary_.train_games * 512U)
                : cfg_.reservoir_decisions;
            opts.reservoir_decisions = std::min<std::size_t>(cfg_.reservoir_decisions, res_cap);
            opts.actor_weight_min = 0.25F;
            opts.actor_weight_max = 4.0F;
            opts.critic_subsample_kyoku = cfg_.critic_subsample_kyoku ? 1 : 0;
            opts.augment_mode = static_cast<std::int32_t>(cfg_.augment_mode);
        }

        H3BcV72Stream* s = h3_bc_v72_stream_open(manifest_.get(), &opts);
        if (s == nullptr) {
            throw std::runtime_error(
                std::string("BcTpuPrefetcher: h3_bc_v72_stream_open failed: ") + h3_bc_last_error()
            );
        }
        bool stopped_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::lock_guard<std::mutex> slk(stream_mu_);
            if (stop_) {
                stopped_now = true;
            } else {
                active_stream_ = s;
            }
        }
        if (stopped_now) {
            h3_bc_v72_stream_cancel(s);
            h3_bc_v72_stream_close(s);
            return false;
        }
        prod_stream_ = s;
        return true;
    }

    void close_epoch_stream() noexcept {
        H3BcV72Stream* to_close = nullptr;
        {
            std::lock_guard<std::mutex> slk(stream_mu_);
            to_close = active_stream_;
            active_stream_ = nullptr;
        }
        prod_stream_ = nullptr;
        if (to_close != nullptr) {
            h3_bc_v72_stream_close(to_close);
        }
    }

    int encode_events_row(
        const mahcu::State& st,
        std::uint32_t* ev_dst,
        std::int32_t& ev_len_out
    ) const noexcept {
        int raw_ev_len = 0;
        if (wire_version_ == mahcu::kWireVersionV73) {
            mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73];
            raw_ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
            const int start = (raw_ev_len > max_events_) ? (raw_ev_len - max_events_) : 0;
            const int keep = raw_ev_len - start;
            for (int i = 0; i < keep; ++i) {
                std::uint32_t bits = 0U;
                std::memcpy(&bits, &ev_tmp[start + i], sizeof(std::uint32_t));
                ev_dst[i] = bits;
            }
            if (keep < max_events_) {
                std::memset(
                    ev_dst + keep,
                    0,
                    static_cast<std::size_t>(max_events_ - keep) * sizeof(std::uint32_t)
                );
            }
            ev_len_out = static_cast<std::int32_t>(keep);
        } else {
            mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
            raw_ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
            const int start = (raw_ev_len > max_events_) ? (raw_ev_len - max_events_) : 0;
            const int keep = raw_ev_len - start;
            for (int i = 0; i < keep; ++i) {
                std::uint32_t bits = 0U;
                std::memcpy(&bits, &ev_tmp[start + i], sizeof(std::uint32_t));
                ev_dst[i] = bits;
            }
            if (keep < max_events_) {
                std::memset(
                    ev_dst + keep,
                    0,
                    static_cast<std::size_t>(max_events_ - keep) * sizeof(std::uint32_t)
                );
            }
            ev_len_out = static_cast<std::int32_t>(keep);
        }
        return raw_ev_len;
    }

    int encode_cands_and_v73_row(
        const mahcu::State& st,
        const mahcu::ShantenOutV71& sh,
        int raw_ev_len,
        const V72SharedForV73* v73_shared_ptr,
        mahcu::i8* d_tmp,
        std::int8_t* desc_dst,
        std::uint8_t* mask_dst,
        mahcu::u16* ext_dst,
        mahcu::u16* cf_dst
    ) const noexcept {
        const int lc =
            mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, d_tmp);
        const int lc_copy = std::min(std::max(lc, 0), max_cands_);
        const auto kcu = static_cast<std::size_t>(max_cands_);
        if (lc_copy > 0) {
            std::memcpy(desc_dst, d_tmp, static_cast<std::size_t>(lc_copy) * 16U);
        }
        if (lc_copy < max_cands_) {
            std::memset(
                desc_dst + static_cast<std::size_t>(lc_copy) * 16U,
                0,
                static_cast<std::size_t>(max_cands_ - lc_copy) * 16U
            );
        }

        if (lc_copy > 0) {
            std::memset(mask_dst, 1, static_cast<std::size_t>(lc_copy));
            if (lc_copy < max_cands_) {
                std::memset(mask_dst + lc_copy, 0, static_cast<std::size_t>(max_cands_ - lc_copy));
            }
        } else {
            std::memset(mask_dst, 0, kcu);
            mask_dst[0] = 1U;
        }

        if (wire_version_ == mahcu::kWireVersionV73) {
            if (max_cands_ == 32) {
                encode_v73_ext_and_cand_feat(
                    tables_,
                    st,
                    rules_,
                    meta_,
                    sh,
                    desc_dst,
                    lc_copy,
                    raw_ev_len,
                    false,
                    ext_dst,
                    cf_dst,
                    v73_shared_ptr
                );
            } else {
                mahcu::u16 cf_tmp[32 * kTpuCandFeatColsV73];
                const int lc_v73 = std::min(lc_copy, 32);
                encode_v73_ext_and_cand_feat(
                    tables_,
                    st,
                    rules_,
                    meta_,
                    sh,
                    desc_dst,
                    lc_v73,
                    raw_ev_len,
                    false,
                    ext_dst,
                    cf_tmp,
                    v73_shared_ptr
                );
                if (lc_v73 > 0) {
                    std::memcpy(
                        cf_dst,
                        cf_tmp,
                        static_cast<std::size_t>(lc_v73) *
                            static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(mahcu::u16)
                    );
                }
                if (lc_v73 < max_cands_) {
                    std::memset(
                        cf_dst +
                            static_cast<std::size_t>(lc_v73) *
                                static_cast<std::size_t>(kTpuCandFeatColsV73),
                        0,
                        static_cast<std::size_t>(max_cands_ - lc_v73) *
                            static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(mahcu::u16)
                    );
                }
            }
        }
        return lc_copy;
    }

    static bool encode_chosen_and_rank4_row(
        const H3BcV72RawDecision& raw,
        const std::int8_t* desc_dst,
        int lc_copy,
        std::int32_t& chosen_idx_out,
        std::uint8_t* rk_dst
    ) noexcept {
        const int want_aid = static_cast<int>(raw.chosen_action_id);
        int found = -1;
        if (want_aid < mahcu::kActionDescriptorCountV71) {
            for (int k = 0; k < lc_copy; ++k) {
                if (static_cast<int>(static_cast<std::uint8_t>(desc_dst[k * 16])) == want_aid) {
                    found = k;
                    break;
                }
            }
        }
        const bool mismatched = (found < 0);
        chosen_idx_out = mismatched ? 0 : static_cast<std::int32_t>(found);

        const int hero = static_cast<int>(raw.pub.seat) & 3;
        for (int rel = 0; rel < 4; ++rel) {
            const int abs_s = (hero + rel) & 3;
            const std::uint8_t rk = raw.term_ranks4[abs_s];
            rk_dst[rel] = (rk < 4U) ? rk : static_cast<std::uint8_t>(rel);
        }
        return mismatched;
    }

    std::uint64_t encode_single_row(
        const H3BcV72RawDecision& raw,
        BcTpuSlotBuffers& sl,
        int row,
        mahcu::State& st,
        mahcu::i8* d_tmp
    ) const noexcept {
        const auto ru = static_cast<std::size_t>(row);
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables_, rules_);

        mahcu::ShantenOutV71 sh{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr =
            (wire_version_ == mahcu::kWireVersionV73) ? &v73_shared : nullptr;
        mahcu::u16* ext_dst = wire_has_tok_ext(wire_version_)
            ? (sl.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73))
            : nullptr;
        mahcu::u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8) ? ext_dst : nullptr;

        mahcu::u16* pub_dst =
            sl.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(
            tables_,
            st,
            rules_,
            meta_,
            false,
            pub_dst,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );

        // Always compute B1 [4, 37] and B2 wait/danger [3, 34] belief targets for Actor slots.
        // In compacted PrivQ mode (priv_extra_u16.ptr == nullptr), write priv_extra into an
        // L1-resident 1.2 KiB stack scratch buffer so Actor slots keep 100% bit-exact B1/B2
        // targets while still eliminating the 10.2 MB/step priv_extra_u16 slab and H2D transfer.
        mahcu::u16 priv_scratch[kTpuTokenCountV72 * kTpuPrivExtraColsV72];
        mahcu::u16* priv_dst = (sl.priv_extra_u16.ptr != nullptr)
            ? (sl.priv_extra_u16.ptr +
               ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72))
            : priv_scratch;
        mahcu::u64 b2_wait3[3] = {};
        mahcu::u64 b2_danger3[3] = {};
        encode_priv_extra_v72(
            tables_,
            st,
            priv_dst,
            sl.b1_target_u8.ptr + ru * 4U * 37U,
            b2_wait3,
            b2_danger3,
            &rules_,
            meta_.privq_factorization_a
        );

        std::uint8_t* bw_dst = sl.b2_wait_u8.ptr + ru * 3U * 34U;
        std::uint8_t* bd_dst = sl.b2_danger_u8.ptr + ru * 3U * 34U;
        for (int o = 0; o < 3; ++o) {
            const mahcu::u64 wm = b2_wait3[o];
            const mahcu::u64 dm = b2_danger3[o];
            std::uint8_t* wrow = bw_dst + static_cast<std::size_t>(o) * 34U;
            std::uint8_t* drow = bd_dst + static_cast<std::size_t>(o) * 34U;
            if (wm == 0ULL) {
                std::memset(wrow, 0, 34U);
            } else {
                for (int f = 0; f < 34; ++f) {
                    wrow[f] = static_cast<std::uint8_t>((wm >> static_cast<unsigned>(f)) & 1ULL);
                }
            }
            if (dm == 0ULL) {
                std::memset(drow, 0, 34U);
            } else {
                for (int f = 0; f < 34; ++f) {
                    drow[f] = static_cast<std::uint8_t>((dm >> static_cast<unsigned>(f)) & 1ULL);
                }
            }
        }

        const auto evu = static_cast<std::size_t>(max_events_);
        const int raw_ev_len =
            encode_events_row(st, sl.events_u32.ptr + ru * evu, sl.event_lens_i32.ptr[ru]);

        const auto kcu = static_cast<std::size_t>(max_cands_);
        std::int8_t* desc_dst = sl.cand_desc_i8.ptr + ru * kcu * 16U;
        std::uint8_t* mask_dst = sl.cand_mask_u8.ptr + ru * kcu;
        mahcu::u16* cf_dst = wire_has_cand_feat(wire_version_)
            ? (sl.cand_feat_u16.ptr + ru * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73))
            : nullptr;

        const int lc_copy = encode_cands_and_v73_row(
            st,
            sh,
            raw_ev_len,
            v73_shared_ptr,
            d_tmp,
            desc_dst,
            mask_dst,
            ext_dst,
            cf_dst
        );

        const bool mismatched = encode_chosen_and_rank4_row(
            raw,
            desc_dst,
            lc_copy,
            sl.chosen_idx_i32.ptr[ru],
            sl.final_rank4_u8.ptr + ru * 4U
        );

        const bool is_forced = (raw.forced != 0U) || (lc_copy <= 1);
        sl.forced_u8.ptr[ru] = is_forced ? 1U : 0U;

        float aw = 0.0F;
        if (!mismatched && !is_forced) {
            if (cfg_.is_val) {
                aw = 1.0F;
            } else if (std::isfinite(raw.actor_weight) && raw.actor_weight > 0.0F) {
                aw = std::clamp(raw.actor_weight, 0.0F, 16.0F);
            }
        }
        sl.actor_weight_f32.ptr[ru] = aw;

        sl.kyoku_dpts_f32.ptr[ru] = static_cast<float>(raw.kyoku_delta_pts);
        const bool keep_critic = (!mismatched) && (lc_copy > 0) && (raw.critic_keep != 0U);
        sl.critic_mask_f32.ptr[ru] = keep_critic ? 1.0F : 0.0F;

        return mismatched ? 1ULL : 0ULL;
    }

    std::uint64_t encode_single_privq_row(
        const H3BcV72RawDecision& raw,
        BcTpuPrivqSlotBuffers& sl,
        int row,
        mahcu::State& st,
        mahcu::i8* d_tmp
    ) const noexcept {
        const auto ru = static_cast<std::size_t>(row);
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables_, rules_);

        mahcu::ShantenOutV71 sh{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr =
            (wire_version_ == mahcu::kWireVersionV73) ? &v73_shared : nullptr;
        mahcu::u16* ext_dst = wire_has_tok_ext(wire_version_)
            ? (sl.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73))
            : nullptr;
        mahcu::u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8) ? ext_dst : nullptr;

        mahcu::u16* pub_dst =
            sl.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(
            tables_,
            st,
            rules_,
            meta_,
            false,
            pub_dst,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );

        // PrivQ does not use B1 or B2 auxiliary targets: pass nullptr to skip them.
        encode_priv_extra_v72(
            tables_,
            st,
            sl.priv_extra_u16.ptr +
                ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            nullptr,
            nullptr,
            nullptr,
            &rules_,
            meta_.privq_factorization_a
        );

        const auto evu = static_cast<std::size_t>(max_events_);
        const int raw_ev_len =
            encode_events_row(st, sl.events_u32.ptr + ru * evu, sl.event_lens_i32.ptr[ru]);

        const auto kcu = static_cast<std::size_t>(max_cands_);
        std::int8_t* desc_dst = sl.cand_desc_i8.ptr + ru * kcu * 16U;
        std::uint8_t* mask_dst = sl.cand_mask_u8.ptr + ru * kcu;
        mahcu::u16* cf_dst = wire_has_cand_feat(wire_version_)
            ? (sl.cand_feat_u16.ptr + ru * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73))
            : nullptr;

        const int lc_copy = encode_cands_and_v73_row(
            st,
            sh,
            raw_ev_len,
            v73_shared_ptr,
            d_tmp,
            desc_dst,
            mask_dst,
            ext_dst,
            cf_dst
        );

        const bool mismatched = encode_chosen_and_rank4_row(
            raw,
            desc_dst,
            lc_copy,
            sl.chosen_idx_i32.ptr[ru],
            sl.final_rank4_u8.ptr + ru * 4U
        );

        sl.kyoku_dpts_f32.ptr[ru] = static_cast<float>(raw.kyoku_delta_pts);
        sl.critic_mask_f32.ptr[ru] = (!mismatched && lc_copy > 0) ? 1.0F : 0.0F;

        return mismatched ? 1ULL : 0ULL;
    }

    std::uint64_t encode_slice_parallel(
        const H3BcV72RawDecision* src,
        int count,
        BcTpuSlotBuffers& sl,
        int row_offset
    ) {
        if (count <= 0) {
            return 0ULL;
        }
        std::atomic<std::uint64_t> mismatches{0ULL};
        encode_pool_.parallel_for_dynamic(count, 64, [&](int lo, int hi) {
            std::uint64_t local_mm = 0ULL;
            mahcu::State st{};
            mahcu::i8 d_tmp[mahcu::kActionDescriptorCountV71 * mahcu::kActionWidthV71];
            for (int idx = lo; idx < hi; ++idx) {
                local_mm += encode_single_row(src[idx], sl, row_offset + idx, st, d_tmp);
            }
            if (local_mm != 0ULL) {
                mismatches.fetch_add(local_mm, std::memory_order_relaxed);
            }
        });
        return mismatches.load(std::memory_order_relaxed);
    }

    std::uint64_t encode_privq_slice_parallel(
        const H3BcV72RawDecision* src,
        int count,
        BcTpuPrivqSlotBuffers& sl
    ) {
        if (count <= 0) {
            return 0ULL;
        }
        std::atomic<std::uint64_t> mismatches{0ULL};
        encode_pool_.parallel_for_dynamic(count, 64, [&](int lo, int hi) {
            std::uint64_t local_mm = 0ULL;
            mahcu::State st{};
            mahcu::i8 d_tmp[mahcu::kActionDescriptorCountV71 * mahcu::kActionWidthV71];
            for (int idx = lo; idx < hi; ++idx) {
                local_mm += encode_single_privq_row(src[idx], sl, idx, st, d_tmp);
            }
            if (local_mm != 0ULL) {
                mismatches.fetch_add(local_mm, std::memory_order_relaxed);
            }
        });
        return mismatches.load(std::memory_order_relaxed);
    }

    void pad_tail_rows(BcTpuSlotBuffers& sl, int valid_count) const noexcept {
        if (valid_count >= batch_size_) {
            return;
        }
        const auto v = static_cast<std::size_t>(valid_count);
        const auto tail = static_cast<std::size_t>(batch_size_ - valid_count);
        const auto evu = static_cast<std::size_t>(max_events_);
        const auto kcu = static_cast<std::size_t>(max_cands_);

        std::memset(
            sl.tok_pub_u16.ptr + v * static_cast<std::size_t>(kTpuTokenFloatsV72),
            0,
            tail * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(std::uint16_t)
        );
        if (sl.priv_extra_u16.ptr != nullptr) {
            std::memset(
                sl.priv_extra_u16.ptr +
                    v * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0,
                tail * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                    sizeof(std::uint16_t)
            );
        }
        if (wire_has_tok_ext(wire_version_)) {
            std::memset(
                sl.tok_ext_u16.ptr + v * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                0,
                tail * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(std::uint16_t)
            );
        }
        if (wire_has_cand_feat(wire_version_)) {
            std::memset(
                sl.cand_feat_u16.ptr + v * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73),
                0,
                tail * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(std::uint16_t)
            );
        }
        std::memset(sl.events_u32.ptr + v * evu, 0, tail * evu * sizeof(std::uint32_t));
        std::memset(sl.event_lens_i32.ptr + v, 0, tail * sizeof(std::int32_t));
        std::memset(sl.cand_desc_i8.ptr + v * kcu * 16U, 0, tail * kcu * 16U);
        std::memset(sl.cand_mask_u8.ptr + v * kcu, 0, tail * kcu);
        std::memset(sl.chosen_idx_i32.ptr + v, 0, tail * sizeof(std::int32_t));
        std::memset(sl.actor_weight_f32.ptr + v, 0, tail * sizeof(float));
        std::memset(sl.forced_u8.ptr + v, 1, tail);
        std::memset(sl.kyoku_dpts_f32.ptr + v, 0, tail * sizeof(float));
        std::memset(sl.critic_mask_f32.ptr + v, 0, tail * sizeof(float));
        std::memset(sl.b1_target_u8.ptr + v * 4U * 37U, 0, tail * 4U * 37U);
        std::memset(sl.b2_wait_u8.ptr + v * 3U * 34U, 0, tail * 3U * 34U);
        std::memset(sl.b2_danger_u8.ptr + v * 3U * 34U, 0, tail * 3U * 34U);

        for (int i = valid_count; i < batch_size_; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            sl.cand_mask_u8.ptr[iu * kcu] = 1U;
            std::uint8_t* rk = sl.final_rank4_u8.ptr + iu * 4U;
            rk[0] = 0U;
            rk[1] = 1U;
            rk[2] = 2U;
            rk[3] = 3U;
        }
    }

    void pad_privq_tail_rows(BcTpuPrivqSlotBuffers& sl, int valid_count) const noexcept {
        if (valid_count >= privq_batch_size_) {
            return;
        }
        const auto v = static_cast<std::size_t>(valid_count);
        const auto tail = static_cast<std::size_t>(privq_batch_size_ - valid_count);
        const auto evu = static_cast<std::size_t>(max_events_);
        const auto kcu = static_cast<std::size_t>(max_cands_);

        std::memset(
            sl.tok_pub_u16.ptr + v * static_cast<std::size_t>(kTpuTokenFloatsV72),
            0,
            tail * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(std::uint16_t)
        );
        std::memset(
            sl.priv_extra_u16.ptr +
                v * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0,
            tail * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                sizeof(std::uint16_t)
        );
        if (wire_has_tok_ext(wire_version_)) {
            std::memset(
                sl.tok_ext_u16.ptr + v * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                0,
                tail * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(std::uint16_t)
            );
        }
        if (wire_has_cand_feat(wire_version_)) {
            std::memset(
                sl.cand_feat_u16.ptr + v * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73),
                0,
                tail * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(std::uint16_t)
            );
        }
        std::memset(sl.events_u32.ptr + v * evu, 0, tail * evu * sizeof(std::uint32_t));
        std::memset(sl.event_lens_i32.ptr + v, 0, tail * sizeof(std::int32_t));
        std::memset(sl.cand_desc_i8.ptr + v * kcu * 16U, 0, tail * kcu * 16U);
        std::memset(sl.cand_mask_u8.ptr + v * kcu, 0, tail * kcu);
        std::memset(sl.chosen_idx_i32.ptr + v, 0, tail * sizeof(std::int32_t));
        std::memset(sl.final_rank4_u8.ptr + v * 4U, 255, tail * 4U);
        std::memset(sl.kyoku_dpts_f32.ptr + v, 0, tail * sizeof(float));
        std::memset(sl.critic_mask_f32.ptr + v, 0, tail * sizeof(float));
    }

    static void consume_privq_prefix(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head,
        std::size_t count
    ) {
        pq_head += count;
        if (pq_head >= pq_accum.size()) {
            pq_accum.clear();
            pq_head = 0U;
        } else if (pq_head * 2U >= pq_accum.size() || pq_head >= 4096U) {
            pq_accum.erase(
                pq_accum.begin(),
                pq_accum.begin() + static_cast<std::ptrdiff_t>(pq_head)
            );
            pq_head = 0U;
        }
    }

    bool flush_privq_batch(const H3BcV72RawDecision* src, int count, bool blocking) {
        struct PrivqFillingGuard {
            BcTpuPrefetcher* self = nullptr;
            int slot_id = -1;

            ~PrivqFillingGuard() {
                if (self != nullptr && slot_id >= 0) {
                    self->return_unused_privq_slot(slot_id);
                }
            }

            void dismiss() noexcept {
                slot_id = -1;
            }
        };

        if (count <= 0) {
            return false;
        }
        const int pq_slot_id = blocking ? acquire_free_privq_slot() : try_acquire_free_privq_slot();
        if (pq_slot_id < 0) {
            return false;
        }
        PrivqFillingGuard pfg{this, pq_slot_id};
        auto& pq_sl = pq_slots_[static_cast<std::size_t>(pq_slot_id)];

        const auto t_e0 = std::chrono::steady_clock::now();
        const std::uint64_t mm = encode_privq_slice_parallel(src, count, pq_sl);
        if (count < privq_batch_size_) {
            pad_privq_tail_rows(pq_sl, count);
        }
        const auto t_e1 = std::chrono::steady_clock::now();
        const double encode_ms = std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

        if (is_stopped()) {
            return false;
        }
        pq_sl.valid_count = count;
        pq_sl.mismatches = mm;
        pq_sl.encode_ms = encode_ms;
        pfg.dismiss();
        publish_ready_privq_slot(pq_slot_id);
        return true;
    }

    void drain_full_privq_nonblocking(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head
    ) {
        const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
        while ((pq_accum.size() - pq_head) >= pq_bs && !is_stopped()) {
            if (!flush_privq_batch(pq_accum.data() + pq_head, privq_batch_size_, false)) {
                break;
            }
            consume_privq_prefix(pq_accum, pq_head, pq_bs);
        }
    }

    int acquire_free_slot_with_privq_drain(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head
    ) {
        while (true) {
            if (privq_batch_size_ > 0) {
                drain_full_privq_nonblocking(pq_accum, pq_head);
            }
            std::unique_lock<std::mutex> lk(mu_);
            if (stop_) {
                return -1;
            }
            const int actor_sid = try_acquire_free_actor_slot_locked();
            if (actor_sid >= 0) {
                return actor_sid;
            }
            const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
            cv_.wait(lk, [this, &pq_accum, pq_head, pq_bs]() {
                if (stop_) {
                    return true;
                }
                if (has_free_actor_slot_locked()) {
                    return true;
                }
                if (privq_batch_size_ > 0 && (pq_accum.size() - pq_head) >= pq_bs &&
                    has_free_privq_slot_locked()) {
                    return true;
                }
                return false;
            });
        }
    }

    bool refill_chunk(double& rust_ms, bool& epoch_done) {
        const auto t_r0 = std::chrono::steady_clock::now();
        H3BcV72ChunkDst dst{};
        dst.decisions = chunk_buf_.data();
        dst.decisions_cap = chunk_buf_.size();
        H3BcChunkMeta meta{};
        const int rc = h3_bc_v72_stream_next(prod_stream_, &dst, &meta);
        const auto t_r1 = std::chrono::steady_clock::now();
        rust_ms += std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
        if (is_stopped()) {
            return false;
        }
        if (rc < 0) {
            throw std::runtime_error(
                std::string("BcTpuPrefetcher: h3_bc_v72_stream_next failed: ") + h3_bc_last_error()
            );
        }
        if (rc == 0) {
            epoch_done = true;
            return false;
        }
        chunk_len_ = meta.decisions;
        chunk_off_ = 0U;
        return true;
    }

    void produce_loop() noexcept {
        struct FillingGuard {
            BcTpuPrefetcher* self = nullptr;
            int slot_id = -1;

            ~FillingGuard() {
                if (self != nullptr && slot_id >= 0) {
                    self->return_unused_slot(slot_id);
                }
            }

            void dismiss() noexcept {
                slot_id = -1;
            }
        };

        try {
            const int n_epochs = cfg_.is_val ? 1 : cfg_.epochs;
            std::vector<H3BcV72RawDecision> actor_raw;
            actor_raw.reserve(static_cast<std::size_t>(batch_size_));
            std::vector<H3BcV72RawDecision> privq_accum;
            std::size_t pq_head = 0U;
            if (privq_batch_size_ > 0) {
                privq_accum.reserve(static_cast<std::size_t>(privq_batch_size_) * 2U);
            }
            std::uint64_t carry_dropped_forced = 0ULL;

            for (int ep = 0; ep < n_epochs; ++ep) {
                if (is_stopped()) {
                    break;
                }
                if (!open_epoch_stream(ep)) {
                    break;
                }
                chunk_len_ = 0U;
                chunk_off_ = 0U;
                bool epoch_done = false;

                while (!epoch_done && !is_stopped()) {
                    const int slot_id = acquire_free_slot_with_privq_drain(privq_accum, pq_head);
                    if (slot_id < 0) {
                        break;
                    }
                    FillingGuard fg{this, slot_id};
                    auto& sl = slots_[static_cast<std::size_t>(slot_id)];
                    actor_raw.clear();
                    std::uint64_t batch_dropped_forced = carry_dropped_forced;
                    carry_dropped_forced = 0ULL;
                    double rust_ms = 0.0;
                    double encode_ms = 0.0;

                    while (actor_raw.size() < static_cast<std::size_t>(batch_size_) &&
                           !epoch_done && !is_stopped()) {
                        if (chunk_off_ >= chunk_len_) {
                            if (!refill_chunk(rust_ms, epoch_done)) {
                                break;
                            }
                            if (chunk_len_ == 0U) {
                                continue;
                            }
                        }
                        while (chunk_off_ < chunk_len_ &&
                               actor_raw.size() < static_cast<std::size_t>(batch_size_)) {
                            const H3BcV72RawDecision& raw = chunk_buf_[chunk_off_++];
                            if (drop_forced_ && raw.forced != 0U) {
                                ++batch_dropped_forced;
                                continue;
                            }
                            actor_raw.push_back(raw);
                            if (privq_batch_size_ > 0 && raw.critic_keep != 0U &&
                                raw.forced == 0U) {
                                privq_accum.push_back(raw);
                            }
                        }
                    }

                    // Absorb any forced rows immediately trailing a full Actor batch so exact-
                    // multiple epochs never drop trailing dropped_forced counts at EOF.
                    if (drop_forced_ && !actor_raw.empty() && !epoch_done && !is_stopped()) {
                        while (!epoch_done && !is_stopped()) {
                            if (chunk_off_ >= chunk_len_) {
                                if (!refill_chunk(rust_ms, epoch_done)) {
                                    break;
                                }
                                if (chunk_len_ == 0U) {
                                    continue;
                                }
                            }
                            if (chunk_buf_[chunk_off_].forced != 0U) {
                                ++batch_dropped_forced;
                                ++chunk_off_;
                            } else {
                                break;
                            }
                        }
                    }

                    if (is_stopped()) {
                        break;
                    }
                    if (actor_raw.empty()) {
                        carry_dropped_forced += batch_dropped_forced;
                        break;
                    }

                    const int filled = static_cast<int>(actor_raw.size());
                    const auto t_e0 = std::chrono::steady_clock::now();
                    const std::uint64_t batch_mm =
                        encode_slice_parallel(actor_raw.data(), filled, sl, 0);
                    if (filled < batch_size_) {
                        pad_tail_rows(sl, filled);
                    }
                    const auto t_e1 = std::chrono::steady_clock::now();
                    encode_ms += std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

                    sl.valid_count = filled;
                    sl.mismatches = batch_mm;
                    sl.dropped_forced = batch_dropped_forced;
                    sl.rust_ms = rust_ms;
                    sl.encode_ms = encode_ms;

                    if (privq_batch_size_ > 0) {
                        drain_full_privq_nonblocking(privq_accum, pq_head);
                    }
                    if (is_stopped()) {
                        break;
                    }
                    fg.dismiss();
                    publish_ready_slot(slot_id);
                }

                close_epoch_stream();
            }

            // Publish Actor EOF immediately before blocking-draining remaining compacted PrivQ
            // batches so consumers that drain Actor to EOF before draining trailing PrivQ never
            // deadlock against a full PrivQ ring buffer.
            {
                std::lock_guard<std::mutex> lk(mu_);
                actor_eof_ = true;
            }
            cv_.notify_all();

            if (privq_batch_size_ > 0 && !is_stopped()) {
                const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
                while ((privq_accum.size() - pq_head) >= pq_bs && !is_stopped()) {
                    if (!flush_privq_batch(privq_accum.data() + pq_head, privq_batch_size_, true)) {
                        break;
                    }
                    consume_privq_prefix(privq_accum, pq_head, pq_bs);
                }
                const std::size_t rem = privq_accum.size() - pq_head;
                if (rem > 0U && rem < pq_bs && !is_stopped()) {
                    (void)flush_privq_batch(
                        privq_accum.data() + pq_head,
                        static_cast<int>(rem),
                        true
                    );
                    privq_accum.clear();
                    pq_head = 0U;
                }
            }
        } catch (...) {
            close_epoch_stream();
            std::lock_guard<std::mutex> lk(mu_);
            if (!stop_ && !prod_err_) {
                prod_err_ = std::current_exception();
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            actor_eof_ = true;
            prod_eof_ = true;
        }
        cv_.notify_all();
    }

    BcTpuPrefetcherConfig cfg_;
    int batch_size_ = 0;
    int wire_version_ = mahcu::kWireVersionV72;
    int max_events_ = mahcu::kMaxEventsV72;
    int max_cands_ = 32;
    bool drop_forced_ = false;
    int privq_batch_size_ = 0;
    int augment_mode_ = 0;
    std::size_t eff_chunk_dec_ = 0U;

    mahcu::TableSet table_set_{};
    mahcu::Tables tables_{};
    mahcu::RuleConfig rules_{};
    mahcu::V72EncodeMeta meta_{};
    BcTpuManifestSummary summary_{};
    bc_detail::ManifestGuard manifest_{};

    BcTpuSlotBuffers slots_[kSlots]{};
    BcTpuPrivqSlotBuffers pq_slots_[kPrivqSlots]{};
    WorkPool encode_pool_;
    std::vector<H3BcV72RawDecision> chunk_buf_;
    std::size_t chunk_len_ = 0U;
    std::size_t chunk_off_ = 0U;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    SlotState slot_state_[kSlots] = {SlotState::kFree, SlotState::kFree, SlotState::kFree};
    int ready_queue_[kSlots] = {0, 0, 0};
    int ready_head_ = 0;
    int ready_count_ = 0;
    int next_write_hint_ = 0;
    SlotState pq_slot_state_[kPrivqSlots] =
        {SlotState::kFree, SlotState::kFree, SlotState::kFree, SlotState::kFree};
    int pq_ready_queue_[kPrivqSlots] = {0, 0, 0, 0};
    int pq_ready_head_ = 0;
    int pq_ready_count_ = 0;
    int pq_next_write_hint_ = 0;
    bool stop_ = false;
    bool actor_eof_ = false;
    bool prod_eof_ = false;
    std::exception_ptr prod_err_ = nullptr;

    std::mutex stream_mu_;
    H3BcV72Stream* active_stream_ = nullptr;
    H3BcV72Stream* prod_stream_ = nullptr;

    std::thread producer_;
};

}  // namespace hydra3::tpu_host

#endif  // HYDRA3_HAS_BC_RUST
