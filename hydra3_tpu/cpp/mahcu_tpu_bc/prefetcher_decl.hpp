#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "corpus_manifest.hpp"

namespace hydra3::tpu_host {

class BcTpuPrefetcher {
public:
    static constexpr int kSlots = 3;
    static constexpr int kPrivqSlots = 4;
    static constexpr std::uint64_t kEpochSeedStep = 0x9E3779B97F4A7C15ULL;

    explicit BcTpuPrefetcher(BcTpuPrefetcherConfig cfg);

    ~BcTpuPrefetcher() noexcept;

    BcTpuPrefetcher(const BcTpuPrefetcher&) = delete;
    BcTpuPrefetcher& operator=(const BcTpuPrefetcher&) = delete;

    [[nodiscard]] BcTpuManifestSummary manifest_summary() const noexcept;

    [[nodiscard]] int batch_size() const noexcept;

    [[nodiscard]] int wire_version() const noexcept;

    [[nodiscard]] int max_events() const noexcept;

    [[nodiscard]] int max_cands() const noexcept;

    [[nodiscard]] bool drop_forced() const noexcept;

    [[nodiscard]] int privq_batch_size() const noexcept;

    [[nodiscard]] int augment_mode() const noexcept;

    [[nodiscard]] const BcTpuSlotBuffers& slot_buffers(int slot_id) const;

    [[nodiscard]] const BcTpuPrivqSlotBuffers& privq_slot_buffers(int slot_id) const;

    [[nodiscard]] std::uint64_t slot_cand_overflow(int slot_id) const;

    [[nodiscard]] std::uint64_t privq_slot_cand_overflow(int slot_id) const;

    [[nodiscard]] std::uint64_t cand_overflow_total() const noexcept;

    // Blocks until next encoded ring slot is ready. Returns slot_id in [0,
    // kSlots), or -1 on clean EOF / closed prefetcher. Caller MUST call
    // release_slot(slot_id).
    int pop_batch_slot();

    void release_slot(int slot_id);

    // Pops next compacted PrivQ ring slot (FIFO). When wait=false, returns -1
    // immediately if no slot is ready (rethrowing prod_err_ if present). When
    // wait=true, blocks until a slot is ready, EOF, close, or producer error.
    // Caller MUST call release_privq_slot(slot_id).
    int pop_privq_batch_slot(bool wait = false);

    void release_privq_slot(int slot_id);

    void close() noexcept;

private:
    enum class SlotState : std::uint8_t {
        kFree = 0U,
        kFilling = 1U,
        kReady = 2U,
        kInUse = 3U,
    };

    struct SliceEncodeStats {
        std::uint64_t mismatches = 0ULL;
        std::uint64_t cand_overflow_count = 0ULL;
    };

    [[nodiscard]] bool is_stopped() const noexcept;

    [[nodiscard]] bool has_free_actor_slot_locked() const noexcept;

    int try_acquire_free_actor_slot_locked() noexcept;

    [[nodiscard]] bool has_free_privq_slot_locked() const noexcept;

    int try_acquire_free_privq_slot_locked() noexcept;

    int acquire_free_privq_slot() noexcept;

    int try_acquire_free_privq_slot() noexcept;

    void return_unused_slot(int slot_id) noexcept;

    void return_unused_privq_slot(int slot_id) noexcept;

    void publish_ready_slot(int slot_id) noexcept;

    void publish_ready_privq_slot(int slot_id) noexcept;

    bool open_epoch_stream(int epoch);

    void close_epoch_stream() noexcept;

    int encode_events_row(
        const mahcu::State& st,
        std::uint32_t* ev_dst,
        std::int32_t& ev_len_out
    ) const noexcept;

    int encode_cands_and_v73_row(
        const mahcu::State& st,
        const mahcu::ShantenOutV71& sh,
        int raw_ev_len,
        const V72SharedForV73* v73_shared_ptr,
        mahcu::i8* d_tmp,
        std::int8_t* desc_dst,
        std::uint8_t* mask_dst,
        mahcu::u16* ext_dst,
        mahcu::u16* cf_dst,
        bool& cand_overflow_out
    ) const noexcept;

    static bool encode_chosen_and_rank4_row(
        const H3BcV72RawDecision& raw,
        const std::int8_t* desc_dst,
        int lc_copy,
        std::int32_t& chosen_idx_out,
        std::uint8_t* rk_dst
    ) noexcept;

    std::uint64_t encode_single_row(
        const H3BcV72RawDecision& raw,
        BcTpuSlotBuffers& sl,
        int row,
        mahcu::State& st,
        mahcu::i8* d_tmp,
        std::uint64_t& cand_overflow_out
    ) const noexcept;

    std::uint64_t encode_single_privq_row(
        const H3BcV72RawDecision& raw,
        BcTpuPrivqSlotBuffers& sl,
        int row,
        mahcu::State& st,
        mahcu::i8* d_tmp,
        std::uint64_t& cand_overflow_out
    ) const noexcept;

    SliceEncodeStats encode_slice_parallel(
        const H3BcV72RawDecision* src,
        int count,
        BcTpuSlotBuffers& sl,
        int row_offset
    );

    SliceEncodeStats encode_privq_slice_parallel(
        const H3BcV72RawDecision* src,
        int count,
        BcTpuPrivqSlotBuffers& sl
    );

    void pad_tail_rows(BcTpuSlotBuffers& sl, int valid_count) const noexcept;

    void pad_privq_tail_rows(BcTpuPrivqSlotBuffers& sl, int valid_count) const noexcept;

    static void consume_privq_prefix(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head,
        std::size_t count
    );

    bool flush_privq_batch(const H3BcV72RawDecision* src, int count, bool blocking);

    void drain_full_privq_nonblocking(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head
    );

    int acquire_free_slot_with_privq_drain(
        std::vector<H3BcV72RawDecision>& pq_accum,
        std::size_t& pq_head
    );

    bool refill_chunk(double& rust_ms, bool& epoch_done);

    void produce_loop() noexcept;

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
    std::uint64_t slot_cand_overflow_[kSlots] = {0ULL, 0ULL, 0ULL};
    std::uint64_t pq_slot_cand_overflow_[kPrivqSlots] = {0ULL, 0ULL, 0ULL, 0ULL};
    std::atomic<std::uint64_t> cand_overflow_total_{0ULL};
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
