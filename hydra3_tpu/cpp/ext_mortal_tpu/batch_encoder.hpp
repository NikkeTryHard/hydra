#pragma once

namespace hydra3::tpu_ext {
struct MortalBatchEncoder {
    explicit MortalBatchEncoder(
        int num_threads = 0,
        int cache_bits = MortalThreadCache::kDefaultCacheBits
    )
        : num_threads_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ),
          cache_bits_(mahcu::clamp_int(cache_bits, 8, 20)) {}

    ~MortalBatchEncoder() {
        shutdown_pool();
    }

    MortalBatchEncoder(const MortalBatchEncoder&) = delete;
    MortalBatchEncoder& operator=(const MortalBatchEncoder&) = delete;

    [[nodiscard]] int num_threads() const noexcept {
        return num_threads_;
    }

    // Runs quick-eval bypass first across active_lanes[0..n_active-1]:
    //   - Writes out_quick_actions[i] = legal mahcu action if bypassed, else -1 (when non-null).
    //   - Compacts NN-needed lane ids into out_nn_lanes[0..n_nn-1] in deterministic ascending order.
    //   - Encodes out_obs[0..n_nn-1] and out_mask46[0..n_nn-1] in parallel using LPT work-stealing.
    // Returns n_nn (number of compacted NN slots encoded).
    int prepare_pass1_batch(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* active_lanes,
        int n_active,
        bool enable_quick_eval,
        bool nlc_layout,
        int* out_nn_lanes,
        float* out_obs,
        std::uint8_t* out_mask46,
        int* out_quick_actions
    ) {
        if (n_active <= 0) {
            return 0;
        }
        if (states == nullptr || active_lanes == nullptr || out_nn_lanes == nullptr ||
            out_obs == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass1_batch: required pointer is null");
        }

        const BusyGuard guard(busy_);
        const int n_nn = mortal_compact_and_lpt_order(
            states,
            active_lanes,
            n_active,
            enable_quick_eval,
            out_nn_lanes,
            out_quick_actions,
            bucket_tag_,
            work_order_
        );
        if (n_nn == 0) {
            return 0;
        }

        job_kind_ = 1;
        job_packed_ = false;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = out_nn_lanes;
        job_is_kan_ = nullptr;
        job_n_ = n_nn;
        job_nlc_ = nlc_layout;
        job_obs_ = out_obs;
        job_bin_ = nullptr;
        job_cont_ = nullptr;
        job_mask46_ = out_mask46;
        dispatch_job();
        return n_nn;
    }

    // Lossless bit-packed Pass-1 batch encoder writing uint32[n_nn, 34, 30] + float32[n_nn, 34, 81].
    int prepare_pass1_batch_packed(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* active_lanes,
        int n_active,
        bool enable_quick_eval,
        int* out_nn_lanes,
        std::uint32_t* out_bin,
        float* out_cont,
        std::uint8_t* out_mask46,
        int* out_quick_actions
    ) {
        if (n_active <= 0) {
            return 0;
        }
        if (states == nullptr || active_lanes == nullptr || out_nn_lanes == nullptr ||
            out_bin == nullptr || out_cont == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass1_batch_packed: required pointer is null");
        }

        const BusyGuard guard(busy_);
        const int n_nn = mortal_compact_and_lpt_order(
            states,
            active_lanes,
            n_active,
            enable_quick_eval,
            out_nn_lanes,
            out_quick_actions,
            bucket_tag_,
            work_order_
        );
        if (n_nn == 0) {
            return 0;
        }

        job_kind_ = 1;
        job_packed_ = true;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = out_nn_lanes;
        job_is_kan_ = nullptr;
        job_n_ = n_nn;
        job_nlc_ = true;
        job_obs_ = nullptr;
        job_bin_ = out_bin;
        job_cont_ = out_cont;
        job_mask46_ = out_mask46;
        dispatch_job();
        return n_nn;
    }

    // Encodes Pass-2 observations in parallel:
    //   - pass2_is_kan[i] != 0: at_kan_select=true view (ch 870=1, mask46[kan_cands]=1)
    //   - pass2_is_kan[i] == 0: post-riichi-declaration Step-2 view (ch 874/878/879/885..888 + mask)
    void prepare_pass2_batch(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* pass2_lanes,
        const std::uint8_t* pass2_is_kan,
        int n_pass2,
        bool nlc_layout,
        float* out_obs,
        std::uint8_t* out_mask46
    ) {
        if (n_pass2 <= 0) {
            return;
        }
        if (states == nullptr || pass2_lanes == nullptr || pass2_is_kan == nullptr ||
            out_obs == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass2_batch: required pointer is null");
        }

        const BusyGuard guard(busy_);
        job_kind_ = 2;
        job_packed_ = false;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = pass2_lanes;
        job_is_kan_ = pass2_is_kan;
        job_n_ = n_pass2;
        job_nlc_ = nlc_layout;
        job_obs_ = out_obs;
        job_bin_ = nullptr;
        job_cont_ = nullptr;
        job_mask46_ = out_mask46;
        dispatch_job();
    }

    void prepare_pass2_batch_packed(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* pass2_lanes,
        const std::uint8_t* pass2_is_kan,
        int n_pass2,
        std::uint32_t* out_bin,
        float* out_cont,
        std::uint8_t* out_mask46
    ) {
        if (n_pass2 <= 0) {
            return;
        }
        if (states == nullptr || pass2_lanes == nullptr || pass2_is_kan == nullptr ||
            out_bin == nullptr || out_cont == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass2_batch_packed: required pointer is null");
        }

        const BusyGuard guard(busy_);
        job_kind_ = 2;
        job_packed_ = true;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = pass2_lanes;
        job_is_kan_ = pass2_is_kan;
        job_n_ = n_pass2;
        job_nlc_ = true;
        job_obs_ = nullptr;
        job_bin_ = out_bin;
        job_cont_ = out_cont;
        job_mask46_ = out_mask46;
        dispatch_job();
    }

private:
    struct BusyGuard {
        std::atomic<bool>& flag;

        explicit BusyGuard(std::atomic<bool>& f) : flag(f) {
            bool expected = false;
            if (!flag.compare_exchange_strong(
                    expected,
                    true,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                throw std::logic_error(
                    "MortalBatchEncoder: concurrent or nested reentrancy detected"
                );
            }
        }

        ~BusyGuard() {
            flag.store(false, std::memory_order_release);
        }

        BusyGuard(const BusyGuard&) = delete;
        BusyGuard& operator=(const BusyGuard&) = delete;
    };

    void ensure_cache0() {
        if (caches_.empty()) {
            caches_.push_back(std::make_unique<MortalThreadCache>(cache_bits_));
        }
    }

    void ensure_pool() {
        ensure_cache0();
        if (pool_started_ || num_threads_ <= 1) {
            return;
        }
        while (static_cast<int>(caches_.size()) < num_threads_) {
            caches_.push_back(std::make_unique<MortalThreadCache>(cache_bits_));
        }
        start_b_ = std::make_unique<std::barrier<>>(num_threads_);
        done_b_ = std::make_unique<std::barrier<>>(num_threads_);
        stop_.store(false, std::memory_order_release);
        workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t] {
                while (true) {
                    start_b_->arrive_and_wait();
                    if (stop_.load(std::memory_order_acquire)) {
                        break;
                    }
                    run_worker_loop(t);
                    done_b_->arrive_and_wait();
                }
            });
        }
        pool_started_ = true;
    }

    void shutdown_pool() noexcept {
        if (!pool_started_) {
            return;
        }
        stop_.store(true, std::memory_order_release);
        start_b_->arrive_and_wait();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
        workers_.clear();
        start_b_.reset();
        done_b_.reset();
        pool_started_ = false;
    }

    void run_worker_loop(int tid) noexcept {
        MortalThreadCache& cache = *caches_[static_cast<std::size_t>(tid)];
        const int n = job_n_;
        while (true) {
            const int w_idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (w_idx >= n) {
                break;
            }
            const int slot =
                (job_kind_ == 1) ? work_order_[static_cast<std::size_t>(w_idx)] : w_idx;
            const int g = job_lanes_[slot];
            const bool is_kan = (job_kind_ == 2) && (job_is_kan_[slot] != 0U);
            const bool is_rii2 = (job_kind_ == 2) && !is_kan;
            std::uint8_t* mask_dst = job_mask46_ +
                static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalActSpace);
            if (job_packed_) {
                std::uint32_t* bin_dst = job_bin_ +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalPackedBinU32s);
                float* cont_dst = job_cont_ +
                    static_cast<std::size_t>(slot) *
                        static_cast<std::size_t>(kMortalPackedContFloats);
                detail::encode_mortal_single_packed_impl(
                    job_states_[g],
                    *job_tables_,
                    cache,
                    bin_dst,
                    cont_dst,
                    mask_dst,
                    is_kan,
                    is_rii2
                );
            } else {
                float* obs_dst = job_obs_ +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalObsFloats);
                if (job_nlc_) {
                    detail::encode_mortal_single_impl<true>(
                        job_states_[g],
                        *job_tables_,
                        cache,
                        obs_dst,
                        mask_dst,
                        is_kan,
                        is_rii2
                    );
                } else {
                    detail::encode_mortal_single_impl<false>(
                        job_states_[g],
                        *job_tables_,
                        cache,
                        obs_dst,
                        mask_dst,
                        is_kan,
                        is_rii2
                    );
                }
            }
        }
    }

    void dispatch_job() {
        if (num_threads_ <= 1 || job_n_ <= 1) {
            ensure_cache0();
            next_idx_.store(0, std::memory_order_relaxed);
            run_worker_loop(0);
            return;
        }
        ensure_pool();
        next_idx_.store(0, std::memory_order_relaxed);
        start_b_->arrive_and_wait();
        run_worker_loop(0);
        done_b_->arrive_and_wait();
    }

    int num_threads_ = 1;
    int cache_bits_ = MortalThreadCache::kDefaultCacheBits;
    bool pool_started_ = false;
    std::vector<std::unique_ptr<MortalThreadCache>> caches_;
    std::unique_ptr<std::barrier<>> start_b_;
    std::unique_ptr<std::barrier<>> done_b_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::atomic<int> next_idx_{0};
    std::vector<std::uint8_t> bucket_tag_;
    std::vector<int> work_order_;

    int job_kind_ = 0;
    bool job_packed_ = false;
    const mahcu::State* job_states_ = nullptr;
    const mahcu::Tables* job_tables_ = nullptr;
    const int* job_lanes_ = nullptr;
    const std::uint8_t* job_is_kan_ = nullptr;
    int job_n_ = 0;
    bool job_nlc_ = true;
    float* job_obs_ = nullptr;
    std::uint32_t* job_bin_ = nullptr;
    float* job_cont_ = nullptr;
    std::uint8_t* job_mask46_ = nullptr;
};

}  // namespace hydra3::tpu_ext
