#pragma once
// Persistent dynamic work-stealing C++23 MahCu TPU host pool (Architecture 1B).
// Features:
//   - Independent splitmix64 per-game seeds (Commit-A wall correlation fix) +
//     crn_round_wall_key=true + fused_riichi=true.
//   - Cross-kyoku CRN fork cloning (Commit-E P0.1: identical pair_seed_base per pair).
//   - 2-cohort ping-pong slabs (page-aligned, compact 8,909 B/game Arch-1B layout,
//     static max_TC = 16 * B_cohort with zero silent truncation).
//   - Dynamic chunk=8 work-stealing across persistent C++20 std::barrier workers.

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline u64 splitmix64(u64 x) noexcept {
    x += static_cast<u64>(0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30U)) * static_cast<u64>(0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 27U)) * static_cast<u64>(0x94D049BB133111EBULL);
    return x ^ (x >> 31U);
}

inline u64 derive_game_seed(u64 base_seed, int rank, int cohort, int game_idx, u64 gen_idx) noexcept {
    const u64 k = (static_cast<u64>(rank) << 48U) ^
        (static_cast<u64>(cohort) << 40U) ^
        (static_cast<u64>(game_idx) << 16U) ^
        gen_idx;
    return splitmix64(base_seed ^ splitmix64(k));
}

template <typename T>
struct AlignedSlab {
    T* ptr = nullptr;
    std::size_t count = 0;

    AlignedSlab() = default;
    explicit AlignedSlab(std::size_t n) { allocate(n); }
    ~AlignedSlab() { reset(); }
    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;
    AlignedSlab(AlignedSlab&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedSlab& operator=(AlignedSlab&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void allocate(std::size_t n) {
        reset();
        count = n;
        if (n == 0) {
            return;
        }
        const std::size_t bytes = ((n * sizeof(T) + 4095U) / 4096U) * 4096U;
        void* p = nullptr;
        if (posix_memalign(&p, 4096U, bytes) != 0 || p == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(p, 0, bytes);
        ptr = static_cast<T*>(p);
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

struct CohortBuffers {
    int batch = 0;
    int max_tc = 0;
    int actual_tc = 0;
    int overflow_count = 0;

    // 4 KiB-aligned slabs for zero-copy nanobind ndarray views & fast PCIe DMA
    AlignedSlab<u16> tok_pub;         // [B, 39, 96] BF16 raw uint16 bits
    AlignedSlab<u16> tok_pub_pad128;  // [B, 39, 128] BF16 raw uint16 bits (cols 96..127 = 0, zero PJRT transpose!)
    AlignedSlab<u16> priv_extra;      // [B, 39, 8]  BF16 raw uint16 bits
    AlignedSlab<u32> events_u32;      // [B, 72]
    AlignedSlab<i32> event_lens;      // [B]
    AlignedSlab<i8> desc_compact;     // [max_tc, 16]
    AlignedSlab<i8> desc_bk;          // [B, 32, 16] dense per-game descriptors (zero TPU gather_fusion.9!)
    AlignedSlab<i32> cand_game_id;    // [max_tc] (padded slots = B sentinel)
    AlignedSlab<u8> cand_action_id;   // [max_tc] (0..124 external action id)
    AlignedSlab<i32> cand_offsets;    // [B]
    AlignedSlab<i32> legal_counts;    // [B]
    AlignedSlab<u8> b1_cd1_u8;        // [B, 4, 37]
    AlignedSlab<u64> b2_wait_u64;     // [B, 3]
    AlignedSlab<u64> b2_danger_u64;   // [B, 3]

    // Per-step metadata & rewards (computed before auto-reset!)
    AlignedSlab<i32> actor_seat;      // [B] seat taking the NEW observation's action
    AlignedSlab<i32> prev_actor_seat; // [B] seat that took the action just stepped
    AlignedSlab<u8> term_done;        // [B] 1 if hanchan ended on step
    AlignedSlab<u8> kyoku_done;       // [B] 1 if kyoku ended on step
    AlignedSlab<i8> term_rank4;       // [B, 4] final placement 0..3 per abs seat when term_done=1
    AlignedSlab<float> rewards4;      // [B, 4] terminal placement utility (arena PL) per abs seat
    AlignedSlab<float> ds4_pts;       // [B, 4] round score delta in 10k-pt units per abs seat
    AlignedSlab<i32> scores4;         // [B, 4] raw score (in 100-pt units) of current state

    // Per-step combat & style telemetry (exact parity with clearml_v72_tailer.py!)
    AlignedSlab<u8> step_call_opp;    // [B] 1 if any meld call (chi/pon/open-kan) was legal before step
    AlignedSlab<u8> step_call_chosen; // [B] 1 if actor chose chi/pon/open-kan
    AlignedSlab<u8> step_riichi_opp;  // [B] 1 if riichi was legal before step
    AlignedSlab<u8> step_riichi_ch;   // [B] 1 if actor chose riichi
    AlignedSlab<u8> step_win_legal;   // [B] 1 if ron or tsumo was legal before step
    AlignedSlab<u8> step_win_chosen;  // [B] 1 if actor chose ron or tsumo
    AlignedSlab<u8> step_ron;         // [B] 1 if actor chose ron (deal-in by discarder)
    AlignedSlab<u8> step_tsumo;       // [B] 1 if actor chose tsumo
    AlignedSlab<u8> is_terminated;    // [B] 1 if lane is currently terminated (when auto_reset=false)

    // Per-game scratch for parallel encode -> prefix-sum compact scatter
    std::vector<i8> scratch_desc;     // [B * 125 * 16]

    // Wave-8 lazily allocated host maj/min partition slabs (eliminates TPU gather_fusion.{38..42}!)
    struct PartitionBuffers {
        int b_maj = 0;
        int b_min = 0;
        int n_maj = 0;
        int n_min = 0;
        bool fits = true;

        AlignedSlab<u16> maj_tok_u16;         // [b_maj, 39, 96]
        AlignedSlab<u16> maj_tok_pad128_u16;  // [b_maj, 39, 128]
        AlignedSlab<u32> maj_events_u32;      // [b_maj, 72]
        AlignedSlab<i32> maj_event_lens;      // [b_maj]
        AlignedSlab<i8> maj_desc_bk;          // [b_maj, 32, 16]
        AlignedSlab<i32> maj_legal_counts;    // [b_maj]
        AlignedSlab<i32> maj_cand_offsets;    // [b_maj]
        AlignedSlab<i32> maj_idx;             // [b_maj] (game id in 0..B-1, or B sentinel)

        AlignedSlab<u16> min_tok_u16;         // [b_min, 39, 96]
        AlignedSlab<u16> min_tok_pad128_u16;  // [b_min, 39, 128]
        AlignedSlab<u32> min_events_u32;      // [b_min, 72]
        AlignedSlab<i32> min_event_lens;      // [b_min]
        AlignedSlab<i8> min_desc_bk;          // [b_min, 32, 16]
        AlignedSlab<i32> min_legal_counts;    // [b_min]
        AlignedSlab<i32> min_cand_offsets;    // [b_min]
        AlignedSlab<i32> min_idx;             // [b_min] (game id in 0..B-1, or B sentinel)

        AlignedSlab<i32> inv_slot;            // [B] slot in maj (!use_minor) or min (use_minor)
        AlignedSlab<u8> use_minor_u8;         // [B] exact 0/1 partition mask

        void ensure(int b_total, int bm, int bn) {
            if (bm < 0 || bn < 0) {
                throw std::invalid_argument("pack_partitioned_step: b_maj and b_min must be non-negative");
            }
            if (b_maj == bm && b_min == bn && static_cast<int>(inv_slot.count) == b_total) {
                return;
            }
            b_maj = bm;
            b_min = bn;
            maj_tok_u16.allocate(static_cast<std::size_t>(bm) * 39U * 96U);
            maj_tok_pad128_u16.allocate(static_cast<std::size_t>(bm) * 39U * 128U);
            maj_events_u32.allocate(static_cast<std::size_t>(bm) * 72U);
            maj_event_lens.allocate(static_cast<std::size_t>(bm));
            maj_desc_bk.allocate(static_cast<std::size_t>(bm) * 32U * 16U);
            maj_legal_counts.allocate(static_cast<std::size_t>(bm));
            maj_cand_offsets.allocate(static_cast<std::size_t>(bm));
            maj_idx.allocate(static_cast<std::size_t>(bm));

            min_tok_u16.allocate(static_cast<std::size_t>(bn) * 39U * 96U);
            min_tok_pad128_u16.allocate(static_cast<std::size_t>(bn) * 39U * 128U);
            min_events_u32.allocate(static_cast<std::size_t>(bn) * 72U);
            min_event_lens.allocate(static_cast<std::size_t>(bn));
            min_desc_bk.allocate(static_cast<std::size_t>(bn) * 32U * 16U);
            min_legal_counts.allocate(static_cast<std::size_t>(bn));
            min_cand_offsets.allocate(static_cast<std::size_t>(bn));
            min_idx.allocate(static_cast<std::size_t>(bn));

            inv_slot.allocate(static_cast<std::size_t>(b_total));
            use_minor_u8.allocate(static_cast<std::size_t>(b_total));
        }
    };
    PartitionBuffers part;

    void init(int b, int tc_mult = 16) {
        batch = b;
        max_tc = b * tc_mult;
        tok_pub.allocate(static_cast<std::size_t>(b) * 39U * 96U);
        tok_pub_pad128.allocate(static_cast<std::size_t>(b) * 39U * 128U);
        priv_extra.allocate(static_cast<std::size_t>(b) * 39U * 8U);
        events_u32.allocate(static_cast<std::size_t>(b) * 72U);
        event_lens.allocate(static_cast<std::size_t>(b));
        desc_compact.allocate(static_cast<std::size_t>(max_tc) * 16U);
        desc_bk.allocate(static_cast<std::size_t>(b) * 32U * 16U);
        cand_game_id.allocate(static_cast<std::size_t>(max_tc));
        cand_action_id.allocate(static_cast<std::size_t>(max_tc));
        cand_offsets.allocate(static_cast<std::size_t>(b));
        legal_counts.allocate(static_cast<std::size_t>(b));
        b1_cd1_u8.allocate(static_cast<std::size_t>(b) * 4U * 37U);
        b2_wait_u64.allocate(static_cast<std::size_t>(b) * 3U);
        b2_danger_u64.allocate(static_cast<std::size_t>(b) * 3U);

        actor_seat.allocate(static_cast<std::size_t>(b));
        prev_actor_seat.allocate(static_cast<std::size_t>(b));
        term_done.allocate(static_cast<std::size_t>(b));
        kyoku_done.allocate(static_cast<std::size_t>(b));
        term_rank4.allocate(static_cast<std::size_t>(b) * 4U);
        rewards4.allocate(static_cast<std::size_t>(b) * 4U);
        ds4_pts.allocate(static_cast<std::size_t>(b) * 4U);
        scores4.allocate(static_cast<std::size_t>(b) * 4U);

        step_call_opp.allocate(static_cast<std::size_t>(b));
        step_call_chosen.allocate(static_cast<std::size_t>(b));
        step_riichi_opp.allocate(static_cast<std::size_t>(b));
        step_riichi_ch.allocate(static_cast<std::size_t>(b));
        step_win_legal.allocate(static_cast<std::size_t>(b));
        step_win_chosen.allocate(static_cast<std::size_t>(b));
        step_ron.allocate(static_cast<std::size_t>(b));
        step_tsumo.allocate(static_cast<std::size_t>(b));
        is_terminated.allocate(static_cast<std::size_t>(b));

        scratch_desc.assign(static_cast<std::size_t>(b) * 125U * 16U, 0);
    }
};

// Pure Plackett-Luce RiichiDev / Arena utility vector (mean-zero, matched to Hydra3 --utility-mode arena)
// Matches hydra3_cpp/cuda/v72/common/v72_rl_ops.cu: (+90, +45, 0, -135) / 120 -> check exact values in spec!
// Note: Host emits exact final ranks (0..3) and raw score deltas; Python/JAX maps ranks -> exact u4!

class WorkPool {
public:
    explicit WorkPool(int n_threads) : n_(std::max(1, n_threads)), start_b_(n_), done_b_(n_) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int t = 1; t < n_; ++t) {
                workers_.emplace_back([this] {
                    while (true) {
                        start_b_.arrive_and_wait();
                        if (stop_.load(std::memory_order_acquire)) {
                            break;
                        }
                        run_loop();
                        done_b_.arrive_and_wait();
                    }
                });
            }
        }
    }

    ~WorkPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            start_b_.arrive_and_wait();
            for (auto& w : workers_) {
                w.join();
            }
        }
    }

    WorkPool(const WorkPool&) = delete;
    WorkPool& operator=(const WorkPool&) = delete;

    void parallel_for_dynamic(int total, int chunk, const std::function<void(int, int)>& fn) {
        if (n_ <= 1 || total <= chunk) {
            fn(0, total);
            return;
        }
        fn_ = &fn;
        total_ = total;
        chunk_ = std::max(1, chunk);
        next_.store(0, std::memory_order_relaxed);
        start_b_.arrive_and_wait();
        run_loop();
        done_b_.arrive_and_wait();
    }

    [[nodiscard]] int num_threads() const noexcept { return n_; }

private:
    void run_loop() {
        while (true) {
            const int lo = next_.fetch_add(chunk_, std::memory_order_relaxed);
            if (lo >= total_) {
                break;
            }
            const int hi = std::min(lo + chunk_, total_);
            (*fn_)(lo, hi);
        }
    }

    int n_ = 1;
    std::barrier<> start_b_;
    std::barrier<> done_b_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<int> next_{0};
    int total_ = 0;
    int chunk_ = 8;
    const std::function<void(int, int)>* fn_ = nullptr;
};

class MahCuTpuPool {
public:
    MahCuTpuPool(
        const std::string& tables_dir,
        int batch_per_cohort,
        int num_cohorts,
        int num_threads,
        u64 seed,
        int rank = 0,
        int tc_mult = 16
    )
        : batch_(batch_per_cohort),
          num_cohorts_(std::max(1, num_cohorts)),
          tc_mult_(tc_mult),
          base_seed_(seed),
          rank_(rank),
          pool_(num_threads > 0 ? num_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))) {
        std::string err;
        if (!load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error("Failed to load MahCu tables from " + tables_dir + ": " + err);
        }
        tables_ = table_set_.view;
        rules_ = RuleConfig::tenhou_houou();
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = true;
        ecfg_.crn_round_wall_key = true;
        meta_ = V72EncodeMeta{};

        states_.resize(static_cast<std::size_t>(num_cohorts_));
        seeds_.resize(static_cast<std::size_t>(num_cohorts_));
        deals_.resize(static_cast<std::size_t>(num_cohorts_));
        game_gen_.resize(static_cast<std::size_t>(num_cohorts_));
        bufs_.resize(static_cast<std::size_t>(num_cohorts_));

        for (int c = 0; c < num_cohorts_; ++c) {
            states_[c].resize(static_cast<std::size_t>(batch_));
            seeds_[c].resize(static_cast<std::size_t>(batch_));
            deals_[c].assign(static_cast<std::size_t>(batch_), 0U);
            game_gen_[c].assign(static_cast<std::size_t>(batch_), 0ULL);
            bufs_[c].init(batch_, tc_mult_);
        }
    }

    void reset_cohort(int cohort, bool encode_priv = true) {
        check_cohort(cohort);
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                gg[g] += 1ULL;
                sd[g] = derive_game_seed(base_seed_, rank_, cohort, g, gg[g]);
                dl[g] = 0U;
                reset_with_seed(tables_, st[g], sd[g], dl[g], ecfg_);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.step_call_opp.ptr[g] = 0U;
                bf.step_call_chosen.ptr[g] = 0U;
                bf.step_riichi_opp.ptr[g] = 0U;
                bf.step_riichi_ch.ptr[g] = 0U;
                bf.step_win_legal.ptr[g] = 0U;
                bf.step_win_chosen.ptr[g] = 0U;
                bf.step_ron.ptr[g] = 0U;
                bf.step_tsumo.ptr[g] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.term_rank4.ptr[g * 4 + p] = 0;
                    bf.rewards4.ptr[g * 4 + p] = 0.0F;
                    bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                }
                encode_game_into_scratch(cohort, g, encode_priv);
            }
        });
        compact_descriptors(cohort);
    }

    // Duplicate-deal quad reset for low-variance held-out evaluation (4 games per quad
    // share identical wall seed and crn_round_wall_key across seat rotations 0..3).
    void reset_eval_quads(int cohort, u64 eval_seed, u64 quad_offset, bool encode_priv = false) {
        check_cohort(cohort);
        if ((batch_ % 4) != 0) {
            throw std::invalid_argument("reset_eval_quads: batch_per_cohort must be a multiple of 4");
        }
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& bf = bufs_[cohort];

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                const u64 qid = quad_offset + static_cast<u64>(g / 4);
                sd[g] = splitmix64(eval_seed ^ splitmix64(qid + 1ULL));
                dl[g] = 0U;
                reset_with_seed(tables_, st[g], sd[g], dl[g], ecfg_);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.step_call_opp.ptr[g] = 0U;
                bf.step_call_chosen.ptr[g] = 0U;
                bf.step_riichi_opp.ptr[g] = 0U;
                bf.step_riichi_ch.ptr[g] = 0U;
                bf.step_win_legal.ptr[g] = 0U;
                bf.step_win_chosen.ptr[g] = 0U;
                bf.step_ron.ptr[g] = 0U;
                bf.step_tsumo.ptr[g] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.term_rank4.ptr[g * 4 + p] = 0;
                    bf.rewards4.ptr[g * 4 + p] = 0.0F;
                    bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                }
                encode_game_into_scratch(cohort, g, encode_priv);
            }
        });
        compact_descriptors(cohort);
    }

    // Step all games in `cohort` using external action IDs (0..124) in `actions_ext[batch_]`,
    // recording terminal/kyoku outcomes and combat style telemetry BEFORE auto-reset.
    int step_and_encode(int cohort, const i32* actions_ext, bool encode_priv = true, bool auto_reset = true) {
        check_cohort(cohort);
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                State& s = st[g];
                // Keep already-terminated games frozen cleanly when auto_reset=false (eval/forks)
                if (s.terminated) {
                    bf.term_done.ptr[g] = 0U;
                    bf.kyoku_done.ptr[g] = 0U;
                    bf.is_terminated.ptr[g] = 1U;
                    bf.step_call_opp.ptr[g] = 0U;
                    bf.step_call_chosen.ptr[g] = 0U;
                    bf.step_riichi_opp.ptr[g] = 0U;
                    bf.step_riichi_ch.ptr[g] = 0U;
                    bf.step_win_legal.ptr[g] = 0U;
                    bf.step_win_chosen.ptr[g] = 0U;
                    bf.step_ron.ptr[g] = 0U;
                    bf.step_tsumo.ptr[g] = 0U;
                    bf.legal_counts.ptr[g] = 0;
                    std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
                    for (int p = 0; p < 4; ++p) {
                        bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                    }
                    continue;
                }

                // Inspect pre-step legal descriptors in scratch_desc for exact opportunity counts
                const int pre_lc = bf.legal_counts.ptr[g];
                const i8* pre_d = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
                bool has_call = false;
                bool has_riichi = false;
                bool has_win = false;
                for (int i = 0; i < pre_lc; ++i) {
                    const int knd = static_cast<int>(pre_d[i * 16 + 1]);
                    if (knd >= 4 && knd <= 6) {  // Chi=4, Pon=5, OpenKan=6
                        has_call = true;
                    } else if (knd == 3) {       // RiichiDiscard=3
                        has_riichi = true;
                    } else if (knd == 9 || knd == 10) {  // Ron=9, Tsumo=10
                        has_win = true;
                    }
                }

                const int pre_actor = static_cast<int>(s.current_player);
                const int pre_round = static_cast<int>(s.round.round);
                const int pre_honba = static_cast<int>(s.round.honba);
                int pre_scores[4];
                for (int p = 0; p < 4; ++p) {
                    pre_scores[p] = s.round.score[p];
                }

                const int act = actions_ext[g];
                bf.step_call_opp.ptr[g] = has_call ? 1U : 0U;
                bf.step_call_chosen.ptr[g] =
                    (is_chi_action(act) || act == kActionPon || act == kActionPonRed || act == kActionOpenKan) ? 1U : 0U;
                bf.step_riichi_opp.ptr[g] = has_riichi ? 1U : 0U;
                bf.step_riichi_ch.ptr[g] = (is_fused_riichi_action(act) || act == kActionRiichi) ? 1U : 0U;
                bf.step_win_legal.ptr[g] = has_win ? 1U : 0U;
                bf.step_win_chosen.ptr[g] = (act == kActionRon || act == kActionTsumo) ? 1U : 0U;
                bf.step_ron.ptr[g] = (act == kActionRon) ? 1U : 0U;
                bf.step_tsumo.ptr[g] = (act == kActionTsumo) ? 1U : 0U;

                step_with_seed(tables_, s, act, sd[g], dl[g], ecfg_);

                const bool td = s.terminated;
                const bool kd = td || (static_cast<int>(s.round.round) != pre_round) ||
                    (static_cast<int>(s.round.honba) != pre_honba);

                bf.prev_actor_seat.ptr[g] = pre_actor;
                bf.term_done.ptr[g] = td ? 1U : 0U;
                bf.kyoku_done.ptr[g] = kd ? 1U : 0U;

                for (int p = 0; p < 4; ++p) {
                    bf.ds4_pts.ptr[g * 4 + p] = static_cast<float>(s.round.score[p] - pre_scores[p]) * 0.01F;
                }

                if (td) {
                    int order[4];
                    rank_order(s.round, order);
                    for (int r = 0; r < 4; ++r) {
                        bf.term_rank4.ptr[g * 4 + order[r]] = static_cast<i8>(r);
                    }
                    if (auto_reset) {
                        gg[g] += 1ULL;
                        sd[g] = derive_game_seed(base_seed_, rank_, cohort, g, gg[g]);
                        dl[g] = 0U;
                        reset_with_seed(tables_, s, sd[g], dl[g], ecfg_);
                        bf.is_terminated.ptr[g] = 0U;
                    } else {
                        bf.is_terminated.ptr[g] = 1U;
                    }
                } else {
                    bf.is_terminated.ptr[g] = 0U;
                    for (int p = 0; p < 4; ++p) {
                        bf.term_rank4.ptr[g * 4 + p] = 0;
                    }
                }

                if (!s.terminated) {
                    encode_game_into_scratch(cohort, g, encode_priv);
                } else {
                    bf.legal_counts.ptr[g] = 0;
                    std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
                    for (int p = 0; p < 4; ++p) {
                        bf.scores4.ptr[g * 4 + p] = s.round.score[p];
                    }
                }
            }
        });

        compact_descriptors(cohort);
        return bf.actual_tc;
    }

    // Encode only privileged + belief targets for the current state (used when rolling out with
    // encode_priv=false on low-vCPU containers and filling priv/belief asynchronously later).
    void encode_priv_only(int cohort) {
        check_cohort(cohort);
        auto& st = states_[cohort];
        auto& bf = bufs_[cohort];
        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                encode_priv_extra_v72(
                    tables_,
                    st[g],
                    bf.priv_extra.ptr + static_cast<std::size_t>(g) * 39U * 8U,
                    bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U,
                    bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U,
                    bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U,
                    &rules_
                );
            }
        });
    }

    // Commit-E P0.1 Cross-Kyoku CRN Fork Clone:
    // Copies `num_pairs` source games from `src_cohort` into `dst_cohort` as paired lanes
    // `(2*p, 2*p+1)` sharing the EXACT SAME fresh continuation seed so future kyoku walls match!
    void clone_crn_pairs(int src_cohort, int dst_cohort, const i32* src_indices, int num_pairs, u64 pair_seed_base) {
        check_cohort(src_cohort);
        check_cohort(dst_cohort);
        if (num_pairs * 2 > batch_) {
            throw std::invalid_argument("clone_crn_pairs: 2*num_pairs exceeds batch_per_cohort");
        }
        auto& sst = states_[src_cohort];
        auto& sdl = deals_[src_cohort];
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            for (int p = lo; p < hi; ++p) {
                const int sg = src_indices[p];
                const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(p));
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                dst[d0] = sst[sg];
                dst[d1] = sst[sg];
                dsd[d0] = pseed;
                dsd[d1] = pseed;
                ddl[d0] = sdl[sg];
                ddl[d1] = sdl[sg];
                encode_game_into_scratch(dst_cohort, d0, false);
                encode_game_into_scratch(dst_cohort, d1, false);
            }
        });
        // Zero unused lanes if 2*num_pairs < batch_
        auto& bf = bufs_[dst_cohort];
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            bf.is_terminated.ptr[g] = 1U;
            dst[g].terminated = true;
        }
        compact_descriptors(dst_cohort);
    }

    // Rollout-wide multi-wave fork snapshot staging (Commit B + E):
    // Captures `count` live game states from `src_cohort` into staging slots
    // `[dst_offset, dst_offset + count)` across multiple rollout ticks, then
    // materializes ALL saved pairs into `dst_cohort` with fresh identical pair seeds.
    void save_fork_snaps(int src_cohort, const i32* src_indices, int dst_offset, int count) {
        check_cohort(src_cohort);
        const std::size_t need = static_cast<std::size_t>(dst_offset + count);
        if (fork_snaps_.size() < need) {
            fork_snaps_.resize(need);
            fork_snap_deals_.resize(need);
        }
        const auto& sst = states_[src_cohort];
        const auto& sdl = deals_[src_cohort];
        for (int i = 0; i < count; ++i) {
            const int sg = src_indices[i];
            fork_snaps_[static_cast<std::size_t>(dst_offset + i)] = sst[sg];
            fork_snap_deals_[static_cast<std::size_t>(dst_offset + i)] = sdl[sg];
        }
    }

    void materialize_crn_forks(
        int dst_cohort,
        int num_pairs,
        u64 pair_seed_base,
        bool encode_priv = true,
        int src_pair_offset = 0
    ) {
        check_cohort(dst_cohort);
        if (src_pair_offset < 0 || num_pairs < 0 || num_pairs * 2 > batch_ ||
            static_cast<int>(fork_snaps_.size()) < src_pair_offset + num_pairs) {
            throw std::invalid_argument("materialize_crn_forks: invalid num_pairs or src_pair_offset");
        }
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            for (int p = lo; p < hi; ++p) {
                const int src_p = src_pair_offset + p;
                const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(src_p));
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                dst[d0] = fork_snaps_[static_cast<std::size_t>(src_p)];
                dst[d1] = fork_snaps_[static_cast<std::size_t>(src_p)];
                dsd[d0] = pseed;
                dsd[d1] = pseed;
                ddl[d0] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
                ddl[d1] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
                bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.term_done.ptr[d0] = 0U;
                bf.term_done.ptr[d1] = 0U;
                bf.kyoku_done.ptr[d0] = 0U;
                bf.kyoku_done.ptr[d1] = 0U;
                encode_game_into_scratch(dst_cohort, d0, encode_priv);
                encode_game_into_scratch(dst_cohort, d1, encode_priv);
            }
        });
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            bf.is_terminated.ptr[g] = 1U;
            dst[g].terminated = true;
        }
        compact_descriptors(dst_cohort);
    }

    // Wave-8 Host-side maj/min partition pack (AVX-512 memcpy in ~30us vs 235us/step TPU gather_fusion!).
    // Partitions cohort games into contiguous pre-padded [b_maj, ...] and [b_min, ...] slabs with both
    // [39, 96] and 128-aligned [39, 128] tokens + dense [32, 16] desc_bk + zero-scatter `inv_slot [B]`.
    bool pack_partitioned_step(int cohort, const u8* use_minor, int b_maj, int b_min) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& pt = bf.part;
        pt.ensure(batch_, b_maj, b_min);

        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            const u8 is_min = (use_minor[g] != 0U) ? 1U : 0U;
            pt.use_minor_u8.ptr[g] = is_min;
            if (is_min == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    pt.maj_idx.ptr[j] = g;
                    pt.inv_slot.ptr[g] = j;
                } else {
                    pt.inv_slot.ptr[g] = 0;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    pt.min_idx.ptr[j] = g;
                    pt.inv_slot.ptr[g] = j;
                } else {
                    pt.inv_slot.ptr[g] = 0;
                }
            }
        }
        for (int j = n_maj; j < b_maj; ++j) {
            pt.maj_idx.ptr[j] = batch_;
        }
        for (int j = n_min; j < b_min; ++j) {
            pt.min_idx.ptr[j] = batch_;
        }
        pt.n_maj = n_maj;
        pt.n_min = n_min;
        pt.fits = (n_maj <= b_maj) && (n_min <= b_min);

        const int total_slots = b_maj + b_min;
        pool_.parallel_for_dynamic(total_slots, 16, [&](int lo, int hi) {
            for (int slot = lo; slot < hi; ++slot) {
                if (slot < b_maj) {
                    const int j = slot;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (j < n_maj) {
                        const std::size_t gu = static_cast<std::size_t>(pt.maj_idx.ptr[j]);
                        std::memcpy(pt.maj_tok_u16.ptr + ju * 39U * 96U, bf.tok_pub.ptr + gu * 39U * 96U, 39U * 96U * sizeof(u16));
                        std::memcpy(pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U, bf.tok_pub_pad128.ptr + gu * 39U * 128U, 39U * 128U * sizeof(u16));
                        std::memcpy(pt.maj_events_u32.ptr + ju * 72U, bf.events_u32.ptr + gu * 72U, 72U * sizeof(u32));
                        pt.maj_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(pt.maj_desc_bk.ptr + ju * 32U * 16U, bf.desc_bk.ptr + gu * 32U * 16U, 32U * 16U);
                        pt.maj_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.maj_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        std::memset(pt.maj_tok_u16.ptr + ju * 39U * 96U, 0, 39U * 96U * sizeof(u16));
                        std::memset(pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U, 0, 39U * 128U * sizeof(u16));
                        std::memset(pt.maj_events_u32.ptr + ju * 72U, 0, 72U * sizeof(u32));
                        pt.maj_event_lens.ptr[j] = 0;
                        std::memset(pt.maj_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                        pt.maj_legal_counts.ptr[j] = 0;
                        pt.maj_cand_offsets.ptr[j] = 0;
                    }
                } else {
                    const int j = slot - b_maj;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (j < n_min) {
                        const std::size_t gu = static_cast<std::size_t>(pt.min_idx.ptr[j]);
                        std::memcpy(pt.min_tok_u16.ptr + ju * 39U * 96U, bf.tok_pub.ptr + gu * 39U * 96U, 39U * 96U * sizeof(u16));
                        std::memcpy(pt.min_tok_pad128_u16.ptr + ju * 39U * 128U, bf.tok_pub_pad128.ptr + gu * 39U * 128U, 39U * 128U * sizeof(u16));
                        std::memcpy(pt.min_events_u32.ptr + ju * 72U, bf.events_u32.ptr + gu * 72U, 72U * sizeof(u32));
                        pt.min_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(pt.min_desc_bk.ptr + ju * 32U * 16U, bf.desc_bk.ptr + gu * 32U * 16U, 32U * 16U);
                        pt.min_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.min_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        std::memset(pt.min_tok_u16.ptr + ju * 39U * 96U, 0, 39U * 96U * sizeof(u16));
                        std::memset(pt.min_tok_pad128_u16.ptr + ju * 39U * 128U, 0, 39U * 128U * sizeof(u16));
                        std::memset(pt.min_events_u32.ptr + ju * 72U, 0, 72U * sizeof(u32));
                        pt.min_event_lens.ptr[j] = 0;
                        std::memset(pt.min_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                        pt.min_legal_counts.ptr[j] = 0;
                        pt.min_cand_offsets.ptr[j] = 0;
                    }
                }
            }
        });
        return pt.fits;
    }

    CohortBuffers& buffers(int cohort) {
        check_cohort(cohort);
        return bufs_[cohort];
    }

    const State& state(int cohort, int g) const {
        return states_[cohort][g];
    }

    const Tables& tables() const noexcept { return tables_; }
    const RuleConfig& rules() const noexcept { return rules_; }
    const V72EncodeMeta& meta() const noexcept { return meta_; }
    int batch_per_cohort() const noexcept { return batch_; }
    int num_cohorts() const noexcept { return num_cohorts_; }
    int num_threads() const noexcept { return pool_.num_threads(); }

private:
    void check_cohort(int c) const {
        if (c < 0 || c >= num_cohorts_) {
            throw std::out_of_range("Invalid cohort index");
        }
    }

    void encode_game_into_scratch(int cohort, int g, bool encode_priv) noexcept {
        const State& s = states_[cohort][g];
        auto& bf = bufs_[cohort];

        bf.actor_seat.ptr[g] = static_cast<i32>(s.current_player);
        for (int p = 0; p < 4; ++p) {
            bf.scores4.ptr[g * 4 + p] = s.round.score[p];
        }

        ShantenOutV71 sh{};
        u16* pub_dst = bf.tok_pub.ptr + static_cast<std::size_t>(g) * 39U * 96U;
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            false,
            pub_dst,
            &sh
        );
        // Wave-8: mirror public tokens into 128-aligned [B, 39, 128] slab (cols 96..127 stay 0)
        u16* pad_dst = bf.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
        for (int r = 0; r < 39; ++r) {
            std::memcpy(
                pad_dst + static_cast<std::size_t>(r) * 128U,
                pub_dst + static_cast<std::size_t>(r) * 96U,
                96U * sizeof(u16)
            );
        }

        if (encode_priv) {
            encode_priv_extra_v72(
                tables_,
                s,
                bf.priv_extra.ptr + static_cast<std::size_t>(g) * 39U * 8U,
                bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U,
                bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U,
                bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U,
                &rules_
            );
        }

        u32* ev_dst = bf.events_u32.ptr + static_cast<std::size_t>(g) * 72U;
        PublicEventV72 ev_tmp[kMaxEventsV72];
        const int ev_len = encode_public_events_v72(s, ev_tmp);
        bf.event_lens.ptr[g] = ev_len;
        for (int i = 0; i < ev_len; ++i) {
            u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
            ev_dst[i] = bits;
        }
        for (int i = ev_len; i < kMaxEventsV72; ++i) {
            ev_dst[i] = 0U;
        }

        i8* d_tmp = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
        const int lc = encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
        bf.legal_counts.ptr[g] = lc;
        // Wave-8: populate dense [B, 32, 16] desc_bk directly in parallel (zero TPU gather_fusion.9!)
        const int lc_copy = std::min(std::max(lc, 0), 32);
        i8* bk_dst = bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U;
        if (lc_copy > 0) {
            std::memcpy(bk_dst, d_tmp, static_cast<std::size_t>(lc_copy) * 16U);
        }
        if (lc_copy < 32) {
            std::memset(
                bk_dst + static_cast<std::size_t>(lc_copy) * 16U,
                0,
                static_cast<std::size_t>(32 - lc_copy) * 16U
            );
        }
    }

    void compact_descriptors(int cohort) noexcept {
        auto& bf = bufs_[cohort];
        int running = 0;
        int overflows = 0;
        for (int g = 0; g < batch_; ++g) {
            bf.cand_offsets.ptr[g] = running;
            const int lc = bf.legal_counts.ptr[g];
            if (running + lc <= bf.max_tc) {
                const i8* src_d = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
                std::memcpy(
                    bf.desc_compact.ptr + static_cast<std::size_t>(running) * 16U,
                    src_d,
                    static_cast<std::size_t>(lc) * 16U
                );
                for (int i = 0; i < lc; ++i) {
                    bf.cand_action_id.ptr[running + i] = static_cast<u8>(src_d[i * 16]);
                    bf.cand_game_id.ptr[running + i] = g;
                }
            } else {
                ++overflows;
            }
            running += lc;
        }
        bf.actual_tc = running;
        bf.overflow_count = overflows;

        // Pad tail slots to sentinel game_id = batch_ (masked out by segment_max/sum on TPU!)
        const int filled = std::min(running, bf.max_tc);
        if (filled < bf.max_tc) {
            const std::size_t rem = static_cast<std::size_t>(bf.max_tc - filled);
            std::memset(bf.desc_compact.ptr + static_cast<std::size_t>(filled) * 16U, 0, rem * 16U);
            std::memset(bf.cand_action_id.ptr + static_cast<std::size_t>(filled), 0, rem);
            for (int i = filled; i < bf.max_tc; ++i) {
                bf.cand_game_id.ptr[i] = batch_;
            }
        }
    }

    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    V72EncodeMeta meta_;
    int batch_ = 0;
    int num_cohorts_ = 2;
    int tc_mult_ = 16;
    u64 base_seed_ = 1ULL;
    int rank_ = 0;
    WorkPool pool_;

    std::vector<std::vector<State>> states_;
    std::vector<std::vector<u64>> seeds_;
    std::vector<std::vector<u32>> deals_;
    std::vector<std::vector<u64>> game_gen_;
    std::vector<CohortBuffers> bufs_;
    std::vector<State> fork_snaps_;
    std::vector<u32> fork_snap_deals_;
};

}  // namespace hydra3::tpu_host
