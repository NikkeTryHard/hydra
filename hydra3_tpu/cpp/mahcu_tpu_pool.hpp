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
#include <limits>
#include <memory>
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

inline u64 derive_game_seed(
    u64 base_seed,
    int rank,
    int cohort,
    int game_idx,
    u64 gen_idx
) noexcept {
    const u64 k = (static_cast<u64>(rank) << 48U) ^ (static_cast<u64>(cohort) << 40U) ^
        (static_cast<u64>(game_idx) << 16U) ^ gen_idx;
    return splitmix64(base_seed ^ splitmix64(k));
}

template <typename T>
struct AlignedSlab {
    T* ptr = nullptr;
    std::size_t count = 0;

    AlignedSlab() = default;

    explicit AlignedSlab(std::size_t n) {
        allocate(n);
    }

    ~AlignedSlab() {
        reset();
    }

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

inline std::size_t align128_u32(std::size_t n) noexcept {
    return ((n + 127U) / 128U) * 128U;
}

struct SliceU32 {
    std::size_t start = 0;
    std::size_t end = 0;
};

struct FlatPartLayout {
    int b_maj = 0;
    int b_min = 0;
    SliceU32 maj_tok_u16;
    SliceU32 min_tok_u16;
    SliceU32 maj_ev_u32;
    SliceU32 min_ev_u32;
    SliceU32 maj_desc_bk_i8;
    SliceU32 min_desc_bk_i8;
    SliceU32 meta_i32;
    std::size_t total_words = 0;
};

inline FlatPartLayout compute_flat_part_layout(int b_maj, int b_min) {
    if (b_maj < 0 || b_min < 0) {
        throw std::invalid_argument("flat_part_slices: b_maj and b_min must be non-negative");
    }
    FlatPartLayout L{};
    L.b_maj = b_maj;
    L.b_min = b_min;
    const std::size_t bm = static_cast<std::size_t>(b_maj);
    const std::size_t bn = static_cast<std::size_t>(b_min);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    L.maj_tok_u16 = take(bm * 39U * 64U);
    L.min_tok_u16 = take(bn * 39U * 64U);
    L.maj_ev_u32 = take(bm * 72U);
    L.min_ev_u32 = take(bn * 72U);
    L.maj_desc_bk_i8 = take(bm * 32U * 4U);
    L.min_desc_bk_i8 = take(bn * 32U * 4U);
    L.meta_i32 = take(2U * bm + 2U * bn);
    L.total_words = cur;
    return L;
}

struct FlatRawKLayout {
    int k_steps = 0;
    int bc = 0;
    SliceU32 tok_pub_pad128_u16;
    SliceU32 priv_extra_u16;
    SliceU32 events_u32;
    SliceU32 event_lens;
    SliceU32 desc_bk;
    SliceU32 legal_counts;
    SliceU32 b1_cd1_u8;
    SliceU32 b2_wait_u32;
    SliceU32 b2_danger_u32;
    SliceU32 actor_seat;
    std::size_t total_words = 0;
};

inline FlatRawKLayout compute_flat_raw_k_layout(int k_steps, int bc) {
    if (k_steps <= 0 || bc <= 0) {
        throw std::invalid_argument("flat_raw_k_slices: K and Bc must be positive");
    }
    FlatRawKLayout L{};
    L.k_steps = k_steps;
    L.bc = bc;
    const std::size_t M = static_cast<std::size_t>(k_steps) * static_cast<std::size_t>(bc);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    L.tok_pub_pad128_u16 = take(M * 39U * 64U);
    L.priv_extra_u16 = take(M * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2));
    L.events_u32 = take(M * 72U);
    L.event_lens = take(M);
    L.desc_bk = take(M * 32U * 4U);
    L.legal_counts = take(M);
    L.b1_cd1_u8 = take(M * 37U);
    L.b2_wait_u32 = take(M * 6U);
    L.b2_danger_u32 = take(M * 6U);
    L.actor_seat = take(M);
    L.total_words = cur;
    return L;
}

struct FlatPartBuffer {
    FlatPartLayout layout{};
    AlignedSlab<u32> flat_u32;
    AlignedSlab<i32> maj_gids;
    AlignedSlab<i32> min_gids;
    int dirty_maj = 0;
    int dirty_min = 0;
    int last_n_maj = 0;
    int last_n_min = 0;
    int last_n_alive = 0;
    bool last_overflow = false;

    void init(int b_maj, int b_min) {
        layout = compute_flat_part_layout(b_maj, b_min);
        flat_u32.allocate(layout.total_words);
        maj_gids.allocate(static_cast<std::size_t>(b_maj));
        min_gids.allocate(static_cast<std::size_t>(b_min));
        dirty_maj = 0;
        dirty_min = 0;
        last_n_maj = 0;
        last_n_min = 0;
        last_n_alive = 0;
        last_overflow = false;
    }
};

struct RawKFlatBuffer {
    FlatRawKLayout layout{};
    AlignedSlab<u32> flat_u32;

    void ensure(int k_steps, int bc) {
        if (layout.k_steps == k_steps && layout.bc == bc && flat_u32.ptr != nullptr) {
            return;
        }
        layout = compute_flat_raw_k_layout(k_steps, bc);
        flat_u32.allocate(layout.total_words);
    }
};

struct CohortBuffers {
    int batch = 0;
    int max_tc = 0;
    int actual_tc = 0;
    int overflow_count = 0;

    // 4 KiB-aligned slabs for zero-copy nanobind ndarray views & fast PCIe DMA
    AlignedSlab<u16> tok_pub;  // [B, 39, 112] BF16 raw uint16 bits
    AlignedSlab<u16>
        tok_pub_pad128;  // [B, 39, 128] BF16 raw uint16 bits (cols 112..127 = 0, zero PJRT transpose!)
    AlignedSlab<u16> priv_extra;  // [B, 39, 16]  BF16 raw uint16 bits
    AlignedSlab<u32> events_u32;  // [B, 72]
    AlignedSlab<i32> event_lens;  // [B]
    AlignedSlab<i8> desc_compact;  // [max_tc, 16]
    AlignedSlab<i8> desc_bk;  // [B, 32, 16] dense per-game descriptors (zero TPU gather_fusion.9!)
    AlignedSlab<i32>
        cand_action_id_bk;  // [B, 32] dense per-game external action IDs (-1 for padded slots)
    AlignedSlab<i32> cand_game_id;  // [max_tc] (padded slots = B sentinel)
    AlignedSlab<u8> cand_action_id;  // [max_tc] (0..124 external action id)
    AlignedSlab<i32> cand_offsets;  // [B]
    AlignedSlab<i32> legal_counts;  // [B]
    AlignedSlab<u8> b1_cd1_u8;  // [B, 4, 37]
    AlignedSlab<u64> b2_wait_u64;  // [B, 3]
    AlignedSlab<u64> b2_danger_u64;  // [B, 3]

    // Per-step metadata & rewards (computed before auto-reset!)
    AlignedSlab<i32> actor_seat;  // [B] seat taking the NEW observation's action
    AlignedSlab<i32> prev_actor_seat;  // [B] seat that took the action just stepped
    AlignedSlab<u8> term_done;  // [B] 1 if hanchan ended on step
    AlignedSlab<u8> kyoku_done;  // [B] 1 if kyoku ended on step
    AlignedSlab<i8> term_rank4;  // [B, 4] final placement 0..3 per abs seat when term_done=1
    AlignedSlab<float> rewards4;  // [B, 4] terminal placement utility (arena PL) per abs seat
    AlignedSlab<float>
        ds4_pts;  // [B, 4] round score delta in raw 100-pt MahCu units per abs seat (* SCORE_UNIT_PTS=100.0 in Python)
    AlignedSlab<i32> scores4;  // [B, 4] raw score (in 100-pt units) of current state
    AlignedSlab<u64>
        game_wall_seed;  // [B] active hanchan wall seed (shared across CRN quad when crn_group==4)
    AlignedSlab<i32> quad_gen;  // [B] low 31-bit per-lane hanchan counter (matches across CRN quad)
    AlignedSlab<i32> round_key;  // [B] (round << 8) | min(honba, 255)
    AlignedSlab<i32> round_dealer;  // [B] current kyoku dealer seat (0..3)
    AlignedSlab<i32> init_dealer;  // [B] initial East-1 dealer seat (0..3, init_wind[d]==0)
    AlignedSlab<i32> kyotaku;  // [B] current riichi sticks on table

    // Per-step combat & style telemetry (exact parity with clearml_v72_tailer.py!)
    AlignedSlab<u8>
        step_call_opp;  // [B] 1 if any meld call (chi/pon/open-kan) was legal before step
    AlignedSlab<u8> step_call_chosen;  // [B] 1 if actor chose chi/pon/open-kan
    AlignedSlab<u8> step_riichi_opp;  // [B] 1 if riichi was legal before step
    AlignedSlab<u8> step_riichi_ch;  // [B] 1 if actor chose riichi
    AlignedSlab<u8> step_win_legal;  // [B] 1 if ron or tsumo was legal before step
    AlignedSlab<u8> step_win_chosen;  // [B] 1 if actor chose ron or tsumo
    AlignedSlab<u8> step_ron;  // [B] 1 if actor chose ron (deal-in by discarder)
    AlignedSlab<u8> step_tsumo;  // [B] 1 if actor chose tsumo
    AlignedSlab<u8> is_terminated;  // [B] 1 if lane is currently terminated (when auto_reset=false)
    AlignedSlab<u8> dead_cleared;  // [B] 1 once post-termination one-shot step flags are zeroed
    AlignedSlab<u8>
        fork_frozen;  // [B] 1 if lane froze on kyoku_done/term_done when stop_at_kyoku=true
    AlignedSlab<u8>
        call_opp_u8;  // [B] 1 if current state has legal chi/pon/open-kan (zero Python scan!)
    AlignedSlab<u8> riichi_opp_u8;  // [B] 1 if current state has legal riichi
    AlignedSlab<u8> win_opp_u8;  // [B] 1 if current state has legal ron/tsumo
    // Per-step cohort scalar sums: [call_opp, call_ch, riichi_opp, riichi_ch, win_leg, win_ch, ron, tsumo, kyoku, term]
    AlignedSlab<u32> step_stats_u32;  // [10]

    // Per-game scratch for parallel encode -> prefix-sum compact scatter
    std::vector<i8> scratch_desc;  // [B * 125 * 16]

    // Wave-8.5C reusable flat 1D u32 partition buffers keyed by (b_maj, b_min) (zero realloc on eval tail switch!)
    std::vector<std::unique_ptr<FlatPartBuffer>> flat_part_cache;

    FlatPartBuffer& get_flat_part_buf(int b_maj, int b_min) {
        for (auto& entry : flat_part_cache) {
            if (entry->layout.b_maj == b_maj && entry->layout.b_min == b_min) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(b_maj, b_min);
        FlatPartBuffer& ref = *buf;
        flat_part_cache.push_back(std::move(buf));
        return ref;
    }

    // Wave-8 lazily allocated host maj/min partition slabs (eliminates TPU gather_fusion.{38..42}!)
    struct PartitionBuffers {
        int b_maj = 0;
        int b_min = 0;
        int n_maj = 0;
        int n_min = 0;
        bool fits = true;

        AlignedSlab<u16> maj_tok_u16;  // [b_maj, 39, 112]
        AlignedSlab<u16> maj_tok_pad128_u16;  // [b_maj, 39, 128]
        AlignedSlab<u32> maj_events_u32;  // [b_maj, 72]
        AlignedSlab<i32> maj_event_lens;  // [b_maj]
        AlignedSlab<i8> maj_desc_bk;  // [b_maj, 32, 16]
        AlignedSlab<i32> maj_legal_counts;  // [b_maj]
        AlignedSlab<i32> maj_cand_offsets;  // [b_maj]
        AlignedSlab<i32> maj_idx;  // [b_maj] (game id in 0..B-1, or B sentinel)

        AlignedSlab<u16> min_tok_u16;  // [b_min, 39, 112]
        AlignedSlab<u16> min_tok_pad128_u16;  // [b_min, 39, 128]
        AlignedSlab<u32> min_events_u32;  // [b_min, 72]
        AlignedSlab<i32> min_event_lens;  // [b_min]
        AlignedSlab<i8> min_desc_bk;  // [b_min, 32, 16]
        AlignedSlab<i32> min_legal_counts;  // [b_min]
        AlignedSlab<i32> min_cand_offsets;  // [b_min]
        AlignedSlab<i32> min_idx;  // [b_min] (game id in 0..B-1, or B sentinel)

        AlignedSlab<i32> inv_slot;  // [B] slot in maj (!use_minor) or min (use_minor)
        AlignedSlab<u8> use_minor_u8;  // [B] exact 0/1 partition mask

        void ensure(int b_total, int bm, int bn) {
            if (bm < 0 || bn < 0) {
                throw std::invalid_argument(
                    "pack_partitioned_step: b_maj and b_min must be non-negative"
                );
            }
            if (b_maj == bm && b_min == bn && static_cast<int>(inv_slot.count) == b_total) {
                return;
            }
            b_maj = bm;
            b_min = bn;
            maj_tok_u16.allocate(
                static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
            maj_tok_pad128_u16.allocate(static_cast<std::size_t>(bm) * 39U * 128U);
            maj_events_u32.allocate(static_cast<std::size_t>(bm) * 72U);
            maj_event_lens.allocate(static_cast<std::size_t>(bm));
            maj_desc_bk.allocate(static_cast<std::size_t>(bm) * 32U * 16U);
            maj_legal_counts.allocate(static_cast<std::size_t>(bm));
            maj_cand_offsets.allocate(static_cast<std::size_t>(bm));
            maj_idx.allocate(static_cast<std::size_t>(bm));

            min_tok_u16.allocate(
                static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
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
        tok_pub.allocate(
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kTpuTokenFloatsV72)
        );
        tok_pub_pad128.allocate(static_cast<std::size_t>(b) * 39U * 128U);
        priv_extra.allocate(
            static_cast<std::size_t>(b) *
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        events_u32.allocate(static_cast<std::size_t>(b) * 72U);
        event_lens.allocate(static_cast<std::size_t>(b));
        desc_compact.allocate(static_cast<std::size_t>(max_tc) * 16U);
        desc_bk.allocate(static_cast<std::size_t>(b) * 32U * 16U);
        cand_action_id_bk.allocate(static_cast<std::size_t>(b) * 32U);
        std::fill_n(cand_action_id_bk.ptr, static_cast<std::size_t>(b) * 32U, -1);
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
        game_wall_seed.allocate(static_cast<std::size_t>(b));
        quad_gen.allocate(static_cast<std::size_t>(b));
        round_key.allocate(static_cast<std::size_t>(b));
        round_dealer.allocate(static_cast<std::size_t>(b));
        init_dealer.allocate(static_cast<std::size_t>(b));
        kyotaku.allocate(static_cast<std::size_t>(b));

        step_call_opp.allocate(static_cast<std::size_t>(b));
        step_call_chosen.allocate(static_cast<std::size_t>(b));
        step_riichi_opp.allocate(static_cast<std::size_t>(b));
        step_riichi_ch.allocate(static_cast<std::size_t>(b));
        step_win_legal.allocate(static_cast<std::size_t>(b));
        step_win_chosen.allocate(static_cast<std::size_t>(b));
        step_ron.allocate(static_cast<std::size_t>(b));
        step_tsumo.allocate(static_cast<std::size_t>(b));
        is_terminated.allocate(static_cast<std::size_t>(b));
        dead_cleared.allocate(static_cast<std::size_t>(b));
        fork_frozen.allocate(static_cast<std::size_t>(b));
        call_opp_u8.allocate(static_cast<std::size_t>(b));
        riichi_opp_u8.allocate(static_cast<std::size_t>(b));
        win_opp_u8.allocate(static_cast<std::size_t>(b));
        step_stats_u32.allocate(10U);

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

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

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
        int tc_mult = 16,
        bool privq_factorization_a = false,
        int crn_group = 1
    )
        : batch_(validate_positive("batch_per_cohort", batch_per_cohort)),
          num_cohorts_(validate_positive("num_cohorts", num_cohorts)),
          tc_mult_(validate_positive("tc_mult", tc_mult)),
          base_seed_(seed),
          rank_(rank),
          crn_group_(crn_group),
          pool_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ) {
        if (static_cast<std::int64_t>(batch_) * static_cast<std::int64_t>(tc_mult_) >
            static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("MahCuTpuPool: batch_per_cohort * tc_mult overflows int");
        }
        if (crn_group_ != 1 && crn_group_ != 4) {
            throw std::invalid_argument("MahCuTpuPool: crn_group must be 1 or 4");
        }
        if (crn_group_ == 4 && (batch_ % 4) != 0) {
            throw std::invalid_argument(
                "MahCuTpuPool: crn_group=4 requires batch_per_cohort divisible by 4"
            );
        }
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
        meta_.privq_factorization_a = privq_factorization_a;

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

    void reset_cohort(int cohort, bool encode_priv = true, bool skip_compact = false) {
        check_cohort(cohort);
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                reset_lane_crn(cohort, g, st[g], sd[g], dl[g], gg[g]);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                bf.fork_frozen.ptr[g] = 0U;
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
                chunk_tc += bf.legal_counts.ptr[g];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Duplicate-deal quad reset for low-variance held-out evaluation (4 games per quad
    // share identical wall seed and crn_round_wall_key across seat rotations 0..3).
    // Exact 1:1 CUDA eval_quad_seed parity (v72_eval_stats.hpp:16-25) with ADR-V72-038 indep_dir_seeds.
    void reset_eval_quads(
        int cohort,
        u64 eval_seed,
        u64 quad_offset,
        bool encode_priv = false,
        bool skip_compact = false,
        bool swap_seats = false,
        bool indep_dir_seeds = true
    ) {
        check_cohort(cohort);
        if ((batch_ % 4) != 0) {
            throw std::invalid_argument(
                "reset_eval_quads: batch_per_cohort must be a multiple of 4"
            );
        }
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& bf = bufs_[cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::atomic<int> total_tc{0};
        const u64 dir_salt =
            (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
        const u64 base_mixed = mix_u64(eval_seed ^ dir_salt);

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                const int quad_1based = static_cast<int>(quad_offset + static_cast<u64>(g / 4)) + 1;
                sd[g] = lane_seed(base_mixed, quad_1based);
                dl[g] = 0U;
                reset_with_seed(tables_, st[g], sd[g], dl[g], ecfg_);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                bf.fork_frozen.ptr[g] = 0U;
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
                chunk_tc += bf.legal_counts.ptr[g];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Step all games in `cohort` using external action IDs (0..124) in `actions_ext[batch_]`,
    // recording terminal/kyoku outcomes and combat style telemetry BEFORE auto-reset.
    // Wave-8.5C:
    //   - `skip_compact=true` skips serial `compact_descriptors()` while keeping `desc_bk` +
    //     `cand_action_id_bk[B, 32]` + `call_opp_u8/riichi_opp_u8/win_opp_u8` 100% populated.
    //   - Tracks per-lane `dead_cleared` so already-terminated lanes skip encoding AND skip
    //     redundant 512 B `memset(desc_bk, 0, 512)` on every subsequent eval/fork tail step.
    int step_and_encode(
        int cohort,
        const i32* actions_ext,
        bool encode_priv = true,
        bool auto_reset = true,
        bool skip_compact = false,
        bool stop_at_kyoku = false
    ) {
        check_cohort(cohort);
        if (actions_ext == nullptr) {
            throw std::invalid_argument("step_and_encode: actions_ext must not be null");
        }
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];

        std::atomic<u32> sum_stats[10];
        for (int i = 0; i < 10; ++i) {
            sum_stats[i].store(0U, std::memory_order_relaxed);
        }
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            u32 loc_stats[10] = {};
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                State& s = st[g];
                // Keep already-terminated games frozen cleanly when auto_reset=false (eval/forks)
                if (s.terminated) {
                    if (bf.dead_cleared.ptr[g] != 0U) {
                        // Already cleared on an earlier dead tick: zero writes, zero desc_bk memset!
                        continue;
                    }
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
                    for (int p = 0; p < 4; ++p) {
                        bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                    }
                    bf.dead_cleared.ptr[g] = 1U;
                    continue;
                }
                // Wave-9 Bet #1 Layer-2: keep post-kyoku frozen lanes intact without stepping or re-encoding
                if (stop_at_kyoku && bf.fork_frozen.ptr[g] != 0U) {
                    chunk_tc += bf.legal_counts.ptr[g];
                    if (bf.dead_cleared.ptr[g] != 0U) {
                        continue;
                    }
                    bf.term_done.ptr[g] = 0U;
                    bf.kyoku_done.ptr[g] = 0U;
                    bf.step_call_opp.ptr[g] = 0U;
                    bf.step_call_chosen.ptr[g] = 0U;
                    bf.step_riichi_opp.ptr[g] = 0U;
                    bf.step_riichi_ch.ptr[g] = 0U;
                    bf.step_win_legal.ptr[g] = 0U;
                    bf.step_win_chosen.ptr[g] = 0U;
                    bf.step_ron.ptr[g] = 0U;
                    bf.step_tsumo.ptr[g] = 0U;
                    for (int p = 0; p < 4; ++p) {
                        bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                    }
                    bf.dead_cleared.ptr[g] = 1U;
                    continue;
                }

                // Pre-step opportunity flags were computed in L1 cache during encode_game_into_scratch!
                const u8 has_call = bf.call_opp_u8.ptr[g];
                const u8 has_riichi = bf.riichi_opp_u8.ptr[g];
                const u8 has_win = bf.win_opp_u8.ptr[g];

                const int pre_actor = static_cast<int>(s.current_player);
                const int pre_round = static_cast<int>(s.round.round);
                const int pre_honba = static_cast<int>(s.round.honba);
                int pre_scores[4];
                for (int p = 0; p < 4; ++p) {
                    pre_scores[p] = s.round.score[p];
                }

                const int act = actions_ext[g];
                const u8 c_ch = (is_chi_action(act) || act == kActionPon || act == kActionPonRed ||
                                 act == kActionOpenKan)
                    ? 1U
                    : 0U;
                const u8 r_ch = (is_fused_riichi_action(act) || act == kActionRiichi) ? 1U : 0U;
                const u8 w_ch = (act == kActionRon || act == kActionTsumo) ? 1U : 0U;
                const u8 ron_ch = (act == kActionRon) ? 1U : 0U;
                const u8 tsu_ch = (act == kActionTsumo) ? 1U : 0U;

                bf.step_call_opp.ptr[g] = has_call;
                bf.step_call_chosen.ptr[g] = c_ch;
                bf.step_riichi_opp.ptr[g] = has_riichi;
                bf.step_riichi_ch.ptr[g] = r_ch;
                bf.step_win_legal.ptr[g] = has_win;
                bf.step_win_chosen.ptr[g] = w_ch;
                bf.step_ron.ptr[g] = ron_ch;
                bf.step_tsumo.ptr[g] = tsu_ch;

                step_with_seed(tables_, s, act, sd[g], dl[g], ecfg_);

                const bool td = s.terminated;
                const bool kd = td || (static_cast<int>(s.round.round) != pre_round) ||
                    (static_cast<int>(s.round.honba) != pre_honba);

                bf.prev_actor_seat.ptr[g] = pre_actor;
                bf.term_done.ptr[g] = td ? 1U : 0U;
                bf.kyoku_done.ptr[g] = kd ? 1U : 0U;

                loc_stats[0] += has_call;
                loc_stats[1] += c_ch;
                loc_stats[2] += has_riichi;
                loc_stats[3] += r_ch;
                loc_stats[4] += has_win;
                loc_stats[5] += w_ch;
                loc_stats[6] += ron_ch;
                loc_stats[7] += tsu_ch;
                loc_stats[8] += kd ? 1U : 0U;
                loc_stats[9] += td ? 1U : 0U;

                for (int p = 0; p < 4; ++p) {
                    bf.ds4_pts.ptr[g * 4 + p] =
                        static_cast<float>(s.round.score[p] - pre_scores[p]);
                }

                if (td) {
                    int order[4];
                    rank_order(s.round, order);
                    for (int r = 0; r < 4; ++r) {
                        bf.term_rank4.ptr[g * 4 + order[r]] = static_cast<i8>(r);
                    }
                    if (auto_reset) {
                        reset_lane_crn(cohort, g, s, sd[g], dl[g], gg[g]);
                        bf.is_terminated.ptr[g] = 0U;
                        bf.dead_cleared.ptr[g] = 0U;
                        bf.fork_frozen.ptr[g] = 0U;
                    } else {
                        bf.is_terminated.ptr[g] = 1U;
                        bf.dead_cleared.ptr[g] = 0U;
                        if (stop_at_kyoku) {
                            bf.fork_frozen.ptr[g] = 1U;
                        }
                    }
                } else {
                    bf.is_terminated.ptr[g] = 0U;
                    bf.dead_cleared.ptr[g] = 0U;
                    for (int p = 0; p < 4; ++p) {
                        bf.term_rank4.ptr[g * 4 + p] = 0;
                    }
                    if (stop_at_kyoku && kd) {
                        bf.fork_frozen.ptr[g] = 1U;
                    }
                }

                if (!s.terminated) {
                    encode_game_into_scratch(cohort, g, encode_priv);
                    chunk_tc += bf.legal_counts.ptr[g];
                } else {
                    // Zero dense descriptors + action IDs ONCE at termination transition
                    bf.legal_counts.ptr[g] = 0;
                    bf.call_opp_u8.ptr[g] = 0U;
                    bf.riichi_opp_u8.ptr[g] = 0U;
                    bf.win_opp_u8.ptr[g] = 0U;
                    std::memset(
                        bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U,
                        0,
                        32U * 16U
                    );
                    std::fill_n(
                        bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U,
                        32U,
                        -1
                    );
                    for (int p = 0; p < 4; ++p) {
                        bf.scores4.ptr[g * 4 + p] = s.round.score[p];
                    }
                }
            }
            for (int i = 0; i < 10; ++i) {
                if (loc_stats[i] != 0U) {
                    sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
                }
            }
            if (chunk_tc != 0) {
                total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
            }
        });

        for (int i = 0; i < 10; ++i) {
            bf.step_stats_u32.ptr[i] = sum_stats[i].load(std::memory_order_relaxed);
        }
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
        return bf.actual_tc;
    }

    // Encode only privileged + belief targets for the current state (used when rolling out with
    // encode_priv=false on low-vCPU containers and filling priv/belief asynchronously later).
    void encode_priv_only(int cohort) {
        check_cohort(cohort);
        const auto& st = states_[cohort];
        auto& bf = bufs_[cohort];
        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                if (st[g].terminated) {
                    continue;
                }
                encode_priv_extra_v72(
                    tables_,
                    st[g],
                    bf.priv_extra.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U,
                    bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U,
                    bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U,
                    &rules_,
                    meta_.privq_factorization_a
                );
            }
        });
    }

    // Commit-E P0.1 Cross-Kyoku CRN Fork Clone:
    // Copies `num_pairs` source games from `src_cohort` into `dst_cohort` as paired lanes
    // `(2*p, 2*p+1)` sharing the EXACT SAME fresh continuation seed so future kyoku walls match!
    void clone_crn_pairs(
        int src_cohort,
        int dst_cohort,
        const i32* src_indices,
        int num_pairs,
        u64 pair_seed_base,
        bool skip_compact = false
    ) {
        check_cohort(src_cohort);
        check_cohort(dst_cohort);
        if (src_cohort == dst_cohort) {
            throw std::invalid_argument("clone_crn_pairs: src_cohort and dst_cohort must differ");
        }
        if (num_pairs < 0 || num_pairs > batch_ / 2) {
            throw std::invalid_argument(
                "clone_crn_pairs: num_pairs must be in [0, batch_per_cohort / 2]"
            );
        }
        if (num_pairs > 0 && src_indices == nullptr) {
            throw std::invalid_argument("clone_crn_pairs: src_indices must not be null");
        }
        for (int p = 0; p < num_pairs; ++p) {
            const int sg = src_indices[p];
            if (sg < 0 || sg >= batch_) {
                throw std::out_of_range("clone_crn_pairs: src_indices element out of range");
            }
        }
        const auto& sst = states_[src_cohort];
        const auto& sdl = deals_[src_cohort];
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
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
                bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.term_done.ptr[d0] = 0U;
                bf.term_done.ptr[d1] = 0U;
                bf.kyoku_done.ptr[d0] = 0U;
                bf.kyoku_done.ptr[d1] = 0U;
                encode_game_into_scratch(dst_cohort, d0, false);
                encode_game_into_scratch(dst_cohort, d1, false);
                chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        // Zero unused lanes if 2*num_pairs < batch_
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            dst[g].terminated = true;
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Rollout-wide multi-wave fork snapshot staging (Commit B + E + Wave-9 Bet #2 ASI):
    // Captures `count` live game states from `src_cohort` into staging slots
    // `[dst_offset, dst_offset + count)` across multiple rollout ticks, recording
    // live-wall remaining counts + (src_cohort, game_idx, tick_meta, live_wall)
    // metadata so Python ASI can compute exact cost c(x_i) in < 0.05 ms.
    void clear_fork_snaps() noexcept {
        fork_snaps_.clear();
        fork_snap_deals_.clear();
        fork_snap_live_walls_.clear();
        fork_snap_meta_.clear();
    }

    int fork_snap_count() const noexcept {
        return static_cast<int>(fork_snaps_.size());
    }

    void save_fork_snaps(
        int src_cohort,
        const i32* src_indices,
        int dst_offset,
        int count,
        int tick_meta = -1
    ) {
        check_cohort(src_cohort);
        if (dst_offset < 0 || count < 0) {
            throw std::invalid_argument(
                "save_fork_snaps: dst_offset and count must be non-negative"
            );
        }
        if (count > 0 && src_indices == nullptr) {
            throw std::invalid_argument("save_fork_snaps: null src_indices");
        }
        for (int i = 0; i < count; ++i) {
            const int sg = src_indices[i];
            if (sg < 0 || sg >= batch_) {
                throw std::out_of_range(
                    "save_fork_snaps: src_indices out of [0, batch_per_cohort)"
                );
            }
        }
        const std::size_t need =
            static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(count);
        if (fork_snaps_.size() < need) {
            fork_snaps_.resize(need);
            fork_snap_deals_.resize(need);
            fork_snap_live_walls_.resize(need, 0);
            fork_snap_meta_.resize(need * 4U, 0);
        }
        const auto& sst = states_[src_cohort];
        const auto& sdl = deals_[src_cohort];
        for (int i = 0; i < count; ++i) {
            const int sg = src_indices[i];
            const std::size_t slot =
                static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(i);
            const State& s = sst[sg];
            fork_snaps_[slot] = s;
            fork_snap_deals_[slot] = sdl[sg];
            const i32 lw = static_cast<i32>(clamp_int(
                static_cast<int>(s.round.next_deck_ix) - static_cast<int>(s.round.last_deck_ix) + 1,
                0,
                70
            ));
            fork_snap_live_walls_[slot] = lw;
            fork_snap_meta_[slot * 4U + 0U] = static_cast<i32>(src_cohort);
            fork_snap_meta_[slot * 4U + 1U] = static_cast<i32>(sg);
            fork_snap_meta_[slot * 4U + 2U] = static_cast<i32>(tick_meta);
            fork_snap_meta_[slot * 4U + 3U] = lw;
        }
    }

    std::vector<i32> get_fork_snap_live_walls(int count = -1) const {
        const std::size_t total = fork_snap_live_walls_.size();
        const std::size_t n = (count < 0) ? total : static_cast<std::size_t>(count);
        if (n > total) {
            throw std::out_of_range(
                "get_fork_snap_live_walls: count exceeds buffered snapshot count"
            );
        }
        return std::vector<i32>(
            fork_snap_live_walls_.begin(),
            fork_snap_live_walls_.begin() + static_cast<std::ptrdiff_t>(n)
        );
    }

    const std::vector<i32>& fork_snap_live_walls() const noexcept {
        return fork_snap_live_walls_;
    }

    const std::vector<i32>& fork_snap_meta() const noexcept {
        return fork_snap_meta_;
    }

    void materialize_crn_forks(
        int dst_cohort,
        int num_pairs,
        u64 pair_seed_base,
        bool encode_priv = true,
        int src_pair_offset = 0,
        bool skip_compact = false
    ) {
        check_cohort(dst_cohort);
        if (src_pair_offset < 0 || num_pairs < 0 || num_pairs > batch_ / 2 ||
            fork_snaps_.size() <
                static_cast<std::size_t>(src_pair_offset) + static_cast<std::size_t>(num_pairs)) {
            throw std::invalid_argument(
                "materialize_crn_forks: invalid num_pairs or src_pair_offset"
            );
        }
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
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
                bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.term_done.ptr[d0] = 0U;
                bf.term_done.ptr[d1] = 0U;
                bf.kyoku_done.ptr[d0] = 0U;
                bf.kyoku_done.ptr[d1] = 0U;
                encode_game_into_scratch(dst_cohort, d0, encode_priv);
                encode_game_into_scratch(dst_cohort, d1, encode_priv);
                chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            dst[g].terminated = true;
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Wave-9 Bet #1 Triangle (K=3) & Bet #2 Indexed ASI Fork Materialization:
    // For i in [0, num_roots), clones `fork_snaps_[snap_indices[i]]` into `k_branches`
    // consecutive lanes `[i * k_branches .. i * k_branches + k_branches - 1]` of `dst_cohort`
    // with identical CRN continuation seed derived from `pair_seed_base + i` (`crn_round_wall_key`
    // locked across all `k_branches` of root `i`), zeroes `fork_frozen` on `dst_cohort`, and
    // encodes initial obs (encoding branch 0 once per root and cloning encoded slabs to branches 1..k-1).
    void materialize_crn_forks_indexed(
        int dst_cohort,
        const i32* snap_indices,
        int num_roots,
        int k_branches,
        u64 pair_seed_base,
        bool encode_priv = true,
        bool skip_compact = false
    ) {
        check_cohort(dst_cohort);
        if (num_roots < 0 || k_branches < 1 ||
            static_cast<std::int64_t>(num_roots) * static_cast<std::int64_t>(k_branches) >
                static_cast<std::int64_t>(batch_)) {
            throw std::invalid_argument(
                "materialize_crn_forks_indexed: invalid num_roots/k_branches or N*k_branches > "
                "batch_per_cohort"
            );
        }
        if (num_roots > 0 && snap_indices == nullptr) {
            throw std::invalid_argument("materialize_crn_forks_indexed: null snap_indices");
        }
        const int snap_count = static_cast<int>(fork_snaps_.size());
        for (int i = 0; i < num_roots; ++i) {
            const int sidx = snap_indices[i];
            if (sidx < 0 || sidx >= snap_count) {
                throw std::out_of_range(
                    "materialize_crn_forks_indexed: snap_indices out of [0, snap_count)"
                );
            }
        }

        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_roots, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int i = lo; i < hi; ++i) {
                const int sidx = snap_indices[i];
                const u64 pseed = splitmix64(pair_seed_base + static_cast<u64>(i));
                const State& snap_st = fork_snaps_[static_cast<std::size_t>(sidx)];
                const u32 snap_dl = fork_snap_deals_[static_cast<std::size_t>(sidx)];
                const int lane0 = i * k_branches;
                for (int b = 0; b < k_branches; ++b) {
                    const int lane = lane0 + b;
                    dst[lane] = snap_st;
                    dsd[lane] = pseed;
                    ddl[lane] = snap_dl;
                    bf.prev_actor_seat.ptr[lane] = static_cast<i32>(snap_st.current_player);
                    bf.is_terminated.ptr[lane] = snap_st.terminated ? 1U : 0U;
                    bf.dead_cleared.ptr[lane] = snap_st.terminated ? 1U : 0U;
                    bf.fork_frozen.ptr[lane] = 0U;
                    bf.term_done.ptr[lane] = 0U;
                    bf.kyoku_done.ptr[lane] = 0U;
                    bf.step_call_opp.ptr[lane] = 0U;
                    bf.step_call_chosen.ptr[lane] = 0U;
                    bf.step_riichi_opp.ptr[lane] = 0U;
                    bf.step_riichi_ch.ptr[lane] = 0U;
                    bf.step_win_legal.ptr[lane] = 0U;
                    bf.step_win_chosen.ptr[lane] = 0U;
                    bf.step_ron.ptr[lane] = 0U;
                    bf.step_tsumo.ptr[lane] = 0U;
                    for (int p = 0; p < 4; ++p) {
                        bf.term_rank4.ptr[lane * 4 + p] = 0;
                        bf.rewards4.ptr[lane * 4 + p] = 0.0F;
                        bf.ds4_pts.ptr[lane * 4 + p] = 0.0F;
                    }
                    if (b == 0) {
                        encode_game_into_scratch(dst_cohort, lane0, encode_priv);
                    } else {
                        copy_encoded_lane(bf, lane0, lane, encode_priv);
                    }
                    chunk_tc += bf.legal_counts.ptr[lane];
                }
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });

        const int active_lanes = num_roots * k_branches;
        for (int g = active_lanes; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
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
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            bf.fork_frozen.ptr[g] = 0U;
            dst[g].terminated = true;
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Wave-8 Host-side maj/min partition pack (AVX-512 memcpy in ~30us vs 235us/step TPU gather_fusion!).
    // Partitions cohort games into contiguous pre-padded [b_maj, ...] and [b_min, ...] slabs with both
    // [39, 112] (optional via `include_tok96`) and 128-aligned [39, 128] tokens + dense [32, 16] desc_bk.
    bool pack_partitioned_step(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        bool include_tok96 = true
    ) {
        check_cohort(cohort);
        if (use_minor == nullptr) {
            throw std::invalid_argument("pack_partitioned_step: use_minor must not be null");
        }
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
                        if (include_tok96) {
                            std::memcpy(
                                pt.maj_tok_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            );
                        }
                        std::memcpy(
                            pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                            39U * 128U * sizeof(u16)
                        );
                        std::memcpy(
                            pt.maj_events_u32.ptr + ju * 72U,
                            bf.events_u32.ptr + gu * 72U,
                            72U * sizeof(u32)
                        );
                        pt.maj_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(
                            pt.maj_desc_bk.ptr + ju * 32U * 16U,
                            bf.desc_bk.ptr + gu * 32U * 16U,
                            32U * 16U
                        );
                        pt.maj_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.maj_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        if (include_tok96) {
                            std::memset(
                                pt.maj_tok_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                0,
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            );
                        }
                        std::memset(
                            pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                            0,
                            39U * 128U * sizeof(u16)
                        );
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
                        if (include_tok96) {
                            std::memcpy(
                                pt.min_tok_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            );
                        }
                        std::memcpy(
                            pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                            39U * 128U * sizeof(u16)
                        );
                        std::memcpy(
                            pt.min_events_u32.ptr + ju * 72U,
                            bf.events_u32.ptr + gu * 72U,
                            72U * sizeof(u32)
                        );
                        pt.min_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(
                            pt.min_desc_bk.ptr + ju * 32U * 16U,
                            bf.desc_bk.ptr + gu * 32U * 16U,
                            32U * 16U
                        );
                        pt.min_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.min_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        if (include_tok96) {
                            std::memset(
                                pt.min_tok_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                0,
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            );
                        }
                        std::memset(
                            pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                            0,
                            39U * 128U * sizeof(u16)
                        );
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

    // Wave-8.5C Method 1: Flat 1D uint32 zero-transpose H2D rollout partitioner.
    // Packs cohort `c` directly into reusable per-(b_maj, b_min) 128-u32-aligned 1D uint32 buffer
    // matching `flat_part_slices(b_maj, b_min)` with zero maj_tok_u16 copy and el=0, lc=1 on pad lanes.
    FlatPartBuffer& pack_rollout_step_flat_u32(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);

        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            if (use_minor[g] == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = batch_;
        fb.last_overflow = overflow;
        if (overflow) {
            return fb;
        }
        pack_flat_part_payload(bf, fb, n_maj, n_min);
        return fb;
    }

    // Wave-8.5C Method 2: Flat 1D uint32 zero-transpose H2D eval partitioner with dead-game skipping.
    // Skips games where `done_mask[g] != 0 || legal_counts[g] <= 0`. Returns immediately with
    // `overflow = true` (zero OOB writes) if `n_maj > b_maj || n_min > b_min`.
    FlatPartBuffer& pack_eval_step_flat_u32(
        int cohort,
        const u8* use_minor,
        const u8* done_mask,
        int b_maj,
        int b_min
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);

        int n_maj = 0;
        int n_min = 0;
        int n_alive = 0;
        for (int g = 0; g < batch_; ++g) {
            if (done_mask[g] != 0U || bf.legal_counts.ptr[g] <= 0) {
                continue;
            }
            ++n_alive;
            if (use_minor[g] == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = n_alive;
        fb.last_overflow = overflow;
        if (overflow) {
            return fb;
        }
        pack_flat_part_payload(bf, fb, n_maj, n_min);
        return fb;
    }

    // Convenience helper for single-policy flat 1D u32 H2D (e.g. fork actor steps [0..b_len))
    // using the exact `flat_part_slices(b_len, 0)` layout (no padding modification on active lanes).
    FlatPartBuffer& pack_slice_actor_flat_u32(int cohort, int b_len) {
        check_cohort(cohort);
        if (b_len < 0 || b_len > batch_) {
            throw std::invalid_argument(
                "pack_slice_actor_flat_u32: b_len out of [0, batch_per_cohort]"
            );
        }
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_len, 0);
        for (int g = 0; g < b_len; ++g) {
            fb.maj_gids.ptr[g] = g;
        }
        fb.last_n_maj = b_len;
        fb.last_n_min = 0;
        fb.last_n_alive = b_len;
        fb.last_overflow = false;
        pack_flat_part_payload(bf, fb, b_len, 0);
        return fb;
    }

    // Wave-8.5C Method 3: C++ double-buffered raw-K rollout staging into 1D uint32 flat slabs.
    void init_raw_k_staging(int k_steps, int num_slots = 4) {
        if (k_steps <= 0 || num_slots <= 0 || num_slots > 64) {
            throw std::invalid_argument("init_raw_k_staging: invalid k_steps or num_slots");
        }
        raw_k_default_k_ = k_steps;
        if (static_cast<int>(raw_k_bufs_.size()) < num_slots) {
            raw_k_bufs_.resize(static_cast<std::size_t>(num_slots));
        }
        for (int s = 0; s < num_slots; ++s) {
            if (!raw_k_bufs_[static_cast<std::size_t>(s)]) {
                raw_k_bufs_[static_cast<std::size_t>(s)] = std::make_unique<RawKFlatBuffer>();
            }
            raw_k_bufs_[static_cast<std::size_t>(s)]->ensure(k_steps, batch_);
        }
    }

    void stage_raw_tick(int cohort, int buf_slot, int tick_in_k, int k_steps = 0) {
        check_cohort(cohort);
        if (buf_slot < 0 || buf_slot >= 64) {
            throw std::out_of_range("stage_raw_tick: buf_slot out of [0, 64)");
        }
        const int k = (k_steps > 0) ? k_steps : raw_k_default_k_;
        if (k <= 0) {
            throw std::invalid_argument("stage_raw_tick: k_steps must be positive");
        }
        if (tick_in_k < 0 || tick_in_k >= k) {
            throw std::out_of_range("stage_raw_tick: tick_in_k out of [0, k_steps)");
        }
        if (static_cast<int>(raw_k_bufs_.size()) <= buf_slot) {
            raw_k_bufs_.resize(static_cast<std::size_t>(buf_slot + 1));
        }
        auto& slot_ptr = raw_k_bufs_[static_cast<std::size_t>(buf_slot)];
        if (!slot_ptr) {
            slot_ptr = std::make_unique<RawKFlatBuffer>();
        }
        slot_ptr->ensure(k, batch_);

        const auto& bf = bufs_[cohort];
        const auto& L = slot_ptr->layout;
        u32* base = slot_ptr->flat_u32.ptr;
        const std::size_t tick_base_g =
            static_cast<std::size_t>(tick_in_k) * static_cast<std::size_t>(batch_);

        pool_.parallel_for_dynamic(batch_, 64, [&](int lo, int hi) {
            const std::size_t lo_u = static_cast<std::size_t>(lo);
            const std::size_t cnt = static_cast<std::size_t>(hi - lo);
            const std::size_t dst_g = tick_base_g + lo_u;

            std::memcpy(
                base + L.tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                bf.tok_pub_pad128.ptr + lo_u * 39U * 128U,
                cnt * 39U * 128U * sizeof(u16)
            );
            std::memcpy(
                base + L.priv_extra_u16.start +
                    dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                bf.priv_extra.ptr +
                    lo_u * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                cnt * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                    sizeof(u16)
            );
            std::memcpy(
                base + L.events_u32.start + dst_g * 72U,
                bf.events_u32.ptr + lo_u * 72U,
                cnt * 72U * sizeof(u32)
            );
            std::memcpy(
                base + L.event_lens.start + dst_g,
                bf.event_lens.ptr + lo_u,
                cnt * sizeof(i32)
            );
            std::memcpy(
                base + L.desc_bk.start + dst_g * 32U * 4U,
                bf.desc_bk.ptr + lo_u * 32U * 16U,
                cnt * 32U * 16U
            );
            std::memcpy(
                base + L.legal_counts.start + dst_g,
                bf.legal_counts.ptr + lo_u,
                cnt * sizeof(i32)
            );
            std::memcpy(
                base + L.b1_cd1_u8.start + dst_g * 37U,
                bf.b1_cd1_u8.ptr + lo_u * 4U * 37U,
                cnt * 4U * 37U
            );
            std::memcpy(
                base + L.b2_wait_u32.start + dst_g * 6U,
                bf.b2_wait_u64.ptr + lo_u * 3U,
                cnt * 3U * sizeof(u64)
            );
            std::memcpy(
                base + L.b2_danger_u32.start + dst_g * 6U,
                bf.b2_danger_u64.ptr + lo_u * 3U,
                cnt * 3U * sizeof(u64)
            );
            std::memcpy(
                base + L.actor_seat.start + dst_g,
                bf.actor_seat.ptr + lo_u,
                cnt * sizeof(i32)
            );
        });
    }

    RawKFlatBuffer& raw_k_buffer(int buf_slot) {
        if (buf_slot < 0 || buf_slot >= static_cast<int>(raw_k_bufs_.size()) ||
            !raw_k_bufs_[static_cast<std::size_t>(buf_slot)] ||
            raw_k_bufs_[static_cast<std::size_t>(buf_slot)]->flat_u32.ptr == nullptr) {
            throw std::out_of_range(
                "get_raw_k_flat_u32: buf_slot not initialized (call stage_raw_tick first)"
            );
        }
        return *raw_k_bufs_[static_cast<std::size_t>(buf_slot)];
    }

    CohortBuffers& buffers(int cohort) {
        check_cohort(cohort);
        return bufs_[cohort];
    }

    const State& state(int cohort, int g) const {
        check_cohort(cohort);
        if (g < 0 || g >= batch_) {
            throw std::out_of_range("Invalid game index");
        }
        return states_[cohort][g];
    }

    const Tables& tables() const noexcept {
        return tables_;
    }

    const RuleConfig& rules() const noexcept {
        return rules_;
    }

    const V72EncodeMeta& meta() const noexcept {
        return meta_;
    }

    int batch_per_cohort() const noexcept {
        return batch_;
    }

    int num_cohorts() const noexcept {
        return num_cohorts_;
    }

    int num_threads() const noexcept {
        return pool_.num_threads();
    }

    bool privq_factorization_a() const noexcept {
        return meta_.privq_factorization_a;
    }

    int crn_group() const noexcept {
        return crn_group_;
    }

private:
    void reset_lane_crn(
        int cohort,
        int g,
        State& s,
        u64& sd_g,
        u32& dl_g,
        u64& gg_g
    ) const noexcept {
        gg_g += 1ULL;
        dl_g = 0U;
        if (crn_group_ == 4) {
            const int q = g / 4;
            const int k = g & 3;
            sd_g = derive_game_seed(base_seed_, rank_, cohort, q, gg_g);
            WallRng rng = dealer_rng_init(sd_g);
            const int dealer0 = static_cast<int>(rng_below(rng, kPlayers));
            const int dealer = (dealer0 + k) & 3;
            WallSlot slot;
            const u32 wall_key = ecfg_.crn_round_wall_key ? crn_wall_key(0, 0) : dl_g;
            prepare_next_wall(tables_, ecfg_.rules, sd_g, wall_key, slot);
            ++dl_g;
            reset_with_dealer<false>(tables_, s, dealer, slot.round, ecfg_);
        } else {
            sd_g = derive_game_seed(base_seed_, rank_, cohort, g, gg_g);
            reset_with_seed(tables_, s, sd_g, dl_g, ecfg_);
        }
    }

    void pack_flat_part_payload(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        int n_maj,
        int n_min
    ) noexcept {
        const auto& L = fb.layout;
        const int b_maj = L.b_maj;
        const int b_min = L.b_min;
        for (int j = n_maj; j < b_maj; ++j) {
            fb.maj_gids.ptr[j] = batch_;
        }
        for (int j = n_min; j < b_min; ++j) {
            fb.min_gids.ptr[j] = batch_;
        }

        u32* flat = fb.flat_u32.ptr;
        if (flat == nullptr) {
            fb.dirty_maj = 0;
            fb.dirty_min = 0;
            return;
        }

        const int work_maj = std::max(n_maj, fb.dirty_maj);
        const int work_min = std::max(n_min, fb.dirty_min);
        const int total_work = work_maj + work_min;

        u32* meta = flat + L.meta_i32.start;
        u32* maj_el = meta;
        u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
        u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
        u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);

        if (total_work > 0) {
            pool_.parallel_for_dynamic(total_work, 32, [&](int lo, int hi) {
                for (int slot = lo; slot < hi; ++slot) {
                    if (slot < work_maj) {
                        const int j = slot;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        if (j < n_maj) {
                            const std::size_t gu = static_cast<std::size_t>(fb.maj_gids.ptr[j]);
                            std::memcpy(
                                flat + L.maj_tok_u16.start + ju * 39U * 64U,
                                bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                                39U * 128U * sizeof(u16)
                            );
                            std::memcpy(
                                flat + L.maj_ev_u32.start + ju * 72U,
                                bf.events_u32.ptr + gu * 72U,
                                72U * sizeof(u32)
                            );
                            std::memcpy(
                                flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
                                bf.desc_bk.ptr + gu * 32U * 16U,
                                32U * 16U
                            );
                            maj_el[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
                            maj_lc[ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
                        } else {
                            // Newly vacated tail slot: zero payload ONCE so [n_maj..b_maj) stays all-zero
                            std::memset(
                                flat + L.maj_tok_u16.start + ju * 39U * 64U,
                                0,
                                39U * 128U * sizeof(u16)
                            );
                            std::memset(flat + L.maj_ev_u32.start + ju * 72U, 0, 72U * sizeof(u32));
                            std::memset(
                                flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
                                0,
                                32U * 16U
                            );
                        }
                    } else {
                        const int j = slot - work_maj;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        if (j < n_min) {
                            const std::size_t gu = static_cast<std::size_t>(fb.min_gids.ptr[j]);
                            std::memcpy(
                                flat + L.min_tok_u16.start + ju * 39U * 64U,
                                bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                                39U * 128U * sizeof(u16)
                            );
                            std::memcpy(
                                flat + L.min_ev_u32.start + ju * 72U,
                                bf.events_u32.ptr + gu * 72U,
                                72U * sizeof(u32)
                            );
                            std::memcpy(
                                flat + L.min_desc_bk_i8.start + ju * 32U * 4U,
                                bf.desc_bk.ptr + gu * 32U * 16U,
                                32U * 16U
                            );
                            min_el[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
                            min_lc[ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
                        } else {
                            std::memset(
                                flat + L.min_tok_u16.start + ju * 39U * 64U,
                                0,
                                39U * 128U * sizeof(u16)
                            );
                            std::memset(flat + L.min_ev_u32.start + ju * 72U, 0, 72U * sizeof(u32));
                            std::memset(
                                flat + L.min_desc_bk_i8.start + ju * 32U * 4U,
                                0,
                                32U * 16U
                            );
                        }
                    }
                }
            });
        }

        // Pad metadata on tail lanes [n_maj..b_maj) and [n_min..b_min) with el=0, lc=1 (zero NaN!)
        for (int j = n_maj; j < b_maj; ++j) {
            maj_el[static_cast<std::size_t>(j)] = 0U;
            maj_lc[static_cast<std::size_t>(j)] = 1U;
        }
        for (int j = n_min; j < b_min; ++j) {
            min_el[static_cast<std::size_t>(j)] = 0U;
            min_lc[static_cast<std::size_t>(j)] = 1U;
        }

        fb.dirty_maj = n_maj;
        fb.dirty_min = n_min;
    }

    static int validate_positive(const char* name, int val) {
        if (val <= 0) {
            throw std::invalid_argument(std::string("MahCuTpuPool: ") + name + " must be positive");
        }
        return val;
    }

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
        bf.game_wall_seed.ptr[g] = seeds_[cohort][g];
        bf.quad_gen.ptr[g] = static_cast<i32>(game_gen_[cohort][g] & 0x7FFFFFFFULL);
        bf.round_key.ptr[g] =
            (static_cast<i32>(s.round.round) << 8) | std::min(static_cast<int>(s.round.honba), 255);
        bf.round_dealer.ptr[g] = static_cast<i32>(s.round.dealer);
        int init_d = 0;
        for (int p = 0; p < 4; ++p) {
            if (s.round.init_wind[p] == 0) {
                init_d = p;
                break;
            }
        }
        bf.init_dealer.ptr[g] = init_d;
        bf.kyotaku.ptr[g] = static_cast<i32>(s.round.kyotaku);

        ShantenOutV71 sh{};
        u16* pub_dst = bf.tok_pub.ptr +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(tables_, s, rules_, meta_, false, pub_dst, &sh);
        // Mirror public tokens into 128-aligned [B, 39, 128] slab (cols 112..127 = 0)
        u16* pad_dst = bf.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
        for (int r = 0; r < 39; ++r) {
            u16* row_dst = pad_dst + static_cast<std::size_t>(r) * 128U;
            std::memcpy(
                row_dst,
                pub_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(kTpuTokenWidthV72),
                static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
            );
            std::memset(
                row_dst + static_cast<std::size_t>(kTpuTokenWidthV72),
                0,
                static_cast<std::size_t>(128 - kTpuTokenWidthV72) * sizeof(u16)
            );
        }

        if (encode_priv) {
            encode_priv_extra_v72(
                tables_,
                s,
                bf.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U,
                bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U,
                bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U,
                &rules_,
                meta_.privq_factorization_a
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
        // Wave-8.5C: populate dense [B, 32] cand_action_id_bk + pre-step opportunity flags in L1!
        i32* aid_bk_dst = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
        for (int i = 0; i < lc_copy; ++i) {
            aid_bk_dst[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
        }
        for (int i = lc_copy; i < 32; ++i) {
            aid_bk_dst[i] = -1;
        }
        u8 has_call = 0U;
        u8 has_riichi = 0U;
        u8 has_win = 0U;
        for (int i = 0; i < lc; ++i) {
            const int knd = static_cast<int>(d_tmp[i * 16 + 1]);
            if (knd >= 4 && knd <= 6) {  // Chi=4, Pon=5, OpenKan=6
                has_call = 1U;
            } else if (knd == 3) {  // RiichiDiscard=3
                has_riichi = 1U;
            } else if (knd == 9 || knd == 10) {  // Ron=9, Tsumo=10
                has_win = 1U;
            }
        }
        bf.call_opp_u8.ptr[g] = has_call;
        bf.riichi_opp_u8.ptr[g] = has_riichi;
        bf.win_opp_u8.ptr[g] = has_win;
    }

    static void copy_encoded_lane(
        CohortBuffers& bf,
        int src_g,
        int dst_g,
        bool encode_priv
    ) noexcept {
        const std::size_t su = static_cast<std::size_t>(src_g);
        const std::size_t du = static_cast<std::size_t>(dst_g);

        bf.actor_seat.ptr[du] = bf.actor_seat.ptr[su];
        std::memcpy(bf.scores4.ptr + du * 4U, bf.scores4.ptr + su * 4U, 4U * sizeof(i32));
        bf.game_wall_seed.ptr[du] = bf.game_wall_seed.ptr[su];
        bf.quad_gen.ptr[du] = bf.quad_gen.ptr[su];
        bf.round_key.ptr[du] = bf.round_key.ptr[su];
        bf.round_dealer.ptr[du] = bf.round_dealer.ptr[su];
        bf.init_dealer.ptr[du] = bf.init_dealer.ptr[su];
        bf.kyotaku.ptr[du] = bf.kyotaku.ptr[su];
        std::memcpy(
            bf.tok_pub.ptr + du * static_cast<std::size_t>(kTpuTokenFloatsV72),
            bf.tok_pub.ptr + su * static_cast<std::size_t>(kTpuTokenFloatsV72),
            static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
        );
        std::memcpy(
            bf.tok_pub_pad128.ptr + du * 39U * 128U,
            bf.tok_pub_pad128.ptr + su * 39U * 128U,
            39U * 128U * sizeof(u16)
        );
        if (encode_priv) {
            std::memcpy(
                bf.priv_extra.ptr +
                    du * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                bf.priv_extra.ptr +
                    su * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
            std::memcpy(
                bf.b1_cd1_u8.ptr + du * 4U * 37U,
                bf.b1_cd1_u8.ptr + su * 4U * 37U,
                4U * 37U
            );
            std::memcpy(
                bf.b2_wait_u64.ptr + du * 3U,
                bf.b2_wait_u64.ptr + su * 3U,
                3U * sizeof(u64)
            );
            std::memcpy(
                bf.b2_danger_u64.ptr + du * 3U,
                bf.b2_danger_u64.ptr + su * 3U,
                3U * sizeof(u64)
            );
        }
        std::memcpy(bf.events_u32.ptr + du * 72U, bf.events_u32.ptr + su * 72U, 72U * sizeof(u32));
        bf.event_lens.ptr[du] = bf.event_lens.ptr[su];

        const int lc = bf.legal_counts.ptr[su];
        bf.legal_counts.ptr[du] = lc;
        if (lc > 0) {
            std::memcpy(
                bf.scratch_desc.data() + du * 125U * 16U,
                bf.scratch_desc.data() + su * 125U * 16U,
                static_cast<std::size_t>(lc) * 16U
            );
        }
        std::memcpy(bf.desc_bk.ptr + du * 32U * 16U, bf.desc_bk.ptr + su * 32U * 16U, 32U * 16U);
        std::memcpy(
            bf.cand_action_id_bk.ptr + du * 32U,
            bf.cand_action_id_bk.ptr + su * 32U,
            32U * sizeof(i32)
        );
        bf.call_opp_u8.ptr[du] = bf.call_opp_u8.ptr[su];
        bf.riichi_opp_u8.ptr[du] = bf.riichi_opp_u8.ptr[su];
        bf.win_opp_u8.ptr[du] = bf.win_opp_u8.ptr[su];
    }

    void compact_descriptors(int cohort) noexcept {
        auto& bf = bufs_[cohort];
        int running = 0;
        int written = 0;
        int overflows = 0;
        for (int g = 0; g < batch_; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            if (lc <= 0) {
                bf.cand_offsets.ptr[g] = written;
                bf.legal_counts.ptr[g] = 0;
            } else if (running + lc <= bf.max_tc) {
                bf.cand_offsets.ptr[g] = written;
                const i8* src_d = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
                std::memcpy(
                    bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U,
                    src_d,
                    static_cast<std::size_t>(lc) * 16U
                );
                for (int i = 0; i < lc; ++i) {
                    bf.cand_action_id.ptr[written + i] = static_cast<u8>(src_d[i * 16]);
                    bf.cand_game_id.ptr[written + i] = g;
                }
                written += lc;
                running += lc;
            } else {
                // Overflow: keep offset in [0, max_tc], clamp dropped game cleanly to 0 legal slots
                // so no caller reads OOB, and record true candidate demand in actual_tc.
                bf.cand_offsets.ptr[g] = written;
                bf.legal_counts.ptr[g] = 0;
                std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
                std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
                ++overflows;
                running += lc;
            }
        }
        bf.actual_tc = running;
        bf.overflow_count = overflows;

        // Pad all unused tail slots [written, max_tc) to sentinel game_id = batch_
        // (masked out by segment_max/sum on TPU!), clearing stale data even after overflow.
        if (written < bf.max_tc) {
            const std::size_t rem = static_cast<std::size_t>(bf.max_tc - written);
            std::memset(
                bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U,
                0,
                rem * 16U
            );
            std::memset(bf.cand_action_id.ptr + static_cast<std::size_t>(written), 0, rem);
            for (int i = written; i < bf.max_tc; ++i) {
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
    int crn_group_ = 1;
    WorkPool pool_;

    std::vector<std::vector<State>> states_;
    std::vector<std::vector<u64>> seeds_;
    std::vector<std::vector<u32>> deals_;
    std::vector<std::vector<u64>> game_gen_;
    std::vector<CohortBuffers> bufs_;
    std::vector<State> fork_snaps_;
    std::vector<u32> fork_snap_deals_;
    std::vector<i32> fork_snap_live_walls_;
    std::vector<i32> fork_snap_meta_;  // [N * 4]: (src_cohort, game_idx, tick_meta, live_wall)
    int raw_k_default_k_ = 4;
    std::vector<std::unique_ptr<RawKFlatBuffer>> raw_k_bufs_;
};

}  // namespace hydra3::tpu_host
