#pragma once

#include "pool_decl.hpp"

namespace hydra3::tpu_host {

inline BeliefSearchPool::BeliefSearchPool(
    const std::string& tables_dir,
    int batch_size,
    int num_threads,
    const RuleConfig& rules,
    int wire_version,
    int num_slots,
    bool packed_tok_pub
)
    : rules_(rules),
      batch_size_(batch_size > 0 ? batch_size : 512),
      wire_version_(validate_wire_version(wire_version)),
      max_events_(max_events_for_wire(wire_version_)),
      packed_tok_pub_(packed_tok_pub),
      pool_(num_threads > 0 ? num_threads : belief_detail::default_search_threads()) {
    validate_packed_tok_pub(wire_version_, packed_tok_pub_);
    if (num_slots < 1 || num_slots > kMaxSlots) {
        throw std::invalid_argument("BeliefSearchPool: num_slots must be in [1, 12]");
    }
    std::string err;
    if (!load_tables(tables_dir, table_set_, err)) {
        throw std::runtime_error("BeliefSearchPool: failed to load tables: " + err);
    }
    tables_ = table_set_.view;
    ecfg_.rules = rules_;
    ecfg_.fused_riichi = ecfg_.crn_round_wall_key = ecfg_.per_seat_draw_queues = true;
    ecfg_latch_ = ecfg_;
    ecfg_latch_.auto_round_end = false;
    meta_.privq_factorization_a = true;
    cert_rules_ = agari_cert_rules_from_rule_config(rules_, ecfg_.round_limit, kTargetScore * 100);
    for (int s = 0; s < num_slots; ++s) {
        slots_.emplace_back();
        slots_.back().init(batch_size_, wire_version_, packed_tok_pub_);
    }
}

inline void BeliefSearchPool::configure_step_defaults(
    const std::vector<int>& buckets,
    const float payoff[4]
) {
    if (buckets.empty()) {
        throw std::invalid_argument(
            "BeliefSearchPool::configure_step_defaults: buckets must not be empty"
        );
    }
    int prev_b = 0;
    for (const int b : buckets) {
        if (b <= 0) {
            throw std::invalid_argument(
                "BeliefSearchPool::configure_step_defaults: "
                "buckets must be positive"
            );
        }
        if (b <= prev_b) {
            throw std::invalid_argument(
                "BeliefSearchPool::configure_step_defaults: "
                "buckets must be strictly ascending"
            );
        }
        prev_b = b;
    }
    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(pf[i])) {
            throw std::invalid_argument(
                "BeliefSearchPool::configure_step_defaults: payoff must be finite"
            );
        }
    }
    cached_step_buckets_ = buckets;
    std::memcpy(cached_step_payoff_, pf, 4U * sizeof(float));
}

inline const std::vector<int>& BeliefSearchPool::cached_step_buckets() const noexcept {
    return cached_step_buckets_;
}

inline const float* BeliefSearchPool::cached_step_payoff() const noexcept {
    return cached_step_payoff_;
}

inline int BeliefSearchPool::step_chunk_for_work(int n_work) const noexcept {
    return compute_step_chunk(n_work);
}

inline std::vector<i32> BeliefSearchPool::pop_finished_roots(int slot) {
    auto& bk = slot_bank(slot);
    std::vector<i32> out;
    out.swap(bk.newly_done_roots);
    return out;
}

inline void BeliefSearchPool::load_vgrp(const std::string& path) {
    vgrp_.load_file(path);
}

inline void BeliefSearchPool::set_vgrp(const H3Grp2Mlp& m) {
    vgrp_ = m;
}

inline const H3Grp2Mlp& BeliefSearchPool::vgrp() const noexcept {
    return vgrp_;
}

inline int BeliefSearchPool::load_stage2_wave(
    int slot,
    const Stage2WaveInput& in,
    int active_bucket,
    bool auto_step_forced
) {
    auto& bk = slot_bank(slot);
    if (!in.root_states || !in.worlds_g_k_4x37 || !in.cand_actions_g_m || in.G <= 0 || in.m <= 0 ||
        in.K <= 0 || in.G * in.m * in.K > batch_size_) {
        throw std::invalid_argument("BeliefSearchPool::load_stage2_wave: invalid wave shape");
    }
    const int total = in.G * in.m * in.K;
    int eff_bucket =
        (active_bucket > 0 && active_bucket <= bk.capacity) ? active_bucket : bk.capacity;
    if (eff_bucket < total) {
        eff_bucket = bk.capacity;
    }
    bk.bind_pub_layout(eff_bucket);
    const float* pf = in.payoff ? in.payoff : kDefaultPayoffPl120;
    bk.n_lanes = total;
    bk.n_compacted = total;
    bk.n_roots = in.G;
    bk.root_active_cnt.assign(static_cast<std::size_t>(in.G), 0);
    bk.root_done_emitted.assign(static_cast<std::size_t>(in.G), 0U);
    bk.newly_done_roots.clear();
    for (int i = 0; i < total; ++i) {
        bk.active_orig_idx.ptr[i] = i;
    }
    std::atomic<int> act_cnt{0};
    const int load_chunk = belief_detail::compute_chunk(
        eff_bucket,
        pool_.num_threads(),
        (eff_bucket <= 2048) ? 8 : 16
    );
    pool_.parallel_for_dynamic(eff_bucket, load_chunk, [&](int lo, int hi) {
        int loc = 0;
        for (int lane = lo; lane < hi; ++lane) {
            bk.latched.ptr[lane] = bk.latched_term.ptr[lane] = 0U;
            bk.leaf_util.ptr[lane] = 0.0F;
            bk.max_ply.ptr[lane] = 0;
            bk.ply_done.ptr[lane] = 0;
            std::memset(bk.leaf_util4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
            std::memset(bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
            if (lane >= total) {
                bk.active.ptr[lane] = 0U;
                bk.root_seat.ptr[lane] = 0;
                bk.lane_root_local.ptr[lane] = -1;
                clear_lane_pub(bk, lane);
                continue;
            }
            const int k = lane % in.K, gm = lane / in.K, ai = gm % in.m, g = gm / in.m;
            const int gk = g * in.K + k, hero = in.root_states[g].current_player & 3;
            const i32 act = in.cand_actions_g_m[g * in.m + ai];
            bk.root_seat.ptr[lane] = hero;
            bk.lane_root_local.ptr[lane] = g;
            if ((in.world_valid_g_k && in.world_valid_g_k[gk] == 0U) || act < 0) {
                bk.active.ptr[lane] = 0U;
                clear_lane_pub(bk, lane);
                continue;
            }
            const int skw = in.src_kw_g_k ? in.src_kw_g_k[gk] : k;
            const int cix = in.copy_idx_g_k ? in.copy_idx_g_k[gk] : 0;
            const u64 salt = (static_cast<u64>(static_cast<u32>(skw)) << 16U) ^
                static_cast<u64>(static_cast<u32>(cix));
            const u64 wseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0x574F524C44ULL));
            const u64 cseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0xC0271E5EEDULL));
            State& s = bk.states[static_cast<std::size_t>(lane)];
            s = in.root_states[g];
            bk.seeds[static_cast<std::size_t>(lane)] = cseed;
            bk.deals[static_cast<std::size_t>(lane)] = 1U;
            if (!inject_world_into_state_cpu(
                    tables_,
                    rules_,
                    s,
                    hero,
                    in.worlds_g_k_4x37 + static_cast<std::size_t>(gk) * 148U,
                    wseed,
                    true
                )) {
                bk.active.ptr[lane] = 0U;
                clear_lane_pub(bk, lane);
                continue;
            }
            if (step_and_check_latch(bk, lane, act, hero, pf, false, false, auto_step_forced)) {
                ++loc;
                std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(g)])
                    .fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (loc != 0) {
            act_cnt.fetch_add(loc, std::memory_order_relaxed);
        }
    });
    if (eff_bucket < bk.capacity) {
        const auto eb = static_cast<std::size_t>(eff_bucket);
        const auto rem = static_cast<std::size_t>(bk.capacity - eff_bucket);
        std::memset(bk.active.ptr + eb, 0, rem);
        std::memset(bk.latched.ptr + eb, 0, rem);
        std::memset(bk.latched_term.ptr + eb, 0, rem);
        std::memset(bk.leaf_util.ptr + eb, 0, rem * sizeof(float));
        std::memset(bk.leaf_util4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
        std::memset(bk.leaf_rank4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
        std::memset(bk.root_seat.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.actor_seat.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.max_ply.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.ply_done.ptr + eb, 0, rem * sizeof(i32));
        std::fill_n(bk.lane_root_local.ptr + eb, rem, -1);
        std::fill_n(bk.cand_action_id_bk.ptr + eb * 32U, rem * 32U, -1);
    }
    (void)collect_newly_done_roots(bk);
    bk.n_active = act_cnt.load(std::memory_order_relaxed);
    return bk.n_active;
}

inline int BeliefSearchPool::load_stage2_wave_ragged(
    int slot,
    const Stage2WaveRaggedInput& in,
    int active_bucket,
    bool auto_step_forced,
    int min_bucket
) {
    auto& bk = slot_bank(slot);
    if (!in.root_states || !in.worlds_g_k_4x37 || !in.pair_root_idx || !in.pair_cand_actions ||
        in.G <= 0 || in.K <= 0 || in.n_pairs <= 0 ||
        static_cast<std::int64_t>(in.n_pairs) * static_cast<std::int64_t>(in.K) >
            static_cast<std::int64_t>(batch_size_)) {
        throw std::invalid_argument(
            "BeliefSearchPool::load_stage2_wave_ragged: invalid wave shape"
        );
    }
    if (min_bucket < 0 || min_bucket > bk.capacity) {
        throw std::out_of_range(
            "BeliefSearchPool::load_stage2_wave_ragged: min_bucket out of range"
        );
    }
    for (int p = 0; p < in.n_pairs; ++p) {
        const int r = in.pair_root_idx[p];
        if (r < 0 || r >= in.G) {
            throw std::out_of_range(
                "BeliefSearchPool::load_stage2_wave_ragged: "
                "pair_root_idx out of range"
            );
        }
    }
    const int total = in.n_pairs * in.K;
    int eff_bucket =
        (active_bucket > 0 && active_bucket <= bk.capacity) ? active_bucket : bk.capacity;
    if (eff_bucket < total) {
        eff_bucket = bk.capacity;
    }
    if (min_bucket > 0 && eff_bucket < min_bucket) {
        eff_bucket = min_bucket;
    }
    bk.bind_pub_layout(eff_bucket);
    const float* pf = in.payoff ? in.payoff : kDefaultPayoffPl120;
    bk.n_lanes = total;
    bk.n_compacted = total;
    bk.n_roots = in.G;
    bk.root_active_cnt.assign(static_cast<std::size_t>(in.G), 0);
    bk.root_done_emitted.assign(static_cast<std::size_t>(in.G), 0U);
    bk.newly_done_roots.clear();
    for (int i = 0; i < total; ++i) {
        bk.active_orig_idx.ptr[i] = i;
    }
    std::atomic<int> act_cnt{0};
    const int load_chunk = belief_detail::compute_chunk(
        eff_bucket,
        pool_.num_threads(),
        (eff_bucket <= 2048) ? 8 : 16
    );
    pool_.parallel_for_dynamic(eff_bucket, load_chunk, [&](int lo, int hi) {
        int loc = 0;
        for (int lane = lo; lane < hi; ++lane) {
            bk.latched.ptr[lane] = bk.latched_term.ptr[lane] = 0U;
            bk.leaf_util.ptr[lane] = 0.0F;
            bk.max_ply.ptr[lane] = 0;
            bk.ply_done.ptr[lane] = 0;
            std::memset(bk.leaf_util4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
            std::memset(bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
            if (lane >= total) {
                bk.active.ptr[lane] = 0U;
                bk.root_seat.ptr[lane] = 0;
                bk.lane_root_local.ptr[lane] = -1;
                clear_lane_pub(bk, lane);
                continue;
            }
            const int k = lane % in.K;
            const int p = lane / in.K;
            const int g = in.pair_root_idx[p];
            const int gk = g * in.K + k;
            const int hero = in.root_states[g].current_player & 3;
            const i32 act = in.pair_cand_actions[p];
            const i32 mp =
                (in.pair_max_ply != nullptr && in.pair_max_ply[p] > 0) ? in.pair_max_ply[p] : 0;
            bk.root_seat.ptr[lane] = hero;
            bk.lane_root_local.ptr[lane] = g;
            bk.max_ply.ptr[lane] = mp;
            if ((in.world_valid_g_k && in.world_valid_g_k[gk] == 0U) || act < 0) {
                bk.active.ptr[lane] = 0U;
                clear_lane_pub(bk, lane);
                continue;
            }
            const int skw = in.src_kw_g_k ? in.src_kw_g_k[gk] : k;
            const int cix = in.copy_idx_g_k ? in.copy_idx_g_k[gk] : 0;
            const u64 salt = (static_cast<u64>(static_cast<u32>(skw)) << 16U) ^
                static_cast<u64>(static_cast<u32>(cix));
            const u64 wseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0x574F524C44ULL));
            const u64 cseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0xC0271E5EEDULL));
            State& s = bk.states[static_cast<std::size_t>(lane)];
            s = in.root_states[g];
            bk.seeds[static_cast<std::size_t>(lane)] = cseed;
            bk.deals[static_cast<std::size_t>(lane)] = 1U;
            if (!inject_world_into_state_cpu(
                    tables_,
                    rules_,
                    s,
                    hero,
                    in.worlds_g_k_4x37 + static_cast<std::size_t>(gk) * 148U,
                    wseed,
                    true
                )) {
                bk.active.ptr[lane] = 0U;
                clear_lane_pub(bk, lane);
                continue;
            }
            if (step_and_check_latch(bk, lane, act, hero, pf, false, false, auto_step_forced)) {
                ++loc;
                std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(g)])
                    .fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (loc != 0) {
            act_cnt.fetch_add(loc, std::memory_order_relaxed);
        }
    });
    if (eff_bucket < bk.capacity) {
        const auto eb = static_cast<std::size_t>(eff_bucket);
        const auto rem = static_cast<std::size_t>(bk.capacity - eff_bucket);
        std::memset(bk.active.ptr + eb, 0, rem);
        std::memset(bk.latched.ptr + eb, 0, rem);
        std::memset(bk.latched_term.ptr + eb, 0, rem);
        std::memset(bk.leaf_util.ptr + eb, 0, rem * sizeof(float));
        std::memset(bk.leaf_util4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
        std::memset(bk.leaf_rank4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
        std::memset(bk.root_seat.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.actor_seat.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.max_ply.ptr + eb, 0, rem * sizeof(i32));
        std::memset(bk.ply_done.ptr + eb, 0, rem * sizeof(i32));
        std::fill_n(bk.lane_root_local.ptr + eb, rem, -1);
        std::fill_n(bk.cand_action_id_bk.ptr + eb * 32U, rem * 32U, -1);
    }
    (void)collect_newly_done_roots(bk);
    bk.n_active = act_cnt.load(std::memory_order_relaxed);
    return bk.n_active;
}

}  // namespace hydra3::tpu_host
