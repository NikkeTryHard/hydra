#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ext_eval_pool_tpu.hpp"
#include "mahcu_tpu_belief_search.hpp"
#include "mahcu_tpu_pool.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {
using namespace hydra3::tpu_host;

template <typename ExType, typename Fn>
bool expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const ExType&) {
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw unexpected exception: %s\n", label, e.what());
        return false;
    }
    std::fprintf(stderr, "FAIL: %s did not throw expected exception!\n", label);
    return false;
}

struct TvPendingStore {
    int cap = 0;
    int mev = 0;
    bool packed = false;
    bool with_ext = false;
    std::vector<u16> tok_pub;
    std::vector<u32> tok_tile;
    std::vector<u16> tok_meta;
    std::vector<u16> priv_extra;
    std::vector<u32> events;
    std::vector<i32> event_lens;
    std::vector<i8> ch_desc;
    std::vector<i8> seat;
    std::vector<float> weight;
    std::vector<float> u4;
    std::vector<u16> tok_ext;

    void init(int c, int max_ev, bool is_packed, bool has_ext, u8 fill_byte = 0U) {
        cap = c;
        mev = max_ev;
        packed = is_packed;
        with_ext = has_ext;
        const auto cu = static_cast<std::size_t>(c);
        tok_pub.assign(is_packed ? 0U : (cu * static_cast<std::size_t>(kTpuTokenFloatsV72)), 0U);
        tok_tile.assign(is_packed ? (cu * static_cast<std::size_t>(kTokTileU32Words)) : 0U, 0U);
        tok_meta.assign(is_packed ? (cu * static_cast<std::size_t>(kTokMetaU16Elems)) : 0U, 0U);
        priv_extra.assign(cu * 39U * 16U, 0U);
        events.assign(cu * static_cast<std::size_t>(max_ev), 0U);
        event_lens.assign(cu, 0);
        ch_desc.assign(cu * 16U, 0);
        seat.assign(cu, 0);
        weight.assign(cu, 0.0F);
        u4.assign(cu * 4U, 0.0F);
        tok_ext.assign(has_ext ? (cu * static_cast<std::size_t>(kTpuTokExtFloatsV73)) : 0U, 0U);
        if (fill_byte != 0U) {
            auto fill_vec = [fill_byte](auto& v) {
                if (!v.empty()) {
                    std::memset(v.data(), fill_byte, v.size() * sizeof(v[0]));
                }
            };
            fill_vec(tok_pub);
            fill_vec(tok_tile);
            fill_vec(tok_meta);
            fill_vec(priv_extra);
            fill_vec(events);
            fill_vec(event_lens);
            fill_vec(ch_desc);
            fill_vec(seat);
            fill_vec(weight);
            fill_vec(u4);
            fill_vec(tok_ext);
        }
    }

    void grow(int new_cap) {
        if (new_cap <= cap) {
            return;
        }
        const auto nu = static_cast<std::size_t>(new_cap);
        if (packed) {
            tok_tile.resize(nu * static_cast<std::size_t>(kTokTileU32Words), 0U);
            tok_meta.resize(nu * static_cast<std::size_t>(kTokMetaU16Elems), 0U);
        } else {
            tok_pub.resize(nu * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        }
        priv_extra.resize(nu * 39U * 16U, 0U);
        events.resize(nu * static_cast<std::size_t>(mev), 0U);
        event_lens.resize(nu, 0);
        ch_desc.resize(nu * 16U, 0);
        seat.resize(nu, 0);
        weight.resize(nu, 0.0F);
        u4.resize(nu * 4U, 0.0F);
        if (with_ext) {
            tok_ext.resize(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
        }
        cap = new_cap;
    }

    TvPendingPoolPointers ptrs() noexcept {
        TvPendingPoolPointers p{};
        p.cap = cap;
        p.max_events = mev;
        p.tok_pub = packed ? nullptr : tok_pub.data();
        p.tok_tile_u32 = packed ? tok_tile.data() : nullptr;
        p.tok_meta_u16 = packed ? tok_meta.data() : nullptr;
        p.packed_tok_pub = packed;
        p.priv_extra = priv_extra.data();
        p.events = events.data();
        p.event_lens = event_lens.data();
        p.ch_desc = ch_desc.data();
        p.seat = seat.data();
        p.weight = weight.data();
        p.u4 = u4.data();
        p.tok_ext = with_ext ? tok_ext.data() : nullptr;
        return p;
    }
};

struct TvRingStore {
    int cap = 0;
    int mev = 0;
    bool packed = false;
    bool with_ext = false;
    std::vector<u16> tok_pub;
    std::vector<u32> tok_tile;
    std::vector<u16> tok_meta;
    std::vector<u16> priv_extra;
    std::vector<u32> events;
    std::vector<i32> event_lens;
    std::vector<i8> ch_desc;
    std::vector<float> ret;
    std::vector<float> rk4;
    std::vector<i8> seat;
    std::vector<i8> rank4;
    std::vector<float> weight;
    std::vector<float> u4;
    std::vector<u16> tok_ext;

    void init(int c, int max_ev, bool is_packed, bool has_ext) {
        cap = c;
        mev = max_ev;
        packed = is_packed;
        with_ext = has_ext;
        const auto cu = static_cast<std::size_t>(c);
        tok_pub.assign(is_packed ? 0U : (cu * static_cast<std::size_t>(kTpuTokenFloatsV72)), 0U);
        tok_tile.assign(is_packed ? (cu * static_cast<std::size_t>(kTokTileU32Words)) : 0U, 0U);
        tok_meta.assign(is_packed ? (cu * static_cast<std::size_t>(kTokMetaU16Elems)) : 0U, 0U);
        priv_extra.assign(cu * 39U * 16U, 0U);
        events.assign(cu * static_cast<std::size_t>(max_ev), 0U);
        event_lens.assign(cu, 0);
        ch_desc.assign(cu * 16U, 0);
        ret.assign(cu, 0.0F);
        rk4.assign(cu * 16U, 0.0F);
        seat.assign(cu, 0);
        rank4.assign(cu * 4U, 0);
        weight.assign(cu, 0.0F);
        u4.assign(cu * 4U, 0.0F);
        tok_ext.assign(has_ext ? (cu * static_cast<std::size_t>(kTpuTokExtFloatsV73)) : 0U, 0U);
    }

    TvVerifiedRingPointers ptrs() noexcept {
        TvVerifiedRingPointers r{};
        r.cap = cap;
        r.max_events = mev;
        r.tok_pub = packed ? nullptr : tok_pub.data();
        r.tok_tile_u32 = packed ? tok_tile.data() : nullptr;
        r.tok_meta_u16 = packed ? tok_meta.data() : nullptr;
        r.packed_tok_pub = packed;
        r.priv_extra = priv_extra.data();
        r.events = events.data();
        r.event_lens = event_lens.data();
        r.ch_desc = ch_desc.data();
        r.ret = ret.data();
        r.rk4 = rk4.data();
        r.seat = seat.data();
        r.rank4 = rank4.data();
        r.weight = weight.data();
        r.u4 = u4.data();
        r.tok_ext = with_ext ? tok_ext.data() : nullptr;
        return r;
    }
};

struct RefOppSlotCount37 {
    i32 sk = 0;
    int cnt = 0;
};

struct RefRoute37 {
    std::array<i32, 3> b_slots{0, 0, 0};
    int n_strag = 0;
    int n_distinct = 0;
    int counts[4] = {0, 0, 0, 0};
    bool overflow = false;
};

int t34_perm_face(int f, const int pi[3]) noexcept;
int t34_perm_t37(int t, const int pi[3]) noexcept;
int t34_perm_act(int a, const int pi[3]) noexcept;
u16 t34_perm_meld(u16 mw, const int pi[3]) noexcept;
u16 t34_perm_river(u16 rv, const int pi[3]) noexcept;
State t34_perm_state_full(const State& src, const int pi[3]) noexcept;
void t34_set_hand_tiles(State& st, int p, const std::vector<int>& tiles) noexcept;
int ext_test_pick_det_cand_idx(
    const mahcu::State& st,
    const std::int32_t* cand_actions,
    int lc
) noexcept;
bool test_ext_eval_mixed_seat_patterns(const std::string& tables_dir);
bool test_ext_eval_hanchan_snap_exact_resume(const std::string& tables_dir);
bool test_search_slot_leaf_util4_invariants(const std::string& tables_dir);
bool test_step_defaults_and_scaled_threads_parity(const std::string& tables_dir);
bool test_wave143a_fix_c_primitives(const std::string& tables_dir);
bool test_wave145d_packed_tok_pub_wiring(const std::string& tables_dir);
bool test_wave146f_packed_tv_bridge(const std::string& tables_dir);
bool test_resample_unseen_wall_crn_forks(const std::string& tables_dir);
constexpr int B37 = 128;
int p_face(int f, const int pi[3]);
int p_t37(int t, const int pi[3]);
int p_act(int a, const int pi[3]);
u16 p_meld(u16 mw, const int pi[3]);
u16 p_river(u16 rv, const int pi[3]);
State perm_state_full(const State& src, const int pi[3]);
void sanitize_s3_tok_pub(std::vector<u16>& tok);
u32 perm_pub_event(u32 w, const int pi[3]);
void make_syn_hand(State& st, int p, const std::vector<int>& tiles);
void init_syn_claim(State& st, int tgt, int lp, int dora_ind, int act);
void harvest_s3_live_states(const std::string& tables_dir, std::vector<State>& s3_states);
RefRoute37 compute_ref_3opp_route(
    const CohortBuffers& bf_cur,
    const i32* seat_ptr,
    const i32* repl_ptr,
    const std::array<i32, 3>& def_pal,
    const int caps[4],
    std::vector<u8>& out_bid,
    std::vector<i32>& out_ss
);
void fill_regime_slots(
    int regime,
    int cohort,
    std::vector<i32>& seat_slots,
    std::vector<i32>& repl_slots,
    std::vector<u8>& hmask
);
bool verify_wave143a_ext_eval_pause_resume(
    const std::string& tables_dir,
    std::vector<u64>& base_uids,
    int& total_pauses,
    int& max_hold_seen
);
bool verify_wave143a_slot_defaults_and_ragged_wave(
    const std::string& tables_dir,
    int& mid_wave_harvests
);
bool verify_wave145d_packed_wire_part1(
    const std::string& tables_dir,
    std::size_t& out_ref_tw_init,
    std::size_t& out_pk_tw_init,
    double& out_sp_ratio,
    int& out_sp_bucket_drops
);
bool verify_wave145d_packed_wire_part2(
    const std::string& tables_dir,
    std::size_t& out_r1_ref_total,
    std::size_t& out_r1_pk_total,
    int& out_total_tv_captured
);
bool verify_wave146f_tv_capture_guards(const std::string& tables_dir);
bool test_opening_hand_shared_tiles(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_wire_bit_parity_v72(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_crn_fork_wall_pairing(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_multi_wave_fork_snap_freeze(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_factorization_a_privq_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_layer2_stop_at_kyoku_freeze(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_oversampled_candidates_and_indexed_forks(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_black_called_aka5_meld_red_flag(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_crn_group_shared_quad_wall_and_reset_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_chankan_red_safety_and_eval_quad_seed_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_wire_expansion_score_ladder_and_features(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_tpu4_clone_crn_pairs_stale_reset_guards(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_tpu5_compact_descriptors_overflow_tail_zeroing(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_per_seat_queues_draw_sync(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_vr2_aivat_20channels_and_ura_kan(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_vr2_imag_deals_and_capture(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_tpu_def1_live_wall_kyoku_boundary(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_b2a_ippatsu_river_and_draw_order(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_b2b_opponent_meld_dora_and_red5(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_b2c_public_ryuuiisou_guard(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_tpu_def3_workpool_reentrancy_guard(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_prelaunch_bug_gate_regressions(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_stage2b_wire128_parity_and_dama_yaku(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_stage2b_zero_abi_slots_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_stage_s4_wire73_gate_g2(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_s3_suit_equivariance_flush_d1(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_h3grp2_mlp_standalone_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_vr3_imag_deal_anti_disjointness(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_vr3_aivat28_zero_mean_and_rollout(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_vr3_draw_cv37_unseen_accounting(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_infoset_leak_fuzzer(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_s3_permutation_equivariance_fuzzer(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_encode_belief_false_skip_parity(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_report5_wire8_breakthroughs(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_wave52a_fused_pack_stage_and_tv_uniform(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_wave57a_single_barrier_league_and_bridge(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool test_wave64a_single_barrier_3opp_split(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
);
bool verify_stage_s4_open_yaku_and_bucketa(const std::string& tables_dir, MahCuTpuPool& pool);
bool verify_report5_wire8_pool_parity(
    const std::string& tables_dir,
    const Tables& tbl34,
    const RuleConfig& rules34,
    const V72EncodeMeta& meta34,
    std::vector<State>& live_v8_states,
    int& out_v6_v8_mm,
    int& out_v8_ext_nonzero
);
bool verify_report5_wire8_features(
    const Tables& tbl34,
    const RuleConfig& rules34,
    const V72EncodeMeta& meta34,
    std::vector<State>& live_v8_states,
    int v6_v8_mm,
    int v8_ext_nonzero
);
bool verify_wave57a_tv_bridge(
    MahCuTpuPool& p_ref,
    int B36,
    std::size_t bu36,
    std::size_t evu36,
    std::vector<u8>& hero_mask,
    int& bridge_mm,
    int& bridge_sel_total
);
bool verify_wave64a_summary(
    int split_mm,
    int gids_mm,
    int comb_mm,
    int rk_mm,
    int stats_mm,
    int spin_mm,
    int ovf_mm,
    int exc_mm,
    const int seen_regime[4],
    u32 kyoku_cnt37,
    u32 term_cnt37,
    int n_strag_total37,
    u32 ev_trunc_total37
);
bool verify_wave52a_tv_uniform(
    MahCuTpuPool& p_fus,
    int B35,
    std::size_t bu35,
    std::size_t evu,
    int& tv_mm,
    int& tv_total_sel
);
}  // namespace hydra3_tpu_tests::mahcu_tpu_host
