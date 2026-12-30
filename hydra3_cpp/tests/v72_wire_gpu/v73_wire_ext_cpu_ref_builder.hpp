#pragma once

#include <cstring>
#include <vector>

#include "wire_gpu_test_support.hpp"

struct V73CpuRefBuilder {
    const mahcu::TableSet* tables_ = nullptr;
    const mahcu::State* st_ = nullptr;
    const mahcu::RuleConfig* rules_ = nullptr;
    const mahcu::V72EncodeMeta* meta_ = nullptr;
    bool enable_s3_ = false;
    int max_events_ = 0;

    std::vector<mahcu::u16>* ref_tok72_ = nullptr;
    std::vector<mahcu::u16>* ref_ext_ = nullptr;
    std::vector<mahcu::u16>* ref_cf_dense_ = nullptr;
    std::vector<float>* ref_ropp_ = nullptr;
    std::vector<float>* ref_rtile_ = nullptr;
    std::vector<mahcu::u32>* ref_ev96_ = nullptr;
    int* ref_ev_len_ = nullptr;
    std::vector<mahcu::i8>* ref_desc_dense_ = nullptr;

    int actor = 0;
    int dealer = 0;
    int round_idx = 0;
    int round_wind = 0;
    int rlim = 0;
    int actor_sw = 0;
    int actor_mc = 0;
    int rstep = 0;
    bool actor_conc = false;
    bool actor_rii = false;
    bool active = false;
    int target = -1;
    int wall_rem = 0;
    int hero_draws_left = 0;
    int seen[34] = {};
    mahcu::u32 pub_red_mask = 0U;
    mahcu::u64 dora_mask = 0ULL;
    mahcu::i8 omote_dora[34] = {};
    mahcu::u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    mahcu::u64 post_rii_disc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    int pc_tsumo_streak[4] = {};
    int open_mc[4] = {};
    mahcu::u64 own_disc_mask[4] = {};
    int suit_disc_cnt[4][4] = {};
    int riichi_disc_slot[4] = {-1, -1, -1, -1};
    int seat_pr_push[4] = {};
    mahcu::ShantenOutV71 sh{};

    int live_cnt[34] = {};
    int unseen_total = 0;
    int n_opp_threat = 0;
    float max_d1_arr[34] = {};

    void compute(
        const mahcu::TableSet& ts,
        const mahcu::State& st,
        const mahcu::RuleConfig& rules,
        const mahcu::V72EncodeMeta& meta,
        int max_events,
        bool enable_s3,
        std::vector<mahcu::u16>& ref_tok72,
        std::vector<mahcu::u16>& ref_ext,
        std::vector<mahcu::u16>& ref_cf_dense,
        std::vector<float>& ref_ropp,
        std::vector<float>& ref_rtile,
        std::vector<mahcu::u32>& ref_ev96,
        int& ref_ev_len,
        std::vector<mahcu::i8>& ref_desc_dense
    );
    void encode_and_scan();
    void compute_opponents();
    void compute_active_and_candidates();

    static float bf_to_f(mahcu::u16 b) {
        return mahcu::v72_detail::bf16_bits_to_float(b);
    }

    static mahcu::u16 f_to_bf(float v) {
        return mahcu::token_wire_detail::float_to_bfloat16_bits(v);
    }

    static float clamp01(float x) {
        return std::min(1.0F, std::max(0.0F, x));
    }

    static float d4(int dist) {
        return clamp01(static_cast<float>(4 - dist) * 0.25F);
    }

    static float d6(mahcu::u8 dist) {
        return clamp01(static_cast<float>(6 - static_cast<int>(dist)) / 6.0F);
    }

    void put_ext(int r, int c, float v) {
        (*ref_ext_)[static_cast<std::size_t>(r * 16 + c)] = f_to_bf(v);
    }
};
