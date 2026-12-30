#pragma once

#include "shanten_fast.hpp"

#ifndef HYDRA3_TPU_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_TPU_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HYDRA3_TPU_ALWAYS_INLINE inline
#endif
#endif

namespace hydra3::tpu_host {

using namespace mahcu;

struct EncodeActorTokensV72Work {
    const Tables& tables;
    const State& state;
    const RuleConfig& rules;
    const V72EncodeMeta& meta;
    bool public_view;
    u16* out_bf16;
    ShantenOutV71* shanten_out_opt;
    V72SharedForV73* v73_shared_opt;
    u16* out_v8_ext_bf16;
    v71_detail::ContextV71 ctx;
    ShantenOutV71 sh{};
    int actor = 0;
    int round_idx = 0;
    int round_wind = 0;
    int actor_sw = 0;
    int actor_mc = 0;
    int target = 0;
    int order[kPlayers] = {};
    int rank_of[kPlayers] = {};
    int opp_disc_cnt[3][kTileTypes] = {};
    int dealer = 0;
    int rstep = 0;
    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    u8 has_pf_ted[kPlayers] = {0U, 0U, 0U, 0U};
    u64 pf_ted_mask[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    int seat_post_riichi_push[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 early_soto_mask = 0ULL;
    int wall_rem = 0;
    int n_dora = 0;
    int seen[kTileTypes] = {};
    bool hero_is_tenpai_now = false;
    u16 bf_sh0 = 0;
    u16 bf_sh1 = 0;
    u64 dora_mask = 0ULL;
    i8 omote_dora_n[kTileTypes] = {};
    bool dora_match_v73 = true;
    u32 active_threat_mask = 0U;
    float tile_danger34[kTileTypes] = {};
    float opp_danger[3][kTileTypes] = {};
    bool want_v8_opp_danger = false;
    int hero_draws_left = 0;

    auto put(int row, int col, float v) noexcept {
        using namespace token_wire_detail;
        using namespace v71_detail;

        out_bf16[row * kTpuTokenWidthV72 + col] = float_to_bfloat16_bits(v);
    }

    EncodeActorTokensV72Work(
        const Tables& tables_,
        const State& state_,
        const RuleConfig& rules_,
        const V72EncodeMeta& meta_,
        bool public_view_,
        u16* out_bf16_,
        ShantenOutV71* shanten_out_opt_,
        V72SharedForV73* v73_shared_opt_,
        u16* out_v8_ext_bf16_
    )
        : tables(tables_),
          state(state_),
          rules(rules_),
          meta(meta_),
          public_view(public_view_),
          out_bf16(out_bf16_),
          shanten_out_opt(shanten_out_opt_),
          v73_shared_opt(v73_shared_opt_),
          out_v8_ext_bf16(out_v8_ext_bf16_) {}

    HYDRA3_TPU_ALWAYS_INLINE void stage1() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE void stage2() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE void stage3() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE void stage4() noexcept;
};

}  // namespace hydra3::tpu_host
