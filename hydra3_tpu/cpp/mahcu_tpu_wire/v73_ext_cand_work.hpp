#pragma once

#include "priv_extra_v72.hpp"

#ifndef HYDRA3_TPU_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_TPU_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HYDRA3_TPU_ALWAYS_INLINE inline
#endif
#endif

namespace hydra3::tpu_host {

using namespace mahcu;

struct EncodeV73ExtAndCandFeatWork {
    const Tables& tables;
    const State& state;
    const RuleConfig& rules;
    const V72EncodeMeta& meta;
    const ShantenOutV71& sh;
    const i8* desc_bk_32x16;
    int legal_count;
    int ev_len_v73;
    bool public_view;
    u16* out_tok_ext_39x16;
    u16* out_cand_feat_32x16;
    const V72SharedForV73* v73_shared_opt;
    bool do_cand = false;
    int actor = 0;
    int dealer = 0;
    int round_idx = 0;
    int round_wind = 0;
    int rlim = 0;
    int actor_sw = 0;
    int actor_mc = 0;
    bool actor_concealed = false;
    bool actor_riichi = false;
    bool active = false;
    int target = 0;
    int wall_rem = 0;
    int hero_draws_left = 0;
    bool use_shared = false;
    bool use_shared_seen = false;
    int seen[kTileTypes] = {};
    u32 pub_red_mask = 0U;
    u64 dora_mask = 0ULL;
    i8 omote_dora[kTileTypes] = {};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    u64 own_disc_mask[kPlayers] = {};
    int riichi_disc_slot[kPlayers] = {-1, -1, -1, -1};
    int suit_disc_cnt[kPlayers][4] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 genbutsu_full[3] = {};
    v72_detail::ScoreLadderGrades sl_opp[3] = {};
    int order[kPlayers] = {};
    int hero_rank = 0;
    int live_or_unseen[kTileTypes] = {};
    int unseen_total = 0;
    int seat_post_call_ted[kPlayers] = {};
    u64 hero_held_mask = 0ULL;
    int n_opp_threat = 0;
    float max_danger_1meld[kTileTypes] = {};
    i8 h37[kTileTypesWithRed] = {};
    const u16* cur_melds = nullptr;
    v73_fast::BaseYakuDistCtx hero_yd_ctx;
    int hero_dora = 0;
    int hero_aka = 0;
    bool is_discard_node = false;
    AgariCertRuleParams cert_rules;
    CandFeatV73Ctx cf_ctx = {};

    auto put_ext(int row, int col, float v) noexcept {
        using namespace token_wire_detail;
        using namespace v71_detail;

        if (out_tok_ext_39x16 != nullptr) {
            out_tok_ext_39x16
                [static_cast<std::size_t>(row) * kTpuTokExtColsV73 +
                 static_cast<std::size_t>(col)] = float_to_bfloat16_bits(v);
        }
    }

    auto put_cf(int cand, int col, float v) noexcept {
        using namespace token_wire_detail;
        using namespace v71_detail;

        if (out_cand_feat_32x16 != nullptr) {
            out_cand_feat_32x16
                [static_cast<std::size_t>(cand) * kTpuCandFeatColsV73 +
                 static_cast<std::size_t>(col)] = float_to_bfloat16_bits(v);
        }
    }

    EncodeV73ExtAndCandFeatWork(
        const Tables& tables_,
        const State& state_,
        const RuleConfig& rules_,
        const V72EncodeMeta& meta_,
        const ShantenOutV71& sh_,
        const i8* desc_bk_32x16_,
        int legal_count_,
        int ev_len_v73_,
        bool public_view_,
        u16* out_tok_ext_39x16_,
        u16* out_cand_feat_32x16_,
        const V72SharedForV73* v73_shared_opt_
    )
        : tables(tables_),
          state(state_),
          rules(rules_),
          meta(meta_),
          sh(sh_),
          desc_bk_32x16(desc_bk_32x16_),
          legal_count(legal_count_),
          ev_len_v73(ev_len_v73_),
          public_view(public_view_),
          out_tok_ext_39x16(out_tok_ext_39x16_),
          out_cand_feat_32x16(out_cand_feat_32x16_),
          v73_shared_opt(v73_shared_opt_) {}

    HYDRA3_TPU_ALWAYS_INLINE bool stage1() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE bool stage2() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE void stage3() noexcept;
};

}  // namespace hydra3::tpu_host
