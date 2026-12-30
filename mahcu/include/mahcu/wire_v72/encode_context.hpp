#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72/constants.hpp"
#include "mahcu/token_wire_v72/detail.hpp"
#include "mahcu/v72_wire_features_v2.hpp"

namespace mahcu {

struct V72EncodeContext {
    const Tables* tables;
    const State* state;
    const RuleConfig* rules;
    const V72EncodeMeta* meta;
    bool public_view;
    u16* out_bf16;
    ShantenOutV71* shanten_out_opt;
    u16* base64;
    int actor = 0;
    int dealer = 0;
    int round_idx = 0;
    int round_wind = 0;
    int n_dora = 1;
    int rstep = 0;
    int seen[kTileTypes] = {};
    bool hero_is_tenpai_now = false;
    u16 bf_sh0 = 0;
    u16 bf_sh1 = 0;
    u64 dora_mask = 0ULL;
    int opp_disc_cnt[3][kTileTypes] = {};
    int (*opp_first_slot)[kTileTypes];
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    float uncalled_recency[3][kTileTypes] = {};
    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    u8 has_pf_ted[kPlayers] = {0U, 0U, 0U, 0U};
    u64 pf_ted_mask[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int seat_red5_disc_cnt[kPlayers] = {};
    u64 own_disc_mask[kPlayers] = {};
    int riichi_disc_slot[kPlayers] = {-1, -1, -1, -1};
    int suit_disc_cnt[kPlayers][4] = {};
    u64 early_soto_mask = 0ULL;
    int open_mc[kPlayers] = {};
    u64 genbutsu_full[3] = {};
    int wall_rem = 0;
    int hero_draws_left = 0;
    float hero_draws_norm = 0.0F;

    V72EncodeContext(
        const Tables& t,
        const State& s,
        const RuleConfig& r,
        const V72EncodeMeta& m,
        bool pv,
        u16* out,
        ShantenOutV71* sh,
        u16* base64_buf,
        int (*opp_first_slot_buf)[kTileTypes]
    ) noexcept
        : tables(&t),
          state(&s),
          rules(&r),
          meta(&m),
          public_view(pv),
          out_bf16(out),
          shanten_out_opt(sh),
          base64(base64_buf),
          opp_first_slot(opp_first_slot_buf) {}

    void put(int row, int col, float value) noexcept {
        out_bf16[row * kTokenWidthV72 + col] = token_wire_detail::float_to_bfloat16_bits(value);
    }
};

}  // namespace mahcu
