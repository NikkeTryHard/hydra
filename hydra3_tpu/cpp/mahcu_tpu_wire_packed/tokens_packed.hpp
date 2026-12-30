#pragma once
#include "stage2b_encoder.hpp"

namespace hydra3::tpu_host {

inline void encode_actor_tokens_v72_packed(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u32* out_tok_tile_u32,
    u16* out_tok_meta_u16,
    ShantenOutV71* shanten_out_opt = nullptr,
    V72SharedForV73* v73_shared_opt = nullptr,
    u16* out_v8_ext_bf16 = nullptr
) noexcept {
    using namespace tok_packed_detail;
    using namespace v71_detail;

    std::memset(out_tok_tile_u32, 0, static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32));
    std::memset(out_tok_meta_u16, 0, static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16));
    if (out_v8_ext_bf16 != nullptr) {
        std::memset(out_v8_ext_bf16, 0, static_cast<std::size_t>(kTpuTokExtFloatsV8) * sizeof(u16));
    }
    u32* const s2 = out_tok_tile_u32 + kTokTileS2Offset;
    for (int k = 0; k < 4; ++k) {
        s2[kTokTileS2DamaRowIdsOff + k] = 0xFFFFFFFFU;
    }

    ContextV71 ctx;
    prepare_context_v71(state, public_view, ctx);
    ShantenOutV71 sh;
    compute_shanten_v71_fast_cpu(tables, state, ctx, public_view, sh);
    if (shanten_out_opt != nullptr) {
        *shanten_out_opt = sh;
    }
    const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
    s2[kTokTileS2InvDuOff] = std::bit_cast<u32>(1.0F / flt(du));

    int seen[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        seen[f] = static_cast<int>(ctx.tiles_seen[f]);
    }
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    u64 dora_mask = 0ULL;
    i8 omote_dora_n[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_mask |= 1ULL << static_cast<u32>(df);
            ++omote_dora_n[df];
        }
    }
    bool dora_match_v73 = true;
    if (v73_shared_opt != nullptr) {
        for (int d = n_dora; d < kMaxDoraIndicators; ++d) {
            if (state.round.dora_indicators[d] >= 0) {
                dora_match_v73 = false;
                break;
            }
        }
    }

    RiverHistPacked rh{};
    scan_rivers_packed(state, ctx, rh);
    const bool want_v8_opp =
        (out_v8_ext_bf16 != nullptr) && !public_view && ctx.active && ctx.is_discard_node;
    TilePassOut tpo{};
    encode_tile_words_0_to_108(
        state,
        ctx,
        sh,
        rh,
        seen,
        dora_mask,
        public_view,
        want_v8_opp,
        out_tok_tile_u32,
        tpo
    );

    int order[kPlayers];
    rank_order(state.round, order);
    int rank_of[kPlayers] = {};
    for (int r = 0; r < kPlayers; ++r) {
        rank_of[order[r]] = r + 1;
    }
    const int wall_rem =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((ctx.actor + 1) & 3);
    const int hero_draws_left = (wall_rem + 3 - ((ctx.actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm = clampf(fdiv_exact(flt(hero_draws_left), 18.0F), 0.0F, 1.0F);

    encode_meta_v71_seats(state, ctx, sh, public_view, rank_of, out_tok_meta_u16);
    encode_meta_match_row(
        state,
        rules,
        meta,
        ctx,
        sh,
        rh,
        public_view,
        order,
        rank_of,
        hero_draws_norm,
        out_tok_meta_u16 + 4 * kTpuTokenWidthV72
    );
    v72_detail::ScoreLadderGrades sl_opp[3] = {};
    encode_meta_v72_seats(
        state,
        ctx,
        rh,
        tpo.hero_is_tenpai_now,
        order,
        rank_of,
        hero_draws_norm,
        out_tok_meta_u16,
        sl_opp
    );

    if (v73_shared_opt != nullptr) {
        v73_shared_opt->valid = true;
        v73_shared_opt->public_view = public_view;
        v73_shared_opt->seen_exact = dora_match_v73;
        v73_shared_opt->has_ryukyoku = false;
        v73_shared_opt->has_offered_win = false;
        v73_shared_opt->actor = ctx.actor;
        v73_shared_opt->pub_red_mask =
            rules.use_red_fives ? static_cast<u32>(ctx.pub_red_mask) : 0U;
        v73_shared_opt->dora_mask = dora_mask;
        std::memcpy(v73_shared_opt->seen, seen, sizeof(seen));
        std::memcpy(v73_shared_opt->omote_dora, omote_dora_n, sizeof(omote_dora_n));
        std::memcpy(v73_shared_opt->passed_mask, rh.passed_mask, sizeof(rh.passed_mask));
        std::memcpy(
            v73_shared_opt->post_riichi_disc,
            rh.post_riichi_disc,
            sizeof(rh.post_riichi_disc)
        );
        std::memcpy(
            v73_shared_opt->pc_tsumo_streak,
            rh.pc_tsumo_streak,
            sizeof(rh.pc_tsumo_streak)
        );
        std::memcpy(v73_shared_opt->first_pr_slot, rh.first_pr_slot, sizeof(rh.first_pr_slot));
        std::memcpy(v73_shared_opt->own_disc_mask, ctx.own_disc_mask, sizeof(ctx.own_disc_mask));
        std::memcpy(
            v73_shared_opt->riichi_disc_slot,
            ctx.riichi_disc_slot,
            sizeof(ctx.riichi_disc_slot)
        );
        std::memcpy(v73_shared_opt->suit_disc_cnt, ctx.suit_disc_cnt, sizeof(ctx.suit_disc_cnt));
        std::memcpy(
            v73_shared_opt->seat_post_riichi_push,
            rh.seat_post_riichi_push,
            sizeof(rh.seat_post_riichi_push)
        );
        std::memcpy(v73_shared_opt->open_mc, rh.open_mc, sizeof(rh.open_mc));
        std::memcpy(v73_shared_opt->genbutsu_full, rh.genbutsu_full, sizeof(rh.genbutsu_full));
        std::memcpy(v73_shared_opt->sl_opp, sl_opp, sizeof(sl_opp));
        std::memcpy(v73_shared_opt->order, order, sizeof(order));
        v73_shared_opt->hero_rank = rank_of[ctx.actor] - 1;
        v73_shared_opt->tenpai_ev_mask = 0ULL;
    }

    if (!public_view && ctx.active) {
        if (want_v8_opp) {
            encode_v8_ext16_reversibility(
                state,
                ctx.actor,
                tpo.opp_danger,
                rh.active_threat_mask,
                out_v8_ext_bf16
            );
        }
        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );
        encode_stage2b_ryukyoku_and_win(
            state,
            rules,
            ctx.actor,
            wall_rem,
            cert_rules,
            live_or_unseen,
            dora_match_v73,
            out_tok_meta_u16,
            v73_shared_opt
        );
        encode_stage2b_dama_and_claim(
            tables,
            state,
            rules,
            ctx,
            sh,
            rh,
            tpo,
            live_or_unseen,
            unseen_total,
            wall_rem,
            hero_draws_left,
            dora_match_v73,
            cert_rules,
            out_tok_tile_u32,
            out_tok_meta_u16,
            v73_shared_opt,
            out_v8_ext_bf16
        );
    }
}

inline void encode_v8_ext16_tokens_packed(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u32* out_tok_tile_u32,
    u16* out_tok_meta_u16,
    u16* out_tok_ext_39x16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    encode_actor_tokens_v72_packed(
        tables,
        state,
        rules,
        meta,
        public_view,
        out_tok_tile_u32,
        out_tok_meta_u16,
        shanten_out_opt,
        nullptr,
        out_tok_ext_39x16
    );
}

}  // namespace hydra3::tpu_host
