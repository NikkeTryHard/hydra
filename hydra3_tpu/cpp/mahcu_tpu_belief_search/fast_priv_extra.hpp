#pragma once

#include "repair.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

struct FastPrivExtraRootCtx {
    int hero = 0;
    int wall_rem = 0;
    int n_ind = 1;
    int n_sl = 0;
    int slots[kPhysicalTiles] = {};
    int ura_slot_pos[kMaxDoraIndicators] = {-1, -1, -1, -1, -1};
    int dora_mult[kTileTypes] = {};
    i8 omote_dora_i8[kTileTypes] = {};
    i8 root_omote_dora[kTileTypes] = {};
    int hero_hand[kTileTypes] = {};
    int opp_mc[3] = {};
    int opp_meld_dora[3] = {};
    int opp_meld_red[3] = {};
    u64 opp_base_fur_mask[3] = {};
    bool opp_riichi[3] = {};
    bool opp_riichi_eff[3] = {};
    bool opp_conc[3] = {};
    bool has_claim_fur_check[3] = {};
    bool claim_ron_open[3] = {};
    bool claim_is_ankan = false;
    bool claim_auto_yaku = false;
    bool is_houtei = false;
    bool any_opp_riichi = false;
    int claim_tgt = -1;
    int claim_tt = -1;
};

inline void build_fast_priv_extra_root_ctx(
    const State& root,
    const RuleConfig& rules,
    FastPrivExtraRootCtx& ctx
) noexcept {
    ctx = FastPrivExtraRootCtx{};
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        ctx.ura_slot_pos[i] = -1;
    }
    const int hero = static_cast<int>(root.current_player) & 3;
    ctx.hero = hero;
    const int ld = static_cast<int>(root.round.last_deck_ix);
    const int nd = static_cast<int>(root.round.next_deck_ix);
    ctx.wall_rem = clamp_int(nd - ld + 1, 0, 70);
    ctx.is_houtei = root.round.is_haitei || live_wall_is_empty(root);

    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(root.players.n_kan[p]);
    }
    tot_kan = std::min(tot_kan, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(root.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    ctx.n_ind = n_dora;
    const int next_ix = clamp_int(nd, -1, kPhysicalTiles - 1);
    const bool psq = (root.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;
    int n_sl = 0;
    for (int d = 0; d <= hi_c; ++d) {
        const bool drn =
            psq && d >= kDeadWallTiles && static_cast<u8>(root.round.deck[d]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(d, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            if ((d & 1) == 0 && d < kFirstDoraIndicatorIndex) {
                const int ui = (kFirstDoraIndicatorIndex - 1 - d) >> 1;
                if (ui >= 0 && ui < n_dora && ui < kMaxDoraIndicators) {
                    ctx.ura_slot_pos[ui] = n_sl;
                }
            }
            ctx.slots[n_sl++] = d;
        }
    }
    ctx.n_sl = n_sl;

    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(root.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            ++ctx.dora_mult[df];
            ++ctx.omote_dora_i8[df];
        }
    }
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(root.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++ctx.root_omote_dora[dora_of_indicator(to_tile_type(di))];
        }
    }
    for (int f = 0; f < kTileTypes; ++f) {
        ctx.hero_hand[f] = static_cast<int>(root.players.hand[hero][f]);
    }

    const int tgt = root.round.target;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = root.round.kan_declared;
    const int last_p = root.round.last_player;
    const bool claim_valid = has_tgt && last_p >= 0 && last_p < kPlayers;
    const int dist_h = claim_valid ? ((hero - last_p + 4) & 3) : 0;
    const int tt = has_tgt ? to_tile_type(tgt) : -1;
    const bool h_ron = (root.legal_action_mask[kActionRon] != 0U);
    ctx.claim_tgt = tgt;
    ctx.claim_tt = tt;
    ctx.claim_auto_yaku = root.round.is_haitei || kan_decl;
    if (claim_valid && kan_decl) {
        for (int m = 0; m < std::min<int>(root.players.meld_counts[last_p], kMaxMelds); ++m) {
            const u16 mw = root.players.melds[last_p][m];
            ctx.claim_is_ankan |=
                (!meld_is_empty(mw) && meld_target_type(mw) == tt && meld_is_closed_kan(mw));
        }
    }

    const bool use_red = rules.use_red_fives;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        const int op_mc = static_cast<int>(root.players.meld_counts[op]);
        ctx.opp_mc[o] = op_mc;
        ctx.opp_riichi[o] = root.players.riichi[op];
        ctx.opp_riichi_eff[o] = root.players.riichi[op] || root.players.riichi_declared[op];
        ctx.any_opp_riichi |= ctx.opp_riichi[o];
        ctx.opp_conc[o] = root.players.is_hand_concealed[op];
        int meld_dora = 0;
        int meld_red = 0;
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = root.players.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                meld_dora += ctx.dora_mult[lo] + ctx.dora_mult[lo + 1] + ctx.dora_mult[lo + 2];
            } else if (tf >= 0 && tf < kTileTypes) {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                meld_dora += mult * ctx.dora_mult[tf];
            }
            if (use_red && meld_contains_red(mw)) {
                ++meld_red;
            }
        }
        ctx.opp_meld_dora[o] = meld_dora;
        ctx.opp_meld_red[o] = meld_red;

        u64 rmask = 0ULL;
        for (int i = 0; i < std::min<int>(root.players.discard_counts[op], kMaxRiverTiles); ++i) {
            const u16 e = root.players.river[op][i];
            if (e != kEmptyRiver) {
                rmask |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        for_each_river_overflow_discard(root, op, [&](int t, bool /*claimed*/) {
            rmask |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        const u64 pr_disc = compute_opp_pass_furiten_mask(root, op);
        ctx.opp_base_fur_mask[o] = rmask | pr_disc;
        ctx.has_claim_fur_check[o] = claim_valid && op != last_p;
        ctx.claim_ron_open[o] = h_ron && (((op - last_p + 4) & 3) > dist_h);
    }
}

// 100% bit-exact fast path for inject_world_into_state_cpu +
// encode_priv_extra_v72 when privq_factorization_a=true and !compute_dealin
// (zero State copy, zero deck shuffle).
inline void encode_priv_extra_from_world_fast(
    const Tables& tables,
    const RuleConfig& rules,
    const State& root,
    const FastPrivExtraRootCtx& ctx,
    const u8* w4x37,
    u16* out_extra_39x16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    std::memset(
        out_extra_39x16,
        0,
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    auto put = [&](int row, int col16, float v) {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = float_to_bfloat16_bits(v);
    };

    int wall_bag[kTileTypes] = {};
    u32 unseen_red_mask = 0U;
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    const int n_sl = ctx.n_sl;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        const int take = std::min<int>(static_cast<int>(wbag[t]), n_sl - wr);
        if (take > 0) {
            wall_bag[to_tile_type(t)] += take;
            if (is_red_tile(t)) {
                unseen_red_mask |= static_cast<u32>(1U << static_cast<u32>(t - 34));
            }
            wr += take;
        }
    }
    const int wall_red5 = ((unseen_red_mask & 1U) ? 1 : 0) + ((unseen_red_mask & 2U) ? 1 : 0) +
        ((unseen_red_mask & 4U) ? 1 : 0);

    i8 opp_h34[3][kTileTypes] = {};
    u64 opp_waits[3] = {};
    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_wait_live_arr[3] = {};
    bool opp_fur_arr[3] = {};
    bool opp_tenpai_arr[3] = {};
    int hero_deal_in_to_opp[3] = {};
    int total_opp_tenpai = 0;
    int n_opps_iishanten = 0;
    int n_opps_dama_tenpai = 0;
    bool any_opp_furiten_tenpai = false;
    int sum_opp_dora_plus_red = 0;
    int max_opp_dora_plus_red = 0;
    int min_opp_shanten = 14;
    int sum_opp_live_waits = 0;
    int sum_opp_red5 = 0;

    for (int o = 0; o < 3; ++o) {
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[t] = static_cast<i8>(src[t]);
        }
        int opp_dora = ctx.opp_meld_dora[o];
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int cnt = static_cast<int>(src[f]) + ((rf >= 0) ? static_cast<int>(src[rf]) : 0);
            opp_h34[o][f] = static_cast<i8>(cnt);
            opp_dora += cnt * ctx.dora_mult[f];
        }
        const int red_cnt = ctx.opp_meld_red[o] + static_cast<int>(src[34]) +
            static_cast<int>(src[35]) + static_cast<int>(src[36]);

        u64 wmask = 0ULL;
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        opp_waits[o] = wmask;

        const int opp_sh = vr2_detail::shanten_counts34_fast(tables, opp_h34[o], ctx.opp_mc[o]);
        const bool tenpai = (wmask != 0ULL);
        bool fur = ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[o][f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const int op = (ctx.hero + 1 + o) & 3;
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }

        int opp_wait_live = 0;
        int deal_in_o = 0;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            opp_wait_live += wall_bag[f];
            if (!fur) {
                deal_in_o += ctx.hero_hand[f];
            }
        }

        opp_sh_arr[o] = opp_sh;
        opp_dora_arr[o] = opp_dora;
        opp_red_arr[o] = red_cnt;
        opp_wait_live_arr[o] = opp_wait_live;
        opp_fur_arr[o] = fur;
        opp_tenpai_arr[o] = tenpai;
        hero_deal_in_to_opp[o] = deal_in_o;

        if (tenpai) {
            ++total_opp_tenpai;
            if (!ctx.opp_riichi[o] && ctx.opp_conc[o]) {
                ++n_opps_dama_tenpai;
            }
            if (fur) {
                any_opp_furiten_tenpai = true;
            }
        }
        if (opp_sh == 1) {
            ++n_opps_iishanten;
        }
        const int dr = opp_dora + red_cnt;
        sum_opp_dora_plus_red += dr;
        if (dr > max_opp_dora_plus_red) {
            max_opp_dora_plus_red = dr;
        }
        if (opp_sh < min_opp_shanten) {
            min_opp_shanten = opp_sh;
        }
        sum_opp_live_waits += opp_wait_live;
        sum_opp_red5 += red_cnt;
    }

    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        bool any_opp_wait = false;
        bool any_nf_danger = false;
        bool any_rii_wait = false;
        bool any_dama_wait = false;
        int max_dora_wait = 0;
        for (int o = 0; o < 3; ++o) {
            put(f, o, static_cast<float>(opp_h34[o][f]) * 0.25F);
            const bool w = ((opp_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            put(f, 4 + o, w ? 1.0F : 0.0F);
            const bool nfd = w && !opp_fur_arr[o];
            put(f, 8 + o, nfd ? 1.0F : 0.0F);
            if (w) {
                any_opp_wait = true;
                if (ctx.opp_riichi[o]) {
                    any_rii_wait = true;
                } else if (ctx.opp_conc[o]) {
                    any_dama_wait = true;
                }
            }
            if (nfd) {
                any_nf_danger = true;
                const int dr = opp_dora_arr[o] + opp_red_arr[o];
                if (dr > max_dora_wait) {
                    max_dora_wait = dr;
                }
            }
        }
        put(f, 3, static_cast<float>(wall_bag[f]) * 0.25F);
        put(f, 11, any_nf_danger ? 1.0F : 0.0F);
        put(f, 12, clampf(static_cast<float>(max_dora_wait) * 0.125F, 0.0F, 1.0F));
        put(f, 13, any_rii_wait ? 1.0F : 0.0F);
        put(f, 14, any_dama_wait ? 1.0F : 0.0F);
        if (any_opp_wait) {
            hero_deal_in_cnt += ctx.hero_hand[f];
        }
        if (any_nf_danger) {
            hero_nonfuriten_deal_in_cnt += ctx.hero_hand[f];
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int row = 35 + o;
        put(row, 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row, 1, clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        put(row, 2, opp_tenpai_arr[o] ? 1.0F : 0.0F);
        put(row, 3, opp_fur_arr[o] ? 1.0F : 0.0F);
        put(row, 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put(row, 5, clampf(static_cast<float>(opp_dora_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row, 7, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        put(row,
            8,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        put(row, 9, opp_sh_arr[o] == 1 ? 1.0F : 0.0F);
        put(row, 10, (opp_tenpai_arr[o] && !ctx.opp_riichi[o] && ctx.opp_conc[o]) ? 1.0F : 0.0F);
        put(row,
            11,
            clampf(static_cast<float>(opp_dora_arr[o] + opp_red_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            12,
            !opp_fur_arr[o]
                ? clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F)
                : 0.0F);
    }

    put(34, 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    put(34, 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(34, 8, hero_nonfuriten_deal_in_cnt > 0 ? 1.0F : 0.0F);
    put(34, 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(34, 10, clampf(static_cast<float>(sum_opp_dora_plus_red) * 0.125F, 0.0F, 1.0F));
    put(34, 11, clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(34, 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);

    put(38, 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, 2, fdiv_exact(static_cast<float>(ctx.wall_rem), 70.0F));
    put(38, 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(38, 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
