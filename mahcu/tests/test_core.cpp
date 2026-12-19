// Minimal self-test for the core: table loading, hand predicates and shanten.
// The real behavioural gate is tests/parity_mahjax.py; this binary exists so
// the C++ build fails loudly before a Python process is involved.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mahcu/engine.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/yaku.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (!condition) {
        std::printf("FAIL %s\n", label);
        ++failures;
    }
}

// Builds a 37-face count vector from 0-33 faces; 34-36 are red fives.
void hand_from_tiles(const std::vector<int>& tiles, mahcu::i8* hand) {
    for (int face = 0; face < mahcu::kTileTypesWithRed; ++face) {
        hand[face] = 0;
    }
    for (const int tile : tiles) {
        hand[tile] = static_cast<mahcu::i8>(hand[tile] + 1);
    }
}

// `State` has padding bytes after RoundState.dealer and after its trailing
// bools. Assignments may copy indeterminate padding, so zero only the padding
// before a byte comparison; every semantic field still participates.
void clear_state_padding(mahcu::State& state) {
    auto* round = reinterpret_cast<unsigned char*>(&state.round);
    constexpr std::size_t dealer_end =
        offsetof(mahcu::RoundState, dealer) + sizeof(mahcu::RoundState::dealer);
    constexpr std::size_t order_points = offsetof(mahcu::RoundState, order_points);
    std::memset(round + dealer_end, 0, order_points - dealer_end);
    constexpr std::size_t last_field =
        offsetof(mahcu::RoundState, can_robbing_kan) + sizeof(mahcu::RoundState::can_robbing_kan);
    std::memset(round + last_field, 0, sizeof(mahcu::RoundState) - last_field);
}

bool states_identical(mahcu::State left, mahcu::State right) {
    clear_state_padding(left);
    clear_state_padding(right);
    return std::memcmp(&left, &right, sizeof(mahcu::State)) == 0;
}

// The production path prepares a wall only when a step actually transitions.
// Build the same wall for the reference step on every decision and compare the
// full state, including the deal counter, for a long self-play run.
void check_lazy_wall_path(const mahcu::Tables& tables) {
    mahcu::EngineConfig config;
    constexpr mahcu::u64 seed = 0x51A7E5C3D2B1F009ULL;
    mahcu::State lazy{};
    mahcu::State prepared{};
    mahcu::u32 lazy_deal = 0;
    mahcu::u32 prepared_deal = 0;
    mahcu::reset_with_seed(tables, lazy, seed, lazy_deal, config);
    mahcu::reset_with_seed(tables, prepared, seed, prepared_deal, config);
    mahcu::WallRng policy{0xC0FFEE123456789ULL};
    for (int step = 0; step < 500; ++step) {
        if (!states_identical(lazy, prepared)) {
            const auto* left = reinterpret_cast<const unsigned char*>(&lazy);
            const auto* right = reinterpret_cast<const unsigned char*>(&prepared);
            std::size_t offset = 0;
            while (offset < sizeof(mahcu::State) && left[offset] == right[offset]) {
                ++offset;
            }
            std::printf(
                "lazy mismatch step=%d deal_lazy=%u deal_prepared=%u first_byte=%zu\n",
                step,
                lazy_deal,
                prepared_deal,
                offset
            );
            std::printf(
                "  lazy current_player=%d step_count=%d round=%d\n",
                lazy.current_player,
                lazy.step_count,
                lazy.round.round
            );
            std::printf(
                "  prep current_player=%d step_count=%d round=%d\n",
                prepared.current_player,
                prepared.step_count,
                prepared.round.round
            );
            check(false, "lazy wall path matches prepared step");
            return;
        }
        if (lazy.terminated || lazy.truncated) {
            mahcu::reset_with_seed(tables, lazy, seed, lazy_deal, config);
            mahcu::reset_with_seed(tables, prepared, seed, prepared_deal, config);
        }
        const int action = mahcu::choose_self_play_action(lazy, policy);
        mahcu::WallSlot slot;
        mahcu::prepare_next_wall(tables, config.rules, seed, prepared_deal, slot);
        mahcu::step(tables, prepared, action, slot.round, config);
        mahcu::step_with_seed(tables, lazy, action, seed, lazy_deal, config);
        prepared_deal = lazy_deal;
    }
    check(true, "lazy wall path matches prepared step");
}

bool is_tenpai(const mahcu::Tables& tables, const std::vector<int>& tiles) {
    mahcu::i8 hand[mahcu::kTileTypesWithRed];
    hand_from_tiles(tiles, hand);
    return mahcu::hand_is_tenpai(tables, hand);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string directory = argc > 1 ? argv[1] : "mahcu/assets";
    mahcu::TableSet set;
    std::string error;
    if (!mahcu::load_tables(directory, set, error)) {
        std::printf("FAIL tables: %s\n", error.c_str());
        return 1;
    }
    const mahcu::Tables& tables = set.view;

    // 8m/8p/8s are simples; a rank-7 bound regression silently adds
    // AllTerminalsAndHonors to hands whose winning tile is an eight.
    check(mahcu::is_tanyao_tile(6), "7m is a simple");
    check(mahcu::is_tanyao_tile(7), "8m is a simple");
    check(mahcu::is_tanyao_tile(16), "8p is a simple");
    check(mahcu::is_tanyao_tile(25), "8s is a simple");
    check(!mahcu::is_tanyao_tile(0), "1m is not a simple");
    check(!mahcu::is_tanyao_tile(8), "9m is not a simple");
    check(!mahcu::is_tanyao_tile(27), "honours are not simples");

    check_lazy_wall_path(tables);

    check(
        is_tenpai(tables, {9, 10, 11, 12, 13, 14, 18, 19, 20, 27, 27, 3, 5}),
        "tenpai on a standard wait"
    );
    check(
        !is_tenpai(tables, {0, 0, 0, 0, 9, 10, 11, 12, 13, 14, 18, 19, 20}),
        "four copies are not a wait"
    );
    check(
        !is_tenpai(tables, {30, 30, 30, 30, 27, 27, 27, 28, 28, 28, 29, 29, 29}),
        "four winds plus triplets is not tenpai"
    );
    check(is_tenpai(tables, {4, 34, 0, 0, 8, 8, 9, 9, 17, 17, 18, 18, 33}), "red five wait");
    const std::vector<int> orphans = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    check(is_tenpai(tables, orphans), "thirteen orphans wait");

    mahcu::i8 complete[mahcu::kTileTypesWithRed];
    hand_from_tiles({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 4}, complete);
    mahcu::i32 counts[mahcu::kTileTypes];
    mahcu::hand_to_34(complete, counts);
    check(mahcu::shanten_number(tables, counts) == -1, "complete hand is -1 shanten");
    check(mahcu::hand_can_tsumo(tables, complete), "complete hand wins");

    // Regression checks for fast_prove_not_riichi soundness (zero false negatives).
    auto check_riichi_sound = [&](const std::vector<int>& tiles, const char* label) {
        mahcu::i8 h[mahcu::kTileTypesWithRed];
        hand_from_tiles(tiles, h);
        mahcu::u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        check(mahcu::swar::pack_hand37(h, hm, hp, hs, hz, tot) && tot == 14, label);
        check(mahcu::hand_can_riichi(tables, h), label);
        check(!mahcu::swar::fast_prove_not_riichi(tables, hm, hp, hs, hz), label);
    };
    // Case B1, with ra 1, base_pairs 2, and a suit wait: shanpon on two suit
    // pairs plus an honor singleton.
    check_riichi_sound(
        {0, 1, 2, 3, 3, 5, 6, 7, 13, 13, 15, 16, 17, 31},
        "fast_prove_not_riichi shanpon suit pairs"
    );
    // Case B2, with a complete suit discard, ra 2, and base_pairs 1: discard from
    // a complete 111m to leave 11m, and wait in p.
    check_riichi_sound(
        {0, 0, 0, 10, 12, 14, 15, 16, 21, 22, 23, 24, 25, 26},
        "fast_prove_not_riichi complete triplet suit discard"
    );
    // Two incomplete groups, with h1 equal to 2: four complete melds and two
    // honor singletons, a tanki wait.
    check_riichi_sound(
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19, 20, 27, 28},
        "fast_prove_not_riichi two honor singletons tanki"
    );

    // P0.1: Exhaustive 1,953,125-code suit_flags check + live Houou-2025 noten riichi regression.
    {
        bool suit_exact_ok = true;
        for (int code = 0; code < static_cast<int>(mahcu::kSuitCodeCount); ++code) {
            int rem = code;
            bool exp_one_draw = false;
            for (int rank = 8; rank >= 0; --rank) {
                const int digit = rem % 5;
                rem /= 5;
                if (digit < 4 && mahcu::hand_shape_is_melds(tables, code + mahcu::pow5(rank))) {
                    exp_one_draw = true;
                    break;
                }
            }
            const mahcu::u8 flags = mahcu::suit_shape_flags(tables, code);
            const bool got_one_draw = (flags & mahcu::kSuitOneDraw) != 0U;
            if (got_one_draw != exp_one_draw) {
                suit_exact_ok = false;
                break;
            }
        }
        check(suit_exact_ok, "exhaustive 5^9 kSuitOneDraw exact");

        mahcu::i8 noten_h[mahcu::kTileTypesWithRed];
        hand_from_tiles({3, 3, 5, 11, 11, 12, 13, 15, 15, 15, 15, 22, 23, 24}, noten_h);
        check(!mahcu::hand_can_riichi(tables, noten_h), "Houou-2025 446m 33457777p 567s noten");
        mahcu::u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        check(
            mahcu::swar::pack_hand37(noten_h, hm, hp, hs, hz, tot) && tot == 14 &&
                mahcu::swar::fast_prove_not_riichi(tables, hm, hp, hs, hz),
            "SWAR fast_prove_not_riichi rejects Houou-2025 hand"
        );
    }

    // P0.2: Post-riichi waited-tile ankan forbidden (11123m 678p 678s 99s + 1m).
    {
        mahcu::i8 h_pre[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 1, 2, 14, 15, 16, 23, 24, 25, 26, 26}, h_pre);
        bool orig_cw[mahcu::kTileTypes] = {};
        mahcu::hand_can_win_all(tables, h_pre, orig_cw);
        check(orig_cw[0], "11123m waits on 1m");
        mahcu::i8 h_quad[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 0, 1, 2, 14, 15, 16, 23, 24, 25, 26, 26}, h_quad);
        check(
            !mahcu::hand_can_closed_kan_after_riichi(tables, h_quad, 0, orig_cw),
            "post-riichi waited-tile ankan forbidden"
        );
        mahcu::i8 h_ok_pre[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 12, 13, 14, 24, 25, 26, 19, 20, 8, 8}, h_ok_pre);
        bool ok_cw[mahcu::kTileTypes] = {};
        mahcu::hand_can_win_all(tables, h_ok_pre, ok_cw);
        mahcu::i8 h_ok_quad[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 0, 12, 13, 14, 24, 25, 26, 19, 20, 8, 8}, h_ok_quad);
        check(
            mahcu::hand_can_closed_kan_after_riichi(tables, h_ok_quad, 0, ok_cw),
            "post-riichi non-waited ankan allowed"
        );
    }

    // P1.1: suufon renda priority over Pon + pao_active confirming-meld open check + P2.2 honor tanki fu.
    {
        mahcu::State sf{};
        mahcu::reset_state(sf);
        sf.round.next_deck_ix = mahcu::kFirstDrawIndex - mahcu::kPlayers;
        sf.current_player = 3;
        for (int p = 0; p < 3; ++p) {
            sf.players.discard_counts[p] = 1;
            sf.players.river[p][0] = mahcu::river_pack_discard(27, false, false);
        }
        sf.players.hand[3][27] = 1;
        sf.players.hand_with_red[3][27] = 1;
        sf.round.last_draw = 27;
        sf.players.hand[1][27] = 2;
        sf.players.hand_with_red[1][27] = 2;
        mahcu::discard(sf, tables, 27, mahcu::RuleConfig{});
        check(sf.players.legal_action_mask[1][mahcu::kActionPon] == 0, "suufon blocks Pon");
        check(sf.round.draw_next, "suufon proceeds to abortive draw");
        mahcu::draw(sf, tables, mahcu::RuleConfig{});
        check(
            sf.legal_action_mask[mahcu::kActionKyuushu] != 0,
            "suufon triggers abortive draw prompt"
        );

        mahcu::State pao{};
        mahcu::reset_state(pao);
        pao.players.meld_counts[0] = 3;
        pao.players.melds[0][0] = mahcu::meld_make(mahcu::kActionPon, 31, 1);
        pao.players.melds[0][1] = mahcu::meld_make(mahcu::kActionPon, 32, 2);
        pao.players.melds[0][2] = mahcu::meld_make(33 + mahcu::kTileTypesWithRed, 33, 0);
        int liable = -1;
        check(!mahcu::pao_active(pao, 0, liable), "pao false when confirming 3rd dragon is ankan");

        pao.players.melds[0][0] = mahcu::meld_make(31 + mahcu::kTileTypesWithRed, 31, 0);
        pao.players.melds[0][1] = mahcu::meld_make(mahcu::kActionPon, 32, 1);
        pao.players.melds[0][2] = mahcu::meld_make(mahcu::kActionPon, 33, 2);
        check(
            mahcu::pao_active(pao, 0, liable) && liable == 2,
            "pao blames open confirming 3rd dragon pon"
        );

        mahcu::i8 yh[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 30}, yh);
        mahcu::u16 ym[mahcu::kMaxMelds] = {
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
        };
        mahcu::i8 dora0[mahcu::kTileTypes] = {};
        mahcu::YakuBreakdown bd{};
        const mahcu::YakuValue yv =
            mahcu::yaku_evaluate(tables, yh, ym, 0, 30, false, true, 0, 1, dora0, true, &bd);
        check(yv.has_yaku && bd.base_fu == 10, "honor tanki adds exact +2 fu");
    }

    // P0.3 & P0.7: token_wire 345/567 red-5 chi, init_wind + tie-break rank, riichi_called, offered_drawn.
    {
        mahcu::State ws{};
        mahcu::reset_state(ws);
        ws.round.score[0] = 250;
        ws.round.score[1] = 250;
        ws.round.score[2] = 300;
        ws.round.score[3] = 200;
        ws.round.init_wind[0] = 2;
        ws.round.init_wind[1] = 0;
        ws.round.init_wind[2] = 1;
        ws.round.init_wind[3] = 3;
        ws.current_player = 0;
        ws.players.meld_counts[1] = 1;
        ws.players.melds[1][0] = mahcu::meld_make(mahcu::kActionChiLRed, 2, 3);
        ws.players.meld_counts[2] = 1;
        ws.players.melds[2][0] = mahcu::meld_make(mahcu::kActionChiRRed, 15, 3);
        ws.players.discard_counts[3] = 1;
        ws.players.river[3][0] = mahcu::river_mark_claimed(
            mahcu::river_pack_discard(18, true, true),
            mahcu::kActionPon,
            1
        );
        ws.round.last_player = 3;
        ws.round.target = 18;
        ws.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        ws.players.legal_action_mask[0][mahcu::kActionPass] = 1;
        ws.legal_action_mask[mahcu::kActionPon] = 1;
        ws.legal_action_mask[mahcu::kActionPass] = 1;

        std::vector<float> tok(static_cast<std::size_t>(mahcu::kTokenFloats), 0.0F);
        std::vector<mahcu::i32> desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts), -1);
        mahcu::encode_actor_tokens(ws, tok.data());
        mahcu::encode_action_descriptors(ws, desc.data());

        check(tok[4 * mahcu::kTokenWidth + 5] == 1.0F, "345m red-5 marks 5m");
        check(tok[3 * mahcu::kTokenWidth + 5] == 0.0F, "345m red-5 does not mark 4m");
        check(tok[13 * mahcu::kTokenWidth + 5] == 1.0F, "567p red-5 marks 5p");
        check(tok[14 * mahcu::kTokenWidth + 5] == 0.0F, "567p red-5 does not mark 6p");
        check(tok[18 * mahcu::kTokenWidth + mahcu::kTokenReservedFeature] == 1.0F, "riichi col47");
        check(
            tok[(mahcu::kTokenSeatToken + 3) * mahcu::kTokenWidth + 20] == 1.0F,
            "seat riichi_called col20"
        );
        check(
            std::abs(tok[mahcu::kTokenSeatToken * mahcu::kTokenWidth + 13] - 2.0F / 3.0F) < 1e-6F,
            "init_wind col13"
        );
        check(
            std::abs(tok[mahcu::kTokenSeatToken * mahcu::kTokenWidth + 5] - 2.0F / 3.0F) < 1e-6F,
            "Kamicha tie-broken rank col5"
        );
        check(
            std::abs(tok[mahcu::kTokenMatchToken * mahcu::kTokenWidth + 14] - 2.0F / 3.0F) < 1e-6F,
            "Kamicha tie-broken match rank col14"
        );
        check(
            desc[mahcu::kActionPon * mahcu::kActionDescriptorWidth + 5] == 1,
            "riichi offered_drawn"
        );
    }

    // v8 multi-ruleset tests: defaults, Majsoul triple-ron, 4x single-double yakuman,
    // per-yakuman ron & tsumo pao (incl. Daisuushii 2x), Kokushi ankan chankan,
    // M-League rules, 12+5 rule vector, and A-03 B2_pub zero-private-leak swap.
    {
        const mahcu::RuleConfig tenhou = mahcu::RuleConfig::tenhou_houou();
        const mahcu::RuleConfig majsoul = mahcu::RuleConfig::majsoul_throne();
        const mahcu::RuleConfig mleague = mahcu::RuleConfig::mleague();
        check(
            tenhou.enable_triple_ron_abort && !tenhou.enable_single_double_yakuman,
            "tenhou flags"
        );
        check(
            !majsoul.enable_triple_ron_abort && majsoul.enable_single_double_yakuman &&
                majsoul.enable_per_yakuman_pao && majsoul.enable_kokushi_ankan_chankan &&
                !majsoul.multi_ron_all_honba && !majsoul.enable_suukantsu_pao &&
                !majsoul.enable_kiriage_mangan,
            "majsoul flags"
        );
        check(
            !mleague.allow_double_ron && !mleague.enable_special_abortive_draw &&
                !mleague.enable_triple_ron_abort && mleague.enable_per_yakuman_pao &&
                mleague.enable_kiriage_mangan && !mleague.enable_tobi &&
                !mleague.enable_west_round && !mleague.enable_agariyame &&
                !mleague.enable_nagashi_mangan && mleague.enable_kokushi_ankan_chankan,
            "mleague flags"
        );

        // 1) Kiriage Mangan scoring (runtime table keeps static analyzers from folding).
        struct ScoreCase {
            mahcu::i32 fan;
            mahcu::i32 fu;
            bool kiriage;
            mahcu::i32 expected;
            const char* label;
        };

        const ScoreCase score_cases[] = {
            {4, 30, false, 1920, "4-30 no kiriage"},
            {4, 30, true, 2000, "4-30 kiriage mangan"},
            {3, 60, false, 1920, "3-60 no kiriage"},
            {3, 60, true, 2000, "3-60 kiriage mangan"},
            {3, 50, true, 1600, "3-50 stays 1600 under kiriage"},
        };
        for (const ScoreCase& sc : score_cases) {
            check(mahcu::yaku_score(sc.fan, sc.fu, sc.kiriage) == sc.expected, sc.label);
        }

        // 2) All 4 single-double yakuman hands (Tenhou=1 vs Majsoul=2) + non-double controls.
        const mahcu::u16 empty_melds[mahcu::kMaxMelds] = {
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
            mahcu::kEmptyMeld,
        };
        const mahcu::i8 zero_dora[mahcu::kTileTypes] = {};
        auto eval_ym = [&](const std::vector<int>& tiles,
                           const mahcu::u16* melds,
                           int n_meld,
                           int win_tile,
                           bool is_ron,
                           bool dbl) {
            mahcu::i8 h[mahcu::kTileTypesWithRed];
            hand_from_tiles(tiles, h);
            return mahcu::yaku_evaluate(
                tables,
                h,
                melds,
                n_meld,
                win_tile,
                false,
                is_ron,
                0,
                1,
                zero_dora,
                true,
                nullptr,
                dbl
            );
        };
        // 2a) Suuankou Tanki vs standard Suuankou shanpon tsumo (use simples so not Chinroutou).
        const auto suu_tanki_1 = eval_ym(
            {1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 16, 19},
            empty_melds,
            0,
            19,
            true,
            false
        );
        const auto suu_tanki_2 =
            eval_ym({1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 16, 19}, empty_melds, 0, 19, true, true);
        const auto suu_shanpon_2 = eval_ym(
            {1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 19, 19},
            empty_melds,
            0,
            16,
            false,
            true
        );
        check(suu_tanki_1.fu == 0 && suu_tanki_1.fan == 1, "suuankou tanki single on tenhou");
        check(suu_tanki_2.fu == 0 && suu_tanki_2.fan == 2, "suuankou tanki double on majsoul");
        check(suu_shanpon_2.fu == 0 && suu_shanpon_2.fan == 1, "suuankou shanpon stays single");

        // 2b) Junsei Chuuren (9-wait) vs standard Chuuren.
        const auto chuuren9_1 =
            eval_ym({0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8}, empty_melds, 0, 4, true, false);
        const auto chuuren9_2 =
            eval_ym({0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8}, empty_melds, 0, 4, true, true);
        const auto chuuren1_2 =
            eval_ym({0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 8}, empty_melds, 0, 8, true, true);
        check(chuuren9_1.fu == 0 && chuuren9_1.fan == 1, "junsei chuuren single on tenhou");
        check(chuuren9_2.fu == 0 && chuuren9_2.fan == 2, "junsei chuuren double on majsoul");
        check(chuuren1_2.fu == 0 && chuuren1_2.fan == 1, "standard chuuren stays single");

        // 2c) Kokushi 13-wait vs single-wait Kokushi.
        const auto kok13_1 = eval_ym(orphans, empty_melds, 0, 0, true, false);
        const auto kok13_2 = eval_ym(orphans, empty_melds, 0, 0, true, true);
        const auto kok1_2 = eval_ym(
            {0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32},
            empty_melds,
            0,
            33,
            true,
            true
        );
        check(kok13_1.fu == 0 && kok13_1.fan == 1, "kokushi 13-wait single on tenhou");
        check(kok13_2.fu == 0 && kok13_2.fan == 2, "kokushi 13-wait double on majsoul");
        check(kok1_2.fu == 0 && kok1_2.fan == 1, "kokushi 1-wait stays single");

        // 2d) Daisuushii vs Shousuushii (with open wind pons to isolate from Suuankou/Tsuuiisou).
        const mahcu::u16 wind_melds[mahcu::kMaxMelds] = {
            mahcu::meld_make(mahcu::kActionPon, 27, 1),
            mahcu::meld_make(mahcu::kActionPon, 28, 2),
            mahcu::meld_make(mahcu::kActionPon, 29, 3),
            mahcu::kEmptyMeld,
        };
        const auto daisuu_1 = eval_ym({30, 30, 30, 0}, wind_melds, 3, 0, true, false);
        const auto daisuu_2 = eval_ym({30, 30, 30, 0}, wind_melds, 3, 0, true, true);
        const auto shousuu_2 = eval_ym({30, 30, 0, 1}, wind_melds, 3, 2, true, true);
        check(daisuu_1.fu == 0 && daisuu_1.fan == 1, "daisuushii single on tenhou");
        check(daisuu_2.fu == 0 && daisuu_2.fan == 2, "daisuushii double on majsoul");
        check(shousuu_2.fu == 0 && shousuu_2.fan == 1, "shousuushii stays single");

        // 3) Triple-ron abort (Tenhou) vs triple-ron paid (Majsoul) + Atamahane (M-League).
        auto make_multi_ron_state = [](int num_winners) {
            mahcu::State st{};
            mahcu::reset_state(st);
            st.round.dealer = 0;
            st.round.last_player = 0;
            st.round.honba = 1;
            st.round.kyotaku = 2;
            st.current_player = 1;
            for (int p = 1; p <= num_winners; ++p) {
                st.players.legal_action_mask[p][mahcu::kActionRon] = 1;
                st.players.has_yaku[p][mahcu::kWinCurrentTile] = 1;
                st.players.fan[p][mahcu::kWinCurrentTile] = 1;
                st.players.fu[p][mahcu::kWinCurrentTile] = 30;
            }
            st.players.legal_action_mask[1][mahcu::kActionPass] = 1;
            mahcu::sync_env_mask(st);
            return st;
        };
        {
            mahcu::State st = make_multi_ron_state(3);
            mahcu::ron(st, tenhou);
            mahcu::ron(st, tenhou);
            mahcu::ron(st, tenhou);
            check(
                st.round.terminated_round == 0 && st.legal_action_mask[mahcu::kActionKyuushu] != 0,
                "tenhou triple ron aborts"
            );
        }
        {
            mahcu::State st = make_multi_ron_state(3);
            mahcu::ron(st, majsoul);
            mahcu::ron(st, majsoul);
            mahcu::ron(st, majsoul);
            check(st.round.terminated_round == 1, "majsoul triple ron settles");
            check(
                st.players.has_won[1] != 0 && st.players.has_won[2] != 0 &&
                    st.players.has_won[3] != 0,
                "majsoul triple ron all three win"
            );
            // Non-dealer 1-30 = 10; seat 1 gets 10 + 3 (honba) + 20 (kyotaku) = 33;
            // seats 2 & 3 get 10 each (Atamahane honba -> multi_ron_all_honba == false).
            check(
                st.rewards[0] == -33.0F && st.rewards[1] == 33.0F && st.rewards[2] == 10.0F &&
                    st.rewards[3] == 10.0F,
                "majsoul triple ron atamahane honba & kyotaku payout"
            );
        }
        {
            mahcu::State st = make_multi_ron_state(2);
            mahcu::ron(st, mleague);
            check(
                st.round.terminated_round == 1 && st.players.has_won[1] != 0 &&
                    st.players.has_won[2] == 0,
                "mleague atamahane settles immediately on first ron"
            );
        }

        // 4) Per-yakuman pao on BOTH ron() and tsumo(), incl. Daisuushii 2x pao.
        auto make_pao_state = [](bool daisuushii, int fan, bool is_tsumo) {
            mahcu::State st{};
            mahcu::reset_state(st);
            st.round.dealer = 0;
            st.current_player = 1;
            st.round.last_player = 3;
            st.round.honba = 1;
            st.round.kyotaku = 0;
            if (daisuushii) {
                st.round.honba = 0;
                st.players.meld_counts[1] = 4;
                st.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 27, 2);
                st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionPon, 28, 3);
                st.players.melds[1][2] = mahcu::meld_make(mahcu::kActionPon, 29, 2);
                // Confirming 4th wind from relative +1 -> (1 + 1) % 4 == seat 2.
                st.players.melds[1][3] = mahcu::meld_make(mahcu::kActionPon, 30, 1);
            } else {
                st.players.meld_counts[1] = 3;
                st.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 31, 2);
                st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionPon, 32, 3);
                // Confirming 3rd dragon from relative +1 -> (1 + 1) % 4 == seat 2.
                st.players.melds[1][2] = mahcu::meld_make(mahcu::kActionPon, 33, 1);
            }
            st.players.has_yaku[1][mahcu::kWinCurrentTile] = 1;
            st.players.fan[1][mahcu::kWinCurrentTile] = fan;
            st.players.fu[1][mahcu::kWinCurrentTile] = 0;
            if (!is_tsumo) {
                st.players.legal_action_mask[1][mahcu::kActionRon] = 1;
            }
            mahcu::sync_env_mask(st);
            return st;
        };
        {
            // Daisangen + Tsuuiisou (2x yakuman), honba=1 (3 pts): ron.
            mahcu::State st_t = make_pao_state(false, 2, false);
            mahcu::ron(st_t, tenhou);
            check(
                st_t.rewards[1] == 643.0F && st_t.rewards[2] == -323.0F &&
                    st_t.rewards[3] == -320.0F && st_t.rewards[0] == 0.0F,
                "tenhou full pao ron on 2x yakuman"
            );

            mahcu::State st_m = make_pao_state(false, 2, false);
            mahcu::ron(st_m, majsoul);
            check(
                st_m.rewards[1] == 643.0F && st_m.rewards[2] == -163.0F &&
                    st_m.rewards[3] == -480.0F && st_m.rewards[0] == 0.0F,
                "majsoul per-yakuman pao ron on daisangen+tsuuiisou"
            );

            // Daisangen + Tsuuiisou (2x yakuman), honba=1: tsumo.
            mahcu::State st_tt = make_pao_state(false, 2, true);
            mahcu::tsumo(st_tt, tenhou);
            check(
                st_tt.rewards[1] == 643.0F && st_tt.rewards[2] == -643.0F &&
                    st_tt.rewards[0] == 0.0F && st_tt.rewards[3] == 0.0F,
                "tenhou full pao tsumo on 2x yakuman"
            );

            mahcu::State st_mt = make_pao_state(false, 2, true);
            mahcu::tsumo(st_mt, majsoul);
            check(
                st_mt.rewards[1] == 643.0F && st_mt.rewards[0] == -160.0F &&
                    st_mt.rewards[2] == -403.0F && st_mt.rewards[3] == -80.0F,
                "majsoul per-yakuman pao tsumo exact zero-sum"
            );

            // Daisuushii (2x pao) + Tsuuiisou (3x yakuman total) under Majsoul.
            mahcu::State st_dr = make_pao_state(true, 3, false);
            const mahcu::PaoInfo pi = mahcu::pao_info(st_dr, 1, majsoul);
            check(
                pi.active && pi.liable == 2 && pi.pao_yakuman_mult == 2,
                "daisuushii 2x pao info"
            );
            mahcu::ron(st_dr, majsoul);
            check(
                st_dr.rewards[1] == 960.0F && st_dr.rewards[2] == -320.0F &&
                    st_dr.rewards[3] == -640.0F && st_dr.rewards[0] == 0.0F,
                "majsoul daisuushii 2x pao + tsuuiisou ron"
            );

            mahcu::State st_dt = make_pao_state(true, 3, true);
            mahcu::tsumo(st_dt, majsoul);
            check(
                st_dt.rewards[1] == 960.0F && st_dt.rewards[0] == -160.0F &&
                    st_dt.rewards[2] == -720.0F && st_dt.rewards[3] == -80.0F,
                "majsoul daisuushii 2x pao + tsuuiisou tsumo"
            );
        }

        // 5) Kokushi Ankan Chankan (enabled vs disabled, normal tenpai excluded, pass rollback).
        auto make_ankan_chankan_state = [&]() {
            mahcu::State st{};
            mahcu::reset_state(st);
            st.current_player = 0;
            st.round.dealer = 0;
            st.round.dora_indicators[0] = 5;
            st.round.deck[mahcu::kRinshanIndex] = 6;
            mahcu::i8 h0[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 0, 0, 0, 3, 4, 5, 11, 12, 13, 20, 21, 22, 31}, h0);
            mahcu::set_player_hand(st.players, 0, h0);
            // Seat 1: ordinary tenpai waiting on 1m (face 0) - MUST NOT rob closed kan!
            mahcu::i8 h1[mahcu::kTileTypesWithRed];
            hand_from_tiles({1, 2, 12, 13, 14, 21, 22, 23, 24, 25, 26, 10, 10}, h1);
            mahcu::set_player_hand(st.players, 1, h1);
            mahcu::hand_can_win_all(tables, st.players.hand_with_red[1], st.players.can_win[1]);
            // Seat 2: Kokushi single-wait on 1m (face 0) - MAY rob closed kan when enabled!
            mahcu::i8 h2[mahcu::kTileTypesWithRed];
            hand_from_tiles({8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33, 33}, h2);
            mahcu::set_player_hand(st.players, 2, h2);
            mahcu::hand_can_win_all(tables, st.players.hand_with_red[2], st.players.can_win[2]);
            return st;
        };
        {
            mahcu::State st_off = make_ankan_chankan_state();
            const mahcu::i8 init_last_ix = st_off.round.last_deck_ix;
            mahcu::kan(st_off, mahcu::kTileTypesWithRed + 0, tables, tenhou);
            check(
                st_off.current_player == 0 &&
                    st_off.players.legal_action_mask[2][mahcu::kActionRon] == 0 &&
                    st_off.round.last_deck_ix == init_last_ix + 1,
                "tenhou default forbids kokushi ankan chankan"
            );

            mahcu::State st_on = make_ankan_chankan_state();
            mahcu::kan(st_on, mahcu::kTileTypesWithRed + 0, tables, majsoul);
            check(
                st_on.current_player == 2 &&
                    st_on.players.legal_action_mask[2][mahcu::kActionRon] == 1 &&
                    st_on.players.legal_action_mask[1][mahcu::kActionRon] == 0 &&
                    st_on.round.last_deck_ix == init_last_ix,
                "majsoul offers kokushi ankan chankan strictly to kokushi waiter"
            );

            mahcu::State st_ron = st_on;
            mahcu::ron(st_ron, majsoul);
            check(
                st_ron.round.terminated_round == 1 && st_ron.rewards[2] == 320.0F &&
                    st_ron.rewards[0] == -320.0F,
                "kokushi ankan chankan ron pays yakuman"
            );

            mahcu::State st_pass = st_on;
            mahcu::pass(st_pass, majsoul);
            mahcu::advance_to_next_decision(st_pass, tables, majsoul);
            check(
                st_pass.current_player == 0 && st_pass.round.last_deck_ix == init_last_ix + 1 &&
                    st_pass.players.n_kan[0] == 1,
                "kokushi ankan chankan pass draws rinshan with exact single last_deck_ix increment"
            );
        }

        // 6) M-League game-end, nagashi, and kyuushu switches.
        {
            mahcu::State st{};
            mahcu::reset_state(st);
            st.round.round = 4;
            st.round.round_limit = 7;
            st.round.dealer = 0;
            st.round.score[0] = 400;
            st.round.score[1] = 350;
            st.round.score[2] = 300;
            st.round.score[3] = -50;
            check(mahcu::is_game_end(st, false, tenhou), "tenhou ends on tobi");
            check(!mahcu::is_game_end(st, false, mleague), "mleague disables tobi");

            st.round.round = 7;
            st.round.score[0] = 280;
            st.round.score[1] = 260;
            st.round.score[2] = 240;
            st.round.score[3] = 220;
            check(!mahcu::is_game_end(st, false, tenhou), "tenhou enters west round < 30000");
            check(
                mahcu::is_game_end(st, false, mleague),
                "mleague ends after south-4 with no west"
            );

            st.round.score[0] = 350;
            st.round.score[1] = 250;
            st.round.score[2] = 200;
            st.round.score[3] = 200;
            check(mahcu::is_game_end(st, true, tenhou), "tenhou ends on dealer agariyame");
            check(!mahcu::is_game_end(st, true, mleague), "mleague disables agariyame");

            mahcu::State nag{};
            mahcu::reset_state(nag);
            nag.players.has_nagashi_mangan[0] = 1;
            nag.players.has_nagashi_mangan[1] = 0;
            nag.players.has_nagashi_mangan[2] = 0;
            nag.players.has_nagashi_mangan[3] = 0;
            mahcu::State nag_m = nag;
            mahcu::abortive_draw_normal(nag, tenhou);
            mahcu::abortive_draw_normal(nag_m, mleague);
            check(nag.rewards[0] == 120.0F, "tenhou pays nagashi mangan");
            check(nag_m.rewards[0] == 0.0F, "mleague disables nagashi mangan");

            mahcu::State ky{};
            mahcu::reset_state(ky);
            mahcu::i8 h9[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 8, 9, 17, 18, 26, 27, 28, 29, 1, 2, 3, 4, 5}, h9);
            mahcu::u8 m_t[mahcu::kMaxActions] = {};
            mahcu::u8 m_ml[mahcu::kMaxActions] = {};
            mahcu::mask_after_draw(tables, ky, h9, 0, 5, tenhou, -1, m_t);
            mahcu::mask_after_draw(tables, ky, h9, 0, 5, mleague, -1, m_ml);
            check(m_t[mahcu::kActionKyuushu] == 1, "tenhou offers kyuushu");
            check(m_ml[mahcu::kActionKyuushu] == 0, "mleague disables kyuushu");
        }

        // 7) 12+5 Match rule vector & TokenExtV8 sideband + legacy 2-arg parity.
        {
            mahcu::RuleMeta meta{};
            meta.is_tenhou = false;
            meta.raw_score_weight = 0.25F;
            meta.uma_norm[0] = 0.45F;
            meta.uma_norm[1] = 0.15F;
            meta.uma_norm[2] = -0.15F;
            meta.uma_norm[3] = -0.45F;
            meta.lobby_skill_tier = 0.85F;
            meta.era_year_norm = 0.7F;
            meta.human_vs_selfplay = 1.0F;
            float r12[mahcu::kRuleVector12Width] = {};
            float r5[mahcu::kRuleVectorExt5Width] = {};
            mahcu::encode_rule_vector_12(mleague, meta, r12);
            mahcu::encode_rule_vector_ext5(mleague, r5);
            check(
                r12[0] == 0.0F && r12[1] == 1.0F && r12[2] == 0.0F && r12[3] == 0.0F,
                "rule12 core"
            );
            check(
                r5[0] == 0.0F && r5[1] == 0.0F && r5[2] == 0.0F && r5[3] == 0.0F && r5[4] == 0.0F,
                "rule_ext5 mleague flags"
            );

            mahcu::State st{};
            mahcu::reset_state(st);
            std::vector<float> leg(static_cast<std::size_t>(mahcu::kTokenFloats), -1.0F);
            std::vector<float> v8_null(static_cast<std::size_t>(mahcu::kTokenFloats), -2.0F);
            mahcu::encode_actor_tokens(st, leg.data());
            mahcu::encode_actor_tokens_v8(st, nullptr, v8_null.data());
            check(leg == v8_null, "encode_actor_tokens_v8(nullptr) matches legacy bit-for-bit");

            float seat_ext[4 * 27] = {};
            seat_ext[0 * 27 + 0] = 0.125F;
            seat_ext[3 * 27 + 26] = 0.875F;
            const float phase8[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F};
            mahcu::TokenExtV8 ext{};
            ext.seat_ext_4x27 = seat_ext;
            ext.rule_vec_12 = r12;
            ext.phase_vec_8 = phase8;
            ext.rule_ext_5 = r5;
            ext.public_observer_view = false;
            std::vector<float> v8(static_cast<std::size_t>(mahcu::kTokenFloats), 0.0F);
            mahcu::encode_actor_tokens_v8(st, &ext, v8.data());
            check(v8[34 * mahcu::kTokenWidth + 21] == 0.125F, "v8 seat0 ext col21");
            check(v8[37 * mahcu::kTokenWidth + 47] == 0.875F, "v8 seat3 ext col47");
            check(v8[38 * mahcu::kTokenWidth + 17] == 1.0F, "v8 match col17 kiriage");
            check(v8[38 * mahcu::kTokenWidth + 28] == 0.1F, "v8 match col28 phase0");
            check(v8[38 * mahcu::kTokenWidth + 36] == 0.0F, "v8 match col36 private view");
            check(v8[38 * mahcu::kTokenWidth + 37] == 0.0F, "v8 match col37 ext5[0]");
            check(v8[38 * mahcu::kTokenWidth + 47] == 0.0F, "v8 match col47 zero pad");
        }

        // 8) A-03 B2_pub zero-private-leak secret-hand swap test (float + bf16).
        {
            mahcu::State pub_a{};
            mahcu::reset_state(pub_a);
            pub_a.current_player = 0;
            pub_a.round.dealer = 0;
            pub_a.round.dora_indicators[0] = 10;
            // Public river contains 1m (face 0) and 5m (face 4) to catch copy_records slot shift!
            pub_a.players.discard_counts[1] = 2;
            pub_a.players.river[1][0] = mahcu::river_pack_discard(0, false, false);
            pub_a.players.river[1][1] = mahcu::river_pack_discard(4, true, false);
            pub_a.round.action_history[0][0] = 1;
            pub_a.round.action_history[1][0] = 0;
            pub_a.round.action_history[2][0] = 0;
            pub_a.round.action_history[0][1] = 1;
            pub_a.round.action_history[1][1] = 4;
            pub_a.round.action_history[2][1] = 1;
            pub_a.round.round_step = 2;

            mahcu::State pub_b = pub_a;

            // pub_a private state: 3x 1m + red 5m drawn, furiten by discard & pass, can tsumo & riichi.
            mahcu::i8 ha[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 0, 0, 34, 4, 5, 6, 7, 8, 9, 10, 11, 27, 27}, ha);
            mahcu::set_player_hand(pub_a.players, 0, ha);
            pub_a.round.last_draw = 34;
            pub_a.players.furiten_by_discard[0] = 1;
            pub_a.players.furiten_by_pass[0] = 1;
            pub_a.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            pub_a.legal_action_mask[mahcu::kActionTsumo] = 1;
            pub_a.legal_action_mask[mahcu::kActionRiichi] = 1;

            // pub_b private state: completely disjoint tiles, non-furiten, no tsumo/riichi.
            mahcu::i8 hb[mahcu::kTileTypesWithRed];
            hand_from_tiles({12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 31, 32}, hb);
            mahcu::set_player_hand(pub_b.players, 0, hb);
            pub_b.round.last_draw = 12;
            pub_b.players.furiten_by_discard[0] = 0;
            pub_b.players.furiten_by_pass[0] = 0;
            pub_b.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            pub_b.legal_action_mask[mahcu::kActionTsumo] = 0;
            pub_b.legal_action_mask[mahcu::kActionRiichi] = 0;

            mahcu::TokenExtV8 pub_ext{};
            pub_ext.public_observer_view = true;
            std::vector<float> fa(static_cast<std::size_t>(mahcu::kTokenFloats), -1.0F);
            std::vector<float> fb(static_cast<std::size_t>(mahcu::kTokenFloats), -2.0F);
            mahcu::encode_actor_tokens_v8(pub_a, &pub_ext, fa.data());
            mahcu::encode_actor_tokens_v8(pub_b, &pub_ext, fb.data());
            check(fa == fb, "B2_pub f32 zero private leak across secret hand swap");

            std::vector<std::uint16_t> ba(static_cast<std::size_t>(mahcu::kTokenFloats), 0U);
            std::vector<std::uint16_t> bb(static_cast<std::size_t>(mahcu::kTokenFloats), 1U);
            mahcu::encode_actor_tokens_v8_bf16(pub_a, &pub_ext, ba.data());
            mahcu::encode_actor_tokens_v8_bf16(pub_b, &pub_ext, bb.data());
            check(ba == bb, "B2_pub bf16 zero private leak across secret hand swap");

            // Public discard of 1m MUST pack at copy_records[0] (offset 11), NOT shifted by held=3!
            check(fa[0 * mahcu::kTokenWidth + 0] == 0.0F, "B2_pub zeros own hand_count");
            check(fa[0 * mahcu::kTokenWidth + 11] == 1.0F, "B2_pub public copy packed at slot 0");
            check(fa[0 * mahcu::kTokenWidth + 12] == 3.0F, "B2_pub slot 0 origin is river (3)");
            check(fa[34 * mahcu::kTokenWidth + 15] == 0.0F, "B2_pub zeros seat34 col15 furiten");
            check(fa[34 * mahcu::kTokenWidth + 16] == 0.0F, "B2_pub zeros seat34 col16 can_tsumo");
            check(fa[34 * mahcu::kTokenWidth + 17] == 0.0F, "B2_pub zeros seat34 col17 can_riichi");
            check(fa[38 * mahcu::kTokenWidth + 36] == 1.0F, "B2_pub sets match col36 == 1.0");
        }

        // 9) S1-B1 regression: extract_priv_and_belief_v71 uses 37-face hand_with_red[p]
        // during kan_declared, not 34-face hand[p] (which previously read into hand[p+1][0..2]
        // or past hand[3][33] into hand_with_red[0][0..2]).
        {
            // Case A: p == 3 holds red-5s (34, 35, 36) and waits solely on 27 (East), while
            // seat 0 holds 1m/2m/3m at hand_with_red[0][0..2] directly after hand[3][33].
            mahcu::State ks3{};
            mahcu::reset_state(ks3);
            ks3.current_player = 0;
            ks3.round.dealer = 0;
            ks3.round.kan_declared = 1;
            ks3.round.last_player = 3;
            mahcu::i8 h0[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 0, 1, 1, 2, 2, 6, 7, 8, 9, 10, 11, 12}, h0);
            mahcu::set_player_hand(ks3.players, 0, h0);
            mahcu::i8 h3[mahcu::kTileTypesWithRed];
            // 1m2m3m, 4m-0m(34)-6m, 4p-0p(35)-6p, 4s-0s(36)-6s, East -> tanki wait on East (27).
            hand_from_tiles({0, 1, 2, 3, 34, 5, 12, 35, 14, 21, 36, 23, 27}, h3);
            mahcu::set_player_hand(ks3.players, 3, h3);

            float priv[mahcu::kPrivFeatDimV71] = {};
            mahcu::BeliefTargetsV71 belief{};
            mahcu::extract_priv_and_belief_v71(ks3, priv, &belief, &tables);
            // Relative seat for p=3 when actor=0 is rel = (3 - 0) % 4 = 3 -> index 2.
            check(belief.b2a_tenpai[2] == 1U, "S1-B1 p=3 red5 kan_declared tenpai");
            check(
                belief.b2b_waits[2] == (1ULL << 27U),
                "S1-B1 p=3 red5 kan_declared exact East wait"
            );

            // Case B: p == 1 holds red-5m (34) waiting on 3m (2) and 6m (5), while p+1 (seat 2)
            // holds 1m/2m/3m at hand[2][0..2] (which previously corrupted hand[1][34..36]).
            mahcu::State ks1{};
            mahcu::reset_state(ks1);
            ks1.current_player = 0;
            ks1.round.dealer = 0;
            ks1.round.kan_declared = 1;
            ks1.round.last_player = 1;
            mahcu::i8 h1[mahcu::kTileTypesWithRed];
            // 4m-0m(34), 1p2p3p, 4p5p6p, 7s8s9s, East-East -> ryanmen wait on 3m(2) and 6m(5).
            hand_from_tiles({3, 34, 9, 10, 11, 12, 13, 14, 24, 25, 26, 27, 27}, h1);
            mahcu::set_player_hand(ks1.players, 1, h1);
            mahcu::i8 h2[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 0, 0, 1, 1, 1, 2, 2, 2, 18, 19, 20, 28}, h2);
            mahcu::set_player_hand(ks1.players, 2, h2);

            mahcu::BeliefTargetsV71 belief1{};
            mahcu::extract_priv_and_belief_v71(ks1, priv, &belief1, &tables);
            // Relative seat for p=1 when actor=0 is rel = 1 -> index 0.
            check(belief1.b2a_tenpai[0] == 1U, "S1-B1 p=1 red5 kan_declared tenpai");
            check(
                belief1.b2b_waits[0] == ((1ULL << 2U) | (1ULL << 5U)),
                "S1-B1 p=1 red5 kan_declared exact 3m/6m waits"
            );
        }

        // 10) S1-B3 regression: illegal actions at Step 0 (target=-1, last_player=-1),
        // claim turns (last_draw=-1), and 5th-kan (meld_counts==4) must stay UB/ASan-clean,
        // keep non-negative hand counts, and match MahJax Euclidean modulo rules.
        {
            check(mahcu::is_terminal_or_honor(-1), "S1-B3 is_terminal_or_honor(-1) matches MahJax");

            auto verify_non_negative_hands = [&](const mahcu::State& st, const char* label) {
                bool ok = true;
                for (int p = 0; p < mahcu::kPlayers; ++p) {
                    for (int f = 0; f < mahcu::kTileTypes; ++f) {
                        if (st.players.hand[p][f] < 0) {
                            ok = false;
                        }
                    }
                    for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                        if (st.players.hand_with_red[p][f] < 0) {
                            ok = false;
                        }
                    }
                }
                check(ok, label);
            };

            const int illegal_actions[] = {
                71,
                72,
                73,
                74,
                75,
                76,
                77,
                79,
                80,
                81,
                82,
                83,
                84,
            };

            // Regime A: Step 0 (target == -1, last_player == -1).
            mahcu::State step0_base{};
            mahcu::u32 step0_deal = 0U;
            mahcu::EngineConfig cfg{};
            mahcu::reset_with_seed(tables, step0_base, 0x12345678ULL, step0_deal, cfg);
            check(
                step0_base.round.target == -1 && step0_base.round.last_player == -1,
                "S1-B3 step0 has target==-1 and last_player==-1"
            );
            for (const int act : illegal_actions) {
                if (step0_base.legal_action_mask[act] != 0) {
                    continue;
                }
                mahcu::State st = step0_base;
                mahcu::u32 deal = step0_deal;
                const int loser = st.current_player;
                mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
                check(st.terminated, "S1-B3 step0 illegal terminates");
                check(st.rewards[loser] == -1.0F, "S1-B3 step0 illegal loser penalty");
                verify_non_negative_hands(st, "S1-B3 step0 illegal non-negative hand");
            }

            // Regime B: Claim turn (last_draw == -1, target >= 0, last_player >= 0).
            mahcu::State claim_base = step0_base;
            claim_base.round.last_draw = -1;
            claim_base.round.last_player =
                static_cast<mahcu::i8>((claim_base.current_player + 3) % mahcu::kPlayers);
            claim_base.round.target = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                claim_base.legal_action_mask[a] = 0;
                claim_base.players.legal_action_mask[claim_base.current_player][a] = 0;
            }
            claim_base.legal_action_mask[mahcu::kActionPass] = 1;
            claim_base.players.legal_action_mask[claim_base.current_player][mahcu::kActionPass] = 1;
            for (const int act : illegal_actions) {
                if (act == mahcu::kActionPass) {
                    continue;
                }
                mahcu::State st = claim_base;
                mahcu::u32 deal = step0_deal;
                const int loser = st.current_player;
                mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
                check(st.terminated, "S1-B3 claim illegal terminates");
                check(st.rewards[loser] == -1.0F, "S1-B3 claim illegal loser penalty");
                verify_non_negative_hands(st, "S1-B3 claim illegal non-negative hand");
            }

            // Regime C: 5th kan when meld_counts[cur] == 4 (exercises yaku.hpp:647 loop bound).
            mahcu::State kan5_base = step0_base;
            const int cur5 = kan5_base.current_player;
            kan5_base.players.meld_counts[cur5] = mahcu::kMaxMelds;
            for (int slot = 0; slot < mahcu::kMaxMelds; ++slot) {
                kan5_base.players.melds[cur5][slot] = mahcu::meld_make(mahcu::kActionPonRed, 34, 1);
            }
            kan5_base.players.is_hand_concealed[cur5] = 0;
            for (const int act : {37, static_cast<int>(mahcu::kActionOpenKan)}) {
                mahcu::State st = kan5_base;
                mahcu::u32 deal = step0_deal;
                st.legal_action_mask[act] = 0;
                st.players.legal_action_mask[cur5][act] = 0;
                mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
                check(st.terminated, "S1-B3 5th-kan illegal terminates");
                check(st.rewards[cur5] == -1.0F, "S1-B3 5th-kan illegal loser penalty");
                verify_non_negative_hands(st, "S1-B3 5th-kan illegal non-negative hand");
            }
        }

        // 11) Stage 2B (wire_version=6, 128-wide public / 144-wide priv) contract checks.
        {
            static_assert(mahcu::kWireVersionV72 == 6, "Stage2B kWireVersionV72 == 6");
            static_assert(mahcu::kTokenWidthV72 == 128, "Stage2B kTokenWidthV72 == 128");
            static_assert(mahcu::kPrivTokenWidthV72 == 144, "Stage2B kPrivTokenWidthV72 == 144");

            const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
            const mahcu::V72EncodeMeta meta{};
            auto bf = [](mahcu::u16 bits) {
                return mahcu::v72_detail::bf16_bits_to_float(bits);
            };
            const mahcu::u16 bf0 = mahcu::token_wire_detail::float_to_bfloat16_bits(0.0F);
            const mahcu::u16 bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);

            // Case A: Offered Riichi Tsumo in All-Last (Oorasu), 4th place -> CertBottom + ura invariance.
            mahcu::State st_cb{};
            mahcu::reset_state(st_cb);
            st_cb.current_player = 0;
            st_cb.round.dealer = 3;
            st_cb.round.round = 7;
            st_cb.round.round_limit = 7;
            st_cb.round.next_deck_ix = 40;
            st_cb.round.last_deck_ix = 14;
            st_cb.round.score[0] = 100;  // 10,000 pts (4th, far behind 3rd)
            st_cb.round.score[1] = 280;
            st_cb.round.score[2] = 300;
            st_cb.round.score[3] = 360;  // >=30,000 even after Mangan (ura=2) so game always ends!
            st_cb.round.dora_indicators[0] = 0;  // 1m -> dora 2m
            st_cb.round.ura_dora_indicators[0] = 27;  // East -> ura South (0 copies in hero hand)
            mahcu::i8 h_cb[mahcu::kTileTypesWithRed];
            // 234m 234p 678p 234s 77s (no 2m, no South; 2x 7s)
            hand_from_tiles({1, 2, 3, 10, 11, 12, 14, 15, 16, 19, 20, 21, 24, 24}, h_cb);
            mahcu::set_player_hand(st_cb.players, 0, h_cb);
            st_cb.players.riichi[0] = 1;
            st_cb.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            st_cb.legal_action_mask[mahcu::kActionTsumo] = 1;
            st_cb.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
            st_cb.players.legal_action_mask[0][mahcu::kActionTsumo] = 1;
            st_cb.players.fan[0][0] = 3;  // Riichi + Tsumo + Tanyao (0 ura)
            st_cb.players.fu[0][0] = 20;

            std::vector<mahcu::u16> tok_u0(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_cb, rules, meta, false, tok_u0.data());

            // Change ura indicator to 6s(23) -> ura 7s(24) (2 copies in hand) and bump cached fan +2.
            mahcu::State st_cb_u2 = st_cb;
            st_cb_u2.round.ura_dora_indicators[0] = 23;
            st_cb_u2.players.fan[0][0] = 5;
            std::vector<mahcu::u16> tok_u2(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_cb_u2, rules, meta, false, tok_u2.data());
            check(
                tok_u0 == tok_u2,
                "Stage2B leak-free ura subtraction gives bit-exact public wire"
            );
            check(
                std::fabs(bf(tok_u0[34 * mahcu::kTokenWidthV72 + 112]) - 0.375F) < 1e-4F,
                "Stage2B offered_win_han_norm = 3/8"
            );
            check(tok_u0[38 * mahcu::kTokenWidthV72 + 112] == bf1, "Stage2B ends_game == 1");
            check(tok_u0[38 * mahcu::kTokenWidthV72 + 113] == bf0, "Stage2B escapes_4th == 0");
            check(tok_u0[38 * mahcu::kTokenWidthV72 + 114] == bf1, "Stage2B is_cert_bottom == 1");
            check(tok_u0[38 * mahcu::kTokenWidthV72 + 115] == bf0, "Stage2B wins_1st == 0");
            check(tok_u0[38 * mahcu::kTokenWidthV72 + 116] == bf1, "Stage2B still_4th_ends == 1");

            // Public observer view must zero ALL cols 112..127 across all 39 rows.
            std::vector<mahcu::u16> tok_pub(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_cb, rules, meta, true, tok_pub.data());
            bool pub_cols_zero = true;
            for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
                for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
                    if (tok_pub[static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)] != 0U) {
                        pub_cols_zero = false;
                    }
                }
            }
            check(pub_cols_zero, "Stage2B public_view zeros all cols 112..127");

            // Case B: Discard node dama-yaku + red-5 discard convention (black 5p dropped before red 0p).
            mahcu::State st_dm{};
            mahcu::reset_state(st_dm);
            st_dm.current_player = 0;
            st_dm.round.dealer = 0;
            st_dm.round.dora_indicators[0] = 27;  // East -> dora South (not in hand)
            mahcu::i8 h_dm[mahcu::kTileTypesWithRed];
            // 234m 4p 5p(13) 0p(35) 6p 23s 678s 77p: discarding 5p drops black 5p, keeps 0p(35),
            // leaving waits 1s (Pinfu+Red = 2 han) & 4s (Pinfu+Tanyao+Red = 3 han), avg = 2.5/8.
            hand_from_tiles({1, 2, 3, 12, 13, 35, 14, 19, 20, 23, 24, 25, 15, 15}, h_dm);
            mahcu::set_player_hand(st_dm.players, 0, h_dm);
            st_dm.legal_action_mask[13] = 1;
            st_dm.legal_action_mask[35] = 1;
            st_dm.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            st_dm.players.legal_action_mask[0][13] = 1;
            st_dm.players.legal_action_mask[0][35] = 1;
            st_dm.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
            std::vector<mahcu::u16> tok_dm(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_dm, rules, meta, false, tok_dm.data());
            check(
                tok_dm[13 * mahcu::kTokenWidthV72 + 112] == bf1,
                "Stage2B discard 5p dama_yaku=1"
            );
            check(
                std::fabs(bf(tok_dm[13 * mahcu::kTokenWidthV72 + 113]) - 0.3125F) < 1e-3F,
                "Stage2B discard 5p keeps red 0p (dama_han_avg = 2.5/8)"
            );
            check(
                std::fabs(bf(tok_dm[13 * mahcu::kTokenWidthV72 + 114]) - 0.4375F) < 1e-3F,
                "Stage2B discard 5p riichi_han_avg = 3.5/8"
            );
            check(
                tok_dm[38 * mahcu::kTokenWidthV72 + 117] ==
                    tok_dm[13 * mahcu::kTokenWidthV72 + 113],
                "Stage2B hero_best_dama_han_norm matches best discard"
            );

            // Case B2: Open-hand discard node -> dama_yaku active, riichi_han_live_avg == 0.0.
            mahcu::State st_open{};
            mahcu::reset_state(st_open);
            st_open.current_player = 0;
            st_open.round.dealer = 0;
            st_open.round.dora_indicators[0] = 27;  // East -> dora South
            st_open.players.is_hand_concealed[0] = 0;
            st_open.players.meld_counts[0] = 1;
            st_open.players.melds[0][0] = mahcu::meld_make(mahcu::kActionPon, 31, 1);  // Pon Haku
            mahcu::i8 h_op[mahcu::kTileTypesWithRed];
            // Open Pon Haku + 234m 456p 23s 77p + extra 9m(8) -> discard 9m leaves waits 1s & 4s (1 han Haku).
            hand_from_tiles({1, 2, 3, 12, 13, 14, 19, 20, 15, 15, 8}, h_op);
            mahcu::set_player_hand(st_open.players, 0, h_op);
            st_open.legal_action_mask[8] = 1;
            st_open.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            st_open.players.legal_action_mask[0][8] = 1;
            st_open.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
            std::vector<mahcu::u16> tok_op(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_open, rules, meta, false, tok_op.data());
            check(tok_op[8 * mahcu::kTokenWidthV72 + 112] == bf1, "Stage2B open hand dama_yaku=1");
            check(
                std::fabs(bf(tok_op[8 * mahcu::kTokenWidthV72 + 113]) - 0.125F) < 1e-3F,
                "Stage2B open hand dama_han = 1/8 (Haku)"
            );
            check(
                tok_op[8 * mahcu::kTokenWidthV72 + 114] == bf0,
                "Stage2B open hand riichi_han_live_avg == 0"
            );

            // Case C: 13-tile claim node with 4th-copy Ron (seen[w] == 4) still yields exact 1/0 yaku!
            mahcu::State st_cl{};
            mahcu::reset_state(st_cl);
            st_cl.current_player = 0;
            st_cl.round.dealer = 0;
            st_cl.round.last_player = 1;
            st_cl.round.target = 21;  // 4s (4th copy!)
            st_cl.round.dora_indicators[0] = 27;  // East -> dora South
            mahcu::i8 h_cl[mahcu::kTileTypesWithRed];
            // 234m 456p 23s 678s 77p (13 tiles, waiting on 1s(18) and 4s(21))
            hand_from_tiles({1, 2, 3, 12, 13, 14, 19, 20, 23, 24, 25, 15, 15}, h_cl);
            mahcu::set_player_hand(st_cl.players, 0, h_cl);
            // Put all 4 copies of 4s(21) in public rivers so seen[21] == 4.
            st_cl.players.discard_counts[1] = 4;
            for (int s = 0; s < 4; ++s) {
                st_cl.players.river[1][s] = mahcu::river_pack_discard(21, false, false);
            }
            st_cl.legal_action_mask[mahcu::kActionRon] = 1;
            st_cl.legal_action_mask[mahcu::kActionPass] = 1;
            st_cl.players.legal_action_mask[0][mahcu::kActionRon] = 1;
            st_cl.players.legal_action_mask[0][mahcu::kActionPass] = 1;
            st_cl.players.fan[0][0] = 2;
            st_cl.players.fu[0][0] = 30;
            std::vector<mahcu::u16> tok_cl(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_cl, rules, meta, false, tok_cl.data());
            check(
                tok_cl[21 * mahcu::kTokenWidthV72 + 112] == bf1,
                "Stage2B claim-node 4th-copy wait 4s still evaluates dama_yaku == 1"
            );
            check(
                std::fabs(bf(tok_cl[21 * mahcu::kTokenWidthV72 + 113]) - 0.25F) < 1e-3F,
                "Stage2B claim-node 4th-copy wait 4s dama_han = 2/8"
            );
            // P2-06/07 unit_yaku_weight: 4th-copy 4s has 0 live draws, while live 1s(18) has 4/118.
            check(
                tok_cl[21 * mahcu::kTokenWidthV72 + 121] == bf0 &&
                    tok_cl[21 * mahcu::kTokenWidthV72 + 122] == bf0,
                "Stage2B+ claim-node 4th-copy wait 4s emits 0/u hit_within_{1,3}_draws"
            );
            const float p1_1s = bf(tok_cl[18 * mahcu::kTokenWidthV72 + 121]);
            const float p3_1s = bf(tok_cl[18 * mahcu::kTokenWidthV72 + 122]);
            check(
                std::fabs(p1_1s - (4.0F / 118.0F)) < 1e-3F &&
                    std::fabs(p3_1s - (1.0F - std::pow(1.0F - 4.0F / 118.0F, 3.0F))) < 2e-3F,
                "Stage2B+ claim-node live wait 1s emits true 4/118 hit_within_{1,3}_draws"
            );

            // Case D: Priv token shift (0..127 == pub, 128..143 == priv extra).
            std::vector<mahcu::u16> priv_cl(
                static_cast<std::size_t>(mahcu::kPrivTokenFloatsV72),
                0U
            );
            mahcu::encode_priv_tokens_v72(tables, st_cl, rules, meta, priv_cl.data());
            bool pub_prefix_exact = true;
            for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
                if (std::memcmp(
                        priv_cl.data() + static_cast<std::size_t>(r * mahcu::kPrivTokenWidthV72),
                        tok_cl.data() + static_cast<std::size_t>(r * mahcu::kTokenWidthV72),
                        static_cast<std::size_t>(mahcu::kTokenWidthV72) * sizeof(mahcu::u16)
                    ) != 0) {
                    pub_prefix_exact = false;
                }
            }
            check(pub_prefix_exact, "Stage2B priv[0..127] equals pub[0..127] bit-for-bit");
            // Match col 130 (kP + 2 = wall_rem / 70) must be 1.0F (fresh wall_rem == 70).
            check(
                priv_cl[38 * mahcu::kPrivTokenWidthV72 + 130] == bf1,
                "Stage2B priv Match col 130 == wall_rem/70 == 1.0"
            );

            // Case E: Stage 2B+ FS1 (Dama-vs-Riichi rank gain, stick risk, hit_within_{1,3}).
            mahcu::State st_s1{};
            mahcu::reset_state(st_s1);
            st_s1.current_player = 0;
            st_s1.round.dealer = 3;
            st_s1.round.round = 7;
            st_s1.round.round_limit = 7;
            st_s1.round.next_deck_ix = 40;
            st_s1.round.last_deck_ix = 14;  // live_wall = 27 -> k_draws = 3
            st_s1.round.score[0] = 275;  // 27,500 (2nd); -1,000 stick drops to 26,500 (4th -> +2/3)
            st_s1.round.score[1] = 270;
            st_s1.round.score[2] = 270;
            st_s1.round.score[3] = 310;  // 31,000 (1st)
            st_s1.round.dora_indicators[0] = 27;  // East -> South
            mahcu::i8 h_s1[mahcu::kTileTypesWithRed];
            // 123m 456m 123p 99p 79s + North(30): discard 30 -> no-yaku kanchan waiting 8s(25).
            hand_from_tiles({0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30}, h_s1);
            mahcu::set_player_hand(st_s1.players, 0, h_s1);
            st_s1.legal_action_mask[30] = 1;
            st_s1.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            st_s1.players.legal_action_mask[0][30] = 1;
            st_s1.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
            std::vector<mahcu::u16> tok_s1(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_s1, rules, meta, false, tok_s1.data());
            check(
                tok_s1[30 * mahcu::kTokenWidthV72 + 115] == bf0,
                "Stage2B+ no-yaku dama_ron_avg_rank_gain == 0"
            );
            check(
                tok_s1[30 * mahcu::kTokenWidthV72 + 116] == bf0,
                "Stage2B+ dama_tsumo stays 2nd (rank_gain == 0)"
            );
            check(
                std::fabs(bf(tok_s1[30 * mahcu::kTokenWidthV72 + 117]) - (1.0F / 6.0F)) < 1e-2F,
                "Stage2B+ riichi_minus_dama_rank_gain == +1/6"
            );
            check(
                tok_s1[30 * mahcu::kTokenWidthV72 + 118] == bf1,
                "Stage2B+ dama_win_ends_game_frac == 1.0 in South-4"
            );
            check(
                tok_s1[30 * mahcu::kTokenWidthV72 + 119] == bf0,
                "Stage2B+ dama_win_still_4th_ends_frac == 0.0 when 2nd"
            );
            check(
                std::fabs(bf(tok_s1[30 * mahcu::kTokenWidthV72 + 120]) - (2.0F / 3.0F)) < 1e-2F,
                "Stage2B+ riichi_stick_rank_risk == 2/3"
            );
            const float p1_s1 = bf(tok_s1[30 * mahcu::kTokenWidthV72 + 121]);
            const float p3_s1 = bf(tok_s1[30 * mahcu::kTokenWidthV72 + 122]);
            check(
                std::fabs(p1_s1 - (4.0F / 121.0F)) < 1e-3F,
                "Stage2B+ hit_within_1_draw == 4/121"
            );
            check(
                p3_s1 > p1_s1 &&
                    std::fabs(p3_s1 - (1.0F - std::pow(1.0F - 4.0F / 121.0F, 3.0F))) < 2e-3F,
                "Stage2B+ hit_within_3_draws == 1-(1-p1)^3"
            );

            // P2-06 live_wall == 0 guard: zero remaining live draws MUST zero hit_within_{1,3}.
            mahcu::State st_s1_lw0 = st_s1;
            st_s1_lw0.round.next_deck_ix = 13;
            st_s1_lw0.round.last_deck_ix = 14;  // live_wall = 0
            std::vector<mahcu::u16> tok_lw0(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_s1_lw0, rules, meta, false, tok_lw0.data());
            check(
                tok_lw0[30 * mahcu::kTokenWidthV72 + 121] == bf0 &&
                    tok_lw0[30 * mahcu::kTokenWidthV72 + 122] == bf0,
                "Stage2B+ live_wall == 0 zeroes both hit_within_1_draw and hit_within_3_draws"
            );

            // P2-06 concealed Pinfu Tsumo 20 fu (both Dama Tsumo and Riichi Tsumo).
            mahcu::State st_pf{};
            mahcu::reset_state(st_pf);
            st_pf.current_player = 0;
            st_pf.round.dealer = 3;
            st_pf.round.round = 7;
            st_pf.round.round_limit = 7;
            st_pf.round.next_deck_ix = 40;
            st_pf.round.last_deck_ix = 14;
            st_pf.round.dora_indicators[0] = 27;  // East -> dora South (0 copies in hand)
            // 123m 456m 123p 99p 78s + North(30): discard 30 -> pure Pinfu waiting 6s(23)/9s(26).
            mahcu::i8 h_pf[mahcu::kTileTypesWithRed];
            hand_from_tiles({0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 25, 30}, h_pf);
            mahcu::set_player_hand(st_pf.players, 0, h_pf);
            st_pf.legal_action_mask[30] = 1;
            st_pf.legal_action_mask[mahcu::kActionTsumogiri] = 1;
            st_pf.players.legal_action_mask[0][30] = 1;
            st_pf.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
            // Dama Tsumo 2 han 20 fu = +1500 (-400 non-dlr) -> 21500 < 21800 (stays 4th),
            // whereas buggy 30 fu = +2000 (-500 non-dlr) -> 22000 > 21700 (falsely jumps to 3rd).
            st_pf.round.score[0] = 200;
            st_pf.round.score[1] = 222;
            st_pf.round.score[2] = 268;
            st_pf.round.score[3] = 310;
            std::vector<mahcu::u16> tok_pf(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_pf, rules, meta, false, tok_pf.data());
            check(
                tok_pf[30 * mahcu::kTokenWidthV72 + 116] == bf0 &&
                    tok_pf[30 * mahcu::kTokenWidthV72 + 119] == bf1,
                "Stage2B+ concealed Pinfu Dama Tsumo uses 20 fu (stays 4th at 200 vs 222)"
            );
            // Riichi Tsumo 3 han 20 fu = +2700 (-700 non-dlr) -> 22700 < 23800 (stays 4th, diff=0),
            // whereas buggy 30 fu = +4000 (-1000 non-dlr) -> 24000 > 23500 (falsely jumps to 3rd).
            st_pf.round.score[0] = 200;
            st_pf.round.score[1] = 245;
            st_pf.round.score[2] = 255;
            st_pf.round.score[3] = 300;
            mahcu::encode_actor_tokens_v72(tables, st_pf, rules, meta, false, tok_pf.data());
            check(
                tok_pf[30 * mahcu::kTokenWidthV72 + 117] == bf0,
                "Stage2B+ concealed Pinfu Riichi Tsumo uses 20 fu (riichi_minus_dama == 0)"
            );

            // Case F: Stage 2B+ FS2 (Ryukyoku 1v3/2v2/3v1 + noten_ends_4th + noten_locks_1st + opps).
            mahcu::State st_ry{};
            mahcu::reset_state(st_ry);
            st_ry.current_player = 0;
            st_ry.round.dealer = 3;
            st_ry.round.round = 7;
            st_ry.round.round_limit = 7;
            st_ry.round.score[0] = 210;  // 4th
            st_ry.round.score[1] = 235;  // 3rd (opp0: drops below hero on hero +3000/-1000!)
            st_ry.round.score[2] = 260;  // 2nd
            st_ry.round.score[3] = 350;  // 1st + dealer (opp2: renchan risk + agariyame!)
            std::vector<mahcu::u16> tok_ry(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
            check(
                std::fabs(bf(tok_ry[38 * mahcu::kTokenWidthV72 + 118]) - (1.0F / 3.0F)) < 1e-2F,
                "Stage2B+ ryuk_tenpai_1v3_rank_gain == +1/3"
            );
            check(
                tok_ry[38 * mahcu::kTokenWidthV72 + 123] == bf0,
                "Stage2B+ ryuk_noten_3v1_rank_loss == 0 when already 4th"
            );
            check(
                tok_ry[38 * mahcu::kTokenWidthV72 + 124] == bf1,
                "Stage2B+ noten_ends_game_4th == 1.0"
            );
            check(
                tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf0,
                "Stage2B+ noten_locks_1st_ends == 0.0 when 4th"
            );
            check(
                tok_ry[35 * mahcu::kTokenWidthV72 + 112] == bf1,
                "Stage2B+ opp0_noten_drops_below_hero == 1.0"
            );
            check(
                tok_ry[36 * mahcu::kTokenWidthV72 + 112] == bf0,
                "Stage2B+ opp1_noten_drops_below_hero == 0.0"
            );
            check(
                tok_ry[37 * mahcu::kTokenWidthV72 + 114] == bf1,
                "Stage2B+ opp2_is_dealer_renchan_risk == 1.0 in South-4"
            );

            // Locks 1st on worst-case -3000 noten vs passing risk when closer.
            st_ry.round.score[0] = 360;
            st_ry.round.score[1] = 310;
            st_ry.round.score[2] = 200;
            st_ry.round.score[3] = 130;
            mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
            check(
                tok_ry[38 * mahcu::kTokenWidthV72 + 124] == bf0 &&
                    tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf1,
                "Stage2B+ noten_locks_1st_ends == 1.0 when safe 1st"
            );
            st_ry.round.score[0] = 340;
            mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
            check(
                tok_ry[35 * mahcu::kTokenWidthV72 + 113] == bf1 &&
                    tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf0 &&
                    std::fabs(bf(tok_ry[38 * mahcu::kTokenWidthV72 + 123]) + (1.0F / 3.0F)) < 1e-2F,
                "Stage2B+ opp0_tenpai_passes_hero == 1.0 and noten_3v1 == -1/3"
            );

            // Case G: Stage 2B+ FS3 (13-tile Pon/Chi lookahead, kuikae exclusion, yaku readiness,
            // and strict public_view zeroing across all cols 112..127).
            mahcu::State st_pon{};
            mahcu::reset_state(st_pon);
            st_pon.current_player = 0;
            st_pon.round.dealer = 0;
            st_pon.round.last_player = 1;
            st_pon.round.target = 31;  // Haku
            st_pon.round.dora_indicators[0] = 27;
            mahcu::i8 h_pon[mahcu::kTileTypesWithRed];
            // 234m 56p 123s 77s Haku Haku 9m(8): 1-shanten -> Pon Haku + drop 9m -> tenpai 4p/7p!
            hand_from_tiles({1, 2, 3, 13, 14, 18, 19, 20, 24, 24, 31, 31, 8}, h_pon);
            mahcu::set_player_hand(st_pon.players, 0, h_pon);
            st_pon.players.river[1][0] = mahcu::river_pack_discard(31, false, false);
            st_pon.players.discard_counts[1] = 1;
            st_pon.legal_action_mask[mahcu::kActionPon] = 1;
            st_pon.legal_action_mask[mahcu::kActionPass] = 1;
            st_pon.players.legal_action_mask[0][mahcu::kActionPon] = 1;
            st_pon.players.legal_action_mask[0][mahcu::kActionPass] = 1;
            std::vector<mahcu::u16> tok_pon(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_pon, rules, meta, false, tok_pon.data());
            check(
                std::fabs(bf(tok_pon[34 * mahcu::kTokenWidthV72 + 116]) - 0.5F) < 1e-3F,
                "Stage2B+ Pon Haku shanten_gain == +0.5 (1 -> 0)"
            );
            check(
                std::fabs(bf(tok_pon[34 * mahcu::kTokenWidthV72 + 117]) - 0.25F) < 1e-3F,
                "Stage2B+ Pon Haku best_ukeire_norm == 8/32"
            );
            check(
                tok_pon[34 * mahcu::kTokenWidthV72 + 118] == bf1,
                "Stage2B+ Pon Haku tenpai yaku_ready == 1.0"
            );
            check(
                tok_pon[8 * mahcu::kTokenWidthV72 + 123] == bf1 &&
                    std::fabs(bf(tok_pon[8 * mahcu::kTokenWidthV72 + 125]) - 0.25F) < 1e-3F,
                "Stage2B+ Pon Haku best_pon_d == 9m(8) with col 125 == 0.25"
            );

            // Chi-L on 2m(1) with suji-kuikae forbidding 5m(4) + pure Tanyao 1-shanten (0.6F).
            mahcu::State st_chi{};
            mahcu::reset_state(st_chi);
            st_chi.current_player = 0;
            st_chi.round.dealer = 0;
            st_chi.round.last_player = 3;
            st_chi.round.target = 1;  // 2m
            st_chi.round.dora_indicators[0] = 27;
            mahcu::i8 h_chi[mahcu::kTileTypesWithRed];
            // 345m 234p 56p 34s 677s: Chi-L on 2m consumes 3m/4m; kuikae forbids 2m & 5m(4)!
            hand_from_tiles({2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24}, h_chi);
            mahcu::set_player_hand(st_chi.players, 0, h_chi);
            st_chi.players.river[3][0] = mahcu::river_pack_discard(1, false, false);
            st_chi.players.discard_counts[3] = 1;
            st_chi.legal_action_mask[mahcu::kActionChiL] = 1;
            st_chi.legal_action_mask[mahcu::kActionPass] = 1;
            st_chi.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
            st_chi.players.legal_action_mask[0][mahcu::kActionPass] = 1;
            std::vector<mahcu::u16> tok_chi(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_chi, rules, meta, false, tok_chi.data());
            check(
                tok_chi[34 * mahcu::kTokenWidthV72 + 119] == bf0 &&
                    bf(tok_chi[34 * mahcu::kTokenWidthV72 + 120]) > 0.0F &&
                    std::fabs(bf(tok_chi[34 * mahcu::kTokenWidthV72 + 121]) - 0.6F) < 1e-2F,
                "Stage2B+ Chi-L Tanyao 1-shanten yaku_ready == 0.6F"
            );
            check(
                tok_chi[4 * mahcu::kTokenWidthV72 + 124] == bf0 &&
                    tok_chi[4 * mahcu::kTokenWidthV72 + 125] == bf0,
                "Stage2B+ Chi-L suji-kuikae excludes 5m(4) from best_chi_d & ukeire"
            );
            int chi_flag_cnt = 0;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                if (tok_chi[static_cast<std::size_t>(f * mahcu::kTokenWidthV72 + 124)] == bf1) {
                    ++chi_flag_cnt;
                }
            }
            check(
                chi_flag_cnt == 1,
                "Stage2B+ exactly one non-kuikae best_chi_d marked in col 124"
            );

            // P2-07 equal-ukeire yaku_ready tie-break: Pon 5p(13) with 2p(10) vs 9p(17) both
            // tenpai tanki uke=3; dropping 9p(17) keeps Tanyao (yaku_ready=1) over 2p(10) (0).
            mahcu::State st_tie{};
            mahcu::reset_state(st_tie);
            st_tie.current_player = 0;
            st_tie.round.dealer = 0;
            st_tie.round.last_player = 1;
            st_tie.round.target = 13;  // 5p
            st_tie.round.dora_indicators[0] = 27;
            mahcu::i8 h_tie[mahcu::kTileTypesWithRed];
            hand_from_tiles({1, 2, 3, 20, 21, 22, 23, 24, 25, 13, 13, 10, 17}, h_tie);
            mahcu::set_player_hand(st_tie.players, 0, h_tie);
            st_tie.players.river[1][0] = mahcu::river_pack_discard(13, false, false);
            st_tie.players.discard_counts[1] = 1;
            st_tie.legal_action_mask[mahcu::kActionPon] = 1;
            st_tie.legal_action_mask[mahcu::kActionPass] = 1;
            st_tie.players.legal_action_mask[0][mahcu::kActionPon] = 1;
            st_tie.players.legal_action_mask[0][mahcu::kActionPass] = 1;
            std::vector<mahcu::u16> tok_tie(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_tie, rules, meta, false, tok_tie.data());
            check(
                tok_tie[34 * mahcu::kTokenWidthV72 + 118] == bf1 &&
                    tok_tie[17 * mahcu::kTokenWidthV72 + 123] == bf1 &&
                    tok_tie[10 * mahcu::kTokenWidthV72 + 123] == bf0,
                "Stage2B+ equal-ukeire tie-break picks yaku-ready discard 9p(17) over 2p(10)"
            );

            // P2-07 best_tile_sh guard on col 125: Pon 3p(11) reaches tenpai (sh=0, uke=3) on
            // discard 9m(8), while Chi-L 3p(11) only reaches 1-shanten (sh=1, uke=33) on 9m(8);
            // worse-shanten Chi-L MUST NOT overwrite tenpai Pon ukeire (3/32) in col 125!
            mahcu::State st_shg{};
            mahcu::reset_state(st_shg);
            st_shg.current_player = 0;
            st_shg.round.dealer = 0;
            st_shg.round.last_player = 3;
            st_shg.round.target = 11;  // 3p
            st_shg.round.dora_indicators[0] = 27;
            mahcu::i8 h_shg[mahcu::kTileTypesWithRed];
            hand_from_tiles({1, 2, 3, 19, 20, 21, 11, 11, 12, 13, 14, 25, 8}, h_shg);
            mahcu::set_player_hand(st_shg.players, 0, h_shg);
            st_shg.players.river[3][0] = mahcu::river_pack_discard(11, false, false);
            st_shg.players.discard_counts[3] = 1;
            st_shg.legal_action_mask[mahcu::kActionPon] = 1;
            st_shg.legal_action_mask[mahcu::kActionChiL] = 1;
            st_shg.legal_action_mask[mahcu::kActionPass] = 1;
            st_shg.players.legal_action_mask[0][mahcu::kActionPon] = 1;
            st_shg.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
            st_shg.players.legal_action_mask[0][mahcu::kActionPass] = 1;
            std::vector<mahcu::u16> tok_shg(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
            mahcu::encode_actor_tokens_v72(tables, st_shg, rules, meta, false, tok_shg.data());
            check(
                std::fabs(bf(tok_shg[8 * mahcu::kTokenWidthV72 + 125]) - (3.0F / 32.0F)) < 1e-3F,
                "Stage2B+ best_tile_sh guard keeps tenpai Pon col 125 (3/32) over 1-shanten Chi-L"
            );

            // public_view == true must STILL zero ALL cols 112..127 across ALL 39 rows!
            std::vector<mahcu::u16> tok_pon_pub(
                static_cast<std::size_t>(mahcu::kTokenFloatsV72),
                0U
            );
            mahcu::encode_actor_tokens_v72(tables, st_pon, rules, meta, true, tok_pon_pub.data());
            bool stage2bp_pub_zero = true;
            for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
                for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
                    if (tok_pon_pub[static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)] !=
                        0U) {
                        stage2bp_pub_zero = false;
                    }
                }
            }
            check(stage2bp_pub_zero, "Stage2B+ public_view zeros all cols 112..127 on claim node");
        }
    }

    if (failures == 0) {
        std::printf("OK: core self-test passed\n");
        return 0;
    }
    return 1;
}
