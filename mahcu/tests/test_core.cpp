// Minimal self-test for the core: table loading, hand predicates and shanten.
// The real behavioural gate is tests/parity_mahjax.py; this binary exists so
// the C++ build fails loudly before a Python process is involved.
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
        ws.players.river[3][0] =
            mahcu::river_mark_claimed(mahcu::river_pack_discard(18, true, true), mahcu::kActionPon, 1);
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
        check(desc[mahcu::kActionPon * mahcu::kActionDescriptorWidth + 5] == 1, "riichi offered_drawn");
    }

    if (failures == 0) {
        std::printf("OK: core self-test passed\n");
        return 0;
    }
    return 1;
}
