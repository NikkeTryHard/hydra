#include "tests/ext_mortal_host/host_tests.hpp"

namespace hydra3_tpu_tests::ext_mortal_host {

float obs_at_nchw(const std::vector<float>& obs, int ch, int col) noexcept {
    return obs
        [static_cast<std::size_t>(ch) * static_cast<std::size_t>(kMortalLen) +
         static_cast<std::size_t>(col)];
}

float obs_at_nlc(const std::vector<float>& obs, int ch, int col) noexcept {
    return obs
        [static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh) +
         static_cast<std::size_t>(ch)];
}

State make_crafted_discard_state(
    const Tables& tables,
    const std::vector<int>& tiles37,
    int last_draw,
    int live_wall_tiles
) {
    State st{};
    reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.round = 0;
    st.round.dora_indicators[0] = 0;  // 1m indicator -> 2m dora
    st.round.n_kan_doras = 0;
    st.round.last_deck_ix = 14;
    st.round.next_deck_ix = 14 + live_wall_tiles - 1;
    st.round.last_draw = static_cast<i8>(last_draw);
    st.round.target = -1;
    st.round.last_player = -1;

    i8 h37[kTileTypesWithRed] = {};
    for (int t : tiles37) {
        ++h37[t];
    }
    set_player_hand(st.players, 0, h37);

    // Pre-draw 13-tile waits for can_win.
    i8 pre37[kTileTypesWithRed] = {};
    std::memcpy(pre37, h37, sizeof(pre37));
    if (last_draw >= 0 && last_draw < kTileTypesWithRed && pre37[last_draw] > 0) {
        --pre37[last_draw];
    }
    mahcu::hand_can_win_all(tables, pre37, st.players.can_win[0]);

    for (int t = 0; t < kTileTypesWithRed; ++t) {
        if (h37[t] > 0) {
            st.legal_action_mask[t] = 1U;
            st.players.legal_action_mask[0][t] = 1U;
        }
    }
    st.legal_action_mask[kActionTsumogiri] = 1U;
    st.players.legal_action_mask[0][kActionTsumogiri] = 1U;
    return st;
}

}  // namespace hydra3_tpu_tests::ext_mortal_host
