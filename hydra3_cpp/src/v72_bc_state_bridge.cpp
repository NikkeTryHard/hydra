#include "v72_bc_state_bridge.hpp"

#ifdef HYDRA3_HAS_BC_RUST

#include "v72_bc_state_bridge_hand.hpp"
#include "v72_bc_state_bridge_state.hpp"

namespace hydra3::v72 {

void v72_bc_raw_to_mahcu_state(
    const H3BcV72RawDecision& raw,
    mahcu::State& st_out,
    const mahcu::Tables* tables,
    const mahcu::RuleConfig& rules
) {
    mahcu::reset_state(st_out);
    const H3MjaiPublicState& pub = raw.pub;
    const int hero = static_cast<int>(pub.seat) & 3;

    st_out.current_player = static_cast<mahcu::i8>(hero);
    st_out.round.round = static_cast<mahcu::i8>(pub.round_index);
    st_out.round.round_limit = 7;
    st_out.round.dealer = static_cast<mahcu::i8>(pub.dealer & 3U);
    st_out.round.honba = static_cast<mahcu::i32>(pub.honba);
    st_out.round.kyotaku = static_cast<mahcu::i8>(pub.kyotaku);
    st_out.round.last_draw = static_cast<mahcu::i8>(pub.last_draw);
    st_out.round.last_player = static_cast<mahcu::i8>(pub.last_player);
    st_out.round.target = static_cast<mahcu::i8>(pub.target_tile);
    st_out.round.kan_declared = (pub.kan_declared != 0U);
    st_out.round.can_after_kan = (pub.is_after_kan != 0U);
    st_out.round.can_robbing_kan = (pub.is_chankan != 0U);
    st_out.round.is_haitei = (pub.live_wall == 0U && pub.is_after_kan == 0U);

    int total_kans = 0;
    bc_bridge_detail::populate_players_public(raw, st_out, total_kans);
    bc_bridge_detail::populate_omniscient_hands_and_waits(raw, hero, st_out);
    bc_bridge_detail::populate_unseen_pool_and_dora(raw, total_kans, st_out);
    bc_bridge_detail::reconstruct_action_history_v72(raw, st_out);

    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st_out.legal_action_mask[a] = pub.legal_mask[a];
        st_out.players.legal_action_mask[hero][a] = pub.legal_mask[a];
    }
    if (tables != nullptr) {
        populate_offered_win_yaku_for_hero(*tables, rules, st_out);
    }
}

}  // namespace hydra3::v72

#endif
