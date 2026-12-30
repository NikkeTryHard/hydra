#include "encode_priv.cuh"
#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

GameCtx::GameCtx(
    const LogFileInfo& info,
    int chunk_idx,
    const mahcu::Tables& tbl,
    const hydra3::v71::V71GrpMarkovTable& grp_table,
    bool collect,
    int kd,
    int kb,
    U64 rng_seed_base,
    GameRecord& out_rec,
    std::vector<PrivQJobItem>& out_jobs
)
    : tables(tbl),
      grp(grp_table),
      collect_privq(collect),
      k_deal(kd),
      k_brick(kb),
      chunk_game_idx(chunk_idx),
      rec(out_rec),
      jobs(out_jobs) {
    rec = GameRecord{};
    rec.seed = info.seed;
    rec.split = info.split;
    log_path = info.path;
    hero = info.split;  // Challenger seat = {0,1,2,3} for splits {a,b,c,d}
    rng = rng_seed_base ^ (static_cast<U64>(info.seed) * 0xD6E8FEB86659FD93ULL) ^
        (static_cast<U64>(info.split) * 0xA24BAED4963EE407ULL);
}

void GameCtx::push_ev(int abs_seat, U32 kind, int t37, int meld_lo) {
    if (ev_len >= mahcu::kMaxEventsV72)
        return;
    const bool any_rii = st.players.riichi[0] || st.players.riichi[1] || st.players.riichi[2] ||
        st.players.riichi[3];
    const U32 tb = static_cast<U32>(std::clamp(turn_count / 12, 0, 7));
    // Store absolute seat in rel_seat temporarily; remap per-actor when encoding!
    ev_buf[static_cast<Sz>(ev_len++)] = std::bit_cast<U32>(mahcu::v72_detail::make_pub_event(
        static_cast<U32>(abs_seat & 3),
        kind,
        static_cast<U32>(std::clamp(t37, 0, 36)),
        any_rii ? 1U : 0U,
        tb,
        static_cast<U32>(std::clamp(meld_lo, 0, 33))
    ));
}

void GameCtx::encode_ev_for_actor(int actor, std::array<U32, mahcu::kMaxEventsV72>& out_ev) {
    out_ev.fill(0U);
    for (int i = 0; i < ev_len; ++i) {
        const U32 w = ev_buf[static_cast<Sz>(i)];
        const U32 abs_s = w & 3U;
        const U32 rel_s = static_cast<U32>((static_cast<int>(abs_s) - actor + 4) & 3);
        out_ev[static_cast<Sz>(i)] = (w & ~3U) | rel_s;
    }
}

void GameCtx::add_hand(int p, int t37) {
    if (t37 < 0 || t37 >= 37)
        return;
    st.players.hand_with_red[p][t37] =
        static_cast<mahcu::i8>(st.players.hand_with_red[p][t37] + 1);
    const int f = tile_to_face(t37);
    st.players.hand[p][f] = static_cast<mahcu::i8>(st.players.hand[p][f] + 1);
}

void GameCtx::sub_hand(int p, int t37) {
    if (t37 < 0 || t37 >= 37)
        return;
    if (st.players.hand_with_red[p][t37] > 0) {
        st.players.hand_with_red[p][t37] =
            static_cast<mahcu::i8>(st.players.hand_with_red[p][t37] - 1);
    }
    const int f = tile_to_face(t37);
    if (st.players.hand[p][f] > 0) {
        st.players.hand[p][f] = static_cast<mahcu::i8>(st.players.hand[p][f] - 1);
    }
}

void GameCtx::get_omote_dora34(mahcu::i8 out_dora[34]) {
    for (int f = 0; f < 34; ++f)
        out_dora[f] = 0;
    for (int d = 0; d < n_dora_ind && d < mahcu::kMaxDoraIndicators; ++d) {
        const int ind = static_cast<int>(st.round.dora_indicators[d]);
        if (ind >= 0 && ind < 37) {
            ++out_dora[dora_next_face(tile_to_face(ind))];
        }
    }
}

void GameCtx::update_can_win_all() {
    for (int p = 0; p < 4; ++p) {
        mahcu::hand_can_win_all(tables, st.players.hand_with_red[p], st.players.can_win[p]);
        bool df = false;
        for (int f = 0; f < 34; ++f) {
            if (st.players.can_win[p][f] && discarded_face[p][f]) {
                df = true;
                break;
            }
        }
        st.players.furiten_by_discard[p] = df;
        st.players.furiten_by_pass[p] = temp_furiten[p] || riichi_furiten[p];
    }
}

// GRP leverage scalar at current kyoku state: how much an 8000-pt hero tsumo shifts pt_7d (normalized ~1.0)
double GameCtx::compute_grp_leverage() {
    const Util4 base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);
    auto sc_hi = cur_scores;
    sc_hi[hero] += 8000;
    for (int p = 0; p < 4; ++p) {
        if (p != hero)
            sc_hi[p] -= (p == oya ? 4000 : 2000);
    }
    const Util4 hi_u =
        eval_post_kyoku_util(grp, grand_kyoku, oya, honba, (hero == oya), 0, sc_hi, hero);
    return std::clamp((hi_u.u7d - base_u.u7d) / 25.0, 0.25, 6.0);
}

// Evaluate a single player's non-ura yaku & base score on winning tile t37
bool GameCtx::eval_hand_no_ura(
    int p,
    int win_tile37,
    bool is_tsumo,
    bool is_riichi,
    bool is_dbl_riichi,
    bool is_ippatsu,
    bool is_rinshan,
    bool is_chankan,
    bool is_haitei,
    bool is_houtei,
    bool is_tenhou,
    bool is_chiihou,
    int& out_han,
    int& out_fu,
    bool& out_ym
) {
    mahcu::i8 h37[37];
    for (int i = 0; i < 37; ++i)
        h37[i] = st.players.hand_with_red[p][i];
    // yaku_evaluate expects the 13-tile (3k+1) hand WITHOUT win_tile37!
    int tot = 0;
    for (int i = 0; i < 37; ++i)
        tot += h37[i];
    const int need_pre = 13 - 3 * static_cast<int>(st.players.meld_counts[p]);
    if (tot > need_pre && win_tile37 >= 0 && win_tile37 < 37 && h37[win_tile37] > 0) {
        --h37[win_tile37];
    }
    mahcu::i8 omote[34];
    get_omote_dora34(omote);
    const mahcu::YakuValue yv = mahcu::yaku_evaluate(
        tables,
        h37,
        st.players.melds[p],
        st.players.meld_counts[p],
        win_tile37,
        is_riichi,
        !is_tsumo,  // is_ron!
        grand_kyoku / 4,
        (p - oya + 4) & 3,
        omote,
        true,  // use_red_fives!
        nullptr,
        false  // Tenhou single yakuman
    );
    const bool hand_ym = yv.has_yaku && (yv.fu == 0);
    const bool pure_ym = is_tenhou || is_chiihou;
    if (hand_ym || pure_ym) {
        out_ym = true;
        out_han = (hand_ym ? static_cast<int>(yv.fan) : 0) + (pure_ym ? 1 : 0);
        out_fu = 0;
        return true;
    }
    int sit = 0;
    if (is_dbl_riichi)
        sit += 1;  // yaku_evaluate already counts 1 for is_riichi
    if (is_ippatsu)
        sit += 1;
    if (is_rinshan)
        sit += 1;
    if (is_chankan)
        sit += 1;
    if (is_haitei)
        sit += 1;
    if (is_houtei)
        sit += 1;
    if (!yv.has_yaku && sit == 0) {
        out_ym = false;
        out_han = 0;
        out_fu = 0;
        return false;
    }
    out_ym = false;
    out_han = static_cast<int>(yv.fan) + sit;
    out_fu = std::max(20, static_cast<int>(yv.fu));
    return true;
}

}  // namespace hydra3::aivat
