// Python surface for parity testing and rollout integration.
//
// Arrays are returned as copies with MahJax's field names and shapes, so the
// parity harness can diff a state or observation without a translation layer.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>
#include <vector>

#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/round.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/yaku.hpp"

namespace py = pybind11;
using namespace mahcu;

namespace {

template <typename T>
py::array_t<T> copy_array(const T* data, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    std::memcpy(out.mutable_data(), data, sizeof(T) * static_cast<std::size_t>(out.size()));
    return out;
}

template <typename T, std::size_t N>
py::array_t<T> copy_array(const T (&data)[N]) {
    return copy_array(data, {static_cast<py::ssize_t>(N)});
}

template <typename T, std::size_t A, std::size_t B>
py::array_t<T> copy_array(const T (&data)[A][B]) {
    return copy_array(&data[0][0], {static_cast<py::ssize_t>(A), static_cast<py::ssize_t>(B)});
}

template <typename T, std::size_t A, std::size_t B, std::size_t C>
py::array_t<T> copy_array(const T (&data)[A][B][C]) {
    return copy_array(
        &data[0][0][0],
        {static_cast<py::ssize_t>(A), static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(C)}
    );
}

py::dict observation_dict(const Observation& obs) {
    py::dict out;
    out["hand"] = copy_array(obs.hand);
    out["is_red"] = copy_array(obs.is_red);
    out["last_draw"] = obs.last_draw;
    out["shanten_count"] = obs.shanten_count;
    out["discard_shanten"] = copy_array(obs.discard_shanten);
    out["can_win"] = copy_array(obs.can_win);
    out["discard_can_win"] = copy_array(obs.discard_can_win);
    out["furiten"] = obs.furiten;
    out["is_discard_node"] = obs.is_discard_node;
    out["melds"] = copy_array(obs.melds);
    out["action_history"] = copy_array(obs.action_history);
    out["scores"] = copy_array(obs.scores);
    out["round"] = obs.round;
    out["round_limit"] = obs.round_limit;
    out["honba"] = obs.honba;
    out["kyotaku"] = obs.kyotaku;
    out["prevalent_wind"] = obs.prevalent_wind;
    out["seat_wind"] = obs.seat_wind;
    out["dora_indicators"] = copy_array(obs.dora_indicators);
    out["ippatsu"] = copy_array(obs.ippatsu);
    out["riichi"] = copy_array(obs.riichi);
    out["is_hand_concealed"] = copy_array(obs.is_hand_concealed);
    out["wall_remaining"] = obs.wall_remaining;
    out["tiles_seen"] = copy_array(obs.tiles_seen);
    out["target"] = obs.target;
    out["last_player"] = obs.last_player;
    return out;
}

py::dict players_dict(const PlayerState& players) {
    py::dict out;
    out["hand"] = copy_array(players.hand);
    out["hand_with_red"] = copy_array(players.hand_with_red);
    out["hand_ids"] = copy_array(players.hand_ids);
    out["legal_action_mask"] = copy_array(players.legal_action_mask);
    out["can_win"] = copy_array(players.can_win);
    out["has_yaku"] = copy_array(players.has_yaku);
    out["fan"] = copy_array(players.fan);
    out["fu"] = copy_array(players.fu);
    out["melds"] = copy_array(players.melds);
    out["meld_counts"] = copy_array(players.meld_counts);
    out["river"] = copy_array(players.river);
    out["discard_counts"] = copy_array(players.discard_counts);
    out["riichi"] = copy_array(players.riichi);
    out["riichi_declared"] = copy_array(players.riichi_declared);
    out["double_riichi"] = copy_array(players.double_riichi);
    out["ippatsu"] = copy_array(players.ippatsu);
    out["furiten_by_discard"] = copy_array(players.furiten_by_discard);
    out["furiten_by_pass"] = copy_array(players.furiten_by_pass);
    out["is_hand_concealed"] = copy_array(players.is_hand_concealed);
    out["pon"] = copy_array(players.pon);
    out["has_won"] = copy_array(players.has_won);
    out["n_kan"] = copy_array(players.n_kan);
    out["has_nagashi_mangan"] = copy_array(players.has_nagashi_mangan);
    return out;
}

py::dict round_dict(const RoundState& round) {
    py::dict out;
    out["action_history"] = copy_array(round.action_history);
    out["round_step"] = round.round_step;
    out["history_overflow"] = round.history_overflow;
    out["round"] = round.round;
    out["round_limit"] = round.round_limit;
    out["terminated_round"] = round.terminated_round;
    out["honba"] = round.honba;
    out["kyotaku"] = round.kyotaku;
    out["init_wind"] = copy_array(round.init_wind);
    out["seat_wind"] = copy_array(round.seat_wind);
    out["dealer"] = round.dealer;
    out["order_points"] = copy_array(round.order_points);
    out["score"] = copy_array(round.score);
    out["deck"] = copy_array(round.deck);
    out["next_deck_ix"] = round.next_deck_ix;
    out["last_deck_ix"] = round.last_deck_ix;
    out["draw_next"] = round.draw_next;
    out["last_draw"] = round.last_draw;
    out["last_player"] = round.last_player;
    out["dora_indicators"] = copy_array(round.dora_indicators);
    out["ura_dora_indicators"] = copy_array(round.ura_dora_indicators);
    out["is_abortive_draw_normal"] = round.is_abortive_draw_normal;
    out["dummy_count"] = round.dummy_count;
    out["is_haitei"] = round.is_haitei;
    out["target"] = round.target;
    out["n_kan_doras"] = round.n_kan_doras;
    out["kan_declared"] = round.kan_declared;
    out["can_after_kan"] = round.can_after_kan;
    out["can_robbing_kan"] = round.can_robbing_kan;
    return out;
}

py::dict state_dict(const State& state) {
    py::dict out;
    out["current_player"] = state.current_player;
    out["legal_action_mask"] = copy_array(state.legal_action_mask);
    out["step_count"] = state.step_count;
    out["rewards"] = copy_array(state.rewards);
    out["pending_rewards"] = copy_array(state.pending_rewards);
    out["pending_winners"] = copy_array(state.pending_winners);
    out["terminated"] = state.terminated;
    out["truncated"] = state.truncated;
    out["players"] = players_dict(state.players);
    out["round_state"] = round_dict(state.round);
    return out;
}

class Context {
public:
    explicit Context(const std::string& table_directory) {
        std::string error;
        if (!load_tables(table_directory, tables_, error)) {
            throw std::runtime_error(error);
        }
    }

    TableSet& tables() {
        return tables_;
    }

private:
    TableSet tables_;
};

class Game {
public:
    Game(Context& context, int round_limit, bool one_round)
        : context_(&context),
          config_{
              .rules = RuleConfig{},
              .round_limit = static_cast<i8>(round_limit),
              .one_round = one_round
          } {}

    void reset(
        const py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>& ids,
        int dealer
    ) {
        if (ids.ndim() != 1 || ids.shape(0) != kPhysicalTiles) {
            throw std::invalid_argument("deck must have 136 physical tile ids");
        }
        if (dealer < 0 || dealer >= kPlayers) {
            throw std::invalid_argument("dealer must be in 0..3");
        }
        PreparedRound prepared{};
        prepare_round_assets(context_->tables().view, config_.rules, ids.data(), prepared);
        reset_with_dealer(context_->tables().view, state_, dealer, prepared, config_);
    }

    void step(
        int action,
        const py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>& next_ids
    ) {
        if (next_ids.ndim() != 1 || next_ids.shape(0) != kPhysicalTiles) {
            throw std::invalid_argument("next deck must have 136 physical tile ids");
        }
        PreparedRound prepared{};
        prepare_round_assets(context_->tables().view, config_.rules, next_ids.data(), prepared);
        mahcu::step(context_->tables().view, state_, action, prepared, config_);
    }

    py::dict observe() const {
        Observation obs{};
        mahcu::observe(context_->tables().view, state_, obs);
        return observation_dict(obs);
    }

    py::dict state() const {
        return state_dict(state_);
    }

    py::array_t<std::uint8_t> legal_mask() const {
        return copy_array(state_.legal_action_mask);
    }

    py::array_t<float> encode_tokens() const {
        py::array_t<float> out({kTokenCount, kTokenWidth});
        mahcu::encode_actor_tokens(state_, out.mutable_data());
        return out;
    }

    py::array_t<std::uint16_t> encode_tokens_bf16() const {
        py::array_t<std::uint16_t> out({kTokenCount, kTokenWidth});
        mahcu::encode_actor_tokens_bf16(state_, out.mutable_data());
        return out;
    }

    py::array_t<std::int32_t> encode_action_descriptors() const {
        py::array_t<std::int32_t> out({kActionDescriptorCount, kActionDescriptorWidth});
        mahcu::encode_action_descriptors(state_, out.mutable_data());
        return out;
    }

    int current_player() const {
        return state_.current_player;
    }

    bool terminated() const {
        return state_.terminated != 0;
    }

    int step_count() const {
        return state_.step_count;
    }

private:
    Context* context_;
    EngineConfig config_{};
    State state_{};
};

py::array_t<bool> can_win_all(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    if (hand.ndim() != 1 || hand.shape(0) != kTileTypesWithRed) {
        throw std::invalid_argument("hand must have 37 faces");
    }
    bool result[kTileTypes];
    hand_can_win_all(context.tables().view, hand.data(), result);
    return copy_array(result);
}

py::array_t<bool> discard_tenpai_all(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    if (hand.ndim() != 1 || hand.shape(0) != kTileTypesWithRed) {
        throw std::invalid_argument("hand must have 37 faces");
    }
    bool result[kTileTypes];
    hand_discard_tenpai_all(context.tables().view, hand.data(), result);
    return copy_array(result);
}

py::array_t<std::int8_t> shanten_detailed(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    if (hand.ndim() != 1 || hand.shape(0) != kTileTypesWithRed) {
        throw std::invalid_argument("hand must have 37 faces");
    }
    i8 result[kTileTypes * 3];
    shanten_detailed_discard(context.tables().view, hand.data(), result);
    return copy_array(result, {kTileTypes, 3});
}

int shanten_of(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    if (hand.ndim() != 1 || hand.shape(0) != kTileTypesWithRed) {
        throw std::invalid_argument("hand must have 37 faces");
    }
    i32 counts[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        counts[type] = hand.data()[type];
    }
    counts[4] += hand.data()[34];
    counts[13] += hand.data()[35];
    counts[22] += hand.data()[36];
    return shanten_number(context.tables().view, counts);
}

template <typename Array>
void require_1d(const Array& arr, py::ssize_t expected, const char* message) {
    if (arr.ndim() != 1 || arr.shape(0) != expected) {
        throw std::invalid_argument(message);
    }
}

void validate_judge_args(
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand,
    const py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>& melds,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& dora,
    int n_meld,
    int last_tile,
    int prevalent_wind,
    int seat_wind
) {
    require_1d(hand, kTileTypesWithRed, "hand must have 37 faces");
    require_1d(melds, kMaxMelds, "melds must have 4 slots");
    require_1d(dora, kTileTypes, "dora must have 34 faces");
    if (n_meld < 0 || n_meld > kMaxMelds) {
        throw std::invalid_argument("n_meld must be in [0, 4]");
    }
    if (last_tile < 0 || last_tile >= kTileTypesWithRed) {
        throw std::invalid_argument("last_tile must be in [0, 36]");
    }
    if (prevalent_wind < 0 || prevalent_wind >= kPlayers) {
        throw std::invalid_argument("prevalent_wind must be in [0, 3]");
    }
    if (seat_wind < 0 || seat_wind >= kPlayers) {
        throw std::invalid_argument("seat_wind must be in [0, 3]");
    }
}

bool is_tenpai(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    require_1d(hand, kTileTypesWithRed, "hand must have 37 faces");
    return hand_is_tenpai(context.tables().view, hand.data());
}

bool can_tsumo(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand
) {
    require_1d(hand, kTileTypesWithRed, "hand must have 37 faces");
    return hand_can_tsumo(context.tables().view, hand.data());
}

bool can_ron(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand,
    int tile
) {
    require_1d(hand, kTileTypesWithRed, "hand must have 37 faces");
    if (tile < 0 || tile >= kTileTypesWithRed) {
        throw std::invalid_argument("tile must be in [0, 36]");
    }
    return hand_can_ron(context.tables().view, hand.data(), tile);
}

py::dict judge_debug(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand,
    const py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>& melds,
    int n_meld,
    int last_tile,
    bool riichi,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& dora,
    bool use_red_fives,
    bool enable_single_double_yakuman = false
) {
    validate_judge_args(hand, melds, dora, n_meld, last_tile, prevalent_wind, seat_wind);
    u16 meld_array[kMaxMelds];
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        meld_array[slot] = melds.data()[slot];
    }
    i8 dora_array[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        dora_array[type] = static_cast<i8>(dora.data()[type]);
    }
    YakuBreakdown breakdown{};
    const YakuValue value = yaku_evaluate(
        context.tables().view,
        hand.data(),
        meld_array,
        n_meld,
        last_tile,
        riichi,
        is_ron,
        prevalent_wind,
        seat_wind,
        dora_array,
        use_red_fives,
        &breakdown,
        enable_single_double_yakuman
    );
    py::dict details;
    details["has_yaku"] = value.has_yaku;
    details["fan"] = value.fan;
    details["fu"] = value.fu;
    details["fan_yaku"] = breakdown.fan_yaku;
    details["fan_dora"] = breakdown.fan_dora;
    details["red_fan"] = breakdown.red_fan;
    details["tile_count"] = breakdown.tile_count;
    details["pattern_fu"] = copy_array(breakdown.pattern_fu);
    details["best_pattern"] = breakdown.best_pattern;
    details["meld_fu"] = breakdown.meld_fu;
    details["base_fu"] = breakdown.base_fu;
    details["hand_concealed"] = breakdown.hand_concealed;
    details["yaku"] = copy_array(breakdown.yaku);
    return details;
}

py::tuple judge(
    Context& context,
    const py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>& hand,
    const py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>& melds,
    int n_meld,
    int last_tile,
    bool riichi,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& dora,
    bool use_red_fives,
    bool enable_single_double_yakuman = false
) {
    validate_judge_args(hand, melds, dora, n_meld, last_tile, prevalent_wind, seat_wind);
    u16 meld_array[kMaxMelds];
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        meld_array[slot] = melds.data()[slot];
    }
    i8 dora_array[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        dora_array[type] = static_cast<i8>(dora.data()[type]);
    }
    const YakuValue value = yaku_evaluate(
        context.tables().view,
        hand.data(),
        meld_array,
        n_meld,
        last_tile,
        riichi,
        is_ron,
        prevalent_wind,
        seat_wind,
        dora_array,
        use_red_fives,
        nullptr,
        enable_single_double_yakuman
    );
    return py::make_tuple(value.has_yaku, value.fan, value.fu);
}

}  // namespace

PYBIND11_MODULE(mahcu_core, m) {
    m.doc() = "Batched riichi rule core for hydra3 (parity + rollout)";

    py::class_<Context>(m, "Context")
        .def(py::init<const std::string&>(), py::arg("table_directory"));

    py::class_<Game>(m, "Game")
        .def(
            py::init<Context&, int, bool>(),
            py::arg("context"),
            py::arg("round_limit") = 7,
            py::arg("one_round") = false,
            py::keep_alive<1, 2>()
        )
        .def("reset", &Game::reset, py::arg("physical_ids"), py::arg("dealer"))
        .def("step", &Game::step, py::arg("action"), py::arg("next_physical_ids"))
        .def("observe", &Game::observe)
        .def("state", &Game::state)
        .def("legal_mask", &Game::legal_mask)
        .def("encode_tokens", &Game::encode_tokens)
        .def("encode_tokens_bf16", &Game::encode_tokens_bf16)
        .def("encode_action_descriptors", &Game::encode_action_descriptors)
        .def_property_readonly("current_player", &Game::current_player)
        .def_property_readonly("terminated", &Game::terminated)
        .def_property_readonly("step_count", &Game::step_count);

    m.def("can_win_all", &can_win_all);
    m.def("discard_tenpai_all", &discard_tenpai_all);
    m.def("shanten_detailed", &shanten_detailed);
    m.def("shanten", &shanten_of);
    m.def("is_tenpai", &is_tenpai);
    m.def("can_tsumo", &can_tsumo);
    m.def("can_ron", &can_ron);
    m.def(
        "judge",
        &judge,
        py::arg("context"),
        py::arg("hand"),
        py::arg("melds"),
        py::arg("n_meld"),
        py::arg("last_tile"),
        py::arg("riichi"),
        py::arg("is_ron"),
        py::arg("prevalent_wind"),
        py::arg("seat_wind"),
        py::arg("dora"),
        py::arg("use_red_fives"),
        py::arg("enable_single_double_yakuman") = false
    );
    m.def(
        "judge_debug",
        &judge_debug,
        py::arg("context"),
        py::arg("hand"),
        py::arg("melds"),
        py::arg("n_meld"),
        py::arg("last_tile"),
        py::arg("riichi"),
        py::arg("is_ron"),
        py::arg("prevalent_wind"),
        py::arg("seat_wind"),
        py::arg("dora"),
        py::arg("use_red_fives"),
        py::arg("enable_single_double_yakuman") = false
    );
    m.def("tile_type", &to_tile_type);
    m.def("tile_from_id", &tile_from_id);
}
