// Python surface for the CUDA batch engine.
//
// The policy loop needs legal masks and observations per decision; both are
// returned as ordinary NumPy arrays. The arrays are copies, which is cheap
// relative to the policy at the batch sizes this engine targets.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"

namespace py = pybind11;
using namespace mahcu;

namespace {

class Context {
public:
    explicit Context(const std::string& table_directory) {
        std::string error;
        if (!load_tables(table_directory, tables_, error)) {
            throw std::runtime_error(error);
        }
    }

    [[nodiscard]] const Tables& tables() const {
        return tables_.view;
    }

private:
    TableSet tables_;
};

using U8Array = py::array_t<u8, py::array::c_style | py::array::forcecast>;
using I32Array = py::array_t<i32, py::array::c_style | py::array::forcecast>;

void require_2d(const U8Array& array, py::ssize_t rows, py::ssize_t columns, const char* name) {
    if (array.ndim() != 2 || array.shape(0) != rows || array.shape(1) != columns) {
        throw std::invalid_argument(
            std::string(name) + " must have shape (" + std::to_string(rows) + ", " +
            std::to_string(columns) + ")"
        );
    }
}

template <typename T, std::size_t N>
py::array_t<T> gather_array(
    const std::vector<Observation>& observations,
    const T (Observation::*member)[N]
) {
    const auto games = static_cast<py::ssize_t>(observations.size());
    py::array_t<T> out({games, static_cast<py::ssize_t>(N)});
    T* destination = out.mutable_data();
    for (std::size_t game = 0; game < observations.size(); ++game) {
        std::memcpy(destination + game * N, observations[game].*member, sizeof(T) * N);
    }
    return out;
}

template <typename T, std::size_t N, std::size_t M>
py::array_t<T> gather_array2(
    const std::vector<Observation>& observations,
    const T (Observation::*member)[N][M]
) {
    const auto games = static_cast<py::ssize_t>(observations.size());
    py::array_t<T> out({games, static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(M)});
    T* destination = out.mutable_data();
    for (std::size_t game = 0; game < observations.size(); ++game) {
        std::memcpy(destination + game * N * M, observations[game].*member, sizeof(T) * N * M);
    }
    return out;
}

template <typename T, std::size_t N, std::size_t M, std::size_t K>
py::array_t<T> gather_array3(
    const std::vector<Observation>& observations,
    const T (Observation::*member)[N][M][K]
) {
    const auto games = static_cast<py::ssize_t>(observations.size());
    py::array_t<T> out(
        {games,
         static_cast<py::ssize_t>(N),
         static_cast<py::ssize_t>(M),
         static_cast<py::ssize_t>(K)}
    );
    T* destination = out.mutable_data();
    for (std::size_t game = 0; game < observations.size(); ++game) {
        std::memcpy(
            destination + game * N * M * K,
            observations[game].*member,
            sizeof(T) * N * M * K
        );
    }
    return out;
}

template <typename T>
py::array_t<T> gather_scalar(
    const std::vector<Observation>& observations,
    const T Observation::* member
) {
    const auto games = static_cast<py::ssize_t>(observations.size());
    py::array_t<T> out(games);
    T* destination = out.mutable_data();
    for (std::size_t game = 0; game < observations.size(); ++game) {
        destination[game] = observations[game].*member;
    }
    return out;
}

py::dict observation_dict(const std::vector<Observation>& observations) {
    py::dict out;
    out["hand"] = gather_array<i8, kTileTypes>(observations, &Observation::hand);
    out["is_red"] = gather_array<u8, kTileTypes>(observations, &Observation::is_red);
    out["last_draw"] = gather_scalar<i8>(observations, &Observation::last_draw);
    out["shanten_count"] = gather_scalar<i8>(observations, &Observation::shanten_count);
    out["discard_shanten"] =
        gather_array2<i8, kTileTypes, 3>(observations, &Observation::discard_shanten);
    out["can_win"] = gather_array<u8, kTileTypes>(observations, &Observation::can_win);
    out["discard_can_win"] =
        gather_array2<i8, kTileTypes, kTileTypes>(observations, &Observation::discard_can_win);
    out["furiten"] = gather_scalar<u8>(observations, &Observation::furiten);
    out["is_discard_node"] = gather_scalar<u8>(observations, &Observation::is_discard_node);
    out["melds"] = gather_array3<i8, 3, kPlayers, kMaxMelds>(observations, &Observation::melds);
    out["action_history"] =
        gather_array2<i8, 3, kActionHistoryLength>(observations, &Observation::action_history);
    out["scores"] = gather_array<i32, kPlayers>(observations, &Observation::scores);
    out["round"] = gather_scalar<i8>(observations, &Observation::round);
    out["round_limit"] = gather_scalar<i8>(observations, &Observation::round_limit);
    out["honba"] = gather_scalar<i32>(observations, &Observation::honba);
    out["kyotaku"] = gather_scalar<i8>(observations, &Observation::kyotaku);
    out["prevalent_wind"] = gather_scalar<i8>(observations, &Observation::prevalent_wind);
    out["seat_wind"] = gather_scalar<i8>(observations, &Observation::seat_wind);
    out["dora_indicators"] =
        gather_array<i8, kMaxDoraIndicators>(observations, &Observation::dora_indicators);
    out["ippatsu"] = gather_array<u8, kPlayers>(observations, &Observation::ippatsu);
    out["riichi"] = gather_array<u8, kPlayers>(observations, &Observation::riichi);
    out["is_hand_concealed"] =
        gather_array<u8, kPlayers>(observations, &Observation::is_hand_concealed);
    out["wall_remaining"] = gather_scalar<i32>(observations, &Observation::wall_remaining);
    out["tiles_seen"] = gather_array<i8, kTileTypes>(observations, &Observation::tiles_seen);
    out["target"] = gather_scalar<i8>(observations, &Observation::target);
    out["last_player"] = gather_scalar<i8>(observations, &Observation::last_player);
    return out;
}

class Batch {
public:
    Batch(Context& context, int games, u64 seed, int round_limit, bool one_round, bool warp_layout)
        : batch_(
              context.tables(),
              EngineConfig{.round_limit = static_cast<i8>(round_limit), .one_round = one_round},
              games,
              seed,
              warp_layout
          ) {}

    void reset_seeded() {
        batch_.reset();
    }

    void reset_with_ids(const U8Array& ids, const I32Array& dealers) {
        require_2d(ids, batch_.games(), kPhysicalTiles, "ids");
        if (dealers.ndim() != 1 || dealers.shape(0) != batch_.games()) {
            throw std::invalid_argument("dealers must have shape (games,)");
        }
        batch_.reset_with_ids(ids.data(), dealers.data());
    }

    void step_with_ids(const I32Array& actions, const U8Array& ids) {
        if (actions.ndim() != 1 || actions.shape(0) != batch_.games()) {
            throw std::invalid_argument("actions must have shape (games,)");
        }
        require_2d(ids, batch_.games(), kPhysicalTiles, "ids");
        batch_.step_with_ids(actions.data(), ids.data());
    }

    void step_auto(const I32Array& actions) {
        if (actions.ndim() != 1 || actions.shape(0) != batch_.games()) {
            throw std::invalid_argument("actions must have shape (games,)");
        }
        batch_.step(actions.data());
    }

    void self_play(int decisions) {
        batch_.self_play(decisions);
    }

    void lookahead() {
        batch_.lookahead();
    }

    py::dict observe() {
        std::vector<Observation> observations(static_cast<std::size_t>(batch_.games()));
        batch_.observe(observations.data());
        return observation_dict(observations);
    }

    py::array_t<u8> legal_masks() {
        py::array_t<u8> out({batch_.games(), kMaxActions});
        batch_.download_legal_masks(out.mutable_data());
        return out;
    }

    py::array_t<i8> current_players() {
        py::array_t<i8> out(batch_.games());
        batch_.download_current_players(out.mutable_data());
        return out;
    }

    py::array_t<u8> terminated() {
        py::array_t<u8> out(batch_.games());
        batch_.download_terminated(out.mutable_data());
        return out;
    }

    py::dict packet() {
        batch_.encode_packet();
        py::array_t<std::uint16_t> tokens({batch_.games(), kTokenCount, kTokenWidth});
        py::array_t<std::int32_t> descriptors(
            {batch_.games(), kActionDescriptorCount, kActionDescriptorWidth}
        );
        batch_.download_packet(tokens.mutable_data(), descriptors.mutable_data());
        py::dict out;
        out["tokens"] = tokens;
        out["descriptors"] = descriptors;
        return out;
    }

    py::dict benchmark(int decisions, int warmup, bool observe_each, bool packet_each) {
        u64 count = 0;
        const double seconds = batch_.time_self_play(
            decisions,
            warmup,
            observe_each ? 1 : 0,
            packet_each ? 1 : 0,
            &count
        );
        py::dict out;
        out["seconds"] = seconds;
        out["decisions"] = count;
        out["decisions_per_s"] = static_cast<double>(count) / seconds;
        return out;
    }

private:
    CudaBatch batch_;
};

}  // namespace

PYBIND11_MODULE(mahcu_cuda, m) {
    m.doc() = "CUDA batch simulator for hydra3 (rules, observations, legal masks)";

    py::class_<Context>(m, "Context", py::module_local())
        .def(py::init<const std::string&>(), py::arg("table_directory"));

    py::class_<Batch>(m, "Batch", py::module_local())
        .def(
            py::init<Context&, int, std::uint64_t, int, bool, bool>(),
            py::arg("context"),
            py::arg("games"),
            py::arg("seed"),
            py::arg("round_limit") = 7,
            py::arg("one_round") = false,
            py::arg("warp_layout") = false,
            py::keep_alive<1, 2>()
        )
        .def("reset_seeded", &Batch::reset_seeded)
        .def("reset_with_ids", &Batch::reset_with_ids, py::arg("ids"), py::arg("dealers"))
        .def("step_with_ids", &Batch::step_with_ids, py::arg("actions"), py::arg("ids"))
        .def("step_auto", &Batch::step_auto, py::arg("actions"))
        .def("self_play", &Batch::self_play, py::arg("decisions"))
        .def("lookahead", &Batch::lookahead)
        .def("observe", &Batch::observe)
        .def("legal_masks", &Batch::legal_masks)
        .def("current_players", &Batch::current_players)
        .def("terminated", &Batch::terminated)
        .def("packet", &Batch::packet)
        .def(
            "benchmark",
            &Batch::benchmark,
            py::arg("decisions"),
            py::arg("warmup") = 64,
            py::arg("observe_each") = false,
            py::arg("packet_each") = false
        );
}
