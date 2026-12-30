#pragma once

#include "mahcu/state.hpp"
#include "nb_common.hpp"

namespace hydra3::tpu_nb {

inline constexpr float kDefaultPayoffPl120Nb[4] = {
    0.75F,
    5.0F / 12.0F,
    -1.0F / 12.0F,
    -13.0F / 12.0F,
};

inline mahcu::State state_from_bytes(const nb::bytes& raw, const char* fn) {
    if (raw.size() != sizeof(mahcu::State)) {
        throw std::invalid_argument(
            std::string(fn) + ": state_bytes size mismatch (got " + std::to_string(raw.size()) +
            ", expected " + std::to_string(sizeof(mahcu::State)) + ")"
        );
    }
    mahcu::State st{};
    std::memcpy(&st, raw.c_str(), sizeof(mahcu::State));
    return st;
}

inline std::vector<mahcu::State> parse_state_bytes_list(const nb::object& obj, const char* fn) {
    if (nb::isinstance<nb::bytes>(obj)) {
        throw std::invalid_argument(
            std::string(fn) + ": state_bytes_list must be a sequence of bytes, not bytes"
        );
    }
    std::vector<mahcu::State> roots;
    for (nb::handle item : obj) {
        roots.push_back(state_from_bytes(nb::cast<nb::bytes>(item), fn));
    }
    return roots;
}

inline void parse_payoff4(const nb::object& obj, float out[4]) {
    if (obj.is_none()) {
        std::memcpy(out, kDefaultPayoffPl120Nb, 4U * sizeof(float));
        return;
    }
    auto arr = nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(obj);
    std::memcpy(out, arr.data(), 4U * sizeof(float));
}

}  // namespace hydra3::tpu_nb
