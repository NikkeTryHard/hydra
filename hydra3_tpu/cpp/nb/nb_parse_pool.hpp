#pragma once

#include "mahcu_tpu_pool.hpp"
#include "nb_common.hpp"

namespace hydra3::tpu_nb {

inline std::int32_t* parse_opt_comb_out(
    const nb::object& obj,
    int expected_len,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument("comb_out length must equal batch_per_cohort");
    }
    return hold.data();
}

inline const std::uint8_t* parse_opt_seat_is_minor(
    const nb::object& obj,
    int expected_batch,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold,
    bool& per_seat_mask
) {
    per_seat_mask = false;
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "seat_is_minor must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (hold.ndim() == 1U && static_cast<int>(hold.shape(0)) == expected_batch) {
        per_seat_mask = false;
        return static_cast<const std::uint8_t*>(hold.data());
    }
    if (hold.ndim() == 2U && static_cast<int>(hold.shape(0)) == expected_batch &&
        hold.shape(1) == 4U) {
        per_seat_mask = true;
        return static_cast<const std::uint8_t*>(hold.data());
    }
    throw std::invalid_argument("seat_is_minor must have shape (B,) or (B, 4)");
}

inline const std::uint8_t* parse_opt_replacement_seat_is_minor(
    const nb::object& obj,
    int expected_batch,
    bool has_base_mask,
    bool per_seat_mask,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    if (!has_base_mask) {
        throw std::invalid_argument("replacement_seat_is_minor requires seat_is_minor");
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "replacement_seat_is_minor must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (per_seat_mask) {
        if (hold.ndim() == 2U && static_cast<int>(hold.shape(0)) == expected_batch &&
            hold.shape(1) == 4U) {
            return static_cast<const std::uint8_t*>(hold.data());
        }
        throw std::invalid_argument(
            "replacement_seat_is_minor must have shape (B, 4) when seat_is_minor is (B, 4)"
        );
    }
    if (hold.ndim() == 1U && static_cast<int>(hold.shape(0)) == expected_batch) {
        return static_cast<const std::uint8_t*>(hold.data());
    }
    throw std::invalid_argument(
        "replacement_seat_is_minor must have shape (B,) when seat_is_minor is (B,)"
    );
}

inline const std::uint8_t* parse_opt_hero_seat_mask(
    const nb::object& obj,
    int expected_batch,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "hero_seat_mask must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (hold.ndim() != 2U || static_cast<int>(hold.shape(0)) != expected_batch ||
        hold.shape(1) != 4U) {
        throw std::invalid_argument("hero_seat_mask must have shape (B, 4)");
    }
    return static_cast<const std::uint8_t*>(hold.data());
}

inline std::uint32_t* parse_opt_out_step_stats_u32(
    const nb::object& obj,
    nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.shape(0) < hydra3::tpu_host::kStepStatsExtCount) {
        throw std::invalid_argument("out_step_stats_u32 length must be >= 26");
    }
    return hold.data();
}

inline void write_opt_ev_trunc_cnt(const nb::object& obj, std::uint32_t ev_trunc) {
    if (obj.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (arr.shape(0) < 1U) {
        throw std::invalid_argument("out_ev_trunc_cnt length must be >= 1");
    }
    const auto dt = arr.dtype();
    if (dt.bits == 32U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)) {
        static_cast<std::uint32_t*>(arr.data())[0] = ev_trunc;
    } else if (
        dt.bits == 32U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int)
    ) {
        static_cast<std::int32_t*>(arr.data())[0] = static_cast<std::int32_t>(ev_trunc);
    } else if (
        dt.bits == 64U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int)
    ) {
        static_cast<std::int64_t*>(arr.data())[0] = static_cast<std::int64_t>(ev_trunc);
    } else {
        throw std::invalid_argument("out_ev_trunc_cnt must have uint32, int32, or int64 dtype");
    }
}

inline const std::int32_t* parse_opt_seat_opp_slot(
    const nb::object& obj,
    int expected_batch,
    const char* name,
    nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold =
        nb::cast<nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
            obj
        );
    if (static_cast<int>(hold.shape(0)) != expected_batch) {
        throw std::invalid_argument(std::string(name) + " shape must be (batch_per_cohort, 4)");
    }
    return hold.data();
}

inline std::uint8_t* parse_opt_out_u8_1d(
    const nb::object& obj,
    int expected_len,
    const char* name,
    nb::ndarray<std::uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    return hold.data();
}

inline std::int32_t* parse_opt_out_i32_1d(
    const nb::object& obj,
    int expected_len,
    const char* name,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    return hold.data();
}

inline std::array<std::int32_t, 3> parse_opt_default_palette(const nb::object& obj) {
    if (obj.is_none()) {
        return {0, 0, 0};
    }
    auto seq = nb::cast<nb::sequence>(obj);
    if (nb::len(seq) != 3U) {
        throw std::invalid_argument("default_palette must have length 3");
    }
    return {
        nb::cast<std::int32_t>(seq[0]),
        nb::cast<std::int32_t>(seq[1]),
        nb::cast<std::int32_t>(seq[2])
    };
}

}  // namespace hydra3::tpu_nb
