#pragma once

#include "nb_common.hpp"

namespace hydra3::tpu_nb {

inline const std::uint8_t* require_u8_mask(
    const nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>& arr,
    int expected_len,
    const char* name
) {
    if (static_cast<int>(arr.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    const auto dt = arr.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            std::string(name) + " must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    return static_cast<const std::uint8_t*>(arr.data());
}

inline int parse_optional_tri_bool(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return -1;
    }
    if (nb::isinstance<nb::bool_>(obj)) {
        return nb::cast<bool>(obj) ? 1 : 0;
    }
    throw std::invalid_argument(std::string(name) + " must be bool or None");
}

inline std::vector<int> parse_bucket_seq(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return {};
    }
    std::vector<int> out;
    try {
        for (nb::handle item : obj) {
            if (nb::isinstance<nb::bool_>(item)) {
                throw std::invalid_argument(std::string(name) + " must not contain bool values");
            }
            out.push_back(nb::cast<int>(item));
        }
    } catch (const nb::cast_error&) {
        throw std::invalid_argument(std::string(name) + " must be a sequence of ints");
    }
    return out;
}

inline std::vector<int> parse_bucket_int_or_seq(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return {};
    }
    if (nb::isinstance<nb::int_>(obj) && !nb::isinstance<nb::bool_>(obj)) {
        const int v = nb::cast<int>(obj);
        return (v > 0) ? std::vector<int>{v} : std::vector<int>{};
    }
    return parse_bucket_seq(obj, name);
}

inline std::array<std::array<std::uint8_t, 4>, 3> parse_mixed_rel_patterns(const nb::object& obj) {
    std::array<std::array<std::uint8_t, 4>, 3> pats{};
    if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
        std::size_t r = 0U;
        for (nb::handle row : obj) {
            if (r >= 3U) {
                throw std::invalid_argument("rel_patterns must have shape (3, 4)");
            }
            std::size_t c = 0U;
            for (nb::handle val : row) {
                if (c >= 4U) {
                    throw std::invalid_argument("rel_patterns must have shape (3, 4)");
                }
                const int iv = nb::cast<int>(val);
                if (iv < 0 || iv > 255) {
                    throw std::invalid_argument("rel_patterns entries must be in [0, 255]");
                }
                pats[r][c] = static_cast<std::uint8_t>(iv);
                ++c;
            }
            if (c != 4U) {
                throw std::invalid_argument("rel_patterns must have shape (3, 4)");
            }
            ++r;
        }
        if (r != 3U) {
            throw std::invalid_argument("rel_patterns must have shape (3, 4)");
        }
        return pats;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (arr.ndim() != 2U || arr.shape(0) != 3U || arr.shape(1) != 4U) {
        throw std::invalid_argument("rel_patterns ndarray must have shape (3, 4)");
    }
    const auto dt = arr.dtype();
    auto read_elem = [&](std::size_t idx) -> int {
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dt.bits == 8U) {
            return static_cast<int>(static_cast<const std::uint8_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 8U) {
            return static_cast<int>(static_cast<const std::int8_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U) {
            return static_cast<int>(static_cast<const std::int32_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U) {
            return static_cast<int>(static_cast<const std::int64_t*>(arr.data())[idx]);
        }
        throw std::invalid_argument("rel_patterns ndarray must have uint8/int8/int32/int64 dtype");
    };
    for (std::size_t r = 0U; r < 3U; ++r) {
        for (std::size_t c = 0U; c < 4U; ++c) {
            const int iv = read_elem(r * 4U + c);
            if (iv < 0 || iv > 255) {
                throw std::invalid_argument("rel_patterns entries must be in [0, 255]");
            }
            pats[r][c] = static_cast<std::uint8_t>(iv);
        }
    }
    return pats;
}

struct OptionalInt32Arg {
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hold;
    std::vector<std::int32_t> owned;
    const std::int32_t* ptr = nullptr;
    int len = 0;

    void parse(const nb::object& obj, const char* name) {
        if (obj.is_none()) {
            return;
        }
        hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
        if (hold.ndim() != 1U) {
            throw std::invalid_argument(std::string(name) + " must be a 1D contiguous CPU array");
        }
        len = static_cast<int>(hold.shape(0));
        const auto dt = hold.dtype();
        if (dt.lanes != 1U) {
            throw std::invalid_argument(std::string(name) + " must have scalar dtype");
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U) {
            ptr = static_cast<const std::int32_t*>(hold.data());
            return;
        }
        owned.resize(static_cast<std::size_t>(std::max(0, len)));
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U) {
            const auto* src = static_cast<const std::int64_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dt.bits == 32U
        ) {
            const auto* src = static_cast<const std::uint32_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else {
            throw std::invalid_argument(std::string(name) + " must have int32/int64/uint32 dtype");
        }
        ptr = owned.data();
    }
};

inline void parse_int32_1d_or_seq(const nb::object& obj, const char* name, OptionalInt32Arg& out) {
    if (obj.is_none()) {
        return;
    }
    if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
        out.owned.clear();
        try {
            for (nb::handle item : obj) {
                if (PyBool_Check(item.ptr())) {
                    throw std::invalid_argument(
                        std::string(name) + " must not contain bool values"
                    );
                }
                out.owned.push_back(nb::cast<std::int32_t>(item));
            }
        } catch (const nb::cast_error&) {
            throw std::invalid_argument(std::string(name) + " must be a sequence of ints");
        }
        out.len = static_cast<int>(out.owned.size());
        out.ptr = out.owned.empty() ? nullptr : out.owned.data();
        return;
    }
    out.parse(obj, name);
}

inline const std::uint8_t* parse_opt_u8_flat(
    const nb::object& obj,
    std::size_t expected_elems,
    const char* name,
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
            std::string(name) + " must be contiguous 1-byte bool/uint8/int8 array"
        );
    }
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < hold.ndim(); ++d) {
        tot *= static_cast<std::size_t>(hold.shape(d));
    }
    if (tot != expected_elems) {
        throw std::invalid_argument(
            std::string(name) + " element count mismatch (got " + std::to_string(tot) +
            ", expected " + std::to_string(expected_elems) + ")"
        );
    }
    return static_cast<const std::uint8_t*>(hold.data());
}

inline const float* parse_opt_f32_flat(
    const nb::object& obj,
    std::size_t expected_elems,
    const char* name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) || dt.bits != 32U) {
        throw std::invalid_argument(std::string(name) + " must be contiguous float32");
    }
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < hold.ndim(); ++d) {
        tot *= static_cast<std::size_t>(hold.shape(d));
    }
    if (tot != expected_elems) {
        throw std::invalid_argument(
            std::string(name) + " element count mismatch (got " + std::to_string(tot) +
            ", expected " + std::to_string(expected_elems) + ")"
        );
    }
    return static_cast<const float*>(hold.data());
}

inline void parse_opt_f64_34(
    const nb::object& obj,
    const char* name,
    std::array<double, kJointDfaFaces>& out
) {
    out.fill(0.0);
    if (obj.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < arr.ndim(); ++d) {
        tot *= static_cast<std::size_t>(arr.shape(d));
    }
    if (tot != static_cast<std::size_t>(kJointDfaFaces)) {
        throw std::invalid_argument(
            std::string(name) + " must have 34 elements (got " + std::to_string(tot) + ")"
        );
    }
    const auto dt = arr.dtype();
    if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 64U) {
        const auto* p = static_cast<const double*>(arr.data());
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (!std::isfinite(p[f])) {
                throw std::invalid_argument(std::string(name) + " contains non-finite value");
            }
            out[static_cast<std::size_t>(f)] = p[f];
        }
        return;
    }
    if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 32U) {
        const auto* p = static_cast<const float*>(arr.data());
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (!std::isfinite(p[f])) {
                throw std::invalid_argument(std::string(name) + " contains non-finite value");
            }
            out[static_cast<std::size_t>(f)] = static_cast<double>(p[f]);
        }
        return;
    }
    throw std::invalid_argument(
        std::string(name) + " must be contiguous float64[34] or float32[34]"
    );
}

inline void parse_opt_shortlist_masks(
    const nb::object& shortlist_tile_faces,
    int G,
    std::vector<std::uint64_t>& out_masks
) {
    out_masks.assign(static_cast<std::size_t>(G), 0ULL);
    if (shortlist_tile_faces.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(shortlist_tile_faces);
    if (arr.ndim() != 2U || static_cast<int>(arr.shape(0)) != G) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: shortlist_tile_faces must have shape (G, M)"
        );
    }
    const auto dt = arr.dtype();
    const bool is_i32 =
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U);
    const bool is_i64 =
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U);
    if (!is_i32 && !is_i64) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: shortlist_tile_faces must be contiguous int32[G, M]"
        );
    }
    const std::size_t M = arr.shape(1);
    if (M == 0U || G == 0) {
        return;
    }
    if (is_i32) {
        const auto* ptr = static_cast<const std::int32_t*>(arr.data());
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            std::uint64_t mask = 0ULL;
            for (std::size_t m = 0U; m < M; ++m) {
                const std::int32_t f = ptr[gu * M + m];
                if (f >= kJointDfaFaces) {
                    throw std::invalid_argument(
                        "sample_defensive_mis_worlds_batch: shortlist_tile_faces values must be < "
                        "34"
                    );
                }
                if (f >= 0) {
                    mask |= (1ULL << static_cast<unsigned>(f));
                }
            }
            out_masks[gu] = mask;
        }
    } else {
        const auto* ptr = static_cast<const std::int64_t*>(arr.data());
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            std::uint64_t mask = 0ULL;
            for (std::size_t m = 0U; m < M; ++m) {
                const std::int64_t f = ptr[gu * M + m];
                if (f >= static_cast<std::int64_t>(kJointDfaFaces)) {
                    throw std::invalid_argument(
                        "sample_defensive_mis_worlds_batch: shortlist_tile_faces values must be < "
                        "34"
                    );
                }
                if (f >= 0) {
                    mask |= (1ULL << static_cast<unsigned>(f));
                }
            }
            out_masks[gu] = mask;
        }
    }
}

inline const std::uint64_t* parse_opt_root_seeds_u64(
    const nb::object& obj,
    std::size_t gu,
    const char* fn_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.ndim() != 1U || hold.shape(0) != gu) {
        throw std::invalid_argument(std::string(fn_name) + ": root_seeds_u64 must have shape (G,)");
    }
    const auto dt = hold.dtype();
    const bool ok_u64 = (dt.lanes == 1U) && (dt.bits == 64U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt));
    if (!ok_u64) {
        throw std::invalid_argument(
            std::string(fn_name) + ": root_seeds_u64 must have scalar uint64 dtype"
        );
    }
    return (gu > 0U) ? static_cast<const std::uint64_t*>(hold.data()) : nullptr;
}

inline bool parse_strict_bool_kwarg(
    const nb::object& obj,
    const char* fn_name,
    const char* arg_name
) {
    if (!PyBool_Check(obj.ptr())) {
        throw nb::type_error((std::string(fn_name) + ": " + arg_name + " must be a bool").c_str());
    }
    return obj.ptr() == Py_True;
}

inline int parse_strict_int_kwarg(
    const nb::object& obj,
    const char* fn_name,
    const char* arg_name
) {
    if (PyBool_Check(obj.ptr())) {
        throw nb::type_error(
            (std::string(fn_name) + ": " + arg_name + " must be an int, not bool").c_str()
        );
    }
    try {
        return nb::cast<int>(obj);
    } catch (const nb::cast_error&) {
        throw nb::type_error((std::string(fn_name) + ": " + arg_name + " must be an int").c_str());
    }
}

}  // namespace hydra3::tpu_nb
