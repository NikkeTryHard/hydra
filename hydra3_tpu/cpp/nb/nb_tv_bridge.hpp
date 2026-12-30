#pragma once

// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_pool.hpp"
#include "nb_parse_common.hpp"

namespace hydra3::tpu_nb {

struct TvParsedTokStorage {
    std::uint16_t* tok_pub = nullptr;
    std::uint32_t* tok_tile_u32 = nullptr;
    std::uint16_t* tok_meta_u16 = nullptr;
    bool packed_tok_pub = false;
};

inline TvParsedTokStorage parse_tok_storage(
    const char* fn_name,
    const char* tag,
    int cap,
    const nb::object& tok_pub_obj,
    const nb::object& tok_tile_obj,
    const nb::object& tok_meta_obj,
    std::vector<nb::object>& refs
) {
    const bool has_pub = !tok_pub_obj.is_none();
    const bool has_tile = !tok_tile_obj.is_none();
    const bool has_meta = !tok_meta_obj.is_none();
    if (has_pub) {
        if (has_tile || has_meta) {
            throw std::invalid_argument(
                std::string(fn_name) + ": " + tag +
                " cannot provide both tok_pub and packed tok_tile/tok_meta"
            );
        }
        auto tok_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>>(
            tok_pub_obj
        );
        if (static_cast<int>(tok_arr.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string(fn_name) + ": " + tag + "_tok_pub capacity mismatch"
            );
        }
        refs.push_back(tok_pub_obj);
        TvParsedTokStorage out{};
        out.tok_pub = tok_arr.data();
        out.packed_tok_pub = false;
        return out;
    }
    if (!has_tile || !has_meta) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + tag +
            " requires either tok_pub or both tok_tile and tok_meta"
        );
    }
    auto tile_arr =
        nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu>>(
            tok_tile_obj
        );
    auto meta_arr =
        nb::cast<nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu>>(
            tok_meta_obj
        );
    if (static_cast<int>(tile_arr.shape(0)) != cap || static_cast<int>(meta_arr.shape(0)) != cap) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + tag + " packed tok_tile/tok_meta capacity mismatch"
        );
    }
    refs.push_back(tok_tile_obj);
    refs.push_back(tok_meta_obj);
    TvParsedTokStorage out{};
    out.tok_tile_u32 = tile_arr.data();
    out.tok_meta_u16 = meta_arr.data();
    out.packed_tok_pub = true;
    return out;
}

inline hydra3::tpu_host::TvVerifiedRingPointers parse_verified_ring(
    const char* tag,
    const nb::object& tok_pub_obj,
    const nb::object& priv_extra_obj,
    const nb::object& events_obj,
    const nb::object& event_lens_obj,
    const nb::object& ch_desc_obj,
    const nb::object& ret_obj,
    const nb::object& rk4_obj,
    const nb::object& seat_obj,
    const nb::object& rank4_obj,
    const nb::object& weight_obj,
    const nb::object& u4_obj,
    const nb::object& tok_ext_obj,
    const nb::object& ch_cand_feat_obj,
    const nb::object& tok_tile_obj,
    const nb::object& tok_meta_obj,
    std::vector<nb::object>& refs
) {
    auto priv_arr =
        nb::cast<nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            priv_extra_obj
        );
    auto ev_arr =
        nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
            events_obj
        );
    auto el_arr = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
        event_lens_obj
    );
    auto desc_arr =
        nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
            ch_desc_obj
        );
    const int cap = static_cast<int>(priv_arr.shape(0));
    const int max_ev = static_cast<int>(ev_arr.shape(1));
    if (static_cast<int>(ev_arr.shape(0)) != cap || static_cast<int>(el_arr.shape(0)) != cap ||
        static_cast<int>(desc_arr.shape(0)) != cap) {
        throw std::invalid_argument(
            std::string("bind_verified_rings: ") + tag + " core ring capacity mismatch"
        );
    }

    const TvParsedTokStorage tok = parse_tok_storage(
        "bind_verified_rings",
        tag,
        cap,
        tok_pub_obj,
        tok_tile_obj,
        tok_meta_obj,
        refs
    );

    hydra3::tpu_host::TvVerifiedRingPointers r{};
    r.cap = cap;
    r.max_events = max_ev;
    r.tok_pub = tok.tok_pub;
    r.tok_tile_u32 = tok.tok_tile_u32;
    r.tok_meta_u16 = tok.tok_meta_u16;
    r.packed_tok_pub = tok.packed_tok_pub;
    r.priv_extra = priv_arr.data();
    r.events = ev_arr.data();
    r.event_lens = el_arr.data();
    r.ch_desc = desc_arr.data();
    refs.push_back(priv_extra_obj);
    refs.push_back(events_obj);
    refs.push_back(event_lens_obj);
    refs.push_back(ch_desc_obj);

    if (!ret_obj.is_none()) {
        auto a =
            nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(ret_obj);
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_ret length mismatch"
            );
        }
        r.ret = a.data();
        refs.push_back(ret_obj);
    }
    if (!rk4_obj.is_none()) {
        auto a = nb::cast<nb::ndarray<float, nb::shape<-1, 4, 4>, nb::c_contig, nb::device::cpu>>(
            rk4_obj
        );
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_rk4 length mismatch"
            );
        }
        r.rk4 = a.data();
        refs.push_back(rk4_obj);
    }
    if (!seat_obj.is_none()) {
        auto a = nb::cast<nb::ndarray<std::int8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            seat_obj
        );
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_seat length mismatch"
            );
        }
        r.seat = a.data();
        refs.push_back(seat_obj);
    }
    if (!rank4_obj.is_none()) {
        auto a =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                rank4_obj
            );
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_rank4 length mismatch"
            );
        }
        r.rank4 = a.data();
        refs.push_back(rank4_obj);
    }
    if (!weight_obj.is_none()) {
        auto a =
            nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(weight_obj);
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_weight length mismatch"
            );
        }
        r.weight = a.data();
        refs.push_back(weight_obj);
    }
    if (!u4_obj.is_none()) {
        auto a =
            nb::cast<nb::ndarray<float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(u4_obj);
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_u4 length mismatch"
            );
        }
        r.u4 = a.data();
        refs.push_back(u4_obj);
    }
    if (!tok_ext_obj.is_none()) {
        auto a = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            tok_ext_obj
        );
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_tok_ext length mismatch"
            );
        }
        r.tok_ext = a.data();
        refs.push_back(tok_ext_obj);
    }
    if (!ch_cand_feat_obj.is_none()) {
        auto a =
            nb::cast<nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_cand_feat_obj
            );
        if (static_cast<int>(a.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + "_ch_cand_feat length mismatch"
            );
        }
        r.ch_cand_feat = a.data();
        refs.push_back(ch_cand_feat_obj);
    }
    return r;
}

// Python-lifetime-safe wrapper around TvHostRingBridge: keeps nb::object references to all
// currently bound NumPy arrays (zero overhead on capture/commit; updated only on bind/rebind).
// Integrates with CPython cyclic GC via Py_tp_traverse/Py_tp_clear and exposes unbind() so
// owners can release bound array references deterministically on close().
struct PyTvHostRingBridge {
    hydra3::tpu_host::TvHostRingBridge bridge;
    std::vector<nb::object> pool_refs;
    std::vector<nb::object> ring_refs;

    explicit PyTvHostRingBridge(const nb::object& default_u4_obj) {
        if (!default_u4_obj.is_none()) {
            set_default_u4(default_u4_obj);
        }
    }

    void unbind() {
        bridge.unbind();
        // Move to locals before decref so re-entrant Python destructors/GC never observe
        // partially cleared vectors.
        auto old_pool = std::move(pool_refs);
        auto old_ring = std::move(ring_refs);
        pool_refs.clear();
        ring_refs.clear();
    }

    void set_default_u4(const nb::object& u4_obj) {
        auto arr =
            nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(u4_obj);
        bridge.set_default_u4(arr.data());
    }

    void bind_pending_pool(
        const nb::object& tok_pub_obj,
        const nb::object& priv_extra_obj,
        const nb::object& events_obj,
        const nb::object& event_lens_obj,
        const nb::object& ch_desc_obj,
        const nb::object& seat_obj,
        const nb::object& weight_obj,
        const nb::object& u4_obj,
        const nb::object& tok_ext_obj,
        const nb::object& ch_cand_feat_obj,
        const nb::object& tok_tile_obj,
        const nb::object& tok_meta_obj
    ) {
        auto priv_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            priv_extra_obj
        );
        auto ev_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
                events_obj
            );
        auto el_arr =
            nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                event_lens_obj
            );
        auto desc_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_desc_obj
            );
        auto seat_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                seat_obj
            );

        const int cap = static_cast<int>(priv_arr.shape(0));
        const int max_ev = static_cast<int>(ev_arr.shape(1));
        if (static_cast<int>(ev_arr.shape(0)) != cap || static_cast<int>(el_arr.shape(0)) != cap ||
            static_cast<int>(desc_arr.shape(0)) != cap ||
            static_cast<int>(seat_arr.shape(0)) != cap) {
            throw std::invalid_argument(
                "bind_pending_pool: all pending pool arrays must share the same leading capacity"
            );
        }

        std::vector<nb::object> new_refs;
        new_refs.reserve(12U);
        const TvParsedTokStorage tok = parse_tok_storage(
            "bind_pending_pool",
            "pool",
            cap,
            tok_pub_obj,
            tok_tile_obj,
            tok_meta_obj,
            new_refs
        );

        hydra3::tpu_host::TvPendingPoolPointers ptrs{};
        ptrs.cap = cap;
        ptrs.max_events = max_ev;
        ptrs.tok_pub = tok.tok_pub;
        ptrs.tok_tile_u32 = tok.tok_tile_u32;
        ptrs.tok_meta_u16 = tok.tok_meta_u16;
        ptrs.packed_tok_pub = tok.packed_tok_pub;
        ptrs.priv_extra = priv_arr.data();
        ptrs.events = ev_arr.data();
        ptrs.event_lens = el_arr.data();
        ptrs.ch_desc = desc_arr.data();
        ptrs.seat = seat_arr.data();

        new_refs.push_back(priv_extra_obj);
        new_refs.push_back(events_obj);
        new_refs.push_back(event_lens_obj);
        new_refs.push_back(ch_desc_obj);
        new_refs.push_back(seat_obj);

        if (!weight_obj.is_none()) {
            auto w_arr = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                weight_obj
            );
            if (static_cast<int>(w_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_weight length mismatch");
            }
            ptrs.weight = w_arr.data();
            new_refs.push_back(weight_obj);
        }
        if (!u4_obj.is_none()) {
            auto u4_arr =
                nb::cast<nb::ndarray<float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                    u4_obj
                );
            if (static_cast<int>(u4_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_u4 length mismatch");
            }
            ptrs.u4 = u4_arr.data();
            new_refs.push_back(u4_obj);
        }
        if (!tok_ext_obj.is_none()) {
            auto ext_arr = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
                tok_ext_obj
            );
            if (static_cast<int>(ext_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_tok_ext length mismatch");
            }
            ptrs.tok_ext = ext_arr.data();
            new_refs.push_back(tok_ext_obj);
        }
        if (!ch_cand_feat_obj.is_none()) {
            auto cf_arr = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_cand_feat_obj
            );
            if (static_cast<int>(cf_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_ch_cand_feat length mismatch");
            }
            ptrs.ch_cand_feat = cf_arr.data();
            new_refs.push_back(ch_cand_feat_obj);
        }

        bridge.bind_pending_pool(ptrs);
        pool_refs = std::move(new_refs);
    }

    void bind_verified_rings(
        const nb::object& v_tok_pub,
        const nb::object& v_priv_extra,
        const nb::object& v_events,
        const nb::object& v_event_lens,
        const nb::object& v_ch_desc,
        const nb::object& u_tok_pub,
        const nb::object& u_priv_extra,
        const nb::object& u_events,
        const nb::object& u_event_lens,
        const nb::object& u_ch_desc,
        const nb::object& v_ret,
        const nb::object& v_rk4,
        const nb::object& v_seat,
        const nb::object& v_rank4,
        const nb::object& v_weight,
        const nb::object& v_u4,
        const nb::object& v_tok_ext,
        const nb::object& v_ch_cand_feat,
        const nb::object& u_ret,
        const nb::object& u_rk4,
        const nb::object& u_seat,
        const nb::object& u_rank4,
        const nb::object& u_weight,
        const nb::object& u_u4,
        const nb::object& u_tok_ext,
        const nb::object& u_ch_cand_feat,
        const nb::object& default_u4_obj,
        const nb::object& v_tok_tile,
        const nb::object& v_tok_meta,
        const nb::object& u_tok_tile,
        const nb::object& u_tok_meta
    ) {
        std::vector<nb::object> new_refs;
        new_refs.reserve(30U);
        const hydra3::tpu_host::TvVerifiedRingPointers v_ptrs = parse_verified_ring(
            "v",
            v_tok_pub,
            v_priv_extra,
            v_events,
            v_event_lens,
            v_ch_desc,
            v_ret,
            v_rk4,
            v_seat,
            v_rank4,
            v_weight,
            v_u4,
            v_tok_ext,
            v_ch_cand_feat,
            v_tok_tile,
            v_tok_meta,
            new_refs
        );
        const hydra3::tpu_host::TvVerifiedRingPointers u_ptrs = parse_verified_ring(
            "u",
            u_tok_pub,
            u_priv_extra,
            u_events,
            u_event_lens,
            u_ch_desc,
            u_ret,
            u_rk4,
            u_seat,
            u_rank4,
            u_weight,
            u_u4,
            u_tok_ext,
            u_ch_cand_feat,
            u_tok_tile,
            u_tok_meta,
            new_refs
        );
        const float* u4_ptr = nullptr;
        nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu> u4_hold;
        if (!default_u4_obj.is_none()) {
            u4_hold =
                nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(
                    default_u4_obj
                );
            u4_ptr = u4_hold.data();
        }
        bridge.bind_verified_rings(v_ptrs, u_ptrs, u4_ptr);
        ring_refs = std::move(new_refs);
    }

    int capture_uniform_direct(
        const hydra3::tpu_host::MahCuTpuPool& pool,
        int cohort,
        float c_tv,
        float p_calib,
        int crn_group,
        int total_lanes,
        std::uint64_t step_seed,
        const nb::object& hero_mask_obj,
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> ch_local,
        const nb::object& u4_act_obj,
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> free_slots,
        int n_free_avail,
        nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_gids,
        nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_used_slots,
        bool uniform_train,
        const nb::object& u4_seat_prof_obj,
        const nb::object& mu_u4_table_obj,
        bool pop_from_back
    ) const;

    int commit_slots_direct(
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> src_slots,
        const nb::object& dst_indices_obj,
        int n_rows,
        bool to_calib,
        nb::ndarray<nb::ro, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> rank4_per_row,
        int dst_start_ptr
    ) const;
};

}  // namespace hydra3::tpu_nb
