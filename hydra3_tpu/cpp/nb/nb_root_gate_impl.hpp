#pragma once

#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_root_gate_helpers.hpp"
#include "nb_views.hpp"
#include "v8_root_gate_batch.hpp"

namespace hydra3::tpu_nb {

inline nb::dict gate_and_build_shortlists_batch_py(
    RootGateLogitsNd logits,
    RootGateDescNd desc_bk,
    RootGateLegalCntNd legal_counts,
    RootGateTokPubNd tok_pub_128,
    const nb::object& b2_danger,
    float margin_thr,
    float threat_margin_thr,
    float hard_gate_b2_danger_thr,
    float min_prior,
    double prior_kl_floor,
    const nb::object& shortlist_m_obj,
    const nb::object& agari_certified_obj,
    const nb::object& collapse_red5_dominated_obj,
    const nb::object& hard_gate_threat_only_obj,
    const nb::object& hard_gate_exclude_calm_hero_rc_obj,
    const nb::object& inject_safe_shortlist_obj,
    const nb::object& stratify_defensive_obj,
    const nb::object& oorasu_4th_kl_guard_obj,
    const nb::object& num_threads_obj
) {
    static constexpr const char* kFn = "gate_and_build_shortlists_batch";
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t bu = logits.shape(0);
    if (bu > kMaxInt) {
        throw std::invalid_argument(std::string(kFn) + ": batch dimension B exceeds int32");
    }
    if (desc_bk.shape(0) != bu) {
        throw std::invalid_argument(std::string(kFn) + ": desc_bk must have shape (B, 32, 16)");
    }
    if (legal_counts.shape(0) != bu) {
        throw std::invalid_argument(std::string(kFn) + ": legal_counts must have shape (B,)");
    }
    if (tok_pub_128.shape(0) != bu) {
        throw std::invalid_argument(
            std::string(kFn) + ": tok_pub_128 must have shape (B, 39, 128)"
        );
    }

    RootGateB2DangerNd b2_hold;
    const float* b2_ptr = nullptr;
    if (!b2_danger.is_none()) {
        try {
            b2_hold = nb::cast<RootGateB2DangerNd>(b2_danger, /*convert=*/false);
        } catch (const nb::cast_error&) {
            throw nb::type_error(
                "gate_and_build_shortlists_batch: b2_danger must be a C-contiguous float32 "
                "ndarray of shape (B, 3, 34) or None"
            );
        }
        if (b2_hold.shape(0) != bu) {
            throw std::invalid_argument(
                std::string(kFn) + ": b2_danger must have shape (B, 3, 34)"
            );
        }
        b2_ptr = (bu > 0U) ? b2_hold.data() : nullptr;
    }

    if (!std::isfinite(margin_thr)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_thr must be finite");
    }
    if (!std::isfinite(threat_margin_thr)) {
        throw std::invalid_argument(std::string(kFn) + ": threat_margin_thr must be finite");
    }
    if (!std::isfinite(hard_gate_b2_danger_thr) || hard_gate_b2_danger_thr < 0.0F) {
        throw std::invalid_argument(
            std::string(kFn) + ": hard_gate_b2_danger_thr must be finite and >= 0"
        );
    }
    if (!std::isfinite(min_prior) || min_prior < 0.0F) {
        throw std::invalid_argument(std::string(kFn) + ": min_prior must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": prior_kl_floor must be finite and <= 0.0"
        );
    }

    const int shortlist_m = parse_strict_int_kwarg(shortlist_m_obj, kFn, "shortlist_m");
    if (shortlist_m < 1 || shortlist_m > hydra3::tpu::v8::kRootGateMaxActions) {
        throw std::invalid_argument(std::string(kFn) + ": shortlist_m must be in [1, 32]");
    }
    const int num_threads = parse_strict_int_kwarg(num_threads_obj, kFn, "num_threads");
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    hydra3::tpu::v8::RootGateConfig cfg{};
    cfg.margin_thr = margin_thr;
    cfg.threat_margin_thr = threat_margin_thr;
    cfg.hard_gate_b2_danger_thr = hard_gate_b2_danger_thr;
    cfg.min_prior = min_prior;
    cfg.prior_kl_floor = prior_kl_floor;
    cfg.shortlist_m = shortlist_m;
    cfg.agari_certified = parse_strict_bool_kwarg(agari_certified_obj, kFn, "agari_certified");
    cfg.collapse_red5_dominated =
        parse_strict_bool_kwarg(collapse_red5_dominated_obj, kFn, "collapse_red5_dominated");
    cfg.hard_gate_threat_only =
        parse_strict_bool_kwarg(hard_gate_threat_only_obj, kFn, "hard_gate_threat_only");
    cfg.hard_gate_exclude_calm_hero_rc = parse_strict_bool_kwarg(
        hard_gate_exclude_calm_hero_rc_obj,
        kFn,
        "hard_gate_exclude_calm_hero_rc"
    );
    cfg.inject_safe_shortlist =
        parse_strict_bool_kwarg(inject_safe_shortlist_obj, kFn, "inject_safe_shortlist");
    cfg.stratify_defensive =
        parse_strict_bool_kwarg(stratify_defensive_obj, kFn, "stratify_defensive");
    cfg.oorasu_4th_kl_guard =
        parse_strict_bool_kwarg(oorasu_4th_kl_guard_obj, kFn, "oorasu_4th_kl_guard");

    const auto mu = static_cast<std::size_t>(shortlist_m);
    auto chosen_buf = (bu > 0U) ? std::make_unique_for_overwrite<std::int32_t[]>(bu)
                                : std::make_unique<std::int32_t[]>(1U);
    std::unique_ptr<std::int32_t[]> hard_slots_buf;
    std::unique_ptr<std::int32_t[]> cands_buf;
    std::unique_ptr<std::int32_t[]> cand_cnt_buf;
    std::unique_ptr<double[]> log_pis_buf;
    std::unique_ptr<std::uint8_t[]> genb_buf;
    std::unique_ptr<float[]> cand_mask_buf;
    std::unique_ptr<std::int32_t[]> sl_faces_buf;
    std::unique_ptr<std::uint8_t[]> sl_has_nd_buf;
    std::unique_ptr<std::uint8_t[]> is_s4w_buf;
    std::unique_ptr<std::int32_t[]> hero_seats_buf;

    hydra3::tpu::v8::RootGateOutputs out{};
    if (bu > 0U) {
        hard_slots_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);
        cands_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu * mu);
        cand_cnt_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);
        log_pis_buf = std::make_unique_for_overwrite<double[]>(bu * mu);
        genb_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu * 3U * 34U);
        cand_mask_buf = std::make_unique_for_overwrite<float[]>(bu * 34U);
        sl_faces_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu * mu);
        sl_has_nd_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu);
        is_s4w_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu);
        hero_seats_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);

        hydra3::tpu::v8::RootGateInputs in{};
        in.logits = logits.data();
        in.desc_bk = desc_bk.data();
        in.legal_counts = legal_counts.data();
        in.tok_pub_128 = tok_pub_128.data();
        in.b2_danger = b2_ptr;
        in.B = static_cast<int>(bu);

        out.chosen = chosen_buf.get();
        out.hard_slots = hard_slots_buf.get();
        out.cands = cands_buf.get();
        out.cand_cnt = cand_cnt_buf.get();
        out.log_pis = log_pis_buf.get();
        out.genbutsu_hard = genb_buf.get();
        out.cand_tile_mask = cand_mask_buf.get();
        out.sl_faces = sl_faces_buf.get();
        out.sl_has_non_discard = sl_has_nd_buf.get();
        out.is_s4w_hard = is_s4w_buf.get();
        out.hero_seats = hero_seats_buf.get();

        nb::gil_scoped_release release;
        hydra3::tpu::v8::gate_and_build_shortlists_batch(in, cfg, out, num_threads);
    }

    const auto nh = static_cast<std::size_t>(out.n_hard);
    nb::dict res;
    res["chosen"] = wrap_owned_nd(chosen_buf, {bu});
    res["hard_slots"] = compact_owned_nd(hard_slots_buf, bu, nh, 1U, {nh});
    res["cands"] = compact_owned_nd(cands_buf, bu, nh, mu, {nh, mu});
    res["cand_cnt"] = compact_owned_nd(cand_cnt_buf, bu, nh, 1U, {nh});
    res["log_pis"] = compact_owned_nd(log_pis_buf, bu, nh, mu, {nh, mu});
    res["genbutsu_hard"] = compact_owned_nd(genb_buf, bu, nh, 3U * 34U, {nh, 3U, 34U});
    res["cand_tile_mask"] = compact_owned_nd(cand_mask_buf, bu, nh, 34U, {nh, 34U});
    res["sl_faces"] = compact_owned_nd(sl_faces_buf, bu, nh, mu, {nh, mu});
    res["sl_has_non_discard"] = compact_owned_nd(sl_has_nd_buf, bu, nh, 1U, {nh});
    res["is_s4w_hard"] = compact_owned_nd(is_s4w_buf, bu, nh, 1U, {nh});
    res["hero_seats"] = compact_owned_nd(hero_seats_buf, bu, nh, 1U, {nh});
    res["n_hard"] = nb::int_(out.n_hard);
    res["n_forced"] = nb::int_(out.n_forced);
    res["n_injected"] = nb::int_(out.n_injected);
    return res;
}

}  // namespace hydra3::tpu_nb
