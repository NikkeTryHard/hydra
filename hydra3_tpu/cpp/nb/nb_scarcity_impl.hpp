#pragma once

#include "nb_common.hpp"
#include "nb_dfa_common.hpp"
#include "nb_scarcity_worker.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::dict scarcity_sample_3seat_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> supply_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> rc_o_i32,
    nb::ndarray<const double, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> tenpai_req_u8,
    const nb::object& genbutsu_u64,
    int n_worlds,
    std::uint64_t seed,
    const std::string& mode,
    int burn_in,
    int n_chains,
    int num_threads,
    double delta,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int G = static_cast<int>(supply_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: rc_o_i32 first dimension must equal G"
        );
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(tenpai_req_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: tenpai_req_u8 first dimension must equal G"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "scarcity_sample_3seat_batch: genbutsu_u64 first dimension must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    if (n_worlds < 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: n_worlds must be >= 0");
    }
    if (burn_in < 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: burn_in must be >= 0");
    }
    if (n_chains <= 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: n_chains must be > 0");
    }
    if (!std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: delta must be in (0, 1]");
    }

    const ScarcitySampleMode sample_mode = parse_scarcity_mode(mode);
    const int eff_threads =
        resolve_joint_num_threads(num_threads, G, "scarcity_sample_3seat_batch");

    const auto gu = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(n_worlds);
    const std::size_t gk = gu * ku;

    auto hands_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 3U * 34U));
    auto wall_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 34U));
    auto log_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto acc_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));

    ScarcityBatchWorker worker{};
    worker.supply_ptr = supply_u8.data();
    worker.rc_o_ptr = rc_o_i32.data();
    worker.theta_ptr = theta_f64.data();
    worker.tenpai_ptr = tenpai_req_u8.data();
    worker.genbutsu_ptr = gb_ptr;
    worker.out_hands = hands_buf.get();
    worker.out_wall = wall_buf.get();
    worker.out_log_weight = log_w_buf.get();
    worker.out_valid = valid_buf.get();
    worker.out_accept_rate = acc_buf.get();
    worker.n_worlds = n_worlds;
    worker.seed = seed;
    worker.mode = sample_mode;
    worker.burn_in = burn_in;
    worker.n_chains = n_chains;
    worker.delta = delta;
    worker.allow_chiitoi = allow_chiitoi;
    worker.allow_kokushi = allow_kokushi;

    double elapsed_ms = 0.0;
    if (G > 0 && n_worlds > 0) {
        nb::gil_scoped_release release;
        warm_scarcity_dfa_globals(
            G,
            worker.rc_o_ptr,
            worker.tenpai_ptr,
            worker.genbutsu_ptr,
            allow_chiitoi,
            allow_kokushi,
            sample_mode == ScarcitySampleMode::kImhGibbs
        );
        if (eff_threads <= 1) {
            const auto t0 = std::chrono::steady_clock::now();
            worker(0, G);
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
            JointDfaPoolLease lease(eff_threads);
            const auto t0 = std::chrono::steady_clock::now();
            lease.pool->parallel_for_dynamic(G, 1, worker);
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    nb::dict out;
    out["hands_u8"] = wrap_owned_nd(hands_buf, {gu, ku, 3U, 34U});
    out["wall_u8"] = wrap_owned_nd(wall_buf, {gu, ku, 34U});
    out["log_weight_f64"] = wrap_owned_nd(log_w_buf, {gu, ku});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["accept_rate_f64"] = wrap_owned_nd(acc_buf, {gu});
    out["elapsed_ms"] = nb::float_(elapsed_ms);
    return out;
}

inline nb::dict eval_3seat_pseudolikelihood_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> hands_u8,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> wall_u8,
    nb::ndarray<const double, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> tenpai_req_u8,
    const nb::object& genbutsu_u64,
    int num_threads,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int G = static_cast<int>(hands_u8.shape(0));
    if (static_cast<int>(wall_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: wall_u8 first dimension must equal G"
        );
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(tenpai_req_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: tenpai_req_u8 first dimension must equal G"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "eval_3seat_pseudolikelihood_batch: genbutsu_u64 first dimension must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const int eff_threads =
        resolve_joint_num_threads(num_threads, G, "eval_3seat_pseudolikelihood_batch");

    const auto gu = static_cast<std::size_t>(G);
    auto nll_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto seat_nll_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U));
    auto grad_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U * 34U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    PseudolikelihoodBatchWorker worker{};
    worker.hands_ptr = hands_u8.data();
    worker.wall_ptr = wall_u8.data();
    worker.theta_ptr = theta_f64.data();
    worker.tenpai_ptr = tenpai_req_u8.data();
    worker.genbutsu_ptr = gb_ptr;
    worker.out_nll_pl = nll_buf.get();
    worker.out_seat_nll = seat_nll_buf.get();
    worker.out_grad_theta = grad_buf.get();
    worker.out_valid = valid_buf.get();
    worker.allow_chiitoi = allow_chiitoi;
    worker.allow_kokushi = allow_kokushi;

    if (G > 0) {
        nb::gil_scoped_release release;
        warm_pl_dfa_globals(
            G,
            worker.tenpai_ptr,
            worker.genbutsu_ptr,
            allow_chiitoi,
            allow_kokushi
        );
        if (eff_threads <= 1) {
            worker(0, G);
        } else {
            JointDfaPoolLease lease(eff_threads);
            const int chunk = std::max(1, std::min(16, G / (eff_threads * 4)));
            lease.pool->parallel_for_dynamic(G, chunk, worker);
        }
    }

    nb::dict out;
    out["nll_pl_f64"] = wrap_owned_nd(nll_buf, {gu});
    out["seat_nll_f64"] = wrap_owned_nd(seat_nll_buf, {gu, 3U});
    out["grad_theta_f64"] = wrap_owned_nd(grad_buf, {gu, 3U, 34U});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu});
    return out;
}

inline nb::ndarray<nb::numpy, std::uint8_t> fast_exact_non_furiten_tenpai_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> hands_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> rc_o_i32,
    const nb::object& genbutsu_u64,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int N = static_cast<int>(hands_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != N) {
        throw std::invalid_argument(
            "fast_exact_non_furiten_tenpai_batch: rc_o_i32 length must equal N"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != N) {
            throw std::invalid_argument(
                "fast_exact_non_furiten_tenpai_batch: genbutsu_u64 length must equal N"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const auto nu = static_cast<std::size_t>(N);
    auto accept_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, nu));

    const std::uint8_t* h_ptr = hands_u8.data();
    const std::int32_t* r_ptr = rc_o_i32.data();
    std::uint8_t* a_ptr = accept_buf.get();

    if (N > 0) {
        nb::gil_scoped_release release;
        const auto& witness = hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        for (int i = 0; i < N; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const std::uint64_t gm = (gb_ptr != nullptr) ? (gb_ptr[iu] & kJointDfaMask34) : 0ULL;
            const bool ok = witness.accepts(
                h_ptr + iu * static_cast<std::size_t>(kJointDfaFaces),
                r_ptr[iu],
                gm,
                allow_chiitoi,
                allow_kokushi
            );
            a_ptr[iu] = ok ? 1U : 0U;
        }
    }

    return wrap_owned_nd(accept_buf, {nu});
}

}  // namespace hydra3::tpu_nb
