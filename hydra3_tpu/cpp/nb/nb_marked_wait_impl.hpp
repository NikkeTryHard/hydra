#pragma once

#include "nb_common.hpp"
#include "nb_views.hpp"
#include "nb_work_pool_cache.hpp"
#include "v8_marked_wait_dora_dfa.hpp"

namespace hydra3::tpu_nb {

inline hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace& get_tls_marked_wait_ws() {
    thread_local std::unique_ptr<hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace> ws;
    if (!ws) {
        ws = std::make_unique<hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace>();
    }
    return *ws;
}

struct MarkedWait4CellBatchWorker {
    const std::uint8_t* supply_ptr = nullptr;
    const std::int32_t* rc_o_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    const std::int32_t* face_f_ptr = nullptr;
    const std::int32_t* face_g_ptr = nullptr;
    double* out_probs_4 = nullptr;
    std::uint8_t* out_valid = nullptr;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    bool include_copy_mult = true;

    void operator()(int lo, int hi) const {
        auto& ws = get_tls_marked_wait_ws();
        const auto& aut = hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        std::array<double, kJointDfaFaces> theta{};
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            double* p4 = out_probs_4 + gu * 4U;
            p4[0] = 0.0;
            p4[1] = 0.0;
            p4[2] = 0.0;
            p4[3] = 0.0;
            out_valid[gu] = 0U;

            std::memcpy(
                theta.data(),
                theta_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gu] & kJointDfaMask34) : 0ULL;

            hydra3::v8_joint_dfa::TwoActionFourCellResult res{};
            if (!ws.compute_two_action_4cell(
                    aut,
                    rc_o_ptr[gu],
                    supply_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
                    theta,
                    gm,
                    face_f_ptr[gu],
                    face_g_ptr[gu],
                    res,
                    allow_chiitoi,
                    allow_kokushi,
                    include_copy_mult
                ) ||
                !res.valid) {
                continue;
            }
            p4[0] = res.p_fn_gn;
            p4[1] = res.p_fp_gn;
            p4[2] = res.p_fn_gp;
            p4[3] = res.p_fp_gp;
            out_valid[gu] = 1U;
        }
    }
};

inline nb::dict marked_wait_4cell_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> supply_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> rc_o_i32,
    nb::ndarray<const double, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    const nb::object& genbutsu_u64,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> face_f_i32,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> face_g_i32,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool include_copy_mult,
    int num_threads
) {
    const int G = static_cast<int>(supply_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: rc_o_i32 length must equal G");
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "marked_wait_4cell_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(face_f_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: face_f_i32 length must equal G");
    }
    if (static_cast<int>(face_g_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: face_g_i32 length must equal G");
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "marked_wait_4cell_batch: genbutsu_u64 length must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const int eff_threads = resolve_joint_num_threads(num_threads, G, "marked_wait_4cell_batch");

    const auto gu = static_cast<std::size_t>(G);
    auto probs_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 4U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    if (G > 0) {
        MarkedWait4CellBatchWorker worker{};
        worker.supply_ptr = supply_u8.data();
        worker.rc_o_ptr = rc_o_i32.data();
        worker.theta_ptr = theta_f64.data();
        worker.genbutsu_ptr = gb_ptr;
        worker.face_f_ptr = face_f_i32.data();
        worker.face_g_ptr = face_g_i32.data();
        worker.out_probs_4 = probs_buf.get();
        worker.out_valid = valid_buf.get();
        worker.allow_chiitoi = allow_chiitoi;
        worker.allow_kokushi = allow_kokushi;
        worker.include_copy_mult = include_copy_mult;

        nb::gil_scoped_release release;
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        if (eff_threads <= 1) {
            worker(0, G);
        } else {
            JointDfaPoolLease lease(eff_threads);
            const int chunk = std::max(1, std::min(16, G / (eff_threads * 4)));
            lease.pool->parallel_for_dynamic(G, chunk, worker);
        }
    }

    nb::dict out;
    out["probs_4"] = wrap_owned_nd(probs_buf, {gu, 4U});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu});
    return out;
}

}  // namespace hydra3::tpu_nb
