// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_belief_search.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_views.hpp"
#include "nb_world_dicts.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::BeliefSearchPool;
using hydra3::tpu_host::H3Grp2Mlp;
using hydra3::tpu_host::inject_worlds_priv_extra_and_dealin;
using hydra3::tpu_host::inject_worlds_priv_extra_and_dealin_batch;
using hydra3::tpu_host::InjectWorldsBatchResult;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::repair_and_validate_riichi_worlds_batch;
using hydra3::tpu_host::RepairValidateRiichiBatchResult;
using hydra3::tpu_host::sample_conserved_worlds_b1_b2;
using hydra3::tpu_host::SampledWorldsResult;
using hydra3::tpu_host::WorldsPrivAndDealInResult;

void bind_worlds_a(nb::module_& m) {
    m.def(
        "sample_conserved_worlds_b1_b2",
        [](const MahCuTpuPool& pool,
           int cohort,
           int game_idx,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias) {
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2;
            const float* p_b1 = parse_opt_f32_flat(b1_probs, 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(b2_wait_probs, 102U, "b2_wait_probs", h_b2);
            const mahcu::State& st = pool.state(cohort, game_idx);
            SampledWorldsResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2(
                    pool.tables(),
                    st,
                    p_b1,
                    p_b2,
                    K,
                    seed,
                    defensive_temp,
                    defensive_count,
                    pool.rules(),
                    enable_non_riichi_shanten_match,
                    b2_logit_bias
                );
            }
            return sampled_worlds_to_dict(res);
        },
        nb::arg("pool"),
        nb::arg("cohort"),
        nb::arg("game_idx"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 1ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F
    );

    m.def(
        "sample_conserved_worlds_b1_b2",
        [](const BeliefSearchPool& sp,
           const nb::bytes& raw_state,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias) {
            const mahcu::State st = state_from_bytes(raw_state, "sample_conserved_worlds_b1_b2");
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2;
            const float* p_b1 = parse_opt_f32_flat(b1_probs, 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(b2_wait_probs, 102U, "b2_wait_probs", h_b2);
            SampledWorldsResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2(
                    sp.tables(),
                    st,
                    p_b1,
                    p_b2,
                    K,
                    seed,
                    defensive_temp,
                    defensive_count,
                    sp.rules(),
                    enable_non_riichi_shanten_match,
                    b2_logit_bias
                );
            }
            return sampled_worlds_to_dict(res);
        },
        nb::arg("search_pool"),
        nb::arg("state_bytes"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 1ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin",
        [](const MahCuTpuPool& pool,
           int cohort,
           int game_idx,
           nb::ndarray<const std::uint8_t, nb::shape<-1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds,
           const nb::object& world_valid,
           std::uint64_t seed,
           const H3Grp2Mlp* vgrp,
           const nb::object& payoff) {
            const int K = static_cast<int>(worlds.shape(0));
            nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
            const std::uint8_t* wv_ptr = nullptr;
            if (!world_valid.is_none()) {
                wv_hold = nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                    world_valid
                );
                if (static_cast<int>(wv_hold.size()) != K) {
                    throw std::invalid_argument("world_valid length must equal K");
                }
                wv_ptr = wv_hold.data();
            }
            float pf[4];
            parse_payoff4(payoff, pf);
            const mahcu::State& st = pool.state(cohort, game_idx);
            WorldsPrivAndDealInResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin(
                    pool.tables(),
                    st,
                    pool.rules(),
                    worlds.data(),
                    wv_ptr,
                    K,
                    seed,
                    vgrp,
                    pf
                );
            }
            return priv_and_dealin_to_dict(res);
        },
        nb::arg("pool"),
        nb::arg("cohort"),
        nb::arg("game_idx"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 1ULL,
        nb::arg("vgrp").none() = nb::none(),
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin",
        [](const BeliefSearchPool& sp,
           const nb::bytes& raw_state,
           nb::ndarray<const std::uint8_t, nb::shape<-1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds,
           const nb::object& world_valid,
           std::uint64_t seed,
           const H3Grp2Mlp* vgrp,
           const nb::object& payoff) {
            const mahcu::State st =
                state_from_bytes(raw_state, "inject_worlds_priv_extra_and_dealin");
            const int K = static_cast<int>(worlds.shape(0));
            nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
            const std::uint8_t* wv_ptr = nullptr;
            if (!world_valid.is_none()) {
                wv_hold = nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                    world_valid
                );
                if (static_cast<int>(wv_hold.size()) != K) {
                    throw std::invalid_argument("world_valid length must equal K");
                }
                wv_ptr = wv_hold.data();
            }
            float pf[4];
            parse_payoff4(payoff, pf);
            WorldsPrivAndDealInResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin(
                    sp.tables(),
                    st,
                    sp.rules(),
                    worlds.data(),
                    wv_ptr,
                    K,
                    seed,
                    vgrp,
                    pf
                );
            }
            return priv_and_dealin_to_dict(res);
        },
        nb::arg("search_pool"),
        nb::arg("state_bytes"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 1ULL,
        nb::arg("vgrp").none() = nb::none(),
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "repair_and_validate_riichi_worlds_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& genbutsu_3x34,
           std::uint64_t seed,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "repair_and_validate_riichi_worlds_batch");
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "repair_and_validate_riichi_worlds_batch: G mismatch between "
                    "state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_gb, h_b1, h_b2;
            const std::uint8_t* p_gb = parse_opt_u8_flat(
                genbutsu_3x34,
                static_cast<std::size_t>(G) * 102U,
                "genbutsu_3x34",
                h_gb
            );
            const float* p_b1 =
                parse_opt_f32_flat(b1_probs, static_cast<std::size_t>(G) * 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(
                b2_wait_probs,
                static_cast<std::size_t>(G) * 102U,
                "b2_wait_probs",
                h_b2
            );
            const std::uint8_t* w_ptr = worlds_4x37.data();
            RepairValidateRiichiBatchResult res;
            {
                nb::gil_scoped_release release;
                res = repair_and_validate_riichi_worlds_batch(
                    sp,
                    roots.data(),
                    G,
                    w_ptr,
                    K,
                    p_gb,
                    seed,
                    p_b1,
                    p_b2
                );
            }
            return repair_validate_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none()
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           const nb::object& payoff,
           bool compute_dealin,
           bool compute_ron_util,
           bool encode_priv_extra) {
            const std::vector<mahcu::State> roots = parse_state_bytes_list(
                state_bytes_list,
                "inject_worlds_priv_extra_and_dealin_batch"
            );
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "inject_worlds_priv_extra_and_dealin_batch: G mismatch between "
                    "state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(
                world_valid,
                static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                "world_valid",
                h_wv
            );
            float pf[4];
            parse_payoff4(payoff, pf);
            const std::uint8_t* w_ptr = worlds_4x37.data();
            InjectWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin_batch(
                    sp,
                    roots.data(),
                    G,
                    w_ptr,
                    p_wv,
                    K,
                    seed,
                    compute_dealin,
                    pf,
                    compute_ron_util,
                    encode_priv_extra
                );
            }
            return inject_worlds_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("payoff") = nb::none(),
        nb::arg("compute_dealin") = true,
        nb::arg("compute_ron_util") = true,
        nb::arg("encode_priv_extra") = true
    );
}
