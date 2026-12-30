// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_belief_search.hpp"
#include "nb_belief_helpers.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::BeliefSearchPool;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::Stage2WaveInput;
using hydra3::tpu_host::Stage2WaveRaggedInput;

void bind_belief_search_a(nb::module_& m) {
    m.def(
        "flat_boot_slices",
        &flat_boot_slices_py,
        nb::arg("bsz"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 Stage-2 boot "
        "H2D."
    );
    nb::class_<BeliefSearchPool>(m, "BeliefSearchPool")
        .def(
            "__init__",
            [](BeliefSearchPool* self,
               const std::string& tables_dir,
               int batch_size,
               int num_threads,
               int wire_version,
               int num_slots,
               bool packed_tok_pub) {
                new (self) BeliefSearchPool(
                    tables_dir,
                    batch_size,
                    num_threads,
                    mahcu::RuleConfig::tenhou_houou(),
                    wire_version,
                    num_slots,
                    packed_tok_pub
                );
            },
            nb::arg("tables_dir"),
            nb::arg("batch_size") = 512,
            nb::arg("num_threads") = 0,
            nb::arg("wire_version") = mahcu::kWireVersionV72,
            nb::arg("num_slots") = 2,
            nb::arg("packed_tok_pub") = false
        )
        .def("load_vgrp", &BeliefSearchPool::load_vgrp, nb::arg("path"))
        .def("set_vgrp", &BeliefSearchPool::set_vgrp, nb::arg("vgrp"))
        .def(
            "load_stage2_wave",
            [](BeliefSearchPool& self,
               int slot,
               const nb::list& state_bytes_list,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>
                   cand_actions,
               const nb::object& world_valid,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced) {
                const int G = static_cast<int>(state_bytes_list.size());
                const int K = static_cast<int>(worlds.shape(1));
                const int m = static_cast<int>(cand_actions.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G ||
                    static_cast<int>(cand_actions.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave: G mismatch across state_bytes, worlds, cand_actions"
                    );
                }
                std::vector<mahcu::State> roots(static_cast<std::size_t>(G));
                for (int g = 0; g < G; ++g) {
                    roots[static_cast<std::size_t>(g)] = state_from_bytes(
                        nb::cast<nb::bytes>(state_bytes_list[static_cast<std::size_t>(g)]),
                        "BeliefSearchPool::load_stage2_wave"
                    );
                }
                nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = nullptr;
                if (!world_valid.is_none()) {
                    wv_hold =
                        nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                            world_valid
                        );
                    if (static_cast<int>(wv_hold.size()) != G * K) {
                        throw std::invalid_argument("world_valid must have G*K elements");
                    }
                    wv_ptr = wv_hold.data();
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.m = m;
                in.K = K;
                in.worlds_g_k_4x37 = worlds.data();
                in.cand_actions_g_m = cand_actions.data();
                in.world_valid_g_k = wv_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self.load_stage2_wave(slot, in, active_bucket, auto_step_forced);
            },
            nb::arg("slot"),
            nb::arg("state_bytes_list"),
            nb::arg("worlds"),
            nb::arg("cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false
        )
        .def(
            "load_stage2_wave_ragged",
            [](BeliefSearchPool& self,
               int slot,
               const nb::object& state_bytes_list,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               const nb::object& pair_root_idx,
               const nb::object& pair_cand_actions,
               const nb::object& world_valid,
               const nb::object& pair_max_ply,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced,
               int min_bucket) {
                const std::vector<mahcu::State> roots = parse_state_bytes_list(
                    state_bytes_list,
                    "BeliefSearchPool::load_stage2_wave_ragged"
                );
                const int G = static_cast<int>(roots.size());
                const int K = static_cast<int>(worlds.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: G mismatch between state_bytes_list and worlds"
                    );
                }
                if (pair_root_idx.is_none() || pair_cand_actions.is_none()) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: pair_root_idx and pair_cand_actions must not be "
                        "None"
                    );
                }
                OptionalInt32Arg root_idx_arg, cand_act_arg, max_ply_arg;
                root_idx_arg.parse(pair_root_idx, "pair_root_idx");
                cand_act_arg.parse(pair_cand_actions, "pair_cand_actions");
                const int n_pairs = root_idx_arg.len;
                if (cand_act_arg.len != n_pairs) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: length mismatch between pair_root_idx and "
                        "pair_cand_actions"
                    );
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = parse_opt_u8_flat(
                    world_valid,
                    static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                    "world_valid",
                    wv_hold
                );
                const std::int32_t* mp_ptr = nullptr;
                if (!pair_max_ply.is_none()) {
                    max_ply_arg.parse(pair_max_ply, "pair_max_ply");
                    if (max_ply_arg.len != n_pairs) {
                        throw std::invalid_argument(
                            "load_stage2_wave_ragged: pair_max_ply length must equal n_pairs"
                        );
                    }
                    mp_ptr = max_ply_arg.ptr;
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveRaggedInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.K = K;
                in.n_pairs = n_pairs;
                in.worlds_g_k_4x37 = worlds.data();
                in.pair_root_idx = root_idx_arg.ptr;
                in.pair_cand_actions = cand_act_arg.ptr;
                in.world_valid_g_k = wv_ptr;
                in.pair_max_ply = mp_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self
                    .load_stage2_wave_ragged(slot, in, active_bucket, auto_step_forced, min_bucket);
            },
            nb::arg("slot"),
            nb::arg("state_bytes_list"),
            nb::arg("worlds"),
            nb::arg("pair_root_idx"),
            nb::arg("pair_cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("pair_max_ply") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false,
            nb::arg("min_bucket") = 0
        )
        .def(
            "load_stage2_wave_from_pool",
            [](BeliefSearchPool& self,
               int slot,
               const MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   game_ids,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>
                   cand_actions,
               const nb::object& world_valid,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced) {
                const int G = static_cast<int>(game_ids.shape(0));
                const int K = static_cast<int>(worlds.shape(1));
                const int m = static_cast<int>(cand_actions.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G ||
                    static_cast<int>(cand_actions.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave_from_pool: G mismatch across game_ids, worlds, "
                        "cand_actions"
                    );
                }
                std::vector<mahcu::State> roots(static_cast<std::size_t>(G));
                for (int g = 0; g < G; ++g) {
                    roots[static_cast<std::size_t>(g)] = pool.state(cohort, game_ids.data()[g]);
                }
                nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = nullptr;
                if (!world_valid.is_none()) {
                    wv_hold =
                        nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                            world_valid
                        );
                    if (static_cast<int>(wv_hold.size()) != G * K) {
                        throw std::invalid_argument("world_valid must have G*K elements");
                    }
                    wv_ptr = wv_hold.data();
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.m = m;
                in.K = K;
                in.worlds_g_k_4x37 = worlds.data();
                in.cand_actions_g_m = cand_actions.data();
                in.world_valid_g_k = wv_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self.load_stage2_wave(slot, in, active_bucket, auto_step_forced);
            },
            nb::arg("slot"),
            nb::arg("pool"),
            nb::arg("cohort"),
            nb::arg("game_ids"),
            nb::arg("worlds"),
            nb::arg("cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false
        )
        .def(
            "step_wave",
            [](BeliefSearchPool& self,
               int slot,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> acts,
               bool actions_are_cand_idx,
               const nb::object& payoff,
               bool skip_hero_turn,
               bool auto_step_forced) {
                if (static_cast<int>(acts.shape(0)) < self.slot_bank(slot).n_lanes) {
                    throw std::invalid_argument("step_wave: actions length < n_lanes");
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                nb::gil_scoped_release release;
                return self.step_wave(
                    slot,
                    acts.data(),
                    actions_are_cand_idx,
                    pf,
                    skip_hero_turn,
                    auto_step_forced
                );
            },
            nb::arg("slot"),
            nb::arg("actions"),
            nb::arg("actions_are_cand_idx") = true,
            nb::arg("payoff") = nb::none(),
            nb::arg("skip_hero_turn") = false,
            nb::arg("auto_step_forced") = false
        );
}
