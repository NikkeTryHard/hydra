// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "ext_eval_pool_tpu.hpp"
#include "nb_ext_dicts_eval.hpp"
#include "nb_parse_common.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_ext::ExtEvalPool;
using hydra3::tpu_ext::ExtOppKind;

void bind_ext_eval_a(nb::module_& m) {
    m.attr("EXT_COMBAT_SLOTS") = nb::int_(static_cast<int>(hydra3::tpu_ext::kExtCombatSlots));
    m.attr("MORTAL_PACKED_BIN_CH") = nb::int_(hydra3::tpu_ext::kMortalPackedBinCh);
    m.attr("MORTAL_PACKED_BIN_WORDS") = nb::int_(hydra3::tpu_ext::kMortalPackedBinWords);
    m.attr("MORTAL_PACKED_CONT_CH") = nb::int_(hydra3::tpu_ext::kMortalPackedContCh);

    m.def(
        "eps_flat_slices",
        &eps_flat_slices_py,
        nb::arg("bsz"),
        nb::arg("max_ev"),
        nb::arg("max_tr"),
        nb::arg("max_act"),
        nb::arg("rel_attr_only") = true,
        "Compute exact 128-element-aligned (start, end) slices for dtype-pure flat 1D Epsilon H2D."
    );
    nb::class_<ExtEvalPool>(m, "ExtEvalPool")
        .def(
            nb::init<const std::string&, int, int, int, const std::string&, bool, bool, int, int>(),
            nb::arg("tables_dir"),
            nb::arg("batch_per_cohort"),
            nb::arg("num_cohorts") = 2,
            nb::arg("num_threads") = 0,
            nb::arg("opp_type") = "mortal0308",
            nb::arg("packed_mortal") = false,
            nb::arg("epsilon_rel_attr") = false,
            nb::arg("hero_wire_version") = mahcu::kWireVersionV72,
            nb::arg("opp_wire_version") = mahcu::kWireVersionV72
        )
        .def(
            "reset_ext_eval",
            [](ExtEvalPool& self,
               std::uint64_t seed,
               int total_games,
               bool bidirectional,
               bool indep_dir_seeds,
               bool use_aivat,
               const std::string& opp_type,
               const nb::object& packed_mortal,
               const nb::object& epsilon_rel_attr,
               const nb::object& hero_wire_version,
               const nb::object& opp_wire_version) {
                const int pm_mode = parse_optional_tri_bool(packed_mortal, "packed_mortal");
                const int era_mode = parse_optional_tri_bool(epsilon_rel_attr, "epsilon_rel_attr");
                const int hwv_ov =
                    hero_wire_version.is_none() ? -1 : nb::cast<int>(hero_wire_version);
                const int owv_ov =
                    opp_wire_version.is_none() ? -1 : nb::cast<int>(opp_wire_version);
                nb::gil_scoped_release release;
                self.reset_ext_eval(
                    seed,
                    total_games,
                    bidirectional,
                    indep_dir_seeds,
                    use_aivat,
                    opp_type,
                    pm_mode,
                    era_mode,
                    hwv_ov,
                    owv_ov
                );
            },
            nb::arg("seed"),
            nb::arg("total_games"),
            nb::arg("bidirectional") = true,
            nb::arg("indep_dir_seeds") = true,
            nb::arg("use_aivat") = true,
            nb::arg("opp_type") = "mortal0308",
            nb::arg("packed_mortal") = nb::none(),
            nb::arg("epsilon_rel_attr") = nb::none(),
            nb::arg("hero_wire_version") = nb::none(),
            nb::arg("opp_wire_version") = nb::none()
        )
        .def(
            "prepare_cohort_initial",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets) {
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.prepare_cohort_initial(cohort, hb, ob);
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("b_hero_buckets"),
            nb::arg("b_opp_buckets")
        )
        .def(
            "check_mortal_pass2",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& opp_act46_p1,
               const nb::object& b_p2_buckets) {
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                const std::vector<int> p2b = parse_bucket_seq(b_p2_buckets, "b_p2_buckets");
                {
                    nb::gil_scoped_release release;
                    (void)self
                        .check_mortal_pass2(cohort, p1_arg.act_ptr, p1_arg.q_ptr, p1_arg.len, p2b);
                }
                return ext_mortal_p2_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p1"),
            nb::arg("b_p2_buckets")
        )
        .def(
            "find_mortal_pass2_lanes",
            [](ExtEvalPool& self, int cohort, const nb::object& opp_act46_p1) {
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                nb::gil_scoped_release release;
                return self
                    .find_mortal_pass2_lanes(cohort, p1_arg.act_ptr, p1_arg.q_ptr, p1_arg.len);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p1")
        )
        .def(
            "encode_mortal_pass2_batch",
            [](ExtEvalPool& self, int cohort, const nb::object& b_p2_buckets) {
                const std::vector<int> p2b = parse_bucket_seq(b_p2_buckets, "b_p2_buckets");
                {
                    nb::gil_scoped_release release;
                    (void)self.encode_mortal_pass2_batch(cohort, p2b);
                }
                return ext_mortal_p2_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("b_p2_buckets")
        )
        .def(
            "step_and_prepare_mortal",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_act46_p1,
               const nb::object& opp_act46_p2,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                OptionalMortalArg p2_arg;
                p2_arg.parse(opp_act46_p2, "opp_act46_p2");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_mortal(
                        cohort,
                        h_arg.ptr,
                        h_arg.len,
                        p1_arg.act_ptr,
                        p1_arg.q_ptr,
                        p1_arg.len,
                        p2_arg.act_ptr,
                        p2_arg.q_ptr,
                        p2_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_act46_p1") = nb::none(),
            nb::arg("opp_act46_p2") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_mortal_phase1_nonp2",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_act46_p1,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                nb::gil_scoped_release release;
                self.step_mortal_phase1_nonp2(
                    cohort,
                    h_arg.ptr,
                    h_arg.len,
                    p1_arg.act_ptr,
                    p1_arg.q_ptr,
                    p1_arg.len,
                    allow_pause_neg1
                );
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_act46_p1") = nb::none(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_mortal_phase2_finish",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& opp_act46_p2,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets) {
                OptionalMortalArg p2_arg;
                p2_arg.parse(opp_act46_p2, "opp_act46_p2");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_mortal_phase2_finish(
                        cohort,
                        p2_arg.act_ptr,
                        p2_arg.q_ptr,
                        p2_arg.len,
                        hb,
                        ob
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p2") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list()
        )
        .def(
            "step_and_prepare_epsilon",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kEpsilon,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_and_prepare_v71",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kV71,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_and_prepare_v72",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kV72,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def("cand_overflow_total", &ExtEvalPool::cand_overflow_total);
}
