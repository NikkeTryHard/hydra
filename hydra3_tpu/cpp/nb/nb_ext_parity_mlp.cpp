// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "ext_eval_pool_tpu.hpp"
#include "mahcu_tpu_belief_search/mlp.hpp"
#include "nb_ext_dicts_parity.hpp"
#include "nb_parse_state.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_ext::ExtParityHelper;
using hydra3::tpu_host::GrpEvalResult;
using hydra3::tpu_host::H3Grp2Mlp;

namespace {

nb::dict grp_eval_to_dict(const GrpEvalResult& r) {
    nb::dict d;
    d["probs"] = copy_ptr_nd(&r.probs[0][0], 16U, {4U, 4U});
    d["util"] = copy_ptr_nd(r.util, 4U, {4U});
    d["ended"] = nb::bool_(r.ended);
    return d;
}

}  // namespace

void bind_ext_parity_mlp(nb::module_& m) {
    nb::class_<ExtParityHelper>(m, "ExtParityHelper")
        .def(nb::init<const std::string&>(), nb::arg("tables_dir"))
        .def(
            "sample_states",
            [](ExtParityHelper& self,
               std::uint64_t seed,
               int n_games,
               int steps_per_game,
               bool include_nchw) {
                ExtParityHelper::SampledBatch sb;
                {
                    nb::gil_scoped_release release;
                    sb = self.sample_states(seed, n_games, steps_per_game, include_nchw);
                }
                return sampled_batch_to_dict(sb, include_nchw);
            },
            nb::arg("seed") = 91000ULL,
            nb::arg("n_games") = 16,
            nb::arg("steps_per_game") = 12,
            nb::arg("include_nchw") = true
        )
        .def(
            "encode_state_bytes",
            [](ExtParityHelper& self, const nb::bytes& raw_state, bool include_nchw) {
                const char* ptr = raw_state.c_str();
                const std::size_t len = raw_state.size();
                ExtParityHelper::SampledBatch sb;
                {
                    nb::gil_scoped_release release;
                    sb = self.encode_raw_state_bytes(ptr, len, include_nchw);
                }
                return sampled_batch_to_dict(sb, include_nchw);
            },
            nb::arg("state_bytes"),
            nb::arg("include_nchw") = true
        )
        .def(
            "mortal_decode_pass1_from_bytes",
            [](const ExtParityHelper& self,
               const nb::bytes& raw_state,
               nb::ndarray<const float, nb::shape<46>, nb::c_contig, nb::device::cpu> q46,
               nb::ndarray<const std::uint8_t, nb::shape<46>, nb::c_contig, nb::device::cpu> mask46,
               bool enable_agari_guard) {
                const char* ptr = raw_state.c_str();
                const std::size_t len = raw_state.size();
                const auto* qp = q46.data();
                const auto* mp = mask46.data();
                hydra3::tpu_ext::MortalDecodeResult res;
                {
                    nb::gil_scoped_release release;
                    res = self.decode_mortal_pass1_from_bytes(ptr, len, qp, mp, enable_agari_guard);
                }
                nb::dict d;
                d["mahcu_action"] = nb::int_(res.mahcu_action);
                d["needs_pass2_kan"] = nb::bool_(res.needs_pass2_kan);
                d["needs_step2_riichi"] = nb::bool_(res.needs_step2_riichi);
                return d;
            },
            nb::arg("state_bytes"),
            nb::arg("q46"),
            nb::arg("mask46"),
            nb::arg("enable_agari_guard") = true
        );

    nb::class_<H3Grp2Mlp>(m, "H3Grp2Mlp")
        .def(nb::init<>())
        .def("load_file", &H3Grp2Mlp::load_file, nb::arg("path"))
        .def(
            "load_bytes",
            [](H3Grp2Mlp& self, const nb::bytes& data) {
                self.load_bytes(reinterpret_cast<const std::uint8_t*>(data.c_str()), data.size());
            },
            nb::arg("data")
        )
        .def(
            "save_bytes",
            [](const H3Grp2Mlp& self) {
                const auto b = self.save_bytes();
                return nb::bytes(reinterpret_cast<const char*>(b.data()), b.size());
            }
        )
        .def("save_file", &H3Grp2Mlp::save_file, nb::arg("path"))
        .def(
            "set_flat_weights",
            [](H3Grp2Mlp& self,
               nb::ndarray<const float, nb::shape<22936>, nb::c_contig, nb::device::cpu> w) {
                self.set_flat_weights(w.data(), 22936U);
            },
            nb::arg("weights")
        )
        .def(
            "set_weights",
            [](H3Grp2Mlp& self,
               nb::ndarray<const float, nb::shape<128, 25>, nb::c_contig, nb::device::cpu> w1,
               nb::ndarray<const float, nb::shape<128>, nb::c_contig, nb::device::cpu> b1,
               nb::ndarray<const float, nb::shape<128, 128>, nb::c_contig, nb::device::cpu> w2,
               nb::ndarray<const float, nb::shape<128>, nb::c_contig, nb::device::cpu> b2,
               nb::ndarray<const float, nb::shape<24, 128>, nb::c_contig, nb::device::cpu> w3,
               nb::ndarray<const float, nb::shape<24>, nb::c_contig, nb::device::cpu> b3) {
                self.set_weights(w1.data(), b1.data(), w2.data(), b2.data(), w3.data(), b3.data());
            },
            nb::arg("w1"),
            nb::arg("b1"),
            nb::arg("w2"),
            nb::arg("b2"),
            nb::arg("w3"),
            nb::arg("b3")
        )
        .def_static(
            "encode_features",
            [](nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int grand_kyoku,
               int honba,
               int kyotaku,
               bool west_round_enabled,
               int round_limit) {
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = round_limit;
                float x[25];
                H3Grp2Mlp::encode_features(
                    sc.data(),
                    iw.data(),
                    grand_kyoku,
                    honba,
                    kyotaku,
                    cr,
                    x
                );
                return copy_ptr_nd(x, 25U, {25U});
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("grand_kyoku"),
            nb::arg("honba"),
            nb::arg("kyotaku"),
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = 7
        )
        .def(
            "eval_mlp_only",
            [](const H3Grp2Mlp& self,
               nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int grand_kyoku,
               int honba,
               int kyotaku,
               const nb::object& payoff,
               bool west_round_enabled,
               int round_limit) {
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = round_limit;
                const auto* sc_ptr = sc.data();
                const auto* iw_ptr = iw.data();
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_mlp_only(sc_ptr, iw_ptr, grand_kyoku, honba, kyotaku, pf, cr);
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("grand_kyoku"),
            nb::arg("honba"),
            nb::arg("kyotaku"),
            nb::arg("payoff") = nb::none(),
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = 7
        )
        .def(
            "eval_post_kyoku",
            [](const H3Grp2Mlp& self,
               nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int dealer,
               int round_num,
               bool dealer_continues,
               int next_honba,
               int next_kyotaku,
               const nb::object& payoff,
               bool west_round_enabled,
               bool agariyame_enabled,
               bool tobi_enabled,
               int round_limit,
               int target_score) {
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.agariyame_enabled = agariyame_enabled;
                cr.tobi_enabled = tobi_enabled;
                cr.round_limit = round_limit;
                cr.target_score = target_score;
                const auto* sc_ptr = sc.data();
                const auto* iw_ptr = iw.data();
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_post_kyoku(
                        sc_ptr,
                        iw_ptr,
                        dealer,
                        round_num,
                        dealer_continues,
                        next_honba,
                        next_kyotaku,
                        pf,
                        cr
                    );
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("dealer"),
            nb::arg("round_num"),
            nb::arg("dealer_continues"),
            nb::arg("next_honba"),
            nb::arg("next_kyotaku"),
            nb::arg("payoff") = nb::none(),
            nb::arg("west_round_enabled") = true,
            nb::arg("agariyame_enabled") = true,
            nb::arg("tobi_enabled") = true,
            nb::arg("round_limit") = 7,
            nb::arg("target_score") = 30000
        )
        .def(
            "eval_state_bytes",
            [](const H3Grp2Mlp& self,
               const nb::bytes& raw_state,
               const nb::object& payoff,
               bool tobi_enabled,
               bool west_round_enabled,
               const nb::object& round_limit) {
                const mahcu::State st = state_from_bytes(raw_state, "H3Grp2Mlp::eval_state_bytes");
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.tobi_enabled = tobi_enabled;
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = static_cast<int>(st.round.round_limit);
                if (!round_limit.is_none()) {
                    const int rl = nb::cast<int>(round_limit);
                    if (rl >= 0) {
                        cr.round_limit = rl;
                    }
                }
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_state(st, pf, cr);
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("state_bytes"),
            nb::arg("payoff") = nb::none(),
            nb::arg("tobi_enabled") = true,
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = nb::none()
        )
        .def_prop_ro("is_loaded", &H3Grp2Mlp::is_loaded);
}
