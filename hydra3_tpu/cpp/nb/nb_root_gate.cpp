#include "nb_common.hpp"
#include "nb_root_gate_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_root_gate(nb::module_& m) {
    m.def(
        "gate_and_build_shortlists_batch",
        &gate_and_build_shortlists_batch_py,
        nb::arg("logits").noconvert(),
        nb::arg("desc_bk").noconvert(),
        nb::arg("legal_counts").noconvert(),
        nb::arg("tok_pub_128").noconvert(),
        nb::kw_only(),
        nb::arg("b2_danger") = nb::none(),
        nb::arg("margin_thr") = 2.0F,
        nb::arg("threat_margin_thr") = -1.0F,
        nb::arg("hard_gate_b2_danger_thr") = 0.0F,
        nb::arg("min_prior") = 0.01F,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("shortlist_m") = nb::int_(4),
        nb::arg("agari_certified") = nb::bool_(true),
        nb::arg("collapse_red5_dominated") = nb::bool_(false),
        nb::arg("hard_gate_threat_only") = nb::bool_(false),
        nb::arg("hard_gate_exclude_calm_hero_rc") = nb::bool_(false),
        nb::arg("inject_safe_shortlist") = nb::bool_(false),
        nb::arg("stratify_defensive") = nb::bool_(false),
        nb::arg("oorasu_4th_kl_guard") = nb::bool_(false),
        nb::arg("num_threads") = nb::int_(0),
        "Single-pass multi-threaded C++23 fused root AgariOrder.CERTIFIED + twin/red5 collapse + "
        "threat/zero-risk gating + defensive stratification + 3-tier safe-shortlist injection + "
        "hard-root metadata extraction with GIL released."
    );
}
