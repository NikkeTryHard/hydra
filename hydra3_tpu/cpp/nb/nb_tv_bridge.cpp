// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "nb_tv_bridge.hpp"

using namespace hydra3::tpu_nb;

namespace hydra3::tpu_nb {

int py_tv_bridge_tp_traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self)) {
        return 0;
    }
    auto* obj = nb::inst_ptr<PyTvHostRingBridge>(self);
    if (obj == nullptr) {
        return 0;
    }
    for (const auto& ref : obj->pool_refs) {
        Py_VISIT(ref.ptr());
    }
    for (const auto& ref : obj->ring_refs) {
        Py_VISIT(ref.ptr());
    }
    return 0;
}

int py_tv_bridge_tp_clear(PyObject* self) {
    if (!nb::inst_ready(self)) {
        return 0;
    }
    auto* obj = nb::inst_ptr<PyTvHostRingBridge>(self);
    if (obj != nullptr) {
        obj->unbind();
    }
    return 0;
}

}  // namespace hydra3::tpu_nb

void bind_tv_bridge(nb::module_& m) {
    static PyType_Slot tv_bridge_slots[] = {
        {Py_tp_traverse, reinterpret_cast<void*>(py_tv_bridge_tp_traverse)},
        {Py_tp_clear, reinterpret_cast<void*>(py_tv_bridge_tp_clear)},
        {0, nullptr},
    };
    nb::class_<PyTvHostRingBridge>(m, "TvHostRingBridge", nb::type_slots(tv_bridge_slots))
        .def(nb::init<const nb::object&>(), nb::arg("u4") = nb::none())
        .def("unbind", &PyTvHostRingBridge::unbind)
        .def("set_default_u4", &PyTvHostRingBridge::set_default_u4, nb::arg("u4"))
        .def(
            "bind_pending_pool",
            &PyTvHostRingBridge::bind_pending_pool,
            nb::arg("pool_tok_pub").none(),
            nb::arg("pool_priv_extra"),
            nb::arg("pool_events"),
            nb::arg("pool_event_lens"),
            nb::arg("pool_ch_desc"),
            nb::arg("pool_seat"),
            nb::arg("pool_weight") = nb::none(),
            nb::arg("pool_u4") = nb::none(),
            nb::arg("pool_tok_ext") = nb::none(),
            nb::arg("pool_ch_cand_feat") = nb::none(),
            nb::arg("pool_tok_tile") = nb::none(),
            nb::arg("pool_tok_meta") = nb::none()
        )
        .def(
            "bind_verified_rings",
            &PyTvHostRingBridge::bind_verified_rings,
            nb::arg("v_tok_pub").none(),
            nb::arg("v_priv_extra"),
            nb::arg("v_events"),
            nb::arg("v_event_lens"),
            nb::arg("v_ch_desc"),
            nb::arg("u_tok_pub").none(),
            nb::arg("u_priv_extra"),
            nb::arg("u_events"),
            nb::arg("u_event_lens"),
            nb::arg("u_ch_desc"),
            nb::arg("v_ret") = nb::none(),
            nb::arg("v_rk4") = nb::none(),
            nb::arg("v_seat") = nb::none(),
            nb::arg("v_rank4") = nb::none(),
            nb::arg("v_weight") = nb::none(),
            nb::arg("v_u4") = nb::none(),
            nb::arg("v_tok_ext") = nb::none(),
            nb::arg("v_ch_cand_feat") = nb::none(),
            nb::arg("u_ret") = nb::none(),
            nb::arg("u_rk4") = nb::none(),
            nb::arg("u_seat") = nb::none(),
            nb::arg("u_rank4") = nb::none(),
            nb::arg("u_weight") = nb::none(),
            nb::arg("u_u4") = nb::none(),
            nb::arg("u_tok_ext") = nb::none(),
            nb::arg("u_ch_cand_feat") = nb::none(),
            nb::arg("default_u4") = nb::none(),
            nb::arg("v_tok_tile") = nb::none(),
            nb::arg("v_tok_meta") = nb::none(),
            nb::arg("u_tok_tile") = nb::none(),
            nb::arg("u_tok_meta") = nb::none()
        );
}
