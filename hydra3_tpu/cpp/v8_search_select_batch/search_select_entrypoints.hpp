#pragma once

namespace hydra3::tpu::v8 {

inline void select_halving_survivors_batch_f64(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    std::int32_t* surv_out,
    std::int32_t* surv_out_cnt,
    int num_threads = 0
) {
    if (in.G <= 0 || in.M_max <= 0 || surv_out == nullptr) {
        return;
    }
    if (in.K_tot <= 0 || in.log_pi == nullptr || in.q_acc == nullptr || in.weights == nullptr) {
        std::fill_n(
            surv_out,
            static_cast<std::size_t>(in.G) * static_cast<std::size_t>(in.M_max),
            std::int32_t{-1}
        );
        if (surv_out_cnt != nullptr) {
            std::fill_n(surv_out_cnt, static_cast<std::size_t>(in.G), std::int32_t{0});
        }
        return;
    }
    sel_detail::parallel_for_select(
        in.G,
        in.M_max,
        in.K_tot,
        num_threads,
        [&](int g, sel_detail::SelectWorkspace& ws) noexcept {
            sel_detail::run_halving_root(in, cfg, g, surv_out, surv_out_cnt, ws);
        }
    );
}

inline void select_final_actions_batch_f64(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    SearchFinalSelectOut& out,
    int num_threads = 0
) {
    if (in.G <= 0) {
        return;
    }
    if (in.M_max <= 0 || in.K_tot <= 0 || in.log_pi == nullptr || in.q_acc == nullptr ||
        in.weights == nullptr) {
        for (int g = 0; g < in.G; ++g) {
            sel_detail::write_final_row(out, static_cast<std::size_t>(g), -1, 0.0, 0.0, 0.0, {});
        }
        return;
    }
    sel_detail::parallel_for_select(
        in.G,
        in.M_max,
        in.K_tot,
        num_threads,
        [&](int g, sel_detail::SelectWorkspace& ws) noexcept {
            sel_detail::run_final_root(in, cfg, g, out, ws);
        }
    );
}
}  // namespace hydra3::tpu::v8
