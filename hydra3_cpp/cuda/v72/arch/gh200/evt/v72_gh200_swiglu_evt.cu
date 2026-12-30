#include "hydra3/v72/arch/gh200_evt.hpp"

#if !defined(HYDRA3_ENABLE_GH200_CUTLASS_EVT) || (HYDRA3_ENABLE_GH200_CUTLASS_EVT == 0)

namespace hydra3::v72::gh200 {

bool v72_gh200_evt_available() noexcept {
    return false;
}

bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig&,
    const GateUpSwigluFwdEvtViews&,
    cudaStream_t
) {
    return false;
}

bool try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
    const WdownDxSwigluBwdEvtConfig&,
    const WdownDxSwigluBwdEvtViews&,
    cudaStream_t
) {
    return false;
}

}  // namespace hydra3::v72::gh200

#else

#include "v72_gh200_swiglu_evt_gemm_kernels.cuh"
#include "v72_gh200_swiglu_evt_launch.cuh"

namespace hydra3::v72::gh200 {

bool v72_gh200_evt_available() noexcept {
    return (evt_detail::resolve_evt_mode() > 0) && detail::query_cur_is_hopper();
}

bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    cudaStream_t stream
) {
    using namespace evt_detail;
    const int mode = resolve_evt_mode();
    if (mode <= 0 || ((resolve_evt_mask() & 1) == 0) || !detail::query_cur_is_hopper()) {
        return false;
    }
    const bool is_w256_f512 = (cfg.width == 256 && cfg.ff == 512);
    if (cfg.rows <= 0 || cfg.ff <= 0 || cfg.width <= 0 || ((cfg.ff & 7) != 0) ||
        ((cfg.width & 7) != 0)) {
        return false;
    }
    if (v.x_bf16 == nullptr || v.w_gate_up_bf16 == nullptr || v.act_bf16_out == nullptr) {
        return false;
    }
    if (v.x_bf16 == v.act_bf16_out || v.x_bf16 == v.gate_up_bf16_out ||
        v.act_bf16_out == v.gate_up_bf16_out || v.w_gate_up_bf16 == v.act_bf16_out ||
        v.w_gate_up_bf16 == v.gate_up_bf16_out) {
        return false;
    }
    if (!detail::al16(v.x_bf16) || !detail::al16(v.w_gate_up_bf16) ||
        !detail::al16(v.gate_up_bf16_out) || !detail::al16(v.act_bf16_out)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    // Explicit modes 5/6 use single-pass Hopper WGMMA+TMA for W=256, F=512
    // (never touches up_scratch_bf16, eliminates 2nd X read & up HBM roundtrip).
    if (is_w256_f512 && (mode == 5 || mode == 6)) {
        return launch_singlepass_gateup_swiglu_fwd_w256_f512(cfg, v, dev, stream);
    }

    __nv_bfloat16* up_buf =
        (v.gate_up_bf16_out != nullptr) ? (v.gate_up_bf16_out + cfg.ff) : v.up_scratch_bf16;
    if (up_buf == nullptr || v.x_bf16 == up_buf || v.act_bf16_out == up_buf ||
        !detail::al16(up_buf)) {
        return false;
    }
    const std::int64_t up_stride =
        (v.gate_up_bf16_out != nullptr) ? static_cast<std::int64_t>(2 * cfg.ff) : cfg.ff;
    const __nv_bfloat16* w_gate = v.w_gate_up_bf16;
    const __nv_bfloat16* w_up =
        v.w_gate_up_bf16 + static_cast<std::size_t>(cfg.ff) * static_cast<std::size_t>(cfg.width);

    auto run_pair = [&](auto up_tag, auto gate_tag) -> bool {
        using UpK = decltype(up_tag);
        using GateK = decltype(gate_tag);
        if (!UpK::
                run(cfg.rows, cfg.ff, cfg.width, v.x_bf16, w_up, up_buf, up_stride, dev, stream)) {
            return false;
        }
        return GateK::run(
            cfg.rows,
            cfg.ff,
            cfg.width,
            v.x_bf16,
            w_gate,
            up_buf,
            up_stride,
            v.gate_up_bf16_out,
            v.act_bf16_out,
            dev,
            stream
        );
    };

    if (mode == 2) {
        const int m_tiles = (cfg.rows + 255) / 256;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return run_pair(UpCoop256_2x1{}, GateCoop256_2x1{});
        }
        return run_pair(UpCoop256_1x1{}, GateCoop256_1x1{});
    }
    if (mode == 4) {
        const int m_tiles = (cfg.rows + 127) / 128;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return run_pair(UpCoop128_2x1{}, GateCoop128_2x1{});
        }
        return run_pair(UpCoop128_1x1{}, GateCoop128_1x1{});
    }
    const int m_tiles = (cfg.rows + 127) / 128;
    if ((mode == 1 || mode == 5 || mode == 6) && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
        return run_pair(UpPP128_2x1{}, GatePP128_2x1{});
    }
    return run_pair(UpPP128_1x1{}, GatePP128_1x1{});
}

bool try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
    const WdownDxSwigluBwdEvtConfig& cfg,
    const WdownDxSwigluBwdEvtViews& v,
    cudaStream_t stream
) {
    using namespace evt_detail;
    const int mode = resolve_evt_mode();
    if (mode <= 0 || ((resolve_evt_mask() & 2) == 0) || !detail::query_cur_is_hopper()) {
        return false;
    }
    const bool is_w256_f512 = (cfg.width == 256 && cfg.ff == 512);
    if (cfg.rows <= 0 || cfg.ff <= 0 || cfg.width <= 0 || ((cfg.ff & 7) != 0) ||
        ((cfg.width & 7) != 0)) {
        return false;
    }
    if (v.d_out_bf16 == nullptr || v.w_down_bf16 == nullptr || v.gate_up_bf16 == nullptr ||
        v.d_gate_up_bf16_out == nullptr) {
        return false;
    }
    if (v.d_out_bf16 == v.d_gate_up_bf16_out || v.gate_up_bf16 == v.d_gate_up_bf16_out) {
        return false;
    }
    if (!detail::al16(v.d_out_bf16) || !detail::al16(v.w_down_bf16) ||
        !detail::al16(v.gate_up_bf16) || !detail::al16(v.d_gate_up_bf16_out)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // Explicit mode 5 uses dedicated W=256, F=512 BwdPP64x128_E64_1x1
    // (6 mainloop stages, 128B full-line TMA, 64 acc regs -> STACK:0).
    if (is_w256_f512 && mode == 5) {
        return BwdPP64x128_E64_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 6) {
        return BwdPP128_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 2) {
        const int m_tiles = (cfg.rows + 255) / 256;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return BwdCoop256_2x1::run(cfg, v, dev, stream);
        }
        return BwdCoop256_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 4) {
        const int m_tiles = (cfg.rows + 127) / 128;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return BwdCoop128_2x1::run(cfg, v, dev, stream);
        }
        return BwdCoop128_1x1::run(cfg, v, dev, stream);
    }
    const int m_tiles = (cfg.rows + 127) / 128;
    if ((mode == 1 || mode == 5) && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
        return BwdPP128_2x1::run(cfg, v, dev, stream);
    }
    return BwdPP128_1x1::run(cfg, v, dev, stream);
}

}  // namespace hydra3::v72::gh200

#endif
