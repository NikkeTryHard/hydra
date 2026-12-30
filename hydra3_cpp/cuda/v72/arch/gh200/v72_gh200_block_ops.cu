#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

using namespace block_ops_launch_detail;

__global__ void v72_rmsnorm_bwd_gh200_w256_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v);
__global__ void v72_rmsnorm_bwd_gh200_w384_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v);
__global__ void v72_rmsnorm_bwd_gh200_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v);
__global__ void v72_f32_to_bf16_gh200_kernel(
    const float* __restrict__ src,
    Bf16* __restrict__ dst,
    Sz numel
);

bool try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.ln_out_bf16 == nullptr || !ptx::al16(v.query_bf16) ||
        !ptx::al16(v.rms_gamma_bf16) || !ptx::al16(v.ln_out_bf16) || !ptx::al16(v.ar_out_opt) ||
        !ptx::al16(v.loop_emb_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || !ptx::al16(v.sources_bf16[s])) {
            return false;
        }
    }
    if (cfg.width == 256) {
        const unsigned int blocks_w256 =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const bool has_extras = (v.ar_out_opt != nullptr || v.loop_emb_opt != nullptr);
        return block_ops_launch_detail::launch_fwd_w256(
            cfg.num_sources,
            blocks_w256,
            has_extras,
            cfg,
            v,
            stream
        );
    }
    if (cfg.width == 384) {
        const unsigned int blocks_w384 =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const bool has_extras = (v.ar_out_opt != nullptr || v.loop_emb_opt != nullptr);
        return block_ops_launch_detail::launch_fwd_w384(
            cfg.num_sources,
            blocks_w384,
            has_extras,
            cfg,
            v,
            stream
        );
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const bool w384 = (cfg.width <= 384);
    if (!block_ops_launch_detail::launch_fwd_generic(
            cfg.num_sources,
            w384,
            blocks,
            cfg,
            v,
            stream
        )) {
        return false;
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200");
    return true;
}

bool try_launch_v72_block_attnres_bwd_bf16_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.d_out_bf16 == nullptr || v.alpha == nullptr || v.rstd == nullptr ||
        !ptx::al16(v.query_bf16) || !ptx::al16(v.d_out_bf16) || !ptx::al16(v.d_query_f32_io) ||
        !ptx::al16(opts.last_skip_src_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !ptx::al16(v.sources_bf16[s]) || !ptx::al16(v.d_sources_bf16_io[s])) {
            return false;
        }
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    if (cfg.width == 256) {
        const unsigned int need = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        const unsigned int per_sm = ptx::query_cur_is_hopper()
            ? ((cfg.num_sources == 1)
                   ? 8U
                   : ((cfg.num_sources == 2) ? 7U : ((cfg.num_sources == 3) ? 5U : 4U)))
            : ((cfg.num_sources <= 2) ? 4U : 3U);
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        if (!block_ops_launch_detail::launch_bwd_bf16_w256(
                cfg.num_sources,
                blocks,
                cfg,
                v,
                opts,
                stream
            )) {
            return false;
        }
        ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200_w256");
        return true;
    }
    if (cfg.width == 384) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        if (!block_ops_launch_detail::launch_bwd_bf16_w384(
                cfg.num_sources,
                blocks,
                cfg,
                v,
                opts,
                stream
            )) {
            return false;
        }
        ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200_w384");
        return true;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = sm * 6U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    const bool w384 = (cfg.width <= 384);
    if (!block_ops_launch_detail::launch_bwd_bf16_generic(
            cfg.num_sources,
            w384,
            blocks,
            cfg,
            v,
            opts,
            stream
        )) {
        return false;
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200");
    return true;
}

bool try_launch_v72_rmsnorm_bwd_gh200(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        v.d_y == nullptr || v.x_in == nullptr || v.gamma == nullptr || v.rstd == nullptr ||
        v.d_x_out == nullptr || !ptx::al16(v.d_y) || !ptx::al16(v.x_in) || !ptx::al16(v.gamma) ||
        !ptx::al16(v.d_x_out) || !ptx::al16(v.d_gamma_f32_acc)) {
        return false;
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    if (cfg.width == 256) {
        const unsigned int need = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        const unsigned int per_sm = 8U;
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        v72_rmsnorm_bwd_gh200_w256_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200_w256");
        return true;
    }
    if (cfg.width == 384) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        v72_rmsnorm_bwd_gh200_w384_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200_w384");
        return true;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = sm * 7U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_rmsnorm_bwd_gh200_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200");
    return true;
}

bool try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || (cfg.width != 384 && cfg.width != 256) || cfg.num_sources <= 0 ||
        cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.d_ln_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd_src == nullptr || v.ln_rstd == nullptr || !ptx::al16(v.query_bf16) ||
        !ptx::al16(v.rms_gamma_bf16) || !ptx::al16(v.d_ln_out_bf16) || !ptx::al16(v.loop_emb_opt) ||
        !ptx::al16(v.d_query_f32_io) || !ptx::al16(v.d_rms_gamma_f32_io) ||
        !ptx::al16(v.d_loop_emb_f32_io) || !ptx::al16(opts.last_skip_src_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !ptx::al16(v.sources_bf16[s]) || !ptx::al16(v.d_sources_bf16_io[s])) {
            return false;
        }
    }
    block_ops_launch_detail::ensure_ar_bwd_w256_smem_gh200(stream);
    block_ops_launch_detail::ensure_ar_bwd_w384_smem_gh200(stream);
    const bool has_le = (v.loop_emb_opt != nullptr || v.d_loop_emb_f32_io != nullptr);
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    const unsigned int need =
        static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
    if (cfg.width == 256) {
        const unsigned int need_w256 =
            static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        unsigned int per_sm = 3U;
        if (ptx::query_cur_is_hopper()) {
            if (cfg.num_sources == 1) {
                per_sm = 8U;
            } else if (cfg.num_sources == 2) {
                per_sm = 5U;
            } else {
                per_sm = 4U;
            }
        } else {
            per_sm = (cfg.num_sources <= 2) ? 4U : 3U;
        }
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need_w256 < max_b) ? need_w256 : max_b;
        return block_ops_launch_detail::launch_ar_bwd_w256(
            cfg.num_sources,
            blocks,
            has_le,
            cfg,
            v,
            opts,
            stream
        );
    }
    unsigned int per_sm = 2U;
    if (ptx::query_cur_is_hopper()) {
        if (cfg.num_sources == 1) {
            per_sm = has_le ? 7U : 8U;
        } else if (cfg.num_sources <= 3) {
            per_sm = has_le ? 6U : 7U;
        } else {
            per_sm = has_le ? 5U : 6U;
        }
    } else {
        per_sm = (cfg.num_sources <= 2) ? 3U : 2U;
    }
    const unsigned int max_b = sm * per_sm;
    const unsigned int blocks = (need < max_b) ? need : max_b;
    return block_ops_launch_detail::launch_ar_bwd_w384(
        cfg.num_sources,
        blocks,
        has_le,
        cfg,
        v,
        opts,
        stream
    );
}

bool try_launch_v72_f32_to_bf16_gh200(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return true;
    }
    if (src_f32 == nullptr || dst_bf16 == nullptr || !ptx::al16(src_f32) || !ptx::al16(dst_bf16)) {
        return false;
    }
    const Sz n16 = (numel + 15U) >> 4U;
    const unsigned int need = static_cast<unsigned int>((n16 + 255U) / 256U);
    const unsigned int max_b = static_cast<unsigned int>(ptx::query_cur_sm_count()) * 16U;
    const unsigned int blocks = (need < max_b) ? need : max_b;
    v72_f32_to_bf16_gh200_kernel<<<blocks, 256U, 0U, stream>>>(src_f32, dst_bf16, numel);
    ptx::check_cuda(cudaGetLastError(), "v72_f32_to_bf16_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
