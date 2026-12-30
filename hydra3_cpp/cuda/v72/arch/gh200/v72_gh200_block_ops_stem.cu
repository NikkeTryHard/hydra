#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 5A. Fused 1-Pass Stem Fuse-Add (+ optional ext_proj) + RMSNorm Forward (W=256, GH200)
template <bool kHasExt>
__global__ void __launch_bounds__(kArThreads, 8) v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel(
    StemFuseRmsNormFwdGh200Config cfg,
    StemFuseRmsNormFwdGh200Views v
) {
    __shared__ uint4 s_g[32];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int total_rows = cfg.batch * cfg.seq_len;
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= total_rows) {
        return;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const int tok = row % cfg.seq_len;
    const Sz r_off = static_cast<Sz>(row) * 256U;
    const Sz t_off = static_cast<Sz>(tok) * 256U;
    const auto* sp = reinterpret_cast<const uint4*>(v.spatial_proj + r_off);
    const auto* rl = reinterpret_cast<const uint4*>(v.role_emb + t_off);

    Float8 p0{};
    Float8 p1{};
    f8_set_u4(p0, sp[hl]);
    f8_set_u4(p1, sp[hl + 16]);
    f8_add_u4(p0, rl[hl]);
    f8_add_u4(p1, rl[hl + 16]);
    if (v.event_proj != nullptr) {
        const auto* ev = reinterpret_cast<const uint4*>(v.event_proj + r_off);
        f8_add_u4(p0, ev[hl]);
        f8_add_u4(p1, ev[hl + 16]);
    }
    if constexpr (kHasExt) {
        const auto* ep = reinterpret_cast<const uint4*>(v.ext_proj + r_off);
        f8_add_u4(p0, ep[hl]);
        f8_add_u4(p1, ep[hl + 16]);
    }

    if (v.stem_pre_out_opt != nullptr) {
        Bf16* dst_pre = v.stem_pre_out_opt + r_off;
        f8_store_bf16(p0, dst_pre + hl * 8);
        f8_store_bf16(p1, dst_pre + (hl + 16) * 8);
    }

    const float ss = half_warp_sum(f8_sum_sq(p0) + f8_sum_sq(p1));
    const float rstd = rsqrtf(ss * kInv256 + cfg.eps);
    if (hl == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }

    Bf16* dst_y = v.y_out + r_off;
    f8_store_rms(p0, s_g[hl], rstd, dst_y + hl * 8);
    f8_store_rms(p1, s_g[hl + 16], rstd, dst_y + (hl + 16) * 8);
}

// 5. Fused 1-Pass Stem Fuse-Add (+ optional ext_proj) + RMSNorm Forward (W=384, GH200)
//    Eliminates stem_pre HBM round-trip (and skips writing stem_pre completely in inference!).
template <bool kHasExt>
__global__ void __launch_bounds__(kArThreads, 6) v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel(
    StemFuseRmsNormFwdGh200Config cfg,
    StemFuseRmsNormFwdGh200Views v
) {
    __shared__ uint4 s_g[48];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 48) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int total_rows = cfg.batch * cfg.seq_len;
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= total_rows) {
        return;
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const int tok = row % cfg.seq_len;
    const Sz r_off = static_cast<Sz>(row) * 384U;
    const Sz t_off = static_cast<Sz>(tok) * 384U;
    const auto* sp = reinterpret_cast<const uint4*>(v.spatial_proj + r_off);
    const auto* rl = reinterpret_cast<const uint4*>(v.role_emb + t_off);

    Float8 p0{};
    Float8 p1{};
    Float8 p2{};
    f8_set_u4(p0, sp[hl]);
    f8_set_u4(p1, sp[hl + 16]);
    f8_set_u4(p2, sp[hl + 32]);
    f8_add_u4(p0, rl[hl]);
    f8_add_u4(p1, rl[hl + 16]);
    f8_add_u4(p2, rl[hl + 32]);
    if (v.event_proj != nullptr) {
        const auto* ev = reinterpret_cast<const uint4*>(v.event_proj + r_off);
        f8_add_u4(p0, ev[hl]);
        f8_add_u4(p1, ev[hl + 16]);
        f8_add_u4(p2, ev[hl + 32]);
    }
    if constexpr (kHasExt) {
        const auto* ep = reinterpret_cast<const uint4*>(v.ext_proj + r_off);
        f8_add_u4(p0, ep[hl]);
        f8_add_u4(p1, ep[hl + 16]);
        f8_add_u4(p2, ep[hl + 32]);
    }

    if (v.stem_pre_out_opt != nullptr) {
        Bf16* dst_pre = v.stem_pre_out_opt + r_off;
        ptx::st_global_v4_u32(
            dst_pre + hl * 8,
            make_uint4(
                f2_to_u32(p0.v0, p0.v1),
                f2_to_u32(p0.v2, p0.v3),
                f2_to_u32(p0.v4, p0.v5),
                f2_to_u32(p0.v6, p0.v7)
            )
        );
        ptx::st_global_v4_u32(
            dst_pre + (hl + 16) * 8,
            make_uint4(
                f2_to_u32(p1.v0, p1.v1),
                f2_to_u32(p1.v2, p1.v3),
                f2_to_u32(p1.v4, p1.v5),
                f2_to_u32(p1.v6, p1.v7)
            )
        );
        ptx::st_global_v4_u32(
            dst_pre + (hl + 32) * 8,
            make_uint4(
                f2_to_u32(p2.v0, p2.v1),
                f2_to_u32(p2.v2, p2.v3),
                f2_to_u32(p2.v4, p2.v5),
                f2_to_u32(p2.v6, p2.v7)
            )
        );
    }

    const float ss = half_warp_sum(f8_sum_sq(p0) + f8_sum_sq(p1) + f8_sum_sq(p2));
    const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
    if (hl == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }

    Bf16* dst_y = v.y_out + r_off;
    f8_store_rms(p0, s_g[hl], rstd, dst_y + hl * 8);
    f8_store_rms(p1, s_g[hl + 16], rstd, dst_y + (hl + 16) * 8);
    f8_store_rms(p2, s_g[hl + 32], rstd, dst_y + (hl + 32) * 8);
}

bool try_launch_v72_stem_fuse_rmsnorm_fwd_gh200(
    const StemFuseRmsNormFwdGh200Config& cfg,
    const StemFuseRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || (cfg.width != 384 && cfg.width != 256) ||
        v.spatial_proj == nullptr || v.role_emb == nullptr || v.gamma == nullptr ||
        v.y_out == nullptr || !ptx::al16(v.spatial_proj) || !ptx::al16(v.event_proj) ||
        !ptx::al16(v.role_emb) || !ptx::al16(v.gamma) || !ptx::al16(v.stem_pre_out_opt) ||
        !ptx::al16(v.y_out) || !ptx::al16(v.ext_proj)) {
        return false;
    }
    const int total_rows = cfg.batch * cfg.seq_len;
    const unsigned int blocks =
        static_cast<unsigned int>((total_rows + kArHalfWarps - 1) / kArHalfWarps);
    const bool has_ext = (v.ext_proj != nullptr);
    if (cfg.width == 256) {
        if (has_ext) {
            v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel<true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        } else {
            v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel<false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        }
        ptx::check_cuda(cudaGetLastError(), "v72_stem_fuse_rmsnorm_fwd_gh200_w256");
        return true;
    }
    if (has_ext) {
        v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel<true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel<false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_stem_fuse_rmsnorm_fwd_gh200_w384");
    return true;
}

}  // namespace hydra3::v72::gh200
