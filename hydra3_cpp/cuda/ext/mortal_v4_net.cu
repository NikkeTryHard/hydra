// 100% GPU CUDA/cuBLAS Mortal v4 (`0308`, b54c256) Neural Backbone + Dueling DQN.
// Zero CPU inference, zero stack spills (STACK: 0), supports pedantic FP32, TF32, and BF16 TC.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ext/mortal_v4_common.cuh"
#include "hydra3/io_safetensors.hpp"
#include "mortal_net_common.cuh"
#include "mortal_net_gemm_bf16_impl.cuh"
#include "mortal_net_gemm_f32_impl.cuh"
#include "mortal_net_guards.cuh"
#include "mortal_net_kernel_api.cuh"
#include "mortal_net_weights.cuh"
#include "mortal_net_workspace.cuh"

namespace hydra3::ext::mortal_detail {

void run_mortal_net_forward_eager(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    const int* d_real_b,
    cudaStream_t stream
) {
    ck_bl(cublasSetStream(ws.cublas, stream), "mortal setStream");
    const int n_tok = B * kLen;
    const bool is_bf16 = (ws.prec == MortalPrecision::Bf16);
    void* const next_col =
        is_bf16 ? static_cast<void*>(ws.col_bf16) : static_cast<void*>(ws.col_f32);
    const void* const h_ptr =
        is_bf16 ? static_cast<const void*>(ws.h_nlc_bf16) : static_cast<const void*>(ws.h_nlc);

    // 1. Stem: Conv1d(1012 -> 256, k=3, pad=1, bias=False) -> FP32 x_nlc
    const int stem_k = (ws.is_hopper && is_bf16) ? w.stem_k_bf16 : kStemKRaw;
    if (ws.is_hopper) {
        launch_mortal_stem_im2col_tiled(
            {d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B, stem_k},
            stream
        );
    } else {
        launch_mortal_stem_im2col({d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B}, stream);
    }
    ck(cudaGetLastError(), "mortal stem im2col launch");
    ws.gemm_tn(
        GemmTnArgs{
            kC,
            n_tok,
            stem_k,
            w.stem_w_f32,
            w.stem_w_bf16,
            ws.col_f32,
            ws.col_bf16,
            ws.x_nlc,
            stream
        }
    );

    const int hopper_bn_chunks = (B <= 16)
        ? 34
        : ((B <= 32) ? 17 : ((B <= 64) ? 12 : ((B <= 128) ? 7 : ((B <= 256) ? 4 : 2))));
    const int hopper_bn_step = (kLen + hopper_bn_chunks - 1) / hopper_bn_chunks;
    const int hopper_bn_smem_rows = std::min(kLen, hopper_bn_step + 2);
    const unsigned int hopper_bn_smem_bytes = static_cast<unsigned int>(hopper_bn_smem_rows) * 32U *
        static_cast<unsigned int>(sizeof(uint4));
    const unsigned int hopper_bn_f32_smem_bytes = static_cast<unsigned int>(hopper_bn_smem_rows) *
        64U * static_cast<unsigned int>(sizeof(float4));
    const int hopper_ca_splits = (B <= 16) ? 8 : ((B <= 32) ? 4 : ((B <= 64) ? 2 : 1));
    auto launch_bn_mish = [&](const float* xf, const Bf16* xb, const float* sc, const float* sh) {
        if (ws.is_hopper && is_bf16) {
            launch_mortal_bn_mish_im2col_hopper(
                {xf, xb, sc, sh, ws.col_bf16, B, hopper_bn_chunks},
                hopper_bn_smem_bytes,
                stream
            );
        } else if (ws.is_hopper) {
            launch_mortal_bn_mish_im2col_hopper_f32(
                {xf, sc, sh, ws.col_f32, B, hopper_bn_chunks},
                hopper_bn_f32_smem_bytes,
                stream
            );
        } else {
            launch_mortal_bn_mish_im2col({xf, xb, sc, sh, ws.col_f32, ws.col_bf16, B}, stream);
        }
        ck(cudaGetLastError(), "mortal bn_mish im2col launch");
    };

    // Prime block 0's BN0 + Mish + im2col once; blocks 0..53 fuse CA+ResAdd with NEXT BN0+Mish+im2col!
    launch_bn_mish(ws.x_nlc, nullptr, w.blocks[0].bn0_s, w.blocks[0].bn0_b);

    // 2. 54 Pre-Activation Residual Blocks (Conv0 -> BN1+Mish+im2col -> Conv1 -> Fused CA+ResAdd+NextBN0!)
    for (int b = 0; b < kBlocks; ++b) {
        const auto& bw = w.blocks[b];
        if (is_bf16) {
            ws.gemm_tn_bf16_out(
                kC,
                n_tok,
                3 * kC,
                bw.conv0_w_bf16,
                ws.col_bf16,
                ws.h_nlc_bf16,
                stream
            );
            launch_bn_mish(nullptr, ws.h_nlc_bf16, bw.bn1_s, bw.bn1_b);
            ws.gemm_tn_bf16_out(
                kC,
                n_tok,
                3 * kC,
                bw.conv1_w_bf16,
                ws.col_bf16,
                ws.h_nlc_bf16,
                stream
            );
        } else {
            ws.gemm_tn(
                GemmTnArgs{
                    kC,
                    n_tok,
                    3 * kC,
                    bw.conv0_w_f32,
                    nullptr,
                    ws.col_f32,
                    nullptr,
                    ws.h_nlc,
                    stream
                }
            );
            launch_bn_mish(ws.h_nlc, nullptr, bw.bn1_s, bw.bn1_b);
            ws.gemm_tn(
                GemmTnArgs{
                    kC,
                    n_tok,
                    3 * kC,
                    bw.conv1_w_f32,
                    nullptr,
                    ws.col_f32,
                    nullptr,
                    ws.h_nlc,
                    stream
                }
            );
        }
        const float* const n_s = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_s : w.head_bn_s;
        const float* const n_b = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_b : w.head_bn_b;
        if (ws.is_hopper && is_bf16) {
            const CaResAddHopperArgs ca_h_args{
                ws.x_nlc,
                ws.h_nlc_bf16,
                bw.ca_fc0_w,
                bw.ca_fc0_b,
                bw.ca_fc1_w,
                bw.ca_fc1_b,
                n_s,
                n_b,
                ws.col_bf16,
                B,
                hopper_ca_splits
            };
            launch_mortal_ca_resadd_hopper(ca_h_args, stream);
        } else if (ws.is_hopper) {
            const CaResAddHopperF32Args ca_f32_args{
                ws.x_nlc,
                ws.h_nlc,
                bw.ca_fc0_w,
                bw.ca_fc0_b,
                bw.ca_fc1_w,
                bw.ca_fc1_b,
                n_s,
                n_b,
                ws.col_f32,
                B,
                hopper_ca_splits
            };
            launch_mortal_ca_resadd_hopper_f32(ca_f32_args, stream);
        } else {
            const CaResAddFusedArgs ca_args{
                ws.x_nlc,
                h_ptr,
                bw.ca_fc0_w,
                bw.ca_fc0_b,
                bw.ca_fc1_w,
                bw.ca_fc1_b,
                n_s,
                n_b,
                next_col,
                B,
                is_bf16
            };
            launch_mortal_ca_resadd(ca_args, stream);
        }
        ck(cudaGetLastError(), "mortal ca_resadd launch");
    }

    // 3. ResNet Head (head_bn + Mish + im2col already produced by block 53's fused CA kernel!)
    ws.gemm_tn(
        GemmTnArgs{
            kHeadCh,
            n_tok,
            3 * kC,
            w.head_conv_w_f32,
            w.head_conv_w_bf16,
            ws.col_f32,
            ws.col_bf16,
            ws.head_conv_out,
            stream
        }
    );
    {
        launch_mortal_bias_mish(
            {ws.head_conv_out, ws.head_conv_bf16, w.head_conv_b, n_tok, kHeadCh},
            stream
        );
        ck(cudaGetLastError(), "mortal head_conv bias_mish launch");
    }
    ws.gemm_tn(
        GemmTnArgs{
            kFcDim,
            B,
            kFlatDim,
            w.head_fc_w_f32,
            w.head_fc_w_bf16,
            ws.head_conv_out,
            ws.head_conv_bf16,
            ws.phi,
            stream
        }
    );
    {
        launch_mortal_bias_mish({ws.phi, nullptr, w.head_fc_b, B, kFcDim}, stream);
        ck(cudaGetLastError(), "mortal head_fc bias_mish launch");
    }

    // 4. Dueling DQN Head (always FP32, routed through canonical no-splitK cublasLt so batch-size
    // changes never introduce Split-K reduction drift or Stream-17 splitKreduce launches!)
    ws.gemm_tn(
        GemmTnArgs{
            kDqnOut,
            B,
            kFcDim,
            w.dqn_w_f32,
            nullptr,
            ws.phi,
            nullptr,
            ws.raw47,
            stream,
            true
        }
    );
    launch_mortal_dueling_dqn(
        {ws.raw47, w.dqn_b, d_mask46, d_q46_out, d_act_out, d_real_b, B},
        stream
    );
    ck(cudaGetLastError(), "mortal dueling_dqn launch");
}

void run_mortal_hopper_chunk(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int cur_b,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    if (stream != nullptr) {
        int b_pad = -1;
        for (int i = 0; i < MortalNetWorkspace::kNumHopperBuckets; ++i) {
            if (cur_b <= MortalNetWorkspace::kHopperBuckets[i]) {
                if (MortalNetWorkspace::kHopperBuckets[i] <= ws.chunk_cap) {
                    b_pad = MortalNetWorkspace::kHopperBuckets[i];
                }
                break;
            }
        }
        if (b_pad > 0) {
            const HopperGraphKey
                key{w.stem_w_f32, d_obs_nchw, d_mask46, d_q46_out, d_act_out, b_pad};
            auto it = ws.hopper_graphs.find(key);
            if (it != ws.hopper_graphs.end() || ws.hopper_graphs.size() < 256U) {
                launch_mortal_set_real_b(ws.d_real_b, cur_b, stream);
                ck(cudaGetLastError(), "mortal hopper set_real_b launch");
                if (it == ws.hopper_graphs.end()) {
                    // Warm up eagerly once to autotune cublasLt plans for b_pad before capture!
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    CudaStreamCaptureGuard cap(stream, "mortal hopper graph begin");
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    CudaGraphGuard graph_guard{};
                    graph_guard.graph = cap.end("mortal hopper graph end");
                    CudaGraphExecGuard exec_guard{};
                    ck(cudaGraphInstantiate(&exec_guard.exec, graph_guard.graph, 0ULL),
                       "mortal hopper graph instantiate");
                    ws.hopper_graphs.emplace(key, exec_guard.exec);
                    (void)exec_guard.release();
                    // Eager warm-up already wrote outputs for this call; skip redundant launch!
                    return;
                }
                ck(cudaGraphLaunch(it->second, stream), "mortal hopper graph launch");
                return;
            }
        }
    }
    run_mortal_net_forward_eager(
        w,
        ws,
        d_obs_nchw,
        d_mask46,
        cur_b,
        d_q46_out,
        d_act_out,
        nullptr,
        stream
    );
}

void run_mortal_net_forward(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    if (B <= 0) {
        return;
    }
    if (B > ws.max_b) {
        throw std::invalid_argument("run_mortal_net_forward: B exceeds max_batch");
    }
    // Hopper sm_90a isolated path: L2-resident chunks (384 BF16 / 256 FP32 < 50 MB GH200 L2) +
    // two-tier autotuned cublasLt + cached CUDA Graphs for Pass-1 slices and Pass-2 batches!
    if (ws.is_hopper) {
        for (int off = 0; off < B; off += ws.chunk_cap) {
            const int cur_b = std::min(ws.chunk_cap, B - off);
            const float* obs_s = d_obs_nchw + static_cast<Sz>(off) * static_cast<Sz>(kInCh * kLen);
            const std::uint8_t* mask_s = d_mask46 + static_cast<Sz>(off) * kActSpace;
            float* q46_s =
                (d_q46_out != nullptr) ? (d_q46_out + static_cast<Sz>(off) * kActSpace) : nullptr;
            std::int32_t* act_s = (d_act_out != nullptr) ? (d_act_out + off) : nullptr;
            run_mortal_hopper_chunk(w, ws, obs_s, mask_s, cur_b, q46_s, act_s, stream);
        }
        return;
    }
    // Non-Hopper (RTX 5070 etc.): exact bucketed CUDA Graph path on fixed Pass-1 buffers!
    if (stream != nullptr) {
        int b_idx = -1;
        for (int i = 0; i < MortalNetWorkspace::kNumBuckets; ++i) {
            if (B <= MortalNetWorkspace::kBuckets[i]) {
                if (MortalNetWorkspace::kBuckets[i] <= ws.max_b) {
                    b_idx = i;
                }
                break;
            }
        }
        if (b_idx >= 0) {
            if (ws.g_obs == nullptr) {
                ws.g_w_id = w.stem_w_f32;
                ws.g_obs = d_obs_nchw;
                ws.g_mask = d_mask46;
                ws.g_q46 = d_q46_out;
                ws.g_act = d_act_out;
            }
            if (ws.g_w_id == w.stem_w_f32 && d_obs_nchw == ws.g_obs && d_mask46 == ws.g_mask &&
                d_q46_out == ws.g_q46 && d_act_out == ws.g_act) {
                launch_mortal_set_real_b(ws.d_real_b, B, stream);
                ck(cudaGetLastError(), "mortal set_real_b launch");
                if (ws.graph_exec[b_idx] == nullptr) {
                    const int b_pad = MortalNetWorkspace::kBuckets[b_idx];
                    // One eager warm-up ensures cuBLAS kernels/heuristics are initialized before capture.
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    CudaStreamCaptureGuard cap(stream, "mortal graph begin");
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    CudaGraphGuard graph_guard{};
                    graph_guard.graph = cap.end("mortal graph end");
                    CudaGraphExecGuard exec_guard{};
                    ck(cudaGraphInstantiate(&exec_guard.exec, graph_guard.graph, 0ULL),
                       "mortal graph instantiate");
                    ws.graph_exec[b_idx] = exec_guard.release();
                    // Eager warm-up already wrote outputs for this call; skip redundant launch!
                    return;
                }
                ck(cudaGraphLaunch(ws.graph_exec[b_idx], stream), "mortal graph launch");
                return;
            }
        }
    }
    run_mortal_net_forward_eager(
        w,
        ws,
        d_obs_nchw,
        d_mask46,
        B,
        d_q46_out,
        d_act_out,
        nullptr,
        stream
    );
}

MortalNetWeights* create_mortal_weights(const std::string& path, bool need_bf16) {
    auto* w = new MortalNetWeights();
    try {
        w->load(path, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_mortal_weights(MortalNetWeights* w) {
    delete w;
}

MortalNetWorkspace* create_mortal_workspace(int max_batch, MortalPrecision prec) {
    auto* ws = new MortalNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_mortal_workspace(MortalNetWorkspace* ws) {
    delete ws;
}

}  // namespace hydra3::ext::mortal_detail
