// Standalone 10-second 4x H100 PCIe Gen5 / PEX89000 fabric roofline probe.
// Measures on real 4x H100 silicon:
//   1. Pairwise unidirectional & bidirectional cudaMemcpyPeerAsync (DMA Copy Engine)
//   2. 4-GPU simultaneous Ring cudaMemcpyPeerAsync (DMA CE ring ceiling)
//   3. 4-GPU custom DMA Copy-Engine Ring AllReduce (111.67 MB FP32, 0-SM transfer + vec4 add)
//   4. 4-GPU NCCL AllReduce (111.67 MB FP32, 22.3 MB bucket FP32, 55.84 MB BF16) + Broadcast
//
// Build on ACES (GCC/14.3.0 CUDA/13.1.0, NCCL 2.29.2):
//   nvcc -O3 -std=c++20 -arch=sm_90a probe_4xh100_fabric.cu -o probe_4xh100_fabric -ldl

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(call)                                                                            \
    do {                                                                                    \
        cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__,                \
                         cudaGetErrorString(_e));                                           \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct ncclComm;
using ncclComm_t = ncclComm*;
using FnInitAll = int (*)(ncclComm_t*, int, const int*);
using FnDestroy = int (*)(ncclComm_t);
using FnAllReduce = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, cudaStream_t);
using FnBroadcast = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, cudaStream_t);
using FnGroupStart = int (*)();
using FnGroupEnd = int (*)();
using FnGetVer = int (*)(int*);

constexpr int kNcclF32 = 7;
constexpr int kNcclBf16 = 9;
constexpr int kNcclSum = 0;

__global__ void add_f32_vec4_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                    std::size_t n4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    for (std::size_t i = idx; i < n4; i += stride) {
        float4 a = d4[i];
        const float4 b = s4[i];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        d4[i] = a;
    }
}

__global__ void fill_const_f32_kernel(float* dst, std::size_t n, float v) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        dst[i] = v;
    }
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void sync_all(int ngpus, cudaStream_t* st) {
    for (int r = 0; r < ngpus; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamSynchronize(st[r]));
    }
}

int main() {
    int ngpus = 0;
    CK(cudaGetDeviceCount(&ngpus));
    std::printf("=== 4x H100 PCIe FABRIC ROOFLINE PROBE (ngpus=%d) ===\n", ngpus);
    if (ngpus < 4) {
        std::fprintf(stderr, "Need >= 4 GPUs, found %d\n", ngpus);
        return 2;
    }
    constexpr int kN = 4;
    // Exact Hydra3 v7.1 actor model size (aligned up to 16 floats = 64B for 4-way vec4 slices).
    constexpr std::size_t kElems = ((27918392U + 15U) / 16U) * 16U;  // 27,918,400 floats = 111.67 MB
    constexpr std::size_t kBytes = kElems * sizeof(float);
    constexpr std::size_t kSliceElems = kElems / kN;
    constexpr std::size_t kSliceBytes = kSliceElems * sizeof(float);

    for (int i = 0; i < kN; ++i) {
        CK(cudaSetDevice(i));
        for (int j = 0; j < kN; ++j) {
            if (i == j) continue;
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, i, j));
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
                (void)cudaGetLastError();
            } else {
                std::printf("WARN: P2P disabled between %d and %d\n", i, j);
            }
        }
    }

    float* d_buf[kN]{};
    float* d_tmp[kN]{};
    cudaStream_t st[kN]{};
    cudaEvent_t ev_tx[kN][2 * kN]{};
    cudaEvent_t ev_add[kN][kN]{};
    for (int r = 0; r < kN; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMalloc(&d_buf[r], kBytes));
        CK(cudaMalloc(&d_tmp[r], kSliceBytes));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        for (int k = 0; k < 2 * kN; ++k) {
            CK(cudaEventCreateWithFlags(&ev_tx[r][k], cudaEventDisableTiming));
        }
        for (int k = 0; k < kN; ++k) {
            CK(cudaEventCreateWithFlags(&ev_add[r][k], cudaEventDisableTiming));
        }
    }

    // 1. Pairwise unidirectional & bidirectional DMA Copy Engine (cudaMemcpyPeerAsync)
    constexpr int kIters = 12;
    CK(cudaSetDevice(0));
    for (int it = 0; it < 3; ++it) CK(cudaMemcpyPeerAsync(d_buf[1], 1, d_buf[0], 0, kBytes, st[0]));
    CK(cudaStreamSynchronize(st[0]));
    double t0 = now_ms();
    for (int it = 0; it < kIters; ++it) CK(cudaMemcpyPeerAsync(d_buf[1], 1, d_buf[0], 0, kBytes, st[0]));
    CK(cudaStreamSynchronize(st[0]));
    double uni_ms = (now_ms() - t0) / kIters;
    std::printf("DMA_P2P_UNI (0->1, %.2f MB): %.3f ms = %.2f GB/s\n", kBytes / 1e6, uni_ms,
                (kBytes / 1e9) / (uni_ms / 1e3));

    for (int it = 0; it < 3; ++it) {
        CK(cudaSetDevice(0));
        CK(cudaMemcpyPeerAsync(d_buf[1], 1, d_buf[0], 0, kBytes, st[0]));
        CK(cudaSetDevice(1));
        CK(cudaMemcpyPeerAsync(d_buf[0], 0, d_buf[1], 1, kBytes, st[1]));
    }
    sync_all(2, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) {
        CK(cudaSetDevice(0));
        CK(cudaMemcpyPeerAsync(d_buf[1], 1, d_buf[0], 0, kBytes, st[0]));
        CK(cudaSetDevice(1));
        CK(cudaMemcpyPeerAsync(d_buf[0], 0, d_buf[1], 1, kBytes, st[1]));
    }
    sync_all(2, st);
    double bidi_ms = (now_ms() - t0) / kIters;
    std::printf("DMA_P2P_BIDI (0<->1, %.2f MB each): %.3f ms = %.2f GB/s uni (%.2f GB/s agg)\n",
                kBytes / 1e6, bidi_ms, (kBytes / 1e9) / (bidi_ms / 1e3),
                (2.0 * kBytes / 1e9) / (bidi_ms / 1e3));

    // 2. 4-GPU Simultaneous Ring DMA Copy Engine (0->1, 1->2, 2->3, 3->0)
    auto run_ring_dma = [&]() {
        for (int r = 0; r < kN; ++r) {
            int nxt = (r + 1) % kN;
            CK(cudaSetDevice(r));
            CK(cudaMemcpyPeerAsync(d_buf[nxt], nxt, d_buf[r], r, kBytes, st[r]));
        }
    };
    for (int it = 0; it < 3; ++it) run_ring_dma();
    sync_all(kN, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) run_ring_dma();
    sync_all(kN, st);
    double ring_ms = (now_ms() - t0) / kIters;
    std::printf("DMA_4GPU_RING (0->1->2->3->0, %.2f MB/link): %.3f ms = %.2f GB/s per GPU\n",
                kBytes / 1e6, ring_ms, (kBytes / 1e9) / (ring_ms / 1e3));

    // 2b. 4-GPU Simultaneous Ring UVA Async Copy (cudaMemcpyAsync Default, disjoint d_tmp)
    auto run_ring_uva = [&]() {
        for (int r = 0; r < kN; ++r) {
            int nxt = (r + 1) % kN;
            CK(cudaSetDevice(r));
            CK(cudaMemcpyAsync(d_tmp[nxt], d_buf[r], kSliceBytes, cudaMemcpyDefault, st[r]));
        }
    };
    for (int it = 0; it < 3; ++it) run_ring_uva();
    sync_all(kN, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) run_ring_uva();
    sync_all(kN, st);
    double ring_uva_ms = (now_ms() - t0) / kIters;
    std::printf("DMA_4GPU_RING_UVA (0->1->2->3->0, %.2f MB/link): %.3f ms = %.2f GB/s per GPU\n",
                kSliceBytes / 1e6, ring_uva_ms, (kSliceBytes / 1e9) / (ring_uva_ms / 1e3));

    // 3. 4-GPU Custom DMA Copy-Engine Ring AllReduce (111.67 MB FP32, 0 SMs for transfers!)
    auto run_dma_allreduce = [&]() {
        // Reduce-Scatter: 3 hops
        for (int step = 0; step < kN - 1; ++step) {
            for (int r = 0; r < kN; ++r) {
                int nxt = (r + 1) % kN;
                int s_idx = (r - step + kN) % kN;
                CK(cudaSetDevice(r));
                if (step > 0) {
                    // Wait until rank r finished reducing its own incoming slice from step-1,
                    // AND until rank nxt finished consuming its d_tmp[nxt] from step-1!
                    CK(cudaStreamWaitEvent(st[r], ev_add[r][step - 1], 0));
                    CK(cudaStreamWaitEvent(st[r], ev_add[nxt][step - 1], 0));
                }
                CK(cudaMemcpyAsync(d_tmp[nxt], d_buf[r] + s_idx * kSliceElems, kSliceBytes,
                                   cudaMemcpyDefault, st[r]));
                CK(cudaEventRecord(ev_tx[r][step], st[r]));
            }
            for (int r = 0; r < kN; ++r) {
                int prev = (r - 1 + kN) % kN;
                int r_idx = (r - step - 1 + kN) % kN;
                CK(cudaSetDevice(r));
                CK(cudaStreamWaitEvent(st[r], ev_tx[prev][step], 0));
                add_f32_vec4_kernel<<<228, 256, 0, st[r]>>>(d_buf[r] + r_idx * kSliceElems, d_tmp[r],
                                                            kSliceElems / 4U);
                CK(cudaEventRecord(ev_add[r][step], st[r]));
            }
        }
        // AllGather: 3 hops (direct into destination slice, 0 SMs!)
        for (int step = 0; step < kN - 1; ++step) {
            int ev_slot = (kN - 1) + step;
            for (int r = 0; r < kN; ++r) {
                int nxt = (r + 1) % kN;
                int prev = (r - 1 + kN) % kN;
                int s_idx = (r + 1 - step + kN) % kN;
                CK(cudaSetDevice(r));
                if (step == 0) {
                    CK(cudaStreamWaitEvent(st[r], ev_add[r][kN - 2], 0));
                } else {
                    CK(cudaStreamWaitEvent(st[r], ev_tx[prev][ev_slot - 1], 0));
                }
                CK(cudaMemcpyAsync(d_buf[nxt] + s_idx * kSliceElems,
                                   d_buf[r] + s_idx * kSliceElems, kSliceBytes, cudaMemcpyDefault,
                                   st[r]));
                CK(cudaEventRecord(ev_tx[r][ev_slot], st[r]));
            }
        }
        for (int r = 0; r < kN; ++r) {
            int prev = (r - 1 + kN) % kN;
            CK(cudaSetDevice(r));
            CK(cudaStreamWaitEvent(st[r], ev_tx[prev][2 * (kN - 1) - 1], 0));
        }
    };

    // Correctness check: rank r holds (r+1), sum must equal 1+2+3+4 = 10.0 on all ranks!
    for (int r = 0; r < kN; ++r) {
        CK(cudaSetDevice(r));
        fill_const_f32_kernel<<<256, 256, 0, st[r]>>>(d_buf[r], kElems, static_cast<float>(r + 1));
    }
    sync_all(kN, st);
    run_dma_allreduce();
    sync_all(kN, st);
    bool dma_ok = true;
    std::vector<float> h_chk(kElems);
    for (int r = 0; r < kN; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpy(h_chk.data(), d_buf[r], kBytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < kElems; i += 4093) {
            if (std::fabs(h_chk[i] - 10.0F) > 1e-4F) {
                std::fprintf(stderr, "DMA AR MISMATCH r=%d i=%zu got=%f\n", r, i, h_chk[i]);
                dma_ok = false;
                break;
            }
        }
    }
    for (int it = 0; it < 3; ++it) run_dma_allreduce();
    sync_all(kN, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) run_dma_allreduce();
    sync_all(kN, st);
    double dma_ar_ms = (now_ms() - t0) / kIters;
    double bus_bytes = 2.0 * (kN - 1.0) / kN * static_cast<double>(kBytes);
    std::printf("DMA_RING_ALLREDUCE_F32 (%.2f MB, ok=%d): %.3f ms | algbw=%.2f GB/s | busbw=%.2f GB/s\n",
                kBytes / 1e6, dma_ok ? 1 : 0, dma_ar_ms, (kBytes / 1e9) / (dma_ar_ms / 1e3),
                (bus_bytes / 1e9) / (dma_ar_ms / 1e3));

    // 4. NCCL AllReduce (111.67 MB FP32, 22.3 MB bucket FP32, 55.84 MB BF16) + Broadcast
    void* lib = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen libnccl.so.2 failed: %s\n", dlerror());
        return 1;
    }
    auto fn_ver = reinterpret_cast<FnGetVer>(dlsym(lib, "ncclGetVersion"));
    auto fn_init = reinterpret_cast<FnInitAll>(dlsym(lib, "ncclCommInitAll"));
    auto fn_dest = reinterpret_cast<FnDestroy>(dlsym(lib, "ncclCommDestroy"));
    auto fn_ar = reinterpret_cast<FnAllReduce>(dlsym(lib, "ncclAllReduce"));
    auto fn_bc = reinterpret_cast<FnBroadcast>(dlsym(lib, "ncclBroadcast"));
    auto fn_gs = reinterpret_cast<FnGroupStart>(dlsym(lib, "ncclGroupStart"));
    auto fn_ge = reinterpret_cast<FnGroupEnd>(dlsym(lib, "ncclGroupEnd"));
    int nver = 0;
    fn_ver(&nver);
    int devs[kN] = {0, 1, 2, 3};
    ncclComm_t comms[kN]{};
    if (fn_init(comms, kN, devs) != 0) {
        std::fprintf(stderr, "ncclCommInitAll failed\n");
        return 1;
    }

    auto bench_nccl_ar = [&](const char* tag, std::size_t elems, int dtype, std::size_t esz) {
        auto launch = [&]() {
            fn_gs();
            for (int r = 0; r < kN; ++r) {
                fn_ar(d_buf[r], d_buf[r], elems, dtype, kNcclSum, comms[r], st[r]);
            }
            fn_ge();
        };
        for (int it = 0; it < 3; ++it) launch();
        sync_all(kN, st);
        double ts = now_ms();
        for (int it = 0; it < kIters; ++it) launch();
        sync_all(kN, st);
        double ms = (now_ms() - ts) / kIters;
        double sz = static_cast<double>(elems) * static_cast<double>(esz);
        double bbw = (2.0 * (kN - 1.0) / kN * sz / 1e9) / (ms / 1e3);
        std::printf("NCCL_%s (ver=%d, %.2f MB): %.3f ms | algbw=%.2f GB/s | busbw=%.2f GB/s\n", tag,
                    nver, sz / 1e6, ms, (sz / 1e9) / (ms / 1e3), bbw);
    };
    bench_nccl_ar("ALLREDUCE_F32_FULL", kElems, kNcclF32, 4U);
    bench_nccl_ar("ALLREDUCE_F32_BKT22M", kElems / 5U, kNcclF32, 4U);
    bench_nccl_ar("ALLREDUCE_BF16_FULL", kElems, kNcclBf16, 2U);

    // 7-bucket sequential NCCL AllReduce matching exact Hydra3 v7.1 split-backward launch pattern
    const std::size_t bkts[7] = {
        kElems / 5U, kElems / 5U, kElems / 5U, kElems / 5U,
        kElems / 10U, kElems / 10U - 64000U, 64000U};
    auto launch_7b = [&]() {
        std::size_t off = 0;
        for (int b = 0; b < 7; ++b) {
            fn_gs();
            for (int r = 0; r < kN; ++r) {
                fn_ar(d_buf[r] + off, d_buf[r] + off, bkts[b], kNcclF32, kNcclSum, comms[r], st[r]);
            }
            fn_ge();
            off += bkts[b];
        }
    };
    for (int it = 0; it < 3; ++it) launch_7b();
    sync_all(kN, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) launch_7b();
    sync_all(kN, st);
    double ms7 = (now_ms() - t0) / kIters;
    std::printf("NCCL_ALLREDUCE_F32_7BUCKETS (%.2f MB): %.3f ms | busbw=%.2f GB/s\n", kBytes / 1e6,
                ms7, (bus_bytes / 1e9) / (ms7 / 1e3));

    auto launch_bc = [&]() {
        fn_gs();
        for (int r = 0; r < kN; ++r) {
            fn_bc(d_buf[r], d_buf[r], kElems, kNcclF32, 0, comms[r], st[r]);
        }
        fn_ge();
    };
    for (int it = 0; it < 3; ++it) launch_bc();
    sync_all(kN, st);
    t0 = now_ms();
    for (int it = 0; it < kIters; ++it) launch_bc();
    sync_all(kN, st);
    double bc_ms = (now_ms() - t0) / kIters;
    std::printf("NCCL_BROADCAST_F32 (%.2f MB): %.3f ms | bw=%.2f GB/s\n", kBytes / 1e6, bc_ms,
                (kBytes / 1e9) / (bc_ms / 1e3));

    for (int r = 0; r < kN; ++r) {
        CK(cudaSetDevice(r));
        fn_dest(comms[r]);
        for (int k = 0; k < 2 * kN; ++k) CK(cudaEventDestroy(ev_tx[r][k]));
        for (int k = 0; k < kN; ++k) CK(cudaEventDestroy(ev_add[r][k]));
        CK(cudaStreamDestroy(st[r]));
        CK(cudaFree(d_tmp[r]));
        CK(cudaFree(d_buf[r]));
    }
    dlclose(lib);
    return dma_ok ? 0 : 1;
}
