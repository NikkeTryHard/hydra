#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ U64 bnet_tr_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

struct BNetCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* ev_lens = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc_and_maxev = nullptr;  // [2]: [0]=total_cands, [1]=max_evlen
    int games = 0;
    U32 cap_cands = 0U;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_tr_compact_desc_kernel(BNetCompactArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        base = (lc > 0U) ? atomicAdd(&a.d_tc_and_maxev[0], lc) : 0U;
        if (a.ev_lens != nullptr) {
            const int ev = a.ev_lens[g];
            if (ev > 0) {
                atomicMax(&a.d_tc_and_maxev[1], static_cast<U32>(ev));
            }
        }
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
        prefix += c[p];
    }
}

// Actor action sampler with Ataraxos OOD uniform-legal perturbation (`ood_eps`).
struct BNetOodSampleArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    std::int32_t* actions_out = nullptr;
    int games = 0;
    float inv_temp = 1.0F;
    float ood_eps = 0.12F;
    U64 rng_seed = 0ULL;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_tr_ood_sample_kernel(BNetOodSampleArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int n = static_cast<int>(a.lc[g]);
    if (n <= 0) {
        a.actions_out[g] = 0;
        return;
    }
    const U32 off = a.offsets[g];
    const float* lg = a.logits + off;
    U64 st = bnet_tr_sm64(a.rng_seed ^ (static_cast<U64>(g) * 0x9E3779B97F4A7C15ULL));
    const float u_ood = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F);
    int chosen = 0;
    if (u_ood < a.ood_eps) {
        st = bnet_tr_sm64(st);
        chosen = static_cast<int>(st % static_cast<U64>(n));
    } else if (a.inv_temp <= 0.0F) {
        float best = lg[0];
        for (int i = 1; i < n; ++i) {
            if (lg[i] > best) {
                best = lg[i];
                chosen = i;
            }
        }
    } else {
        float mx = lg[0] * a.inv_temp;
        for (int i = 1; i < n; ++i) {
            mx = fmaxf(mx, lg[i] * a.inv_temp);
        }
        float sum = 0.0F;
        for (int i = 0; i < n; ++i) {
            sum += __expf(lg[i] * a.inv_temp - mx);
        }
        st = bnet_tr_sm64(st);
        float u = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F) * sum;
        float acc = 0.0F;
        chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            acc += __expf(lg[i] * a.inv_temp - mx);
            if (u <= acc) {
                chosen = i;
                break;
            }
        }
    }
    a.actions_out[g] = static_cast<std::int32_t>(
        a.desc_i8[(static_cast<Sz>(off) + static_cast<Sz>(chosen)) * 16U]
    );
}

__global__ void __launch_bounds__(32, 1) v72_bnet_tr_accum_nf_kernel(
    const U32* d_nf_flag,
    U32* d_nf_accum
) {
    if (threadIdx.x == 0U && blockIdx.x == 0U && d_nf_flag[0] != 0U) {
        d_nf_accum[0] += 1U;
    }
}

float cosine_lr_bnet(float base_lr, float min_ratio, int step, int warmup, int total) noexcept {
    if (step <= warmup && warmup > 0) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const int decay = std::max(1, total - warmup);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - warmup)) / static_cast<float>(decay));
    return base_lr * (min_ratio + (1.0F - min_ratio) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

}  // namespace

V72BNetTrainSummary run_v72_bnet_train(const V72BNetTrainConfig& cfg) {
    std::filesystem::create_directories(cfg.out_dir);

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_bnet_train: load_tables failed: " + tbl_err);
    }

    const V72ModelConfig acfg = v72_actor_config_from_name(cfg.arch);
    V72ModelParams actor;
    actor.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    if (!cfg.actor_ckpt.empty() && cfg.actor_ckpt != "__synthetic__") {
        actor.load_safetensors(cfg.actor_ckpt, false);
    }

    BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;
    bcfg.cond_dropout = cfg.cond_dropout;
    BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, cfg.seed + 37ULL);
    if (!cfg.resume_bnet.empty()) {
        bnet.load_safetensors(cfg.resume_bnet);
    }

    const int B = cfg.games;
    const Sz b = static_cast<Sz>(B);
    const U32 cap_cands = static_cast<U32>(B) * 64U;

    V72ModelWorkspace aws;
    aws.allocate(acfg, B, static_cast<int>(cap_cands), true);
    BNetV72Workspace bws;
    bws.allocate(bcfg, B);

    // Construct RAII guard before creating the stream or allocating device/pinned buffers
    // so mid-init throws never leak and stream sync runs before cudaFreeHost on unwind.
    struct Guard {
        std::uint16_t* t71 = nullptr;
        std::uint16_t* t72 = nullptr;
        std::int8_t* dd = nullptr;
        std::int8_t* dc = nullptr;
        U32* of = nullptr;
        U32* tc2 = nullptr;
        U32* ev = nullptr;
        U32* nf_acc = nullptr;
        std::uint8_t* lc = nullptr;
        std::int32_t* el = nullptr;
        std::int32_t* ac = nullptr;
        float* b1c = nullptr;
        float* b1r = nullptr;
        float* b1k = nullptr;
        U32* htc = nullptr;
        cudaStream_t st = nullptr;

        Guard() = default;
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        ~Guard() {
            if (st != nullptr) {
                (void)cudaStreamSynchronize(st);
            }
            auto f = [](void* p) {
                if (p != nullptr) {
                    (void)cudaFree(p);
                }
            };
            f(t71);
            f(t72);
            f(dd);
            f(dc);
            f(of);
            f(tc2);
            f(ev);
            f(nf_acc);
            f(lc);
            f(el);
            f(ac);
            f(b1c);
            f(b1r);
            f(b1k);
            if (htc != nullptr) {
                (void)cudaFreeHost(htc);
            }
            if (st != nullptr) {
                (void)cudaStreamDestroy(st);
            }
        }
    } guard{};

    ck(cudaStreamCreate(&guard.st), "bnet_tr stream");
    const cudaStream_t stream = guard.st;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, B, cfg.seed, false);

    // Destroyed BEFORE `batch`, ensuring all async ops submitted on `stream` complete
    // before `batch.~CudaBatch()` frees device buffers on exception unwind.
    struct BatchStreamSyncGuard {
        cudaStream_t s = nullptr;

        explicit BatchStreamSyncGuard(cudaStream_t st) noexcept : s(st) {}

        ~BatchStreamSyncGuard() {
            if (s != nullptr) {
                (void)cudaStreamSynchronize(s);
            }
        }

        BatchStreamSyncGuard(const BatchStreamSyncGuard&) = delete;
        BatchStreamSyncGuard& operator=(const BatchStreamSyncGuard&) = delete;
    } batch_sync(stream);

    U64 reset_epoch = 1ULL;
    auto make_epoch_seed = [&]() -> U64 {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(cfg.seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xB4E77201ULL)
        );
    };
    batch.reset_with_epoch_async(make_epoch_seed(), stream);

    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "bnet_tr malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "bnet_tr memset");
    };
    mal(guard.t71, b * 39U * 64U);
    mal(guard.t72, b * static_cast<Sz>(kV72PublicWireFloats));
    mal(guard.dd, b * static_cast<Sz>(kMaxActV71) * 16U);
    mal(guard.dc, static_cast<Sz>(cap_cands) * 16U);
    mal(guard.of, b);
    mal(guard.lc, b);
    mal(guard.tc2, 2U);
    mal(guard.ev, b * 72U);
    mal(guard.nf_acc, 1U);
    mal(guard.el, b);
    mal(guard.ac, b);
    mal(guard.b1c, b * 148U);
    mal(guard.b1r, b * 4U);
    mal(guard.b1k, b * 37U);
    ck(cudaMallocHost(&guard.htc, 2U * sizeof(U32)), "bnet_tr pin tc");

    std::uint16_t* const d_tok71 = guard.t71;
    std::uint16_t* const d_tok72 = guard.t72;
    std::int8_t* const d_desc_d = guard.dd;
    std::int8_t* const d_desc_c = guard.dc;
    U32* const d_offs = guard.of;
    U32* const d_tc2 = guard.tc2;
    U32* const d_ev = guard.ev;
    std::uint8_t* const d_lc = guard.lc;
    std::int32_t* const d_evl = guard.el;
    std::int32_t* const d_acts = guard.ac;
    float* const d_b1c = guard.b1c;
    float* const d_b1r = guard.b1r;
    float* const d_b1k = guard.b1k;
    U32* const h_tc2 = guard.htc;

    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
    U64 rng_tick = cfg.seed ^ static_cast<U64>(0xBEEF72ULL);
    int tick_count = 0;

    auto encode_and_actor = [&](V72ForwardOutput& fout, int& out_tc, bool need_b1) {
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_tok71;
        pv.desc_i8 = d_desc_d;
        pv.tok_v72_pub_bf16 = d_tok72;
        pv.events_u32 = acfg.enable_event_gru ? d_ev : nullptr;
        pv.event_lens = acfg.enable_event_gru ? d_evl : nullptr;
        pv.tok_v72_priv_bf16 = nullptr;
        pv.b1_cd1_4x37 = need_b1 ? d_b1c : nullptr;
        pv.b1_row_sums_4 = need_b1 ? d_b1r : nullptr;
        pv.b1_col_sums_37 = need_b1 ? d_b1k : nullptr;
        batch.encode_packet_v72_dense_async(pv, stream);

        ck(cudaMemsetAsync(d_tc2, 0, 2U * sizeof(U32), stream), "bnet_tr ztc");
        v72_bnet_tr_compact_desc_kernel<<<
            static_cast<unsigned int>((B + 3) / 4),
            128U,
            0U,
            stream>>>(
            {d_desc_d,
             acfg.enable_event_gru ? d_evl : nullptr,
             d_desc_c,
             d_offs,
             d_lc,
             d_tc2,
             B,
             cap_cands}
        );
        ck(cudaMemcpyAsync(h_tc2, d_tc2, 2U * sizeof(U32), cudaMemcpyDeviceToHost, stream),
           "bnet_tr d2h");
        ck(cudaStreamSynchronize(stream), "bnet_tr sync");
        out_tc = static_cast<int>(std::min<U32>(h_tc2[0], cap_cands));
        if (out_tc <= 0) {
            return;
        }
        const int max_ev = std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2[1]));

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = out_tc;
        fin.tokens_bf16 = reinterpret_cast<const Bf16*>(d_tok72);
        fin.desc_i8 = d_desc_c;
        fin.offsets = d_offs;
        fin.legal_count = d_lc;
        fin.events_u32 = (acfg.enable_event_gru && max_ev > 0) ? d_ev : nullptr;
        fin.event_lens = (acfg.enable_event_gru && max_ev > 0) ? d_evl : nullptr;
        fin.event_seq_len = (acfg.enable_event_gru && max_ev > 0) ? max_ev : 0;
        fin.event_stride = (acfg.enable_event_gru && max_ev > 0) ? kV72MaxEvents : 0;
        if (sm120::v72_use_sm120_opt() || gh200::v72_use_gh200_opt()) {
            fin.skip_value_head = true;
            fin.skip_belief_heads = true;
        }
        v72_model_forward(actor, aws, fin, fout, false, stream);
    };

    auto step_games = [&](const V72ForwardOutput& fout) {
        ++rng_tick;
        v72_bnet_tr_ood_sample_kernel<<<
            static_cast<unsigned int>((B + 255) / 256),
            256U,
            0U,
            stream>>>(
            {fout.action_logits, d_desc_c, d_offs, d_lc, d_acts, B, inv_tau, cfg.ood_eps, rng_tick}
        );
        batch.step_cohort_async(d_acts, stream, true);
        batch.reset_done_lanes_async(make_epoch_seed(), stream);
        ++tick_count;
    };

    // Warmup rollout to reach diverse mid-game states
    for (int w = 0; w < cfg.warmup_ticks; ++w) {
        V72ForwardOutput fout{};
        int tc = 0;
        encode_and_actor(fout, tc, false);
        if (tc <= 0) {
            batch.reset_with_epoch_async(make_epoch_seed(), stream);
            continue;
        }
        step_games(fout);
    }

    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[bnet-v72] actor=%s (%s) bnet_params=%zu games=%d steps=%d stride=%d ood_eps=%.2f "
        "drop=%.2f\n",
        cfg.actor_ckpt.c_str(),
        cfg.arch.c_str(),
        bnet.total_numel,
        B,
        cfg.steps,
        cfg.rollout_stride,
        cfg.ood_eps,
        cfg.cond_dropout
    );

    V72BNetTrainSummary summary{};
    const auto t_start = std::chrono::steady_clock::now();
    std::vector<float> win_step_ms;
    float best_nll = 1.0e9F;
    float nll_ema = 0.0F;
    std::uint64_t total_nonfinite = 0ULL;
    std::uint64_t periodic_resets = 0ULL;
    std::uint64_t empty_resets = 0ULL;

    for (int step = 1; step <= cfg.steps; ++step) {
        const auto t_step0 = std::chrono::steady_clock::now();
        if (cfg.reset_every_ticks > 0 && tick_count >= cfg.reset_every_ticks) {
            batch.reset_with_epoch_async(make_epoch_seed(), stream);
            tick_count = 0;
            ++periodic_resets;
        }
        V72ForwardOutput fout{};
        int tc = 0;
        encode_and_actor(fout, tc, true);
        if (tc <= 0) {
            batch.reset_with_epoch_async(make_epoch_seed(), stream);
            tick_count = 0;
            ++empty_resets;
            encode_and_actor(fout, tc, true);
        }

        const bool want_log =
            (step == 1 || step == cfg.steps || (cfg.log_every > 0 && (step % cfg.log_every) == 0));
        const float cur_lr =
            cosine_lr_bnet(cfg.lr, cfg.min_lr_ratio, step, cfg.warmup_steps, cfg.steps);

        BNetTrainBatch tb{};
        tb.batch = B;
        tb.enc_final_bf16 = fout.encoded_bf16;
        tb.target_counts_4x37 = d_b1c;
        tb.row_sums_4 = d_b1r;
        tb.col_sums_37 = d_b1k;
        tb.dropout_seed =
            cfg.seed ^ (static_cast<U64>(step) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
        tb.lr = cur_lr;
        tb.weight_decay = cfg.weight_decay;
        tb.step_idx = step;
        const float nll = v72_bnet_train_step(bnet, bws, tb, want_log, stream);
        // Accumulate per-step nonfinite steps on device so log_every > 1 never undercounts (V72-10).
        if (bnet.d_nonfinite != nullptr) {
            v72_bnet_tr_accum_nf_kernel<<<1U, 1U, 0U, stream>>>(bnet.d_nonfinite, guard.nf_acc);
            ck(cudaGetLastError(), "bnet_tr nf accum");
        }

        // Advance games by `rollout_stride` with OOD perturbation
        step_games(fout);
        for (int rs = 1; rs < cfg.rollout_stride; ++rs) {
            V72ForwardOutput f2{};
            int tc2 = 0;
            encode_and_actor(f2, tc2, false);
            if (tc2 <= 0) {
                batch.reset_with_epoch_async(make_epoch_seed(), stream);
                tick_count = 0;
                ++empty_resets;
                break;
            }
            step_games(f2);
        }

        summary.steps_done = step;
        summary.total_states += static_cast<U64>(B);
        if (want_log) {
            float gn_sq = 0.0F;
            U32 nf_flag = 0U;
            if (bnet.d_gnorm_sq4 != nullptr) {
                ck(cudaMemcpyAsync(
                       &gn_sq,
                       bnet.d_gnorm_sq4,
                       sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bnet d2h gn");
            }
            if (bnet.d_nonfinite != nullptr) {
                ck(cudaMemcpyAsync(
                       &nf_flag,
                       guard.nf_acc,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bnet d2h nf");
                ck(cudaMemsetAsync(guard.nf_acc, 0, sizeof(U32), stream), "bnet zero nf");
            }
            ck(cudaStreamSynchronize(stream), "bnet log sync");
            const float grad_norm = std::sqrt(std::max(0.0F, gn_sq));
            const double step_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_step0
            )
                                       .count();
            if (win_step_ms.size() >= 64U) {
                win_step_ms.erase(win_step_ms.begin());
            }
            win_step_ms.push_back(static_cast<float>(step_ms));
            std::vector<float> stmp = win_step_ms;
            std::sort(stmp.begin(), stmp.end());
            const float step_ms_p95 = stmp[std::min(
                stmp.size() - 1U,
                static_cast<Sz>(std::ceil(0.95 * static_cast<double>(stmp.size())) - 1.0)
            )];
            if (step == 1) {
                summary.first_nll = nll;
                nll_ema = nll;
            } else {
                nll_ema = 0.90F * nll_ema + 0.10F * nll;
            }
            if (std::isfinite(nll) && nll < best_nll) {
                best_nll = nll;
            }
            total_nonfinite += static_cast<std::uint64_t>(nf_flag);
            summary.last_nll = nll;
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            summary.states_per_sec =
                (sec > 1.0e-6) ? (static_cast<double>(summary.total_states) / sec) : 0.0;
            std::printf(
                "[bnet step %5d/%d] nll=%.4f best=%.4f gn=%.2f nf=%u/%llu rst=%llu/%llu "
                "lr=%.2e %.0f st/s\n",
                step,
                cfg.steps,
                nll,
                best_nll,
                grad_norm,
                nf_flag,
                static_cast<unsigned long long>(total_nonfinite),
                static_cast<unsigned long long>(empty_resets),
                static_cast<unsigned long long>(periodic_resets),
                cur_lr,
                summary.states_per_sec
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"step\":" << step << ",\"states\":" << summary.total_states
                     << ",\"nll\":" << nll << ",\"nll_ema\":" << nll_ema
                     << ",\"best_nll\":" << best_nll << ",\"grad_norm\":" << grad_norm
                     << ",\"nonfinite\":" << nf_flag << ",\"nonfinite_total\":" << total_nonfinite
                     << ",\"empty_resets\":" << empty_resets
                     << ",\"periodic_resets\":" << periodic_resets << ",\"ood_eps\":" << cfg.ood_eps
                     << ",\"cond_dropout\":" << cfg.cond_dropout << ",\"lr\":" << cur_lr
                     << ",\"step_ms\":" << step_ms << ",\"step_ms_p95\":" << step_ms_p95
                     << ",\"states_per_sec\":" << summary.states_per_sec << "}\n";
                logf.flush();
            }
        }
        if (cfg.save_every > 0 && (step % cfg.save_every) == 0) {
            ck(cudaStreamSynchronize(stream), "bnet_tr save sync");
            bnet.save_safetensors(cfg.out_dir + "/bnet.safetensors");
        }
    }

    ck(cudaStreamSynchronize(stream), "bnet_tr end sync");
    bnet.save_safetensors(cfg.out_dir + "/bnet.safetensors");
    return summary;
}

}  // namespace hydra3::v72
