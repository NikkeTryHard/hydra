#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"
#include "v72_critic_replay.cuh"
#include "v72_terminal_critic.cuh"

namespace hydra3::v72 {
bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out);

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

volatile std::sig_atomic_t g_v72_preempt_requested = 0;

extern "C" void handle_v72_rl_sigusr1(int) noexcept {
    g_v72_preempt_requested = 1;
}

struct ScopedSigusr1Guard {
    struct sigaction prev_sa{};
    bool installed = false;

    ScopedSigusr1Guard() noexcept {
        g_v72_preempt_requested = 0;
        struct sigaction sa{};
        sa.sa_handler = &handle_v72_rl_sigusr1;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        if (::sigaction(SIGUSR1, &sa, &prev_sa) == 0) {
            installed = true;
        }
    }

    ScopedSigusr1Guard(const ScopedSigusr1Guard&) = delete;
    ScopedSigusr1Guard& operator=(const ScopedSigusr1Guard&) = delete;

    ~ScopedSigusr1Guard() noexcept {
        if (installed) {
            static_cast<void>(::sigaction(SIGUSR1, &prev_sa, nullptr));
            installed = false;
        }
        g_v72_preempt_requested = 0;
    }
};

std::string resolve_critic_arch_name(const V72RlConfig& cfg) {
    if (cfg.critic_arch.empty() || cfg.critic_arch == "auto") {
        if (cfg.arch == "54m" || cfg.arch == "fast12m" || cfg.arch == "5m" ||
            cfg.arch == "5m_clean" || cfg.arch == "4m" || cfg.arch == "6m") {
            return cfg.arch;
        }
        return "14m";
    }
    return cfg.critic_arch;
}

struct ScopedCudaStream {
    cudaStream_t s = nullptr;

    ScopedCudaStream() {
        ck(cudaStreamCreate(&s), "rl stream");
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;

    ~ScopedCudaStream() {
        if (s != nullptr) {
            (void)cudaStreamDestroy(s);
            s = nullptr;
        }
    }

    [[nodiscard]] cudaStream_t get() const noexcept {
        return s;
    }
};

struct ScopedStreamSyncGuard {
    cudaStream_t s = nullptr;

    explicit ScopedStreamSyncGuard(cudaStream_t stream) noexcept : s(stream) {}

    ScopedStreamSyncGuard(const ScopedStreamSyncGuard&) = delete;
    ScopedStreamSyncGuard& operator=(const ScopedStreamSyncGuard&) = delete;

    ~ScopedStreamSyncGuard() {
        if (s != nullptr) {
            (void)cudaStreamSynchronize(s);
        }
    }
};

struct EvalEmaSaveGuard {
    V72ModelParams& actor;
    float* saved_ema = nullptr;

    EvalEmaSaveGuard(V72ModelParams& a, float* eval_ema_f32) noexcept : actor(a) {
        if (eval_ema_f32 != nullptr) {
            saved_ema = actor.ema_f32;
            actor.ema_f32 = eval_ema_f32;
        }
    }

    EvalEmaSaveGuard(const EvalEmaSaveGuard&) = delete;
    EvalEmaSaveGuard& operator=(const EvalEmaSaveGuard&) = delete;

    ~EvalEmaSaveGuard() noexcept {
        if (saved_ema != nullptr) {
            actor.ema_f32 = saved_ema;
        }
    }
};

struct DevF32Buf {
    float* ptr = nullptr;

    DevF32Buf() = default;
    DevF32Buf(const DevF32Buf&) = delete;
    DevF32Buf& operator=(const DevF32Buf&) = delete;

    void allocate_copy(const float* src, Sz numel, cudaStream_t stream) {
        release();
        if (numel == 0U || src == nullptr) {
            return;
        }
        ck(cudaMalloc(&ptr, numel * sizeof(float)), "rl eval_ema malloc");
        ck(cudaMemcpyAsync(ptr, src, numel * sizeof(float), cudaMemcpyDeviceToDevice, stream),
           "rl eval_ema init");
    }

    void release() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    ~DevF32Buf() {
        release();
    }
};

void apply_muon_recipe_cfg(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept {
    ocfg.adam_beta2 = cfg.adam_beta2;
    ocfg.cautious_mask = cfg.cautious_adamw;
    ocfg.cautious_wd = cfg.cautious_wd;
    ocfg.bf16_ns = cfg.bf16_ns;
    if constexpr (requires { ocfg.ns_mode; }) {
        if (cfg.ns_mode == "polar5" || cfg.ns_mode == "polar") {
            ocfg.ns_mode = V72NsMode::PolarExpress5;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion23") {
            ocfg.ns_mode = V72NsMode::Pion23;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else if (cfg.ns_mode == "pion32") {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = false;
            }
        } else {
            ocfg.ns_mode = V72NsMode::Pion32;
            if constexpr (requires { ocfg.per_head_pion; }) {
                ocfg.per_head_pion = true;
            }
        }
    }
    if constexpr (requires { ocfg.enable_hyperball; }) {
        ocfg.enable_hyperball = cfg.enable_hyperball;
    }
    ocfg.event_gru_dw_lr_mult = cfg.event_gru_dw_lr_mult;
}

double edm2_sigma_rel_to_gamma_rl(double sigma_rel) {
    if (!std::isfinite(sigma_rel) || !(sigma_rel > 0.0)) {
        throw std::invalid_argument("v72 rl edm2 sigma_rel must be finite and > 0");
    }
    const double target = sigma_rel * sigma_rel;
    if (target >= (1.0 / 12.0)) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0e6;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double val = (mid + 1.0) / (((mid + 2.0) * (mid + 2.0)) * (mid + 3.0));
        if (val > target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

float edm2_power_ema_beta_rl(int step, double gamma) noexcept {
    const int t = std::max(1, step);
    if (t <= 1) {
        return 0.0F;
    }
    return static_cast<float>(std::pow(1.0 - 1.0 / static_cast<double>(t), gamma + 1.0));
}

std::string edm2_key_for_sigma_rl(float sigma) {
    const double s = static_cast<double>(sigma);
    constexpr double kMaxSigmaRel = 0.2886751345948129;
    if (!std::isfinite(s) || !(s > 0.0) || !(s < kMaxSigmaRel)) {
        throw std::invalid_argument(
            "v72 rl edm2 sigma_rel must be finite and in (0, sqrt(1/12)), got " + std::to_string(s)
        );
    }
    const double scaled = s * 100.0;
    const double rounded = std::round(scaled);
    char buf[32];
    if (std::fabs(scaled - rounded) < 1.0e-6) {
        std::snprintf(buf, sizeof(buf), "edm2_%03d", static_cast<int>(rounded));
        return std::string(buf);
    }
    std::snprintf(buf, sizeof(buf), "%.4f", s);
    std::string raw(buf);
    while (!raw.empty() && raw.back() == '0') {
        raw.pop_back();
    }
    std::string out = "edm2_";
    for (char ch : raw) {
        if (ch != '.') {
            out.push_back(ch);
        }
    }
    return out;
}

float v73_new_layer_lr_mult_for_gen_rl(int gen, float base_mult, int warmup_gens = 320) noexcept {
    if (std::fabs(base_mult - 1.0F) <= 1.0e-7F) {
        return 1.0F;
    }
    if (warmup_gens <= 0) {
        return base_mult;
    }
    if (gen > warmup_gens) {
        return 1.0F;
    }
    const float frac = std::min(
        1.0F,
        static_cast<float>(std::max(0, gen - 1)) / static_cast<float>(std::max(1, warmup_gens))
    );
    return base_mult + frac * (1.0F - base_mult);
}

float rl_scheduled_lr(
    float base_lr,
    float min_ratio,
    int rl_gen,
    int warmup_gens,
    int total_rl_gens
) noexcept;

float rl_scheduled_lr_wsd(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac
) noexcept {
    if (wsd_stable_frac <= 0.0F) {
        return rl_scheduled_lr(base_lr, min_ratio, step, warmup, total);
    }
    if (warmup > 0 && step <= warmup) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    const int eff_span = std::max(1, total - warmup);
    const float sf = std::clamp(wsd_stable_frac, 0.0F, 1.0F);
    const int decay_start = warmup +
        static_cast<int>(std::llround(static_cast<double>(sf) * static_cast<double>(eff_span)));
    if (step <= decay_start) {
        return base_lr;
    }
    const int decay_len = std::max(1, total - decay_start);
    const float tau_d =
        std::min(1.0F, static_cast<float>(step - decay_start) / static_cast<float>(decay_len));
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * tau_d)));
}

V72ModelConfig make_rl_actor_cfg(const V72RlConfig& cfg) {
    V72ModelConfig c = v72_actor_config_from_name(cfg.arch);
    if (cfg.wire_version >= 7) {
        c.wire_version = cfg.wire_version;
    }
    if (cfg.max_events > 0) {
        c.max_events = cfg.max_events;
    } else if (c.is_v73_wire() && c.max_events < kV73MaxEvents) {
        c.max_events = kV73MaxEvents;
    }
    c.directed_graph_bias = cfg.directed_graph_bias;
    c.enable_s3_equiv = cfg.enable_s3_equiv;
    c.enable_cand_direct = cfg.enable_cand_direct && c.is_v73_wire();
    c.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    if (cfg.actor_qpub_rank4_weight > 0.0F && !cfg.dist_q_rank4) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: actor_qpub_rank4_weight > 0 requires --dist-q-rank4"
        );
    }
    c.enable_actor_q_pub_rank4 = (cfg.actor_qpub_rank4_weight > 0.0F);
    c.enable_reading_heads = (cfg.reading_target_weight > 0.0F) || (cfg.reading_target_end > 0.0F);
    return c;
}

V72ModelConfig make_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg) {
    V72ModelConfig q = v72_privq_config_from_names(cfg.critic_arch, cfg.arch);
    q.enable_dist_q_rank4 = cfg.dist_q_rank4;
    q.privq_factorization_a = cfg.privq_factorization_a;
    if (acfg.is_v73_wire()) {
        q.wire_version = acfg.wire_version;
    }
    q.max_events = acfg.effective_max_events();
    q.directed_graph_bias = cfg.directed_graph_bias;
    q.enable_s3_equiv = cfg.enable_s3_equiv;
    q.enable_cand_direct = false;
    q.enable_cand_target = false;
    q.enable_reading_heads = false;
    return q;
}

void update_tether_eb_cstar(
    const float h_stats8[8],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept {
    for (int k = 0; k < 4; ++k) {
        const double num = static_cast<double>(h_stats8[k]);
        const double den = static_cast<double>(h_stats8[4 + k]);
        if (den > 1.0e-12) {
            if (!has_ema[k]) {
                ema_num[k] = num;
                ema_den[k] = den;
                has_ema[k] = true;
            } else {
                ema_num[k] = 0.85 * ema_num[k] + 0.15 * num;
                ema_den[k] = 0.85 * ema_den[k] + 0.15 * den;
            }
        }
    }
    double tot_num = 0.0;
    double tot_den = 0.0;
    int active_k = 0;
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            tot_num += ema_num[k];
            tot_den += ema_den[k];
            ++active_k;
        }
    }
    if (active_k == 0 || tot_den <= 1.0e-12) {
        return;
    }
    const double c_pool = std::clamp(tot_num / tot_den, 0.0, 1.0);
    const double d0 = 0.05 * (tot_den / static_cast<double>(active_k));
    for (int k = 0; k < 4; ++k) {
        if (has_ema[k] && ema_den[k] > 1.0e-12) {
            const double c_eb = (ema_num[k] + d0 * c_pool) / (ema_den[k] + d0);
            cstar_cat[k] = std::clamp(static_cast<float>(c_eb), 0.0F, 1.0F);
        } else {
            cstar_cat[k] = static_cast<float>(c_pool);
        }
    }
}

bool wait_for_mid_eval_handshake(
    const std::string& out_dir,
    int gen,
    V72ModelParams& actor,
    V72ModelParams& privq,
    float* eval_ema_f32,
    const std::map<std::string, std::string>& actor_ema_meta,
    const std::map<std::string, std::string>& actor_eval_ema_meta,
    const std::map<std::string, std::string>& privq_ema_meta,
    cudaStream_t stream,
    std::chrono::steady_clock::time_point& t_start
) {
    const auto pause_t0 = std::chrono::steady_clock::now();
    ck(cudaStreamSynchronize(stream), "sync rl mid-eval");
    const std::filesystem::path eval_dir = std::filesystem::path(out_dir) / "evals";
    std::filesystem::create_directories(eval_dir);
    char tag_buf[32];
    std::snprintf(tag_buf, sizeof(tag_buf), "gen%04d", gen);
    const std::string tag(tag_buf);
    const std::string ckpt = out_dir + "/actor.ema." + tag + ".safetensors";
    actor.save_safetensors(ckpt, true, &actor_ema_meta);
    std::string eval_ckpt = ckpt;
    if (eval_ema_f32 != nullptr) {
        eval_ckpt = out_dir + "/actor.eval_ema." + tag + ".safetensors";
        EvalEmaSaveGuard ema_guard(actor, eval_ema_f32);
        actor.save_safetensors(eval_ckpt, true, &actor_eval_ema_meta);
    }
    const std::string privq_ckpt = out_dir + "/privq.ema." + tag + ".safetensors";
    privq.save_safetensors(privq_ckpt, true, &privq_ema_meta);
    if (g_v72_preempt_requested != 0) {
        t_start += std::chrono::steady_clock::now() - pause_t0;
        std::printf(
            "[ppo-v72 mid-eval] SIGUSR1 received before eval request at gen %d; aborting wait for "
            "preemption flush.\n",
            gen
        );
        std::fflush(stdout);
        return false;
    }
    const std::filesystem::path done_path = eval_dir / (".eval_done_" + tag);
    const std::filesystem::path fail_path = eval_dir / (".eval_fail_" + tag);
    const std::filesystem::path req_tmp = eval_dir / (".eval_req_" + tag + ".tmp");
    const std::filesystem::path req_path = eval_dir / (".eval_req_" + tag);
    std::error_code ec;
    std::filesystem::remove(done_path, ec);
    std::filesystem::remove(fail_path, ec);
    {
        std::ofstream reqf(req_tmp, std::ios::trunc);
        reqf << gen << "\n" << eval_ckpt << "\n";
        reqf.flush();
    }
    std::filesystem::rename(req_tmp, req_path);
    std::printf("[ppo-v72 mid-eval] paused at gen %d waiting for %s\n", gen, done_path.c_str());
    std::fflush(stdout);
    while (!std::filesystem::exists(done_path)) {
        if (g_v72_preempt_requested != 0) {
            const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
            t_start += pause_dur;
            const double pause_sec = std::chrono::duration<double>(pause_dur).count();
            std::printf(
                "[ppo-v72 mid-eval] SIGUSR1 received while waiting for %s after %.1fs; aborting "
                "wait for preemption flush.\n",
                done_path.c_str(),
                pause_sec
            );
            std::fflush(stdout);
            return false;
        }
        if (std::filesystem::exists(fail_path)) {
            throw std::runtime_error("ppo-v72 mid-eval failed at " + tag);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
    t_start += pause_dur;
    const double pause_sec = std::chrono::duration<double>(pause_dur).count();
    std::printf("[ppo-v72 mid-eval] resumed gen %d after %.1fs\n", gen, pause_sec);
    std::fflush(stdout);
    return (g_v72_preempt_requested == 0);
}

struct CompactDescArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc2 = nullptr;  // [2] {total_cands, max_evlen}
    int games = 0;
    U32 cap_cands = 0U;
    const std::uint16_t* dense_cand_feat = nullptr;  // optional [games, 125, 16] BF16 (wire v7)
    std::uint16_t* compact_cand_feat = nullptr;  // optional [cap_cands, 16] BF16 (wire v7)
};

__global__ void __launch_bounds__(128, 6) v72_rl_compact_desc_kernel(CompactDescArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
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
        if (a.event_lens != nullptr) {
            const int ev = a.event_lens[g];
            if (ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<U32>(ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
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
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                const auto* src_cf = reinterpret_cast<const uint4*>(
                    a.dense_cand_feat +
                    (static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) + static_cast<Sz>(act)) *
                        static_cast<Sz>(kV73CandFeatCols)
                );
                auto* dst_cf = reinterpret_cast<uint4*>(
                    a.compact_cand_feat + static_cast<Sz>(idx) * static_cast<Sz>(kV73CandFeatCols)
                );
                dst_cf[0] = src_cf[0];
                dst_cf[1] = src_cf[1];
            }
        }
        prefix += c[p];
    }
}

struct RlCandTargetArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const float* hlgauss_tgt = nullptr;
    const float* hlgauss_mask = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_rl_scatter_cand_target_kernel(RlCandTargetArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.batch) {
        return;
    }
    if (a.hero_mask != nullptr && a.hero_mask[g] == 0U) {
        return;
    }
    const float m = a.hlgauss_mask[g];
    if (!(m > 0.0F)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    if (lc <= 0 || ch < 0 || ch >= lc) {
        return;
    }
    const U32 c = a.offsets[g] + static_cast<U32>(ch);
    const float h = a.hlgauss_tgt[g];
    a.cand_target_mask_out[c] = m;
    float* dst = a.cand_target_out + static_cast<Sz>(c) * static_cast<Sz>(kV73CandTargetDim);
    dst[0] = (h >= 1000.0F) ? 1.0F : 0.0F;
    dst[1] = (h >= 3900.0F) ? 1.0F : 0.0F;
    dst[2] = (h <= -2000.0F) ? 1.0F : 0.0F;
    dst[3] = fminf(3.0F, fmaxf(-3.0F, h * (1.0F / 8000.0F)));
}

__global__ void __launch_bounds__(256, 4) v72_rl_unpack_b2_kernel(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(games) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    b2_wait_out[idx] = (((b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    b2_danger_out[idx] = (((b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

struct RewardDelta4Args {
    const mahcu::LaneRolloutMeta* pre = nullptr;
    const mahcu::LaneRolloutMeta* post = nullptr;
    const float* lane_lambda = nullptr;  // optional [B] Stage-2C multi-lambda
    std::uint8_t* actor_seat_out = nullptr;  // [B] acting seat 0..3
    std::uint8_t* valid_out = nullptr;  // [B] 1 iff pre.done == 0
    float* rewards4_out = nullptr;  // [B, 4] all 4 seats' score-shaping or terminal uma
    float* ds4_pts_out = nullptr;  // [B, 4] all 4 seats' raw point delta (scores * 100)
    std::uint8_t* term_done_out = nullptr;  // [B] 1 iff match terminated on this step
    std::uint8_t* kyoku_done_out = nullptr;  // [B] 1 iff kyoku ended on this step
    std::uint8_t* term_rank4_abs_out = nullptr;  // [B, 4] abs-seat terminal rank 0..3
    U32* game_stats4_out = nullptr;  // optional [4] {hanchans, kyokus, ron_dealins, tsumo_wins}
    int games = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
    std::uint8_t* round_id_out =
        nullptr;  // optional [B] pre-step round idx (0..3 E, 4..6 S, 7+ S4)
};

__device__ __forceinline__ int seat_rank_of(
    const mahcu::LaneRolloutMeta& m,
    int target_seat
) noexcept {
    const int s_t = m.scores[target_seat];
    const int w_t = static_cast<int>(m.init_wind[target_seat]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p == target_seat) {
            continue;
        }
        if (m.scores[p] > s_t || (m.scores[p] == s_t && static_cast<int>(m.init_wind[p]) < w_t)) {
            ++rk;
        }
    }
    return rk;
}

__global__ void __launch_bounds__(256, 4) v72_rl_reward_delta4_kernel(RewardDelta4Args a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const mahcu::LaneRolloutMeta& mp = a.pre[g];
    const mahcu::LaneRolloutMeta& mn = a.post[g];
    const int actor = static_cast<int>(mp.current_player) & 3;
    const bool valid = (mp.done == 0U);
    a.actor_seat_out[g] = static_cast<std::uint8_t>(actor);
    a.valid_out[g] = valid ? 1U : 0U;
    if (a.round_id_out != nullptr) {
        a.round_id_out[g] = static_cast<std::uint8_t>(mp.round >= 0 ? mp.round : 0);
    }

    const Sz base4 = static_cast<Sz>(g) * 4U;
    if (!valid) {
        a.term_done_out[g] = 0U;
        a.kyoku_done_out[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.ds4_pts_out[base4 + static_cast<Sz>(p)] = 0.0F;
            a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = 0U;
        }
        return;
    }

    const bool term = (mn.done != 0U);
    const bool kyoku_end =
        term || (mn.round != mp.round) || (mn.honba != mp.honba) || (mn.live_wall > mp.live_wall);
    a.term_done_out[g] = term ? 1U : 0U;
    a.kyoku_done_out[g] = kyoku_end ? 1U : 0U;

    const bool has_lane_lam = (a.lane_lambda != nullptr);
    const float lam = has_lane_lam ? a.lane_lambda[g] : a.uma_lambda;
    const V72PayoffVec pv = has_lane_lam ? V72PayoffVec{{1.0F, 0.5F, 0.0F, -(lam / 6.0F)}}
                                         : v72_payoff_vec(a.utility_mode, lam);
    int n_pos = 0;
    int n_neg = 0;
    float max_gain = 0.0F;
    for (int p = 0; p < 4; ++p) {
        // MahCu stores scores in hundreds of points (kStartingScore = 250 -> 25,000 pts).
        const float ds_pts = static_cast<float>(mn.scores[p] - mp.scores[p]) * kV72ScoreUnitPts;
        a.ds4_pts_out[base4 + static_cast<Sz>(p)] = ds_pts;
        if (ds_pts > 0.0F) {
            ++n_pos;
            max_gain = fmaxf(max_gain, ds_pts);
        } else if (ds_pts < 0.0F) {
            ++n_neg;
        }
        const int rk = seat_rank_of(mn, p);
        a.term_rank4_abs_out[base4 + static_cast<Sz>(p)] = static_cast<std::uint8_t>(rk);
        if (term) {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = pv.u[rk];
        } else {
            a.rewards4_out[base4 + static_cast<Sz>(p)] = (a.score_shaping_weight != 0.0F)
                ? (ds_pts * (1.0F / 25000.0F) * a.score_shaping_weight)
                : 0.0F;
        }
    }
    if (a.game_stats4_out != nullptr && kyoku_end) {
        atomicAdd(&a.game_stats4_out[1], 1U);
        if (term) {
            atomicAdd(&a.game_stats4_out[0], 1U);
        }
        if (n_neg == 1 && n_pos >= 1 && max_gain >= 1000.0F &&
            !(n_pos == 3 && max_gain == 1000.0F)) {
            atomicAdd(&a.game_stats4_out[2], 1U);
        } else if (n_pos == 1 && n_neg == 3 && max_gain != 3000.0F) {
            atomicAdd(&a.game_stats4_out[3], 1U);
        }
    }
}

// Fork audit kernels & launch_v72_extract_cur_player live in v72_rl_ops.cu (shared with DDP).

// Stage-2C: Stamps discrete multi-lambda conditioning into Match token (row 38, cols 81..86)
// matching mahcu/include/mahcu/token_wire_v72.hpp bit-for-bit.
struct StampLambdaArgs {
    std::uint16_t* tok_pub = nullptr;  // optional [games, 39, 128]
    std::uint16_t* tok_priv = nullptr;  // optional [games, 39, 144]
    const std::uint8_t* lane_lid = nullptr;  // [B] in 0..4
    const float* lane_lambda = nullptr;  // [B] in {2.5, 7.4, 8.5, 10.0, 12.0}
    int games = 0;  // B (or 2*num_forks for counterfactual fork obs)
    const int* fork_src_lane =
        nullptr;  // optional [num_forks] source lane index in [0..src_games-1]
    int num_forks = 0;  // >0 when stamping paired counterfactual fork obs
    int src_games = 0;  // source B bounds check for fork_src_lane
};

__global__ void __launch_bounds__(256, 4) v72_rl_stamp_lambda_kernel(StampLambdaArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    int src_g = g;
    if (a.fork_src_lane != nullptr) {
        const int fi = (g < a.num_forks) ? g : (g - a.num_forks);
        src_g = a.fork_src_lane[fi];
        if (src_g < 0 || src_g >= a.src_games) {
            return;
        }
    }
    const int raw_lid = static_cast<int>(a.lane_lid[src_g]);
    const int lid = (raw_lid < 0) ? 0 : ((raw_lid > 4) ? 4 : raw_lid);
    const float lnorm = fminf(1.5F, fmaxf(0.0F, a.lane_lambda[src_g] * (1.0F / 12.0F)));
    const std::uint16_t one_u16 = __bfloat16_as_ushort(__float2bfloat16(1.0F));
    const std::uint16_t zero_u16 = __bfloat16_as_ushort(__float2bfloat16(0.0F));
    const std::uint16_t val_u16 = __bfloat16_as_ushort(__float2bfloat16(lnorm));

    // Zero-all then indexed store avoids nvcc/ptxas 12.9 sm_90a VIMNMX.RELU predicate clobber.
    if (a.tok_pub != nullptr) {
        std::uint16_t* r_pub = a.tok_pub +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PublicWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_pub[81 + i] = zero_u16;
        }
        r_pub[81 + lid] = one_u16;
        r_pub[86] = val_u16;
    }
    if (a.tok_priv != nullptr) {
        std::uint16_t* r_priv = a.tok_priv +
            (static_cast<Sz>(g) * static_cast<Sz>(kV72SeqLen) + 38U) *
                static_cast<Sz>(kV72PrivWireWidth);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r_priv[81 + i] = zero_u16;
        }
        r_priv[81 + lid] = one_u16;
        r_priv[86] = val_u16;
    }
}

struct RlLeagueMergeSliceArgs {
    RlLeagueMergeArgs base{};
    const U32* opp_offsets_opt = nullptr;  // [B - slice_start] when trailing-slice league active
    int slice_start = 0;  // leading [0 .. slice_start - 1] lanes are guaranteed 4x-self (255)
};

// Phase-4 Heterogeneous Per-Seat League: merges seat-specific executed opponent actions,
// candidate indices, and behavior log-probabilities, and marks live-actor hero turns.
__global__ void __launch_bounds__(256, 4) v72_rl_league_merge_kernel(RlLeagueMergeSliceArgs ka) {
    const RlLeagueMergeArgs& a = ka.base;
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    if (g < ka.slice_start) {
        if (a.pass_idx == 0) {
            if (a.hero_mask_out != nullptr) {
                a.hero_mask_out[g] = 1U;
            }
            if (a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
                a.beh_logp_io != a.actor_logp) {
                for (int k = 0; k < lc; ++k) {
                    a.beh_logp_io[off + static_cast<U32>(k)] =
                        a.actor_logp[off + static_cast<U32>(k)];
                }
            }
        }
        return;
    }
    const int cur = static_cast<int>(a.meta_pre[g].current_player) & 3;
    const int hero = g & 3;
    const int seat_m = (cur == hero)
        ? 255
        : static_cast<int>(a.opp_seat_model[static_cast<Sz>(g) * 4U + static_cast<Sz>(cur)]);
    if (a.pass_idx == 0) {
        if (a.hero_mask_out != nullptr) {
            a.hero_mask_out[g] = (seat_m == 255) ? 1U : 0U;
        }
        if (seat_m == 255 && a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
            a.beh_logp_io != a.actor_logp) {
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] = a.actor_logp[off + static_cast<U32>(k)];
            }
        }
    }
    if (seat_m == a.model_idx) {
        const int sg = g - ka.slice_start;
        if (a.actions_io != nullptr && a.opp_actions != nullptr) {
            a.actions_io[g] = a.opp_actions[sg];
        }
        if (a.chosen_idx_io != nullptr && a.opp_chosen_idx != nullptr) {
            a.chosen_idx_io[g] = a.opp_chosen_idx[sg];
        }
        if (a.beh_logp_io != nullptr && a.opp_logp != nullptr) {
            const U32 opp_off = (ka.opp_offsets_opt != nullptr) ? ka.opp_offsets_opt[sg] : off;
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] =
                    a.opp_logp[opp_off + static_cast<U32>(k)];
            }
        }
    }
}

void launch_v72_rl_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
) {
    if (a.games <= 0) {
        return;
    }
    v72_rl_league_merge_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>({a, opp_offsets_opt, slice_start});
    ck(cudaGetLastError(), "v72_rl_league_merge");
}

V72ForwardInput make_league_slice_fwd_input(
    const V72ForwardInput& fin_a,
    int slice_start,
    int slice_len,
    int tc_opp,
    Sz ev_s,
    const std::int8_t* opp_desc_c,
    const std::uint16_t* opp_cand_feat_c,
    const U32* opp_offsets,
    bool actor_is_v73
) noexcept {
    V72ForwardInput fin_opp = fin_a;
    const Sz s0 = static_cast<Sz>(slice_start);
    fin_opp.batch = slice_len;
    fin_opp.total_cands = tc_opp;
    fin_opp.tokens_bf16 = fin_a.tokens_bf16 + s0 * static_cast<Sz>(kV72PublicWireFloats);
    if (fin_a.tok_ext_bf16 != nullptr) {
        fin_opp.tok_ext_bf16 =
            fin_a.tok_ext_bf16 + s0 * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    }
    if (fin_a.events_u32 != nullptr) {
        fin_opp.events_u32 = fin_a.events_u32 + s0 * ev_s;
    }
    if (fin_a.event_lens != nullptr) {
        fin_opp.event_lens = fin_a.event_lens + s0;
    }
    if (fin_a.cd1_row_sums_4 != nullptr) {
        fin_opp.cd1_row_sums_4 = fin_a.cd1_row_sums_4 + s0 * 4U;
    }
    if (fin_a.cd1_col_sums_37 != nullptr) {
        fin_opp.cd1_col_sums_37 = fin_a.cd1_col_sums_37 + s0 * 37U;
    }
    fin_opp.desc_i8 = opp_desc_c;
    fin_opp.cand_feat_bf16 = (actor_is_v73 && opp_cand_feat_c != nullptr)
        ? reinterpret_cast<const Bf16*>(opp_cand_feat_c)
        : nullptr;
    fin_opp.offsets = opp_offsets;
    fin_opp.legal_count = fin_a.legal_count + s0;
    fin_opp.skip_value_head = true;
    fin_opp.skip_belief_heads = true;
    fin_opp.skip_q_pub_head = true;
    return fin_opp;
}

struct MaskNonHeroArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* d_logits_io = nullptr;
    int games = 0;
};

__global__ void __launch_bounds__(256, 4) v72_rl_mask_nonhero_dlogits_kernel(MaskNonHeroArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games || a.hero_mask[g] != 0U) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    for (int k = 0; k < lc; ++k) {
        a.d_logits_io[off + static_cast<U32>(k)] = 0.0F;
    }
}

__device__ __forceinline__ double rl_warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

struct RlCstarOppArgs {
    const float* adv_raw = nullptr;
    const float* opp_cv_unit = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* hero_mask_opt = nullptr;
    double* stats5_out = nullptr;
    int n = 0;
};

__global__ void __launch_bounds__(256, 4) v72_rl_cstar_opp_stats_kernel(RlCstarOppArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sx = 0.0;
    double sz = 0.0;
    double sxz = 0.0;
    double sz2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const double x = static_cast<double>(a.adv_raw[i]);
        const double z = static_cast<double>(a.opp_cv_unit[i]);
        sx += x;
        sz += z;
        sxz += x * z;
        sz2 += z * z;
        cnt += 1.0;
    }
    sx = rl_warp_sum_f64(sx);
    sz = rl_warp_sum_f64(sz);
    sxz = rl_warp_sum_f64(sxz);
    sz2 = rl_warp_sum_f64(sz2);
    cnt = rl_warp_sum_f64(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sx;
        sh[1][w] = sz;
        sh[2][w] = sxz;
        sh[3][w] = sz2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats5_out + tid, tot);
        }
    }
}

// Per-stage (East: round < 4, South: 4..6, S4+: round >= 7) critic EV & bias accumulator
// launched with grid=(blocks_x, 3, 1), block=256 (STACK: 0, zero extra syncs).
struct RlStageCriticEvArgs {
    const float* pred_v = nullptr;
    const float* target_ret = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* round_id = nullptr;
    double* stats15_out = nullptr;  // [3, 5] {sy, sy2, se, se2, cnt}
    int n = 0;
    const std::uint8_t* hero_mask_opt = nullptr;
};

__global__ void __launch_bounds__(256, 4) v72_rl_stage_critic_ev_kernel(RlStageCriticEvArgs a) {
    const int phase = static_cast<int>(blockIdx.y);
    if (phase < 0 || phase >= 3) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sy = 0.0;
    double sy2 = 0.0;
    double se = 0.0;
    double se2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const int rid = static_cast<int>(a.round_id[i]);
        const int st = (rid < 4) ? 0 : ((rid < 7) ? 1 : 2);
        if (st != phase) {
            continue;
        }
        const double y = static_cast<double>(a.target_ret[i]);
        const double e = static_cast<double>(a.pred_v[i]) - y;
        sy += y;
        sy2 += y * y;
        se += e;
        se2 += e * e;
        cnt += 1.0;
    }
    sy = rl_warp_sum_f64(sy);
    sy2 = rl_warp_sum_f64(sy2);
    se = rl_warp_sum_f64(se);
    se2 = rl_warp_sum_f64(se2);
    cnt = rl_warp_sum_f64(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sy;
        sh[1][w] = sy2;
        sh[2][w] = se;
        sh[3][w] = se2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats15_out + static_cast<Sz>(phase) * 5U + static_cast<Sz>(tid), tot);
        }
    }
}

// 4-category policy entropy accumulator (0=disc, 1=riichi, 2=meld, 3=other) over rollout old_logp
// (1 warp per decision, STACK: 0, runs once per logged gen).
struct RlCatEntArgs {
    const float* old_logp = nullptr;  // [T, cap_cands]
    const U32* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* cat_win = nullptr;  // [T, B]
    const std::uint8_t* valid_step = nullptr;  // [T, B]
    const std::uint8_t* hero_mask = nullptr;  // optional [T, B]
    double* out8 = nullptr;  // [8] {sum_ent[0..3], cnt[0..3]}
    int horizon = 0;
    int games = 0;
    U32 cap_cands = 0U;
};

__global__ void __launch_bounds__(128, 6) v72_rl_cat_entropy_kernel(RlCatEntArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_tb = a.horizon * a.games;
    if (idx >= n_tb) {
        return;
    }
    if ((a.valid_step != nullptr && a.valid_step[idx] == 0U) ||
        (a.hero_mask != nullptr && a.hero_mask[idx] == 0U)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[idx]);
    if (lc <= 1) {
        return;
    }
    const int t = idx / a.games;
    const Sz lp_base =
        static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[idx]);
    float ent = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float lp = a.old_logp[lp_base + static_cast<Sz>(k)];
        const float p = expf(lp);
        if (p > 0.0F) {
            ent -= p * lp;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ent += __shfl_xor_sync(kFullMask, ent, off);
    }
    if (lane == 0) {
        const int cat = static_cast<int>(a.cat_win[idx] & 3U);
        atomicAdd(a.out8 + cat, static_cast<double>(ent));
        atomicAdd(a.out8 + 4 + cat, 1.0);
    }
}

// Event-GRU weight L2 norm canary matching TPU's event_gru_norm (dw1_w, dw2_w, gru_wx, gru_wh).
struct RlEventGruNormArgs {
    const float* dw1_w = nullptr;
    const float* dw2_w = nullptr;
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    double* out3 = nullptr;  // [3] {sum(dw1^2+dw2^2), sum(wx^2), sum(wh^2)}
    Sz dw_numel = 0U;
    Sz gru_numel = 0U;
};

__global__ void __launch_bounds__(256, 4) v72_rl_event_gru_norm_kernel(RlEventGruNormArgs a) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    const Sz start = static_cast<Sz>(blockIdx.x) * 256U + tid;
    double s_dw = 0.0;
    double s_wx = 0.0;
    double s_wh = 0.0;
    for (Sz i = start; i < a.dw_numel; i += stride) {
        const double d1 = static_cast<double>(a.dw1_w[i]);
        const double d2 = static_cast<double>(a.dw2_w[i]);
        s_dw += d1 * d1 + d2 * d2;
    }
    for (Sz i = start; i < a.gru_numel; i += stride) {
        const double wx = static_cast<double>(a.gru_wx[i]);
        const double wh = static_cast<double>(a.gru_wh[i]);
        s_wx += wx * wx;
        s_wh += wh * wh;
    }
    s_dw = rl_warp_sum_f64(s_dw);
    s_wx = rl_warp_sum_f64(s_wx);
    s_wh = rl_warp_sum_f64(s_wh);
    __shared__ double sh[3][8];
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5U;
        sh[0][w] = s_dw;
        sh[1][w] = s_wx;
        sh[2][w] = s_wh;
    }
    __syncthreads();
    if (tid < 3U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.out3 + tid, tot);
        }
    }
}

struct RlAdamState {
    float* m = nullptr;
    float* v = nullptr;
    float* grad_norm_sq4 = nullptr;
    U32* nonfinite = nullptr;
    std::uint8_t* wd_mask = nullptr;
    Sz numel = 0U;

    RlAdamState() = default;
    RlAdamState(const RlAdamState&) = delete;
    RlAdamState& operator=(const RlAdamState&) = delete;

    void allocate(const V72ModelParams& model) {
        const Sz n = model.total_numel;
        numel = n;
        ck(cudaMalloc(&m, n * sizeof(float)), "rl adam m");
        ck(cudaMalloc(&v, n * sizeof(float)), "rl adam v");
        ck(cudaMalloc(&grad_norm_sq4, 8U * sizeof(float)), "rl adam gn");
        ck(cudaMalloc(&nonfinite, 2U * sizeof(U32)), "rl adam nf");
        ck(cudaMalloc(&wd_mask, n), "rl adam wd_mask");
        ck(cudaMemset(m, 0, n * sizeof(float)), "zero rl m");
        ck(cudaMemset(v, 0, n * sizeof(float)), "zero rl v");
        ck(cudaMemset(grad_norm_sq4, 0, 8U * sizeof(float)), "zero rl gn");
        ck(cudaMemset(nonfinite, 0, 2U * sizeof(U32)), "zero rl nf");
        const std::vector<std::uint8_t> h_mask = v72_build_adam_wd_mask(model);
        ck(cudaMemcpy(wd_mask, h_mask.data(), n, cudaMemcpyHostToDevice), "rl adam h2d wd_mask");
    }

    ~RlAdamState() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(m);
        fr(v);
        fr(grad_norm_sq4);
        fr(nonfinite);
        fr(wd_mask);
    }
};

struct RlPosixFdGuard {
    int fd = -1;

    RlPosixFdGuard() = default;

    explicit RlPosixFdGuard(int f) noexcept : fd(f) {}

    RlPosixFdGuard(const RlPosixFdGuard&) = delete;
    RlPosixFdGuard& operator=(const RlPosixFdGuard&) = delete;

    ~RlPosixFdGuard() {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
            fd = -1;
        }
    }
};

void rl_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path) {
    const auto* ptr = static_cast<const std::uint8_t*>(buf);
    Sz rem = nbytes;
    while (rem > 0U) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "v72 opt_state: write error on " + path + ": " + std::strerror(errno)
            );
        }
        if (w == 0) {
            throw std::runtime_error("v72 opt_state: short write on " + path);
        }
        ptr += static_cast<Sz>(w);
        rem -= static_cast<Sz>(w);
    }
}

constexpr char kV72OptStateMagic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
constexpr U32 kV72OptStateVersion = 2U;
constexpr U32 kV72OptFlagMuon = 1U;
constexpr U32 kV72OptFlagActorGpaZ = 2U;

struct V72OptStateHeader {
    char magic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
    U32 version = kV72OptStateVersion;
    U32 use_muon = 0U;  // bit0 = use_muon, bit1 = has_actor_gpa_z (version >= 2)
    std::int64_t gen = 0;
    U64 total_decisions = 0ULL;
    std::int64_t actor_opt_step = 0;
    std::int64_t privq_opt_step = 0;
    U64 actor_total_numel = 0ULL;
    U64 actor_muon_numel = 0ULL;
    U64 actor_adamw_numel = 0ULL;
    U64 privq_total_numel = 0ULL;
    U64 privq_muon_numel = 0ULL;
    U64 privq_adamw_numel = 0ULL;
};

static_assert(sizeof(V72OptStateHeader) == 96U, "V72OptStateHeader must be packed 96 bytes");

void save_v72_opt_state(
    const std::string& path,
    bool use_muon,
    int cur_gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const RlAdamState& opt_actor,
    const RlAdamState& opt_privq,
    const V72OptState& opt_actor_muon,
    const V72OptState& opt_privq_muon,
    const float* actor_gpa_z_f32 = nullptr
) {
    const bool has_gpa_z = (actor_gpa_z_f32 != nullptr && actor.total_numel > 0U);
    V72OptStateHeader hdr{};
    hdr.version = kV72OptStateVersion;
    hdr.use_muon = (use_muon ? kV72OptFlagMuon : 0U) | (has_gpa_z ? kV72OptFlagActorGpaZ : 0U);
    hdr.gen = static_cast<std::int64_t>(cur_gen);
    hdr.total_decisions = total_decisions;
    hdr.actor_opt_step = static_cast<std::int64_t>(actor_opt_step);
    hdr.privq_opt_step = static_cast<std::int64_t>(privq_opt_step);
    hdr.actor_total_numel = static_cast<U64>(actor.total_numel);
    hdr.actor_muon_numel = static_cast<U64>(actor.muon_numel);
    hdr.actor_adamw_numel = static_cast<U64>(actor.adamw_numel);
    hdr.privq_total_numel = static_cast<U64>(privq.total_numel);
    hdr.privq_muon_numel = static_cast<U64>(privq.muon_numel);
    hdr.privq_adamw_numel = static_cast<U64>(privq.adamw_numel);

    const Sz max_n = std::max(actor.total_numel, privq.total_numel);
    std::vector<float> h_buf(max_n);

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    RlPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 save_opt_state: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    auto write_dev_f32 = [&](const float* dev_ptr, Sz n, const char* tag) {
        if (n == 0U) {
            return;
        }
        ck(cudaMemcpy(h_buf.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost), tag);
        rl_posix_write_all(guard.fd, h_buf.data(), n * sizeof(float), tmp_path);
    };
    try {
        rl_posix_write_all(guard.fd, &hdr, sizeof(hdr), tmp_path);
        if (use_muon) {
            write_dev_f32(opt_actor_muon.muon_m_f32, actor.muon_numel, "opt save actor muon_m");
            write_dev_f32(opt_actor_muon.adam_m_f32, actor.adamw_numel, "opt save actor adam_m");
            write_dev_f32(opt_actor_muon.adam_v_f32, actor.adamw_numel, "opt save actor adam_v");
            write_dev_f32(opt_privq_muon.muon_m_f32, privq.muon_numel, "opt save privq muon_m");
            write_dev_f32(opt_privq_muon.adam_m_f32, privq.adamw_numel, "opt save privq adam_m");
            write_dev_f32(opt_privq_muon.adam_v_f32, privq.adamw_numel, "opt save privq adam_v");
        } else {
            write_dev_f32(opt_actor.m, actor.total_numel, "opt save actor m");
            write_dev_f32(opt_actor.v, actor.total_numel, "opt save actor v");
            write_dev_f32(opt_privq.m, privq.total_numel, "opt save privq m");
            write_dev_f32(opt_privq.v, privq.total_numel, "opt save privq v");
        }
        if (has_gpa_z) {
            write_dev_f32(actor_gpa_z_f32, actor.total_numel, "opt save actor gpa_z");
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 save_opt_state: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

void write_v72_checkpoint_meta_atomic(
    const std::string& path,
    int gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    bool use_muon,
    bool from_scratch,
    int edm2_step = 0
) {
    char buf[384];
    const int n = std::snprintf(
        buf,
        sizeof(buf),
        "{\"gen\": %d, \"total_decisions\": %llu, \"actor_opt_step\": %d, \"privq_opt_step\": %d, "
        "\"edm2_step\": %d, \"use_muon\": %s, \"from_scratch\": %s}\n",
        gen,
        static_cast<unsigned long long>(total_decisions),
        actor_opt_step,
        privq_opt_step,
        edm2_step,
        use_muon ? "true" : "false",
        from_scratch ? "true" : "false"
    );
    if (n <= 0 || static_cast<Sz>(n) >= sizeof(buf)) {
        throw std::runtime_error("v72 write_checkpoint_meta: failed to format JSON payload");
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    RlPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 write_checkpoint_meta: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    try {
        rl_posix_write_all(guard.fd, buf, static_cast<Sz>(n), tmp_path);
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: fsync failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: close failed on " + tmp_path + ": " +
                std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 write_checkpoint_meta: atomic rename failed " + tmp_path + " -> " + path +
                ": " + std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

struct V72OptStemExpandSpec {
    bool active = false;
    Sz stem_rel_off = 0U;
    Sz rows = 0U;
    Sz src_cols = 0U;
    Sz dst_cols = 0U;
    bool is_privq = false;
};

V72OptStemExpandSpec resolve_v72_opt_stem_expand(
    const V72ModelParams& model,
    U64 file_total,
    U64 file_muon,
    U64 file_adamw,
    const char* role,
    const std::string& path
) {
    if (file_total == static_cast<U64>(model.total_numel) &&
        file_muon == static_cast<U64>(model.muon_numel) &&
        file_adamw == static_cast<U64>(model.adamw_numel)) {
        return {};
    }
    const V72TensorSlice* stem_sl = nullptr;
    for (const auto& sl : model.slices) {
        if (sl.name == "stem.w") {
            stem_sl = &sl;
            break;
        }
    }
    const bool can_try_v5_v6 = (file_muon == static_cast<U64>(model.muon_numel)) &&
        (stem_sl != nullptr) && (stem_sl->shape.size() == 2U) &&
        (stem_sl->offset >= model.muon_numel);
    if (can_try_v5_v6) {
        const Sz rows = stem_sl->shape[0];
        const Sz dst_cols = stem_sl->shape[1];
        const bool is_privq = model.cfg.is_priv_qcritic;
        const bool valid_v6_cols =
            (!is_privq && dst_cols == 128U) || (is_privq && dst_cols == 144U);
        const Sz src_cols = is_privq ? 128U : 112U;
        const Sz stem_rel_off = stem_sl->offset - model.muon_numel;
        const Sz delta = 16U * rows;
        const bool aligned_stem = rows > 0U && stem_sl->numel == rows * dst_cols &&
            ((rows * src_cols) % 32U) == 0U && ((rows * dst_cols) % 32U) == 0U;
        if (valid_v6_cols && aligned_stem &&
            file_adamw + static_cast<U64>(delta) == static_cast<U64>(model.adamw_numel) &&
            file_total + static_cast<U64>(delta) == static_cast<U64>(model.total_numel) &&
            file_adamw >= static_cast<U64>(stem_rel_off + rows * src_cols)) {
            std::printf(
                "[v72 load_opt_state] expanding %s stem.w moments v5->v6 [%zu,%zu] -> [%zu,%zu] "
                "(+%zu floats, adamw %llu->%zu) from %s\n",
                role,
                rows,
                src_cols,
                rows,
                dst_cols,
                delta,
                static_cast<unsigned long long>(file_adamw),
                model.adamw_numel,
                path.c_str()
            );
            std::fflush(stdout);
            return {true, stem_rel_off, rows, src_cols, dst_cols, is_privq};
        }
    }
    throw std::runtime_error(
        std::string("v72 load_opt_state: ") + role + " shape mismatch in " + path +
        " (file total=" + std::to_string(file_total) + " muon=" + std::to_string(file_muon) +
        " adamw=" + std::to_string(file_adamw) + ", runtime total=" +
        std::to_string(model.total_numel) + " muon=" + std::to_string(model.muon_numel) +
        " adamw=" + std::to_string(model.adamw_numel) + ")"
    );
}

V72OptStateHeader load_v72_opt_state(
    const std::string& path,
    bool use_muon,
    int expected_start_gen,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    RlAdamState& opt_actor,
    RlAdamState& opt_privq,
    V72OptState& opt_actor_muon,
    V72OptState& opt_privq_muon,
    float* actor_gpa_z_f32 = nullptr
) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("v72 load_opt_state: cannot open " + path);
    }
    V72OptStateHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!in.good()) {
        throw std::runtime_error("v72 load_opt_state: truncated header in " + path);
    }
    if (std::memcmp(hdr.magic, kV72OptStateMagic, sizeof(kV72OptStateMagic)) != 0) {
        throw std::runtime_error("v72 load_opt_state: invalid schema magic in " + path);
    }
    if (hdr.version != 1U && hdr.version != kV72OptStateVersion) {
        throw std::runtime_error(
            "v72 load_opt_state: unsupported schema version " + std::to_string(hdr.version) +
            " in " + path
        );
    }
    if (expected_start_gen > 1 && hdr.gen != static_cast<std::int64_t>(expected_start_gen - 1)) {
        throw std::runtime_error(
            "v72 load_opt_state: gen mismatch in " + path + " (file gen=" +
            std::to_string(hdr.gen) + ", expected " + std::to_string(expected_start_gen - 1) +
            " for start_gen=" + std::to_string(expected_start_gen) + ")"
        );
    }
    const bool file_muon = ((hdr.use_muon & kV72OptFlagMuon) != 0U);
    const bool file_has_gpa_z =
        (hdr.version >= 2U) && ((hdr.use_muon & kV72OptFlagActorGpaZ) != 0U);
    if (file_muon != use_muon) {
        throw std::runtime_error(
            "v72 load_opt_state: optimizer mode mismatch in " + path +
            " (file use_muon=" + std::to_string(file_muon ? 1 : 0) +
            ", runtime use_muon=" + std::to_string(use_muon ? 1 : 0) + ")"
        );
    }
    const V72OptStemExpandSpec actor_exp = resolve_v72_opt_stem_expand(
        actor,
        hdr.actor_total_numel,
        hdr.actor_muon_numel,
        hdr.actor_adamw_numel,
        "actor",
        path
    );
    const V72OptStemExpandSpec privq_exp = resolve_v72_opt_stem_expand(
        privq,
        hdr.privq_total_numel,
        hdr.privq_muon_numel,
        hdr.privq_adamw_numel,
        "privq",
        path
    );
    if (hdr.actor_opt_step < 0 || hdr.privq_opt_step < 0 ||
        hdr.actor_opt_step > static_cast<std::int64_t>(INT_MAX) ||
        hdr.privq_opt_step > static_cast<std::int64_t>(INT_MAX)) {
        throw std::runtime_error("v72 load_opt_state: invalid optimizer step counts in " + path);
    }

    const U64 base_floats = use_muon
        ? (hdr.actor_muon_numel + 2ULL * hdr.actor_adamw_numel + hdr.privq_muon_numel +
           2ULL * hdr.privq_adamw_numel)
        : (2ULL * hdr.actor_total_numel + 2ULL * hdr.privq_total_numel);
    const U64 expected_floats = base_floats + (file_has_gpa_z ? hdr.actor_total_numel : 0ULL);
    const U64 expected_bytes =
        static_cast<U64>(sizeof(hdr)) + expected_floats * static_cast<U64>(sizeof(float));
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0 || static_cast<U64>(end_pos) != expected_bytes) {
        throw std::runtime_error(
            "v72 load_opt_state: payload size mismatch in " + path + " (expected " +
            std::to_string(expected_bytes) + " bytes)"
        );
    }
    in.seekg(static_cast<std::streamoff>(sizeof(hdr)), std::ios::beg);

    const Sz max_n = std::max(actor.total_numel, privq.total_numel);
    std::vector<float> h_buf(max_n);
    std::vector<float> h_exp;
    auto read_dev_f32 = [&](float* dev_ptr,
                            Sz file_n,
                            Sz dst_n,
                            const V72OptStemExpandSpec& exp,
                            Sz region_b_base_off,
                            const char* tag,
                            bool require_nonneg) {
        if (dst_n == 0U) {
            return;
        }
        if (file_n > 0U) {
            in.read(
                reinterpret_cast<char*>(h_buf.data()),
                static_cast<std::streamsize>(file_n * sizeof(float))
            );
            if (!in.good()) {
                throw std::runtime_error("v72 load_opt_state: truncated tensor payload in " + path);
            }
            for (Sz k = 0U; k < file_n; ++k) {
                const float val = h_buf[k];
                if (!std::isfinite(val) || (require_nonneg && val < 0.0F)) {
                    throw std::runtime_error(
                        std::string("v72 load_opt_state: invalid moment value in ") + tag +
                        " at index " + std::to_string(k) + " in " + path
                    );
                }
            }
        }
        if (!exp.active) {
            ck(cudaMemcpy(dev_ptr, h_buf.data(), dst_n * sizeof(float), cudaMemcpyHostToDevice),
               tag);
            return;
        }
        h_exp.assign(dst_n, 0.0F);
        const Sz stem_off = region_b_base_off + exp.stem_rel_off;
        const Sz old_stem_n = exp.rows * exp.src_cols;
        const Sz new_stem_n = exp.rows * exp.dst_cols;
        const Sz tail_n = file_n - (stem_off + old_stem_n);
        if (stem_off > 0U) {
            std::memcpy(h_exp.data(), h_buf.data(), stem_off * sizeof(float));
        }
        for (Sz r = 0U; r < exp.rows; ++r) {
            const float* src_row = h_buf.data() + stem_off + r * exp.src_cols;
            float* dst_row = h_exp.data() + stem_off + r * exp.dst_cols;
            std::memcpy(dst_row, src_row, 112U * sizeof(float));
            if (exp.is_privq) {
                std::memcpy(dst_row + 128U, src_row + 112U, 16U * sizeof(float));
            }
        }
        if (tail_n > 0U) {
            std::memcpy(
                h_exp.data() + stem_off + new_stem_n,
                h_buf.data() + stem_off + old_stem_n,
                tail_n * sizeof(float)
            );
        }
        ck(cudaMemcpy(dev_ptr, h_exp.data(), dst_n * sizeof(float), cudaMemcpyHostToDevice), tag);
    };
    const V72OptStemExpandSpec no_exp{};
    if (use_muon) {
        read_dev_f32(
            opt_actor_muon.muon_m_f32,
            static_cast<Sz>(hdr.actor_muon_numel),
            actor.muon_numel,
            no_exp,
            0U,
            "opt load actor muon_m",
            false
        );
        read_dev_f32(
            opt_actor_muon.adam_m_f32,
            static_cast<Sz>(hdr.actor_adamw_numel),
            actor.adamw_numel,
            actor_exp,
            0U,
            "opt load actor adam_m",
            false
        );
        read_dev_f32(
            opt_actor_muon.adam_v_f32,
            static_cast<Sz>(hdr.actor_adamw_numel),
            actor.adamw_numel,
            actor_exp,
            0U,
            "opt load actor adam_v",
            true
        );
        read_dev_f32(
            opt_privq_muon.muon_m_f32,
            static_cast<Sz>(hdr.privq_muon_numel),
            privq.muon_numel,
            no_exp,
            0U,
            "opt load privq muon_m",
            false
        );
        read_dev_f32(
            opt_privq_muon.adam_m_f32,
            static_cast<Sz>(hdr.privq_adamw_numel),
            privq.adamw_numel,
            privq_exp,
            0U,
            "opt load privq adam_m",
            false
        );
        read_dev_f32(
            opt_privq_muon.adam_v_f32,
            static_cast<Sz>(hdr.privq_adamw_numel),
            privq.adamw_numel,
            privq_exp,
            0U,
            "opt load privq adam_v",
            true
        );
    } else {
        read_dev_f32(
            opt_actor.m,
            static_cast<Sz>(hdr.actor_total_numel),
            actor.total_numel,
            actor_exp,
            actor.muon_numel,
            "opt load actor m",
            false
        );
        read_dev_f32(
            opt_actor.v,
            static_cast<Sz>(hdr.actor_total_numel),
            actor.total_numel,
            actor_exp,
            actor.muon_numel,
            "opt load actor v",
            true
        );
        read_dev_f32(
            opt_privq.m,
            static_cast<Sz>(hdr.privq_total_numel),
            privq.total_numel,
            privq_exp,
            privq.muon_numel,
            "opt load privq m",
            false
        );
        read_dev_f32(
            opt_privq.v,
            static_cast<Sz>(hdr.privq_total_numel),
            privq.total_numel,
            privq_exp,
            privq.muon_numel,
            "opt load privq v",
            true
        );
    }
    if (file_has_gpa_z) {
        if (actor_gpa_z_f32 != nullptr) {
            read_dev_f32(
                actor_gpa_z_f32,
                static_cast<Sz>(hdr.actor_total_numel),
                actor.total_numel,
                actor_exp,
                actor.muon_numel,
                "opt load actor gpa_z",
                false
            );
        } else if (hdr.actor_total_numel > 0U) {
            const Sz file_n = static_cast<Sz>(hdr.actor_total_numel);
            in.read(
                reinterpret_cast<char*>(h_buf.data()),
                static_cast<std::streamsize>(file_n * sizeof(float))
            );
            if (!in.good()) {
                throw std::runtime_error(
                    "v72 load_opt_state: truncated actor_gpa_z payload in " + path
                );
            }
        }
    } else if (actor_gpa_z_f32 != nullptr && actor.total_numel > 0U) {
        ck(cudaMemcpy(
               actor_gpa_z_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice
           ),
           "opt fallback init actor gpa_z");
    }
    return hdr;
}

void prune_rl_edm2_step_snaps(
    const std::string& out_dir,
    const std::string& edm2_key,
    int max_snaps
) {
    if (max_snaps <= 0) {
        return;
    }
    const std::string prefix = "actor." + edm2_key + ".gen";
    const std::string suffix = ".safetensors";
    std::vector<std::pair<std::int64_t, std::filesystem::path>> snaps;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(out_dir, ec)) {
        if (!ent.is_regular_file(ec)) {
            continue;
        }
        const std::string fn = ent.path().filename().string();
        if (fn.size() <= prefix.size() + suffix.size()) {
            continue;
        }
        if (fn.compare(0U, prefix.size(), prefix) != 0 ||
            fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string num_s =
            fn.substr(prefix.size(), fn.size() - prefix.size() - suffix.size());
        bool all_digits = !num_s.empty();
        for (char ch : num_s) {
            if (ch < '0' || ch > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        snaps.emplace_back(std::stoll(num_s), ent.path());
    }
    if (snaps.size() <= static_cast<Sz>(max_snaps)) {
        return;
    }
    std::sort(snaps.begin(), snaps.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    const Sz drop_n = snaps.size() - static_cast<Sz>(max_snaps);
    for (Sz i = 0U; i < drop_n; ++i) {
        std::filesystem::remove(snaps[i].second, ec);
    }
}

void apply_rl_smooth_gpa_step(
    V72ModelParams& actor,
    float* gpa_z_f32,
    const float* y_old_f32,
    const float* init_or_anc_f32,
    const U32* nonfinite_dev,
    const std::uint8_t* full_wd_mask,
    const V72RlConfig& cfg,
    float cur_actor_lr,
    float eff_adam_wd,
    float eff_l2_init_wd,
    float cur_v73_lr_mult,
    cudaStream_t stream
) {
    RlSmoothGpaEq12Args ga{};
    ga.y_f32 = actor.master_f32;
    ga.y_bf16_opt = actor.weight_bf16;
    ga.z_f32 = gpa_z_f32;
    ga.y_old_f32 = y_old_f32;
    ga.init_f32_opt = init_or_anc_f32;
    ga.nonfinite_dev_opt = nonfinite_dev;
    ga.live_mask4_opt = actor.adam_live_lane_mask4;
    ga.wd_mask4_opt = actor.adam_wd_lane_mask4;
    ga.v73_mask4_opt = actor.adam_v73_lane_mask4;
    ga.full_wd_mask_opt = full_wd_mask;
    ga.total_numel = actor.total_numel;
    ga.muon_numel = actor.muon_numel;
    const Sz w_sq = static_cast<Sz>(actor.cfg.width) * static_cast<Sz>(actor.cfg.width);
    if (actor.f32.w_sb1 != nullptr) {
        ga.sb1_beg = static_cast<Sz>(actor.f32.w_sb1 - actor.master_f32);
        ga.sb1_end = ga.sb1_beg + w_sq;
    }
    if (actor.f32.w_sb2 != nullptr) {
        ga.sb2_beg = static_cast<Sz>(actor.f32.w_sb2 - actor.master_f32);
        ga.sb2_end = ga.sb2_beg + w_sq;
    }
    if (actor.f32.w_hero_seat != nullptr) {
        ga.hero_beg = static_cast<Sz>(actor.f32.w_hero_seat - actor.master_f32);
        ga.hero_end = ga.hero_beg + w_sq;
    }
    if (actor.cfg.enable_event_gru) {
        const Sz dw_n =
            static_cast<Sz>(actor.cfg.event_conv_k) * static_cast<Sz>(actor.cfg.event_dim);
        if (actor.f32.eg_dw1_w != nullptr) {
            ga.dw1_beg = static_cast<Sz>(actor.f32.eg_dw1_w - actor.master_f32);
            ga.dw1_end = ga.dw1_beg + dw_n;
        }
        if (actor.f32.eg_dw2_w != nullptr) {
            ga.dw2_beg = static_cast<Sz>(actor.f32.eg_dw2_w - actor.master_f32);
            ga.dw2_end = ga.dw2_beg + dw_n;
        }
    }
    ga.mu_x = cfg.actor_gpa_mu_x;
    ga.mu_y = cfg.actor_gpa_mu_y;
    ga.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
    ga.lr_adamw = cur_actor_lr;
    ga.muon_wd = cfg.muon_wd;
    ga.adam_wd = eff_adam_wd;
    ga.l2_init_wd = eff_l2_init_wd;
    ga.dw_lr_mult = cfg.event_gru_dw_lr_mult;
    ga.v73_lr_mult = cur_v73_lr_mult;
    ga.use_muon = cfg.use_muon;
    launch_v72_smooth_gpa_eq12(ga, cfg.cautious_wd, stream);

    const int W = actor.cfg.width;
    if (actor.f32.w_sb1 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb1,
            actor.bf16.w_sb1,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb1_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.f32.w_sb2 != nullptr) {
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            actor.f32.w_sb2,
            actor.bf16.w_sb2,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            gpa_z_f32 + ga.sb2_beg,
            nullptr,
            1.0e-6F,
            stream,
            nonfinite_dev
        );
    }
    if (actor.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(actor, stream);
        v72_project_s3_equiv_flat(actor, gpa_z_f32, stream);
    }
}

struct RlRolloutArena {
    RlRolloutArena() = default;
    RlRolloutArena(const RlRolloutArena&) = delete;
    RlRolloutArena& operator=(const RlRolloutArena&) = delete;

    int T = 0;
    int B = 0;
    U32 cap_cands = 0U;

    // Temporary dense encoding scratch (per-step)
    std::uint16_t* tok71_tmp = nullptr;
    std::int8_t* desc_dense_tmp = nullptr;
    U64* b2_wait_u64_tmp = nullptr;
    U64* b2_danger_u64_tmp = nullptr;
    std::uint16_t* boot_pub_tmp = nullptr;
    std::uint16_t* boot_priv_tmp = nullptr;
    U32* boot_ev_tmp = nullptr;
    std::int32_t* boot_evl_tmp = nullptr;
    std::uint8_t* boot_cur_player = nullptr;
    float* boot_rank4_abs = nullptr;  // [B, 4, 4]
    U32* d_tc_tmp = nullptr;
    std::int32_t* actions_tmp = nullptr;
    mahcu::LaneRolloutMeta* meta_pre = nullptr;
    mahcu::LaneRolloutMeta* meta_post = nullptr;

    // [T, ...] rollout trajectory storage
    int ev_stride = kV72MaxEvents;
    bool is_v73 = false;
    std::uint16_t* tok_pub = nullptr;  // [T, B, 39, 128]
    std::uint16_t* tok_priv = nullptr;  // [T, B, 39, 144]
    std::uint16_t* tok_ext = nullptr;  // [T, B, 39, 16] (wire v7)
    std::uint16_t* boot_tok_ext = nullptr;  // [B, 39, 16] (wire v7)
    std::uint16_t* cand_feat_d = nullptr;  // [B, 125, 16] (wire v7)
    std::uint16_t* cand_feat_c = nullptr;  // [T, cap_cands, 16] (wire v7)
    std::uint16_t* boot_cand_feat_c = nullptr;  // [cap_cands, 16] (wire v7 + unify_trunc)
    std::uint16_t* fork_cand_feat_c = nullptr;  // [2F * 64, 16] (wire v7 + forks)
    std::uint16_t* pack_cand_feat = nullptr;  // [pack_mult * cap_cands, 16] (wire v7 + pack2)
    U32* events_u32 = nullptr;  // [T, B, ev_stride]
    std::int32_t* event_lens = nullptr;  // [T, B]
    std::int8_t* desc_compact = nullptr;  // [T, cap_cands, 16]
    U32* offsets = nullptr;  // [T, B]
    std::uint8_t* lc = nullptr;  // [T, B]
    float* old_logp = nullptr;  // [T, cap_cands]
    float* ema_logp = nullptr;  // [T, cap_cands]
    float* bc_logp = nullptr;  // [T, cap_cands]
    float* q_priv = nullptr;  // [T, cap_cands]
    std::uint8_t* chosen_idx = nullptr;  // [T, B]
    std::uint8_t* cat_win = nullptr;  // [T, B]
    float* v_exp = nullptr;  // [T, B]
    float* q_chosen = nullptr;  // [T, B]
    float* v_rk4_act =
        nullptr;  // [T, B, 4] acting-seat (rel=0) rank4 probs from privq_ema Q_priv_ema(w_t, A_t) for Fan & Farina Q-boosting
    std::uint8_t* actor_seat = nullptr;  // [T, B]
    std::uint8_t* valid_step = nullptr;  // [T, B]
    std::uint8_t* round_id = nullptr;  // [T, B] pre-step round index (0..3 E, 4..6 S, 7+ S4)
    float* rewards4 = nullptr;  // [T, B, 4]
    float* ds4_pts = nullptr;  // [T, B, 4]
    std::uint8_t* term_done = nullptr;  // [T, B]
    std::uint8_t* kyoku_done = nullptr;  // [T, B]
    std::uint8_t* term_rank4_abs = nullptr;  // [T, B, 4]
    float* adv = nullptr;  // [T, B]
    float* ret = nullptr;  // [T, B]
    float* b1_counts = nullptr;  // [T, B, 148]
    float* b1_rows = nullptr;  // [T, B, 4]
    float* b1_cols = nullptr;  // [T, B, 37]
    float* b2_wait = nullptr;  // [T, B, 102]
    float* b2_danger = nullptr;  // [T, B, 102]
    float* reading_opp = nullptr;  // [T, B, 3, 8]
    float* reading_tile = nullptr;  // [T, B, 34, 3]
    float* cand_target_mb = nullptr;  // [pack_mult * cap_cands, 4]
    float* cand_target_mask_mb = nullptr;  // [pack_mult * cap_cands]
    Bf16* priv_q_rk4_bf16 = nullptr;  // [T, cap_cands, 4] (ABC-1b)
    Bf16* pack_priv_q_rk4_bf16 = nullptr;  // [2 * cap_cands, 4] (ABC-1b pack2)
    float* d_q_pub_mb = nullptr;  // [pack_mult * cap_cands, 4] (ABC-1b)
    Bf16* priv_v_rk4_bf16 = nullptr;  // [T, B, 16] (ABC-2)
    Bf16* priv_v_hlg_bf16 = nullptr;  // [T, B, hl_bins] (ABC-2)
    float* actor_rk4_blend_mb = nullptr;  // [pack_mult * B, 16] (ABC-2)
    float* rank4_soft_tgt = nullptr;  // [T, B, 4, 4]
    float* hlgauss_tgt = nullptr;  // [T, B]
    float* hlgauss_mask = nullptr;  // [T, B]

    // Per-minibatch training scratch
    int pack_mult = 1;
    U32* pack_offsets = nullptr;  // [pack_mult * B] (sm_120 K=2 packing)
    std::int8_t* pack_desc = nullptr;  // [pack_mult * cap_cands, 16]
    float* pack_old_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_ema_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_bc_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_q_priv = nullptr;  // [pack_mult * cap_cands]
    float* d_logits_ext = nullptr;  // [pack_mult * cap_cands]
    float* q_tgt_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_mask_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_rk4_tgt_mb = nullptr;  // [pack_mult * cap_cands, 4]
    float* q_rk4_mask_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_pair_grad_mb = nullptr;  // [pack_mult * cap_cands]
    float* regret_priv = nullptr;  // [T, cap_cands] (allocated iff regret_head && dist_q_rank4)
    float* regret_grad_mb = nullptr;  // [pack_mult * cap_cands] (iff regret_active)
    float* regret_metrics2 = nullptr;  // [2] {sum_pair_mse, cnt} (iff regret_active)
    float* dr_blend_buf = nullptr;  // [T, cap_cands] (iff 0 < regret_dr_blend < 1)
    float* fork_d_a = nullptr;  // [F] (iff regret_active && F > 0)
    float* fork_d_b = nullptr;  // [F] (iff regret_active && F > 0)
    float* rl_loss2 = nullptr;  // [2]
    float* ppo_diag6 = nullptr;  // [6] {clip, dual_clip, n_valid, adv, adv2, rdev}
    float* reg_metrics6 = nullptr;  // [6]
    float* actor_loss7 = nullptr;  // [7]
    float* critic_loss7 = nullptr;  // [7]
    float* replay_loss7 = nullptr;  // [7]
    double* critic_ev_stats6 = nullptr;  // [6]
    double* ema_rel_diff2 = nullptr;  // [2]
    double* stage_critic_ev15 = nullptr;  // [15] 3 stages (east/south/s4) x {sy, sy2, se, se2, cnt}
    double* cat_ent_stats8 = nullptr;  // [8] 4-cat action entropies {sum_ent[0..3], cnt[0..3]}
    double* eg_norm_stats3 = nullptr;  // [3] Event-GRU weight L2^2 {dw12, wx, wh}
    U32* style_stats7 =
        nullptr;  // [7] {dec, win_ch, riichi_ch, meld_ch, meld_opp, riichi_opp, win_opp}
    U32* game_stats4 = nullptr;  // [4] {hanchans, kyokus, ron_dealins, tsumo_wins}

    // Counterfactual 1-alternative fork buffers (allocated when F > 0)
    int fork_cap = 0;
    float* fork_keys_b = nullptr;  // [B] wave selection priority keys
    int* fork_src_lane = nullptr;  // [F] selected lane index in [0..B-1]
    int* fork_src_t = nullptr;  // [F] selected rollout timestep in [0..T-1]
    std::uint8_t* fork_is_unif = nullptr;  // [F] 1 = uniform calibration, 0 = strategic
    std::uint8_t* fork_valid = nullptr;  // [F]
    std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_alt_qprob = nullptr;  // [F]
    std::uint8_t* fork_root_seat = nullptr;  // [F]
    float* fork_c_a = nullptr;  // [F]
    float* fork_c_b = nullptr;  // [F]
    float* fork_g_a = nullptr;  // [F]
    float* fork_g_b = nullptr;  // [F]
    float* fork_rk4_a = nullptr;  // [F, 4]
    float* fork_rk4_b = nullptr;  // [F, 4]
    std::int32_t* fork_actions_2f = nullptr;  // [2F]
    std::uint8_t* fork_done_2f = nullptr;  // [2F]
    float* fork_acc_r_2f = nullptr;  // [2F]
    std::uint8_t* fork_steps_2f = nullptr;  // [2F]
    float* fork_term_rk4_2f = nullptr;  // [2F, 4]
    mahcu::LaneRolloutMeta* fork_meta_pre = nullptr;  // [2F]
    mahcu::LaneRolloutMeta* fork_meta_post = nullptr;  // [2F]
    std::uint8_t* fork_cur_p = nullptr;  // [2F]
    float* fork_boot_rk4 = nullptr;  // [2F, 4, 4]
    std::int8_t* fork_desc_c = nullptr;  // [2F * 64, 16]
    U32* fork_offs = nullptr;  // [2F]
    std::uint8_t* fork_lc = nullptr;  // [2F]

    // Stage-2B / 2C / Phase-4 auxiliary device buffers
    std::uint8_t* lane_lid = nullptr;  // [B]
    float* lane_lambda = nullptr;  // [B]
    std::uint8_t* opp_seat_model = nullptr;  // [B, 4]
    std::int32_t* opp_actions_tmp = nullptr;  // [B]
    std::uint8_t* opp_chosen_idx_tmp = nullptr;  // [B] (allocated iff has_league)
    float* opp_logp_tmp = nullptr;  // [cap_cands] (allocated iff has_league)
    float* beh_logp = nullptr;  // [T, cap_cands] actual behavior logp (allocated iff has_league)
    std::uint8_t* hero_mask = nullptr;  // [T, B]
    U32* hero_cnt_t_dev = nullptr;  // [T] (allocated iff has_league)
    U32* h_hero_cnt_t = nullptr;  // [T] pinned host copy (allocated iff has_league)
    cudaEvent_t hero_cnt_ev = nullptr;
    int league_slice_start = 0;
    int league_slice_len = 0;
    bool use_league_slice = false;
    U32 opp_cap_cands = 0U;
    std::int8_t* opp_desc_c = nullptr;  // [opp_cap_cands, 16] (trailing-slice league)
    std::uint16_t* opp_cand_feat_c = nullptr;  // [opp_cap_cands, 16] (wire v7 trailing-slice)
    U32* opp_offsets = nullptr;  // [league_slice_len] (trailing-slice league)
    U32* d_tc_opp = nullptr;  // [1] (trailing-slice league)
    U32* h_tc_opp_pin = nullptr;  // [1] pinned host copy (trailing-slice league)
    cudaEvent_t league_tc_ev = nullptr;
    float* voi_tmp = nullptr;  // [B]
    float* voi_stats3 = nullptr;  // [3]
    U32* sd_count = nullptr;  // [1]

    // ADR-V72-038 Tier-1 VR optional buffers (allocated ONLY when corresponding flag is enabled!)
    float* v_exp4_rel = nullptr;  // [T, B, 4] (qboost_4seat)
    float* q_chosen4_rel = nullptr;  // [T, B, 4] (qboost_4seat)
    float* adv_raw = nullptr;  // [T, B] (qboost_4seat [P0-4])
    float* opp_cv_unit = nullptr;  // [T, B] (qboost_4seat [P0-4])
    double* cstar_opp_stats5 = nullptr;  // [5] (qboost_4seat [P0-4])
    double* h_cstar_opp5 = nullptr;  // [5] pinned host (qboost_4seat [P0-4])
    cudaEvent_t cstar_opp_ev = nullptr;
    float* q_rk4_opp_tgt_mb = nullptr;  // [pack_mult * cap_cands, 12] (qboost_4seat)
    float* q_rk4_opp_mask_mb = nullptr;  // [pack_mult * cap_cands] (qboost_4seat)
    float* tv_q_rk4_opp_mb = nullptr;  // [tv_batch_sz, 12] (qboost_4seat && tv_ring)
    std::int8_t* boot_desc_c = nullptr;  // [cap_cands, 16] (unify_trunc_head)
    U32* boot_offs = nullptr;  // [B] (unify_trunc_head)
    std::uint8_t* boot_lc = nullptr;  // [B] (unify_trunc_head)
    float* boot_beh_logp = nullptr;  // [cap_cands] (unify_trunc_head)
    float* boot_v_exp_abs = nullptr;  // [B, 4] (unify_trunc_head)
    float* cstar_stats8 = nullptr;  // [8] (adaptive_dr_cstar)
    float* h_cstar_pinned = nullptr;  // [8] host pinned (adaptive_dr_cstar)

    // ADR-V72-038 Tier-2 VR optional buffers (allocated ONLY when aivat_in_rl or imag_deal_m > 0!)
    float* chance_cv4 = nullptr;  // [T, B, 4] combined actor-only zero-mean chance CV
    float* score_wt = nullptr;  // [T, B] VR2-2 actor score variance (1 - sum p^2)
    mahcu::AivatLaneState* aivat_states = nullptr;  // [4 * B] seat-major Tier-0++ AIVAT states
    mahcu::AivatLaneState* aivat_states_b = nullptr;  // [4 * B] 2nd batch for bench-grad-snr
    float* aivat_delta_ch = nullptr;  // [T, B, 4, 21] unified VR-2 step chance deltas (ch20=imag)
    float* aivat_w_lag = nullptr;  // [21] device lagged correlation-ridge weights
    double* aivat_gram463 = nullptr;  // [463] FP64 21x21 Gram + 21 RHS + sum_omega
    double* h_aivat_gram_pinned = nullptr;  // [463] pinned host copy
    float* h_aivat_w_pinned = nullptr;  // [21] pinned host copy for async H2D
    cudaEvent_t aivat_gram_ev = nullptr;

    int imag_cap = 0;
    int* kd_t = nullptr;  // [imag_cap]
    int* kd_g = nullptr;  // [imag_cap]
    std::uint8_t* kd_dealer = nullptr;  // [imag_cap]
    U32* kd_cnt = nullptr;  // [1]
    U32* h_kd_cnt_pinned = nullptr;  // [1] pinned host copy
    std::uint16_t* imag_tok71 = nullptr;  // [imag_cap, 39, 64]
    std::int8_t* imag_desc_dense = nullptr;  // [imag_cap, 125, 16]
    std::uint16_t* imag_tok_pub = nullptr;  // [imag_cap, 39, 128]
    std::uint16_t* imag_tok_priv = nullptr;  // [imag_cap, 39, 144]
    std::uint16_t* imag_tok_ext = nullptr;  // [imag_cap, 39, 16] (wire v7)
    float* imag_v_real = nullptr;  // [imag_cap, 4]
    float* imag_v_sum = nullptr;  // [imag_cap, 4]

    // Pinned host telemetry buffers
    U32* h_tc_pinned = nullptr;
    float* h_metrics_pinned =
        nullptr;  // [56] reg6 + loss2 + cr7 + diag6 + agn5 + cgn5 + act7 + b1 + rpl7 + pad
    U32* h_sd_pinned = nullptr;  // [20] sd1 + style7 + game4 + nf2 + pad
    double* h_diag_f64_pinned =
        nullptr;  // [34] critic_ev6 + ema_rel_diff2 + stage_ev15 + cat_ent8 + eg_norm3

    void allocate(
        int horizon,
        int games,
        int pmult = 1,
        bool alloc_bc_logp = true,
        int ev_s_in = kV72MaxEvents,
        bool wire_v7 = false,
        bool alloc_reading = false,
        bool alloc_cand_target = false,
        bool alloc_actor_qpub = false,
        bool alloc_actor_vh_priv = false,
        int hl_bins = 21
    ) {
        T = horizon;
        B = games;
        pack_mult = std::max(1, pmult);
        ev_stride = (ev_s_in > 0) ? ev_s_in : kV72MaxEvents;
        is_v73 = wire_v7;
        cap_cands = static_cast<U32>(B) * 64U;
        const Sz t = static_cast<Sz>(T);
        const Sz b = static_cast<Sz>(B);
        const Sz cc = static_cast<Sz>(cap_cands);
        const Sz pm = static_cast<Sz>(pack_mult);
        const Sz ev_s = static_cast<Sz>(ev_stride);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl memset");
        };
        mal(tok71_tmp, b * 39U * 64U);
        mal(desc_dense_tmp, b * static_cast<Sz>(kMaxActV71) * 16U);
        mal(b2_wait_u64_tmp, b * 3U);
        mal(b2_danger_u64_tmp, b * 3U);
        mal(boot_pub_tmp, b * static_cast<Sz>(kV72PublicWireFloats));
        mal(boot_priv_tmp, b * static_cast<Sz>(kV72PrivWireFloats));
        mal(boot_ev_tmp, b * ev_s);
        mal(boot_evl_tmp, b);
        mal(boot_cur_player, b);
        mal(boot_rank4_abs, b * 16U);
        mal(d_tc_tmp, 2U);
        mal(actions_tmp, b);
        mal(meta_pre, b);
        mal(meta_post, b);

        mal(tok_pub, t * b * static_cast<Sz>(kV72PublicWireFloats));
        mal(tok_priv, t * b * static_cast<Sz>(kV72PrivWireFloats));
        if (is_v73) {
            constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
            mal(tok_ext, t * b * kExtFloats);
            mal(boot_tok_ext, b * kExtFloats);
            mal(cand_feat_d, b * static_cast<Sz>(kMaxActV71) * kCfCols);
            mal(cand_feat_c, t * cc * kCfCols);
            if (pack_mult > 1) {
                mal(pack_cand_feat, cc * pm * kCfCols);
            }
        }
        mal(events_u32, t * b * ev_s);
        mal(event_lens, t * b);
        mal(desc_compact, t * cc * 16U);
        if (alloc_reading) {
            mal(reading_opp, t * b * 3U * static_cast<Sz>(kV73ReadingOppDim));
            mal(reading_tile, t * b * 34U * static_cast<Sz>(kV73ReadingTileDim));
        }
        if (alloc_cand_target) {
            mal(cand_target_mb, cc * pm * static_cast<Sz>(kV73CandTargetDim));
            mal(cand_target_mask_mb, cc * pm);
        }
        if (alloc_actor_qpub) {
            mal(priv_q_rk4_bf16, t * cc * 4U);
            if (pack_mult > 1) {
                mal(pack_priv_q_rk4_bf16, cc * pm * 4U);
            }
            mal(d_q_pub_mb, cc * pm * 4U);
        }
        if (alloc_actor_vh_priv) {
            mal(priv_v_rk4_bf16, t * b * 16U);
            mal(priv_v_hlg_bf16, t * b * static_cast<Sz>(std::max(1, hl_bins)));
            mal(actor_rk4_blend_mb, b * pm * 16U);
        }
        mal(offsets, t * b);
        mal(lc, t * b);
        mal(old_logp, t * cc);
        mal(ema_logp, t * cc);
        if (alloc_bc_logp) {
            mal(bc_logp, t * cc);
        }
        mal(q_priv, t * cc);
        mal(chosen_idx, t * b);
        mal(cat_win, t * b);
        mal(v_exp, t * b);
        mal(q_chosen, t * b);
        mal(v_rk4_act, t * b * 4U);
        mal(actor_seat, t * b);
        mal(valid_step, t * b);
        mal(round_id, t * b);
        mal(rewards4, t * b * 4U);
        mal(ds4_pts, t * b * 4U);
        mal(term_done, t * b);
        mal(kyoku_done, t * b);
        mal(term_rank4_abs, t * b * 4U);
        mal(adv, t * b);
        mal(ret, t * b);
        mal(b1_counts, t * b * 148U);
        mal(b1_rows, t * b * 4U);
        mal(b1_cols, t * b * 37U);
        mal(b2_wait, t * b * 102U);
        mal(b2_danger, t * b * 102U);
        mal(rank4_soft_tgt, t * b * 16U);
        mal(hlgauss_tgt, t * b);
        mal(hlgauss_mask, t * b);

        if (pack_mult > 1) {
            mal(pack_offsets, b * pm);
            mal(pack_desc, cc * pm * 16U);
            mal(pack_old_logp, cc * pm);
            mal(pack_ema_logp, cc * pm);
            if (alloc_bc_logp) {
                mal(pack_bc_logp, cc * pm);
            }
            mal(pack_q_priv, cc * pm);
        }
        mal(d_logits_ext, cc * pm);
        mal(q_tgt_mb, cc * pm);
        mal(q_mask_mb, cc * pm);
        mal(q_rk4_tgt_mb, cc * pm * 4U);
        mal(q_rk4_mask_mb, cc * pm);
        mal(q_pair_grad_mb, cc * pm);
        mal(rl_loss2, 2U);
        mal(ppo_diag6, 6U);
        mal(reg_metrics6, 6U);
        mal(actor_loss7, 7U);
        mal(critic_loss7, 7U);
        mal(replay_loss7, 7U);
        mal(critic_ev_stats6, 6U);
        mal(ema_rel_diff2, 2U);
        mal(stage_critic_ev15, 15U);
        mal(cat_ent_stats8, 8U);
        mal(eg_norm_stats3, 3U);
        mal(style_stats7, 7U);
        mal(game_stats4, 4U);
        mal(lane_lid, b);
        mal(lane_lambda, b * pm);
        mal(opp_seat_model, b * 4U);
        mal(opp_actions_tmp, b);
        mal(hero_mask, t * b);
        mal(voi_tmp, b);
        mal(voi_stats3, 3U);
        mal(sd_count, 1U);

        ck(cudaMallocHost(&h_tc_pinned, 2U * sizeof(U32)), "rl host tc2");
        ck(cudaMallocHost(&h_metrics_pinned, 56U * sizeof(float)), "rl host metrics");
        ck(cudaMallocHost(&h_sd_pinned, 20U * sizeof(U32)), "rl host sd");
        ck(cudaMallocHost(&h_diag_f64_pinned, 34U * sizeof(double)), "rl host f64");
    }

    void allocate_league(int slice_start = 0, int slice_len = 0, U32 opp_cap = 0U) {
        const Sz t = static_cast<Sz>(T);
        const Sz b = static_cast<Sz>(B);
        const Sz cc = static_cast<Sz>(cap_cands);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl league malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl league memset");
        };
        mal(opp_chosen_idx_tmp, b);
        mal(opp_logp_tmp, cc);
        mal(beh_logp, t * cc);
        mal(hero_cnt_t_dev, t);
        ck(cudaMallocHost(&h_hero_cnt_t, t * sizeof(U32)), "rl league pin hero_cnt");
        ck(cudaEventCreateWithFlags(&hero_cnt_ev, cudaEventDisableTiming), "rl hero_cnt_ev");
        league_slice_start = slice_start;
        league_slice_len = slice_len;
        use_league_slice = (slice_start > 0 && slice_len >= 256);
        opp_cap_cands = (use_league_slice && opp_cap > 0U) ? opp_cap : cap_cands;
        if (use_league_slice) {
            const Sz occ = static_cast<Sz>(opp_cap_cands);
            const Sz sl = static_cast<Sz>(league_slice_len);
            mal(opp_desc_c, occ * 16U);
            if (is_v73) {
                mal(opp_cand_feat_c, occ * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(opp_offsets, sl);
            mal(d_tc_opp, 1U);
            ck(cudaMallocHost(&h_tc_opp_pin, sizeof(U32)), "rl league pin tc_opp");
            ck(cudaEventCreateWithFlags(&league_tc_ev, cudaEventDisableTiming), "rl league_tc_ev");
        }
    }

    void allocate_vr(bool qboost4, bool unify_trunc, bool adaptive_cstar, int tv_batch_sz) {
        const Sz t = static_cast<Sz>(T);
        const Sz b = static_cast<Sz>(B);
        const Sz cc = static_cast<Sz>(cap_cands);
        const Sz pm = static_cast<Sz>(pack_mult);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl vr malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl vr memset");
        };
        if (qboost4) {
            mal(v_exp4_rel, t * b * 4U);
            mal(q_chosen4_rel, t * b * 4U);
            mal(adv_raw, t * b);
            mal(opp_cv_unit, t * b);
            mal(cstar_opp_stats5, 5U);
            ck(cudaMallocHost(&h_cstar_opp5, 5U * sizeof(double)), "rl host cstar_opp5");
            ck(cudaEventCreateWithFlags(&cstar_opp_ev, cudaEventDisableTiming), "rl cstar_opp_ev");
            mal(q_rk4_opp_tgt_mb, cc * pm * 12U);
            mal(q_rk4_opp_mask_mb, cc * pm);
            if (tv_batch_sz > 0) {
                mal(tv_q_rk4_opp_mb, static_cast<Sz>(tv_batch_sz) * 12U);
            }
        }
        if (unify_trunc) {
            mal(boot_desc_c, cc * 16U);
            if (is_v73) {
                mal(boot_cand_feat_c, cc * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(boot_offs, b);
            mal(boot_lc, b);
            mal(boot_beh_logp, cc);
            mal(boot_v_exp_abs, b * 4U);
        }
        if (adaptive_cstar) {
            mal(cstar_stats8, 8U);
            ck(cudaMallocHost(&h_cstar_pinned, 8U * sizeof(float)), "rl host cstar8");
        }
    }

    void allocate_vr2(bool aivat_in_rl, bool dual_aivat_batch, int imag_cap_in) {
        if (!aivat_in_rl && imag_cap_in <= 0) {
            return;
        }
        const Sz t = static_cast<Sz>(T);
        const Sz b = static_cast<Sz>(B);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl vr2 malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl vr2 memset");
        };
        mal(chance_cv4, t * b * 4U);
        mal(score_wt, t * b);
        mal(aivat_delta_ch, t * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim));
        mal(aivat_w_lag, static_cast<Sz>(kV72Vr2RidgeDim));
        mal(aivat_gram463, static_cast<Sz>(kV72Vr2GramDoubles));
        ck(cudaMallocHost(
               &h_aivat_gram_pinned,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double)
           ),
           "rl host vr2 gram");
        ck(cudaMallocHost(&h_aivat_w_pinned, static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float)),
           "rl host vr2 w");
        ck(cudaEventCreateWithFlags(&aivat_gram_ev, cudaEventDisableTiming), "rl vr2 ev");
        if (aivat_in_rl) {
            mal(aivat_states, 4U * b);
            if (dual_aivat_batch) {
                mal(aivat_states_b, 4U * b);
            }
        }
        if (imag_cap_in > 0) {
            imag_cap = imag_cap_in;
            const Sz ic = static_cast<Sz>(imag_cap);
            mal(kd_t, ic);
            mal(kd_g, ic);
            mal(kd_dealer, ic);
            mal(kd_cnt, 1U);
            ck(cudaMallocHost(&h_kd_cnt_pinned, sizeof(U32)), "rl host kd_cnt");
            mal(imag_tok71, ic * 39U * 64U);
            mal(imag_desc_dense, ic * static_cast<Sz>(kMaxActV71) * 16U);
            mal(imag_tok_pub, ic * static_cast<Sz>(kV72PublicWireFloats));
            mal(imag_tok_priv, ic * static_cast<Sz>(kV72PrivWireFloats));
            if (is_v73) {
                mal(imag_tok_ext, ic * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            }
            mal(imag_v_real, ic * 4U);
            mal(imag_v_sum, ic * 4U);
        }
    }

    void allocate_regret(int num_f, bool need_blend) {
        const Sz t = static_cast<Sz>(T);
        const Sz cc = static_cast<Sz>(cap_cands);
        const Sz pm = static_cast<Sz>(pack_mult);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl regret malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl regret memset");
        };
        mal(regret_priv, t * cc);
        mal(regret_grad_mb, cc * pm);
        mal(regret_metrics2, 2U);
        if (need_blend) {
            mal(dr_blend_buf, t * cc);
        }
        if (num_f > 0) {
            mal(fork_d_a, static_cast<Sz>(num_f));
            mal(fork_d_b, static_cast<Sz>(num_f));
        }
    }

    void allocate_forks(int num_f, int games_b) {
        if (num_f <= 0) {
            return;
        }
        fork_cap = num_f;
        const Sz f = static_cast<Sz>(num_f);
        const Sz f2 = 2U * f;
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "rl fork malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "rl fork memset");
        };
        mal(fork_keys_b, static_cast<Sz>(games_b));
        mal(fork_src_lane, f);
        mal(fork_src_t, f);
        mal(fork_is_unif, f);
        mal(fork_valid, f);
        mal(fork_alt_idx, f);
        mal(fork_alt_qprob, f);
        mal(fork_root_seat, f);
        mal(fork_c_a, f);
        mal(fork_c_b, f);
        mal(fork_g_a, f);
        mal(fork_g_b, f);
        mal(fork_rk4_a, f * 4U);
        mal(fork_rk4_b, f * 4U);
        mal(fork_actions_2f, f2);
        mal(fork_done_2f, f2);
        mal(fork_acc_r_2f, f2);
        mal(fork_steps_2f, f2);
        mal(fork_term_rk4_2f, f2 * 4U);
        mal(fork_meta_pre, f2);
        mal(fork_meta_post, f2);
        mal(fork_cur_p, f2);
        mal(fork_boot_rk4, f2 * 16U);
        mal(fork_desc_c, f2 * 64U * 16U);
        if (is_v73) {
            mal(fork_cand_feat_c, f2 * 64U * static_cast<Sz>(kV73CandFeatCols));
        }
        mal(fork_offs, f2);
        mal(fork_lc, f2);
    }

    ~RlRolloutArena() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok71_tmp);
        fr(desc_dense_tmp);
        fr(b2_wait_u64_tmp);
        fr(b2_danger_u64_tmp);
        fr(boot_pub_tmp);
        fr(boot_priv_tmp);
        fr(boot_ev_tmp);
        fr(boot_evl_tmp);
        fr(boot_cur_player);
        fr(boot_rank4_abs);
        fr(d_tc_tmp);
        fr(actions_tmp);
        fr(meta_pre);
        fr(meta_post);
        fr(tok_pub);
        fr(tok_priv);
        fr(tok_ext);
        fr(boot_tok_ext);
        fr(cand_feat_d);
        fr(cand_feat_c);
        fr(boot_cand_feat_c);
        fr(fork_cand_feat_c);
        fr(pack_cand_feat);
        fr(events_u32);
        fr(event_lens);
        fr(desc_compact);
        fr(offsets);
        fr(lc);
        fr(old_logp);
        fr(ema_logp);
        fr(bc_logp);
        fr(q_priv);
        fr(chosen_idx);
        fr(cat_win);
        fr(v_exp);
        fr(q_chosen);
        fr(v_rk4_act);
        fr(actor_seat);
        fr(valid_step);
        fr(round_id);
        fr(rewards4);
        fr(ds4_pts);
        fr(term_done);
        fr(kyoku_done);
        fr(term_rank4_abs);
        fr(adv);
        fr(ret);
        fr(b1_counts);
        fr(b1_rows);
        fr(b1_cols);
        fr(b2_wait);
        fr(b2_danger);
        fr(reading_opp);
        fr(reading_tile);
        fr(cand_target_mb);
        fr(cand_target_mask_mb);
        fr(priv_q_rk4_bf16);
        fr(pack_priv_q_rk4_bf16);
        fr(d_q_pub_mb);
        fr(priv_v_rk4_bf16);
        fr(priv_v_hlg_bf16);
        fr(actor_rk4_blend_mb);
        fr(rank4_soft_tgt);
        fr(hlgauss_tgt);
        fr(hlgauss_mask);
        fr(pack_offsets);
        fr(pack_desc);
        fr(pack_old_logp);
        fr(pack_ema_logp);
        fr(pack_bc_logp);
        fr(pack_q_priv);
        fr(d_logits_ext);
        fr(q_tgt_mb);
        fr(q_mask_mb);
        fr(q_rk4_tgt_mb);
        fr(q_rk4_mask_mb);
        fr(q_pair_grad_mb);
        fr(regret_priv);
        fr(regret_grad_mb);
        fr(regret_metrics2);
        fr(dr_blend_buf);
        fr(fork_d_a);
        fr(fork_d_b);
        fr(rl_loss2);
        fr(ppo_diag6);
        fr(reg_metrics6);
        fr(actor_loss7);
        fr(critic_loss7);
        fr(replay_loss7);
        fr(critic_ev_stats6);
        fr(ema_rel_diff2);
        fr(stage_critic_ev15);
        fr(cat_ent_stats8);
        fr(eg_norm_stats3);
        fr(style_stats7);
        fr(game_stats4);
        fr(fork_keys_b);
        fr(fork_src_lane);
        fr(fork_src_t);
        fr(fork_is_unif);
        fr(fork_valid);
        fr(fork_alt_idx);
        fr(fork_alt_qprob);
        fr(fork_root_seat);
        fr(fork_c_a);
        fr(fork_c_b);
        fr(fork_g_a);
        fr(fork_g_b);
        fr(fork_rk4_a);
        fr(fork_rk4_b);
        fr(fork_actions_2f);
        fr(fork_done_2f);
        fr(fork_acc_r_2f);
        fr(fork_steps_2f);
        fr(fork_term_rk4_2f);
        fr(fork_meta_pre);
        fr(fork_meta_post);
        fr(fork_cur_p);
        fr(fork_boot_rk4);
        fr(fork_desc_c);
        fr(fork_offs);
        fr(fork_lc);
        fr(lane_lid);
        fr(lane_lambda);
        fr(opp_seat_model);
        fr(opp_actions_tmp);
        fr(opp_chosen_idx_tmp);
        fr(opp_logp_tmp);
        fr(beh_logp);
        fr(hero_mask);
        fr(hero_cnt_t_dev);
        if (h_hero_cnt_t != nullptr) {
            (void)cudaFreeHost(h_hero_cnt_t);
            h_hero_cnt_t = nullptr;
        }
        if (hero_cnt_ev != nullptr) {
            (void)cudaEventDestroy(hero_cnt_ev);
            hero_cnt_ev = nullptr;
        }
        fr(opp_desc_c);
        fr(opp_cand_feat_c);
        fr(opp_offsets);
        fr(d_tc_opp);
        if (h_tc_opp_pin != nullptr) {
            (void)cudaFreeHost(h_tc_opp_pin);
            h_tc_opp_pin = nullptr;
        }
        if (league_tc_ev != nullptr) {
            (void)cudaEventDestroy(league_tc_ev);
            league_tc_ev = nullptr;
        }
        fr(voi_tmp);
        fr(voi_stats3);
        fr(sd_count);
        fr(v_exp4_rel);
        fr(q_chosen4_rel);
        fr(adv_raw);
        fr(opp_cv_unit);
        fr(cstar_opp_stats5);
        if (h_cstar_opp5 != nullptr) {
            (void)cudaFreeHost(h_cstar_opp5);
            h_cstar_opp5 = nullptr;
        }
        if (cstar_opp_ev != nullptr) {
            (void)cudaEventDestroy(cstar_opp_ev);
            cstar_opp_ev = nullptr;
        }
        fr(q_rk4_opp_tgt_mb);
        fr(q_rk4_opp_mask_mb);
        fr(tv_q_rk4_opp_mb);
        fr(boot_desc_c);
        fr(boot_offs);
        fr(boot_lc);
        fr(boot_beh_logp);
        fr(boot_v_exp_abs);
        fr(cstar_stats8);
        if (h_cstar_pinned != nullptr) {
            (void)cudaFreeHost(h_cstar_pinned);
            h_cstar_pinned = nullptr;
        }
        fr(chance_cv4);
        fr(score_wt);
        fr(aivat_states);
        fr(aivat_states_b);
        fr(aivat_delta_ch);
        fr(aivat_w_lag);
        fr(aivat_gram463);
        if (h_aivat_gram_pinned != nullptr) {
            (void)cudaFreeHost(h_aivat_gram_pinned);
            h_aivat_gram_pinned = nullptr;
        }
        if (h_aivat_w_pinned != nullptr) {
            (void)cudaFreeHost(h_aivat_w_pinned);
            h_aivat_w_pinned = nullptr;
        }
        if (aivat_gram_ev != nullptr) {
            (void)cudaEventDestroy(aivat_gram_ev);
            aivat_gram_ev = nullptr;
        }
        fr(kd_t);
        fr(kd_g);
        fr(kd_dealer);
        fr(kd_cnt);
        if (h_kd_cnt_pinned != nullptr) {
            (void)cudaFreeHost(h_kd_cnt_pinned);
            h_kd_cnt_pinned = nullptr;
        }
        fr(imag_tok71);
        fr(imag_desc_dense);
        fr(imag_tok_pub);
        fr(imag_tok_priv);
        fr(imag_tok_ext);
        fr(imag_v_real);
        fr(imag_v_sum);
        if (h_tc_pinned != nullptr) {
            (void)cudaFreeHost(h_tc_pinned);
            h_tc_pinned = nullptr;
        }
        if (h_metrics_pinned != nullptr) {
            (void)cudaFreeHost(h_metrics_pinned);
            h_metrics_pinned = nullptr;
        }
        if (h_sd_pinned != nullptr) {
            (void)cudaFreeHost(h_sd_pinned);
            h_sd_pinned = nullptr;
        }
        if (h_diag_f64_pinned != nullptr) {
            (void)cudaFreeHost(h_diag_f64_pinned);
            h_diag_f64_pinned = nullptr;
        }
    }
};

int compute_imag_cap(int games, int horizon) {
    const std::int64_t dec = static_cast<std::int64_t>(games) * static_cast<std::int64_t>(horizon);
    const int raw = static_cast<int>(dec / 16LL);
    const int aligned = (raw + 31) & ~31;
    const int dec_cap = static_cast<int>((dec / 64LL + 31LL) & ~31LL);
    const int upper = std::max(4096, std::max(games * 4, dec_cap));
    return std::max(64, std::min(upper, aligned));
}

int pick_imag_pad_batch(int chunk, int chunk_max, int avail_rows) noexcept {
    const int lim = std::min(chunk_max, avail_rows);
    if (chunk >= lim) {
        return chunk;
    }
    int pad_b = chunk;
    if (chunk <= 256) {
        pad_b = 256;
    } else if (chunk <= 512) {
        pad_b = 512;
    } else if (chunk <= 1024) {
        pad_b = 1024;
    } else {
        pad_b = 2048;
    }
    if (pad_b > lim) {
        return (lim >= 256) ? lim : chunk;
    }
    return std::max(chunk, pad_b);
}

struct ImagDealEvalCtx {
    mahcu::CudaBatch* imag_batch = nullptr;
    RlRolloutArena* rb = nullptr;
    V72ModelParams* privq_ema = nullptr;
    V72ModelWorkspace* ws_privq = nullptr;
    const mahcu::EngineConfig* ecfg = nullptr;
    V72PayoffVec payoff_vec{};
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool multi_lambda = false;
    int games = 0;
    int imag_m = 0;
    float eff_gamma = 1.0F;
    U64 rng_seed = 0ULL;
    U64 rng_step = 0ULL;
    bool imag_deal_anti = false;
    cudaEvent_t kd_cnt_ready_ev = nullptr;
};

int run_imag_deal_cv_pass(const ImagDealEvalCtx& ctx, cudaStream_t stream) {
    if (ctx.imag_m <= 0 || ctx.imag_batch == nullptr || ctx.rb == nullptr ||
        ctx.rb->imag_cap <= 0) {
        return 0;
    }
    auto& rb = *ctx.rb;
    if (ctx.kd_cnt_ready_ev != nullptr) {
        ck(cudaEventSynchronize(ctx.kd_cnt_ready_ev), "gh200 imag sync kd_cnt");
    } else {
        ck(cudaMemcpyAsync(
               rb.h_kd_cnt_pinned,
               rb.kd_cnt,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "imag d2h kd_cnt");
        ck(cudaStreamSynchronize(stream), "imag sync kd_cnt");
    }
    const int n_kd = std::min<int>(static_cast<int>(*rb.h_kd_cnt_pinned), rb.imag_cap);
    if (n_kd <= 0) {
        return 0;
    }
    ck(cudaMemsetAsync(rb.imag_v_sum, 0, static_cast<Sz>(n_kd) * 4U * sizeof(float), stream),
       "imag zero v_sum");

    mahcu::PacketV72DenseViews ipv{};
    ipv.tok_v71_bf16 = rb.imag_tok71;
    ipv.desc_i8 = rb.imag_desc_dense;
    ipv.tok_v72_pub_bf16 = rb.imag_tok_pub;
    ipv.tok_v72_priv_bf16 = rb.imag_tok_priv;
    const bool q_v73 = ctx.privq_ema->cfg.is_v73_wire();
    if (q_v73) {
        ipv.tok_ext_bf16 = rb.imag_tok_ext;
    }
    ipv.max_events = ctx.privq_ema->cfg.effective_max_events();
    ipv.enable_s3_equiv = ctx.privq_ema->cfg.enable_s3_equiv;
    const int chunk_max = std::max(1, std::min(ctx.ws_privq->max_batch, 2048));

    auto eval_pass = [&](bool is_real) {
        ctx.imag_batch->encode_packet_v72_dense_async(ipv, stream, n_kd);
        if (ctx.multi_lambda) {
            launch_v72_imag_deal_stamp_lambda(
                {rb.imag_tok_priv, rb.kd_g, rb.lane_lid, rb.lane_lambda, n_kd},
                stream
            );
        }
        for (int off = 0; off < n_kd; off += chunk_max) {
            const int chunk = std::min(chunk_max, n_kd - off);
            // Bucket variable final remainder into fixed power-of-2 sizes {256, 512, 1024, 2048}
            // so GH200 backbone CUDA Graphs never recapture per generation (zero math change:
            // padded tail is zero-filled for initcheck and accum_val reads only [0 .. chunk - 1]).
            const int pad_b = pick_imag_pad_batch(chunk, chunk_max, rb.imag_cap - off);
            if (pad_b > chunk) {
                const Sz pad_rows = static_cast<Sz>(pad_b - chunk);
                const Sz tail_off = static_cast<Sz>(off + chunk);
                ck(cudaMemsetAsync(
                       rb.imag_tok_priv + tail_off * static_cast<Sz>(kV72PrivWireFloats),
                       0,
                       pad_rows * static_cast<Sz>(kV72PrivWireFloats) * sizeof(std::uint16_t),
                       stream
                   ),
                   "imag zero pad tok_priv");
                if (q_v73 && rb.imag_tok_ext != nullptr) {
                    ck(cudaMemsetAsync(
                           rb.imag_tok_ext +
                               tail_off * static_cast<Sz>(kV72SeqLen * kV73TokExtCols),
                           0,
                           pad_rows * static_cast<Sz>(kV72SeqLen * kV73TokExtCols) *
                               sizeof(std::uint16_t),
                           stream
                       ),
                       "imag zero pad tok_ext");
                }
            }
            V72ForwardInput fin{};
            fin.batch = pad_b;
            fin.total_cands = 0;
            fin.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.imag_tok_priv + static_cast<Sz>(off) * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (q_v73 && rb.imag_tok_ext != nullptr) {
                fin.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.imag_tok_ext +
                    static_cast<Sz>(off) * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
            }
            fin.events_u32 = nullptr;
            fin.event_lens = nullptr;
            fin.event_seq_len = 0;
            fin.event_stride = 0;
            fin.skip_value_head = false;
            fin.skip_belief_heads = true;
            fin.q_payoff = ctx.payoff_vec;
            V72ForwardOutput fout{};
            v72_model_forward(*ctx.privq_ema, *ctx.ws_privq, fin, fout, false, stream);
            launch_v72_imag_deal_accum_val(
                {fout.rank4_logits,
                 rb.kd_dealer,
                 rb.kd_g,
                 ctx.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.imag_v_real,
                 rb.imag_v_sum,
                 off,
                 chunk,
                 ctx.uma_lambda,
                 ctx.utility_mode,
                 is_real},
                stream
            );
        }
    };

    eval_pass(true);
    for (int m = 1; m <= ctx.imag_m; ++m) {
        mahcu::imag_deal_reshuffle_async(
            *ctx.imag_batch,
            {n_kd,
             ctx.rng_seed,
             ctx.rng_step,
             static_cast<U32>(m),
             ctx.ecfg->rules.enable_ura_dora,
             ctx.ecfg->rules.enable_special_abortive_draw,
             ctx.imag_deal_anti},
            stream
        );
        eval_pass(false);
    }
    launch_v72_imag_deal_scatter_cv(
        {rb.kd_t,
         rb.kd_g,
         rb.imag_v_real,
         rb.imag_v_sum,
         rb.chance_cv4,
         n_kd,
         ctx.games,
         ctx.imag_m,
         ctx.eff_gamma,
         rb.aivat_delta_ch,
         rb.aivat_w_lag},
        stream
    );
    return n_kd;
}

struct Gh200RlSyncState {
    Gh200RlSyncState() = default;
    Gh200RlSyncState(const Gh200RlSyncState&) = delete;
    Gh200RlSyncState& operator=(const Gh200RlSyncState&) = delete;

    cudaEvent_t tc_ev = nullptr;
    cudaEvent_t fork_d2h_ev = nullptr;
    cudaEvent_t tv_ready_ev = nullptr;
    cudaEvent_t ep0_ev = nullptr;
    cudaEvent_t kd_cnt_ev = nullptr;
    cudaEvent_t cstar_ev = nullptr;
    float* h_ep0_pin = nullptr;
    U32* h_tv_pin = nullptr;
    float* h_tv_loss_pin = nullptr;
    std::uint8_t* h_fork_u8_pin = nullptr;
    float* h_fork_f32_pin = nullptr;

    void init(int num_forks) {
        ck(cudaEventCreateWithFlags(&tc_ev, cudaEventDisableTiming), "gh200 tc_ev");
        ck(cudaEventCreateWithFlags(&fork_d2h_ev, cudaEventDisableTiming), "gh200 fork_ev");
        ck(cudaEventCreateWithFlags(&tv_ready_ev, cudaEventDisableTiming), "gh200 tv_ev");
        ck(cudaEventCreateWithFlags(&ep0_ev, cudaEventDisableTiming), "gh200 ep0_ev");
        ck(cudaEventCreateWithFlags(&kd_cnt_ev, cudaEventDisableTiming), "gh200 kd_cnt_ev");
        ck(cudaEventCreateWithFlags(&cstar_ev, cudaEventDisableTiming), "gh200 cstar_ev");
        ck(cudaMallocHost(&h_ep0_pin, 6U * sizeof(float)), "gh200 ep0_pin");
        ck(cudaMallocHost(&h_tv_pin, 4U * sizeof(U32)), "gh200 tv_pin");
        ck(cudaMallocHost(&h_tv_loss_pin, 7U * sizeof(float)), "gh200 tv_loss_pin");
        if (num_forks > 0) {
            ck(cudaMallocHost(&h_fork_u8_pin, static_cast<Sz>(num_forks) * 2U), "gh200 fork_u8");
            ck(cudaMallocHost(&h_fork_f32_pin, static_cast<Sz>(num_forks) * 6U * sizeof(float)),
               "gh200 fork_f32");
        }
    }

    ~Gh200RlSyncState() {
        auto de = [](cudaEvent_t& e) {
            if (e != nullptr) {
                (void)cudaEventDestroy(e);
                e = nullptr;
            }
        };
        auto fh = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
                p = nullptr;
            }
        };
        de(tc_ev);
        de(fork_d2h_ev);
        de(tv_ready_ev);
        de(ep0_ev);
        de(kd_cnt_ev);
        de(cstar_ev);
        fh(h_ep0_pin);
        fh(h_tv_pin);
        fh(h_tv_loss_pin);
        fh(h_fork_u8_pin);
        fh(h_fork_f32_pin);
    }
};

void rl_adam_step_model(
    V72ModelParams& model,
    RlAdamState& adam,
    const float* anchor_f32,
    float lr,
    float anchor_wd,
    float max_grad_norm,
    int step_idx,
    cudaStream_t stream,
    float beta2 = 0.95F,
    bool cautious_mask = false,
    bool cautious_wd = false,
    bool skip_simbav2_proj = false
) {
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        model.grad_f32,
        0U,
        model.muon_numel,
        model.total_numel,
        model.total_numel,
        adam.grad_norm_sq4,
        adam.nonfinite,
        stream
    );
    v72_accum_opt_gen_stats(adam.grad_norm_sq4, adam.nonfinite, stream);
    const int s = std::max(1, step_idx);
    RlAdamWAnchorConfig ac{};
    ac.numel = model.total_numel;
    ac.lr = lr;
    ac.beta1 = 0.9F;
    ac.beta2 = beta2;
    ac.eps = 1.0e-8F;
    ac.anchor_wd = anchor_wd;
    ac.max_grad_norm = max_grad_norm;
    ac.bc1_inv = 1.0F / (1.0F - std::pow(ac.beta1, static_cast<float>(s)));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, static_cast<float>(s)));
    ac.cautious_mask = cautious_mask;
    ac.cautious_wd = cautious_wd;

    RlAdamWAnchorViews av{};
    av.param_f32 = model.master_f32;
    av.param_bf16 = model.weight_bf16;
    av.anchor_f32 = anchor_f32;
    av.m_f32 = adam.m;
    av.v_f32 = adam.v;
    av.grad_f32 = model.grad_f32;
    av.d_grad_norm_sq = adam.grad_norm_sq4;
    av.d_nonfinite = adam.nonfinite;
    av.wd_mask = adam.wd_mask;
    launch_v72_rl_cautious_adamw_anchor(ac, av, stream);

    if (!skip_simbav2_proj) {
        const int W = model.cfg.width;
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            model.f32.w_sb1,
            model.bf16.w_sb1,
            1.0e-6F,
            stream,
            adam.nonfinite
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            model.f32.w_sb2,
            model.bf16.w_sb2,
            1.0e-6F,
            stream,
            adam.nonfinite
        );
    }
}

void sync_eval_clone_from_ema(const V72ModelParams& src, V72ModelParams& dst, cudaStream_t stream) {
    ck(cudaMemcpyAsync(
           dst.master_f32,
           src.ema_f32,
           src.total_numel * sizeof(float),
           cudaMemcpyDeviceToDevice,
           stream
       ),
       "sync ema clone");
    dst.sync_bf16_from_f32(stream);
}

float rl_scheduled_lr(
    float base_lr,
    float min_ratio,
    int rl_gen,
    int warmup_gens,
    int total_rl_gens
) noexcept {
    if (warmup_gens > 0 && rl_gen <= warmup_gens) {
        return base_lr * (static_cast<float>(rl_gen) / static_cast<float>(warmup_gens));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    const int decay = std::max(1, total_rl_gens - warmup_gens);
    const float t = std::min(
        1.0F,
        static_cast<float>(std::max(0, rl_gen - warmup_gens)) / static_cast<float>(decay)
    );
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

float rl_scheduled_ent_scale(float start_s, float end_s, int rl_gen, int total_rl_gens) noexcept {
    const float s0 = std::max(0.0F, start_s);
    if (end_s < 0.0F) {
        return s0;
    }
    const float s1 = std::max(0.0F, end_s);
    const int denom = std::max(1, total_rl_gens - 1);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, rl_gen - 1)) / static_cast<float>(denom));
    return s1 + (s0 - s1) * 0.5F * (1.0F + std::cos(3.1415926535F * t));
}

float rolling_p95(std::vector<float>& ring, float sample, std::size_t max_window = 64U) {
    if (ring.size() >= max_window) {
        ring.erase(ring.begin());
    }
    ring.push_back(sample);
    std::vector<float> tmp = ring;
    std::sort(tmp.begin(), tmp.end());
    const std::size_t idx = std::min(
        tmp.size() - 1U,
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(tmp.size())) - 1.0)
    );
    return tmp[idx];
}

// VR-1E: Standalone Frozen Split-Batch Gradient SNR Bench (`--bench-grad-snr K`)
// Measures unbiased pooled ratio-of-means SNR_B = 2*rho / (1 - rho) and
// SNR_per_sec = SNR_B / wave_sec across K independent half-batch pairs (A_k, B_k)
// with frozen weights (zero optimizer mutation!).
V72RlSummary run_v72_grad_snr_bench(const V72RlConfig& cfg) {
    if (cfg.bench_grad_snr <= 0 || cfg.games <= 0 || cfg.horizon <= 0) {
        throw std::invalid_argument(
            "run_v72_grad_snr_bench: bench_grad_snr/games/horizon must be > 0"
        );
    }
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(
        cfg.privq_factorization_a
    );
    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_grad_snr_bench: load_tables failed: " + tbl_err);
    }

    const int K = cfg.bench_grad_snr;
    const int B_half = std::max(1, cfg.games / 2);
    const int T = cfg.horizon;
    const Sz bu = static_cast<Sz>(B_half);
    const int cap_cands = B_half * 64;
    const Sz ccu = static_cast<Sz>(cap_cands);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    const U64 seed_a = mahcu::mix_u64(cfg.seed ^ 0xA11CE7201ULL);
    const U64 seed_b = mahcu::mix_u64(cfg.seed ^ 0xB0B72002ULL);
    mahcu::CudaBatch batch_a(tables_owner.view, ecfg, B_half, seed_a, false);
    mahcu::CudaBatch batch_b(tables_owner.view, ecfg, B_half, seed_b, false);

    const V72ModelConfig acfg = make_rl_actor_cfg(cfg);
    const V72ModelConfig qcfg = make_rl_privq_cfg(cfg, acfg);
    const bool is_v73 = acfg.is_v73_wire() || qcfg.is_v73_wire();
    const int ev_stride = acfg.effective_max_events();
    const Sz ev_s = static_cast<Sz>(ev_stride);
    const bool qboost4_active = cfg.qboost_4seat && cfg.dist_q_rank4;
    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    const bool has_actor_ckpt = !cfg.init_actor_ckpt.empty() &&
        cfg.init_actor_ckpt != "__scratch__" && cfg.init_actor_ckpt != "__synthetic__";
    const bool is_scratch =
        cfg.from_scratch || cfg.init_actor_ckpt.empty() || cfg.init_actor_ckpt == "__scratch__";
    const bool need_bc_kl = (cfg.kl_bc_beta > 0.0F);

    V72ModelParams actor;
    V72ModelParams actor_bc;
    V72ModelParams actor_ema;
    V72ModelParams privq;
    V72ModelParams privq_ema;
    actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
    if (has_actor_ckpt) {
        actor.load_safetensors(cfg.init_actor_ckpt, false);
    }
    if (need_bc_kl) {
        actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    }
    actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
    if (!cfg.init_privq_ckpt.empty()) {
        privq.load_safetensors(cfg.init_privq_ckpt, false);
    }
    privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);

    ScopedCudaStream stream_guard;
    const cudaStream_t stream = stream_guard.get();
    if (cfg.init_privq_ckpt.empty() && has_actor_ckpt) {
        privq.init_privq_from_actor(actor, stream);
    }
    if (!cfg.init_actor_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "snr sync actor ema");
        actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               actor.ema_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr actor ema");
    }
    if (!cfg.init_privq_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "snr sync privq ema");
        privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               privq.ema_f32,
               privq.master_f32,
               privq.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr privq ema");
    }
    if (need_bc_kl) {
        ck(cudaMemcpyAsync(
               actor_bc.master_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr actor bc");
        actor_bc.sync_bf16_from_f32(stream);
    }
    sync_eval_clone_from_ema(actor, actor_ema, stream);
    sync_eval_clone_from_ema(privq, privq_ema, stream);

    V72ModelWorkspace ws_actor;
    V72ModelWorkspace ws_privq;
    ws_actor.allocate(acfg, B_half, cap_cands, false, false);
    ws_privq.allocate(qcfg, B_half, cap_cands, true, qboost4_active);

    RlRolloutArena rb;
    rb.allocate(T, B_half, 1, need_bc_kl, ev_stride, is_v73, false, false);
    rb.allocate_vr(qboost4_active, cfg.unify_trunc_head, cfg.adaptive_dr_cstar, 0);
    const int imag_cap = (cfg.imag_deal_m > 0) ? compute_imag_cap(B_half, T) : 0;
    rb.allocate_vr2(cfg.aivat_in_rl, cfg.aivat_in_rl, imag_cap);
    std::unique_ptr<mahcu::CudaBatch> imag_batch;
    if (imag_cap > 0) {
        imag_batch = std::make_unique<mahcu::CudaBatch>(
            tables_owner.view,
            ecfg,
            imag_cap,
            cfg.seed ^ 0x1A6DEA1ULL,
            false
        );
        imag_batch->reset_with_epoch_async(cfg.seed ^ 0x1A6DEA1ULL, stream);
    }

    std::vector<std::unique_ptr<V72ModelParams>> league_models;
    std::vector<std::uint8_t> league_slot_model;
    std::unique_ptr<V72ModelWorkspace> ws_league;
    if (!cfg.league_ckpts.empty()) {
        if (cfg.league_ckpts.size() == 1U && cfg.league_ckpts[0] == "__synthetic_league__") {
            for (int m = 0; m < 3; ++m) {
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        } else {
            for (const auto& ckpt : cfg.league_ckpts) {
                if (ckpt == "__self__") {
                    league_slot_model.push_back(255U);
                    continue;
                }
                if (league_models.size() >= 4U) {
                    continue;
                }
                const int m = static_cast<int>(league_models.size());
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                if (ckpt != "__synthetic__") {
                    pm->load_safetensors(ckpt, false);
                }
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        }
    }
    const bool has_league = !league_models.empty();
    if (has_league) {
        const std::vector<std::uint8_t> h_osm = v72_build_league_seat_table(
            B_half,
            static_cast<int>(league_models.size()),
            league_slot_model,
            cfg.league_balanced_tables,
            cfg.league_1v3_frac,
            cfg.seed,
            cfg.league_self_frac
        );
        const int lg_slice_start =
            std::clamp(v72_league_active_slice_start(h_osm, B_half), 0, B_half);
        const int lg_slice_len = B_half - lg_slice_start;
        const bool lg_use_slice = (lg_slice_start > 0 && lg_slice_len >= 256);
        const U32 lg_opp_cap = lg_use_slice
            ? static_cast<U32>(std::min<std::uint64_t>(
                  static_cast<std::uint64_t>(rb.cap_cands),
                  static_cast<std::uint64_t>(lg_slice_len) * static_cast<std::uint64_t>(125U)
              ))
            : rb.cap_cands;
        rb.allocate_league(lg_slice_start, lg_slice_len, lg_opp_cap);
        ws_league = std::make_unique<V72ModelWorkspace>();
        ws_league->allocate(
            acfg,
            rb.use_league_slice ? rb.league_slice_len : B_half,
            static_cast<int>(rb.opp_cap_cands),
            true
        );
        ck(cudaMemcpyAsync(
               rb.opp_seat_model,
               h_osm.data(),
               h_osm.size(),
               cudaMemcpyHostToDevice,
               stream
           ),
           "snr h2d osm");
    }

    float* d_grad_a = nullptr;
    double* d_dot4 = nullptr;
    ck(cudaMalloc(&d_grad_a, actor.total_numel * sizeof(float)), "snr d_grad_a");
    ck(cudaMalloc(&d_dot4, 4U * sizeof(double)), "snr d_dot4");

    struct SnrBufGuard {
        float* ga = nullptr;
        double* d4 = nullptr;

        SnrBufGuard() = default;
        SnrBufGuard(const SnrBufGuard&) = delete;
        SnrBufGuard& operator=(const SnrBufGuard&) = delete;

        ~SnrBufGuard() {
            if (ga != nullptr) {
                (void)cudaFree(ga);
            }
            if (d4 != nullptr) {
                (void)cudaFree(d4);
            }
        }
    } snr_guard;

    snr_guard.ga = d_grad_a;
    snr_guard.d4 = d_dot4;
    // Synchronize the active stream before unwinding snr_guard and rb pinned host allocations.
    ScopedStreamSyncGuard stream_sync_guard(stream);

    auto next_seed = [](U64 base, U64& ep_ctr) -> U64 {
        const U64 e = ep_ctr++;
        return mahcu::mix_u64(
            mahcu::mix_u64(base) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0x5A72C001ULL)
        );
    };
    U64 ep_a = 1ULL;
    U64 ep_b = 1ULL;
    batch_a.reset_with_epoch_async(next_seed(seed_a, ep_a), stream);
    batch_b.reset_with_epoch_async(next_seed(seed_b, ep_b), stream);
    if (cfg.aivat_in_rl) {
        mahcu::aivat_rl_sync_reset_lanes_async(batch_a, rb.aivat_states, nullptr, stream);
        mahcu::aivat_rl_sync_reset_lanes_async(batch_b, rb.aivat_states_b, nullptr, stream);
    }

    const float eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
    const float alpha_q_eval = cfg.alpha_q_end;
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    double ema_cstar_num[4] = {0.0, 0.0, 0.0, 0.0};
    double ema_cstar_den[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_cstar_ema[4] = {false, false, false, false};
    float aivat_w_l2 = 0.0F;
    int wave_imag_deal_n = 0;
    int last_imag_deal_n = 0;

    std::vector<int> tc_per_t(static_cast<Sz>(T), 0);
    std::vector<int> ev_per_t(static_cast<Sz>(T), 0);
    U64 rng_tick = 0ULL;

    const bool vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    const float init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active && rb.h_aivat_w_pinned != nullptr) {
        for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
            rb.h_aivat_w_pinned[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "snr init vr2 w");
    }

    auto run_half = [&](mahcu::CudaBatch& cur_batch,
                        mahcu::AivatLaneState* cur_aivat_states,
                        U64 base_seed,
                        U64& ep_ctr,
                        U32 stream_salt,
                        bool compute_grad,
                        bool accum_cstar,
                        bool need_gae,
                        bool accum_aivat) {
        const float* beh_base = has_league ? rb.beh_logp : rb.old_logp;
        if (vr2_active) {
            ck(cudaMemsetAsync(
                   rb.chance_cv4,
                   0,
                   static_cast<Sz>(T) * bu * 4U * sizeof(float),
                   stream
               ),
               "snr zero cv4");
            ck(cudaMemsetAsync(
                   rb.aivat_delta_ch,
                   0,
                   static_cast<Sz>(T) * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                   stream
               ),
               "snr zero delta21");
        }
        if (cfg.imag_deal_m > 0) {
            ck(cudaMemsetAsync(rb.kd_cnt, 0, sizeof(U32), stream), "snr zero kd_cnt");
        }
        for (int t = 0; t < T; ++t) {
            const Sz tu = static_cast<Sz>(t);
            auto* pub_t = rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats);
            auto* priv_t = rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats);
            auto* ev_t = rb.events_u32 + tu * bu * ev_s;
            auto* evl_t = rb.event_lens + tu * bu;
            auto* desc_t = rb.desc_compact + tu * ccu * 16U;
            auto* off_t = rb.offsets + tu * bu;
            auto* lc_t = rb.lc + tu * bu;
            cur_batch.extract_lane_rollout_meta_async(rb.meta_pre, B_half, stream);
            const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
            mahcu::PacketV72DenseViews pv{};
            pv.tok_v71_bf16 = rb.tok71_tmp;
            pv.desc_i8 = rb.desc_dense_tmp;
            pv.tok_v72_pub_bf16 = pub_t;
            pv.events_u32 = any_eg ? ev_t : nullptr;
            pv.event_lens = any_eg ? evl_t : nullptr;
            pv.tok_v72_priv_bf16 = priv_t;
            if (is_v73) {
                pv.tok_ext_bf16 =
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
                pv.cand_feat_bf16 = rb.cand_feat_d;
            }
            pv.max_events = ev_stride;
            pv.enable_s3_equiv = acfg.enable_s3_equiv;
            cur_batch.encode_packet_v72_dense_async(pv, stream);
            ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "snr zero tc2");
            v72_rl_compact_desc_kernel<<<
                static_cast<unsigned int>((B_half + 3) / 4),
                128U,
                0U,
                stream>>>(
                {rb.desc_dense_tmp,
                 any_eg ? evl_t : nullptr,
                 desc_t,
                 off_t,
                 lc_t,
                 rb.d_tc_tmp,
                 B_half,
                 rb.cap_cands,
                 is_v73 ? rb.cand_feat_d : nullptr,
                 is_v73 ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)) : nullptr}
            );
            ck(cudaGetLastError(), "snr compact desc");
            ck(cudaMemcpyAsync(
                   rb.h_tc_pinned,
                   rb.d_tc_tmp,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "snr d2h tc2");
            ck(cudaStreamSynchronize(stream), "snr sync tc2");
            const int tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
            const int max_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
            tc_per_t[tu] = tc;
            ev_per_t[tu] = max_ev;
            if (tc <= 0) {
                ck(cudaMemsetAsync(rb.valid_step + tu * bu, 0, bu, stream), "snr zero valid tc0");
                cur_batch.reset_with_epoch_async(next_seed(base_seed, ep_ctr), stream);
                if (cfg.aivat_in_rl) {
                    mahcu::aivat_rl_sync_reset_lanes_async(
                        cur_batch,
                        cur_aivat_states,
                        nullptr,
                        stream
                    );
                }
                continue;
            }
            V72ForwardInput fin_a{};
            fin_a.batch = B_half;
            fin_a.total_cands = tc;
            fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(pub_t);
            if (acfg.is_v73_wire()) {
                fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                    rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                );
            }
            fin_a.desc_i8 = desc_t;
            fin_a.offsets = off_t;
            fin_a.legal_count = lc_t;
            fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0) ? ev_t : nullptr;
            fin_a.event_lens = (acfg.enable_event_gru && max_ev > 0) ? evl_t : nullptr;
            fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_a.skip_value_head = true;
            fin_a.skip_belief_heads = true;
            fin_a.skip_q_pub_head = true;
            if (has_league && rb.use_league_slice) {
                RlLeagueSlicePackArgs lpa{};
                lpa.desc_compact_in = desc_t;
                lpa.cand_feat_in = acfg.is_v73_wire()
                    ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                    : nullptr;
                lpa.offsets_in = off_t;
                lpa.lc_in = lc_t;
                lpa.opp_desc_out = rb.opp_desc_c;
                lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rb.opp_cand_feat_c : nullptr;
                lpa.opp_offsets_out = rb.opp_offsets;
                lpa.d_tc_opp_out = rb.d_tc_opp;
                lpa.slice_start = rb.league_slice_start;
                lpa.slice_len = rb.league_slice_len;
                lpa.opp_cap_cands = rb.opp_cap_cands;
                launch_v72_league_slice_pack_cands(lpa, stream);
                ck(cudaMemcpyAsync(
                       rb.h_tc_opp_pin,
                       rb.d_tc_opp,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "snr d2h tc_opp");
                ck(cudaEventRecord(rb.league_tc_ev, stream), "snr rec league_tc_ev");
            }
            V72ForwardOutput fout_a{};
            v72_model_forward(actor, ws_actor, fin_a, fout_a, false, stream);
            ++rng_tick;
            launch_v72_logsoftmax_sample(
                {B_half, inv_tau, rng_tick, base_seed, stream_salt},
                {fout_a.action_logits,
                 desc_t,
                 off_t,
                 lc_t,
                 rb.old_logp + tu * ccu,
                 rb.chosen_idx + tu * bu,
                 rb.actions_tmp,
                 rb.cat_win + tu * bu,
                 nullptr,
                 (rb.score_wt != nullptr) ? (rb.score_wt + tu * bu) : nullptr,
                 nullptr,
                 nullptr,
                 fin_a.tokens_bf16},
                stream
            );
            if (has_league) {
                const int n_lm = static_cast<int>(league_models.size());
                if (rb.use_league_slice) {
                    ck(cudaEventSynchronize(rb.league_tc_ev), "snr sync league_tc_ev");
                    const int tc_opp =
                        static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                    if (tc_opp <= 0) {
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_pre,
                             rb.opp_seat_model,
                             off_t,
                             lc_t,
                             rb.old_logp + tu * ccu,
                             nullptr,
                             nullptr,
                             nullptr,
                             rb.actions_tmp,
                             rb.chosen_idx + tu * bu,
                             rb.beh_logp + tu * ccu,
                             rb.hero_mask + tu * bu,
                             B_half,
                             0,
                             0},
                            rb.opp_offsets,
                            rb.league_slice_start,
                            stream
                        );
                    } else {
                        const V72ForwardInput fin_opp = make_league_slice_fwd_input(
                            fin_a,
                            rb.league_slice_start,
                            rb.league_slice_len,
                            tc_opp,
                            ev_s,
                            rb.opp_desc_c,
                            rb.opp_cand_feat_c,
                            rb.opp_offsets,
                            acfg.is_v73_wire()
                        );
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *league_models[static_cast<Sz>(m)],
                                *ws_league,
                                fin_opp,
                                fout_lg,
                                false,
                                stream
                            );
                            ++rng_tick;
                            launch_v72_logsoftmax_sample(
                                {rb.league_slice_len,
                                 inv_tau,
                                 rng_tick,
                                 base_seed,
                                 stream_salt + static_cast<U32>(m + 1)},
                                {fout_lg.action_logits,
                                 rb.opp_desc_c,
                                 rb.opp_offsets,
                                 lc_t + static_cast<Sz>(rb.league_slice_start),
                                 rb.opp_logp_tmp,
                                 rb.opp_chosen_idx_tmp,
                                 rb.opp_actions_tmp,
                                 nullptr},
                                stream
                            );
                            launch_v72_rl_league_merge_slice(
                                {rb.meta_pre,
                                 rb.opp_seat_model,
                                 off_t,
                                 lc_t,
                                 rb.old_logp + tu * ccu,
                                 rb.opp_logp_tmp,
                                 rb.opp_chosen_idx_tmp,
                                 rb.opp_actions_tmp,
                                 rb.actions_tmp,
                                 rb.chosen_idx + tu * bu,
                                 rb.beh_logp + tu * ccu,
                                 rb.hero_mask + tu * bu,
                                 B_half,
                                 m,
                                 m},
                                rb.opp_offsets,
                                rb.league_slice_start,
                                stream
                            );
                        }
                    }
                } else {
                    for (int m = 0; m < n_lm; ++m) {
                        V72ForwardOutput fout_lg{};
                        v72_model_forward(
                            *league_models[static_cast<Sz>(m)],
                            *ws_league,
                            fin_a,
                            fout_lg,
                            false,
                            stream
                        );
                        ++rng_tick;
                        launch_v72_logsoftmax_sample(
                            {B_half,
                             inv_tau,
                             rng_tick,
                             base_seed,
                             stream_salt + static_cast<U32>(m + 1)},
                            {fout_lg.action_logits,
                             desc_t,
                             off_t,
                             lc_t,
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             nullptr},
                            stream
                        );
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_pre,
                             rb.opp_seat_model,
                             off_t,
                             lc_t,
                             rb.old_logp + tu * ccu,
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             rb.actions_tmp,
                             rb.chosen_idx + tu * bu,
                             rb.beh_logp + tu * ccu,
                             rb.hero_mask + tu * bu,
                             B_half,
                             m,
                             m},
                            nullptr,
                            0,
                            stream
                        );
                    }
                }
            }
            if (cfg.aivat_in_rl) {
                for (int s = 0; s < 4; ++s) {
                    cur_batch.aivat_pre_action_ura_async(
                        rb.actions_tmp,
                        cur_aivat_states + static_cast<Sz>(s) * bu,
                        stream
                    );
                }
            }
            cur_batch.step_cohort_async(rb.actions_tmp, stream, true);
            cur_batch.extract_lane_rollout_meta_async(rb.meta_post, B_half, stream);
            v72_rl_reward_delta4_kernel<<<
                static_cast<unsigned int>((B_half + 255) / 256),
                256U,
                0U,
                stream>>>(
                {rb.meta_pre,
                 rb.meta_post,
                 nullptr,
                 rb.actor_seat + tu * bu,
                 rb.valid_step + tu * bu,
                 rb.rewards4 + tu * bu * 4U,
                 rb.ds4_pts + tu * bu * 4U,
                 rb.term_done + tu * bu,
                 rb.kyoku_done + tu * bu,
                 rb.term_rank4_abs + tu * bu * 4U,
                 nullptr,
                 B_half,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.score_shaping_weight,
                 nullptr}
            );
            ck(cudaGetLastError(), "snr reward delta4");
            if (cfg.aivat_in_rl) {
                cur_batch.aivat_observe_post_step_4seat_async({cur_aivat_states, B_half}, stream);
                mahcu::aivat_rl_extract_step_delta_async(
                    {cur_aivat_states,
                     rb.aivat_w_lag,
                     rb.aivat_delta_ch + tu * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                     rb.chance_cv4 + tu * bu * 4U,
                     rb.valid_step + tu * bu,
                     B_half,
                     kV72Vr2RidgeDim},
                    stream
                );
            }
            if (cfg.imag_deal_m > 0) {
                mahcu::imag_deal_capture_step_async(
                    cur_batch,
                    *imag_batch,
                    {rb.valid_step + tu * bu,
                     rb.kyoku_done + tu * bu,
                     rb.term_done + tu * bu,
                     rb.kd_t,
                     rb.kd_g,
                     rb.kd_dealer,
                     rb.kd_cnt,
                     t,
                     rb.imag_cap},
                    stream
                );
            }
            cur_batch.reset_done_lanes_async(next_seed(base_seed, ep_ctr), stream);
            if (cfg.aivat_in_rl) {
                mahcu::aivat_rl_sync_reset_lanes_async(
                    cur_batch,
                    cur_aivat_states,
                    rb.term_done + tu * bu,
                    stream
                );
            }
        }
        if (!compute_grad && !need_gae) {
            return;
        }
        // Sweep 1: PrivQ EMA
        const bool pure_v_priv_snr =
            (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
             !cfg.dr_control_variate && !cfg.kuba_baseline && cfg.q_rk4_weight <= 0.0F &&
             cfg.q_mse_weight <= 0.0F && !cfg.qboost_4seat);
        for (int t = 0; t < T; ++t) {
            const Sz tu = static_cast<Sz>(t);
            const int tc0 = tc_per_t[tu];
            if (tc0 <= 0) {
                continue;
            }
            const int max_ev = ev_per_t[tu];
            V72ForwardInput fin_q{};
            fin_q.batch = B_half;
            fin_q.total_cands = pure_v_priv_snr ? 0 : tc0;
            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (qcfg.is_v73_wire()) {
                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_q.cand_feat_bf16 = pure_v_priv_snr
                    ? nullptr
                    : reinterpret_cast<const Bf16*>(
                          rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                      );
            }
            fin_q.desc_i8 = pure_v_priv_snr ? nullptr : (rb.desc_compact + tu * ccu * 16U);
            fin_q.offsets = pure_v_priv_snr ? nullptr : (rb.offsets + tu * bu);
            fin_q.legal_count = pure_v_priv_snr ? nullptr : (rb.lc + tu * bu);
            fin_q.events_u32 =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_q.event_lens =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_q.skip_value_head = false;
            fin_q.q_payoff = payoff_vec;
            V72ForwardOutput fout_q{};
            v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
            launch_v72_extract_act_rank4_probs(
                B_half,
                fout_q.rank4_logits,
                rb.v_rk4_act + tu * bu * 4U,
                stream
            );
            if (!pure_v_priv_snr) {
                ck(cudaMemcpyAsync(
                       rb.q_priv + tu * ccu,
                       fout_q.action_logits,
                       static_cast<Sz>(tc0) * sizeof(float),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "snr cpy q");
            }
            if (cfg.use_q_boost) {
                launch_v72_compute_v_exp(
                    B_half,
                    {fin_q.offsets,
                     fin_q.legal_count,
                     beh_base + tu * ccu,
                     rb.q_priv + tu * ccu,
                     rb.v_exp + tu * bu,
                     rb.chosen_idx + tu * bu,
                     rb.q_chosen + tu * bu,
                     qboost4_active ? fout_q.action_q4_rel : nullptr,
                     qboost4_active ? (rb.v_exp4_rel + tu * bu * 4U) : nullptr,
                     qboost4_active ? (rb.q_chosen4_rel + tu * bu * 4U) : nullptr},
                    stream
                );
            } else {
                launch_v72_compute_v_state_from_rk4(
                    B_half,
                    rb.v_rk4_act + tu * bu * 4U,
                    nullptr,
                    cfg.utility_mode,
                    cfg.uma_lambda,
                    rb.v_exp + tu * bu,
                    stream
                );
            }
        }
        // Actor EMA & optional BC ref logp sweeps
        auto ref_sweep = [&](const V72ModelParams& ref_m, float* dst_lp) {
            for (int t = 0; t < T; ++t) {
                const Sz tu = static_cast<Sz>(t);
                const int tc0 = tc_per_t[tu];
                if (tc0 <= 0) {
                    continue;
                }
                const int max_ev = ev_per_t[tu];
                V72ForwardInput fin_r{};
                fin_r.batch = B_half;
                fin_r.total_cands = tc0;
                fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
                );
                if (acfg.is_v73_wire()) {
                    fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                        rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                    );
                    fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                        rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                    );
                }
                fin_r.desc_i8 = rb.desc_compact + tu * ccu * 16U;
                fin_r.offsets = rb.offsets + tu * bu;
                fin_r.legal_count = rb.lc + tu * bu;
                fin_r.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                    ? (rb.events_u32 + tu * bu * ev_s)
                    : nullptr;
                fin_r.event_lens =
                    (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
                fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_r.skip_value_head = true;
                fin_r.skip_belief_heads = true;
                fin_r.skip_q_pub_head = true;
                V72ForwardOutput fout_r{};
                v72_model_forward(ref_m, ws_actor, fin_r, fout_r, false, stream);
                launch_v72_logsoftmax_sample(
                    {B_half, 0.0F, 0ULL},
                    {fout_r.action_logits,
                     nullptr,
                     fin_r.offsets,
                     fin_r.legal_count,
                     dst_lp + tu * ccu,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr},
                    stream
                );
            }
        };
        if (cfg.kl_ema_beta > 0.0F) {
            ref_sweep(actor_ema, rb.ema_logp);
        }
        if (need_bc_kl) {
            ref_sweep(actor_bc, rb.bc_logp);
        }
        // Post-horizon bootstrap (V_state or VR-1C unified Q_scorer)
        cur_batch.extract_lane_rollout_meta_async(rb.meta_post, B_half, stream);
        const bool eff_unify_trunc = cfg.unify_trunc_head && cfg.use_q_boost;
        bool used_unif_boot = false;
        {
            const bool boot_any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
            mahcu::PacketV72DenseViews bpv{};
            bpv.tok_v71_bf16 = rb.tok71_tmp;
            bpv.desc_i8 = rb.desc_dense_tmp;
            bpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
            bpv.tok_v72_priv_bf16 = rb.boot_priv_tmp;
            bpv.events_u32 = boot_any_eg ? rb.boot_ev_tmp : nullptr;
            bpv.event_lens = boot_any_eg ? rb.boot_evl_tmp : nullptr;
            if (is_v73) {
                bpv.tok_ext_bf16 = rb.boot_tok_ext;
                bpv.cand_feat_bf16 = eff_unify_trunc ? rb.cand_feat_d : nullptr;
            }
            bpv.max_events = ev_stride;
            bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
            cur_batch.encode_packet_v72_dense_async(bpv, stream);
            int boot_tc = 0;
            int boot_ev = boot_any_eg ? ev_stride : 0;
            if (eff_unify_trunc) {
                ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "snr boot ztc");
                v72_rl_compact_desc_kernel<<<
                    static_cast<unsigned int>((B_half + 3) / 4),
                    128U,
                    0U,
                    stream>>>(
                    {rb.desc_dense_tmp,
                     boot_any_eg ? rb.boot_evl_tmp : nullptr,
                     rb.boot_desc_c,
                     rb.boot_offs,
                     rb.boot_lc,
                     rb.d_tc_tmp,
                     B_half,
                     rb.cap_cands,
                     is_v73 ? rb.cand_feat_d : nullptr,
                     is_v73 ? rb.boot_cand_feat_c : nullptr}
                );
                ck(cudaGetLastError(), "snr boot compact");
                ck(cudaMemcpyAsync(
                       rb.h_tc_pinned,
                       rb.d_tc_tmp,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "snr boot d2h");
                ck(cudaStreamSynchronize(stream), "snr boot sync");
                boot_tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
                boot_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
            }
            if (eff_unify_trunc && boot_tc > 0) {
                V72ForwardInput fin_ba{};
                fin_ba.batch = B_half;
                fin_ba.total_cands = boot_tc;
                fin_ba.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_pub_tmp);
                if (acfg.is_v73_wire()) {
                    fin_ba.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                    fin_ba.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c);
                }
                fin_ba.desc_i8 = rb.boot_desc_c;
                fin_ba.offsets = rb.boot_offs;
                fin_ba.legal_count = rb.boot_lc;
                fin_ba.events_u32 =
                    (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_ev_tmp : nullptr;
                fin_ba.event_lens =
                    (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_evl_tmp : nullptr;
                fin_ba.event_seq_len = acfg.enable_event_gru ? boot_ev : 0;
                fin_ba.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_ba.skip_value_head = true;
                fin_ba.skip_belief_heads = true;
                fin_ba.skip_q_pub_head = true;
                if (has_league && rb.use_league_slice) {
                    RlLeagueSlicePackArgs lpa{};
                    lpa.desc_compact_in = rb.boot_desc_c;
                    lpa.cand_feat_in = acfg.is_v73_wire() ? rb.boot_cand_feat_c : nullptr;
                    lpa.offsets_in = rb.boot_offs;
                    lpa.lc_in = rb.boot_lc;
                    lpa.opp_desc_out = rb.opp_desc_c;
                    lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rb.opp_cand_feat_c : nullptr;
                    lpa.opp_offsets_out = rb.opp_offsets;
                    lpa.d_tc_opp_out = rb.d_tc_opp;
                    lpa.slice_start = rb.league_slice_start;
                    lpa.slice_len = rb.league_slice_len;
                    lpa.opp_cap_cands = rb.opp_cap_cands;
                    launch_v72_league_slice_pack_cands(lpa, stream);
                    ck(cudaMemcpyAsync(
                           rb.h_tc_opp_pin,
                           rb.d_tc_opp,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "snr boot d2h tc_opp");
                    ck(cudaEventRecord(rb.league_tc_ev, stream), "snr boot rec league_tc_ev");
                }
                V72ForwardOutput fout_ba{};
                v72_model_forward(actor, ws_actor, fin_ba, fout_ba, false, stream);
                launch_v72_logsoftmax_sample(
                    {B_half, inv_tau, 0ULL},
                    {fout_ba.action_logits,
                     nullptr,
                     rb.boot_offs,
                     rb.boot_lc,
                     rb.boot_beh_logp,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr},
                    stream
                );
                if (has_league) {
                    const int n_lm = static_cast<int>(league_models.size());
                    if (rb.use_league_slice) {
                        ck(cudaEventSynchronize(rb.league_tc_ev), "snr boot sync league_tc_ev");
                        const int tc_opp =
                            static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                        if (tc_opp > 0) {
                            const V72ForwardInput fin_bo = make_league_slice_fwd_input(
                                fin_ba,
                                rb.league_slice_start,
                                rb.league_slice_len,
                                tc_opp,
                                ev_s,
                                rb.opp_desc_c,
                                rb.opp_cand_feat_c,
                                rb.opp_offsets,
                                acfg.is_v73_wire()
                            );
                            for (int m = 0; m < n_lm; ++m) {
                                V72ForwardOutput fout_lg{};
                                v72_model_forward(
                                    *league_models[static_cast<Sz>(m)],
                                    *ws_league,
                                    fin_bo,
                                    fout_lg,
                                    false,
                                    stream
                                );
                                launch_v72_logsoftmax_sample(
                                    {rb.league_slice_len, inv_tau, 0ULL},
                                    {fout_lg.action_logits,
                                     nullptr,
                                     rb.opp_offsets,
                                     rb.boot_lc + static_cast<Sz>(rb.league_slice_start),
                                     rb.opp_logp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr},
                                    stream
                                );
                                launch_v72_rl_league_merge_slice(
                                    {rb.meta_post,
                                     rb.opp_seat_model,
                                     rb.boot_offs,
                                     rb.boot_lc,
                                     rb.boot_beh_logp,
                                     rb.opp_logp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     rb.boot_beh_logp,
                                     nullptr,
                                     B_half,
                                     m,
                                     m},
                                    rb.opp_offsets,
                                    rb.league_slice_start,
                                    stream
                                );
                            }
                        }
                    } else {
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *league_models[static_cast<Sz>(m)],
                                *ws_league,
                                fin_ba,
                                fout_lg,
                                false,
                                stream
                            );
                            launch_v72_logsoftmax_sample(
                                {B_half, inv_tau, 0ULL},
                                {fout_lg.action_logits,
                                 nullptr,
                                 rb.boot_offs,
                                 rb.boot_lc,
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                stream
                            );
                            launch_v72_rl_league_merge_slice(
                                {rb.meta_post,
                                 rb.opp_seat_model,
                                 rb.boot_offs,
                                 rb.boot_lc,
                                 rb.boot_beh_logp,
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 rb.boot_beh_logp,
                                 nullptr,
                                 B_half,
                                 m,
                                 m},
                                nullptr,
                                0,
                                stream
                            );
                        }
                    }
                }
            }
            V72ForwardInput fin_b{};
            fin_b.batch = B_half;
            fin_b.total_cands = (eff_unify_trunc && boot_tc > 0) ? boot_tc : 0;
            fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_priv_tmp);
            if (qcfg.is_v73_wire()) {
                fin_b.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                fin_b.cand_feat_bf16 = (eff_unify_trunc && boot_tc > 0)
                    ? reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c)
                    : nullptr;
            }
            fin_b.desc_i8 = (eff_unify_trunc && boot_tc > 0) ? rb.boot_desc_c : nullptr;
            fin_b.offsets = (eff_unify_trunc && boot_tc > 0) ? rb.boot_offs : nullptr;
            fin_b.legal_count = (eff_unify_trunc && boot_tc > 0) ? rb.boot_lc : nullptr;
            fin_b.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
            fin_b.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
            fin_b.event_seq_len =
                qcfg.enable_event_gru ? (eff_unify_trunc ? boot_ev : ev_stride) : 0;
            fin_b.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_b.skip_belief_heads = true;
            fin_b.q_payoff = payoff_vec;
            V72ForwardOutput fout_b{};
            v72_model_forward(privq_ema, ws_privq, fin_b, fout_b, false, stream);
            launch_v72_extract_cur_player(rb.meta_post, rb.boot_cur_player, B_half, stream);
            launch_v72_extract_boot_rank4_probs(
                B_half,
                fout_b.rank4_logits,
                rb.boot_cur_player,
                rb.boot_rank4_abs,
                stream
            );
            if (eff_unify_trunc && boot_tc > 0 && fout_b.action_logits != nullptr) {
                launch_v72_compute_boot_v_exp4(
                    {rb.boot_offs,
                     rb.boot_lc,
                     rb.boot_cur_player,
                     rb.boot_beh_logp,
                     fout_b.action_logits,
                     nullptr,  // Keep non-acting seats on trained V_state (avoids cold-start w_q_rank4_opp==0 corruption)
                     rb.boot_rank4_abs,
                     nullptr,
                     rb.boot_v_exp_abs,
                     B_half,
                     cfg.uma_lambda,
                     cfg.utility_mode},
                    stream
                );
                used_unif_boot = true;
            }
        }
        if (cfg.imag_deal_m > 0) {
            ++rng_tick;
            wave_imag_deal_n += run_imag_deal_cv_pass(
                {imag_batch.get(),
                 &rb,
                 &privq_ema,
                 &ws_privq,
                 &ecfg,
                 payoff_vec,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 false,
                 B_half,
                 cfg.imag_deal_m,
                 eff_gamma,
                 base_seed ^ 0x1A6DEA1ULL,
                 rng_tick,
                 cfg.imag_deal_anti},
                stream
            );
        }
        launch_v72_gae_4seat_semimdp(
            {T,
             B_half,
             eff_gamma,
             cfg.gae_lambda,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.use_q_boost,
             qboost4_active,
             qboost4_active ? alpha_q_eval : 0.0F},
            {rb.actor_seat,
             rb.valid_step,
             rb.rewards4,
             rb.ds4_pts,
             rb.term_done,
             rb.kyoku_done,
             rb.term_rank4_abs,
             rb.v_exp,
             rb.boot_rank4_abs,
             nullptr,
             rb.adv,
             rb.ret,
             rb.rank4_soft_tgt,
             rb.hlgauss_tgt,
             rb.hlgauss_mask,
             cfg.use_q_boost ? rb.q_chosen : nullptr,
             rb.v_rk4_act,
             used_unif_boot ? rb.boot_v_exp_abs : nullptr,
             qboost4_active ? rb.v_exp4_rel : nullptr,
             qboost4_active ? rb.q_chosen4_rel : nullptr,
             (cfg.aivat_in_rl || cfg.imag_deal_m > 0) ? rb.chance_cv4 : nullptr,
             nullptr,
             nullptr,
             rb.lc},
            stream
        );
        if (accum_aivat && vr2_active) {
            RlAivatGramArgs ga{};
            ga.actor_seat_tb = rb.actor_seat;
            ga.valid_tb = rb.valid_step;
            ga.term_done_tb = rb.term_done;
            ga.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
            ga.delta_ch_tb4x20 = rb.aivat_delta_ch;
            ga.adv_out_tb = rb.adv;
            ga.w_lag20_cur = rb.aivat_w_lag;
            ga.out_gram421 = rb.aivat_gram463;
            ga.horizon = T;
            ga.games = B_half;
            ga.gamma = eff_gamma;
            ga.gae_lambda = cfg.gae_lambda;
            ga.num_channels = kV72Vr2RidgeDim;
            ga.score_wt_tb = rb.score_wt;
            if (cfg.dr_control_variate && alpha_q_eval > 1.0e-6F) {
                ga.q_chosen_tb = rb.q_chosen;
                ga.v_exp_tb = rb.v_exp;
                ga.cat_win_tb = rb.cat_win;
                ga.dr_alpha_q = alpha_q_eval;
                ga.dr_adv_clip = cfg.adv_clip;
                ga.dr_use_cstar = cfg.adaptive_dr_cstar;
                for (int k = 0; k < 4; ++k) {
                    ga.dr_cstar_cat[k] = std::min(alpha_q_eval, cstar_cat[k]);
                }
            }
            launch_v72_aivat_rl_accum_gram(ga, stream);
        }
        if (accum_cstar && cfg.dr_control_variate && rb.cstar_stats8 != nullptr) {
            RlDecoupledCstarArgs dca{};
            dca.offsets_tb = rb.offsets;
            dca.lc_tb = rb.lc;
            dca.chosen_idx_tb = rb.chosen_idx;
            dca.cat_win_tb = rb.cat_win;
            dca.valid_tb = rb.valid_step;
            dca.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
            dca.old_logp_tc = rb.old_logp;
            dca.q_priv_tc = rb.q_priv;
            dca.adv_tb = rb.adv;
            dca.v_exp_tb = rb.v_exp;
            dca.v_rk4_act_tb4 = rb.v_rk4_act;
            dca.lane_lambda_b = nullptr;
            dca.cstar_stats8_out = rb.cstar_stats8;
            dca.horizon = T;
            dca.games = B_half;
            dca.cap_cands = static_cast<U32>(rb.cap_cands);
            dca.uma_lambda = cfg.uma_lambda;
            dca.utility_mode = cfg.utility_mode;
            dca.adv_clip = cfg.adv_clip;
            dca.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
            launch_v72_accum_decoupled_cstar(dca, stream);
        }
        if (!compute_grad) {
            return;
        }

        // Pure Actor Policy Gradient backward pass (all trainable actor params, aux weights=0!)
        actor.zero_grad(stream);
        ck(cudaMemsetAsync(rb.reg_metrics6, 0, 6U * sizeof(float), stream), "snr zero regm6");
        if (has_league) {
            launch_v72_count_hero_per_tick(rb.hero_mask, T, B_half, rb.hero_cnt_t_dev, stream);
            ck(cudaMemcpyAsync(
                   rb.h_hero_cnt_t,
                   rb.hero_cnt_t_dev,
                   static_cast<Sz>(T) * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "snr d2h hero_cnt");
            ck(cudaStreamSynchronize(stream), "snr sync hero_cnt");
        }
        const float inv_t_snr = 1.0F / static_cast<float>(T);
        for (int t = 0; t < T; ++t) {
            const Sz tu = static_cast<Sz>(t);
            const int tc = tc_per_t[tu];
            if (tc <= 0) {
                continue;
            }
            const float dec_scale = has_league
                ? (inv_t_snr / static_cast<float>(std::max<U32>(1U, rb.h_hero_cnt_t[tu])))
                : (1.0F / static_cast<float>(T * B_half));
            const int max_ev = ev_per_t[tu];
            V72ForwardInput fin_a{};
            fin_a.batch = B_half;
            fin_a.total_cands = tc;
            fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
            );
            if (acfg.is_v73_wire()) {
                fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                    rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                );
            }
            fin_a.desc_i8 = rb.desc_compact + tu * ccu * 16U;
            fin_a.offsets = rb.offsets + tu * bu;
            fin_a.legal_count = rb.lc + tu * bu;
            fin_a.events_u32 =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_a.event_lens =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_a.skip_value_head = true;
            fin_a.skip_belief_heads = true;
            fin_a.skip_q_pub_head = true;
            V72ForwardOutput fout_a{};
            v72_model_forward(actor, ws_actor, fin_a, fout_a, true, stream);
            const std::uint8_t* hmask_ptr = has_league ? (rb.hero_mask + tu * bu) : nullptr;
            AllActionsQPrivConfig qpcfg{};
            qpcfg.batch = B_half;
            qpcfg.alpha_q = alpha_q_eval;
            qpcfg.adv_clip = cfg.adv_clip;
            qpcfg.clip_lo = cfg.clip_lo;
            qpcfg.clip_hi = cfg.clip_hi;
            qpcfg.dual_clip = cfg.dual_clip;
            qpcfg.loss_scale = dec_scale;
            qpcfg.dr_control_variate = cfg.dr_control_variate;
            qpcfg.live_vpi = cfg.live_vpi && (alpha_q_eval > 0.0F || cfg.use_q_boost);
            qpcfg.kuba_baseline = cfg.kuba_baseline;
            qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q_eval > 0.0F);
            qpcfg.is_on_policy_ep0 = true;
            qpcfg.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
            qpcfg.dr_p_gate_p0 = cfg.dr_p_gate_p0;
            qpcfg.use_hbspo = cfg.use_hbspo;
            qpcfg.hbspo_eps_mult = cfg.hbspo_eps_mult;
            qpcfg.hbspo_r_max = cfg.hbspo_r_max;
            for (int k = 0; k < 4; ++k) {
                qpcfg.cstar_cat[k] = std::min(alpha_q_eval, cstar_cat[k]);
            }
            launch_v72_all_actions_qpriv_loss(
                qpcfg,
                {fin_a.offsets,
                 fin_a.legal_count,
                 rb.chosen_idx + tu * bu,
                 fout_a.action_logits,
                 rb.old_logp + tu * ccu,
                 rb.q_priv + tu * ccu,
                 rb.adv + tu * bu,
                 rb.d_logits_ext,
                 nullptr,
                 nullptr,
                 hmask_ptr,
                 rb.cat_win + tu * bu,
                 nullptr},
                stream
            );
            RlRegV72Config rcfg{};
            rcfg.batch = B_half;
            rcfg.kl_ema_beta = cfg.kl_ema_beta;
            rcfg.kl_ema_forward = cfg.kl_ema_forward;
            rcfg.kl_bc_beta = need_bc_kl ? cfg.kl_bc_beta : 0.0F;
            rcfg.kl_old_beta = cfg.kl_old_beta;
            rcfg.kl_unif_beta = cfg.kl_unif_beta;
            rcfg.ent_alpha0 *= cfg.ent_scale;
            rcfg.ent_alpha1 *= cfg.ent_scale;
            rcfg.ent_alpha2 *= cfg.ent_scale;
            rcfg.ent_alpha3 *= cfg.ent_scale;
            for (int k = 0; k < 4; ++k) {
                rcfg.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k];
            }
            rcfg.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
            rcfg.p_dama_target = cfg.p_dama_target;
            rcfg.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
            rcfg.loss_scale = dec_scale;
            launch_v72_rl_reg_loss_bwd(
                rcfg,
                {fin_a.offsets,
                 fin_a.legal_count,
                 rb.cat_win + tu * bu,
                 fout_a.action_logits,
                 rb.old_logp + tu * ccu,
                 (cfg.kl_ema_beta > 0.0F) ? (rb.ema_logp + tu * ccu) : nullptr,
                 need_bc_kl ? (rb.bc_logp + tu * ccu) : nullptr,
                 rb.d_logits_ext,
                 rb.reg_metrics6,
                 hmask_ptr,
                 fin_a.desc_i8,
                 fin_a.tokens_bf16},
                stream
            );
            if (has_league) {
                v72_rl_mask_nonhero_dlogits_kernel<<<
                    static_cast<unsigned int>((B_half + 255) / 256),
                    256U,
                    0U,
                    stream>>>(
                    {fin_a.offsets,
                     fin_a.legal_count,
                     rb.hero_mask + tu * bu,
                     rb.d_logits_ext,
                     B_half}
                );
                ck(cudaGetLastError(), "snr mask nonhero");
            }
            V72LossTargets tgt{};
            tgt.external_d_logits_f32 = rb.d_logits_ext;
            tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
            tgt.rank4_weight = 0.0F;
            tgt.hlgauss_weight = 0.0F;
            tgt.b1_weight = 0.0F;
            tgt.b2_wait_weight = 0.0F;
            tgt.b2_danger_weight = 0.0F;
            v72_model_backward_and_loss(actor, ws_actor, fin_a, tgt, nullptr, stream);
        }
    };

    auto update_cstar_ema = [&]() {
        if (!cfg.adaptive_dr_cstar || rb.cstar_stats8 == nullptr) {
            return;
        }
        ck(cudaMemcpyAsync(
               rb.h_cstar_pinned,
               rb.cstar_stats8,
               8U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h cstar");
        ck(cudaStreamSynchronize(stream), "snr sync cstar");
        update_tether_eb_cstar(
            rb.h_cstar_pinned,
            ema_cstar_num,
            ema_cstar_den,
            has_cstar_ema,
            cstar_cat
        );
    };

    // Independent warmup waves (1 default; 2 when VR-2 active so lagged 21x21 ridge weights
    // w_lag fit cleanly on ~2*B*T independent samples strictly BEFORE the K frozen eval waves!).
    const int n_warmup = vr2_active ? 2 : 1;
    if (vr2_active) {
        ck(cudaMemsetAsync(
               rb.aivat_gram463,
               0,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               stream
           ),
           "snr zero vr2 gram");
    }
    for (int w = 0; w < n_warmup; ++w) {
        wave_imag_deal_n = 0;
        const bool do_cs = (w == 0 && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr);
        if (do_cs) {
            ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "snr zero cs");
        }
        run_half(
            batch_a,
            rb.aivat_states,
            seed_a,
            ep_a,
            static_cast<U32>(101 + w * 2),
            do_cs,
            do_cs,
            vr2_active,
            vr2_active
        );
        if (do_cs) {
            update_cstar_ema();
        }
        run_half(
            batch_b,
            rb.aivat_states_b,
            seed_b,
            ep_b,
            static_cast<U32>(202 + w * 2),
            false,
            false,
            vr2_active,
            vr2_active
        );
    }
    if (vr2_active) {
        ck(cudaMemcpyAsync(
               rb.h_aivat_gram_pinned,
               rb.aivat_gram463,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h vr2 gram");
        ck(cudaStreamSynchronize(stream), "snr sync vr2 gram");
        aivat_w_l2 = v72_solve_vr2_ridge_corr(
            rb.h_aivat_gram_pinned,
            kV72Vr2RidgeDim,
            rb.h_aivat_w_pinned,
            4.0F,
            0.002
        );
        if (cfg.imag_deal_m > 0 &&
            rb.h_aivat_gram_pinned[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <=
                1.0e-12) {
            rb.h_aivat_w_pinned[kV72AivatChannels] = init_w_ch20;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "snr h2d vr2 w");
    }
    ck(cudaStreamSynchronize(stream), "snr warmup sync");

    std::vector<double> rhos;
    rhos.reserve(static_cast<Sz>(K));
    double sum_ab = 0.0;
    double sum_aa_bb = 0.0;
    double sum_dd = 0.0;
    double sum_l2 = 0.0;
    double total_ms = 0.0;
    float max_ep0_kl = 0.0F;

    for (int k = 0; k < K; ++k) {
        wave_imag_deal_n = 0;
        const auto tw0 = std::chrono::steady_clock::now();
        if (cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
            ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "snr zero cs");
        }
        run_half(
            batch_a,
            rb.aivat_states,
            seed_a,
            ep_a,
            static_cast<U32>(1000 + k * 2),
            true,
            cfg.adaptive_dr_cstar,
            true,
            false
        );
        ck(cudaMemcpyAsync(
               d_grad_a,
               actor.grad_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "snr cpy g_a");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned,
               rb.reg_metrics6,
               6U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h ep0");
        run_half(
            batch_b,
            rb.aivat_states_b,
            seed_b,
            ep_b,
            static_cast<U32>(1001 + k * 2),
            true,
            cfg.adaptive_dr_cstar,
            true,
            false
        );
        last_imag_deal_n = wave_imag_deal_n;
        ck(cudaMemsetAsync(d_dot4, 0, 4U * sizeof(double), stream), "snr zero dot4");
        launch_v72_grad_snr_dot4({d_grad_a, actor.grad_f32, d_dot4, actor.total_numel}, stream);
        double h_dot4[4]{};
        ck(cudaMemcpyAsync(h_dot4, d_dot4, 4U * sizeof(double), cudaMemcpyDeviceToHost, stream),
           "snr d2h dot4");
        ck(cudaStreamSynchronize(stream), "snr wave sync");
        const double w_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0)
                .count();
        total_ms += w_ms;

        const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
        const float ep0_kl = rb.h_metrics_pinned[3] / n_act;
        max_ep0_kl = std::max(max_ep0_kl, std::fabs(ep0_kl));

        const double dot_ab = h_dot4[0];
        const double na2 = h_dot4[1];
        const double nb2 = h_dot4[2];
        const double dd = h_dot4[3];
        const double rho_k = dot_ab / std::sqrt(std::max(na2 * nb2, 1.0e-30));
        rhos.push_back(rho_k);
        sum_ab += dot_ab;
        sum_aa_bb += (na2 + nb2);
        sum_dd += dd;
        sum_l2 += 0.5 * (std::sqrt(std::max(na2, 0.0)) + std::sqrt(std::max(nb2, 0.0)));

        if (cfg.adaptive_dr_cstar) {
            update_cstar_ema();
        }
    }

    const double kd = static_cast<double>(K);
    double rho_mean = 0.0;
    for (double rv : rhos) {
        rho_mean += rv;
    }
    rho_mean /= kd;
    double rho_var = 0.0;
    if (K > 1) {
        for (double rv : rhos) {
            const double d = rv - rho_mean;
            rho_var += d * d;
        }
        rho_var /= static_cast<double>(K - 1);
    }
    const double rho_se = std::sqrt(rho_var / kd);
    const double mean_ab = sum_ab / kd;
    const double mean_norm2 = 0.5 * sum_aa_bb / kd;
    const double rho_pooled = mean_ab / std::max(mean_norm2, 1.0e-30);
    const double snr_b = 2.0 * rho_pooled / std::max(1.0 - rho_pooled, 1.0e-6);
    const double noise_b = 0.25 * sum_dd / kd;
    const double snr_b_ratio = mean_ab / std::max(noise_b, 1.0e-30);
    const double wave_ms = total_ms / kd;
    const double wave_sec = wave_ms * 1.0e-3;
    const double snr_per_sec = snr_b / std::max(wave_sec, 1.0e-6);
    const double grad_l2 = sum_l2 / kd;
    const U64 total_dec = static_cast<U64>(K) * static_cast<U64>(2 * B_half) * static_cast<U64>(T);
    const double dec_per_sec =
        (total_ms > 1.0e-3) ? (static_cast<double>(total_dec) / (total_ms * 1.0e-3)) : 0.0;

    std::printf(
        "BENCH_GRAD_SNR: {\"waves\":%d,\"games\":%d,\"horizon\":%d,\"rho\":%.6f,"
        "\"rho_mean\":%.6f,\"rho_se\":%.6f,\"SNR_B\":%.6f,\"SNR_B_ratio\":%.6f,"
        "\"SNR_per_sec\":%.6f,\"grad_l2\":%.6f,\"dec_per_sec\":%.1f,\"wave_ms\":%.2f,"
        "\"ep0_init_kl\":%.3e,\"cstar\":[%.4f,%.4f,%.4f,%.4f],"
        "\"aivat_w_l2\":%.4f,\"imag_deal_n\":%d,"
        "\"flags\":{\"privq_factorization_a\":%s,\"live_vpi\":%s,\"unify_trunc_head\":%s,"
        "\"qboost_4seat\":%s,\"adaptive_dr_cstar\":%s,\"kuba_baseline\":%s,"
        "\"fix_qmse_jacobian\":%s,\"aivat_in_rl\":%s,\"imag_deal_m\":%d}}\n",
        K,
        2 * B_half,
        T,
        rho_pooled,
        rho_mean,
        rho_se,
        snr_b,
        snr_b_ratio,
        snr_per_sec,
        grad_l2,
        dec_per_sec,
        wave_ms,
        static_cast<double>(max_ep0_kl),
        static_cast<double>(cstar_cat[0]),
        static_cast<double>(cstar_cat[1]),
        static_cast<double>(cstar_cat[2]),
        static_cast<double>(cstar_cat[3]),
        static_cast<double>(aivat_w_l2),
        last_imag_deal_n,
        cfg.privq_factorization_a ? "true" : "false",
        cfg.live_vpi ? "true" : "false",
        cfg.unify_trunc_head ? "true" : "false",
        qboost4_active ? "true" : "false",
        cfg.adaptive_dr_cstar ? "true" : "false",
        cfg.kuba_baseline ? "true" : "false",
        cfg.fix_qmse_jacobian ? "true" : "false",
        cfg.aivat_in_rl ? "true" : "false",
        cfg.imag_deal_m
    );
    std::fflush(stdout);

    V72RlSummary summary{};
    summary.gens_done = K;
    summary.total_decisions = total_dec;
    summary.max_ep0_init_kl = max_ep0_kl;
    summary.decisions_per_sec = dec_per_sec;
    summary.bench_snr_rho = static_cast<float>(rho_pooled);
    summary.bench_snr_b = static_cast<float>(snr_b);
    summary.bench_snr_per_sec = static_cast<float>(snr_per_sec);
    summary.last_aivat_w_l2 = aivat_w_l2;
    summary.last_imag_deal_n = last_imag_deal_n;
    for (int k = 0; k < 4; ++k) {
        summary.last_cstar[k] = cstar_cat[k];
    }
    return summary;
}

}  // namespace

void launch_v72_rl_league_merge(const RlLeagueMergeArgs& a, cudaStream_t stream) {
    launch_v72_rl_league_merge_slice(a, nullptr, 0, stream);
}

V72RlSummary run_v72_stage2a_ppo(const V72RlConfig& cfg) {
    if (cfg.multi_lambda && cfg.utility_mode != V72UtilityMode::TenhouUma) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: multi_lambda requires utility_mode == TenhouUma "
            "(per-lane lambda payoffs are only defined on Tenhou Uma)"
        );
    }
    if (cfg.multi_lambda && cfg.bench_grad_snr > 0) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: multi_lambda is not supported with bench_grad_snr > 0"
        );
    }
    if (cfg.bench_grad_snr > 0) {
        return run_v72_grad_snr_bench(cfg);
    }
    if (cfg.gens <= 0 || cfg.games <= 0 || cfg.horizon <= 0) {
        throw std::invalid_argument("run_v72_stage2a_ppo: gens/games/horizon must be > 0");
    }
    const int start_gen = std::max(1, cfg.start_gen);
    if (cfg.start_gen < 1 || start_gen > cfg.gens) {
        throw std::invalid_argument("run_v72_stage2a_ppo: start_gen must be in [1, gens]");
    }
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(
        cfg.privq_factorization_a
    );
    std::filesystem::create_directories(cfg.out_dir);
    ScopedSigusr1Guard sigusr1_guard;

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage2a_ppo: load_tables failed: " + tbl_err);
    }
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, cfg.games, cfg.seed, false);

    const V72ModelConfig acfg = make_rl_actor_cfg(cfg);
    const V72ModelConfig qcfg = make_rl_privq_cfg(cfg, acfg);
    if (cfg.enable_hyperball && acfg.is_v73_wire()) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: enable_hyperball is incompatible with wire_version >= 7 "
            "(zero-init scorer.w_hero_seat would freeze at R=1e-6)"
        );
    }
    const bool use_actor_gpa = (cfg.actor_gpa_mu_x > 0.0F || cfg.actor_gpa_mu_y > 0.0F);
    if (use_actor_gpa) {
        if (cfg.enable_hyperball) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: Smooth GPA is incompatible with Soft-Hyperball "
                "(--enable-hyperball)"
            );
        }
        if (!(cfg.actor_gpa_mu_x > 0.0F && cfg.actor_gpa_mu_x < 1.0F) ||
            !(cfg.actor_gpa_mu_y > 0.0F && cfg.actor_gpa_mu_y <= 1.0F)) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: Smooth GPA requires actor_gpa_mu_x in (0,1) and "
                "actor_gpa_mu_y in (0,1]"
            );
        }
    }
    const bool is_v73 = acfg.is_v73_wire() || qcfg.is_v73_wire();
    const int ev_stride = acfg.effective_max_events();
    const Sz ev_s = static_cast<Sz>(ev_stride);
    const bool use_cand_target = acfg.enable_cand_target;
    const bool use_actor_qpub =
        acfg.enable_actor_q_pub_rank4 && (cfg.actor_qpub_rank4_weight > 0.0F);
    const bool use_reading_target = acfg.enable_reading_heads;
    const float eff_actor_rk4_w =
        (cfg.actor_rank4_weight >= 0.0F) ? cfg.actor_rank4_weight : cfg.rank4_weight;
    const float eff_actor_hlg_w =
        (cfg.actor_hlgauss_weight >= 0.0F) ? cfg.actor_hlgauss_weight : cfg.hlgauss_weight;
    const bool has_explicit_actor_vh =
        (cfg.actor_rank4_weight >= 0.0F) || (cfg.actor_hlgauss_weight >= 0.0F);
    const bool eff_skip_actor_vh = has_explicit_actor_vh
        ? (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F)
        : (cfg.skip_actor_value_head || (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F));
    const bool use_actor_vh_priv = (!eff_skip_actor_vh && cfg.actor_vh_priv_blend > 0.0F);
    double edm2_gamma0 = 0.0;
    double edm2_gamma1 = 0.0;
    std::string edm2_key0;
    std::string edm2_key1;
    if (cfg.enable_edm2_ema) {
        edm2_key0 = edm2_key_for_sigma_rl(cfg.edm2_sigma0);
        edm2_key1 = edm2_key_for_sigma_rl(cfg.edm2_sigma1);
        if (edm2_key0 == edm2_key1) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: edm2_sigma0 and edm2_sigma1 must produce distinct keys"
            );
        }
        edm2_gamma0 = edm2_sigma_rel_to_gamma_rl(static_cast<double>(cfg.edm2_sigma0));
        edm2_gamma1 = edm2_sigma_rel_to_gamma_rl(static_cast<double>(cfg.edm2_sigma1));
    }
    const bool qboost4_active = cfg.qboost_4seat && cfg.dist_q_rank4;
    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    const bool has_actor_ckpt = !cfg.init_actor_ckpt.empty() &&
        cfg.init_actor_ckpt != "__scratch__" && cfg.init_actor_ckpt != "__synthetic__";
    const bool is_scratch =
        cfg.from_scratch || cfg.init_actor_ckpt.empty() || cfg.init_actor_ckpt == "__scratch__";
    const bool need_bc_kl = (cfg.kl_bc_beta > 0.0F);
    const bool need_bc_anchor_wd = !is_scratch && (cfg.actor_anchor_wd > 0.0F);
    const bool need_actor_bc = need_bc_kl || need_bc_anchor_wd;

    if (start_gen > 1 && !cfg.resume_opt_state_path.empty()) {
        const auto expected_ckpt_gen = static_cast<std::int64_t>(start_gen - 1);
        auto verify_resume_ckpt_gen = [&](const char* role, const std::string& path) {
            std::int64_t ckpt_gen = -1;
            if (read_v72_safetensors_metadata_gen(path, ckpt_gen) &&
                ckpt_gen != expected_ckpt_gen) {
                throw std::runtime_error(
                    std::string("run_v72_stage2a_ppo: ") + role +
                    " checkpoint __metadata__[\"gen\"] mismatch in " + path + " (file gen=" +
                    std::to_string(ckpt_gen) + ", expected " + std::to_string(expected_ckpt_gen) +
                    " for start_gen=" + std::to_string(start_gen) +
                    "; possible mid-save SIGKILL tear)"
                );
            }
        };
        if (has_actor_ckpt) {
            verify_resume_ckpt_gen("actor", cfg.init_actor_ckpt);
        }
        if (!cfg.init_privq_ckpt.empty() && cfg.init_privq_ckpt != "__synthetic__") {
            verify_resume_ckpt_gen("privq", cfg.init_privq_ckpt);
        }
    }

    V72ModelParams actor;
    V72ModelParams actor_bc;
    V72ModelParams actor_ema;
    V72ModelParams privq;
    V72ModelParams privq_ema;

    actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
    if (has_actor_ckpt) {
        actor.load_safetensors(cfg.init_actor_ckpt, false);
    }
    if (need_actor_bc) {
        actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    }
    actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
    if (!cfg.init_privq_ckpt.empty()) {
        privq.load_safetensors(cfg.init_privq_ckpt, false);
    }
    privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);

    ScopedCudaStream stream_guard;
    const cudaStream_t stream = stream_guard.get();
    if (cfg.init_privq_ckpt.empty() && has_actor_ckpt) {
        privq.init_privq_from_actor(actor, stream);
    }
    if (acfg.enable_s3_equiv) {
        v72_project_s3_equiv(actor, stream);
    }
    if (qcfg.enable_s3_equiv) {
        v72_project_s3_equiv(privq, stream);
    }
    if (cfg.actor_l2_init_wd > 0.0F) {
        actor.snapshot_init_f32(stream);
        if (!cfg.init_actor_init_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before load actor init");
            actor.load_init_safetensors(cfg.init_actor_init_ckpt);
        } else if (start_gen == 1) {
            ck(cudaStreamSynchronize(stream), "sync before save actor init");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = acfg.wire_width;
            minfo.wire_version = acfg.wire_version;
            minfo.max_events = acfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = acfg.enable_event_gru;
            minfo.enable_s3_equiv = acfg.enable_s3_equiv;
            minfo.directed_graph_bias = acfg.directed_graph_bias;
            minfo.enable_cand_direct = acfg.enable_cand_direct;
            minfo.ema_kind = "actor_init";
            const auto meta_ai = build_v72_ckpt_metadata(minfo);
            actor.save_init_safetensors(cfg.out_dir + "/actor.init.safetensors", &meta_ai);
        }
    }
    if (cfg.critic_l2_init_wd > 0.0F) {
        privq.snapshot_init_f32(stream);
        if (!cfg.init_privq_init_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before load privq init");
            privq.load_init_safetensors(cfg.init_privq_init_ckpt);
        } else if (start_gen == 1) {
            ck(cudaStreamSynchronize(stream), "sync before save privq init");
            V72CkptMetaInfo minfo{};
            minfo.arch = resolve_critic_arch_name(cfg);
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = qcfg.wire_width;
            minfo.wire_version = qcfg.wire_version;
            minfo.max_events = qcfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = qcfg.enable_event_gru;
            minfo.enable_s3_equiv = qcfg.enable_s3_equiv;
            minfo.directed_graph_bias = qcfg.directed_graph_bias;
            minfo.enable_cand_direct = qcfg.enable_cand_direct;
            minfo.ema_kind = "privq_init";
            const auto meta_qi = build_v72_ckpt_metadata(minfo);
            privq.save_init_safetensors(cfg.out_dir + "/privq.init.safetensors", &meta_qi);
        }
    }

    U64 reset_epoch = 1ULL + static_cast<U64>(start_gen - 1) * static_cast<U64>(cfg.horizon + 1);
    auto next_epoch_seed = [&]() -> U64 {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(cfg.seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0x2A72C001ULL)
        );
    };
    batch.reset_with_epoch_async(next_epoch_seed(), stream);

    // Initialize actor/privq EMA from explicit resume checkpoints when provided; otherwise clone
    // master -> EMA before creating frozen clones (preserves EMA across preemption resumes).
    if (!cfg.init_actor_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before init actor ema");
        actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               actor.ema_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init actor ema");
    }
    if (!cfg.init_privq_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before init privq ema");
        privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               privq.ema_f32,
               privq.master_f32,
               privq.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init privq ema");
    }
    // Initialize frozen BC anchor only when kl_bc > 0 or non-scratch anchor_wd > 0
    if (need_actor_bc) {
        ck(cudaMemcpyAsync(
               actor_bc.master_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init bc anchor");
        actor_bc.sync_bf16_from_f32(stream);
    }
    DevF32Buf actor_eval_ema;
    if (cfg.eval_ema_beta > 0.0F) {
        actor_eval_ema.allocate_copy(
            !cfg.init_actor_ema_ckpt.empty() ? actor.ema_f32 : actor.master_f32,
            actor.total_numel,
            stream
        );
        if (!cfg.init_actor_eval_ema_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor eval ema");
            EvalEmaSaveGuard eval_ema_load_guard(actor, actor_eval_ema.ptr);
            actor.load_safetensors(cfg.init_actor_eval_ema_ckpt, true);
        }
    }
    DevF32Buf actor_edm2_0;
    DevF32Buf actor_edm2_1;
    if (cfg.enable_edm2_ema) {
        const float* edm2_src = !cfg.init_actor_ema_ckpt.empty() ? actor.ema_f32 : actor.master_f32;
        actor_edm2_0.allocate_copy(edm2_src, actor.total_numel, stream);
        actor_edm2_1.allocate_copy(edm2_src, actor.total_numel, stream);
        if (!cfg.init_actor_edm2_0_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor edm2_0");
            EvalEmaSaveGuard guard0(actor, actor_edm2_0.ptr);
            actor.load_safetensors(cfg.init_actor_edm2_0_ckpt, true);
        }
        if (!cfg.init_actor_edm2_1_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor edm2_1");
            EvalEmaSaveGuard guard1(actor, actor_edm2_1.ptr);
            actor.load_safetensors(cfg.init_actor_edm2_1_ckpt, true);
        }
    }
    DevF32Buf actor_gpa_z;
    DevF32Buf actor_gpa_tmp;
    if (use_actor_gpa) {
        actor_gpa_z.allocate_copy(actor.master_f32, actor.total_numel, stream);
        actor_gpa_tmp.allocate_copy(actor.master_f32, actor.total_numel, stream);
    }
    sync_eval_clone_from_ema(actor, actor_ema, stream);
    sync_eval_clone_from_ema(privq, privq_ema, stream);

    const int B = cfg.games;
    const int T = cfg.horizon;
    const int cap_cands = B * 64;
    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool use_gh200 = gh200::v72_use_gh200_opt();
    // Keep packed batch inside RTX 5070's 48 MB L2 cache sweet spot (B_eff <= 192 -> ffn_gu+act <= 46 MB!).
    // Above B=96, K=2 packing evicts ffn_gu/qgkv out of L2 and slows every memory-bound kernel by 15-45%.
    // On GH200 (132 SMs, 4.8 TB/s HBM3e, 97.9 GB), pack K=2 up to B=1024 (B_eff<=2048) to saturate
    // Hopper WGMMA with minimal split-K and double active CTAs on Event-GRU/PMA-4/EditScorer.
    bool pack2_enabled = false;
    if ((use_sm120 && B <= 96 && T >= 2) || (use_gh200 && B <= 1024 && T >= 2)) {
        std::size_t free_b = 0U;
        std::size_t total_b = 0U;
        const std::size_t min_free =
            use_gh200 ? (std::size_t{16384U} << 20U) : (std::size_t{2048U} << 20U);
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            pack2_enabled = (free_b >= min_free);
        }
    }
    const int pack_mult = pack2_enabled ? 2 : 1;
    auto pack_pair_offsets = [&](int b_sz, U32 tc0_v, const U32* o0, const U32* o1, U32* o_out) {
        if (use_sm120) {
            sm120::launch_v72_sm120_pack_pair_offsets({b_sz, tc0_v}, {o0, o1, o_out}, stream);
        } else {
            gh200::launch_v72_gh200_pack_pair_offsets({b_sz, tc0_v}, {o0, o1, o_out}, stream);
        }
    };
    auto pack_pair_cands = [&](U32 tc0_v,
                               U32 tc1_v,
                               const std::int8_t* d0,
                               const std::int8_t* d1,
                               std::int8_t* dout,
                               const float* old0,
                               const float* old1,
                               float* old_out,
                               const float* ema0,
                               const float* ema1,
                               float* ema_out,
                               const float* bc0,
                               const float* bc1,
                               float* bc_out,
                               const float* qp0,
                               const float* qp1,
                               float* qp_out) {
        if (use_sm120) {
            sm120::launch_v72_sm120_pack_pair_cands(
                {tc0_v, tc1_v},
                {d0,
                 d1,
                 dout,
                 old0,
                 old1,
                 old_out,
                 ema0,
                 ema1,
                 ema_out,
                 bc0,
                 bc1,
                 bc_out,
                 qp0,
                 qp1,
                 qp_out},
                stream
            );
        } else {
            gh200::launch_v72_gh200_pack_pair_cands(
                {tc0_v, tc1_v},
                {d0,
                 d1,
                 dout,
                 old0,
                 old1,
                 old_out,
                 ema0,
                 ema1,
                 ema_out,
                 bc0,
                 bc1,
                 bc_out,
                 qp0,
                 qp1,
                 qp_out},
                stream
            );
        }
    };
    auto unpack_pair_f32 = [&](U32 tc0_v, U32 tc1_v, const float* src, float* d0, float* d1) {
        if (use_sm120) {
            sm120::launch_v72_sm120_unpack_pair_f32({tc0_v, tc1_v}, src, d0, d1, stream);
        } else {
            gh200::launch_v72_gh200_unpack_pair_f32({tc0_v, tc1_v}, src, d0, d1, stream);
        }
    };

    V72ModelWorkspace ws_actor;
    V72ModelWorkspace ws_privq;
    ws_actor.allocate(acfg, B * pack_mult, cap_cands * pack_mult);

    RlAdamState opt_actor;
    RlAdamState opt_privq;
    V72OptState opt_actor_muon;
    V72OptState opt_privq_muon;
    if (cfg.use_muon) {
        opt_actor_muon.allocate(actor);
        opt_privq_muon.allocate(privq);
    } else {
        opt_actor.allocate(actor);
        opt_privq.allocate(privq);
    }
    const float* actor_gn_base =
        cfg.use_muon ? opt_actor_muon.grad_norm_sq_dev : opt_actor.grad_norm_sq4;
    const U32* actor_nf_ptr =
        (cfg.use_muon ? opt_actor_muon.nonfinite_dev : opt_actor.nonfinite) + 1;
    const float* privq_gn_base =
        cfg.use_muon ? opt_privq_muon.grad_norm_sq_dev : opt_privq.grad_norm_sq4;
    const U32* privq_nf_ptr =
        (cfg.use_muon ? opt_privq_muon.nonfinite_dev : opt_privq.nonfinite) + 1;

    const int r_accum = std::max(1, cfg.rollout_accum);
    if (r_accum > 1 && cfg.ppo_epochs > 1) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: rollout_accum > 1 requires ppo_epochs == 1"
        );
    }

    RlRolloutArena rb;
    rb.allocate(
        T,
        B,
        pack_mult,
        need_bc_kl,
        ev_stride,
        is_v73,
        use_reading_target,
        use_cand_target,
        use_actor_qpub,
        use_actor_vh_priv,
        acfg.hl_gauss_bins
    );
    detail::V72CriticReplayRing replay_ring;
    if (cfg.critic_replay_gens > 0 && cfg.critic_replay_passes > 0) {
        replay_ring.allocate(
            cfg.critic_replay_gens,
            T,
            B,
            static_cast<U32>(cap_cands),
            qcfg.enable_event_gru,
            qcfg.wire_version,
            ev_stride
        );
    }
    const int max_forks = (cfg.fork_max_count > 0) ? std::min(B / 2, cfg.fork_max_count) : 0;
    const int num_forks =
        (cfg.fork_audit_prob > 0.0F && cfg.fork_max_count > 0 && B >= 2 && cfg.fork_horizon >= 1)
        ? std::min(
              max_forks,
              std::max(
                  1,
                  static_cast<int>(std::lround(
                      static_cast<double>(cfg.fork_audit_prob) * static_cast<double>(B * T)
                  ))
              )
          )
        : 0;
    std::unique_ptr<mahcu::CudaBatch> fork_batch;
    if (num_forks > 0) {
        rb.allocate_forks(num_forks, B);
        mahcu::EngineConfig fork_ecfg = ecfg;
        fork_ecfg.crn_round_wall_key = true;
        fork_ecfg.per_seat_draw_queues = true;
        fork_batch = std::make_unique<mahcu::CudaBatch>(
            tables_owner.view,
            fork_ecfg,
            2 * num_forks,
            cfg.seed ^ 0xF02C72ULL,
            false
        );
        fork_batch->reset_with_epoch_async(cfg.seed ^ 0xF02C72ULL, stream);
    }

    const bool regret_active = cfg.regret_head && cfg.dist_q_rank4;
    const float eff_regret_dr_blend = (regret_active && cfg.regret_use_for_dr)
        ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F)
        : 0.0F;
    if (regret_active) {
        rb.allocate_regret(num_forks, eff_regret_dr_blend > 0.0F && eff_regret_dr_blend < 0.999F);
    }
    Gh200RlSyncState gh_sync;
    if (use_gh200) {
        gh_sync.init(num_forks);
    }
    // V72-DEF-7 masked-slot NaN safety contract: skipping cudaMemsetAsync on q_tgt_mb,
    // q_rk4_tgt_mb, and q_rk4_opp_tgt_mb is ONLY valid for dist_q_rank4 (w_q_rank4 != nullptr),
    // where v72_dist_q_rank4_loss_bwd_kernel and v72_dist_q_rank4_opp_ce_bwd_kernel branch on
    // mask > 0.0F BEFORE reading target memory so stale/NaN/Inf values in masked slots never
    // taint losses or gradients. Never enable for non-distributional v72_cand_mse_loss_bwd_kernel
    // (which evaluates m * (q_pred - q_target) unconditionally).
    const bool gh200_skip_q_tgt_memset =
        (use_gh200 && cfg.dist_q_rank4 && qcfg.enable_dist_q_rank4 &&
         privq.bf16.w_q_rank4 != nullptr);

    detail::V72TerminalCriticRing tv_ring;
    if (cfg.tv_critic_slots > 0 && cfg.tv_critic_cap > 0) {
        tv_ring.allocate(
            B,
            T,
            cfg.tv_critic_slots,
            cfg.tv_critic_cap,
            qcfg.enable_event_gru,
            cfg.dist_q_rank4,
            stream,
            qcfg.wire_version,
            ev_stride,
            cfg.tv_batch_size
        );
    }
    const int tv_ws_b = tv_ring.enabled() ? tv_ring.batch_tv : 0;
    const int privq_ws_batch = std::max(B * pack_mult, tv_ws_b);
    const int privq_ws_cands = std::max(cap_cands * pack_mult, tv_ws_b);
    ws_privq.allocate(qcfg, privq_ws_batch, privq_ws_cands, false, qboost4_active);
    rb.allocate_vr(
        qboost4_active,
        cfg.unify_trunc_head,
        cfg.adaptive_dr_cstar,
        tv_ring.enabled() ? tv_ring.batch_tv : 0
    );
    const int imag_cap = (cfg.imag_deal_m > 0) ? compute_imag_cap(B, T) : 0;
    rb.allocate_vr2(cfg.aivat_in_rl, false, imag_cap);
    if (cfg.aivat_in_rl) {
        mahcu::aivat_rl_sync_reset_lanes_async(batch, rb.aivat_states, nullptr, stream);
    }
    std::unique_ptr<mahcu::CudaBatch> imag_batch;
    if (imag_cap > 0) {
        imag_batch = std::make_unique<mahcu::CudaBatch>(
            tables_owner.view,
            ecfg,
            imag_cap,
            cfg.seed ^ 0x1A6DEA1ULL,
            false
        );
        imag_batch->reset_with_epoch_async(cfg.seed ^ 0x1A6DEA1ULL, stream);
    }

    // Stage-2C Discrete Multi-Lambda Grid: {2.5, 7.4, 8.5, 10.0, 12.0} with 50% mass on 8.5
    static constexpr float kLamGrid[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
    if (cfg.multi_lambda) {
        std::vector<std::uint8_t> h_lid(static_cast<Sz>(B));
        std::vector<float> h_lam(static_cast<Sz>(B));
        for (int g = 0; g < B; ++g) {
            const int r = g & 7;
            const std::uint8_t lid = (r < 4) ? 2U
                : (r == 4)                   ? 0U
                : (r == 5)                   ? 1U
                : (r == 6)                   ? 3U
                                             : 4U;
            h_lid[static_cast<Sz>(g)] = lid;
            h_lam[static_cast<Sz>(g)] = kLamGrid[lid];
        }
        ck(cudaMemcpyAsync(
               rb.lane_lid,
               h_lid.data(),
               static_cast<Sz>(B),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d lid");
        ck(cudaMemcpyAsync(
               rb.lane_lambda,
               h_lam.data(),
               static_cast<Sz>(B) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d lam");
        if (pack_mult > 1) {
            ck(cudaMemcpyAsync(
                   rb.lane_lambda + static_cast<Sz>(B),
                   h_lam.data(),
                   static_cast<Sz>(B) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "rl h2d lam2");
        }
    }

    // Phase-4 Heterogeneous Per-Seat Opponent League (up to 4 frozen models sharing 1 infer WS).
    // Supports `"__self__"` entries to mix live current-actor seats with frozen opponents cleanly.
    std::vector<std::unique_ptr<V72ModelParams>> league_models;
    std::vector<std::uint8_t> league_slot_model;
    std::unique_ptr<V72ModelWorkspace> ws_league;
    if (!cfg.league_ckpts.empty()) {
        if (cfg.league_ckpts.size() == 1U && cfg.league_ckpts[0] == "__synthetic_league__") {
            for (int m = 0; m < 3; ++m) {
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        } else {
            for (const auto& ckpt : cfg.league_ckpts) {
                if (ckpt == "__self__") {
                    league_slot_model.push_back(255U);
                    continue;
                }
                if (league_models.size() >= 4U) {
                    continue;
                }
                const int m = static_cast<int>(league_models.size());
                auto pm = std::make_unique<V72ModelParams>();
                pm->allocate_and_init(acfg, cfg.seed + static_cast<U64>(500 + m * 17), false);
                if (ckpt != "__synthetic__") {
                    pm->load_safetensors(ckpt, false);
                }
                league_models.push_back(std::move(pm));
                league_slot_model.push_back(static_cast<std::uint8_t>(m));
            }
        }
    }
    const bool has_league = !league_models.empty();
    if (has_league) {
        const std::vector<std::uint8_t> h_osm = v72_build_league_seat_table(
            B,
            static_cast<int>(league_models.size()),
            league_slot_model,
            cfg.league_balanced_tables,
            cfg.league_1v3_frac,
            cfg.seed,
            cfg.league_self_frac
        );
        const int lg_slice_start = std::clamp(v72_league_active_slice_start(h_osm, B), 0, B);
        const int lg_slice_len = B - lg_slice_start;
        const bool lg_use_slice = (lg_slice_start > 0 && lg_slice_len >= 256);
        const U32 lg_opp_cap = lg_use_slice
            ? static_cast<U32>(std::min<std::uint64_t>(
                  static_cast<std::uint64_t>(rb.cap_cands),
                  static_cast<std::uint64_t>(lg_slice_len) * static_cast<std::uint64_t>(125U)
              ))
            : rb.cap_cands;
        rb.allocate_league(lg_slice_start, lg_slice_len, lg_opp_cap);
        ws_league = std::make_unique<V72ModelWorkspace>();
        ws_league->allocate(
            acfg,
            rb.use_league_slice ? rb.league_slice_len : B,
            static_cast<int>(rb.opp_cap_cands),
            true
        );
        ck(cudaMemcpyAsync(
               rb.opp_seat_model,
               h_osm.data(),
               h_osm.size(),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d osm");
    }
    // Declared AFTER all GPU RAII owners (incl. league_models/ws_league) so unwind syncs stream first.
    ScopedStreamSyncGuard stream_sync_guard(stream);

    const float eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    std::vector<int> tc_per_t(static_cast<Sz>(T), 0);
    std::vector<int> ev_per_t(static_cast<Sz>(T), 0);
    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[ppo-v72] arch=%s actor_params=%zu privq_params=%zu games=%d horizon=%d gens=%d "
        "scratch=%d bc_alloc=%d util=%s distq=%d gamma=%.4f gae=%.2f qboost=%d drcv=%d "
        "kl_old=%.3f kl_unif=%.4f clip=[%.2f,%.2f] muon=%d accum=%d replay=%d/%d shape=%.2f "
        "forks=%d sd_every=%d multi_lam=%d league=%zu aivat_rl=%d imag_m=%d\n",
        cfg.arch.c_str(),
        actor.total_numel,
        privq.total_numel,
        B,
        T,
        cfg.gens,
        is_scratch ? 1 : 0,
        need_actor_bc ? 1 : 0,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.dist_q_rank4 ? 1 : 0,
        eff_gamma,
        cfg.gae_lambda,
        cfg.use_q_boost ? 1 : 0,
        cfg.dr_control_variate ? 1 : 0,
        cfg.kl_old_beta,
        cfg.kl_unif_beta,
        cfg.clip_lo,
        cfg.clip_hi,
        cfg.use_muon ? 1 : 0,
        r_accum,
        cfg.critic_replay_gens,
        cfg.critic_replay_passes,
        cfg.score_shaping_weight,
        num_forks,
        cfg.search_distill_every,
        cfg.multi_lambda ? 1 : 0,
        league_models.size(),
        cfg.aivat_in_rl ? 1 : 0,
        cfg.imag_deal_m
    );

    V72RlSummary summary{};
    summary.league_models_loaded = static_cast<int>(league_models.size());
    summary.multi_lambda_active = cfg.multi_lambda;
    summary.bc_anchor_allocated = need_actor_bc;
    summary.last_eff_kl_bc = cfg.kl_bc_beta;
    auto t_start = std::chrono::steady_clock::now();
    const int total_rl_gens = std::max(1, cfg.gens - cfg.critic_warmup_gens);
    int actor_opt_step = 0;
    int privq_opt_step = 0;
    U64 base_decisions = 0ULL;
    U64 session_decisions = 0ULL;
    if (!cfg.resume_opt_state_path.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before load opt_state");
        const V72OptStateHeader loaded_opt = load_v72_opt_state(
            cfg.resume_opt_state_path,
            cfg.use_muon,
            start_gen,
            actor,
            privq,
            opt_actor,
            opt_privq,
            opt_actor_muon,
            opt_privq_muon,
            use_actor_gpa ? actor_gpa_z.ptr : nullptr
        );
        actor_opt_step = static_cast<int>(loaded_opt.actor_opt_step);
        privq_opt_step = static_cast<int>(loaded_opt.privq_opt_step);
        base_decisions = loaded_opt.total_decisions;
        summary.total_decisions = base_decisions;
        std::printf(
            "[ppo-v72 resume] loaded opt_state=%s gen=%lld total_decisions=%llu "
            "actor_step=%d privq_step=%d muon=%u\n",
            cfg.resume_opt_state_path.c_str(),
            static_cast<long long>(loaded_opt.gen),
            static_cast<unsigned long long>(loaded_opt.total_decisions),
            actor_opt_step,
            privq_opt_step,
            loaded_opt.use_muon
        );
        std::fflush(stdout);
    }
    const std::string resolved_critic_arch = resolve_critic_arch_name(cfg);
    int edm2_step = std::max(0, cfg.edm2_start_step);
    auto make_ckpt_meta = [&](bool is_privq,
                              bool is_ema_ckpt,
                              const std::string& ema_kind,
                              float edm2_sigma_rel,
                              int save_gen) {
        const V72ModelConfig& mcfg = is_privq ? privq.cfg : actor.cfg;
        V72CkptMetaInfo minfo{};
        minfo.arch = is_privq ? resolved_critic_arch : cfg.arch;
        minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
        minfo.gen = save_gen;
        minfo.total_decisions = summary.total_decisions;
        minfo.wire_cols = mcfg.wire_width;
        minfo.wire_version = mcfg.wire_version;
        minfo.max_events = mcfg.effective_max_events();
        minfo.is_ema = is_ema_ckpt;
        minfo.privq_factorization_a = cfg.privq_factorization_a;
        minfo.enable_event_gru = mcfg.enable_event_gru;
        minfo.enable_s3_equiv = mcfg.enable_s3_equiv;
        minfo.directed_graph_bias = mcfg.directed_graph_bias;
        minfo.enable_cand_direct = mcfg.enable_cand_direct;
        minfo.ema_kind = ema_kind;
        minfo.edm2_sigma_rel = edm2_sigma_rel;
        minfo.edm2_step = (edm2_sigma_rel > 0.0F) ? edm2_step : 0;
        return build_v72_ckpt_metadata(minfo);
    };
    int last_saved_gen = -1;
    int last_edm2_snap_gen = -1;
    auto save_rl_edm2_step_snaps = [&](int save_gen) {
        if (!cfg.enable_edm2_ema || cfg.edm2_snap_every <= 0 || save_gen <= 0 ||
            save_gen == last_edm2_snap_gen || actor_edm2_0.ptr == nullptr ||
            actor_edm2_1.ptr == nullptr) {
            return;
        }
        ck(cudaStreamSynchronize(stream), "sync rl edm2 snap");
        char gen_tag[32];
        std::snprintf(gen_tag, sizeof(gen_tag), "gen%05d", save_gen);
        const auto meta_edm0 = make_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
        const auto meta_edm1 = make_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
        {
            EvalEmaSaveGuard ema_guard(actor, actor_edm2_0.ptr);
            actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key0 + "." + gen_tag + ".safetensors",
                true,
                &meta_edm0
            );
        }
        {
            EvalEmaSaveGuard ema_guard(actor, actor_edm2_1.ptr);
            actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key1 + "." + gen_tag + ".safetensors",
                true,
                &meta_edm1
            );
        }
        prune_rl_edm2_step_snaps(cfg.out_dir, edm2_key0, cfg.edm2_max_snaps);
        prune_rl_edm2_step_snaps(cfg.out_dir, edm2_key1, cfg.edm2_max_snaps);
        last_edm2_snap_gen = save_gen;
    };
    auto save_rl_checkpoints = [&](int save_gen) {
        ck(cudaStreamSynchronize(stream), "sync rl save");
        const auto meta_act_lat = make_ckpt_meta(false, false, "latest", 0.0F, save_gen);
        const auto meta_act_ema = make_ckpt_meta(false, true, "ema", 0.0F, save_gen);
        const auto meta_act_eval_ema = make_ckpt_meta(false, true, "eval_ema", 0.0F, save_gen);
        const auto meta_prq_lat = make_ckpt_meta(true, false, "privq_latest", 0.0F, save_gen);
        const auto meta_prq_ema = make_ckpt_meta(true, true, "privq_ema", 0.0F, save_gen);
        actor.save_safetensors(cfg.out_dir + "/actor.latest.safetensors", false, &meta_act_lat);
        actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &meta_act_ema);
        if (actor_eval_ema.ptr != nullptr) {
            EvalEmaSaveGuard ema_guard(actor, actor_eval_ema.ptr);
            actor.save_safetensors(
                cfg.out_dir + "/actor.eval_ema.safetensors",
                true,
                &meta_act_eval_ema
            );
        }
        if (cfg.enable_edm2_ema && actor_edm2_0.ptr != nullptr && actor_edm2_1.ptr != nullptr) {
            const auto meta_edm0 =
                make_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
            const auto meta_edm1 =
                make_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
            {
                EvalEmaSaveGuard ema_guard(actor, actor_edm2_0.ptr);
                actor.save_safetensors(
                    cfg.out_dir + "/actor." + edm2_key0 + ".safetensors",
                    true,
                    &meta_edm0
                );
            }
            {
                EvalEmaSaveGuard ema_guard(actor, actor_edm2_1.ptr);
                actor.save_safetensors(
                    cfg.out_dir + "/actor." + edm2_key1 + ".safetensors",
                    true,
                    &meta_edm1
                );
            }
            if (cfg.edm2_snap_every > 0 &&
                ((save_gen % cfg.edm2_snap_every) == 0 || save_gen == cfg.gens)) {
                save_rl_edm2_step_snaps(save_gen);
            }
        }
        if (use_actor_gpa && actor_gpa_z.ptr != nullptr && actor_gpa_tmp.ptr != nullptr) {
            v72_recover_gpa_primal_x(
                actor,
                actor.master_f32,
                actor_gpa_z.ptr,
                actor_gpa_tmp.ptr,
                cfg.actor_gpa_mu_y,
                0.0F,
                stream
            );
            ck(cudaStreamSynchronize(stream), "sync rl gpa_x save");
            const auto meta_gpa_x = make_ckpt_meta(false, true, "gpa_x", 0.0F, save_gen);
            EvalEmaSaveGuard gpa_guard(actor, actor_gpa_tmp.ptr);
            actor.save_safetensors(cfg.out_dir + "/actor.gpa_x.safetensors", true, &meta_gpa_x);
        }
        privq.save_safetensors(cfg.out_dir + "/privq.latest.safetensors", false, &meta_prq_lat);
        privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &meta_prq_ema);
        save_v72_opt_state(
            cfg.out_dir + "/opt_state.bin",
            cfg.use_muon,
            save_gen,
            summary.total_decisions,
            actor_opt_step,
            privq_opt_step,
            actor,
            privq,
            opt_actor,
            opt_privq,
            opt_actor_muon,
            opt_privq_muon,
            use_actor_gpa ? actor_gpa_z.ptr : nullptr
        );
        write_v72_checkpoint_meta_atomic(
            cfg.out_dir + "/checkpoint_meta.json",
            save_gen,
            summary.total_decisions,
            actor_opt_step,
            privq_opt_step,
            cfg.use_muon,
            is_scratch,
            edm2_step
        );
        last_saved_gen = save_gen;
    };
    U64 hanchans_total = 0ULL;
    U64 kyokus_total = 0ULL;
    const U64 start_off = static_cast<U64>(std::max(0, start_gen - 1));
    U64 rng_tick = start_off * U64{1000};
    float bc_transfer_frac = (start_gen > 1 && cfg.kl_bc_decay_gens > 0 && !cfg.bc_transfer_to_ema)
        ? (std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F) *
           std::min(
               1.0F,
               static_cast<float>(std::max(0, start_gen - 1 - cfg.critic_warmup_gens)) /
                   static_cast<float>(cfg.kl_bc_decay_gens)
           ))
        : 0.0F;
    float live_alpha_q = 0.0F;
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    double ema_cstar_num[4] = {0.0, 0.0, 0.0, 0.0};
    double ema_cstar_den[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_cstar_ema[4] = {false, false, false, false};
    float cstar_opp = 0.0F;
    double ema_cstar_opp_num = 0.0;
    double ema_cstar_opp_den = 0.0;
    bool has_cstar_opp_ema = false;
    const bool vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    const float init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active && rb.h_aivat_w_pinned != nullptr) {
        for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
            rb.h_aivat_w_pinned[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl init vr2 w");
    }
    double ema_aivat_gram[kV72Vr2GramDoubles]{};
    bool has_aivat_gram = false;
    float last_aivat_w_l2 = 0.0F;
    int gen_imag_deal_n = 0;
    float ema_fork_slope = 0.0F;
    float ema_fork_sign = 0.5F;
    float ema_strat_fork_sign = 0.5F;
    bool has_fork_stats = false;
    bool has_fork_slope = false;
    bool has_strat_fork_stats = false;
    float ema_regret_slope = 0.0F;
    float ema_regret_sign = 0.5F;
    float ema_regret_strat_sign = 0.5F;
    bool has_regret_stats = false;
    bool has_regret_slope = false;
    bool has_regret_strat_stats = false;
    float gen_regret_pair_mse = 0.0F;
    detail::V72PooledRegretCalib regret_pool;
    detail::V72PooledCalibStats gen_regret_pool{};
    U32 gen_tv_verified = 0U;
    int gen_tv_ring_fill = 0;
    int gen_tv_calib_fill = 0;
    U32 gen_tv_overflow = 0U;
    float gen_tv_q_loss_total = 0.0F;
    float gen_tv_q_mse = 0.0F;
    float gen_tv_q_act_rk4_ce = 0.0F;
    float gen_tv_rk4_ce = 0.0F;
    std::int64_t tv_opt_steps_total = 0;
    detail::V72TvUniformEval gen_tv_unif{};
    std::vector<float> win_gen_ms;
    std::vector<float> win_agn;
    std::vector<float> win_cgn;
    std::vector<float> win_clip;

    const int critic_lr_warmup = (cfg.critic_warmup_gens > 0)
        ? std::min(cfg.critic_warmup_gens, std::max(1, cfg.lr_warmup_gens))
        : cfg.lr_warmup_gens;

    auto reset_gen_gn_max = [&](V72OptState& opt_m, RlAdamState& opt_a) {
        float* gn = cfg.use_muon ? opt_m.grad_norm_sq_dev : opt_a.grad_norm_sq4;
        if (gn != nullptr) {
            ck(cudaMemsetAsync(gn + 4, 0, 4U * sizeof(float), stream), "rl reset gn max");
        }
    };
    auto reset_nonfinite_accum = [&](V72OptState& opt_m, RlAdamState& opt_a) {
        U32* nf = cfg.use_muon ? opt_m.nonfinite_dev : opt_a.nonfinite;
        if (nf != nullptr) {
            ck(cudaMemsetAsync(nf + 1, 0, sizeof(U32), stream), "rl reset nf accum");
        }
    };

    bool gpa_warmup_synced = false;

    for (int gen = start_gen; gen <= cfg.gens; ++gen) {
        const auto t_gen0 = std::chrono::steady_clock::now();
        // Reset per-gen max grad norm every gen; keep nonfinite accumulators running until
        // want_log reads and resets them (fixes V72-10 undercounting when log_every > 1).
        reset_gen_gn_max(opt_actor_muon, opt_actor);
        reset_gen_gn_max(opt_privq_muon, opt_privq);
        if (gen == start_gen) {
            reset_nonfinite_accum(opt_actor_muon, opt_actor);
            reset_nonfinite_accum(opt_privq_muon, opt_privq);
        }
        const bool critic_only = (gen <= cfg.critic_warmup_gens);
        const int rl_gen = std::max(1, gen - cfg.critic_warmup_gens);
        const float cur_actor_lr = rl_scheduled_lr_wsd(
            cfg.actor_lr,
            cfg.lr_min_ratio,
            rl_gen,
            cfg.lr_warmup_gens,
            total_rl_gens,
            cfg.wsd_stable_frac
        );
        const float actor_lr_ratio = (cfg.actor_lr > 0.0F) ? (cur_actor_lr / cfg.actor_lr) : 1.0F;
        const float cur_critic_lr = [&]() {
            if (critic_only && cfg.critic_warmup_lr > 0.0F) {
                return cfg.critic_warmup_lr;
            }
            const float base_sched = rl_scheduled_lr_wsd(
                cfg.critic_lr,
                cfg.lr_min_ratio,
                gen,
                critic_lr_warmup,
                cfg.gens,
                cfg.wsd_stable_frac
            );
            if (cfg.critic_lr_exp > 0.0F && std::fabs(cfg.critic_lr_exp - 1.0F) > 1.0e-4F &&
                gen > critic_lr_warmup && cfg.critic_lr > 0.0F) {
                const float ratio = std::clamp(base_sched / cfg.critic_lr, 1.0e-6F, 1.0F);
                return cfg.critic_lr * std::pow(ratio, cfg.critic_lr_exp);
            }
            return base_sched;
        }();
        const int w_ref = std::max(1, cfg.lr_warmup_gens);
        const float clip_min = cfg.clip_min;
        float cur_clip_lo = cfg.clip_lo;
        float cur_clip_hi = cfg.clip_hi;
        if (cfg.clip_power > 0.0F) {
            const float clip_ratio = (!critic_only && rl_gen > w_ref)
                ? std::clamp(
                      std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.clip_power
                      ),
                      0.0F,
                      1.0F
                  )
                : 1.0F;
            cur_clip_lo = std::max(clip_min, cfg.clip_lo * clip_ratio);
            cur_clip_hi = std::max(clip_min, cfg.clip_hi * clip_ratio);
        } else if (cfg.decay_clip && !critic_only && (rl_gen > cfg.lr_warmup_gens)) {
            cur_clip_lo = std::max(clip_min, cfg.clip_lo * actor_lr_ratio);
            cur_clip_hi = std::max(clip_min, cfg.clip_hi * actor_lr_ratio);
        }
        const float tau_e = std::min(
            1.0F,
            static_cast<float>(std::max(0, rl_gen - 1)) /
                static_cast<float>(std::max(1, total_rl_gens - 1))
        );
        const float cos_e = 0.5F * (1.0F + std::cos(3.1415926535F * tau_e));
        const float cur_ent_scale =
            rl_scheduled_ent_scale(cfg.ent_scale, cfg.ent_scale_end, rl_gen, total_rl_gens);
        const float cur_kl_unif =
            rl_scheduled_ent_scale(cfg.kl_unif_beta, cfg.kl_unif_end, rl_gen, total_rl_gens);
        float cur_kl_unif_fwd_scale = 1.0F;
        if (std::fabs(cfg.kl_unif_fwd_scale_end - 1.0F) > 1.0e-7F) {
            if (cfg.kl_unif_power > 0.0F && cfg.kl_unif_fwd_scale_end < 1.0F) {
                const float r_fwd = (!critic_only && rl_gen > w_ref)
                    ? std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.kl_unif_power
                      )
                    : 1.0F;
                cur_kl_unif_fwd_scale = std::max(cfg.kl_unif_fwd_scale_end, r_fwd);
            } else {
                cur_kl_unif_fwd_scale = std::max(
                    0.0F,
                    cfg.kl_unif_fwd_scale_end + (1.0F - cfg.kl_unif_fwd_scale_end) * cos_e
                );
            }
        }
        float cur_kl_ema_base = std::max(0.0F, cfg.kl_ema_beta);
        if (cfg.kl_ema_power > 0.0F) {
            if (cur_kl_ema_base > 0.0F) {
                const float r_ema = (!critic_only && rl_gen > w_ref)
                    ? std::pow(
                          static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                          cfg.kl_ema_power
                      )
                    : 1.0F;
                cur_kl_ema_base = std::max(std::max(0.0F, cfg.kl_ema_end), cur_kl_ema_base * r_ema);
            }
        } else if (cfg.kl_ema_end >= 0.0F) {
            cur_kl_ema_base =
                std::max(0.0F, cfg.kl_ema_end + (cur_kl_ema_base - cfg.kl_ema_end) * cos_e);
        }
        const float reading_w_start = std::max(0.0F, cfg.reading_target_weight);
        const float cur_reading_target_w = (cfg.reading_target_end >= 0.0F)
            ? std::max(
                  0.0F,
                  cfg.reading_target_end + (reading_w_start - cfg.reading_target_end) * cos_e
              )
            : reading_w_start;
        const float cur_v73_lr_mult =
            v73_new_layer_lr_mult_for_gen_rl(gen, cfg.v73_new_layer_lr_mult);
        const int qpub_start_gen = std::max(cfg.critic_warmup_gens, 40);
        const float eff_qpub_w = (use_actor_qpub && !critic_only && gen > qpub_start_gen)
            ? (cfg.actor_qpub_rank4_weight *
               std::min(1.0F, static_cast<float>(gen - qpub_start_gen) / 50.0F))
            : 0.0F;
        const float eff_vh_priv_beta = (use_actor_vh_priv && !critic_only)
            ? (std::clamp(cfg.actor_vh_priv_blend, 0.0F, 1.0F) *
               std::min(1.0F, static_cast<float>(rl_gen) / 50.0F))
            : 0.0F;
        const float eff_vh_hlg_beta = (cfg.hlgauss_weight > 0.0F) ? eff_vh_priv_beta : 0.0F;
        float cur_ema_beta = cfg.ema_beta;
        if (cfg.ema_beta_start >= 0.0F && cfg.ema_beta_ramp_gens > 0) {
            const float e_frac = std::clamp(
                static_cast<float>(std::max(0, rl_gen - 1)) /
                    static_cast<float>(cfg.ema_beta_ramp_gens),
                0.0F,
                1.0F
            );
            cur_ema_beta = cfg.ema_beta_start + e_frac * (cfg.ema_beta - cfg.ema_beta_start);
        }
        if (use_actor_gpa && !critic_only && !gpa_warmup_synced) {
            if (actor_opt_step == 0 && actor_gpa_z.ptr != nullptr) {
                ck(cudaMemcpyAsync(
                       actor_gpa_z.ptr,
                       actor.master_f32,
                       actor.total_numel * sizeof(float),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl gpa warmup sync");
            }
            gpa_warmup_synced = true;
        }
        const float frac = (cfg.alpha_q_warmup_gens > 0)
            ? std::min(
                  1.0F,
                  static_cast<float>(rl_gen - 1) / static_cast<float>(cfg.alpha_q_warmup_gens)
              )
            : 1.0F;
        const float target_alpha_q =
            critic_only ? 0.0F : (cfg.alpha_q_start + frac * (cfg.alpha_q_end - cfg.alpha_q_start));
        const float gae_alpha_q = critic_only
            ? 0.0F
            : ((cfg.gate_alpha_q_on_calib && num_forks > 0) ? live_alpha_q : target_alpha_q);
        const float cur_opp_cv_scale =
            (qboost4_active && !critic_only) ? std::min(gae_alpha_q, cstar_opp) : 0.0F;
        // Rollout-wide randomized multi-wave counterfactual fork schedule:
        // Pick K_waves distinct Philox-shuffled timesteps across [0..T-1], reserving ~25% of
        // forks for unbiased uniform calibration and ~75% for strategic prioritized spots.
        std::vector<int> fork_wave_at_t(static_cast<Sz>(T), -1);
        std::vector<int> wave_base;
        std::vector<int> wave_unif;
        std::vector<int> wave_strat;
        std::vector<bool> step_has_fork(static_cast<Sz>(T), false);
        if (num_forks > 0) {
            const int k_waves = std::min(T, std::min(num_forks, 8));
            const int total_unif = (num_forks >= 4) ? std::max(1, num_forks / 4) : num_forks;
            std::vector<int> t_perm(static_cast<Sz>(T));
            std::iota(t_perm.begin(), t_perm.end(), 0);
            const U32 w_stream = make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 2);
            for (int w = 0; w < k_waves; ++w) {
                const U32 r = philox4x32_10(
                                  static_cast<U32>(w),
                                  static_cast<U32>(gen),
                                  w_stream,
                                  0U,
                                  static_cast<U32>(cfg.seed),
                                  static_cast<U32>(cfg.seed >> 32U)
                )
                                  .v0;
                const int j = w + static_cast<int>(r % static_cast<U32>(T - w));
                std::swap(t_perm[static_cast<Sz>(w)], t_perm[static_cast<Sz>(j)]);
            }
            std::sort(t_perm.begin(), t_perm.begin() + k_waves);
            wave_base.resize(static_cast<Sz>(k_waves), 0);
            wave_unif.resize(static_cast<Sz>(k_waves), 0);
            wave_strat.resize(static_cast<Sz>(k_waves), 0);
            int cur_slot = 0;
            int rem_unif = total_unif;
            for (int w = 0; w < k_waves; ++w) {
                const int wc = (num_forks / k_waves) + ((w < (num_forks % k_waves)) ? 1 : 0);
                const int uw_want = (total_unif / k_waves) + ((w < (total_unif % k_waves)) ? 1 : 0);
                const int uw = std::min(rem_unif, std::min(wc, uw_want));
                rem_unif -= uw;
                const int sw = wc - uw;
                wave_base[static_cast<Sz>(w)] = cur_slot;
                wave_unif[static_cast<Sz>(w)] = uw;
                wave_strat[static_cast<Sz>(w)] = sw;
                cur_slot += wc;
                const int wt = t_perm[static_cast<Sz>(w)];
                fork_wave_at_t[static_cast<Sz>(wt)] = w;
                step_has_fork[static_cast<Sz>(wt)] = true;
            }
        }
        bool fork_ran_this_gen = false;
        int gen_fork_unif_valid = 0;
        int gen_fork_strat_valid = 0;
        float gen_valid_forks_per_mdec = 0.0F;
        const bool want_bc_fwd =
            need_bc_kl && !critic_only && (cfg.kl_bc_beta * (1.0F - bc_transfer_frac) > 1.0e-7F);
        ck(cudaMemsetAsync(rb.style_stats7, 0, 7U * sizeof(U32), stream), "zero style7");
        if (gen == start_gen) {
            ck(cudaMemsetAsync(rb.game_stats4, 0, 4U * sizeof(U32), stream), "zero game4");
        }
        double fork_ms = 0.0;

        // 1. Rollout T steps across B parallel MahCu games on GPU
        if (vr2_active) {
            ck(cudaMemsetAsync(
                   rb.chance_cv4,
                   0,
                   static_cast<Sz>(T) * static_cast<Sz>(B) * 4U * sizeof(float),
                   stream
               ),
               "rl zero cv4");
            ck(cudaMemsetAsync(
                   rb.aivat_delta_ch,
                   0,
                   static_cast<Sz>(T) * static_cast<Sz>(B) * 4U * static_cast<Sz>(kV72Vr2RidgeDim) *
                       sizeof(float),
                   stream
               ),
               "rl zero delta21");
        }
        if (cfg.imag_deal_m > 0) {
            ck(cudaMemsetAsync(rb.kd_cnt, 0, sizeof(U32), stream), "rl zero kd_cnt");
        }
        for (int t = 0; t < T; ++t) {
            const Sz tu = static_cast<Sz>(t);
            const Sz bu = static_cast<Sz>(B);
            const Sz ccu = static_cast<Sz>(rb.cap_cands);

            auto* pub_t = rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats);
            auto* priv_t = rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats);
            auto* ev_t = rb.events_u32 + tu * bu * ev_s;
            auto* evl_t = rb.event_lens + tu * bu;
            auto* desc_t = rb.desc_compact + tu * ccu * 16U;
            auto* off_t = rb.offsets + tu * bu;
            auto* lc_t = rb.lc + tu * bu;
            auto* b1c_t = rb.b1_counts + tu * bu * 148U;
            auto* b1r_t = rb.b1_rows + tu * bu * 4U;
            auto* b1k_t = rb.b1_cols + tu * bu * 37U;
            auto* b2w_t = rb.b2_wait + tu * bu * 102U;
            auto* b2d_t = rb.b2_danger + tu * bu * 102U;

            batch.extract_lane_rollout_meta_async(rb.meta_pre, B, stream);

            const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
            mahcu::PacketV72DenseViews pv{};
            pv.tok_v71_bf16 = rb.tok71_tmp;
            pv.desc_i8 = rb.desc_dense_tmp;
            pv.tok_v72_pub_bf16 = pub_t;
            pv.events_u32 = any_eg ? ev_t : nullptr;
            pv.event_lens = any_eg ? evl_t : nullptr;
            pv.tok_v72_priv_bf16 = priv_t;
            pv.b1_cd1_4x37 = b1c_t;
            pv.b1_row_sums_4 = b1r_t;
            pv.b1_col_sums_37 = b1k_t;
            pv.b2_wait_u64 = rb.b2_wait_u64_tmp;
            pv.b2_danger_u64 = rb.b2_danger_u64_tmp;
            if (is_v73) {
                pv.tok_ext_bf16 =
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
                pv.cand_feat_bf16 = use_gh200
                    ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                    : rb.cand_feat_d;
            }
            if (use_reading_target) {
                pv.reading_opp_f32 =
                    rb.reading_opp + tu * bu * 3U * static_cast<Sz>(kV73ReadingOppDim);
                pv.reading_tile_f32 =
                    rb.reading_tile + tu * bu * 34U * static_cast<Sz>(kV73ReadingTileDim);
            }
            pv.max_events = ev_stride;
            pv.enable_s3_equiv = acfg.enable_s3_equiv;
            if (use_gh200) {
                pv.compact_desc_i8 = desc_t;
                pv.compact_offsets = off_t;
                pv.compact_lc = lc_t;
                pv.d_tc2_out = rb.d_tc_tmp;
                pv.h_tc2_pinned = rb.h_tc_pinned;
                pv.tc2_ready_event = gh_sync.tc_ev;
                pv.compact_cap_cands = rb.cap_cands;
            }
            batch.encode_packet_v72_dense_async(pv, stream);
            if (cfg.multi_lambda) {
                v72_rl_stamp_lambda_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    stream>>>({pub_t, priv_t, rb.lane_lid, rb.lane_lambda, B});
                ck(cudaGetLastError(), "rl stamp lambda");
            }

            if (use_gh200) {
                v72_rl_unpack_b2_kernel<<<
                    static_cast<unsigned int>((B * 102 + 255) / 256),
                    256U,
                    0U,
                    stream>>>(rb.b2_wait_u64_tmp, rb.b2_danger_u64_tmp, b2w_t, b2d_t, B);
                ck(cudaGetLastError(), "rl unpack b2");
                ck(cudaEventSynchronize(gh_sync.tc_ev), "gh200 sync tc2");
            } else {
                ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "rl zero tc2");
                v72_rl_compact_desc_kernel<<<
                    static_cast<unsigned int>((B + 3) / 4),
                    128U,
                    0U,
                    stream>>>(
                    {rb.desc_dense_tmp,
                     any_eg ? evl_t : nullptr,
                     desc_t,
                     off_t,
                     lc_t,
                     rb.d_tc_tmp,
                     B,
                     rb.cap_cands,
                     is_v73 ? rb.cand_feat_d : nullptr,
                     is_v73 ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                            : nullptr}
                );
                ck(cudaGetLastError(), "rl compact desc");
                v72_rl_unpack_b2_kernel<<<
                    static_cast<unsigned int>((B * 102 + 255) / 256),
                    256U,
                    0U,
                    stream>>>(rb.b2_wait_u64_tmp, rb.b2_danger_u64_tmp, b2w_t, b2d_t, B);
                ck(cudaGetLastError(), "rl unpack b2");

                ck(cudaMemcpyAsync(
                       rb.h_tc_pinned,
                       rb.d_tc_tmp,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "rl d2h tc2");
                ck(cudaStreamSynchronize(stream), "rl sync tc2");
            }
            const int tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
            const int max_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
            tc_per_t[tu] = tc;
            ev_per_t[tu] = max_ev;

            if (tc <= 0) {
                ck(cudaMemsetAsync(rb.valid_step + tu * bu, 0, bu, stream), "rl zero valid tc0");
                if (has_league) {
                    ck(cudaMemsetAsync(rb.hero_mask + tu * bu, 0, bu, stream), "rl zero hmask tc0");
                }
                batch.reset_with_epoch_async(next_epoch_seed(), stream);
                if (cfg.aivat_in_rl) {
                    mahcu::aivat_rl_sync_reset_lanes_async(batch, rb.aivat_states, nullptr, stream);
                }
                continue;
            }

            V72ForwardInput fin_a{};
            fin_a.batch = B;
            fin_a.total_cands = tc;
            fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(pub_t);
            if (acfg.is_v73_wire()) {
                fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                    rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                );
            }
            fin_a.desc_i8 = desc_t;
            fin_a.offsets = off_t;
            fin_a.legal_count = lc_t;
            fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0) ? ev_t : nullptr;
            fin_a.event_lens = (acfg.enable_event_gru && max_ev > 0) ? evl_t : nullptr;
            fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_a.cd1_row_sums_4 = b1r_t;
            fin_a.cd1_col_sums_37 = b1k_t;

            // Current actor forward -> old_logp + sample chosen action
            V72ForwardOutput fout_a{};
            fin_a.skip_value_head = true;
            fin_a.skip_belief_heads = true;
            fin_a.skip_q_pub_head = true;
            if (has_league && rb.use_league_slice) {
                RlLeagueSlicePackArgs lpa{};
                lpa.desc_compact_in = desc_t;
                lpa.cand_feat_in = acfg.is_v73_wire()
                    ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                    : nullptr;
                lpa.offsets_in = off_t;
                lpa.lc_in = lc_t;
                lpa.opp_desc_out = rb.opp_desc_c;
                lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rb.opp_cand_feat_c : nullptr;
                lpa.opp_offsets_out = rb.opp_offsets;
                lpa.d_tc_opp_out = rb.d_tc_opp;
                lpa.slice_start = rb.league_slice_start;
                lpa.slice_len = rb.league_slice_len;
                lpa.opp_cap_cands = rb.opp_cap_cands;
                launch_v72_league_slice_pack_cands(lpa, stream);
                ck(cudaMemcpyAsync(
                       rb.h_tc_opp_pin,
                       rb.d_tc_opp,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "rl d2h tc_opp");
                ck(cudaEventRecord(rb.league_tc_ev, stream), "rl rec league_tc_ev");
            }
            v72_model_forward(actor, ws_actor, fin_a, fout_a, false, stream);
            ++rng_tick;
            const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
            launch_v72_logsoftmax_sample(
                {B,
                 inv_tau,
                 rng_tick,
                 cfg.seed,
                 make_v72_rng_stream(V72RngDomain::ActorRollout, 0, 0)},
                {fout_a.action_logits,
                 desc_t,
                 off_t,
                 lc_t,
                 rb.old_logp + tu * ccu,
                 rb.chosen_idx + tu * bu,
                 rb.actions_tmp,
                 rb.cat_win + tu * bu,
                 nullptr,
                 (rb.score_wt != nullptr) ? (rb.score_wt + tu * bu) : nullptr,
                 nullptr,
                 nullptr,
                 fin_a.tokens_bf16},
                stream
            );

            // Phase-4 Heterogeneous Per-Seat League: run each opponent model & merge non-hero seats
            // (records executed action, candidate index, and actual behavior log-probs for critic/V_exp!)
            if (has_league) {
                const int n_lm = static_cast<int>(league_models.size());
                if (rb.use_league_slice) {
                    ck(cudaEventSynchronize(rb.league_tc_ev), "rl sync league_tc_ev");
                    const int tc_opp =
                        static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                    if (tc_opp <= 0) {
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_pre,
                             rb.opp_seat_model,
                             off_t,
                             lc_t,
                             rb.old_logp + tu * ccu,
                             nullptr,
                             nullptr,
                             nullptr,
                             rb.actions_tmp,
                             rb.chosen_idx + tu * bu,
                             rb.beh_logp + tu * ccu,
                             rb.hero_mask + tu * bu,
                             B,
                             0,
                             0},
                            rb.opp_offsets,
                            rb.league_slice_start,
                            stream
                        );
                    } else {
                        const V72ForwardInput fin_opp = make_league_slice_fwd_input(
                            fin_a,
                            rb.league_slice_start,
                            rb.league_slice_len,
                            tc_opp,
                            ev_s,
                            rb.opp_desc_c,
                            rb.opp_cand_feat_c,
                            rb.opp_offsets,
                            acfg.is_v73_wire()
                        );
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *league_models[static_cast<Sz>(m)],
                                *ws_league,
                                fin_opp,
                                fout_lg,
                                false,
                                stream
                            );
                            ++rng_tick;
                            launch_v72_logsoftmax_sample(
                                {rb.league_slice_len,
                                 inv_tau,
                                 rng_tick,
                                 cfg.seed,
                                 make_v72_rng_stream(V72RngDomain::LeagueOpponent, 0, m + 1)},
                                {fout_lg.action_logits,
                                 rb.opp_desc_c,
                                 rb.opp_offsets,
                                 lc_t + static_cast<Sz>(rb.league_slice_start),
                                 rb.opp_logp_tmp,
                                 rb.opp_chosen_idx_tmp,
                                 rb.opp_actions_tmp,
                                 nullptr},
                                stream
                            );
                            launch_v72_rl_league_merge_slice(
                                {rb.meta_pre,
                                 rb.opp_seat_model,
                                 off_t,
                                 lc_t,
                                 rb.old_logp + tu * ccu,
                                 rb.opp_logp_tmp,
                                 rb.opp_chosen_idx_tmp,
                                 rb.opp_actions_tmp,
                                 rb.actions_tmp,
                                 rb.chosen_idx + tu * bu,
                                 rb.beh_logp + tu * ccu,
                                 rb.hero_mask + tu * bu,
                                 B,
                                 m,
                                 m},
                                rb.opp_offsets,
                                rb.league_slice_start,
                                stream
                            );
                        }
                    }
                } else {
                    V72ForwardInput fin_anc = fin_a;
                    fin_anc.skip_value_head = true;
                    fin_anc.skip_belief_heads = true;
                    fin_anc.skip_q_pub_head = true;
                    for (int m = 0; m < n_lm; ++m) {
                        V72ForwardOutput fout_lg{};
                        v72_model_forward(
                            *league_models[static_cast<Sz>(m)],
                            *ws_league,
                            fin_anc,
                            fout_lg,
                            false,
                            stream
                        );
                        ++rng_tick;
                        launch_v72_logsoftmax_sample(
                            {B,
                             inv_tau,
                             rng_tick,
                             cfg.seed,
                             make_v72_rng_stream(V72RngDomain::LeagueOpponent, 0, m + 1)},
                            {fout_lg.action_logits,
                             desc_t,
                             off_t,
                             lc_t,
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             nullptr},
                            stream
                        );
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_pre,
                             rb.opp_seat_model,
                             off_t,
                             lc_t,
                             rb.old_logp + tu * ccu,
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             rb.actions_tmp,
                             rb.chosen_idx + tu * bu,
                             rb.beh_logp + tu * ccu,
                             rb.hero_mask + tu * bu,
                             B,
                             m,
                             m},
                            nullptr,
                            0,
                            stream
                        );
                    }
                }
            }

            // Rollout-wide zero-sync counterfactual fork snapshot: at each Philox-randomized wave
            // timestep, select disjoint uniform-calibration + strategic-prioritized lanes and
            // snapshot paired worlds into fork_batch. The actual 2*F rollout runs once after Sweep 1
            // so PrivQCritic EMA stays 100% L2-resident across all T steps without inline breaks!
            if (num_forks > 0 && fork_wave_at_t[tu] >= 0) {
                const auto t_fk0 = std::chrono::steady_clock::now();
                const int w = fork_wave_at_t[tu];
                const int w_cnt = wave_unif[static_cast<Sz>(w)] + wave_strat[static_cast<Sz>(w)];
                ++rng_tick;
                RlForkSelectWaveArgs fwa{};
                fwa.meta_pre = rb.meta_pre;
                fwa.lc = lc_t;
                fwa.cat_win = rb.cat_win + tu * bu;
                fwa.scratch_keys_b = rb.fork_keys_b;
                fwa.fork_src_lane = rb.fork_src_lane;
                fwa.fork_src_t = rb.fork_src_t;
                fwa.fork_is_unif = rb.fork_is_unif;
                fwa.games = B;
                fwa.cur_t = t;
                fwa.slot_base = wave_base[static_cast<Sz>(w)];
                fwa.n_unif = wave_unif[static_cast<Sz>(w)];
                fwa.n_strat = wave_strat[static_cast<Sz>(w)];
                fwa.rng_seed = cfg.seed;
                fwa.rng_step = rng_tick;
                fwa.rng_stream_id = make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 1);
                fwa.hero_mask = has_league ? (rb.hero_mask + tu * bu) : nullptr;
                fwa.mask_tv_heldout = tv_ring.enabled();
                launch_v72_fork_select_wave(fwa, stream);
                const U64 fork_pair_seed_base = mahcu::mix_u64(
                    cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                    static_cast<U64>(0xF02C5EED0000ULL)
                );
                fork_batch->copy_indexed_pairs_from_async(
                    batch,
                    rb.fork_src_lane + wave_base[static_cast<Sz>(w)],
                    w_cnt,
                    wave_base[static_cast<Sz>(w)],
                    num_forks,
                    stream,
                    fork_pair_seed_base
                );
                fork_ran_this_gen = true;
                fork_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_fk0
                )
                               .count();
            }

            if (tv_ring.enabled()) {
                ck(cudaMemcpyAsync(
                       tv_ring.meta_pre_tb + tu * bu,
                       rb.meta_pre,
                       bu * sizeof(mahcu::LaneRolloutMeta),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "tv cpy meta_pre");
            }

            // Step MahCu environment, record all 4 seats' rewards/ranks in real point units,
            // and immediately reset any newly terminated lanes to fresh unique deals (0 zombies!).
            if (cfg.aivat_in_rl) {
                for (int s = 0; s < 4; ++s) {
                    batch.aivat_pre_action_ura_async(
                        rb.actions_tmp,
                        rb.aivat_states + static_cast<Sz>(s) * bu,
                        stream
                    );
                }
            }
            batch.step_cohort_async(rb.actions_tmp, stream, true);
            batch.extract_lane_rollout_meta_async(rb.meta_post, B, stream);
            v72_rl_reward_delta4_kernel<<<
                static_cast<unsigned int>((B + 255) / 256),
                256U,
                0U,
                stream>>>(
                {rb.meta_pre,
                 rb.meta_post,
                 cfg.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.actor_seat + tu * bu,
                 rb.valid_step + tu * bu,
                 rb.rewards4 + tu * bu * 4U,
                 rb.ds4_pts + tu * bu * 4U,
                 rb.term_done + tu * bu,
                 rb.kyoku_done + tu * bu,
                 rb.term_rank4_abs + tu * bu * 4U,
                 rb.game_stats4,
                 B,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.score_shaping_weight,
                 rb.round_id + tu * bu}
            );
            ck(cudaGetLastError(), "rl reward delta4");
            if (cfg.aivat_in_rl) {
                batch.aivat_observe_post_step_4seat_async({rb.aivat_states, B}, stream);
                mahcu::aivat_rl_extract_step_delta_async(
                    {rb.aivat_states,
                     rb.aivat_w_lag,
                     rb.aivat_delta_ch + tu * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                     rb.chance_cv4 + tu * bu * 4U,
                     rb.valid_step + tu * bu,
                     B,
                     kV72Vr2RidgeDim},
                    stream
                );
            }
            if (cfg.imag_deal_m > 0) {
                mahcu::imag_deal_capture_step_async(
                    batch,
                    *imag_batch,
                    {rb.valid_step + tu * bu,
                     rb.kyoku_done + tu * bu,
                     rb.term_done + tu * bu,
                     rb.kd_t,
                     rb.kd_g,
                     rb.kd_dealer,
                     rb.kd_cnt,
                     t,
                     rb.imag_cap},
                    stream
                );
            }
            batch.reset_done_lanes_async(next_epoch_seed(), stream);
            if (cfg.aivat_in_rl) {
                mahcu::aivat_rl_sync_reset_lanes_async(
                    batch,
                    rb.aivat_states,
                    rb.term_done + tu * bu,
                    stream
                );
            }
            session_decisions += static_cast<U64>(B);
            summary.total_decisions = base_decisions + session_decisions;
        }
        if (use_gh200 && cfg.imag_deal_m > 0) {
            ck(cudaMemcpyAsync(
                   rb.h_kd_cnt_pinned,
                   rb.kd_cnt,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 imag d2h kd_cnt");
            ck(cudaEventRecord(gh_sync.kd_cnt_ev, stream), "gh200 rec kd_cnt");
        }
        launch_v72_accum_hero_style_stats(
            {rb.desc_compact,
             rb.offsets,
             rb.lc,
             rb.chosen_idx,
             rb.cat_win,
             rb.valid_step,
             has_league ? rb.hero_mask : nullptr,
             rb.style_stats7,
             T,
             B,
             rb.cap_cands},
            stream
        );
        if (has_league) {
            launch_v72_count_hero_per_tick(rb.hero_mask, T, B, rb.hero_cnt_t_dev, stream);
            ck(cudaMemcpyAsync(
                   rb.h_hero_cnt_t,
                   rb.hero_cnt_t_dev,
                   static_cast<Sz>(T) * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "rl d2h hero_cnt");
            ck(cudaEventRecord(rb.hero_cnt_ev, stream), "rl rec hero_cnt_ev");
        }

        bool gh200_fork_pending = false;
        bool gh200_fork_has_regret = false;
        auto finalize_fork_diag = [&](const std::uint8_t* h_fv,
                                      const std::uint8_t* h_fu,
                                      const float* h_ga,
                                      const float* h_gb,
                                      const float* h_ca,
                                      const float* h_cb,
                                      const float* h_da,
                                      const float* h_db) {
            double u_xy = 0.0;
            double u_xx = 0.0;
            int u_valid = 0;
            int u_sign_ok = 0;
            int s_valid = 0;
            int s_sign_ok = 0;
            double du_xy = 0.0;
            double du_xx = 0.0;
            int du_sign_ok = 0;
            int ds_sign_ok = 0;
            double d_mse_sum = 0.0;
            const bool has_reg = (regret_active && h_da != nullptr && h_db != nullptr);
            for (int fi = 0; fi < num_forks; ++fi) {
                if (h_fv[static_cast<Sz>(fi)] == 0U) {
                    continue;
                }
                const double dg =
                    static_cast<double>(h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]);
                const double dc =
                    static_cast<double>(h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]);
                const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
                const double dd = has_reg
                    ? static_cast<double>(h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)])
                    : 0.0;
                const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
                d_mse_sum += (dd - dg) * (dd - dg);
                if (h_fu[static_cast<Sz>(fi)] != 0U) {
                    ++u_valid;
                    u_xy += dg * dc;
                    u_xx += dc * dc;
                    if (sign_ok) {
                        ++u_sign_ok;
                    }
                    du_xy += dg * dd;
                    du_xx += dd * dd;
                    if (d_sign_ok) {
                        ++du_sign_ok;
                    }
                    if (has_reg) {
                        regret_pool.push(dd, dg);
                    }
                } else {
                    ++s_valid;
                    if (sign_ok) {
                        ++s_sign_ok;
                    }
                    if (d_sign_ok) {
                        ++ds_sign_ok;
                    }
                }
            }
            const int n_valid = u_valid + s_valid;
            gen_fork_unif_valid = u_valid;
            gen_fork_strat_valid = s_valid;
            if (n_valid > 0) {
                summary.fork_pairs_run += static_cast<U64>(n_valid);
                gen_valid_forks_per_mdec =
                    1.0e6F * static_cast<float>(n_valid) / static_cast<float>(std::max(1, B * T));
                summary.last_valid_forks_per_mdec = gen_valid_forks_per_mdec;
                if (has_reg) {
                    gen_regret_pair_mse =
                        static_cast<float>(d_mse_sum / static_cast<double>(n_valid));
                    summary.last_regret_pair_mse = gen_regret_pair_mse;
                }
            }
            // Calibration metrics strictly from the unbiased uniform fork subset!
            if (u_valid > 0) {
                const double mean_xx = u_xx / static_cast<double>(u_valid);
                const float sign_acc = static_cast<float>(u_sign_ok) / static_cast<float>(u_valid);
                if (!has_fork_stats) {
                    ema_fork_sign = sign_acc;
                    has_fork_stats = true;
                } else {
                    ema_fork_sign = 0.85F * ema_fork_sign + 0.15F * sign_acc;
                }
                if (mean_xx > 1.0e-5) {
                    const float slope = static_cast<float>(std::clamp(u_xy / u_xx, -5.0, 5.0));
                    if (!has_fork_slope) {
                        ema_fork_slope = slope;
                        has_fork_slope = true;
                    } else {
                        ema_fork_slope = 0.85F * ema_fork_slope + 0.15F * slope;
                    }
                }
                summary.last_fork_gap_slope = ema_fork_slope;
                summary.last_fork_sign_acc = ema_fork_sign;
                if (has_reg) {
                    const float d_sacc =
                        static_cast<float>(du_sign_ok) / static_cast<float>(u_valid);
                    if (!has_regret_stats) {
                        ema_regret_sign = d_sacc;
                        has_regret_stats = true;
                    } else {
                        ema_regret_sign = 0.85F * ema_regret_sign + 0.15F * d_sacc;
                    }
                    if ((du_xx / static_cast<double>(u_valid)) > 1.0e-5) {
                        const float d_slp =
                            static_cast<float>(std::clamp(du_xy / du_xx, -5.0, 5.0));
                        if (!has_regret_slope) {
                            ema_regret_slope = d_slp;
                            has_regret_slope = true;
                        } else {
                            ema_regret_slope = 0.85F * ema_regret_slope + 0.15F * d_slp;
                        }
                    }
                    summary.last_regret_sign_acc = ema_regret_sign;
                    summary.last_regret_gap_slope = ema_regret_slope;
                    gen_regret_pool = regret_pool.compute();
                    summary.last_regret_pool_n = gen_regret_pool.n;
                    summary.last_regret_pred_rms = gen_regret_pool.pred_rms;
                    summary.last_regret_pool_slope = gen_regret_pool.slope;
                    summary.last_regret_pool_slope_se = gen_regret_pool.slope_se;
                    summary.last_regret_pool_corr = gen_regret_pool.corr;
                    summary.last_regret_pool_sign_acc = gen_regret_pool.sign_acc;
                }
            }
            if (s_valid > 0) {
                const float s_acc = static_cast<float>(s_sign_ok) / static_cast<float>(s_valid);
                if (has_reg) {
                    const float ds_acc =
                        static_cast<float>(ds_sign_ok) / static_cast<float>(s_valid);
                    if (!has_regret_strat_stats) {
                        ema_regret_strat_sign = ds_acc;
                        has_regret_strat_stats = true;
                    } else {
                        ema_regret_strat_sign = 0.85F * ema_regret_strat_sign + 0.15F * ds_acc;
                    }
                    summary.last_regret_strat_sign_acc = ema_regret_strat_sign;
                }
                if (!has_strat_fork_stats) {
                    ema_strat_fork_sign = s_acc;
                    has_strat_fork_stats = true;
                } else {
                    ema_strat_fork_sign = 0.85F * ema_strat_fork_sign + 0.15F * s_acc;
                }
                summary.last_strat_fork_sign_acc = ema_strat_fork_sign;
            }
        };

        // Model-grouped post-rollout L2 sweeps: run ALL T steps of privq_ema contiguously, then
        // ALL T steps of actor_ema, then optional actor_bc. Keeps each 27 MB model's BF16 weights
        // hot in L2 cache instead of evicting 81 MB/step on both GH200 (50 MB L2) and RTX 5070!
        {
            const Sz bu = static_cast<Sz>(B);
            const Sz ccu = static_cast<Sz>(rb.cap_cands);

            // Sweep 1: Frozen PrivQCritic EMA contiguously across ALL T rollout steps
            const bool run_sd_planned =
                (!critic_only && cfg.search_distill_every > 0 &&
                 (rl_gen % cfg.search_distill_every) == 0 && cfg.search_distill_weight > 0.0F);
            const bool pure_v_priv_sweep =
                (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
                 !cfg.dr_control_variate && !cfg.kuba_baseline && eff_qpub_w <= 0.0F &&
                 !regret_active && cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F &&
                 !cfg.qboost_4seat && num_forks <= 0 && !run_sd_planned);
            const float* beh_base = has_league ? rb.beh_logp : rb.old_logp;
            for (int t = 0; t < T;) {
                const Sz tu = static_cast<Sz>(t);
                const int tc0 = tc_per_t[tu];
                if (tc0 <= 0) {
                    ++t;
                    continue;
                }
                const bool can_pair = pack2_enabled && (t + 1 < T) && (tc_per_t[tu + 1U] > 0) &&
                    (tc0 + tc_per_t[tu + 1U] <= 2 * cap_cands);
                if (can_pair) {
                    const int tc1 = tc_per_t[tu + 1U];
                    const int tc_eff = tc0 + tc1;
                    const int b_eff = 2 * B;
                    const int max_ev = std::max(ev_per_t[tu], ev_per_t[tu + 1U]);
                    if (!pure_v_priv_sweep) {
                        pack_pair_offsets(
                            B,
                            static_cast<U32>(tc0),
                            rb.offsets + tu * bu,
                            rb.offsets + (tu + 1U) * bu,
                            rb.pack_offsets
                        );
                        pack_pair_cands(
                            static_cast<U32>(tc0),
                            static_cast<U32>(tc1),
                            rb.desc_compact + tu * ccu * 16U,
                            rb.desc_compact + (tu + 1U) * ccu * 16U,
                            rb.pack_desc,
                            beh_base + tu * ccu,
                            beh_base + (tu + 1U) * ccu,
                            rb.pack_old_logp,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr
                        );
                        if (qcfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat,
                                   rb.cand_feat_c + tu * ccu * kCfCols,
                                   static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack qcf0");
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                                   rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                                   static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack qcf1");
                        }
                    }
                    V72ForwardInput fin_q{};
                    fin_q.batch = b_eff;
                    fin_q.total_cands = pure_v_priv_sweep ? 0 : tc_eff;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire()) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 = pure_v_priv_sweep
                            ? nullptr
                            : reinterpret_cast<const Bf16*>(rb.pack_cand_feat);
                    }
                    fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : rb.pack_desc;
                    fin_q.offsets = pure_v_priv_sweep ? nullptr : rb.pack_offsets;
                    fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rb.lc + tu * bu);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rb.events_u32 + tu * bu * ev_s)
                        : nullptr;
                    fin_q.event_lens =
                        (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_q.skip_value_head = false;
                    fin_q.emit_regret_head = regret_active;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
                    launch_v72_extract_act_rank4_probs(
                        b_eff,
                        fout_q.rank4_logits,
                        rb.v_rk4_act + tu * bu * 4U,
                        stream
                    );
                    if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                        launch_v72_extract_q_rank4_probs_bf16(
                            {fout_q.q_rank4_logits,
                             rb.priv_q_rk4_bf16 + tu * ccu * 4U,
                             rb.priv_q_rk4_bf16 + (tu + 1U) * ccu * 4U,
                             tc0,
                             tc1},
                            stream
                        );
                    }
                    if (eff_vh_priv_beta > 0.0F) {
                        launch_v72_extract_priv_vh_probs_bf16(
                            {fout_q.rank4_logits,
                             fout_q.hlgauss_logits,
                             rb.priv_v_rk4_bf16 + tu * bu * 16U,
                             rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins),
                             b_eff,
                             acfg.hl_gauss_bins},
                            stream
                        );
                    }
                    if (!pure_v_priv_sweep) {
                        unpack_pair_f32(
                            static_cast<U32>(tc0),
                            static_cast<U32>(tc1),
                            fout_q.action_logits,
                            rb.q_priv + tu * ccu,
                            rb.q_priv + (tu + 1U) * ccu
                        );
                        if (regret_active && fout_q.regret_logits != nullptr) {
                            unpack_pair_f32(
                                static_cast<U32>(tc0),
                                static_cast<U32>(tc1),
                                fout_q.regret_logits,
                                rb.regret_priv + tu * ccu,
                                rb.regret_priv + (tu + 1U) * ccu
                            );
                        }
                    }
                    if (cfg.use_q_boost) {
                        launch_v72_compute_v_exp(
                            b_eff,
                            {rb.pack_offsets,
                             rb.lc + tu * bu,
                             rb.pack_old_logp,
                             fout_q.action_logits,
                             rb.v_exp + tu * bu,
                             rb.chosen_idx + tu * bu,
                             rb.q_chosen + tu * bu,
                             qboost4_active ? fout_q.action_q4_rel : nullptr,
                             qboost4_active ? (rb.v_exp4_rel + tu * bu * 4U) : nullptr,
                             qboost4_active ? (rb.q_chosen4_rel + tu * bu * 4U) : nullptr},
                            stream
                        );
                    } else {
                        launch_v72_compute_v_state_from_rk4(
                            b_eff,
                            rb.v_rk4_act + tu * bu * 4U,
                            cfg.multi_lambda ? rb.lane_lambda : nullptr,
                            cfg.utility_mode,
                            cfg.uma_lambda,
                            rb.v_exp + tu * bu,
                            stream
                        );
                    }
                    t += 2;
                } else {
                    const int max_ev = ev_per_t[tu];
                    V72ForwardInput fin_q{};
                    fin_q.batch = B;
                    fin_q.total_cands = pure_v_priv_sweep ? 0 : tc0;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire()) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 = pure_v_priv_sweep
                            ? nullptr
                            : reinterpret_cast<const Bf16*>(
                                  rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                              );
                    }
                    fin_q.desc_i8 =
                        pure_v_priv_sweep ? nullptr : (rb.desc_compact + tu * ccu * 16U);
                    fin_q.offsets = pure_v_priv_sweep ? nullptr : (rb.offsets + tu * bu);
                    fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rb.lc + tu * bu);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rb.events_u32 + tu * bu * ev_s)
                        : nullptr;
                    fin_q.event_lens =
                        (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_q.skip_value_head = false;
                    fin_q.emit_regret_head = regret_active;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
                    launch_v72_extract_act_rank4_probs(
                        B,
                        fout_q.rank4_logits,
                        rb.v_rk4_act + tu * bu * 4U,
                        stream
                    );
                    if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                        launch_v72_extract_q_rank4_probs_bf16(
                            {fout_q.q_rank4_logits,
                             rb.priv_q_rk4_bf16 + tu * ccu * 4U,
                             nullptr,
                             tc0,
                             0},
                            stream
                        );
                    }
                    if (eff_vh_priv_beta > 0.0F) {
                        launch_v72_extract_priv_vh_probs_bf16(
                            {fout_q.rank4_logits,
                             fout_q.hlgauss_logits,
                             rb.priv_v_rk4_bf16 + tu * bu * 16U,
                             rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins),
                             B,
                             acfg.hl_gauss_bins},
                            stream
                        );
                    }
                    if (!pure_v_priv_sweep) {
                        ck(cudaMemcpyAsync(
                               rb.q_priv + tu * ccu,
                               fout_q.action_logits,
                               static_cast<Sz>(tc0) * sizeof(float),
                               cudaMemcpyDeviceToDevice,
                               stream
                           ),
                           "copy q_priv sweep");
                        if (regret_active && fout_q.regret_logits != nullptr) {
                            ck(cudaMemcpyAsync(
                                   rb.regret_priv + tu * ccu,
                                   fout_q.regret_logits,
                                   static_cast<Sz>(tc0) * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "copy regret_priv sweep");
                        }
                    }
                    if (cfg.use_q_boost) {
                        launch_v72_compute_v_exp(
                            B,
                            {rb.offsets + tu * bu,
                             rb.lc + tu * bu,
                             beh_base + tu * ccu,
                             rb.q_priv + tu * ccu,
                             rb.v_exp + tu * bu,
                             rb.chosen_idx + tu * bu,
                             rb.q_chosen + tu * bu,
                             qboost4_active ? fout_q.action_q4_rel : nullptr,
                             qboost4_active ? (rb.v_exp4_rel + tu * bu * 4U) : nullptr,
                             qboost4_active ? (rb.q_chosen4_rel + tu * bu * 4U) : nullptr},
                            stream
                        );
                    } else {
                        launch_v72_compute_v_state_from_rk4(
                            B,
                            rb.v_rk4_act + tu * bu * 4U,
                            cfg.multi_lambda ? rb.lane_lambda : nullptr,
                            cfg.utility_mode,
                            cfg.uma_lambda,
                            rb.v_exp + tu * bu,
                            stream
                        );
                    }
                    ++t;
                }
            }

            // Post-Sweep-1 G1-TV 3-kernel batched uint4 capture & split-ring commit
            if (tv_ring.enabled()) {
                detail::V72TvRolloutInput tv_in{};
                tv_in.tok_priv_tb = rb.tok_priv;
                tv_in.tok_ext_tb = is_v73 ? rb.tok_ext : nullptr;
                tv_in.events_tb = qcfg.enable_event_gru ? rb.events_u32 : nullptr;
                tv_in.event_lens_tb = qcfg.enable_event_gru ? rb.event_lens : nullptr;
                tv_in.desc_compact_tc = rb.desc_compact;
                tv_in.cand_feat_tc = is_v73 ? rb.cand_feat_c : nullptr;
                tv_in.offsets_tb = rb.offsets;
                tv_in.lc_tb = rb.lc;
                tv_in.chosen_idx_tb = rb.chosen_idx;
                tv_in.cat_win_tb = rb.cat_win;
                tv_in.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
                tv_in.term_done_tb = rb.term_done;
                tv_in.term_rank4_abs_tb = rb.term_rank4_abs;
                tv_in.lane_lambda_b = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                tv_in.horizon = T;
                tv_in.cap_cands = static_cast<U32>(ccu);
                tv_in.c_tv = cfg.tv_c_scale;
                tv_in.p_calib = cfg.tv_p_calib;
                tv_in.uma_lambda = cfg.uma_lambda;
                tv_in.utility_mode = cfg.utility_mode;
                tv_in.rng_seed = cfg.seed;
                tv_in.rng_step_base = rng_tick + 1ULL;
                tv_in.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
                tv_in.uniform_train = cfg.tv_uniform_train;
                tv_in.has_multi_lambda = cfg.multi_lambda;
                tv_in.reset_gen_verified = true;
                rng_tick += static_cast<U64>(T);
                tv_ring.capture_and_commit_rollout_batched(tv_in, stream);
                if (use_gh200 && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
                    ck(cudaMemcpyAsync(
                           gh_sync.h_tv_pin,
                           tv_ring.d_write_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 tv d2h cur");
                    ck(cudaMemcpyAsync(
                           gh_sync.h_tv_pin + 1,
                           tv_ring.d_gen_verified,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 tv d2h gen");
                    ck(cudaMemcpyAsync(
                           gh_sync.h_tv_pin + 2,
                           tv_ring.d_calib_cursor,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 tv d2h cal");
                    ck(cudaMemcpyAsync(
                           gh_sync.h_tv_pin + 3,
                           tv_ring.d_pend_overflow,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 tv d2h ovf");
                    ck(cudaEventRecord(gh_sync.tv_ready_ev, stream), "gh200 tv rec");
                }
            }
            if (regret_active && rb.dr_blend_buf != nullptr) {
                launch_v72_blend_f32(
                    {rb.q_priv,
                     rb.regret_priv,
                     rb.dr_blend_buf,
                     static_cast<int>(static_cast<Sz>(T) * ccu),
                     eff_regret_dr_blend},
                    stream
                );
            }

            // Batched post-Sweep-1 Counterfactual CRN Rollout across ALL num_forks (uniform +
            // strategic) sampled from across the entire T-step rollout!
            if (fork_ran_this_gen) {
                const auto t_fk0 = std::chrono::steady_clock::now();
                const int f2 = 2 * num_forks;
                ++rng_tick;
                launch_v72_fork_sample_alt(
                    {rb.actor_seat,
                     rb.valid_step,
                     nullptr,
                     rb.desc_compact,
                     rb.offsets,
                     rb.lc,
                     rb.chosen_idx,
                     beh_base,
                     rb.q_priv,
                     rb.fork_src_lane,
                     rb.fork_src_t,
                     rb.fork_valid,
                     rb.fork_alt_idx,
                     rb.fork_alt_qprob,
                     rb.fork_root_seat,
                     rb.fork_c_a,
                     rb.fork_c_b,
                     rb.fork_actions_2f,
                     rb.fork_done_2f,
                     rb.fork_acc_r_2f,
                     rb.fork_steps_2f,
                     0,
                     num_forks,
                     B,
                     static_cast<U32>(rb.cap_cands),
                     cfg.seed,
                     rng_tick,
                     make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 0)},
                    stream
                );
                float gpow = 1.0F;
                const bool gh200_nosync_fork = (use_gh200 && f2 * 64 <= ws_actor.max_cands);
                for (int fh = 0; fh < cfg.fork_horizon; ++fh) {
                    fork_batch->extract_lane_rollout_meta_async(rb.fork_meta_pre, f2, stream);
                    if (fh > 0) {
                        mahcu::PacketV72DenseViews fpv{};
                        fpv.tok_v71_bf16 = rb.tok71_tmp;
                        fpv.desc_i8 = rb.desc_dense_tmp;
                        fpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
                        fpv.events_u32 = acfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
                        fpv.event_lens = acfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
                        if (acfg.is_v73_wire()) {
                            fpv.tok_ext_bf16 = rb.boot_tok_ext;
                            fpv.cand_feat_bf16 =
                                gh200_nosync_fork ? rb.fork_cand_feat_c : rb.cand_feat_d;
                        }
                        fpv.max_events = ev_stride;
                        fpv.enable_s3_equiv = acfg.enable_s3_equiv;
                        if (gh200_nosync_fork) {
                            fpv.compact_desc_i8 = rb.fork_desc_c;
                            fpv.compact_offsets = rb.fork_offs;
                            fpv.compact_lc = rb.fork_lc;
                            fpv.d_tc2_out = rb.d_tc_tmp;
                            fpv.compact_cap_cands = static_cast<U32>(f2) * 64U;
                        }
                        fork_batch->encode_packet_v72_dense_async(fpv, stream);
                        if (cfg.multi_lambda) {
                            v72_rl_stamp_lambda_kernel<<<
                                static_cast<unsigned int>((f2 + 255) / 256),
                                256U,
                                0U,
                                stream>>>(
                                {rb.boot_pub_tmp,
                                 nullptr,
                                 rb.lane_lid,
                                 rb.lane_lambda,
                                 f2,
                                 rb.fork_src_lane,
                                 num_forks,
                                 B}
                            );
                            ck(cudaGetLastError(), "rl fork stamp lambda pub");
                        }
                        int ftc = f2 * 64;
                        int fev = acfg.enable_event_gru ? ev_stride : 0;
                        if (!gh200_nosync_fork) {
                            ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream),
                               "fork ztc");
                            v72_rl_compact_desc_kernel<<<
                                static_cast<unsigned int>((f2 + 3) / 4),
                                128U,
                                0U,
                                stream>>>(
                                {rb.desc_dense_tmp,
                                 acfg.enable_event_gru ? rb.boot_evl_tmp : nullptr,
                                 rb.fork_desc_c,
                                 rb.fork_offs,
                                 rb.fork_lc,
                                 rb.d_tc_tmp,
                                 f2,
                                 static_cast<U32>(f2) * 64U,
                                 acfg.is_v73_wire() ? rb.cand_feat_d : nullptr,
                                 acfg.is_v73_wire() ? rb.fork_cand_feat_c : nullptr}
                            );
                            ck(cudaGetLastError(), "rl fork compact");
                            ck(cudaMemcpyAsync(
                                   rb.h_tc_pinned,
                                   rb.d_tc_tmp,
                                   2U * sizeof(U32),
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "fork tc d2h");
                            ck(cudaStreamSynchronize(stream), "fork tc sync");
                            ftc = static_cast<int>(
                                std::min<U32>(rb.h_tc_pinned[0], static_cast<U32>(f2) * 64U)
                            );
                            fev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
                            if (ftc <= 0) {
                                break;
                            }
                        }
                        V72ForwardInput fin_f{};
                        fin_f.batch = f2;
                        fin_f.total_cands = ftc;
                        fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_pub_tmp);
                        if (acfg.is_v73_wire()) {
                            fin_f.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                            fin_f.cand_feat_bf16 =
                                reinterpret_cast<const Bf16*>(rb.fork_cand_feat_c);
                        }
                        fin_f.desc_i8 = rb.fork_desc_c;
                        fin_f.offsets = rb.fork_offs;
                        fin_f.legal_count = rb.fork_lc;
                        fin_f.events_u32 =
                            (acfg.enable_event_gru && fev > 0) ? rb.boot_ev_tmp : nullptr;
                        fin_f.event_lens =
                            (acfg.enable_event_gru && fev > 0) ? rb.boot_evl_tmp : nullptr;
                        fin_f.event_seq_len = acfg.enable_event_gru ? fev : 0;
                        fin_f.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_f.skip_value_head = true;
                        fin_f.skip_belief_heads = true;
                        fin_f.skip_q_pub_head = true;
                        V72ForwardOutput fout_f{};
                        v72_model_forward(actor_ema, ws_actor, fin_f, fout_f, false, stream);
                        launch_v72_logsoftmax_sample(
                            {f2, 0.0F, 0ULL},  // greedy CRN continuation (0 action-sampling noise!)
                            {fout_f.action_logits,
                             rb.fork_desc_c,
                             rb.fork_offs,
                             rb.fork_lc,
                             nullptr,
                             nullptr,
                             rb.fork_actions_2f,
                             nullptr},
                            stream
                        );
                    }
                    fork_batch->step_cohort_async(rb.fork_actions_2f, stream, true);
                    fork_batch->extract_lane_rollout_meta_async(rb.fork_meta_post, f2, stream);
                    launch_v72_fork_step_accum(
                        {rb.fork_meta_pre,
                         rb.fork_meta_post,
                         rb.fork_root_seat,
                         rb.fork_done_2f,
                         rb.fork_acc_r_2f,
                         rb.fork_steps_2f,
                         rb.fork_term_rk4_2f,
                         num_forks,
                         gpow,
                         cfg.uma_lambda,
                         cfg.utility_mode,
                         cfg.score_shaping_weight,
                         cfg.multi_lambda ? rb.lane_lambda : nullptr,
                         rb.fork_src_lane},
                        stream
                    );
                    gpow *= eff_gamma;
                }
                {
                    mahcu::PacketV72DenseViews fpv{};
                    fpv.tok_v71_bf16 = rb.tok71_tmp;
                    fpv.desc_i8 = rb.desc_dense_tmp;
                    fpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
                    fpv.tok_v72_priv_bf16 = rb.boot_priv_tmp;
                    fpv.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
                    fpv.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
                    if (qcfg.is_v73_wire()) {
                        fpv.tok_ext_bf16 = rb.boot_tok_ext;
                    }
                    fpv.max_events = ev_stride;
                    fpv.enable_s3_equiv = qcfg.enable_s3_equiv;
                    fork_batch->encode_packet_v72_dense_async(fpv, stream);
                    if (cfg.multi_lambda) {
                        v72_rl_stamp_lambda_kernel<<<
                            static_cast<unsigned int>((f2 + 255) / 256),
                            256U,
                            0U,
                            stream>>>(
                            {rb.boot_pub_tmp,
                             rb.boot_priv_tmp,
                             rb.lane_lid,
                             rb.lane_lambda,
                             f2,
                             rb.fork_src_lane,
                             num_forks,
                             B}
                        );
                        ck(cudaGetLastError(), "rl fork stamp lambda boot");
                    }
                    V72ForwardInput fin_fb{};
                    fin_fb.batch = f2;
                    fin_fb.total_cands = 0;
                    fin_fb.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_priv_tmp);
                    if (qcfg.is_v73_wire()) {
                        fin_fb.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                    }
                    fin_fb.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
                    fin_fb.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
                    fin_fb.event_seq_len = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_fb.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                    fin_fb.skip_belief_heads = true;
                    fin_fb.q_payoff = payoff_vec;
                    V72ForwardOutput fout_fb{};
                    v72_model_forward(privq_ema, ws_privq, fin_fb, fout_fb, false, stream);
                    launch_v72_extract_cur_player(rb.fork_meta_post, rb.fork_cur_p, f2, stream);
                    launch_v72_extract_boot_rank4_probs(
                        f2,
                        fout_fb.rank4_logits,
                        rb.fork_cur_p,
                        rb.fork_boot_rk4,
                        stream
                    );
                    launch_v72_fork_finalize_returns(
                        {rb.fork_root_seat,
                         rb.fork_done_2f,
                         rb.fork_acc_r_2f,
                         rb.fork_steps_2f,
                         rb.fork_term_rk4_2f,
                         rb.fork_boot_rk4,
                         rb.fork_g_a,
                         rb.fork_g_b,
                         rb.fork_rk4_a,
                         rb.fork_rk4_b,
                         num_forks,
                         eff_gamma,
                         cfg.uma_lambda,
                         cfg.utility_mode,
                         cfg.multi_lambda ? rb.lane_lambda : nullptr,
                         rb.fork_src_lane},
                        stream
                    );
                    const bool has_reg_fk = (regret_active && rb.fork_d_a != nullptr);
                    if (has_reg_fk) {
                        launch_v72_fork_extract_regret(
                            {rb.offsets,
                             rb.lc,
                             rb.chosen_idx,
                             rb.regret_priv,
                             rb.fork_src_lane,
                             rb.fork_src_t,
                             rb.fork_valid,
                             rb.fork_alt_idx,
                             rb.fork_d_a,
                             rb.fork_d_b,
                             num_forks,
                             B,
                             static_cast<U32>(rb.cap_cands)},
                            stream
                        );
                    }
                    if (use_gh200) {
                        const Sz nfu = static_cast<Sz>(num_forks);
                        std::uint8_t* p_fv = gh_sync.h_fork_u8_pin;
                        std::uint8_t* p_fu = gh_sync.h_fork_u8_pin + nfu;
                        float* p_ga = gh_sync.h_fork_f32_pin;
                        float* p_gb = gh_sync.h_fork_f32_pin + nfu;
                        float* p_ca = gh_sync.h_fork_f32_pin + 2U * nfu;
                        float* p_cb = gh_sync.h_fork_f32_pin + 3U * nfu;
                        float* p_da = gh_sync.h_fork_f32_pin + 4U * nfu;
                        float* p_db = gh_sync.h_fork_f32_pin + 5U * nfu;
                        ck(cudaMemcpyAsync(
                               p_fv,
                               rb.fork_valid,
                               nfu,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h v");
                        ck(cudaMemcpyAsync(
                               p_fu,
                               rb.fork_is_unif,
                               nfu,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h u");
                        ck(cudaMemcpyAsync(
                               p_ga,
                               rb.fork_g_a,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h ga");
                        ck(cudaMemcpyAsync(
                               p_gb,
                               rb.fork_g_b,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h gb");
                        ck(cudaMemcpyAsync(
                               p_ca,
                               rb.fork_c_a,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h ca");
                        ck(cudaMemcpyAsync(
                               p_cb,
                               rb.fork_c_b,
                               nfu * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h cb");
                        if (has_reg_fk) {
                            ck(cudaMemcpyAsync(
                                   p_da,
                                   rb.fork_d_a,
                                   nfu * 4U,
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "fork d2h da");
                            ck(cudaMemcpyAsync(
                                   p_db,
                                   rb.fork_d_b,
                                   nfu * 4U,
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "fork d2h db");
                        }
                        ck(cudaEventRecord(gh_sync.fork_d2h_ev, stream), "gh200 fork ev");
                        gh200_fork_pending = true;
                        gh200_fork_has_regret = has_reg_fk;
                    } else {
                        std::vector<std::uint8_t> h_fv(static_cast<Sz>(num_forks), 0U);
                        std::vector<std::uint8_t> h_fu(static_cast<Sz>(num_forks), 0U);
                        std::vector<float> h_ga(static_cast<Sz>(num_forks), 0.0F);
                        std::vector<float> h_gb(static_cast<Sz>(num_forks), 0.0F);
                        std::vector<float> h_ca(static_cast<Sz>(num_forks), 0.0F);
                        std::vector<float> h_cb(static_cast<Sz>(num_forks), 0.0F);
                        std::vector<float> h_da;
                        std::vector<float> h_db;
                        if (has_reg_fk) {
                            h_da.assign(static_cast<Sz>(num_forks), 0.0F);
                            h_db.assign(static_cast<Sz>(num_forks), 0.0F);
                        }
                        ck(cudaMemcpyAsync(
                               h_fv.data(),
                               rb.fork_valid,
                               static_cast<Sz>(num_forks),
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h v");
                        ck(cudaMemcpyAsync(
                               h_fu.data(),
                               rb.fork_is_unif,
                               static_cast<Sz>(num_forks),
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h u");
                        ck(cudaMemcpyAsync(
                               h_ga.data(),
                               rb.fork_g_a,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h ga");
                        ck(cudaMemcpyAsync(
                               h_gb.data(),
                               rb.fork_g_b,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h gb");
                        ck(cudaMemcpyAsync(
                               h_ca.data(),
                               rb.fork_c_a,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h ca");
                        ck(cudaMemcpyAsync(
                               h_cb.data(),
                               rb.fork_c_b,
                               static_cast<Sz>(num_forks) * 4U,
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "fork d2h cb");
                        if (has_reg_fk) {
                            ck(cudaMemcpyAsync(
                                   h_da.data(),
                                   rb.fork_d_a,
                                   static_cast<Sz>(num_forks) * 4U,
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "fork d2h da");
                            ck(cudaMemcpyAsync(
                                   h_db.data(),
                                   rb.fork_d_b,
                                   static_cast<Sz>(num_forks) * 4U,
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "fork d2h db");
                        }
                        ck(cudaStreamSynchronize(stream), "fork d2h sync");
                        finalize_fork_diag(
                            h_fv.data(),
                            h_fu.data(),
                            h_ga.data(),
                            h_gb.data(),
                            h_ca.data(),
                            h_cb.data(),
                            h_da.empty() ? nullptr : h_da.data(),
                            h_db.empty() ? nullptr : h_db.data()
                        );
                    }
                }
                fork_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_fk0
                )
                               .count();
            }

            // Sweep 2 & 3: Frozen actor_ema (and optional actor_bc) contiguously across all T steps
            auto run_actor_ref_sweep = [&](const V72ModelParams& ref_model,
                                           float* dst_logp_buf,
                                           float* pack_tmp_buf) {
                for (int t = 0; t < T;) {
                    const Sz tu = static_cast<Sz>(t);
                    const int tc0 = tc_per_t[tu];
                    if (tc0 <= 0) {
                        ++t;
                        continue;
                    }
                    const bool can_pair = pack2_enabled && (t + 1 < T) && (tc_per_t[tu + 1U] > 0) &&
                        (tc0 + tc_per_t[tu + 1U] <= 2 * cap_cands);
                    if (can_pair) {
                        const int tc1 = tc_per_t[tu + 1U];
                        const int tc_eff = tc0 + tc1;
                        const int b_eff = 2 * B;
                        const int max_ev = std::max(ev_per_t[tu], ev_per_t[tu + 1U]);
                        pack_pair_offsets(
                            B,
                            static_cast<U32>(tc0),
                            rb.offsets + tu * bu,
                            rb.offsets + (tu + 1U) * bu,
                            rb.pack_offsets
                        );
                        pack_pair_cands(
                            static_cast<U32>(tc0),
                            static_cast<U32>(tc1),
                            rb.desc_compact + tu * ccu * 16U,
                            rb.desc_compact + (tu + 1U) * ccu * 16U,
                            rb.pack_desc,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr
                        );
                        if (acfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat,
                                   rb.cand_feat_c + tu * ccu * kCfCols,
                                   static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack rcf0");
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                                   rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                                   static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack rcf1");
                        }
                        V72ForwardInput fin_anc{};
                        fin_anc.batch = b_eff;
                        fin_anc.total_cands = tc_eff;
                        fin_anc.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
                        );
                        if (acfg.is_v73_wire()) {
                            fin_anc.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_anc.cand_feat_bf16 =
                                reinterpret_cast<const Bf16*>(rb.pack_cand_feat);
                        }
                        fin_anc.desc_i8 = rb.pack_desc;
                        fin_anc.offsets = rb.pack_offsets;
                        fin_anc.legal_count = rb.lc + tu * bu;
                        fin_anc.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                            ? (rb.events_u32 + tu * bu * ev_s)
                            : nullptr;
                        fin_anc.event_lens = (acfg.enable_event_gru && max_ev > 0)
                            ? (rb.event_lens + tu * bu)
                            : nullptr;
                        fin_anc.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                        fin_anc.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_anc.skip_value_head = true;
                        fin_anc.skip_belief_heads = true;
                        fin_anc.skip_q_pub_head = true;
                        V72ForwardOutput fout_a{};
                        v72_model_forward(ref_model, ws_actor, fin_anc, fout_a, false, stream);
                        launch_v72_logsoftmax_sample(
                            {b_eff, 0.0F, 0ULL},
                            {fout_a.action_logits,
                             nullptr,
                             rb.pack_offsets,
                             rb.lc + tu * bu,
                             pack_tmp_buf,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            stream
                        );
                        unpack_pair_f32(
                            static_cast<U32>(tc0),
                            static_cast<U32>(tc1),
                            pack_tmp_buf,
                            dst_logp_buf + tu * ccu,
                            dst_logp_buf + (tu + 1U) * ccu
                        );
                        t += 2;
                    } else {
                        const int max_ev = ev_per_t[tu];
                        V72ForwardInput fin_anc{};
                        fin_anc.batch = B;
                        fin_anc.total_cands = tc0;
                        fin_anc.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
                        );
                        if (acfg.is_v73_wire()) {
                            fin_anc.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_anc.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                                rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                            );
                        }
                        fin_anc.desc_i8 = rb.desc_compact + tu * ccu * 16U;
                        fin_anc.offsets = rb.offsets + tu * bu;
                        fin_anc.legal_count = rb.lc + tu * bu;
                        fin_anc.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                            ? (rb.events_u32 + tu * bu * ev_s)
                            : nullptr;
                        fin_anc.event_lens = (acfg.enable_event_gru && max_ev > 0)
                            ? (rb.event_lens + tu * bu)
                            : nullptr;
                        fin_anc.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                        fin_anc.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                        fin_anc.skip_value_head = true;
                        fin_anc.skip_belief_heads = true;
                        fin_anc.skip_q_pub_head = true;
                        V72ForwardOutput fout_a{};
                        v72_model_forward(ref_model, ws_actor, fin_anc, fout_a, false, stream);
                        launch_v72_logsoftmax_sample(
                            {B, 0.0F, 0ULL},
                            {fout_a.action_logits,
                             nullptr,
                             rb.offsets + tu * bu,
                             rb.lc + tu * bu,
                             dst_logp_buf + tu * ccu,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            stream
                        );
                        ++t;
                    }
                }
            };
            if (!critic_only) {
                run_actor_ref_sweep(actor_ema, rb.ema_logp, rb.pack_ema_logp);
                if (want_bc_fwd) {
                    run_actor_ref_sweep(actor_bc, rb.bc_logp, rb.pack_bc_logp);
                }
            }
        }

        // Post-horizon PrivQCritic EMA forward -> exact 4-seat truncation bootstrap!
        // When unify_trunc_head is enabled (VR-1C), also evaluates Q_scorer V_exp at t=T to
        // eliminate the V_state-vs-Q_scorer truncation step artifact on ~90.6% of lanes.
        batch.extract_lane_rollout_meta_async(rb.meta_post, B, stream);
        const bool eff_unify_trunc = cfg.unify_trunc_head && cfg.use_q_boost;
        bool used_unif_boot = false;
        {
            const bool boot_any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
            mahcu::PacketV72DenseViews bpv{};
            bpv.tok_v71_bf16 = rb.tok71_tmp;
            bpv.desc_i8 = rb.desc_dense_tmp;
            bpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
            bpv.tok_v72_priv_bf16 = rb.boot_priv_tmp;
            bpv.events_u32 = boot_any_eg ? rb.boot_ev_tmp : nullptr;
            bpv.event_lens = boot_any_eg ? rb.boot_evl_tmp : nullptr;
            const bool gh200_boot_early = (use_gh200 && eff_unify_trunc);
            if (is_v73) {
                bpv.tok_ext_bf16 = rb.boot_tok_ext;
                bpv.cand_feat_bf16 = eff_unify_trunc
                    ? (gh200_boot_early ? rb.boot_cand_feat_c : rb.cand_feat_d)
                    : nullptr;
            }
            bpv.max_events = ev_stride;
            bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
            if (gh200_boot_early) {
                bpv.compact_desc_i8 = rb.boot_desc_c;
                bpv.compact_offsets = rb.boot_offs;
                bpv.compact_lc = rb.boot_lc;
                bpv.d_tc2_out = rb.d_tc_tmp;
                bpv.h_tc2_pinned = rb.h_tc_pinned;
                bpv.tc2_ready_event = gh_sync.tc_ev;
                bpv.compact_cap_cands = rb.cap_cands;
            }
            batch.encode_packet_v72_dense_async(bpv, stream);
            if (cfg.multi_lambda) {
                v72_rl_stamp_lambda_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    stream>>>({rb.boot_pub_tmp, rb.boot_priv_tmp, rb.lane_lid, rb.lane_lambda, B});
                ck(cudaGetLastError(), "rl boot stamp lambda");
            }
            int boot_tc = 0;
            int boot_ev = boot_any_eg ? ev_stride : 0;
            if (eff_unify_trunc) {
                if (gh200_boot_early) {
                    ck(cudaEventSynchronize(gh_sync.tc_ev), "gh200 rl boot sync");
                } else {
                    ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "rl boot ztc");
                    v72_rl_compact_desc_kernel<<<
                        static_cast<unsigned int>((B + 3) / 4),
                        128U,
                        0U,
                        stream>>>(
                        {rb.desc_dense_tmp,
                         boot_any_eg ? rb.boot_evl_tmp : nullptr,
                         rb.boot_desc_c,
                         rb.boot_offs,
                         rb.boot_lc,
                         rb.d_tc_tmp,
                         B,
                         rb.cap_cands,
                         is_v73 ? rb.cand_feat_d : nullptr,
                         is_v73 ? rb.boot_cand_feat_c : nullptr}
                    );
                    ck(cudaGetLastError(), "rl boot compact");
                    ck(cudaMemcpyAsync(
                           rb.h_tc_pinned,
                           rb.d_tc_tmp,
                           2U * sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "rl boot d2h");
                    ck(cudaStreamSynchronize(stream), "rl boot sync");
                }
                boot_tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
                boot_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
            }
            if (eff_unify_trunc && boot_tc > 0) {
                const float inv_tau_b =
                    (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
                V72ForwardInput fin_ba{};
                fin_ba.batch = B;
                fin_ba.total_cands = boot_tc;
                fin_ba.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_pub_tmp);
                if (acfg.is_v73_wire()) {
                    fin_ba.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                    fin_ba.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c);
                }
                fin_ba.desc_i8 = rb.boot_desc_c;
                fin_ba.offsets = rb.boot_offs;
                fin_ba.legal_count = rb.boot_lc;
                fin_ba.events_u32 =
                    (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_ev_tmp : nullptr;
                fin_ba.event_lens =
                    (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_evl_tmp : nullptr;
                fin_ba.event_seq_len = acfg.enable_event_gru ? boot_ev : 0;
                fin_ba.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_ba.skip_value_head = true;
                fin_ba.skip_belief_heads = true;
                fin_ba.skip_q_pub_head = true;
                if (has_league && rb.use_league_slice) {
                    RlLeagueSlicePackArgs lpa{};
                    lpa.desc_compact_in = rb.boot_desc_c;
                    lpa.cand_feat_in = acfg.is_v73_wire() ? rb.boot_cand_feat_c : nullptr;
                    lpa.offsets_in = rb.boot_offs;
                    lpa.lc_in = rb.boot_lc;
                    lpa.opp_desc_out = rb.opp_desc_c;
                    lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rb.opp_cand_feat_c : nullptr;
                    lpa.opp_offsets_out = rb.opp_offsets;
                    lpa.d_tc_opp_out = rb.d_tc_opp;
                    lpa.slice_start = rb.league_slice_start;
                    lpa.slice_len = rb.league_slice_len;
                    lpa.opp_cap_cands = rb.opp_cap_cands;
                    launch_v72_league_slice_pack_cands(lpa, stream);
                    ck(cudaMemcpyAsync(
                           rb.h_tc_opp_pin,
                           rb.d_tc_opp,
                           sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "rl boot d2h tc_opp");
                    ck(cudaEventRecord(rb.league_tc_ev, stream), "rl boot rec league_tc_ev");
                }
                V72ForwardOutput fout_ba{};
                v72_model_forward(actor, ws_actor, fin_ba, fout_ba, false, stream);
                launch_v72_logsoftmax_sample(
                    {B, inv_tau_b, 0ULL},
                    {fout_ba.action_logits,
                     nullptr,
                     rb.boot_offs,
                     rb.boot_lc,
                     rb.boot_beh_logp,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr},
                    stream
                );
                if (has_league) {
                    const int n_lm = static_cast<int>(league_models.size());
                    if (rb.use_league_slice) {
                        ck(cudaEventSynchronize(rb.league_tc_ev), "rl boot sync league_tc_ev");
                        const int tc_opp =
                            static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                        if (tc_opp > 0) {
                            const V72ForwardInput fin_bo = make_league_slice_fwd_input(
                                fin_ba,
                                rb.league_slice_start,
                                rb.league_slice_len,
                                tc_opp,
                                ev_s,
                                rb.opp_desc_c,
                                rb.opp_cand_feat_c,
                                rb.opp_offsets,
                                acfg.is_v73_wire()
                            );
                            for (int m = 0; m < n_lm; ++m) {
                                V72ForwardOutput fout_lg{};
                                v72_model_forward(
                                    *league_models[static_cast<Sz>(m)],
                                    *ws_league,
                                    fin_bo,
                                    fout_lg,
                                    false,
                                    stream
                                );
                                launch_v72_logsoftmax_sample(
                                    {rb.league_slice_len, inv_tau_b, 0ULL},
                                    {fout_lg.action_logits,
                                     nullptr,
                                     rb.opp_offsets,
                                     rb.boot_lc + static_cast<Sz>(rb.league_slice_start),
                                     rb.opp_logp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr},
                                    stream
                                );
                                launch_v72_rl_league_merge_slice(
                                    {rb.meta_post,
                                     rb.opp_seat_model,
                                     rb.boot_offs,
                                     rb.boot_lc,
                                     rb.boot_beh_logp,
                                     rb.opp_logp_tmp,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     rb.boot_beh_logp,
                                     nullptr,
                                     B,
                                     m,
                                     m},
                                    rb.opp_offsets,
                                    rb.league_slice_start,
                                    stream
                                );
                            }
                        }
                    } else {
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *league_models[static_cast<Sz>(m)],
                                *ws_league,
                                fin_ba,
                                fout_lg,
                                false,
                                stream
                            );
                            launch_v72_logsoftmax_sample(
                                {B, inv_tau_b, 0ULL},
                                {fout_lg.action_logits,
                                 nullptr,
                                 rb.boot_offs,
                                 rb.boot_lc,
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                stream
                            );
                            launch_v72_rl_league_merge_slice(
                                {rb.meta_post,
                                 rb.opp_seat_model,
                                 rb.boot_offs,
                                 rb.boot_lc,
                                 rb.boot_beh_logp,
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 rb.boot_beh_logp,
                                 nullptr,
                                 B,
                                 m,
                                 m},
                                nullptr,
                                0,
                                stream
                            );
                        }
                    }
                }
            }
            V72ForwardInput fin_b{};
            fin_b.batch = B;
            fin_b.total_cands = (eff_unify_trunc && boot_tc > 0) ? boot_tc : 0;
            fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_priv_tmp);
            if (qcfg.is_v73_wire()) {
                fin_b.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                fin_b.cand_feat_bf16 = (eff_unify_trunc && boot_tc > 0)
                    ? reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c)
                    : nullptr;
            }
            fin_b.desc_i8 = (eff_unify_trunc && boot_tc > 0) ? rb.boot_desc_c : nullptr;
            fin_b.offsets = (eff_unify_trunc && boot_tc > 0) ? rb.boot_offs : nullptr;
            fin_b.legal_count = (eff_unify_trunc && boot_tc > 0) ? rb.boot_lc : nullptr;
            fin_b.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
            fin_b.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
            fin_b.event_seq_len =
                qcfg.enable_event_gru ? (eff_unify_trunc ? boot_ev : ev_stride) : 0;
            fin_b.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_b.skip_belief_heads = true;
            fin_b.q_payoff = payoff_vec;
            if constexpr (requires { fin_b.q_lane_lambda_opt; }) {
                fin_b.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                fin_b.q_utility_mode = cfg.utility_mode;
            }
            V72ForwardOutput fout_b{};
            v72_model_forward(privq_ema, ws_privq, fin_b, fout_b, false, stream);
            launch_v72_extract_cur_player(rb.meta_post, rb.boot_cur_player, B, stream);
            launch_v72_extract_boot_rank4_probs(
                B,
                fout_b.rank4_logits,
                rb.boot_cur_player,
                rb.boot_rank4_abs,
                stream
            );
            if (eff_unify_trunc && boot_tc > 0 && fout_b.action_logits != nullptr) {
                launch_v72_compute_boot_v_exp4(
                    {rb.boot_offs,
                     rb.boot_lc,
                     rb.boot_cur_player,
                     rb.boot_beh_logp,
                     fout_b.action_logits,
                     nullptr,  // Keep non-acting seats on trained V_state (avoids cold-start w_q_rank4_opp==0 corruption)
                     rb.boot_rank4_abs,
                     cfg.multi_lambda ? rb.lane_lambda : nullptr,
                     rb.boot_v_exp_abs,
                     B,
                     cfg.uma_lambda,
                     cfg.utility_mode},
                    stream
                );
                used_unif_boot = true;
            }
        }
        if (cfg.imag_deal_m > 0) {
            ++rng_tick;
            gen_imag_deal_n = run_imag_deal_cv_pass(
                {imag_batch.get(),
                 &rb,
                 &privq_ema,
                 &ws_privq,
                 &ecfg,
                 payoff_vec,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.multi_lambda,
                 B,
                 cfg.imag_deal_m,
                 eff_gamma,
                 cfg.seed ^ 0x1A6DEA1ULL,
                 rng_tick,
                 cfg.imag_deal_anti,
                 use_gh200 ? gh_sync.kd_cnt_ev : nullptr},
                stream
            );
            summary.last_imag_deal_n = gen_imag_deal_n;
        }
        launch_v72_gae_4seat_semimdp(
            {T,
             B,
             eff_gamma,
             cfg.gae_lambda,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.use_q_boost,
             qboost4_active,
             cur_opp_cv_scale},
            {rb.actor_seat,
             rb.valid_step,
             rb.rewards4,
             rb.ds4_pts,
             rb.term_done,
             rb.kyoku_done,
             rb.term_rank4_abs,
             rb.v_exp,
             rb.boot_rank4_abs,
             cfg.multi_lambda ? rb.lane_lambda : nullptr,
             rb.adv,
             rb.ret,
             rb.rank4_soft_tgt,
             rb.hlgauss_tgt,
             rb.hlgauss_mask,
             cfg.use_q_boost ? rb.q_chosen : nullptr,
             rb.v_rk4_act,
             used_unif_boot ? rb.boot_v_exp_abs : nullptr,
             qboost4_active ? rb.v_exp4_rel : nullptr,
             qboost4_active ? rb.q_chosen4_rel : nullptr,
             (cfg.aivat_in_rl || cfg.imag_deal_m > 0) ? rb.chance_cv4 : nullptr,
             qboost4_active ? rb.adv_raw : nullptr,
             qboost4_active ? rb.opp_cv_unit : nullptr,
             rb.lc},
            stream
        );
        if (qboost4_active && rb.cstar_opp_stats5 != nullptr) {
            ck(cudaMemsetAsync(rb.cstar_opp_stats5, 0, 5U * sizeof(double), stream), "rl zcsopp");
            const int n_tb = T * B;
            const unsigned int blks = static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
            if (blks > 0U) {
                v72_rl_cstar_opp_stats_kernel<<<blks, 256U, 0U, stream>>>(
                    {rb.adv_raw,
                     rb.opp_cv_unit,
                     rb.valid_step,
                     has_league ? rb.hero_mask : nullptr,
                     rb.cstar_opp_stats5,
                     n_tb}
                );
                ck(cudaGetLastError(), "rl cstar_opp_stats");
            }
            ck(cudaMemcpyAsync(
                   rb.h_cstar_opp5,
                   rb.cstar_opp_stats5,
                   5U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "rl d2h csopp");
            ck(cudaEventRecord(rb.cstar_opp_ev, stream), "rl rec csopp");
        }

        if (use_gh200 && gh200_fork_pending) {
            ck(cudaEventSynchronize(gh_sync.fork_d2h_ev), "gh200 fork ev sync");
            const Sz nfu = static_cast<Sz>(num_forks);
            finalize_fork_diag(
                gh_sync.h_fork_u8_pin,
                gh_sync.h_fork_u8_pin + nfu,
                gh_sync.h_fork_f32_pin,
                gh_sync.h_fork_f32_pin + nfu,
                gh_sync.h_fork_f32_pin + 2U * nfu,
                gh_sync.h_fork_f32_pin + 3U * nfu,
                gh200_fork_has_regret ? (gh_sync.h_fork_f32_pin + 4U * nfu) : nullptr,
                gh200_fork_has_regret ? (gh_sync.h_fork_f32_pin + 5U * nfu) : nullptr
            );
            gh200_fork_pending = false;
        }

        // Calibration gate from counterfactual forks: prevents uncalibrated PrivQCritic
        // from prematurely loosening kl_bc or poisoning All-Actions PG with random Q.
        const bool critic_calibrated = (num_forks > 0)
            ? (summary.fork_pairs_run >= 128ULL && has_fork_stats && has_fork_slope &&
               ema_fork_slope >= 0.25F && ema_fork_sign >= cfg.calib_min_sign)
            : true;

        if (critic_only) {
            live_alpha_q = 0.0F;
        } else if (cfg.gate_alpha_q_on_calib && num_forks > 0) {
            if (critic_calibrated) {
                live_alpha_q = std::min(target_alpha_q, live_alpha_q + 0.02F);
            } else {
                live_alpha_q = std::max(0.0F, live_alpha_q - 0.02F);
            }
        } else {
            live_alpha_q = target_alpha_q;
        }
        const float alpha_q = live_alpha_q;

        // BC->EMA KL weight transfer (holds beta_ema + beta_bc const, up to bc_transfer_max=1.0!)
        const float max_bc_transfer = std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F);
        if (!critic_only) {
            if (cfg.kl_bc_decay_gens > 0) {
                const float step_tr = max_bc_transfer / static_cast<float>(cfg.kl_bc_decay_gens);
                if (!cfg.bc_transfer_to_ema || critic_calibrated) {
                    bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + step_tr);
                }
            } else if (cfg.bc_transfer_to_ema && rl_gen > cfg.alpha_q_warmup_gens) {
                if (critic_calibrated) {
                    bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + 0.02F);
                } else {
                    bc_transfer_frac = std::max(0.0F, bc_transfer_frac - 0.02F);
                }
            }
        }
        const float eff_kl_bc = want_bc_fwd ? (cfg.kl_bc_beta * (1.0F - bc_transfer_frac)) : 0.0F;
        const float eff_kl_ema = cur_kl_ema_base + cfg.kl_bc_beta * bc_transfer_frac;
        summary.last_eff_kl_bc = eff_kl_bc;
        const double rollout_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
                .count();

        // 2. Actor PPO Update (All-Actions QPriv + DAPO + Dual-Anchor RevKL + CautiousAdamW)
        const auto t_ppo0 = std::chrono::steady_clock::now();
        const int r_accum_eff = critic_only ? 1 : r_accum;
        const bool start_accum = (r_accum_eff == 1) || (((rl_gen - 1) % r_accum_eff) == 0);
        const bool do_opt_step =
            (r_accum_eff == 1) || ((rl_gen % r_accum_eff) == 0) || (gen == cfg.gens);
        const int win_start_rl = ((rl_gen - 1) / r_accum_eff) * r_accum_eff + 1;
        const int win_end_rl = std::min(total_rl_gens, win_start_rl + r_accum_eff - 1);
        const int cur_accum_denom =
            (r_accum_eff == 1) ? 1 : std::max(1, win_end_rl - win_start_rl + 1);
        const int base_mb_t = std::max(1, std::min(T, cfg.minibatch_steps));
        const int actor_mb_t = (r_accum_eff > 1) ? T : base_mb_t;
        const int critic_mb_t = base_mb_t;
        const int num_mb_actor = (T + actor_mb_t - 1) / actor_mb_t;
        const int num_mb_critic = (T + critic_mb_t - 1) / critic_mb_t;
        const float act_div = static_cast<float>(std::max(1, cfg.ppo_epochs * num_mb_actor)) /
            static_cast<float>(cur_accum_denom);
        float gen_ep0_kl = 0.0F;
        bool gh200_ep0_pending = false;
        float gen_kl_ema = 0.0F;
        float gen_kl_bc = 0.0F;
        float gen_ent = 0.0F;
        float gen_approx_kl = 0.0F;
        float gen_win_legal_rate = 0.0F;

        const bool run_sd_gen =
            (!critic_only && cfg.search_distill_every > 0 &&
             (rl_gen % cfg.search_distill_every) == 0 && cfg.search_distill_weight > 0.0F);
        if (run_sd_gen) {
            ck(cudaMemsetAsync(rb.sd_count, 0, sizeof(U32), stream), "zero sd_count");
        }
        const float sd_frac = std::clamp(cfg.search_distill_frac, 0.005F, 0.50F);
        const float sd_z_cut = (sd_frac <= 0.02F) ? 2.05F
            : (sd_frac <= 0.05F)                  ? 1.645F
            : (sd_frac <= 0.10F)                  ? 1.28F
                                                  : 0.84F;
        const int sd_stride = std::max(1, static_cast<int>(1.0F / sd_frac + 0.5F));

        auto build_tick_perm = [&](int mb_t, int num_mb, int salt, bool allow_pack2_units) {
            std::vector<int> perm(static_cast<Sz>(T));
            if (!cfg.shuffle_mb_ticks || num_mb < 2 || T < 2) {
                std::iota(perm.begin(), perm.end(), 0);
                return perm;
            }
            U64 s_rng = mahcu::mix_u64(
                cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                (static_cast<U64>(salt) * static_cast<U64>(0x517CC1B727220A95ULL))
            );
            if (allow_pack2_units && ((T & 1) == 0) && ((mb_t & 1) == 0)) {
                const int n_u = T >> 1;
                std::vector<int> u_perm(static_cast<Sz>(n_u));
                std::iota(u_perm.begin(), u_perm.end(), 0);
                detail::V72CriticReplayRing::shuffle_ticks(u_perm, s_rng);
                for (int u = 0; u < n_u; ++u) {
                    perm[static_cast<Sz>(2 * u)] = 2 * u_perm[static_cast<Sz>(u)];
                    perm[static_cast<Sz>(2 * u + 1)] = 2 * u_perm[static_cast<Sz>(u)] + 1;
                }
            } else {
                std::iota(perm.begin(), perm.end(), 0);
                detail::V72CriticReplayRing::shuffle_ticks(perm, s_rng);
            }
            return perm;
        };
        ck(cudaMemsetAsync(rb.ppo_diag6, 0, 6U * sizeof(float), stream), "zero ppod6");
        ck(cudaMemsetAsync(rb.rl_loss2, 0, 2U * sizeof(float), stream), "zero rll2");
        ck(cudaMemsetAsync(rb.reg_metrics6, 0, 6U * sizeof(float), stream), "zero regm6");
        ck(cudaMemsetAsync(rb.actor_loss7, 0, 7U * sizeof(float), stream), "zero actloss7");
        if (!critic_only && has_league) {
            RlMaskNonHeroActorAuxArgs mna{};
            mna.hero_mask_tb = rb.hero_mask;
            mna.b1_counts_tb148 = rb.b1_counts;
            mna.b1_rows_tb4 = rb.b1_rows;
            mna.b1_cols_tb37 = rb.b1_cols;
            mna.b2_wait_tb102 = rb.b2_wait;
            mna.b2_danger_tb102 = rb.b2_danger;
            mna.rank4_soft_tb16 = eff_skip_actor_vh ? nullptr : rb.rank4_soft_tgt;
            mna.hlgauss_mask_tb = eff_skip_actor_vh ? nullptr : rb.hlgauss_mask;
            mna.horizon = T;
            mna.games = B;
            launch_v72_mask_nonhero_actor_aux(mna, stream);
        }
        if (!critic_only && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
            ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "zero cstar8");
            if (cfg.dr_control_variate) {
                const float* dr_src_cs = (eff_regret_dr_blend >= 0.999F)
                    ? rb.regret_priv
                    : ((eff_regret_dr_blend > 0.0F && rb.dr_blend_buf != nullptr) ? rb.dr_blend_buf
                                                                                  : rb.q_priv);
                RlDecoupledCstarArgs dca{};
                dca.offsets_tb = rb.offsets;
                dca.lc_tb = rb.lc;
                dca.chosen_idx_tb = rb.chosen_idx;
                dca.cat_win_tb = rb.cat_win;
                dca.valid_tb = rb.valid_step;
                dca.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
                dca.old_logp_tc = rb.old_logp;
                dca.q_priv_tc = dr_src_cs;
                dca.adv_tb = rb.adv;
                dca.v_exp_tb = rb.v_exp;
                dca.v_rk4_act_tb4 = rb.v_rk4_act;
                dca.lane_lambda_b = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                dca.cstar_stats8_out = rb.cstar_stats8;
                dca.horizon = T;
                dca.games = B;
                dca.cap_cands = static_cast<U32>(rb.cap_cands);
                dca.uma_lambda = cfg.uma_lambda;
                dca.utility_mode = cfg.utility_mode;
                dca.adv_clip = cfg.adv_clip;
                dca.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                launch_v72_accum_decoupled_cstar(dca, stream);
            }
            if (use_gh200) {
                ck(cudaMemcpyAsync(
                       rb.h_cstar_pinned,
                       rb.cstar_stats8,
                       8U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "gh200 d2h cstar8");
                ck(cudaEventRecord(gh_sync.cstar_ev, stream), "gh200 rec cstar8");
            }
        }
        if (critic_only) {
            for (int k = 0; k < 56; ++k) {
                rb.h_metrics_pinned[k] = 0.0F;
            }
        } else if (has_league) {
            ck(cudaEventSynchronize(rb.hero_cnt_ev), "rl sync hero_cnt_ev");
        }
        for (int ep = 0; !critic_only && ep < cfg.ppo_epochs; ++ep) {
            const std::vector<int> actor_perm =
                build_tick_perm(actor_mb_t, num_mb_actor, ep + 1, pack2_enabled);
            for (int t0 = 0; t0 < T; t0 += actor_mb_t) {
                const int t1 = std::min(T, t0 + actor_mb_t);
                const int n_mb = t1 - t0;
                const float inv_mb = 1.0F / static_cast<float>(n_mb * cur_accum_denom);
                if (start_accum) {
                    actor.zero_grad(stream);
                }

                for (int idx = t0; idx < t1;) {
                    const int t = actor_perm[static_cast<Sz>(idx)];
                    const Sz tu = static_cast<Sz>(t);
                    const Sz bu = static_cast<Sz>(B);
                    const Sz ccu = static_cast<Sz>(rb.cap_cands);
                    const int tc = tc_per_t[tu];
                    if (tc <= 0) {
                        ++idx;
                        continue;
                    }
                    const bool pair2 = pack2_enabled && (idx + 1 < t1) &&
                        (actor_perm[static_cast<Sz>(idx + 1)] == t + 1) &&
                        (tc_per_t[tu + 1U] > 0) && !run_sd_gen &&
                        (tc + tc_per_t[tu + 1U] <= 2 * cap_cands);

                    const int b_eff = pair2 ? (2 * B) : B;
                    const int tc_eff = pair2 ? (tc + tc_per_t[tu + 1U]) : tc;
                    const float w_mult = pair2 ? 2.0F : 1.0F;
                    const std::int8_t* desc_ptr = rb.desc_compact + tu * ccu * 16U;
                    const U32* off_ptr = rb.offsets + tu * bu;
                    const float* old_ptr = rb.old_logp + tu * ccu;
                    const float* ema_ptr = rb.ema_logp + tu * ccu;
                    const float* bc_ptr = want_bc_fwd ? (rb.bc_logp + tu * ccu) : nullptr;
                    const float* dr_src = (eff_regret_dr_blend >= 0.999F)
                        ? rb.regret_priv
                        : ((eff_regret_dr_blend > 0.0F && rb.dr_blend_buf != nullptr)
                               ? rb.dr_blend_buf
                               : rb.q_priv);
                    const float* qp_ptr = dr_src + tu * ccu;
                    const std::uint16_t* cf_ptr = acfg.is_v73_wire()
                        ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr;

                    if (pair2) {
                        const U32 u_tc0 = static_cast<U32>(tc);
                        const U32 u_tc1 = static_cast<U32>(tc_per_t[tu + 1U]);
                        pack_pair_offsets(
                            B,
                            u_tc0,
                            rb.offsets + tu * bu,
                            rb.offsets + (tu + 1U) * bu,
                            rb.pack_offsets
                        );
                        pack_pair_cands(
                            u_tc0,
                            u_tc1,
                            rb.desc_compact + tu * ccu * 16U,
                            rb.desc_compact + (tu + 1U) * ccu * 16U,
                            rb.pack_desc,
                            rb.old_logp + tu * ccu,
                            rb.old_logp + (tu + 1U) * ccu,
                            rb.pack_old_logp,
                            rb.ema_logp + tu * ccu,
                            rb.ema_logp + (tu + 1U) * ccu,
                            rb.pack_ema_logp,
                            want_bc_fwd ? (rb.bc_logp + tu * ccu) : nullptr,
                            want_bc_fwd ? (rb.bc_logp + (tu + 1U) * ccu) : nullptr,
                            want_bc_fwd ? rb.pack_bc_logp : nullptr,
                            dr_src + tu * ccu,
                            dr_src + (tu + 1U) * ccu,
                            rb.pack_q_priv
                        );
                        if (acfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat,
                                   rb.cand_feat_c + tu * ccu * kCfCols,
                                   static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack acf0");
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                   rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                                   static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack acf1");
                            cf_ptr = rb.pack_cand_feat;
                        }
                        desc_ptr = rb.pack_desc;
                        off_ptr = rb.pack_offsets;
                        old_ptr = rb.pack_old_logp;
                        ema_ptr = rb.pack_ema_logp;
                        bc_ptr = want_bc_fwd ? rb.pack_bc_logp : nullptr;
                        qp_ptr = rb.pack_q_priv;
                    }

                    V72ForwardInput fin_a{};
                    fin_a.batch = b_eff;
                    fin_a.total_cands = tc_eff;
                    fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
                    );
                    if (acfg.is_v73_wire()) {
                        fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(cf_ptr);
                    }
                    fin_a.desc_i8 = desc_ptr;
                    fin_a.offsets = off_ptr;
                    fin_a.legal_count = rb.lc + tu * bu;
                    const int max_ev =
                        pair2 ? std::max(ev_per_t[tu], ev_per_t[tu + 1U]) : ev_per_t[tu];
                    fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                        ? (rb.events_u32 + tu * bu * ev_s)
                        : nullptr;
                    fin_a.event_lens =
                        (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
                    fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                    fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                    fin_a.cd1_row_sums_4 = rb.b1_rows + tu * bu * 4U;
                    fin_a.cd1_col_sums_37 = rb.b1_cols + tu * bu * 37U;
                    fin_a.skip_value_head = eff_skip_actor_vh;
                    fin_a.skip_q_pub_head = !(eff_qpub_w > 0.0F);

                    V72ForwardOutput fout_a{};
                    v72_model_forward(actor, ws_actor, fin_a, fout_a, true, stream);

                    // P1-20: normalize league PG & KL by max(n_hero, 1) matching B1/B2 & TPU rl_loss.py
                    // (preserves bit-exact self-play inv_mb / B when !has_league).
                    const float dec_scale = has_league
                        ? ((inv_mb * w_mult) /
                           static_cast<float>(std::max<U32>(
                               1U,
                               rb.h_hero_cnt_t[tu] + (pair2 ? rb.h_hero_cnt_t[tu + 1U] : 0U)
                           )))
                        : (inv_mb / static_cast<float>(B));
                    const std::uint8_t* hmask_ptr = has_league ? (rb.hero_mask + tu * bu) : nullptr;
                    AllActionsQPrivConfig qpcfg{};
                    qpcfg.batch = b_eff;
                    qpcfg.alpha_q = alpha_q;
                    qpcfg.adv_clip = cfg.adv_clip;
                    qpcfg.clip_lo = cur_clip_lo;
                    qpcfg.clip_hi = cur_clip_hi;
                    qpcfg.dual_clip = cfg.dual_clip;
                    qpcfg.loss_scale = dec_scale;
                    qpcfg.dr_control_variate = cfg.dr_control_variate;
                    qpcfg.live_vpi = cfg.live_vpi && (alpha_q > 0.0F || cfg.use_q_boost);
                    qpcfg.kuba_baseline = cfg.kuba_baseline;
                    qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q > 0.0F);
                    qpcfg.is_on_policy_ep0 = (ep == 0 && t0 == 0);
                    qpcfg.adv_scale =
                        (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                    qpcfg.dr_p_gate_p0 = cfg.dr_p_gate_p0;
                    qpcfg.use_hbspo = cfg.use_hbspo;
                    qpcfg.hbspo_eps_mult = cfg.hbspo_eps_mult;
                    qpcfg.hbspo_r_max = cfg.hbspo_r_max;
                    for (int k = 0; k < 4; ++k) {
                        qpcfg.cstar_cat[k] = std::min(alpha_q, cstar_cat[k]);
                    }
                    launch_v72_all_actions_qpriv_loss(
                        qpcfg,
                        {fin_a.offsets,
                         fin_a.legal_count,
                         rb.chosen_idx + tu * bu,
                         fout_a.action_logits,
                         old_ptr,
                         qp_ptr,
                         rb.adv + tu * bu,
                         rb.d_logits_ext,
                         rb.rl_loss2,
                         rb.ppo_diag6,
                         hmask_ptr,
                         rb.cat_win + tu * bu,
                         nullptr},
                        stream
                    );

                    RlRegV72Config rcfg{};
                    rcfg.batch = b_eff;
                    rcfg.kl_ema_beta = eff_kl_ema;
                    rcfg.kl_ema_forward = cfg.kl_ema_forward;
                    rcfg.kl_bc_beta = eff_kl_bc;
                    rcfg.kl_old_beta = cfg.kl_old_beta;
                    rcfg.kl_unif_beta = cur_kl_unif;
                    rcfg.ent_alpha0 *= cur_ent_scale;
                    rcfg.ent_alpha1 *= cur_ent_scale;
                    rcfg.ent_alpha2 *= cur_ent_scale;
                    rcfg.ent_alpha3 *= cur_ent_scale;
                    for (int k = 0; k < 4; ++k) {
                        rcfg.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k] * cur_kl_unif_fwd_scale;
                    }
                    rcfg.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
                    rcfg.p_dama_target = cfg.p_dama_target;
                    rcfg.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
                    rcfg.loss_scale = dec_scale;
                    launch_v72_rl_reg_loss_bwd(
                        rcfg,
                        {fin_a.offsets,
                         fin_a.legal_count,
                         rb.cat_win + tu * bu,
                         fout_a.action_logits,
                         old_ptr,
                         ema_ptr,
                         bc_ptr,
                         rb.d_logits_ext,
                         rb.reg_metrics6,
                         hmask_ptr,
                         fin_a.desc_i8,
                         fin_a.tokens_bf16},
                        stream
                    );

                    // Optional Theorem F2 Doubly-Robust 1-Alt Sparse Counterfactual Contrast
                    // (Skipped when dr_control_variate is enabled so factual residual isn't double-corrected.)
                    const bool actor_step_fork = fork_ran_this_gen &&
                        (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                    if (!cfg.dr_control_variate && cfg.fork_apply_dr_contrast && actor_step_fork &&
                        alpha_q > 0.0F) {
                        const float rho_fork =
                            static_cast<float>(num_forks) / static_cast<float>(std::max(1, B * T));
                        launch_v72_sparse_contrast_bwd(
                            {num_forks,
                             0,
                             1.0F / std::max(rho_fork, 1.0e-4F),
                             alpha_q * dec_scale,
                             10.0F,
                             t,
                             pair2 ? (t + 1) : -1,
                             B},
                            {fin_a.offsets,
                             fin_a.legal_count,
                             fout_a.action_logits,
                             rb.fork_valid,
                             rb.fork_alt_idx,
                             rb.fork_alt_qprob,
                             rb.fork_g_a,
                             rb.fork_g_b,
                             rb.fork_c_a,
                             rb.fork_c_b,
                             rb.d_logits_ext,
                             rb.fork_src_lane,
                             rb.fork_src_t},
                            stream
                        );
                    }

                    // Stage-2B Unbiased Public-Entropy Selection + Privileged Reverse-KL
                    // (Exact optimum = belief-pooled p_* without strategy fusion!)
                    if (!pair2 && run_sd_gen) {
                        ck(cudaMemsetAsync(rb.voi_stats3, 0, 3U * sizeof(float), stream), "z ent");
                        launch_v72_public_entropy_stats(
                            B,
                            {fin_a.offsets,
                             fin_a.legal_count,
                             has_league ? (rb.hero_mask + tu * bu) : nullptr,
                             rb.old_logp + tu * ccu,
                             rb.voi_tmp,
                             rb.voi_stats3},
                            stream
                        );
                        launch_v72_stage2b_revkl_bwd(
                            {B,
                             sd_z_cut,
                             1.0F / std::max(cfg.search_distill_tau, 1.0e-4F),
                             cfg.search_distill_weight * dec_scale,
                             sd_stride},
                            {fin_a.offsets,
                             fin_a.legal_count,
                             has_league ? (rb.hero_mask + tu * bu) : nullptr,
                             fout_a.action_logits,
                             rb.old_logp + tu * ccu,
                             rb.q_priv + tu * ccu,
                             rb.voi_tmp,
                             rb.voi_stats3,
                             rb.d_logits_ext,
                             (ep == 0) ? rb.sd_count : nullptr},
                            stream
                        );
                    }

                    // Phase-4 Heterogeneous League: mask non-hero opponent turns out of actor PG
                    if (has_league) {
                        v72_rl_mask_nonhero_dlogits_kernel<<<
                            static_cast<unsigned int>((b_eff + 255) / 256),
                            256U,
                            0U,
                            stream>>>(
                            {fin_a.offsets,
                             fin_a.legal_count,
                             rb.hero_mask + tu * bu,
                             rb.d_logits_ext,
                             b_eff}
                        );
                        ck(cudaGetLastError(), "rl mask nonhero");
                    }

                    if (use_cand_target) {
                        ck(cudaMemsetAsync(
                               rb.cand_target_mb,
                               0,
                               static_cast<Sz>(tc_eff) * static_cast<Sz>(kV73CandTargetDim) *
                                   sizeof(float),
                               stream
                           ),
                           "rl zct");
                        ck(cudaMemsetAsync(
                               rb.cand_target_mask_mb,
                               0,
                               static_cast<Sz>(tc_eff) * sizeof(float),
                               stream
                           ),
                           "rl zctm");
                        v72_rl_scatter_cand_target_kernel<<<
                            static_cast<unsigned int>((b_eff + 255) / 256),
                            256U,
                            0U,
                            stream>>>(
                            {fin_a.offsets,
                             fin_a.legal_count,
                             rb.chosen_idx + tu * bu,
                             rb.hlgauss_tgt + tu * bu,
                             rb.hlgauss_mask + tu * bu,
                             hmask_ptr,
                             rb.cand_target_mb,
                             rb.cand_target_mask_mb,
                             b_eff}
                        );
                        ck(cudaGetLastError(), "rl scatter cand_target");
                    }

                    V72LossTargets tgt{};
                    tgt.external_d_logits_f32 = rb.d_logits_ext;
                    if (eff_qpub_w > 0.0F && fout_a.actor_q_pub_rank4_logits != nullptr &&
                        rb.priv_q_rk4_bf16 != nullptr && rb.d_q_pub_mb != nullptr) {
                        const Bf16* qpub_priv_ptr = rb.priv_q_rk4_bf16 + tu * ccu * 4U;
                        if (pair2 && rb.pack_priv_q_rk4_bf16 != nullptr) {
                            const Sz tc0_u = static_cast<Sz>(tc);
                            const Sz tc1_u = static_cast<Sz>(tc_per_t[tu + 1U]);
                            ck(cudaMemcpyAsync(
                                   rb.pack_priv_q_rk4_bf16,
                                   rb.priv_q_rk4_bf16 + tu * ccu * 4U,
                                   tc0_u * 4U * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack qpub0");
                            ck(cudaMemcpyAsync(
                                   rb.pack_priv_q_rk4_bf16 + tc0_u * 4U,
                                   rb.priv_q_rk4_bf16 + (tu + 1U) * ccu * 4U,
                                   tc1_u * 4U * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl pack qpub1");
                            qpub_priv_ptr = rb.pack_priv_q_rk4_bf16;
                        }
                        launch_v72_q_pub_rank4_distill_bwd(
                            {fin_a.offsets,
                             fin_a.legal_count,
                             hmask_ptr,
                             old_ptr,
                             fout_a.actor_q_pub_rank4_logits,
                             qpub_priv_ptr,
                             rb.d_q_pub_mb,
                             nullptr,
                             b_eff,
                             eff_qpub_w,
                             cfg.actor_qpub_p0,
                             dec_scale},
                            stream
                        );
                        tgt.d_actor_q_pub_rank4_logits = rb.d_q_pub_mb;
                    }
                    if (!eff_skip_actor_vh) {
                        if (eff_vh_priv_beta > 0.0F && rb.priv_v_rk4_bf16 != nullptr &&
                            rb.actor_rk4_blend_mb != nullptr) {
                            launch_v72_blend_actor_vh_rank4(
                                {rb.rank4_soft_tgt + tu * bu * 16U,
                                 rb.priv_v_rk4_bf16 + tu * bu * 16U,
                                 hmask_ptr,
                                 rb.actor_rk4_blend_mb,
                                 b_eff,
                                 eff_vh_priv_beta},
                                stream
                            );
                            tgt.rank4_soft_targets = rb.actor_rk4_blend_mb;
                        } else {
                            tgt.rank4_soft_targets = rb.rank4_soft_tgt + tu * bu * 16U;
                        }
                        tgt.rank4_weight = eff_actor_rk4_w * inv_mb * w_mult;
                        tgt.hlgauss_targets = rb.hlgauss_tgt + tu * bu;
                        tgt.hlgauss_mask = rb.hlgauss_mask + tu * bu;
                        tgt.hlgauss_weight = eff_actor_hlg_w * inv_mb * w_mult;
                        if (eff_vh_hlg_beta > 0.0F && rb.priv_v_hlg_bf16 != nullptr) {
                            tgt.hlgauss_soft_blend_bf16 =
                                rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins);
                            tgt.hlgauss_soft_blend_beta = eff_vh_hlg_beta;
                        }
                    }
                    tgt.b1_target_counts = rb.b1_counts + tu * bu * 148U;
                    tgt.b1_weight = cfg.b1_weight * inv_mb * w_mult;
                    tgt.b2_wait_targets = rb.b2_wait + tu * bu * 102U;
                    tgt.b2_wait_weight = cfg.b2_weight * inv_mb * w_mult;
                    tgt.b2_danger_targets = rb.b2_danger + tu * bu * 102U;
                    tgt.b2_danger_weight = cfg.b2_weight * inv_mb * w_mult;
                    tgt.b2_pos_weight = cfg.b2_pos_weight;
                    if (use_cand_target) {
                        tgt.cand_target_targets = rb.cand_target_mb;
                        tgt.cand_target_mask = rb.cand_target_mask_mb;
                        tgt.cand_target_weight = cfg.cand_target_weight * inv_mb * w_mult;
                        tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
                    }
                    if (use_reading_target && cur_reading_target_w > 0.0F) {
                        tgt.read_opp_targets =
                            rb.reading_opp + tu * bu * 3U * static_cast<Sz>(kV73ReadingOppDim);
                        tgt.read_tile_targets =
                            rb.reading_tile + tu * bu * 34U * static_cast<Sz>(kV73ReadingTileDim);
                        tgt.read_target_weight = cur_reading_target_w * inv_mb * w_mult;
                    }
                    v72_model_backward_and_loss(
                        actor,
                        ws_actor,
                        fin_a,
                        tgt,
                        rb.actor_loss7,
                        stream
                    );
                    idx += pair2 ? 2 : 1;
                }

                // Capture ep0_init_kl BEFORE first optimizer update of this gen!
                if (ep == 0 && t0 == 0) {
                    if (use_gh200) {
                        ck(cudaMemcpyAsync(
                               gh_sync.h_ep0_pin,
                               rb.reg_metrics6,
                               6U * sizeof(float),
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "gh200 d2h ep0 kl");
                        ck(cudaEventRecord(gh_sync.ep0_ev, stream), "gh200 rec ep0 kl");
                        gh200_ep0_pending = true;
                    } else {
                        ck(cudaMemcpyAsync(
                               rb.h_metrics_pinned,
                               rb.reg_metrics6,
                               6U * sizeof(float),
                               cudaMemcpyDeviceToHost,
                               stream
                           ),
                           "d2h ep0 kl");
                        ck(cudaStreamSynchronize(stream), "sync ep0 kl");
                        const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
                        gen_ep0_kl = rb.h_metrics_pinned[3] / n_act;
                        summary.max_ep0_init_kl =
                            std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
                    }
                }

                if (do_opt_step) {
                    ++actor_opt_step;
                    if (use_actor_gpa && actor_gpa_tmp.ptr != nullptr) {
                        ck(cudaMemcpyAsync(
                               actor_gpa_tmp.ptr,
                               actor.master_f32,
                               actor.total_numel * sizeof(float),
                               cudaMemcpyDeviceToDevice,
                               stream
                           ),
                           "rl gpa snap y_old");
                    }
                    if (cfg.use_muon) {
                        V72OptConfig ocfg{};
                        ocfg.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
                        ocfg.lr_adamw = cur_actor_lr;
                        ocfg.muon_wd = use_actor_gpa ? 0.0F : cfg.muon_wd;
                        ocfg.adam_wd = use_actor_gpa ? 0.0F : cfg.adam_wd;
                        ocfg.max_grad_norm = cfg.max_grad_norm;
                        ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                        ocfg.l2_init_wd = use_actor_gpa ? 0.0F : cfg.actor_l2_init_wd;
                        ocfg.skip_simbav2_proj = use_actor_gpa;
                        ocfg.step_idx = actor_opt_step;
                        apply_muon_recipe_cfg(cfg, ocfg);
                        v72_model_optimizer_step(actor, opt_actor_muon, ws_actor, ocfg, stream);
                        if (use_actor_gpa) {
                            const bool use_muon_l2i =
                                (cfg.actor_l2_init_wd > 0.0F && actor.init_f32 != nullptr);
                            const bool use_muon_bc_anc =
                                (!use_muon_l2i && need_bc_anchor_wd &&
                                 actor_bc.master_f32 != nullptr);
                            const float* gpa_anc = use_muon_l2i
                                ? actor.init_f32
                                : (use_muon_bc_anc ? actor_bc.master_f32 : nullptr);
                            const float gpa_l2i_wd = use_muon_l2i
                                ? cfg.actor_l2_init_wd
                                : (use_muon_bc_anc ? cfg.actor_anchor_wd : 0.0F);
                            apply_rl_smooth_gpa_step(
                                actor,
                                actor_gpa_z.ptr,
                                actor_gpa_tmp.ptr,
                                gpa_anc,
                                opt_actor_muon.nonfinite_dev,
                                nullptr,
                                cfg,
                                cur_actor_lr,
                                cfg.adam_wd,
                                gpa_l2i_wd,
                                cur_v73_lr_mult,
                                stream
                            );
                        }
                    } else {
                        const bool use_a_l2i =
                            (!need_bc_anchor_wd && cfg.actor_l2_init_wd > 0.0F &&
                             actor.init_f32 != nullptr);
                        const float eff_actor_wd = need_bc_anchor_wd
                            ? cfg.actor_anchor_wd
                            : (use_a_l2i ? cfg.actor_l2_init_wd : cfg.adam_wd);
                        const float* eff_actor_anc = need_bc_anchor_wd
                            ? actor_bc.master_f32
                            : (use_a_l2i ? actor.init_f32 : nullptr);
                        rl_adam_step_model(
                            actor,
                            opt_actor,
                            use_actor_gpa ? nullptr : eff_actor_anc,
                            cur_actor_lr,
                            use_actor_gpa ? 0.0F : eff_actor_wd,
                            cfg.max_grad_norm,
                            actor_opt_step,
                            stream,
                            cfg.adam_beta2,
                            cfg.cautious_adamw,
                            cfg.cautious_wd,
                            use_actor_gpa
                        );
                        if (use_actor_gpa) {
                            const float gpa_adam_wd = need_bc_anchor_wd ? 0.0F : cfg.adam_wd;
                            const float gpa_l2i_wd = need_bc_anchor_wd
                                ? cfg.actor_anchor_wd
                                : (use_a_l2i ? cfg.actor_l2_init_wd : 0.0F);
                            apply_rl_smooth_gpa_step(
                                actor,
                                actor_gpa_z.ptr,
                                actor_gpa_tmp.ptr,
                                eff_actor_anc,
                                opt_actor.nonfinite,
                                opt_actor.wd_mask,
                                cfg,
                                cur_actor_lr,
                                gpa_adam_wd,
                                gpa_l2i_wd,
                                cur_v73_lr_mult,
                                stream
                            );
                        }
                    }
                    if (!use_actor_gpa && acfg.enable_s3_equiv) {
                        v72_project_s3_equiv(actor, stream);
                    }
                }
            }
        }
        const double ppo_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppo0)
                .count();
        // [P1-2b] Snapshot lagged prev_cstar_cat BEFORE update_tether_eb_cstar so VR-2 Gram
        // matches the exact cstar_cat that all_actions_qpriv used during this gen's actor epochs!
        const float prev_cstar_cat[4] = {cstar_cat[0], cstar_cat[1], cstar_cat[2], cstar_cat[3]};
        // VR-1D Strictly Lagged TETHER Empirical-Bayes Precision Shrinkage of c*_kappa
        if (!critic_only && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
            if (use_gh200) {
                ck(cudaEventSynchronize(gh_sync.cstar_ev), "gh200 sync cstar8");
            } else {
                ck(cudaMemcpyAsync(
                       rb.h_cstar_pinned,
                       rb.cstar_stats8,
                       8U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "d2h cstar8");
                ck(cudaStreamSynchronize(stream), "sync cstar8");
            }
            update_tether_eb_cstar(
                rb.h_cstar_pinned,
                ema_cstar_num,
                ema_cstar_den,
                has_cstar_ema,
                cstar_cat
            );
            for (int k = 0; k < 4; ++k) {
                summary.last_cstar[k] = cstar_cat[k];
            }
        }
        // [P0-4] Update lagged cstar_opp = clamp(-Cov(adv_raw, opp_cv_unit)/Var, 0, 1)
        if (qboost4_active && rb.cstar_opp_ev != nullptr) {
            ck(cudaEventSynchronize(rb.cstar_opp_ev), "rl sync csopp");
            const double* s5 = rb.h_cstar_opp5;
            if (s5[4] > 1.0) {
                const double cov = s5[2] - (s5[0] * s5[1]) / s5[4];
                const double var_z = std::max(0.0, s5[3] - (s5[1] * s5[1]) / s5[4]);
                if (var_z > 1.0e-12) {
                    if (!has_cstar_opp_ema) {
                        ema_cstar_opp_num = -cov;
                        ema_cstar_opp_den = var_z;
                        has_cstar_opp_ema = true;
                    } else {
                        ema_cstar_opp_num = 0.85 * ema_cstar_opp_num + 0.15 * (-cov);
                        ema_cstar_opp_den = 0.85 * ema_cstar_opp_den + 0.15 * var_z;
                    }
                    if (ema_cstar_opp_den > 1.0e-12) {
                        cstar_opp = std::clamp(
                            static_cast<float>(ema_cstar_opp_num / ema_cstar_opp_den),
                            0.0F,
                            1.0F
                        );
                    }
                }
            }
        }

        // Read final epoch reg metrics + Stage-2B critical search-distill state count
        U32 sd_gen_states = 0U;
        if (run_sd_gen) {
            ck(cudaMemcpyAsync(
                   rb.h_sd_pinned,
                   rb.sd_count,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h sd");
            ck(cudaStreamSynchronize(stream), "sync sd");
            sd_gen_states = *rb.h_sd_pinned;
            summary.search_distill_states += static_cast<U64>(sd_gen_states);
        }
        const bool want_log =
            (gen == start_gen || gen == cfg.gens ||
             (cfg.log_every > 0 && (gen % cfg.log_every) == 0));
        if (!critic_only) {
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned,
                   rb.reg_metrics6,
                   6U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h reg");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 6,
                   rb.rl_loss2,
                   2U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h rll2");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 15,
                   rb.ppo_diag6,
                   6U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h ppod6");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 21,
                   actor_gn_base + 4,
                   4U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h agn4");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 31,
                   rb.actor_loss7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h actl7");
            ck(cudaMemcpyAsync(
                   rb.h_sd_pinned + 12,
                   actor_nf_ptr,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h anf");
        } else {
            rb.h_sd_pinned[12] = 0U;
        }
        // VR-2 Unified 21x21 Score-Weighted Lagged Correlation-Cholesky Ridge accumulation
        // (strictly AFTER actor updates finish; fits actual DR residual when DR is active!).
        if (vr2_active) {
            ck(cudaMemsetAsync(
                   rb.aivat_gram463,
                   0,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                   stream
               ),
               "rl zero vr2 gram");
            RlAivatGramArgs ga{};
            ga.actor_seat_tb = rb.actor_seat;
            ga.valid_tb = rb.valid_step;
            ga.term_done_tb = rb.term_done;
            ga.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
            ga.delta_ch_tb4x20 = rb.aivat_delta_ch;
            ga.adv_out_tb = rb.adv;
            ga.w_lag20_cur = rb.aivat_w_lag;
            ga.out_gram421 = rb.aivat_gram463;
            ga.horizon = T;
            ga.games = B;
            ga.gamma = eff_gamma;
            ga.gae_lambda = cfg.gae_lambda;
            ga.num_channels = kV72Vr2RidgeDim;
            ga.score_wt_tb = rb.score_wt;
            const float dr_q_eff = alpha_q * (1.0F - eff_regret_dr_blend);
            if (cfg.dr_control_variate && !critic_only && dr_q_eff > 1.0e-6F) {
                ga.q_chosen_tb = rb.q_chosen;
                ga.v_exp_tb = rb.v_exp;
                ga.cat_win_tb = rb.cat_win;
                ga.dr_alpha_q = dr_q_eff;
                ga.dr_adv_clip = cfg.adv_clip;
                ga.dr_use_cstar = cfg.adaptive_dr_cstar;
                for (int k = 0; k < 4; ++k) {
                    ga.dr_cstar_cat[k] =
                        std::min(alpha_q, prev_cstar_cat[k]) * (1.0F - eff_regret_dr_blend);
                }
            }
            launch_v72_aivat_rl_accum_gram(ga, stream);
            ck(cudaMemcpyAsync(
                   rb.h_aivat_gram_pinned,
                   rb.aivat_gram463,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "rl d2h vr2 gram");
            ck(cudaEventRecord(rb.aivat_gram_ev, stream), "rl rec vr2 ev");
        }

        // 3. Stem-Privileged 4-Seat Q-Critic Update (ADR-027 Guarded CautiousAdamW)
        const auto t_cr0 = std::chrono::steady_clock::now();
        ck(cudaMemsetAsync(rb.critic_loss7, 0, 7U * sizeof(float), stream), "zero crloss7");
        ck(cudaMemsetAsync(rb.replay_loss7, 0, 7U * sizeof(float), stream), "zero rplloss7");
        if (want_log) {
            ck(cudaMemsetAsync(rb.critic_ev_stats6, 0, 6U * sizeof(double), stream), "zero cev6");
            launch_v72_critic_ev_stats(
                T * B,
                rb.v_exp,
                rb.ret,
                rb.valid_step,
                rb.critic_ev_stats6,
                stream,
                has_league ? rb.hero_mask : nullptr
            );
            ck(cudaMemsetAsync(rb.stage_critic_ev15, 0, 15U * sizeof(double), stream),
               "zero scev15");
            {
                const int n_tb = T * B;
                const unsigned int sx_blks =
                    static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
                if (sx_blks > 0U) {
                    v72_rl_stage_critic_ev_kernel<<<dim3(sx_blks, 3U, 1U), 256U, 0U, stream>>>(
                        {rb.v_exp,
                         rb.ret,
                         rb.valid_step,
                         rb.round_id,
                         rb.stage_critic_ev15,
                         n_tb,
                         has_league ? rb.hero_mask : nullptr}
                    );
                    ck(cudaGetLastError(), "rl stage_critic_ev");
                }
            }
            ck(cudaMemsetAsync(rb.cat_ent_stats8, 0, 8U * sizeof(double), stream), "zero cent8");
            {
                const int n_tb = T * B;
                const unsigned int ce_blks = static_cast<unsigned int>((n_tb + 3) / 4);
                if (ce_blks > 0U) {
                    v72_rl_cat_entropy_kernel<<<ce_blks, 128U, 0U, stream>>>(
                        {rb.old_logp,
                         rb.offsets,
                         rb.lc,
                         rb.cat_win,
                         rb.valid_step,
                         has_league ? rb.hero_mask : nullptr,
                         rb.cat_ent_stats8,
                         T,
                         B,
                         rb.cap_cands}
                    );
                    ck(cudaGetLastError(), "rl cat_entropy");
                }
            }
        }
        // Held-out 1/8 TV split + league hero_mask isolation: mask held-out & non-hero opponent
        // turns out of BOTH Online TD AND Replay Ring critic targets (runs strictly AFTER actor!).
        if (tv_ring.enabled() || has_league) {
            launch_v72_mask_tv_heldout_critic_targets(
                T,
                B,
                rb.rank4_soft_tgt,
                rb.hlgauss_mask,
                stream,
                tv_ring.enabled(),
                has_league ? rb.hero_mask : nullptr,
                has_league ? rb.chosen_idx : nullptr
            );
        }
        if (replay_ring.cap_waves > 0) {
            replay_ring.push_wave(
                {rb.tok_priv,
                 rb.events_u32,
                 rb.event_lens,
                 rb.desc_compact,
                 rb.offsets,
                 rb.lc,
                 rb.chosen_idx,
                 rb.ret,
                 rb.rank4_soft_tgt,
                 rb.hlgauss_tgt,
                 rb.hlgauss_mask,
                 is_v73 ? rb.tok_ext : nullptr,
                 is_v73 ? rb.cand_feat_c : nullptr},
                tc_per_t,
                ev_per_t,
                stream
            );
        }
        // G1-TV: Read split verified training/calib ring cursors + overflow once per gen.
        bool tv_active_this_gen = false;
        if (tv_ring.enabled() && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
            U32 h_tv_cur = 0U;
            U32 h_tv_gen = 0U;
            U32 h_tv_cal = 0U;
            U32 h_tv_ovf = 0U;
            if (use_gh200) {
                ck(cudaEventSynchronize(gh_sync.tv_ready_ev), "gh200 tv ev sync");
                h_tv_cur = gh_sync.h_tv_pin[0];
                h_tv_gen = gh_sync.h_tv_pin[1];
                h_tv_cal = gh_sync.h_tv_pin[2];
                h_tv_ovf = gh_sync.h_tv_pin[3];
            } else {
                ck(cudaMemcpyAsync(
                       &h_tv_cur,
                       tv_ring.d_write_cursor,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "tv d2h cur");
                ck(cudaMemcpyAsync(
                       &h_tv_gen,
                       tv_ring.d_gen_verified,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "tv d2h gen");
                ck(cudaMemcpyAsync(
                       &h_tv_cal,
                       tv_ring.d_calib_cursor,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "tv d2h cal");
                ck(cudaMemcpyAsync(
                       &h_tv_ovf,
                       tv_ring.d_pend_overflow,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "tv d2h ovf");
                ck(cudaStreamSynchronize(stream), "tv d2h sync");
            }
            gen_tv_verified = h_tv_gen;
            gen_tv_overflow = h_tv_ovf;
            summary.tv_verified_total = static_cast<U64>(h_tv_cur) + static_cast<U64>(h_tv_cal);
            summary.tv_pend_overflow = static_cast<U64>(h_tv_ovf);
            gen_tv_ring_fill = std::min<int>(tv_ring.cap, static_cast<int>(h_tv_cur));
            gen_tv_calib_fill = std::min<int>(tv_ring.calib_cap, static_cast<int>(h_tv_cal));
            const int tv_min_fill = (cfg.tv_min_fill > 0)
                ? std::min(tv_ring.cap, std::max(tv_ring.batch_tv, cfg.tv_min_fill))
                : std::min(
                      tv_ring.cap,
                      std::max(tv_ring.batch_tv, std::min(2048, tv_ring.cap / 4))
                  );
            tv_active_this_gen = (gen_tv_ring_fill >= tv_min_fill);
            if (tv_active_this_gen) {
                ck(cudaMemsetAsync(tv_ring.mb_loss7, 0, 7U * sizeof(float), stream),
                   "tv zero loss7");
            }
        }
        const bool skip_ro_critic = (cfg.critic_rollout_weight <= 0.0F && tv_active_this_gen);
        const float eff_ro_w =
            tv_active_this_gen ? std::max(0.0F, cfg.critic_rollout_weight) : 1.0F;
        int tv_mb_runs_this_gen = 0;
        const float tv_rk4_base = std::max(cfg.rank4_weight, 1.0F);
        const float tv_scale =
            cfg.tv_critic_weight / static_cast<float>(std::max(1, cfg.tv_critic_passes));
        for (int ep = 0; ep < cfg.critic_epochs; ++ep) {
            const std::vector<int> critic_perm =
                build_tick_perm(critic_mb_t, num_mb_critic, 1000 + ep + 1, pack2_enabled);
            for (int t0 = 0; t0 < T; t0 += critic_mb_t) {
                const int t1 = std::min(T, t0 + critic_mb_t);
                const float inv_mb = 1.0F / static_cast<float>(t1 - t0);
                const bool run_tv_here =
                    tv_active_this_gen && (cfg.tv_every_mb || (ep == 0 && t0 == 0));
                bool mb_has_fork = false;
                if (ep == 0 && fork_ran_this_gen &&
                    (cfg.fork_pair_weight > 0.0F || regret_active)) {
                    for (int fidx = t0; fidx < t1; ++fidx) {
                        if (step_has_fork[static_cast<Sz>(critic_perm[static_cast<Sz>(fidx)])]) {
                            mb_has_fork = true;
                            break;
                        }
                    }
                }
                if (skip_ro_critic && !run_tv_here && !mb_has_fork) {
                    continue;
                }
                privq.zero_grad(stream);
                if (!skip_ro_critic || mb_has_fork) {
                    for (int idx = t0; idx < t1;) {
                        const int t = critic_perm[static_cast<Sz>(idx)];
                        const Sz tu = static_cast<Sz>(t);
                        const Sz bu = static_cast<Sz>(B);
                        const Sz ccu = static_cast<Sz>(rb.cap_cands);
                        const int tc = tc_per_t[tu];
                        if (tc <= 0) {
                            ++idx;
                            continue;
                        }
                        const bool pair2 = pack2_enabled && (idx + 1 < t1) &&
                            (critic_perm[static_cast<Sz>(idx + 1)] == t + 1) &&
                            (tc_per_t[tu + 1U] > 0) && (tc + tc_per_t[tu + 1U] <= 2 * cap_cands);
                        const bool use_fork_pair = (ep == 0) && fork_ran_this_gen &&
                            (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                        if (skip_ro_critic && !use_fork_pair) {
                            idx += pair2 ? 2 : 1;
                            continue;
                        }
                        const bool pure_vhead_ro_step =
                            (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                             !use_fork_pair && !regret_active && !qboost4_active);
                        const int b_eff = pair2 ? (2 * B) : B;
                        const int tc_eff = pair2 ? (tc + tc_per_t[tu + 1U]) : tc;
                        const float w_mult = pair2 ? 2.0F : 1.0F;
                        const std::int8_t* desc_ptr = rb.desc_compact + tu * ccu * 16U;
                        const U32* off_ptr = rb.offsets + tu * bu;
                        const float* beh_src_q = has_league ? rb.beh_logp : rb.old_logp;
                        const float* beh_ptr = regret_active ? (beh_src_q + tu * ccu) : nullptr;
                        const std::uint16_t* cf_ptr = qcfg.is_v73_wire()
                            ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                            : nullptr;
                        if (pair2 && !pure_vhead_ro_step) {
                            const U32 u_tc0 = static_cast<U32>(tc);
                            const U32 u_tc1 = static_cast<U32>(tc_per_t[tu + 1U]);
                            pack_pair_offsets(
                                B,
                                u_tc0,
                                rb.offsets + tu * bu,
                                rb.offsets + (tu + 1U) * bu,
                                rb.pack_offsets
                            );
                            pack_pair_cands(
                                u_tc0,
                                u_tc1,
                                rb.desc_compact + tu * ccu * 16U,
                                rb.desc_compact + (tu + 1U) * ccu * 16U,
                                rb.pack_desc,
                                regret_active ? (beh_src_q + tu * ccu) : nullptr,
                                regret_active ? (beh_src_q + (tu + 1U) * ccu) : nullptr,
                                regret_active ? rb.pack_old_logp : nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr
                            );
                            if (qcfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                                ck(cudaMemcpyAsync(
                                       rb.pack_cand_feat,
                                       rb.cand_feat_c + tu * ccu * kCfCols,
                                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       stream
                                   ),
                                   "rl pack ccf0");
                                ck(cudaMemcpyAsync(
                                       rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                       rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       stream
                                   ),
                                   "rl pack ccf1");
                                cf_ptr = rb.pack_cand_feat;
                            }
                            desc_ptr = rb.pack_desc;
                            off_ptr = rb.pack_offsets;
                            beh_ptr = regret_active ? rb.pack_old_logp : nullptr;
                        }

                        V72ForwardInput fin_q{};
                        fin_q.batch = b_eff;
                        fin_q.total_cands = pure_vhead_ro_step ? 0 : tc_eff;
                        fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
                        );
                        if (qcfg.is_v73_wire()) {
                            fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_q.cand_feat_bf16 = pure_vhead_ro_step
                                ? nullptr
                                : reinterpret_cast<const Bf16*>(cf_ptr);
                        }
                        fin_q.desc_i8 = pure_vhead_ro_step ? nullptr : desc_ptr;
                        fin_q.offsets = pure_vhead_ro_step ? nullptr : off_ptr;
                        fin_q.legal_count = pure_vhead_ro_step ? nullptr : (rb.lc + tu * bu);
                        const int max_ev =
                            pair2 ? std::max(ev_per_t[tu], ev_per_t[tu + 1U]) : ev_per_t[tu];
                        fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                            ? (rb.events_u32 + tu * bu * ev_s)
                            : nullptr;
                        fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0)
                            ? (rb.event_lens + tu * bu)
                            : nullptr;
                        fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                        fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                        fin_q.emit_regret_head = regret_active;
                        fin_q.q_payoff = payoff_vec;
                        if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                            fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                            fin_q.q_utility_mode = cfg.utility_mode;
                        }

                        V72ForwardOutput fout_q{};
                        v72_model_forward(privq, ws_privq, fin_q, fout_q, true, stream);

                        if (!pure_vhead_ro_step) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rb.q_tgt_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * sizeof(float),
                                       stream
                                   ),
                                   "zero q_tgt");
                            }
                            ck(cudaMemsetAsync(
                                   rb.q_mask_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * sizeof(float),
                                   stream
                               ),
                               "zero q_mask");
                            if (cfg.dist_q_rank4) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rb.q_rk4_tgt_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 4U * sizeof(float),
                                           stream
                                       ),
                                       "zero q_rk4_tgt");
                                }
                                ck(cudaMemsetAsync(
                                       rb.q_rk4_mask_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * sizeof(float),
                                       stream
                                   ),
                                   "zero q_rk4_mask");
                                if (qboost4_active) {
                                    if (!gh200_skip_q_tgt_memset) {
                                        ck(cudaMemsetAsync(
                                               rb.q_rk4_opp_tgt_mb,
                                               0,
                                               static_cast<Sz>(tc_eff) * 12U * sizeof(float),
                                               stream
                                           ),
                                           "zero q_rk4_opp_tgt");
                                    }
                                    ck(cudaMemsetAsync(
                                           rb.q_rk4_opp_mask_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * sizeof(float),
                                           stream
                                       ),
                                       "zero q_rk4_opp_mask");
                                }
                            }
                            launch_v72_scatter_chosen_q_targets(
                                b_eff,
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 rb.chosen_idx + tu * bu,
                                 rb.ret + tu * bu,
                                 rb.q_tgt_mb,
                                 rb.q_mask_mb,
                                 cfg.dist_q_rank4 ? (rb.rank4_soft_tgt + tu * bu * 16U) : nullptr,
                                 cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                                 cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                                 qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr,
                                 qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr,
                                 B,
                                 tv_ring.enabled(),
                                 has_league ? (rb.hero_mask + tu * bu) : nullptr},
                                stream
                            );
                        }

                        if (use_fork_pair) {
                            ck(cudaMemsetAsync(
                                   rb.q_pair_grad_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * sizeof(float),
                                   stream
                               ),
                               "zero q_pair_grad");
                            launch_v72_fork_scatter_critic_pair(
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 rb.chosen_idx + tu * bu,
                                 rb.fork_valid,
                                 rb.fork_alt_idx,
                                 rb.fork_g_a,
                                 rb.fork_g_b,
                                 rb.fork_rk4_b,
                                 fout_q.action_logits,
                                 rb.q_tgt_mb,
                                 rb.q_mask_mb,
                                 cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                                 cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                                 rb.q_pair_grad_mb,
                                 rb.fork_src_lane,
                                 rb.fork_src_t,
                                 0,
                                 num_forks,
                                 t,
                                 pair2 ? (t + 1) : -1,
                                 B,
                                 cfg.fork_pair_weight,
                                 num_mb_critic,
                                 tv_ring.enabled()},
                                stream
                            );
                        }

                        if (regret_active && fout_q.regret_logits != nullptr) {
                            launch_v72_regret_gauge_grad(
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 beh_ptr,
                                 fout_q.regret_logits,
                                 rb.regret_grad_mb,
                                 b_eff,
                                 cfg.regret_gauge_weight * inv_mb * w_mult,
                                 B,
                                 tv_ring.enabled(),
                                 has_league ? (rb.hero_mask + tu * bu) : nullptr},
                                stream
                            );
                            if (use_fork_pair) {
                                launch_v72_fork_scatter_regret_pair(
                                    {fin_q.offsets,
                                     fin_q.legal_count,
                                     rb.chosen_idx + tu * bu,
                                     rb.fork_valid,
                                     rb.fork_alt_idx,
                                     rb.fork_g_a,
                                     rb.fork_g_b,
                                     fout_q.regret_logits,
                                     rb.regret_grad_mb,
                                     rb.regret_metrics2,
                                     rb.fork_src_lane,
                                     rb.fork_src_t,
                                     num_forks,
                                     t,
                                     pair2 ? (t + 1) : -1,
                                     B,
                                     cfg.regret_weight,
                                     cfg.regret_huber_delta,
                                     num_mb_critic,
                                     tv_ring.enabled()},
                                    stream
                                );
                            }
                        }

                        V72LossTargets qtgt{};
                        qtgt.q_targets = pure_vhead_ro_step ? nullptr : rb.q_tgt_mb;
                        qtgt.q_mask = pure_vhead_ro_step ? nullptr : rb.q_mask_mb;
                        qtgt.q_weight = (cfg.q_mse_weight <= 0.0F)
                            ? 0.0F
                            : ((cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_mb) : inv_mb) * w_mult *
                               eff_ro_w);
                        qtgt.q_huber_delta = cfg.q_huber_delta;
                        qtgt.q_rank4_soft_targets =
                            (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rb.q_rk4_tgt_mb : nullptr;
                        qtgt.q_rank4_mask =
                            (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rb.q_rk4_mask_mb : nullptr;
                        qtgt.q_rank4_weight = cfg.dist_q_rank4
                            ? (cfg.q_rk4_weight * inv_mb * w_mult * eff_ro_w)
                            : 0.0F;
                        qtgt.q_rank4_opp_soft_targets =
                            qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr;
                        qtgt.q_rank4_opp_mask = qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr;
                        qtgt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                        qtgt.q_pair_grad_in = use_fork_pair ? rb.q_pair_grad_mb : nullptr;
                        qtgt.regret_grad_in = (regret_active && fout_q.regret_logits != nullptr)
                            ? rb.regret_grad_mb
                            : nullptr;
                        const float q_rk4_w = std::max(cfg.rank4_weight, 1.0F);
                        qtgt.rank4_soft_targets = rb.rank4_soft_tgt + tu * bu * 16U;
                        qtgt.rank4_weight = q_rk4_w * inv_mb * w_mult * eff_ro_w;
                        qtgt.hlgauss_targets = rb.hlgauss_tgt + tu * bu;
                        qtgt.hlgauss_mask = rb.hlgauss_mask + tu * bu;
                        qtgt.hlgauss_weight = cfg.hlgauss_weight * inv_mb * w_mult * eff_ro_w;
                        if constexpr (requires { qtgt.q_lane_lambda_opt; }) {
                            qtgt.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                            qtgt.q_utility_mode = cfg.utility_mode;
                        }
                        v72_model_backward_and_loss(
                            privq,
                            ws_privq,
                            fin_q,
                            qtgt,
                            rb.critic_loss7,
                            stream
                        );
                        idx += pair2 ? 2 : 1;
                    }
                }
                // G1-TV-CAD: run TV passes 1x/gen by default, or every critic mb when tv_every_mb
                if (run_tv_here) {
                    ++tv_opt_steps_total;
                    ++tv_mb_runs_this_gen;
                    const bool pure_vhead_tv_step =
                        (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F && !qboost4_active);
                    for (int tp = 0; tp < cfg.tv_critic_passes; ++tp) {
                        ++rng_tick;
                        RlTvGatherArgs ga{};
                        ga.ring_tok_priv = tv_ring.ring_tok_priv;
                        ga.ring_events = tv_ring.ring_events;
                        ga.ring_event_lens = tv_ring.ring_event_lens;
                        ga.ring_desc16 = tv_ring.ring_desc16;
                        ga.ring_rank4_rel = tv_ring.ring_rank4_rel;
                        ga.ring_hero_u = tv_ring.ring_hero_u;
                        ga.ring_lambda = tv_ring.ring_lambda;
                        ga.out_tok_priv = tv_ring.mb_tok_priv;
                        ga.out_events = tv_ring.mb_events;
                        ga.out_event_lens = tv_ring.mb_event_lens;
                        ga.out_desc16 = tv_ring.mb_desc16;
                        ga.out_offsets = tv_ring.mb_offsets;
                        ga.out_lc = tv_ring.mb_lc;
                        ga.out_rank4_hard = tv_ring.mb_rank4_hard;
                        ga.out_q_tgt = tv_ring.mb_q_tgt;
                        ga.out_q_mask = tv_ring.mb_q_mask;
                        ga.out_q_rk4_soft = tv_ring.mb_q_rk4_soft;
                        ga.out_q_rk4_opp_soft = qboost4_active ? rb.tv_q_rk4_opp_mb : nullptr;
                        ga.out_lambda = tv_ring.mb_lambda;
                        ga.batch_tv = tv_ring.batch_tv;
                        ga.filled_verified = gen_tv_ring_fill;
                        ga.ring_cap = tv_ring.cap;
                        ga.default_lambda = cfg.uma_lambda;
                        ga.rng_seed = cfg.seed;
                        ga.rng_step = rng_tick;
                        ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, 0, 0);
                        launch_v72_tv_gather_minibatch_v73(
                            ga,
                            tv_ring.gather_v73_ext(false),
                            stream
                        );
                        V72ForwardInput fin_tv{};
                        fin_tv.batch = tv_ring.batch_tv;
                        fin_tv.total_cands = pure_vhead_tv_step ? 0 : tv_ring.batch_tv;
                        fin_tv.tokens_bf16 = reinterpret_cast<const Bf16*>(tv_ring.mb_tok_priv);
                        if (tv_ring.mb_tok_ext != nullptr) {
                            fin_tv.tok_ext_bf16 = reinterpret_cast<const Bf16*>(tv_ring.mb_tok_ext);
                        }
                        if (!pure_vhead_tv_step && tv_ring.mb_cand_feat16 != nullptr) {
                            fin_tv.cand_feat_bf16 =
                                reinterpret_cast<const Bf16*>(tv_ring.mb_cand_feat16);
                        }
                        fin_tv.desc_i8 = pure_vhead_tv_step ? nullptr : tv_ring.mb_desc16;
                        fin_tv.offsets = pure_vhead_tv_step ? nullptr : tv_ring.mb_offsets;
                        fin_tv.legal_count = pure_vhead_tv_step ? nullptr : tv_ring.mb_lc;
                        fin_tv.events_u32 = qcfg.enable_event_gru ? tv_ring.mb_events : nullptr;
                        fin_tv.event_lens = qcfg.enable_event_gru ? tv_ring.mb_event_lens : nullptr;
                        fin_tv.event_seq_len = qcfg.enable_event_gru ? tv_ring.max_events : 0;
                        fin_tv.event_stride = qcfg.enable_event_gru ? tv_ring.max_events : 0;
                        fin_tv.q_payoff = payoff_vec;
                        if constexpr (requires { fin_tv.q_lane_lambda_opt; }) {
                            fin_tv.q_lane_lambda_opt =
                                cfg.multi_lambda ? tv_ring.mb_lambda : nullptr;
                            fin_tv.q_utility_mode = cfg.utility_mode;
                        }
                        V72ForwardOutput fout_tv{};
                        v72_model_forward(privq, ws_privq, fin_tv, fout_tv, true, stream);

                        V72LossTargets qtgt_tv{};
                        qtgt_tv.q_targets = pure_vhead_tv_step ? nullptr : tv_ring.mb_q_tgt;
                        qtgt_tv.q_mask = pure_vhead_tv_step ? nullptr : tv_ring.mb_q_mask;
                        qtgt_tv.q_weight = (cfg.q_mse_weight <= 0.0F)
                            ? 0.0F
                            : ((cfg.dist_q_rank4 ? cfg.q_mse_weight : 1.0F) * tv_scale);
                        qtgt_tv.q_huber_delta = cfg.q_huber_delta;
                        qtgt_tv.q_rank4_soft_targets = (cfg.dist_q_rank4 && !pure_vhead_tv_step)
                            ? tv_ring.mb_q_rk4_soft
                            : nullptr;
                        qtgt_tv.q_rank4_mask =
                            (cfg.dist_q_rank4 && !pure_vhead_tv_step) ? tv_ring.mb_q_mask : nullptr;
                        qtgt_tv.q_rank4_weight =
                            cfg.dist_q_rank4 ? (cfg.q_rk4_weight * tv_scale) : 0.0F;
                        qtgt_tv.q_rank4_opp_soft_targets =
                            qboost4_active ? rb.tv_q_rk4_opp_mb : nullptr;
                        qtgt_tv.q_rank4_opp_mask = qboost4_active ? tv_ring.mb_q_mask : nullptr;
                        qtgt_tv.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                        qtgt_tv.rank4_targets = tv_ring.mb_rank4_hard;
                        qtgt_tv.rank4_weight = tv_rk4_base * tv_scale;
                        qtgt_tv.hlgauss_weight = 0.0F;
                        if constexpr (requires { qtgt_tv.q_lane_lambda_opt; }) {
                            qtgt_tv.q_lane_lambda_opt =
                                cfg.multi_lambda ? tv_ring.mb_lambda : nullptr;
                            qtgt_tv.q_utility_mode = cfg.utility_mode;
                        }
                        v72_model_backward_and_loss(
                            privq,
                            ws_privq,
                            fin_tv,
                            qtgt_tv,
                            tv_ring.mb_loss7,
                            stream
                        );
                    }
                }
                ++privq_opt_step;
                if (cfg.use_muon) {
                    V72OptConfig ocfg{};
                    ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                    ocfg.lr_adamw = cur_critic_lr;
                    ocfg.muon_wd = (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                    ocfg.adam_wd = cfg.critic_wd;
                    ocfg.max_grad_norm = cfg.max_grad_norm;
                    ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                    ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                    ocfg.step_idx = privq_opt_step;
                    apply_muon_recipe_cfg(cfg, ocfg);
                    v72_model_optimizer_step(privq, opt_privq_muon, ws_privq, ocfg, stream);
                } else {
                    const bool use_q_l2i =
                        (cfg.critic_l2_init_wd > 0.0F && privq.init_f32 != nullptr);
                    rl_adam_step_model(
                        privq,
                        opt_privq,
                        use_q_l2i ? privq.init_f32 : nullptr,
                        cur_critic_lr,
                        use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                        cfg.max_grad_norm,
                        privq_opt_step,
                        stream,
                        cfg.adam_beta2,
                        cfg.cautious_adamw,
                        cfg.cautious_wd
                    );
                }
                if (qcfg.enable_s3_equiv) {
                    v72_project_s3_equiv(privq, stream);
                }
            }
        }
        // Optional Asymmetric PrivQCritic Shuffled Replay Passes (Miai C / arXiv:2605.19235)
        if (replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0) {
            const int ft = replay_ring.filled_ticks();
            const int r_mb =
                std::max(1, std::min(ft, std::max(1, std::min(T, cfg.minibatch_steps))));
            const bool rr_pack2 =
                use_gh200 && pack2_enabled && ((ft & 1) == 0) && ((r_mb & 1) == 0);
            const int n_units = rr_pack2 ? (ft >> 1) : ft;
            const int u_mb = rr_pack2 ? (r_mb >> 1) : r_mb;
            std::vector<int> perm(static_cast<Sz>(n_units));
            std::iota(perm.begin(), perm.end(), 0);
            U64 rrng = cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x517CC1B727220A95ULL));
            detail::V72CriticReplayRing::shuffle_ticks(perm, rrng);
            int cursor = 0;
            const Sz bu = static_cast<Sz>(B);
            const Sz ccu = static_cast<Sz>(rb.cap_cands);
            const float q_rk4_w = std::max(cfg.rank4_weight, 1.0F);
            for (int rp = 0; rp < cfg.critic_replay_passes; ++rp) {
                if (cursor + u_mb > n_units) {
                    detail::V72CriticReplayRing::shuffle_ticks(perm, rrng);
                    cursor = 0;
                }
                const float inv_rmb = 1.0F / static_cast<float>(r_mb);
                privq.zero_grad(stream);
                for (int k = 0; k < u_mb; ++k) {
                    const int unit = perm[static_cast<Sz>(cursor++)];
                    Sz su = static_cast<Sz>(rr_pack2 ? (unit * 2) : unit);
                    int tc0 = replay_ring.tc_slot[su];
                    const int tc1 = rr_pack2 ? replay_ring.tc_slot[su + 1U] : 0;
                    const bool pair2 =
                        rr_pack2 && (tc0 > 0) && (tc1 > 0) && (tc0 + tc1 <= 2 * cap_cands);
                    if (!pair2 && tc0 <= 0) {
                        if (rr_pack2 && tc1 > 0) {
                            su += 1U;
                            tc0 = tc1;
                        } else {
                            continue;
                        }
                    }
                    const bool pure_vhead_rr_step =
                        (cfg.dist_q_rank4 && cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                         !qboost4_active);
                    const int b_eff = pair2 ? (2 * B) : B;
                    const int tc_eff = pair2 ? (tc0 + tc1) : tc0;
                    const float w_mult = pair2 ? 2.0F : 1.0F;
                    const std::int8_t* desc_ptr = replay_ring.desc_compact + su * ccu * 16U;
                    const U32* off_ptr = replay_ring.offsets + su * bu;
                    const std::uint16_t* cf_ptr =
                        (qcfg.is_v73_wire() && replay_ring.cand_feat != nullptr)
                        ? (replay_ring.cand_feat + su * ccu * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr;
                    if (pair2 && !pure_vhead_rr_step) {
                        const U32 u_tc0 = static_cast<U32>(tc0);
                        const U32 u_tc1 = static_cast<U32>(replay_ring.tc_slot[su + 1U]);
                        pack_pair_offsets(
                            B,
                            u_tc0,
                            replay_ring.offsets + su * bu,
                            replay_ring.offsets + (su + 1U) * bu,
                            rb.pack_offsets
                        );
                        pack_pair_cands(
                            u_tc0,
                            u_tc1,
                            replay_ring.desc_compact + su * ccu * 16U,
                            replay_ring.desc_compact + (su + 1U) * ccu * 16U,
                            rb.pack_desc,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr
                        );
                        if (qcfg.is_v73_wire() && replay_ring.cand_feat != nullptr &&
                            rb.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat,
                                   replay_ring.cand_feat + su * ccu * kCfCols,
                                   static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl rr pack cf0");
                            ck(cudaMemcpyAsync(
                                   rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                   replay_ring.cand_feat + (su + 1U) * ccu * kCfCols,
                                   static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream
                               ),
                               "rl rr pack cf1");
                            cf_ptr = rb.pack_cand_feat;
                        }
                        desc_ptr = rb.pack_desc;
                        off_ptr = rb.pack_offsets;
                    }
                    const int max_ev = pair2
                        ? std::max(replay_ring.ev_slot[su], replay_ring.ev_slot[su + 1U])
                        : replay_ring.ev_slot[su];
                    V72ForwardInput fin_q{};
                    fin_q.batch = b_eff;
                    fin_q.total_cands = pure_vhead_rr_step ? 0 : tc_eff;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        replay_ring.tok_priv + su * bu * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire() && replay_ring.tok_ext != nullptr) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            replay_ring.tok_ext +
                            su * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 =
                            pure_vhead_rr_step ? nullptr : reinterpret_cast<const Bf16*>(cf_ptr);
                    }
                    fin_q.desc_i8 = pure_vhead_rr_step ? nullptr : desc_ptr;
                    fin_q.offsets = pure_vhead_rr_step ? nullptr : off_ptr;
                    fin_q.legal_count = pure_vhead_rr_step ? nullptr : (replay_ring.lc + su * bu);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (replay_ring.events_u32 +
                           su * bu * static_cast<Sz>(replay_ring.max_events))
                        : nullptr;
                    fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0)
                        ? (replay_ring.event_lens + su * bu)
                        : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? replay_ring.max_events : 0;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(privq, ws_privq, fin_q, fout_q, true, stream);
                    if (!pure_vhead_rr_step) {
                        if (!gh200_skip_q_tgt_memset) {
                            ck(cudaMemsetAsync(
                                   rb.q_tgt_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   stream
                               ),
                               "rr zqt");
                        }
                        ck(cudaMemsetAsync(rb.q_mask_mb, 0, static_cast<Sz>(tc_eff) * 4U, stream),
                           "rr zqm");
                        if (cfg.dist_q_rank4) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rb.q_rk4_tgt_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 16U,
                                       stream
                                   ),
                                   "rr zqr");
                            }
                            ck(cudaMemsetAsync(
                                   rb.q_rk4_mask_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   stream
                               ),
                               "rr zqrm");
                            if (qboost4_active) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rb.q_rk4_opp_tgt_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 48U,
                                           stream
                                       ),
                                       "rr zqro");
                                }
                                ck(cudaMemsetAsync(
                                       rb.q_rk4_opp_mask_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       stream
                                   ),
                                   "rr zqrom");
                            }
                        }
                        launch_v72_scatter_chosen_q_targets(
                            b_eff,
                            {fin_q.offsets,
                             fin_q.legal_count,
                             replay_ring.chosen_idx + su * bu,
                             replay_ring.ret + su * bu,
                             rb.q_tgt_mb,
                             rb.q_mask_mb,
                             cfg.dist_q_rank4 ? (replay_ring.rank4_soft_tgt + su * bu * 16U)
                                              : nullptr,
                             cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                             cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                             qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr,
                             qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr,
                             B,
                             tv_ring.enabled()},
                            stream
                        );
                    }
                    V72LossTargets qtgt{};
                    qtgt.q_targets = pure_vhead_rr_step ? nullptr : rb.q_tgt_mb;
                    qtgt.q_mask = pure_vhead_rr_step ? nullptr : rb.q_mask_mb;
                    qtgt.q_weight =
                        (cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_rmb) : inv_rmb) * w_mult;
                    qtgt.q_huber_delta = cfg.q_huber_delta;
                    qtgt.q_rank4_soft_targets =
                        (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rb.q_rk4_tgt_mb : nullptr;
                    qtgt.q_rank4_mask =
                        (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rb.q_rk4_mask_mb : nullptr;
                    qtgt.q_rank4_weight =
                        cfg.dist_q_rank4 ? (cfg.q_rk4_weight * inv_rmb * w_mult) : 0.0F;
                    qtgt.q_rank4_opp_soft_targets = qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr;
                    qtgt.q_rank4_opp_mask = qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr;
                    qtgt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                    qtgt.rank4_soft_targets = replay_ring.rank4_soft_tgt + su * bu * 16U;
                    qtgt.rank4_weight = q_rk4_w * inv_rmb * w_mult;
                    qtgt.hlgauss_targets = replay_ring.hlgauss_tgt + su * bu;
                    qtgt.hlgauss_mask = replay_ring.hlgauss_mask + su * bu;
                    qtgt.hlgauss_weight = cfg.hlgauss_weight * inv_rmb * w_mult;
                    if constexpr (requires { qtgt.q_lane_lambda_opt; }) {
                        qtgt.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                        qtgt.q_utility_mode = cfg.utility_mode;
                    }
                    v72_model_backward_and_loss(
                        privq,
                        ws_privq,
                        fin_q,
                        qtgt,
                        rb.replay_loss7,
                        stream
                    );
                }
                ++privq_opt_step;
                if (cfg.use_muon) {
                    V72OptConfig ocfg{};
                    ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                    ocfg.lr_adamw = cur_critic_lr;
                    ocfg.muon_wd = (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                    ocfg.adam_wd = cfg.critic_wd;
                    ocfg.max_grad_norm = cfg.max_grad_norm;
                    ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                    ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                    ocfg.step_idx = privq_opt_step;
                    apply_muon_recipe_cfg(cfg, ocfg);
                    v72_model_optimizer_step(privq, opt_privq_muon, ws_privq, ocfg, stream);
                } else {
                    const bool use_q_l2i =
                        (cfg.critic_l2_init_wd > 0.0F && privq.init_f32 != nullptr);
                    rl_adam_step_model(
                        privq,
                        opt_privq,
                        use_q_l2i ? privq.init_f32 : nullptr,
                        cur_critic_lr,
                        use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                        cfg.max_grad_norm,
                        privq_opt_step,
                        stream,
                        cfg.adam_beta2,
                        cfg.cautious_adamw,
                        cfg.cautious_wd
                    );
                }
                if (qcfg.enable_s3_equiv) {
                    v72_project_s3_equiv(privq, stream);
                }
            }
        }

        const bool replay_ran_this_gen =
            (replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0);

        // Read co-accumulated G1-TV zero-bootstrap critic losses (unit-matched to q_mse/rank4_ce)
        bool gh200_tv_loss_queued = false;
        if (tv_active_this_gen) {
            if (use_gh200) {
                if (want_log) {
                    ck(cudaMemcpyAsync(
                           gh_sync.h_tv_loss_pin,
                           tv_ring.mb_loss7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 tv d2h loss7");
                    gh200_tv_loss_queued = true;
                }
            } else {
                float h_tv_loss[7]{};
                ck(cudaMemcpyAsync(
                       h_tv_loss,
                       tv_ring.mb_loss7,
                       7U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "tv d2h loss7");
                ck(cudaStreamSynchronize(stream), "tv loss sync");
                const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                    static_cast<float>(std::max(1, tv_mb_runs_this_gen));
                const float tv_mse_raw = cfg.dist_q_rank4 ? h_tv_loss[5] : h_tv_loss[1];
                const float tv_mse_div =
                    tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
                gen_tv_q_loss_total = h_tv_loss[1] / tv_norm;
                gen_tv_q_mse = tv_mse_raw / tv_mse_div;
                gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                    ? (h_tv_loss[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                    : 0.0F;
                gen_tv_rk4_ce = h_tv_loss[2] / (tv_norm * tv_rk4_base);
                summary.last_tv_q_mse = gen_tv_q_mse;
                summary.last_tv_rk4_ce = gen_tv_rk4_ce;
            }
        }
        const double critic_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cr0)
                .count();

        // Update EMA weights & sync KL reference (continuous EMA or NashPG periodic hard snapshot)
        if (!critic_only && do_opt_step) {
            actor.update_ema(cur_ema_beta, stream);
            if (actor_eval_ema.ptr != nullptr) {
                launch_v72_ema_update_f32(
                    actor.total_numel,
                    actor.master_f32,
                    actor_eval_ema.ptr,
                    cfg.eval_ema_beta,
                    stream
                );
            }
            if (cfg.enable_edm2_ema && actor_edm2_0.ptr != nullptr && actor_edm2_1.ptr != nullptr) {
                ++edm2_step;
                const float edm2_b0 = edm2_power_ema_beta_rl(edm2_step, edm2_gamma0);
                const float edm2_b1 = edm2_power_ema_beta_rl(edm2_step, edm2_gamma1);
                launch_v72_ema_update_f32(
                    actor.total_numel,
                    actor.master_f32,
                    actor_edm2_0.ptr,
                    edm2_b0,
                    stream
                );
                launch_v72_ema_update_f32(
                    actor.total_numel,
                    actor.master_f32,
                    actor_edm2_1.ptr,
                    edm2_b1,
                    stream
                );
            }
            // Sync on the first RL actor step (rl_gen == 1 / win_start_rl == 1) so
            // ref_reset_every > 1 never freezes the KL reference at gen-0 random noise.
            if (cfg.ref_reset_every <= 0 || rl_gen == 1 || win_start_rl == 1 ||
                (rl_gen % cfg.ref_reset_every) == 0) {
                sync_eval_clone_from_ema(actor, actor_ema, stream);
            }
        }
        const float eff_privq_ema =
            critic_only ? std::min(cfg.privq_ema_beta, 0.90F) : cfg.privq_ema_beta;
        privq.update_ema(eff_privq_ema, stream);
        sync_eval_clone_from_ema(privq, privq_ema, stream);
        if (want_log) {
            ck(cudaMemsetAsync(rb.ema_rel_diff2, 0, 2U * sizeof(double), stream), "zero ema_rd2");
            launch_v72_param_rel_diff2(
                actor.total_numel,
                actor.master_f32,
                actor.ema_f32,
                rb.ema_rel_diff2,
                stream
            );
            ck(cudaMemsetAsync(rb.eg_norm_stats3, 0, 3U * sizeof(double), stream), "zero egnorm3");
            if (acfg.enable_event_gru && actor.f32.eg_dw1_w != nullptr &&
                actor.f32.eg_dw2_w != nullptr && actor.f32.eg_gru_wx != nullptr &&
                actor.f32.eg_gru_wh != nullptr) {
                const Sz dw_n =
                    static_cast<Sz>(acfg.event_conv_k) * static_cast<Sz>(acfg.event_dim);
                const Sz gru_n =
                    static_cast<Sz>(acfg.event_dim) * 3U * static_cast<Sz>(acfg.event_dim);
                const Sz max_n = std::max(dw_n, gru_n);
                const unsigned int eg_blks =
                    static_cast<unsigned int>(std::min<Sz>(128U, (max_n + 255U) / 256U));
                if (eg_blks > 0U) {
                    v72_rl_event_gru_norm_kernel<<<eg_blks, 256U, 0U, stream>>>(
                        {actor.f32.eg_dw1_w,
                         actor.f32.eg_dw2_w,
                         actor.f32.eg_gru_wx,
                         actor.f32.eg_gru_wh,
                         rb.eg_norm_stats3,
                         dw_n,
                         gru_n}
                    );
                    ck(cudaGetLastError(), "rl event_gru_norm");
                }
            }
        }
        summary.gens_done = gen;

        if (vr2_active) {
            ck(cudaEventSynchronize(rb.aivat_gram_ev), "rl sync vr2 gram");
            if (!has_aivat_gram) {
                for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                    ema_aivat_gram[i] = rb.h_aivat_gram_pinned[i];
                }
                has_aivat_gram = true;
            } else {
                for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                    ema_aivat_gram[i] = 0.85 * ema_aivat_gram[i] + 0.15 * rb.h_aivat_gram_pinned[i];
                }
            }
            last_aivat_w_l2 = v72_solve_vr2_ridge_corr(
                ema_aivat_gram,
                kV72Vr2RidgeDim,
                rb.h_aivat_w_pinned,
                4.0F,
                0.002
            );
            if (cfg.imag_deal_m > 0 &&
                ema_aivat_gram[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <=
                    1.0e-12) {
                rb.h_aivat_w_pinned[kV72AivatChannels] = init_w_ch20;
            }
            ck(cudaMemcpyAsync(
                   rb.aivat_w_lag,
                   rb.h_aivat_w_pinned,
                   static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "rl h2d vr2 w");
            summary.last_aivat_w_l2 = last_aivat_w_l2;
        }
        if (use_gh200 && gh200_ep0_pending) {
            ck(cudaEventSynchronize(gh_sync.ep0_ev), "gh200 sync ep0 kl");
            const float n_act = std::max(1.0F, gh_sync.h_ep0_pin[4]);
            gen_ep0_kl = gh_sync.h_ep0_pin[3] / n_act;
            summary.max_ep0_init_kl = std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
            gh200_ep0_pending = false;
        }
        if (want_log && tv_ring.enabled() && gen_tv_calib_fill > 0) {
            ++rng_tick;
            const bool pure_vhead_tv = (cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F);
            gen_tv_unif = detail::v72_eval_tv_uniform_ema(
                tv_ring,
                privq_ema,
                ws_privq,
                payoff_vec,
                gen_tv_calib_fill,
                cfg.seed,
                rng_tick,
                make_v72_rng_stream(V72RngDomain::TvGather, 0, 1),
                stream,
                cfg.multi_lambda,
                cfg.utility_mode,
                cfg.uma_lambda,
                pure_vhead_tv
            );
            summary.last_tv_unif_q_mse = gen_tv_unif.q_mse;
            summary.last_tv_unif_rk4_ce = gen_tv_unif.rk4_ce;
            summary.last_tv_unif_n = gen_tv_unif.count;
        }
        if (want_log) {
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 8,
                   rb.critic_loss7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h crloss");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 26,
                   privq_gn_base + 4,
                   4U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h cgn4");
            ck(cudaMemcpyAsync(
                   rb.h_metrics_pinned + 39,
                   rb.replay_loss7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h rplloss");
            ck(cudaMemcpyAsync(
                   rb.h_diag_f64_pinned,
                   rb.critic_ev_stats6,
                   6U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h cev6");
            ck(cudaMemcpyAsync(
                   rb.h_diag_f64_pinned + 6,
                   rb.ema_rel_diff2,
                   2U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h emard2");
            ck(cudaMemcpyAsync(
                   rb.h_diag_f64_pinned + 8,
                   rb.stage_critic_ev15,
                   15U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h scev15");
            ck(cudaMemcpyAsync(
                   rb.h_diag_f64_pinned + 23,
                   rb.cat_ent_stats8,
                   8U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h cent8");
            ck(cudaMemcpyAsync(
                   rb.h_diag_f64_pinned + 31,
                   rb.eg_norm_stats3,
                   3U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h egnorm3");
            ck(cudaMemcpyAsync(
                   rb.h_sd_pinned + 1,
                   rb.style_stats7,
                   7U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h style7");
            ck(cudaMemcpyAsync(
                   rb.h_sd_pinned + 8,
                   rb.game_stats4,
                   4U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h game4");
            ck(cudaMemsetAsync(rb.game_stats4, 0, 4U * sizeof(U32), stream), "zero game4");
            ck(cudaMemcpyAsync(
                   rb.h_sd_pinned + 13,
                   privq_nf_ptr,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h cnf");
            reset_nonfinite_accum(opt_actor_muon, opt_actor);
            reset_nonfinite_accum(opt_privq_muon, opt_privq);
            ck(cudaStreamSynchronize(stream), "sync rl log");
            if (use_gh200 && gh200_tv_loss_queued) {
                const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                    static_cast<float>(std::max(1, tv_mb_runs_this_gen));
                const float tv_mse_raw =
                    cfg.dist_q_rank4 ? gh_sync.h_tv_loss_pin[5] : gh_sync.h_tv_loss_pin[1];
                const float tv_mse_div =
                    tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
                gen_tv_q_loss_total = gh_sync.h_tv_loss_pin[1] / tv_norm;
                gen_tv_q_mse = tv_mse_raw / tv_mse_div;
                gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                    ? (gh_sync.h_tv_loss_pin[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                    : 0.0F;
                gen_tv_rk4_ce = gh_sync.h_tv_loss_pin[2] / (tv_norm * tv_rk4_base);
                summary.last_tv_q_mse = gen_tv_q_mse;
                summary.last_tv_rk4_ce = gen_tv_rk4_ce;
            }
            const double gen_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
                    .count();
            const float gen_ms_p95 = rolling_p95(win_gen_ms, static_cast<float>(gen_ms));
            const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
            gen_kl_ema = critic_only ? 0.0F : (rb.h_metrics_pinned[0] / n_act);
            gen_kl_bc = (critic_only || !want_bc_fwd) ? 0.0F : (rb.h_metrics_pinned[1] / n_act);
            gen_ent = critic_only ? 0.0F : (rb.h_metrics_pinned[2] / n_act);
            gen_approx_kl = critic_only ? 0.0F : (rb.h_metrics_pinned[3] / n_act);
            const float all_act_loss = critic_only ? 0.0F : (rb.h_metrics_pinned[6] / act_div);
            const float dapo_loss = critic_only ? 0.0F : (rb.h_metrics_pinned[7] / act_div);
            const float pd_n = std::max(1.0F, rb.h_metrics_pinned[17]);
            const float clip_frac = critic_only ? 0.0F : (rb.h_metrics_pinned[15] / pd_n);
            const float dual_clip_frac = critic_only ? 0.0F : (rb.h_metrics_pinned[16] / pd_n);
            const float adv_mean = critic_only ? 0.0F : (rb.h_metrics_pinned[18] / pd_n);
            const float adv_var = critic_only
                ? 0.0F
                : std::max(0.0F, (rb.h_metrics_pinned[19] / pd_n) - adv_mean * adv_mean);
            const float adv_std = std::sqrt(adv_var);
            const float ratio_dev_mean = critic_only ? 0.0F : (rb.h_metrics_pinned[20] / pd_n);
            const bool actor_stepped = (!critic_only && do_opt_step);
            const float actor_gn =
                actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 0])) : 0.0F;
            const float actor_gn_a =
                actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 1])) : 0.0F;
            const float actor_gn_b =
                actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 2])) : 0.0F;
            const float critic_gn = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 0]));
            const float critic_gn_a = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 1]));
            const float critic_gn_b = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 2]));
            const float actor_gn_p95 = rolling_p95(win_agn, actor_gn);
            const float critic_gn_p95 = rolling_p95(win_cgn, critic_gn);
            const float clip_frac_p95 = rolling_p95(win_clip, clip_frac);
            const U32 actor_nf = rb.h_sd_pinned[12];
            const U32 critic_nf = rb.h_sd_pinned[13];
            const U32 nf_gen = actor_nf + critic_nf;
            summary.nonfinite_steps += static_cast<U64>(nf_gen);

            // Live actor auxiliary loss7 telemetry (unit-unweighted per-head averages)
            const float actor_loss_rk4 =
                (!critic_only && !eff_skip_actor_vh && eff_actor_rk4_w > 0.0F)
                ? (rb.h_metrics_pinned[31 + 2] / (act_div * eff_actor_rk4_w))
                : 0.0F;
            const float actor_loss_hlg =
                (!critic_only && !eff_skip_actor_vh && eff_actor_hlg_w > 0.0F)
                ? (rb.h_metrics_pinned[31 + 3] / (act_div * eff_actor_hlg_w))
                : 0.0F;
            const float actor_loss_b1 = (!critic_only && cfg.b1_weight > 0.0F)
                ? (rb.h_metrics_pinned[31 + 4] / (act_div * cfg.b1_weight))
                : 0.0F;
            const float actor_loss_b2a = (!critic_only && cfg.b2_weight > 0.0F)
                ? (rb.h_metrics_pinned[31 + 5] / (act_div * cfg.b2_weight))
                : 0.0F;
            const float actor_loss_b2b = (!critic_only && cfg.b2_weight > 0.0F)
                ? (rb.h_metrics_pinned[31 + 6] / (act_div * cfg.b2_weight))
                : 0.0F;

            // Critic explained variance, bias, and actor-vs-EMA relative L2 distance
            const double cev_cnt = rb.h_diag_f64_pinned[5];
            float critic_ev = 0.0F;
            float critic_bias = 0.0F;
            if (cev_cnt > 1.0) {
                const double mean_y = rb.h_diag_f64_pinned[0] / cev_cnt;
                const double var_y =
                    std::max(0.0, rb.h_diag_f64_pinned[1] / cev_cnt - mean_y * mean_y);
                const double bias_d = rb.h_diag_f64_pinned[3] / cev_cnt;
                const double var_e =
                    std::max(0.0, rb.h_diag_f64_pinned[4] / cev_cnt - bias_d * bias_d);
                critic_bias = static_cast<float>(bias_d);
                critic_ev = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
            }
            const double ema_d2 = std::max(0.0, rb.h_diag_f64_pinned[6]);
            const double ema_w2 = rb.h_diag_f64_pinned[7];
            const float actor_ema_rel_diff =
                (ema_w2 > 1.0e-20) ? static_cast<float>(std::sqrt(ema_d2 / ema_w2)) : 0.0F;
            auto calc_stage_ev_bias =
                [](const double* st5, float& ev_out, float& bias_out) noexcept {
                    const double cnt = st5[4];
                    if (cnt > 1.0) {
                        const double mean_y = st5[0] / cnt;
                        const double var_y = std::max(0.0, st5[1] / cnt - mean_y * mean_y);
                        const double bias_d = st5[2] / cnt;
                        const double var_e = std::max(0.0, st5[3] / cnt - bias_d * bias_d);
                        bias_out = static_cast<float>(bias_d);
                        ev_out = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
                    } else if (cnt > 0.0) {
                        bias_out = static_cast<float>(st5[2] / cnt);
                        ev_out = 0.0F;
                    }
                };
            float critic_ev_east = 0.0F;
            float critic_ev_south = 0.0F;
            float critic_ev_s4 = 0.0F;
            float critic_bias_east = 0.0F;
            float critic_bias_south = 0.0F;
            float critic_bias_s4 = 0.0F;
            calc_stage_ev_bias(rb.h_diag_f64_pinned + 8, critic_ev_east, critic_bias_east);
            calc_stage_ev_bias(rb.h_diag_f64_pinned + 13, critic_ev_south, critic_bias_south);
            calc_stage_ev_bias(rb.h_diag_f64_pinned + 18, critic_ev_s4, critic_bias_s4);
            float ent_cat[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            for (int k = 0; k < 4; ++k) {
                const double ce_cnt = rb.h_diag_f64_pinned[27 + k];
                ent_cat[k] = (ce_cnt > 0.0)
                    ? static_cast<float>(rb.h_diag_f64_pinned[23 + k] / ce_cnt)
                    : 0.0F;
            }
            const double eg_dw2 = std::max(0.0, rb.h_diag_f64_pinned[31]);
            const double eg_wx2 = std::max(0.0, rb.h_diag_f64_pinned[32]);
            const double eg_wh2 = std::max(0.0, rb.h_diag_f64_pinned[33]);
            const float event_gru_wx_norm = static_cast<float>(std::sqrt(eg_wx2));
            const float event_gru_wh_norm = static_cast<float>(std::sqrt(eg_wh2));
            const float event_gru_norm = static_cast<float>(std::sqrt(eg_dw2 + eg_wx2 + eg_wh2));

            // Exact hero-only playstyle rates (win_chosen & win_legal share identical denominator!)
            const float st_dec = std::max(1.0F, static_cast<float>(rb.h_sd_pinned[1]));
            const float win_ch_rate = static_cast<float>(rb.h_sd_pinned[2]) / st_dec;
            gen_win_legal_rate = static_cast<float>(rb.h_sd_pinned[7]) / st_dec;
            const float win_take_ratio = (rb.h_sd_pinned[7] > 0U)
                ? std::min(
                      1.0F,
                      static_cast<float>(rb.h_sd_pinned[2]) / static_cast<float>(rb.h_sd_pinned[7])
                  )
                : 1.0F;
            const float riichi_ch_rate = static_cast<float>(rb.h_sd_pinned[3]) /
                std::max(1.0F, static_cast<float>(rb.h_sd_pinned[6]));
            const float call_rate = static_cast<float>(rb.h_sd_pinned[4]) /
                std::max(1.0F, static_cast<float>(rb.h_sd_pinned[5]));
            const U32 hanchans_gen = rb.h_sd_pinned[8];
            const U32 kyokus_gen = rb.h_sd_pinned[9];
            hanchans_total += static_cast<U64>(hanchans_gen);
            kyokus_total += static_cast<U64>(kyokus_gen);
            const float dealin_per_kyoku = static_cast<float>(rb.h_sd_pinned[10]) /
                std::max(1.0F, static_cast<float>(kyokus_gen));
            const float tsumo_per_kyoku = static_cast<float>(rb.h_sd_pinned[11]) /
                std::max(1.0F, static_cast<float>(kyokus_gen));

            const float cr_div = static_cast<float>(std::max(1, cfg.critic_epochs * num_mb_critic));
            const float ro_div = cr_div * std::max(eff_ro_w, 1.0e-4F);
            const float q_loss_total =
                skip_ro_critic ? gen_tv_q_loss_total : (rb.h_metrics_pinned[8 + 1] / ro_div);
            const float q_mse_pure = skip_ro_critic
                ? gen_tv_q_mse
                : (cfg.dist_q_rank4 ? (rb.h_metrics_pinned[8 + 5] /
                                       (ro_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                                    : q_loss_total);
            const float q_act_rk4_ce = skip_ro_critic
                ? gen_tv_q_act_rk4_ce
                : (cfg.dist_q_rank4 ? (rb.h_metrics_pinned[8 + 4] /
                                       (ro_div * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                                    : 0.0F);
            const float q_mse = q_mse_pure;
            const float q_rk4_ce = skip_ro_critic
                ? gen_tv_rk4_ce
                : (rb.h_metrics_pinned[8 + 2] / (ro_div * std::max(cfg.rank4_weight, 1.0F)));
            const float q_hlg = skip_ro_critic
                ? 0.0F
                : (rb.h_metrics_pinned[8 + 3] / (ro_div * std::max(cfg.hlgauss_weight, 1.0e-4F)));
            const float rpl_div = static_cast<float>(std::max(1, cfg.critic_replay_passes));
            const float replay_q_mse = replay_ran_this_gen
                ? (cfg.dist_q_rank4 ? (rb.h_metrics_pinned[39 + 5] /
                                       (rpl_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                                    : (rb.h_metrics_pinned[39 + 1] / rpl_div))
                : 0.0F;
            const float replay_rk4_ce = replay_ran_this_gen
                ? (rb.h_metrics_pinned[39 + 2] / (rpl_div * std::max(cfg.rank4_weight, 1.0F)))
                : 0.0F;
            const float replay_hlg = replay_ran_this_gen
                ? (rb.h_metrics_pinned[39 + 3] / (rpl_div * std::max(cfg.hlgauss_weight, 1.0e-4F)))
                : 0.0F;
            summary.actor_opt_steps = static_cast<U64>(actor_opt_step);
            summary.critic_opt_steps = static_cast<U64>(privq_opt_step);
            summary.last_kl_ema = gen_kl_ema;
            summary.last_kl_bc = gen_kl_bc;
            summary.last_entropy = gen_ent;
            summary.last_q_mse = q_mse;
            summary.last_q_mse_pure = q_mse_pure;
            summary.last_q_act_rk4_ce = q_act_rk4_ce;
            summary.last_clip_frac = clip_frac;
            summary.last_actor_grad_norm = actor_gn;
            summary.last_critic_grad_norm = critic_gn;
            summary.last_actor_loss_b1 = actor_loss_b1;
            summary.last_actor_loss_b2a = actor_loss_b2a;
            summary.last_actor_loss_b2b = actor_loss_b2b;
            summary.last_actor_loss_rk4 = actor_loss_rk4;
            summary.last_actor_loss_hlg = actor_loss_hlg;
            summary.last_actor_grad_norm_a = actor_gn_a;
            summary.last_actor_grad_norm_b = actor_gn_b;
            summary.last_critic_grad_norm_a = critic_gn_a;
            summary.last_critic_grad_norm_b = critic_gn_b;
            summary.last_critic_ev = critic_ev;
            summary.last_critic_bias = critic_bias;
            summary.last_actor_ema_rel_diff = actor_ema_rel_diff;
            summary.last_win_take_ratio = win_take_ratio;
            summary.last_critic_ev_east = critic_ev_east;
            summary.last_critic_ev_south = critic_ev_south;
            summary.last_critic_ev_s4 = critic_ev_s4;
            summary.last_critic_bias_east = critic_bias_east;
            summary.last_critic_bias_south = critic_bias_south;
            summary.last_critic_bias_s4 = critic_bias_s4;
            summary.last_ent_disc = ent_cat[0];
            summary.last_ent_riichi = ent_cat[1];
            summary.last_ent_meld = ent_cat[2];
            summary.last_ent_other = ent_cat[3];
            summary.last_event_gru_norm = event_gru_norm;
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            summary.decisions_per_sec =
                (sec > 1.0e-6) ? (static_cast<double>(session_decisions) / sec) : 0.0;

            std::printf(
                "[gen %4d/%d] aq=%.2f ep0_kl=%.2e kl_ema=%.4f ent=%.3f adv=%+.4f clip=%.3f "
                "gn=%.2f/%.2f q_mse=%.4f rk4=%.4f fork_s=%.2f/%.0f%% call=%.1f%% dl=%.2f "
                "sd=%u %.0f dec/s\n",
                gen,
                cfg.gens,
                alpha_q,
                gen_ep0_kl,
                gen_kl_ema,
                gen_ent,
                adv_mean,
                clip_frac,
                actor_gn,
                critic_gn,
                q_mse,
                q_rk4_ce,
                ema_fork_slope,
                100.0F * ema_fork_sign,
                100.0F * call_rate,
                dealin_per_kyoku,
                sd_gen_states,
                summary.decisions_per_sec
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"gen\":" << gen << ",\"decisions\":" << summary.total_decisions
                     << ",\"alpha_q\":" << alpha_q << ",\"gamma\":" << eff_gamma
                     << ",\"gae_lambda\":" << cfg.gae_lambda
                     << ",\"kl_old_beta\":" << cfg.kl_old_beta << ",\"kl_unif\":" << cur_kl_unif
                     << ",\"use_muon\":" << (cfg.use_muon ? "true" : "false")
                     << ",\"dr_cv\":" << (cfg.dr_control_variate ? "true" : "false")
                     << ",\"cstar_discard\":" << cstar_cat[0]
                     << ",\"cstar_riichi\":" << cstar_cat[1] << ",\"cstar_call\":" << cstar_cat[2]
                     << ",\"cstar_other\":" << cstar_cat[3] << ",\"cstar_opp\":" << cstar_opp
                     << ",\"opp_cv_scale\":" << cur_opp_cv_scale << ",\"edm2_step\":" << edm2_step
                     << ",\"reading_w\":" << cur_reading_target_w
                     << ",\"aivat_in_rl\":" << (cfg.aivat_in_rl ? "true" : "false")
                     << ",\"aivat_w_l2\":" << last_aivat_w_l2
                     << ",\"imag_deal_m\":" << cfg.imag_deal_m
                     << ",\"imag_deal_n\":" << gen_imag_deal_n << ",\"utility_mode\":\""
                     << v72_utility_mode_name(cfg.utility_mode)
                     << "\",\"from_scratch\":" << (is_scratch ? "true" : "false")
                     << ",\"ep0_init_kl\":" << gen_ep0_kl << ",\"approx_kl\":" << gen_approx_kl
                     << ",\"kl_ema\":" << gen_kl_ema << ",\"kl_bc\":" << gen_kl_bc
                     << ",\"eff_kl_bc\":" << eff_kl_bc << ",\"entropy\":" << gen_ent
                     << ",\"ent_disc\":" << ent_cat[0] << ",\"ent_riichi\":" << ent_cat[1]
                     << ",\"ent_meld\":" << ent_cat[2] << ",\"ent_other\":" << ent_cat[3]
                     << ",\"ent_scale\":" << cur_ent_scale << ",\"clip_frac\":" << clip_frac
                     << ",\"clip_frac_p95\":" << clip_frac_p95
                     << ",\"dual_clip_frac\":" << dual_clip_frac
                     << ",\"ratio_dev_mean\":" << ratio_dev_mean << ",\"adv_mean\":" << adv_mean
                     << ",\"adv_std\":" << adv_std << ",\"all_act_loss\":" << all_act_loss
                     << ",\"dapo_loss\":" << dapo_loss << ",\"actor_grad_norm\":" << actor_gn
                     << ",\"actor_grad_norm_a\":" << actor_gn_a
                     << ",\"actor_grad_norm_b\":" << actor_gn_b
                     << ",\"actor_grad_norm_p95\":" << actor_gn_p95
                     << ",\"critic_grad_norm\":" << critic_gn
                     << ",\"critic_grad_norm_a\":" << critic_gn_a
                     << ",\"critic_grad_norm_b\":" << critic_gn_b
                     << ",\"critic_grad_norm_p95\":" << critic_gn_p95
                     << ",\"actor/loss_b1\":" << actor_loss_b1
                     << ",\"actor/loss_b2a\":" << actor_loss_b2a
                     << ",\"actor/loss_b2b\":" << actor_loss_b2b
                     << ",\"actor/loss_rk4\":" << actor_loss_rk4
                     << ",\"actor/loss_hlg\":" << actor_loss_hlg << ",\"critic_ev\":" << critic_ev
                     << ",\"critic_ev_east\":" << critic_ev_east
                     << ",\"critic_ev_south\":" << critic_ev_south
                     << ",\"critic_ev_s4\":" << critic_ev_s4 << ",\"critic_bias\":" << critic_bias
                     << ",\"critic_bias_east\":" << critic_bias_east
                     << ",\"critic_bias_south\":" << critic_bias_south
                     << ",\"critic_bias_s4\":" << critic_bias_s4
                     << ",\"actor_ema_rel_diff\":" << actor_ema_rel_diff
                     << ",\"event_gru_norm\":" << event_gru_norm
                     << ",\"event_gru_wx_norm\":" << event_gru_wx_norm
                     << ",\"event_gru_wh_norm\":" << event_gru_wh_norm
                     << ",\"replay_q_mse\":" << replay_q_mse
                     << ",\"replay_rank4_ce\":" << replay_rk4_ce
                     << ",\"replay_hlgauss\":" << replay_hlg << ",\"actor_lr\":" << cur_actor_lr
                     << ",\"critic_lr\":" << cur_critic_lr << ",\"actor_nonfinite\":" << actor_nf
                     << ",\"critic_nonfinite\":" << critic_nf << ",\"nonfinite_steps\":" << nf_gen
                     << ",\"nonfinite_total\":" << summary.nonfinite_steps << ",\"q_mse\":" << q_mse
                     << ",\"q_loss_total\":" << q_loss_total << ",\"q_act_rk4_ce\":" << q_act_rk4_ce
                     << ",\"rank4_ce\":" << q_rk4_ce << ",\"hlgauss\":" << q_hlg
                     << ",\"fork_pairs\":" << summary.fork_pairs_run
                     << ",\"fork_gap_slope\":" << ema_fork_slope
                     << ",\"fork_sign_acc\":" << ema_fork_sign
                     << ",\"strat_fork_sign_acc\":" << ema_strat_fork_sign
                     << ",\"fork_unif_valid\":" << gen_fork_unif_valid
                     << ",\"fork_strat_valid\":" << gen_fork_strat_valid
                     << ",\"valid_forks_per_mdec\":" << gen_valid_forks_per_mdec
                     << ",\"regret_sign_acc\":" << ema_regret_sign
                     << ",\"regret_gap_slope\":" << ema_regret_slope
                     << ",\"regret_strat_sign_acc\":" << ema_regret_strat_sign
                     << ",\"regret_pair_mse\":" << gen_regret_pair_mse
                     << ",\"regret_pool_n\":" << gen_regret_pool.n
                     << ",\"regret_pred_rms\":" << gen_regret_pool.pred_rms
                     << ",\"regret_pool_slope\":" << gen_regret_pool.slope
                     << ",\"regret_pool_slope_se\":" << gen_regret_pool.slope_se
                     << ",\"regret_pool_corr\":" << gen_regret_pool.corr
                     << ",\"regret_pool_sign_acc\":" << gen_regret_pool.sign_acc
                     << ",\"tv_verified_gen\":" << gen_tv_verified
                     << ",\"tv_verified_total\":" << summary.tv_verified_total
                     << ",\"tv_ring_fill\":" << gen_tv_ring_fill
                     << ",\"tv_calib_fill\":" << gen_tv_calib_fill
                     << ",\"tv_pend_overflow\":" << gen_tv_overflow
                     << ",\"tv_q_mse\":" << gen_tv_q_mse << ",\"tv_rk4_ce\":" << gen_tv_rk4_ce
                     << ",\"tv_unif_q_mse\":" << gen_tv_unif.q_mse
                     << ",\"tv_unif_rk4_ce\":" << gen_tv_unif.rk4_ce
                     << ",\"tv_unif_n\":" << gen_tv_unif.count
                     << ",\"tv_active\":" << (tv_active_this_gen ? 1 : 0)
                     << ",\"tv_opt_steps\":" << tv_opt_steps_total
                     << ",\"actor_opt_steps\":" << actor_opt_step
                     << ",\"critic_opt_steps\":" << privq_opt_step
                     << ",\"search_distill_gen_states\":" << sd_gen_states
                     << ",\"search_distill_total_states\":" << summary.search_distill_states
                     << ",\"hanchans_done\":" << hanchans_gen << ",\"kyokus_done\":" << kyokus_gen
                     << ",\"hanchans_total\":" << hanchans_total
                     << ",\"kyokus_total\":" << kyokus_total << ",\"call_rate\":" << call_rate
                     << ",\"riichi_rate\":" << riichi_ch_rate
                     << ",\"win_chosen_rate\":" << win_ch_rate
                     << ",\"win_legal_rate\":" << gen_win_legal_rate
                     << ",\"win_take_ratio\":" << win_take_ratio
                     << ",\"dealin_per_kyoku\":" << dealin_per_kyoku
                     << ",\"tsumo_per_kyoku\":" << tsumo_per_kyoku << ",\"gen_ms\":" << gen_ms
                     << ",\"gen_ms_p95\":" << gen_ms_p95 << ",\"rollout_ms\":" << rollout_ms
                     << ",\"fork_ms\":" << fork_ms << ",\"ppo_ms\":" << ppo_ms
                     << ",\"critic_ms\":" << critic_ms
                     << ",\"decisions_per_sec\":" << summary.decisions_per_sec << "}\n";
                logf.flush();
            }
        }

        auto emit_preempt_flush = [&](int flush_gen) {
            if (last_saved_gen != flush_gen) {
                save_rl_checkpoints(flush_gen);
            }
            summary.preempted = true;
            std::printf(
                "[ppo-v72 preempt] SIGUSR1 received; flushed latest+ema+eval_ema+opt_state at "
                "gen=%d decisions=%llu, exiting cleanly.\n",
                flush_gen,
                static_cast<unsigned long long>(summary.total_decisions)
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"event\":\"preempt_flush\",\"signal\":\"SIGUSR1\",\"gen\":" << flush_gen
                     << ",\"decisions\":" << summary.total_decisions
                     << ",\"actor_opt_steps\":" << actor_opt_step
                     << ",\"critic_opt_steps\":" << privq_opt_step << "}\n";
                logf.flush();
            }
        };
        bool preempted = (g_v72_preempt_requested != 0);
        const bool periodic_save = (cfg.save_every > 0 && (gen % cfg.save_every) == 0);
        if (periodic_save || preempted) {
            save_rl_checkpoints(gen);
        } else if (
            cfg.enable_edm2_ema && cfg.edm2_snap_every > 0 &&
            ((gen % cfg.edm2_snap_every) == 0 || gen == cfg.gens)
        ) {
            save_rl_edm2_step_snaps(gen);
        }
        if (!preempted && g_v72_preempt_requested != 0) {
            preempted = true;
        }
        if (preempted) {
            emit_preempt_flush(gen);
            break;
        }
        if (cfg.eval_every > 0 && (gen % cfg.eval_every) == 0 && gen < cfg.gens) {
            const auto meta_act_eval = make_ckpt_meta(false, true, "ema", 0.0F, gen);
            const auto meta_act_eval_slow = make_ckpt_meta(false, true, "eval_ema", 0.0F, gen);
            const auto meta_prq_eval = make_ckpt_meta(true, true, "privq_ema", 0.0F, gen);
            const bool eval_ok = wait_for_mid_eval_handshake(
                cfg.out_dir,
                gen,
                actor,
                privq,
                actor_eval_ema.ptr,
                meta_act_eval,
                meta_act_eval_slow,
                meta_prq_eval,
                stream,
                t_start
            );
            if (!eval_ok) {
                emit_preempt_flush(gen);
                break;
            }
        }
    }

    summary.actor_opt_steps = static_cast<U64>(actor_opt_step);
    summary.critic_opt_steps = static_cast<U64>(privq_opt_step);
    if (!summary.preempted && last_saved_gen != summary.gens_done) {
        save_rl_checkpoints(summary.gens_done);
    }
    return summary;
}

}  // namespace hydra3::v72
