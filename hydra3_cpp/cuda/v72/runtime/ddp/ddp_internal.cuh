#pragma once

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
#include <exception>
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

#include "../v72_critic_replay.cuh"
#include "../v72_terminal_critic.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72 {
bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out);
}

namespace hydra3::v72::ddp {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;

void ck(cudaError_t err, const char* msg);

extern volatile std::sig_atomic_t g_v72_ddp_preempt_requested;
extern "C" void handle_v72_ddp_sigusr1(int) noexcept;

struct ScopedDdpSigusr1Guard {
    struct sigaction prev_sa{};
    bool installed = false;

    ScopedDdpSigusr1Guard() noexcept {
        g_v72_ddp_preempt_requested = 0;
        struct sigaction sa{};
        sa.sa_handler = &handle_v72_ddp_sigusr1;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        if (::sigaction(SIGUSR1, &sa, &prev_sa) == 0) {
            installed = true;
        }
    }

    ScopedDdpSigusr1Guard(const ScopedDdpSigusr1Guard&) = delete;
    ScopedDdpSigusr1Guard& operator=(const ScopedDdpSigusr1Guard&) = delete;

    ~ScopedDdpSigusr1Guard() noexcept {
        if (installed) {
            static_cast<void>(::sigaction(SIGUSR1, &prev_sa, nullptr));
            installed = false;
        }
        g_v72_ddp_preempt_requested = 0;
    }
};

struct DdpPosixFdGuard {
    int fd = -1;

    DdpPosixFdGuard() = default;

    explicit DdpPosixFdGuard(int f) noexcept : fd(f) {}

    DdpPosixFdGuard(const DdpPosixFdGuard&) = delete;
    DdpPosixFdGuard& operator=(const DdpPosixFdGuard&) = delete;

    ~DdpPosixFdGuard() {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
            fd = -1;
        }
    }
};

void ddp_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path);
std::string resolve_ddp_critic_arch_name(const V72RlConfig& cfg);

constexpr char kDdpOptStateMagic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
constexpr U32 kDdpOptStateVersion = 2U;
constexpr U32 kDdpOptFlagMuon = 1U;
constexpr U32 kDdpOptFlagActorGpaZ = 2U;

struct DdpOptStateHeader {
    char magic[8] = {'H', '3', 'V', '7', '2', 'O', 'P', 'T'};
    U32 version = kDdpOptStateVersion;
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

static_assert(sizeof(DdpOptStateHeader) == 96U, "DdpOptStateHeader must match 96-byte v72 schema");

struct DdpOptPtrs {
    float* am = nullptr;
    float* av = nullptr;
    float* qm = nullptr;
    float* qv = nullptr;
    V72OptState* a_muon = nullptr;
    V72OptState* q_muon = nullptr;
    float* actor_gpa_z = nullptr;
};

struct EvalEmaSaveGuardDdp {
    V72ModelParams& actor;
    float* saved_ema = nullptr;

    EvalEmaSaveGuardDdp(V72ModelParams& a, float* eval_ema_f32) noexcept : actor(a) {
        if (eval_ema_f32 != nullptr) {
            saved_ema = actor.ema_f32;
            actor.ema_f32 = eval_ema_f32;
        }
    }

    EvalEmaSaveGuardDdp(const EvalEmaSaveGuardDdp&) = delete;
    EvalEmaSaveGuardDdp& operator=(const EvalEmaSaveGuardDdp&) = delete;

    ~EvalEmaSaveGuardDdp() noexcept {
        if (saved_ema != nullptr) {
            actor.ema_f32 = saved_ema;
        }
    }
};

void save_v72_ddp_opt_state(
    const std::string& path,
    bool use_muon,
    int cur_gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const DdpOptPtrs& opt
);
DdpOptStateHeader load_v72_ddp_opt_state(
    const std::string& path,
    bool use_muon,
    int expected_start_gen,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const DdpOptPtrs& opt
);
void write_v72_ddp_checkpoint_meta_atomic(
    const std::string& path,
    int gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    bool use_muon,
    bool from_scratch,
    int edm2_step = 0
);
void prune_ddp_edm2_step_snaps(
    const std::string& out_dir,
    const std::string& edm2_key,
    int max_snaps
);
bool wait_for_ddp_mid_eval_handshake(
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
);

V72ModelConfig make_ddp_rl_actor_cfg(const V72RlConfig& cfg);
V72ModelConfig make_ddp_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg);
V72ModelConfig make_distill_cfg_ddp(const V72DistillConfig& d);
float v73_new_layer_lr_mult_for_gen_ddp(int gen, float base_mult, int warmup_gens = 320) noexcept;
void update_tether_eb_cstar_ddp(
    const double sum_num[4],
    const double sum_den[4],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept;
int compute_imag_cap_ddp(int games, int horizon);
int pick_imag_pad_batch_ddp(int chunk, int chunk_max, int avail_rows) noexcept;
float cosine_lr_ddp(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac = 0.0F
) noexcept;
float ent_scale_ddp(float start_s, float end_s, int step, int total) noexcept;
float rolling_p95_ddp(std::vector<float>& ring, float sample, std::size_t max_window = 64U);
double edm2_sigma_rel_to_gamma_ddp(double sigma_rel);
float edm2_power_ema_beta_ddp(int step, double gamma) noexcept;
std::string edm2_key_for_sigma_ddp(float sigma);
void apply_muon_recipe_cfg_ddp(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept;
void apply_ddp_smooth_gpa_step(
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
);
void launch_v72_ddp_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
);
V72ForwardInput make_ddp_league_slice_fwd_input(
    const V72ForwardInput& fin_a,
    int slice_start,
    int slice_len,
    int tc_opp,
    Sz ev_s,
    const std::int8_t* opp_desc_c,
    const std::uint16_t* opp_cand_feat_c,
    const U32* opp_offsets,
    bool actor_is_v73
) noexcept;

template <typename Fn>
void run_ranks(const std::vector<int>& devs, bool sequential, Fn&& fn) {
    const int W = static_cast<int>(devs.size());
    if (sequential || W <= 1) {
        for (int r = 0; r < W; ++r) {
            ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "ddp setDevice");
            fn(r);
        }
        return;
    }
    std::vector<std::exception_ptr> errs(static_cast<Sz>(W), nullptr);
    std::vector<std::thread> th;
    th.reserve(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        th.emplace_back([&, r]() {
            try {
                ck(cudaSetDevice(devs[static_cast<Sz>(r)]), "ddp setDevice");
                fn(r);
            } catch (...) {
                errs[static_cast<Sz>(r)] = std::current_exception();
            }
        });
    }
    for (auto& t : th) {
        t.join();
    }
    for (auto& e : errs) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
}

V72RlSummary run_stage2a_ppo_ddp(const V72RlConfig& cfg, bool test_same_gpu);
V72DistillSummary run_stage1_distill_ddp(const V72DistillConfig& cfg, bool test_same_gpu);

}  // namespace hydra3::v72::ddp

#include "ddp_kernel_api.cuh"
#include "ddp_rank.hpp"
