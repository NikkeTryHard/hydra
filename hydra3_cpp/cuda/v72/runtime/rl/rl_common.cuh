#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "rl_state.cuh"
#include "rl_types.cuh"

namespace hydra3::v72::rl {

extern volatile std::sig_atomic_t g_v72_preempt_requested;

extern "C" void handle_v72_rl_sigusr1(int) noexcept;

struct ScopedSigusr1Guard {
    struct sigaction prev_sa{};
    bool installed = false;

    ScopedSigusr1Guard() noexcept;
    ScopedSigusr1Guard(const ScopedSigusr1Guard&) = delete;
    ScopedSigusr1Guard& operator=(const ScopedSigusr1Guard&) = delete;
    ~ScopedSigusr1Guard() noexcept;
};

std::string resolve_critic_arch_name(const V72RlConfig& cfg);

struct ScopedCudaStream {
    cudaStream_t s = nullptr;

    ScopedCudaStream();
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ~ScopedCudaStream();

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

    void allocate_copy(const float* src, Sz numel, cudaStream_t stream);
    void release() noexcept;
    ~DevF32Buf();
};

void apply_muon_recipe_cfg(const V72RlConfig& cfg, V72OptConfig& ocfg) noexcept;
double edm2_sigma_rel_to_gamma_rl(double sigma_rel);
float edm2_power_ema_beta_rl(int step, double gamma) noexcept;
std::string edm2_key_for_sigma_rl(float sigma);
float v73_new_layer_lr_mult_for_gen_rl(int gen, float base_mult, int warmup_gens = 320) noexcept;
float rl_scheduled_lr_wsd(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total,
    float wsd_stable_frac
) noexcept;
V72ModelConfig make_rl_actor_cfg(const V72RlConfig& cfg);
V72ModelConfig make_rl_privq_cfg(const V72RlConfig& cfg, const V72ModelConfig& acfg);

void update_tether_eb_cstar(
    const float h_stats8[8],
    double ema_num[4],
    double ema_den[4],
    bool has_ema[4],
    float cstar_cat[4]
) noexcept;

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
);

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
) noexcept;

int compute_imag_cap(int games, int horizon);
int pick_imag_pad_batch(int chunk, int chunk_max, int avail_rows) noexcept;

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

int run_imag_deal_cv_pass(const ImagDealEvalCtx& ctx, cudaStream_t stream);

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

    void init(int num_forks);
    ~Gh200RlSyncState();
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
);

void sync_eval_clone_from_ema(const V72ModelParams& src, V72ModelParams& dst, cudaStream_t stream);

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
);

}  // namespace hydra3::v72::rl
