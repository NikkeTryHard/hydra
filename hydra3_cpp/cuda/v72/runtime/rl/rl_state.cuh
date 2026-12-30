#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

#include "rl_types.cuh"

namespace hydra3::v72::rl {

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

    void allocate(const V72ModelParams& model);
    ~RlAdamState();
};

struct RlPosixFdGuard {
    int fd = -1;

    RlPosixFdGuard() = default;

    explicit RlPosixFdGuard(int f) noexcept : fd(f) {}

    RlPosixFdGuard(const RlPosixFdGuard&) = delete;
    RlPosixFdGuard& operator=(const RlPosixFdGuard&) = delete;
    ~RlPosixFdGuard();
};

void rl_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path);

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
);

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
);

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
);

void write_v72_checkpoint_meta_atomic(
    const std::string& path,
    int gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    bool use_muon,
    bool from_scratch,
    int edm2_step = 0
);

void prune_rl_edm2_step_snaps(
    const std::string& out_dir,
    const std::string& edm2_key,
    int max_snaps
);

}  // namespace hydra3::v72::rl
