#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

struct BcRankMetaHost {
    std::uint8_t* chosen_aid = nullptr;
    std::uint8_t* forced = nullptr;
    std::uint8_t* critic_keep = nullptr;
    std::uint8_t* actor_seat = nullptr;
    std::uint8_t* term_ranks4 = nullptr;
    float* actor_weight = nullptr;
    float* kyoku_delta_pts = nullptr;
};

struct BcRankCtx {
    template <typename T>
    static void dalloc(T*& ptr, Sz count) {
        if (count == 0U) {
            return;
        }
        ck(cudaMalloc(&ptr, count * sizeof(T)), "bc_v72 cudaMalloc");
        ck(cudaMemset(ptr, 0, count * sizeof(T)), "bc_v72 cudaMemset");
    }

    template <typename T>
    static void halloc(T*& ptr, Sz count) {
        if (count == 0U) {
            return;
        }
        ck(cudaMallocHost(&ptr, count * sizeof(T)), "bc_v72 cudaMallocHost");
    }

    template <typename T>
    static void dfree(T*& ptr) noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    template <typename T>
    static void hfree(T*& ptr) noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
    }

    static void ev_destroy(cudaEvent_t& ev) noexcept {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }

    // Per-microbatch double-buffered staging + encoded device buffers so enc_stream
    // prepares slot (cur ^ 1) concurrently with Actor + PrivQ FWD/BWD on rk.stream.
    struct BcEncodedSlot {
        // Pinned host staging
        mahcu::State* h_states_pin = nullptr;
        BcRankMetaHost h_meta{};
        U32* h_tc2_pin = nullptr;

        // Non-timing stream sync events + pending guards
        cudaEvent_t h2d_done_ev = nullptr;
        cudaEvent_t tc2_ready_ev = nullptr;
        cudaEvent_t encode_done_ev = nullptr;
        cudaEvent_t consume_done_ev = nullptr;
        bool h2d_pending = false;
        bool encode_pending = false;
        bool consume_pending = false;

        // Per-slot MahCu batch and device encoded tensors / supervision targets
        std::unique_ptr<mahcu::CudaBatch> batch;
        std::uint16_t* tok71_bf16 = nullptr;
        std::int8_t* desc_dense = nullptr;
        std::int8_t* desc_compact = nullptr;
        U32* offsets = nullptr;
        std::uint8_t* lc = nullptr;
        U32* d_tc2 = nullptr;
        std::uint16_t* tok72_pub = nullptr;
        std::uint16_t* tok72_priv = nullptr;
        std::uint16_t* tok_ext = nullptr;
        std::uint16_t* cand_feat_c = nullptr;
        U32* events_u32 = nullptr;
        std::int32_t* ev_lens = nullptr;
        float* b1_counts = nullptr;
        float* b1_rows = nullptr;
        float* b1_cols = nullptr;
        U64* b2_wait_u64 = nullptr;
        U64* b2_danger_u64 = nullptr;
        float* b2_wait = nullptr;
        float* b2_danger = nullptr;
        float* reading_opp = nullptr;
        float* reading_tile = nullptr;

        std::uint8_t* d_chosen_aid = nullptr;
        std::uint8_t* d_forced = nullptr;
        std::uint8_t* d_critic_keep = nullptr;
        std::uint8_t* d_actor_seat = nullptr;
        std::uint8_t* d_term_ranks4 = nullptr;
        float* d_actor_weight = nullptr;
        float* d_kyoku_delta_pts = nullptr;
        std::uint8_t* d_chosen_idx = nullptr;
        std::uint8_t* d_rank4_rel = nullptr;
        float* d_hlgauss_mask = nullptr;
        float* d_q_rk4_soft = nullptr;
        float* d_q_rk4_mask = nullptr;
        float* d_q_targets = nullptr;
        float* d_q_mask = nullptr;
        float* d_q_rk4_opp_soft = nullptr;
        float* d_q_rk4_opp_mask = nullptr;
        float* d_cand_target = nullptr;
        float* d_cand_target_mask = nullptr;

        void init(const BcRankCtx& parent, const mahcu::Tables& tables, U64 seed, bool need_events);
        void free_all() noexcept;
    };

    int rank = 0;
    int dev = 0;
    int batch_size = 0;
    U32 cap_cands = 0U;
    int ev_stride = kV72MaxEvents;
    bool initialized = false;
    bool train_privq = false;
    bool need_privq_q = false;
    bool use_muon = true;
    bool need_v73 = false;
    bool need_b1 = false;
    bool need_b2 = false;
    bool need_cand_target = false;
    bool need_reading = false;
    bool qboost_4seat = false;

    cudaStream_t stream = nullptr;
    cudaStream_t enc_stream = nullptr;

    BcEncodedSlot slots[2]{};

    V72ModelParams actor;
    V72ModelParams privq;
    V72ModelWorkspace ws_a;
    V72ModelWorkspace ws_q;
    V72OptState opt_a;
    V72OptState opt_q;

    // Non-Muon clean AdamW fallback buffers
    float* am = nullptr;
    float* av = nullptr;
    float* agn = nullptr;
    U32* anf = nullptr;
    std::uint8_t* a_wd_mask = nullptr;
    float* qm = nullptr;
    float* qv = nullptr;
    float* qgn = nullptr;
    U32* qnf = nullptr;
    std::uint8_t* q_wd_mask = nullptr;

    // Shared pinned scalar readback buffers
    float* h_ce_stats_pin = nullptr;
    float* h_al7_pin = nullptr;
    float* h_ql7_pin = nullptr;
    float* h_val4_pin = nullptr;
    U32* h_mismatch_pin = nullptr;
    float* h_gn_pin = nullptr;

    // Shared single-instance compute/accumulator buffers
    float* d_logits = nullptr;
    float* d_ce_stats7 = nullptr;
    float* d_al7 = nullptr;
    float* d_ql7 = nullptr;
    float* d_val4 = nullptr;
    U32* d_mismatch = nullptr;

    void init(
        int r,
        int d,
        const V72BcConfig& cfg,
        const V72ModelConfig& acfg,
        const V72ModelConfig& qcfg,
        const mahcu::Tables& tables
    );
    void free_all() noexcept;

    ~BcRankCtx() noexcept {
        free_all();
    }

    BcRankCtx() = default;
    BcRankCtx(const BcRankCtx&) = delete;
    BcRankCtx& operator=(const BcRankCtx&) = delete;
};

void wait_slot_reusable(BcRankCtx& rk, BcRankCtx::BcEncodedSlot& sl);
void pad_slot_tail(
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    int B,
    const mahcu::State& dummy_state
);

class BcHostPool;

void stage_slice_to_slot(
    BcRankCtx::BcEncodedSlot& sl,
    int B,
    const H3BcV72RawDecision* raw_slice,
    int valid_n,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    bool for_eval,
    BcHostPool* pool_opt
);
void stage_global_to_slots(
    const std::vector<std::unique_ptr<BcRankCtx>>& ranks,
    int slot_idx,
    const H3BcV72RawDecision* raw_data,
    Sz got,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool,
    std::vector<int>& r_cnt_out
);
void encode_slot_async(
    BcRankCtx& rk,
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const V72PayoffVec& payoff,
    bool for_eval,
    cudaStream_t enc_s
);
void step_adam_bc(
    V72ModelParams& mdl,
    float* m,
    float* v,
    float* gn,
    U32* nf,
    const std::uint8_t* wd_mask,
    float lr,
    float wd,
    float beta2,
    float max_grad_norm,
    U64 step_idx,
    cudaStream_t s
);
ValMetrics run_bc_val_eval(
    BcRankCtx& r0,
    const H3BcManifest* manifest,
    const V72BcConfig& cfg,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool
);
void save_bc_latest_and_ema(
    const BcRankCtx& r0,
    const V72BcConfig& cfg,
    const std::string& a_arch,
    const std::string& q_arch,
    U64 step,
    U64 decisions_seen
);

#endif

}  // namespace hydra3::v72
