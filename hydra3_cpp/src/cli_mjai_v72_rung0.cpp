#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v72/agari_order_certified.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

namespace {

inline constexpr int kR0MaxAct = 125;

void ck_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
void alloc_dev_zero(T*& ptr, std::size_t count) {
    void* raw = nullptr;
    ck_cuda(cudaMalloc(&raw, count * sizeof(T)), "mjai r0 malloc");
    ptr = static_cast<T*>(raw);
    ck_cuda(cudaMemset(ptr, 0, count * sizeof(T)), "mjai r0 memset");
}

template <typename T>
void free_dev(T*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

struct R0AgariCertOutcome {
    int forced_action = -1;  // kActionTsumo or kActionRon on CertTop, else -1
    bool forbid_tsumo = false;  // true on Tsumo-only CertBottom with live_wall > 0
};

R0AgariCertOutcome evaluate_agari_cert(
    const mahcu::State& root_state,
    const mahcu::Tables& tables_view,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) noexcept {
    R0AgariCertOutcome out{};
    const bool can_tsumo = (root_state.legal_action_mask[mahcu::kActionTsumo] != 0U);
    const bool can_ron = (root_state.legal_action_mask[mahcu::kActionRon] != 0U);
    if (!can_tsumo && !can_ron) {
        return out;
    }
    V72OorasuState oo{};
    float rows4[4]{};
    float cols37[37]{};
    const ScopedActiveAgariRuleConfig rc_guard(rules);
    v72_extract_public_search_state(root_state, tables_view, oo, rows4, cols37);
    if (can_tsumo && oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
        out.forced_action = mahcu::kActionTsumo;
        return out;
    }
    if (can_ron && oo.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
        out.forced_action = mahcu::kActionRon;
        return out;
    }
    if (can_tsumo && oo.live_wall > 0U &&
        oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
        out.forbid_tsumo = true;
    }
    return out;
}

}  // namespace

// Lightweight B=1 policy-only runner used when search_rung <= 0 (and no override log), avoiding
// full Rung-1..5 multi-world search workspaces, rollout batches, and ponder thread allocation.
Rung0Runner::~Rung0Runner() {
    free_all();
}

void Rung0Runner::init(
    const V72ModelConfig& acfg,
    const mahcu::TableSet& tables,
    const mahcu::RuleConfig& rules
) {
    free_all();
    try {
        tables_view_ = tables.view;
        rules_ = rules;
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        ecfg.rules = rules;
        batch_ = std::make_unique<mahcu::CudaBatch>(tables.view, ecfg, 1, 72701ULL, false);
        ws_.allocate(acfg, 1, kR0MaxAct, true);
        ck_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "mjai r0 stream");
        alloc_dev_zero(d_tok71_, 39U * 64U);
        alloc_dev_zero(d_tok72_, static_cast<std::size_t>(kV72PublicWireFloats));
        alloc_dev_zero(d_desc_d_, static_cast<std::size_t>(kR0MaxAct) * 16U);
        alloc_dev_zero(d_desc_c_, static_cast<std::size_t>(kR0MaxAct) * 16U);
        alloc_dev_zero(d_ev_, 72U);
        alloc_dev_zero(d_evl_, 1U);
        alloc_dev_zero(d_off1_, 1U);
        alloc_dev_zero(d_lc1_, 1U);
    } catch (...) {
        free_all();
        throw;
    }
}

void Rung0Runner::free_all() noexcept {
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    ws_.free_all();
    batch_.reset();
    free_dev(d_tok71_);
    free_dev(d_tok72_);
    free_dev(d_desc_d_);
    free_dev(d_desc_c_);
    free_dev(d_ev_);
    free_dev(d_evl_);
    free_dev(d_off1_);
    free_dev(d_lc1_);
    if (stream_ != nullptr) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

int Rung0Runner::infer_action(
    const mahcu::State& root_state,
    const V72ModelParams& actor,
    bool enable_agari_certified
) {
    const R0AgariCertOutcome cert = enable_agari_certified
        ? evaluate_agari_cert(root_state, tables_view_, rules_)
        : R0AgariCertOutcome{};
    if (cert.forced_action >= 0) {
        return cert.forced_action;
    }
    // Declare all host DMA staging buffers BEFORE the RAII stream-sync guard so exception
    // unwinding synchronizes stream_ before any stack buffer goes out of scope (zero async
    // UAF!).
    std::array<std::int8_t, static_cast<std::size_t>(kR0MaxAct) * 16U> h_desc_d{};
    std::array<std::int8_t, static_cast<std::size_t>(kR0MaxAct) * 16U> h_desc_c{};
    std::array<float, static_cast<std::size_t>(kR0MaxAct)> h_logits{};
    std::int32_t h_evl = 0;
    std::uint8_t lc_u8 = 1U;
    std::int32_t evlen = 0;

    struct ScopedR0StreamSync {
        cudaStream_t s = nullptr;
        bool active = true;

        ScopedR0StreamSync(cudaStream_t st_in, bool act_in) noexcept : s(st_in), active(act_in) {}

        ~ScopedR0StreamSync() noexcept {
            if (active && s != nullptr) {
                (void)cudaStreamSynchronize(s);
            }
        }

        ScopedR0StreamSync(const ScopedR0StreamSync&) = delete;
        ScopedR0StreamSync& operator=(const ScopedR0StreamSync&) = delete;
        ScopedR0StreamSync(ScopedR0StreamSync&&) = delete;
        ScopedR0StreamSync& operator=(ScopedR0StreamSync&&) = delete;
    } stream_sync_guard{stream_, true};

    batch_->upload_state_broadcast_async(root_state, 1, stream_);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_tok71_;
    pv.desc_i8 = d_desc_d_;
    pv.tok_v72_pub_bf16 = d_tok72_;
    pv.events_u32 = actor.cfg.enable_event_gru ? d_ev_ : nullptr;
    pv.event_lens = actor.cfg.enable_event_gru ? d_evl_ : nullptr;
    batch_->encode_packet_v72_dense_async(pv, stream_);

    ck_cuda(
        cudaMemcpyAsync(
            h_desc_d.data(),
            d_desc_d_,
            h_desc_d.size(),
            cudaMemcpyDeviceToHost,
            stream_
        ),
        "mjai r0 desc d2h"
    );
    if (actor.cfg.enable_event_gru) {
        ck_cuda(
            cudaMemcpyAsync(&h_evl, d_evl_, sizeof(h_evl), cudaMemcpyDeviceToHost, stream_),
            "mjai r0 evl d2h"
        );
    }
    ck_cuda(cudaStreamSynchronize(stream_), "mjai r0 enc sync");

    int num_act = 0;
    for (int a = 0; a < kR0MaxAct; ++a) {
        const std::size_t src = static_cast<std::size_t>(a) * 16U;
        if (h_desc_d[src] >= 0) {
            const std::size_t dst = static_cast<std::size_t>(num_act) * 16U;
            std::memcpy(h_desc_c.data() + dst, h_desc_d.data() + src, 16U);
            ++num_act;
        }
    }
    num_act = std::max(1, num_act);
    lc_u8 = static_cast<std::uint8_t>(num_act);
    evlen = std::clamp(h_evl, 0, kV72MaxEvents);
    ck_cuda(
        cudaMemcpyAsync(
            d_desc_c_,
            h_desc_c.data(),
            static_cast<std::size_t>(num_act) * 16U,
            cudaMemcpyHostToDevice,
            stream_
        ),
        "mjai r0 desc_c h2d"
    );
    ck_cuda(
        cudaMemcpyAsync(d_lc1_, &lc_u8, sizeof(lc_u8), cudaMemcpyHostToDevice, stream_),
        "mjai r0 lc h2d"
    );
    if (actor.cfg.enable_event_gru && evlen > 0) {
        ck_cuda(
            cudaMemcpyAsync(d_evl_, &evlen, sizeof(evlen), cudaMemcpyHostToDevice, stream_),
            "mjai r0 evl h2d"
        );
    }

    V72ForwardInput fin{};
    fin.batch = 1;
    fin.total_cands = num_act;
    fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok72_);
    fin.desc_i8 = d_desc_c_;
    fin.offsets = d_off1_;
    fin.legal_count = d_lc1_;
    fin.events_u32 = (actor.cfg.enable_event_gru && evlen > 0) ? d_ev_ : nullptr;
    fin.event_lens = (actor.cfg.enable_event_gru && evlen > 0) ? d_evl_ : nullptr;
    fin.event_seq_len = (actor.cfg.enable_event_gru && evlen > 0) ? evlen : 0;
    fin.skip_value_head = true;
    fin.skip_belief_heads = true;
    V72ForwardOutput fout{};
    v72_model_forward(actor, ws_, fin, fout, false, stream_);
    if (fout.action_logits == nullptr) {
        throw std::runtime_error("mjai-serve-v72: null Rung-0 action logits");
    }

    ck_cuda(
        cudaMemcpyAsync(
            h_logits.data(),
            fout.action_logits,
            static_cast<std::size_t>(num_act) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream_
        ),
        "mjai r0 logits d2h"
    );
    ck_cuda(cudaStreamSynchronize(stream_), "mjai r0 fwd sync");
    stream_sync_guard.active = false;
    int best_i = -1;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int idx = 0; idx < num_act; ++idx) {
        const int cand_act = static_cast<int>(h_desc_c[static_cast<std::size_t>(idx) * 16U]);
        if (cert.forbid_tsumo && num_act >= 2 && cand_act == mahcu::kActionTsumo) {
            continue;
        }
        const float lv = h_logits[static_cast<std::size_t>(idx)];
        if (best_i < 0 || lv > best_v) {
            best_v = lv;
            best_i = idx;
        }
    }
    if (best_i < 0) {
        best_i = 0;
    }
    return static_cast<int>(h_desc_c[static_cast<std::size_t>(best_i) * 16U]);
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
