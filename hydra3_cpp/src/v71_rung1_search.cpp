#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/river.hpp"

namespace hydra3::v71 {
namespace {

constexpr std::size_t kTokFloats =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 2496
constexpr std::size_t kMaxCandPerDec = 128U;
constexpr std::uint8_t kDescKindCallFirst = 4U;
constexpr std::uint8_t kDescKindCallLast = 8U;
constexpr std::uint8_t kDescKindRiichi = 3U;
constexpr std::uint8_t kDescKindRon = 9U;
constexpr std::uint8_t kDescKindTsumo = 10U;

void cp_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, kind, s), "v71 rung1 memcpy");
    }
}

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    std::size_t count = 0U;

    PinnedBuf() = default;

    explicit PinnedBuf(std::size_t n) {
        if (n > 0U) {
            void* raw = nullptr;
            cuda_check(cudaHostAlloc(&raw, n * sizeof(T), cudaHostAllocDefault), "r1 pinned alloc");
            ptr = static_cast<T*>(raw);
            count = n;
        }
    }

    ~PinnedBuf() {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }

    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    PinnedBuf(PinnedBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0U;
    }

    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) {
                (void)cudaFreeHost(ptr);
            }
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0U;
        }
        return *this;
    }

    [[nodiscard]] T* data() noexcept {
        return ptr;
    }

    [[nodiscard]] const T* data() const noexcept {
        return ptr;
    }

    [[nodiscard]] T* begin() noexcept {
        return ptr;
    }

    [[nodiscard]] T& operator[](std::size_t i) noexcept {
        return ptr[i];
    }

    [[nodiscard]] const T& operator[](std::size_t i) const noexcept {
        return ptr[i];
    }
};

[[nodiscard]] V71KyokuState kyoku_state_from_lane_meta(const mahcu::LaneRolloutMeta& m) noexcept {
    V71KyokuState ks{};
    ks.grand_kyoku = static_cast<std::uint8_t>(std::clamp<int>(m.round, 0, 15));
    ks.honba = static_cast<std::uint8_t>(std::clamp<int>(m.honba, 0, 255));
    ks.kyotaku = static_cast<std::uint8_t>(std::clamp<int>(m.kyotaku, 0, 255));
    for (int p = 0; p < 4; ++p) {
        const auto up = static_cast<std::size_t>(p);
        ks.scores[up] = static_cast<std::int32_t>(m.scores[p]) * 100;
        ks.init_wind[up] = static_cast<std::uint8_t>(std::clamp<int>(m.init_wind[p], 0, 3));
    }
    return ks;
}

[[nodiscard]] float rank_util_10d(int rk, float lam) noexcept {
    return (rk == 0) ? 90.0F : ((rk == 1) ? 45.0F : ((rk == 2) ? 0.0F : (-15.0F * lam)));
}

[[nodiscard]] float p4_util_10d(const std::array<float, 4>& p4, float lam) noexcept {
    return p4[0] * rank_util_10d(0, lam) + p4[1] * rank_util_10d(1, lam) +
        p4[2] * rank_util_10d(2, lam) + p4[3] * rank_util_10d(3, lam);
}

[[nodiscard]] V71KyokuState kyoku_state_from_mahcu(const mahcu::State& st) noexcept {
    V71KyokuState ks{};
    ks.grand_kyoku = static_cast<std::uint8_t>(std::clamp<int>(st.round.round, 0, 15));
    ks.honba = static_cast<std::uint8_t>(std::clamp<int>(st.round.honba, 0, 255));
    ks.kyotaku = static_cast<std::uint8_t>(std::clamp<int>(st.round.kyotaku, 0, 255));
    for (int p = 0; p < 4; ++p) {
        const auto up = static_cast<std::size_t>(p);
        ks.scores[up] = static_cast<std::int32_t>(st.round.score[p]) * 100;
        ks.init_wind[up] = static_cast<std::uint8_t>(std::clamp<int>(st.round.init_wind[p], 0, 3));
    }
    return ks;
}

[[nodiscard]] V71KyokuState kyoku_start_state_from_mahcu(const mahcu::State& root) noexcept {
    V71KyokuState ks = kyoku_state_from_mahcu(root);
    int rii_this_kyoku = 0;
    for (int p = 0; p < 4; ++p) {
        if (root.players.riichi[p] != 0) {
            ks.scores[static_cast<std::size_t>(p)] += 1000;
            ++rii_this_kyoku;
        }
    }
    ks.kyotaku =
        static_cast<std::uint8_t>(std::max(0, static_cast<int>(ks.kyotaku) - rii_this_kyoku));
    return ks;
}

[[nodiscard]] std::array<float, 4> residual_softmax4(
    const float* delta_z,
    const std::array<float, 4>& q_k
) noexcept {
    std::array<float, 4> z{};
    const float q_sum = q_k[0] + q_k[1] + q_k[2] + q_k[3];
    const bool use_res = std::isfinite(q_sum) && (q_sum > 0.5F);
    for (int r = 0; r < 4; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        float zr = std::isfinite(delta_z[ur]) ? delta_z[ur] : 0.0F;
        if (use_res) {
            zr += std::log(std::max(q_k[ur], 0.0F) + 1.0e-5F);
        }
        z[ur] = zr;
    }
    const float mz = std::max({z[0], z[1], z[2], z[3]});
    std::array<float, 4> p{};
    float sum = 0.0F;
    for (int r = 0; r < 4; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        p[ur] = std::exp(z[ur] - mz);
        sum += p[ur];
    }
    const float inv = (sum > 0.0F) ? (1.0F / sum) : 0.25F;
    for (float& v : p) {
        v *= inv;
    }
    return p;
}

[[nodiscard]] V71OorasuDecisionMeta convert_oorasu_meta(
    const mahcu::MahcuOorasuMeta& src
) noexcept {
    V71OorasuDecisionMeta dst{};
    dst.valid = src.valid;
    dst.is_all_last = src.is_all_last;
    dst.seat = src.seat;
    dst.dealer = src.dealer;
    dst.round_num = src.round_num;
    dst.kyotaku = src.kyotaku;
    dst.honba = src.honba;
    dst.live_wall = src.live_wall;
    dst.riichi_accepted = src.riichi_accepted;
    dst.can_ron = src.can_ron;
    dst.can_tsumo = src.can_tsumo;
    dst.ron_target_seat = src.ron_target_seat;
    for (int p = 0; p < 4; ++p) {
        dst.init_wind4[static_cast<std::size_t>(p)] = src.init_wind4[p];
        dst.scores4[static_cast<std::size_t>(p)] = src.scores4[p];
    }
    dst.ron_pts = src.ron_pts;
    dst.ron_pts_ura1 = src.ron_pts_ura1;
    dst.tsumo_basic_pts = src.tsumo_basic_pts;
    dst.tsumo_basic_ura1 = src.tsumo_basic_ura1;
    dst.win_han = src.win_han;
    dst.win_fu = src.win_fu;
    dst.win_yakuman = src.win_yakuman;
    return dst;
}

[[nodiscard]] std::vector<float> log_softmax_vec(const std::vector<float>& z) {
    std::vector<float> out(z.size(), 0.0F);
    if (z.empty()) {
        return out;
    }
    float mz = -std::numeric_limits<float>::infinity();
    for (float v : z) {
        if (std::isfinite(v)) {
            mz = std::max(mz, v);
        }
    }
    double sum = 0.0;
    for (float v : z) {
        if (std::isfinite(v)) {
            sum += std::exp(static_cast<double>(v - mz));
        }
    }
    const auto lse = mz + static_cast<float>(std::log(std::max(sum, 1.0e-30)));
    for (std::size_t i = 0U; i < z.size(); ++i) {
        out[i] = std::isfinite(z[i]) ? (z[i] - lse) : -1.0e9F;
    }
    return out;
}

struct RootEvalOut {
    int lc = 0;
    int top1 = 0;
    float top1_z = -std::numeric_limits<float>::infinity();
    float top2_z = -std::numeric_limits<float>::infinity();
    bool can_win = false;
    bool has_call_or_riichi = false;
    bool has_beliefs = false;
    std::vector<float> raw_logits;
    std::vector<std::int8_t> raw_desc;
    std::vector<int> cand_act;
    std::vector<std::uint8_t> cand_kind;
    std::array<float, 34U * 4U> b1{};
    std::array<float, 3U> b2a{};
    std::array<float, 3U * 34U> b2b{};
    V71OorasuDecisionMeta ometa{};
};

}  // namespace

struct V71Rung1SearchRunner::Impl {
    const mahcu::Tables* tables_ptr = nullptr;
    const V71PolicyParams* actor = nullptr;
    const V71PolicyParams* priv = nullptr;
    cudaStream_t stream = nullptr;
    int max_k = 64;
    int max_m = 4;
    int max_b = 256;
    int roll_act_cap = 256 * kMaxLegalCandsV71;

    V71PolicyRunner runner;
    V71ForwardWorkspace root_ws;
    V71SharedForwardWorkspace roll_ws;
    V71OorasuPmcpaRunner oorasu;

    mahcu::CudaBatch root_batch;
    mahcu::CudaBatch worlds_batch;
    mahcu::CudaBatch tiled_batch;

    GpuArena arena;
    mahcu::CompactArchiveViews root_turn{};
    kernels::BcV71GatherViews root_gv{};
    std::uint32_t* d_root_idx = nullptr;
    std::uint32_t* d_root_row0 = nullptr;
    std::uint16_t* d_root_slot0 = nullptr;
    std::uint8_t* d_root_seat0 = nullptr;
    mahcu::MahcuOorasuMeta* d_oorasu_meta = nullptr;
    std::uint32_t* d_oorasu_any = nullptr;
    float* d_root_logits = nullptr;
    float* d_b1_logits = nullptr;
    float* d_b2a_logits = nullptr;
    float* d_b2b_logits = nullptr;

    std::uint8_t* d_opp_hands = nullptr;
    std::uint8_t* d_opp_aka = nullptr;
    std::uint8_t* d_wall_bag = nullptr;
    std::uint8_t* d_wall_aka = nullptr;
    std::uint64_t* d_world_seeds = nullptr;
    mahcu::DealInTable34* d_dealin = nullptr;

    mahcu::CompactArchiveViews roll_turn{};
    kernels::BcV71GatherViews roll_gv{};
    std::uint32_t* d_seq_idx = nullptr;
    float* d_roll_logits = nullptr;
    mahcu::i32* d_roll_actions = nullptr;
    float* d_roll_priv_f32 = nullptr;

    float* d_priv_tok_f32 = nullptr;
    float* d_priv_feat_f32 = nullptr;
    float* d_priv_v4_out = nullptr;
    mahcu::LaneRolloutMeta* d_lane_meta = nullptr;
    int* d_ready_r = nullptr;
    int* d_ready_sl = nullptr;

    bool has_vrpo_q = false;
    int vrpo_rank = 0;
    std::size_t vrpo_off_w_act = 0U;
    std::size_t vrpo_off_u_priv = 0U;
    std::size_t vrpo_off_u_act = 0U;
    std::size_t vrpo_off_bias = 0U;
    std::size_t vrpo_numel = 0U;
    GpuArena vrpo_arena;
    float* d_vrpo_ema = nullptr;
    float* d_vrpo_base_logits = nullptr;
    float* d_vrpo_q_pred = nullptr;
    std::int8_t* d_vrpo_desc = nullptr;
    std::uint32_t* d_vrpo_off = nullptr;
    std::uint8_t* d_vrpo_lc = nullptr;
    std::vector<float> h_vrpo_base;
    std::vector<float> h_vrpo_q;
    std::vector<std::int8_t> h_vrpo_desc;
    std::vector<std::uint32_t> h_vrpo_off;
    std::vector<std::uint8_t> h_vrpo_lc;

    std::unique_ptr<V71PolicyParams> magnet_model;
    std::vector<std::unique_ptr<V71PolicyParams>> opp_models;
    std::vector<std::unique_ptr<V71PolicyParams>> hero_cont_owned;
    std::vector<const V71PolicyParams*> hero_cont_ptrs;

    struct PonderSlotState {
        V71PonderSlotKey key{};
        V71BeliefSampleResult worlds{};
        int sweeps = 0;
        bool valid = false;
    };

    std::unordered_map<std::uint32_t, PonderSlotState> ponder_slots;

    V71BeliefSampleResult sampled{};
    PinnedBuf<std::uint32_t> h_bcur_pin;
    PinnedBuf<mahcu::LaneRolloutMeta> h_lane_meta;
    PinnedBuf<int> h_ready_r;
    PinnedBuf<int> h_ready_sl;
    PinnedBuf<std::uint16_t> h_roll_slot;
    PinnedBuf<std::uint32_t> h_roll_off;
    PinnedBuf<std::uint8_t> h_roll_lc;
    PinnedBuf<std::int8_t> h_roll_desc;
    PinnedBuf<float> h_roll_logits;
    PinnedBuf<mahcu::i32> h_roll_actions;
    PinnedBuf<float> h_priv_v4;

    static mahcu::EngineConfig make_eng_cfg() noexcept {
        mahcu::EngineConfig ec{};
        ec.fused_riichi = true;
        return ec;
    }

    static V71OorasuOptions make_oorasu_opt(const V71Rung1SearchConfig& cfg) {
        V71OorasuOptions o{};
        o.enabled = true;
        o.tau_al = cfg.oorasu_tau;
        o.sashikomi_tau = cfg.oorasu_sashikomi_tau;
        o.ppo_lambda = cfg.ppo_lambda;
        o.grp_path = cfg.grp_path;
        return o;
    }

    Impl(
        const mahcu::Tables& tables,
        const V71PolicyParams& actor_in,
        const V71PolicyParams* priv_in,
        const V71Rung1SearchConfig& cfg,
        cudaStream_t stream_in
    )
        : tables_ptr(&tables),
          actor(&actor_in),
          priv(priv_in),
          stream(stream_in),
          max_k(std::max(1, cfg.num_worlds)),
          max_m(
              (cfg.enable_1orbit_rollout && priv_in != nullptr) ? std::max(1, cfg.max_candidates)
                                                                : 1
          ),
          max_b(
              std::max({
                  1,
                  max_k * max_m,
                  (cfg.enable_1orbit_rollout && priv_in != nullptr && cfg.stage1_worlds > 0)
                      ? (std::min(max_k, cfg.stage1_worlds) * std::max(1, cfg.stage1_candidates))
                      : 1,
              })
          ),
          roll_act_cap(max_b * kMaxLegalCandsV71),
          root_ws(
              actor_in.config(),
              1,
              static_cast<int>(kMaxCandPerDec),
              cfg.precision,
              cfg.prefer_bf16_vbank
          ),
          roll_ws(
              actor_in.config(),
              max_b,
              roll_act_cap,
              cfg.precision,
              priv_in != nullptr,
              cfg.prefer_bf16_vbank
          ),
          oorasu(make_oorasu_opt(cfg), 16),
          root_batch(tables, make_eng_cfg(), 1, 0x524F4F54ULL),
          worlds_batch(tables, make_eng_cfg(), max_k, 0x574F524CULL),
          tiled_batch(tables, make_eng_cfg(), max_b, 0x54494C45ULL),
          h_bcur_pin(3U),
          h_lane_meta(static_cast<std::size_t>(max_b)),
          h_ready_r(static_cast<std::size_t>(max_b)),
          h_ready_sl(static_cast<std::size_t>(max_b)),
          h_roll_slot(static_cast<std::size_t>(max_b)),
          h_roll_off(static_cast<std::size_t>(max_b)),
          h_roll_lc(static_cast<std::size_t>(max_b)),
          h_roll_desc(static_cast<std::size_t>(roll_act_cap) * kActionWidth),
          h_roll_logits(static_cast<std::size_t>(roll_act_cap)),
          h_roll_actions(static_cast<std::size_t>(max_b)),
          h_priv_v4(static_cast<std::size_t>(max_b) * 4U) {
        if (actor_in.precision() != cfg.precision) {
            throw std::invalid_argument("V71Rung1SearchRunner: actor precision mismatch");
        }
        if (priv_in != nullptr && priv_in->precision() != cfg.precision) {
            throw std::invalid_argument("V71Rung1SearchRunner: priv_critic precision mismatch");
        }

        const auto bk = static_cast<std::size_t>(max_k);
        const auto bb = static_cast<std::size_t>(max_b);
        const auto ra = static_cast<std::size_t>(roll_act_cap);

        ArenaPlanner p;
        const std::size_t o_rtok_u16 = p.reserve<std::uint16_t>(kTokFloats + 2U, 64U);
        const std::size_t o_rdesc = p.reserve<std::int8_t>(kMaxCandPerDec * kActionWidth * 2U, 64U);
        const std::size_t o_ru32 = p.reserve<std::uint32_t>(16U, 64U);
        const std::size_t o_ru8 = p.reserve<std::uint8_t>(16U, 64U);
        const std::size_t o_rf32 =
            p.reserve<float>(kTokFloats + kMaxCandPerDec + 34U * 4U + 3U + 3U * 34U, 64U);
        const std::size_t o_ometa = p.reserve<mahcu::MahcuOorasuMeta>(1U, 64U);

        const std::size_t o_oh = p.reserve<std::uint8_t>(bk * 3U * 34U, 64U);
        const std::size_t o_oa = p.reserve<std::uint8_t>(bk * 3U * 3U, 64U);
        const std::size_t o_wb = p.reserve<std::uint8_t>(bk * 34U, 64U);
        const std::size_t o_wa = p.reserve<std::uint8_t>(bk * 3U, 64U);
        const std::size_t o_ws = p.reserve<std::uint64_t>(bk, 64U);
        const std::size_t o_dt = p.reserve<mahcu::DealInTable34>(1U, 64U);

        const std::size_t o_btok_u16 = p.reserve<std::uint16_t>(bb * (kTokFloats + 1U), 64U);
        const std::size_t o_bdesc = p.reserve<std::int8_t>(ra * kActionWidth * 2U, 64U);
        const std::size_t o_bu32 = p.reserve<std::uint32_t>(bb * 3U + 12U, 64U);
        const std::size_t o_bu8 = p.reserve<std::uint8_t>(bb * 5U, 64U);
        const std::size_t o_bact = p.reserve<mahcu::i32>(bb, 64U);
        const std::size_t o_bf32 = p.reserve<float>(bb * kTokFloats + ra + bb * kPrivFeatDim, 64U);
        const std::size_t o_pf32 =
            p.reserve<float>(bb * kTokFloats + bb * kPrivFeatDim + bb * 4U, 64U);
        const std::size_t o_lmeta = p.reserve<mahcu::LaneRolloutMeta>(bb, 64U);
        const std::size_t o_ridx = p.reserve<int>(bb * 2U, 64U);

        arena.allocate(p.total_bytes(256U));
        arena.zero_async(stream);

        auto* rt16 = arena.at<std::uint16_t>(o_rtok_u16);
        auto* rdi8 = arena.at<std::int8_t>(o_rdesc);
        auto* ru32 = arena.at<std::uint32_t>(o_ru32);
        auto* ru8 = arena.at<std::uint8_t>(o_ru8);
        auto* rf32 = arena.at<float>(o_rf32);
        root_turn.tokens = rt16;
        root_turn.slot = rt16 + kTokFloats;
        d_root_slot0 = rt16 + kTokFloats + 1U;
        root_turn.desc_i8 = rdi8;
        root_turn.offsets = ru32;
        root_turn.d_dec_cursor = ru32 + 4U;
        root_turn.d_act_cursor = ru32 + 5U;
        root_turn.d_turn_active = ru32 + 6U;
        d_root_idx = ru32 + 7U;
        d_root_row0 = ru32 + 8U;
        d_oorasu_any = ru32 + 9U;
        root_turn.legal_count = ru8;
        root_turn.seat = ru8 + 1U;
        root_turn.step_flags = ru8 + 2U;
        root_turn.round_id = ru8 + 3U;
        d_root_seat0 = ru8 + 4U;
        root_turn.cap_dec = 1U;
        root_turn.cap_act = static_cast<std::uint32_t>(kMaxCandPerDec);

        root_gv.row_idx = d_root_idx;
        root_gv.src_tok = root_turn.tokens;
        root_gv.src_desc = root_turn.desc_i8;
        root_gv.src_off = root_turn.offsets;
        root_gv.src_lc = root_turn.legal_count;
        root_gv.dst_tok_f32 = rf32;
        root_gv.dst_desc = rdi8 + kMaxCandPerDec * kActionWidth;
        root_gv.dst_off = ru32 + 1U;
        root_gv.dst_lc = ru8 + 5U;
        root_gv.dst_total_cands = ru32 + 10U;
        root_gv.dst_overflow_cnt = ru32 + 11U;

        d_root_logits = rf32 + kTokFloats;
        d_b1_logits = d_root_logits + kMaxCandPerDec;
        d_b2a_logits = d_b1_logits + 34U * 4U;
        d_b2b_logits = d_b2a_logits + 3U;
        d_oorasu_meta = arena.at<mahcu::MahcuOorasuMeta>(o_ometa);

        d_opp_hands = arena.at<std::uint8_t>(o_oh);
        d_opp_aka = arena.at<std::uint8_t>(o_oa);
        d_wall_bag = arena.at<std::uint8_t>(o_wb);
        d_wall_aka = arena.at<std::uint8_t>(o_wa);
        d_world_seeds = arena.at<std::uint64_t>(o_ws);
        d_dealin = arena.at<mahcu::DealInTable34>(o_dt);

        auto* bt16 = arena.at<std::uint16_t>(o_btok_u16);
        auto* bdi8 = arena.at<std::int8_t>(o_bdesc);
        auto* bu32 = arena.at<std::uint32_t>(o_bu32);
        auto* bu8 = arena.at<std::uint8_t>(o_bu8);
        auto* bf32 = arena.at<float>(o_bf32);
        roll_turn.tokens = bt16;
        roll_turn.slot = bt16 + bb * kTokFloats;
        roll_turn.desc_i8 = bdi8;
        roll_turn.offsets = bu32;
        d_seq_idx = bu32 + bb;
        roll_turn.d_dec_cursor = bu32 + bb * 3U;
        roll_turn.d_act_cursor = roll_turn.d_dec_cursor + 1U;
        roll_turn.d_turn_active = roll_turn.d_dec_cursor + 2U;
        roll_turn.legal_count = bu8;
        roll_turn.seat = bu8 + bb;
        roll_turn.step_flags = bu8 + bb * 2U;
        roll_turn.round_id = bu8 + bb * 3U;
        roll_turn.cap_dec = static_cast<std::uint32_t>(max_b);
        roll_turn.cap_act = static_cast<std::uint32_t>(roll_act_cap);

        roll_gv.row_idx = d_seq_idx;
        roll_gv.src_tok = roll_turn.tokens;
        roll_gv.src_desc = roll_turn.desc_i8;
        roll_gv.src_off = roll_turn.offsets;
        roll_gv.src_lc = roll_turn.legal_count;
        roll_gv.dst_tok_f32 = bf32;
        roll_gv.dst_desc = bdi8 + ra * kActionWidth;
        roll_gv.dst_off = bu32 + bb * 2U;
        roll_gv.dst_lc = bu8 + bb * 4U;
        roll_gv.dst_total_cands = roll_turn.d_dec_cursor + 4U;
        roll_gv.dst_overflow_cnt = roll_turn.d_dec_cursor + 5U;

        d_roll_logits = bf32 + bb * kTokFloats;
        d_roll_priv_f32 = d_roll_logits + ra;
        d_roll_actions = arena.at<mahcu::i32>(o_bact);

        auto* pf32 = arena.at<float>(o_pf32);
        d_priv_tok_f32 = pf32;
        d_priv_feat_f32 = pf32 + bb * kTokFloats;
        d_priv_v4_out = d_priv_feat_f32 + bb * kPrivFeatDim;
        d_lane_meta = arena.at<mahcu::LaneRolloutMeta>(o_lmeta);
        d_ready_r = arena.at<int>(o_ridx);
        d_ready_sl = d_ready_r + bb;

        std::vector<std::uint32_t> seq(bb);
        std::ranges::iota(seq, 0U);
        cp_async(
            d_seq_idx,
            seq.data(),
            seq.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        );
        if (!cfg.vrpo_q_ckpt.empty()) {
            load_vrpo_q_head(cfg.vrpo_q_ckpt);
        }
        if (!cfg.magnet_ckpt.empty()) {
            magnet_model = load_v71_checkpoint_new(cfg.magnet_ckpt, cfg.precision);
        }
        opp_models.reserve(cfg.opp_ckpts.size());
        for (const std::string& opp_path : cfg.opp_ckpts) {
            opp_models.push_back(load_v71_checkpoint_new(opp_path, cfg.precision));
        }
        hero_cont_ptrs.reserve(cfg.hero_cont_ckpts.size());
        for (const std::string& hc_path : cfg.hero_cont_ckpts) {
            const V71PolicyParams* shared = nullptr;
            for (std::size_t oi = 0U; oi < cfg.opp_ckpts.size(); ++oi) {
                if (cfg.opp_ckpts[oi] == hc_path) {
                    shared = opp_models[oi].get();
                    break;
                }
            }
            if (shared != nullptr) {
                hero_cont_ptrs.push_back(shared);
            } else {
                hero_cont_owned.push_back(load_v71_checkpoint_new(hc_path, cfg.precision));
                hero_cont_ptrs.push_back(hero_cont_owned.back().get());
            }
        }
        cuda_check(cudaStreamSynchronize(stream), "v71 rung1 init sync");
    }

    void load_vrpo_q_head(const std::string& path) {
        const SafeTensorsFile st{std::filesystem::path{path}};
        int rnk = 32;
        if (const auto it = st.metadata().find("rank"); it != st.metadata().end()) {
            rnk = std::clamp(std::stoi(it->second), 0, kVrpoMaxRank);
        }
        const auto r_sz = static_cast<std::size_t>(rnk);
        vrpo_rank = rnk;
        vrpo_off_w_act = 4U * static_cast<std::size_t>(kPrivFeatDim);
        vrpo_off_u_priv = vrpo_off_w_act + 4U * static_cast<std::size_t>(kActionWidth);
        vrpo_off_u_act = vrpo_off_u_priv + 4U * r_sz * static_cast<std::size_t>(kPrivFeatDim);
        vrpo_off_bias = vrpo_off_u_act + 4U * r_sz * static_cast<std::size_t>(kActionWidth);
        vrpo_numel = vrpo_off_bias + 4U;

        const auto e_v = st.view<float>("ema", StDtype::F32);
        if (e_v.size() != vrpo_numel) {
            throw std::invalid_argument(
                "V71Rung1SearchRunner: vrpo_q_ckpt ema size mismatch (" +
                std::to_string(e_v.size()) + " vs " + std::to_string(vrpo_numel) + ")"
            );
        }
        const auto bk = static_cast<std::size_t>(max_k);
        const auto max_qa = bk * kMaxCandPerDec;
        ArenaPlanner vp;
        const std::size_t o_ema = vp.reserve<float>(vrpo_numel, 256U);
        const std::size_t o_bl = vp.reserve<float>(bk * 4U, 256U);
        const std::size_t o_qp = vp.reserve<float>(max_qa, 256U);
        const std::size_t o_desc = vp.reserve<std::int8_t>(max_qa * kActionWidth, 64U);
        const std::size_t o_off = vp.reserve<std::uint32_t>(bk, 64U);
        const std::size_t o_lc = vp.reserve<std::uint8_t>(bk, 64U);
        vrpo_arena.allocate(vp.total_bytes(256U));
        vrpo_arena.zero_async(stream);
        d_vrpo_ema = vrpo_arena.at<float>(o_ema);
        d_vrpo_base_logits = vrpo_arena.at<float>(o_bl);
        d_vrpo_q_pred = vrpo_arena.at<float>(o_qp);
        d_vrpo_desc = vrpo_arena.at<std::int8_t>(o_desc);
        d_vrpo_off = vrpo_arena.at<std::uint32_t>(o_off);
        d_vrpo_lc = vrpo_arena.at<std::uint8_t>(o_lc);
        cp_async(
            d_vrpo_ema,
            e_v.data(),
            vrpo_numel * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        );
        h_vrpo_base.resize(bk * 4U, 0.0F);
        h_vrpo_q.resize(max_qa, 0.0F);
        h_vrpo_desc.resize(max_qa * kActionWidth, 0);
        h_vrpo_off.resize(bk, 0U);
        h_vrpo_lc.resize(bk, 0U);
        has_vrpo_q = true;
    }

    void eval_vrpo_q_all_worlds(
        const RootEvalOut& re,
        const std::array<float, 4>& qk_start,
        float ppo_lambda
    ) {
        if (!has_vrpo_q || priv == nullptr || re.lc <= 0) {
            return;
        }
        const auto bk = static_cast<std::size_t>(max_k);
        const auto lc = static_cast<std::size_t>(re.lc);
        const std::size_t total_qa = bk * lc;

        mahcu::PrivBeliefV71Views pv{};
        pv.priv_f32 = d_priv_feat_f32;
        worlds_batch.extract_v71_priv_and_belief_async(pv, stream);
        for (std::size_t k = 0U; k < bk; ++k) {
            cp_async(
                d_priv_tok_f32 + k * kTokFloats,
                root_gv.dst_tok_f32,
                kTokFloats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            );
        }

        roll_ws.bind_for(*priv);
        V71ForwardInputs pfi{};
        pfi.tokens_f32 = d_priv_tok_f32;
        pfi.priv_feats_f32 = d_priv_feat_f32;
        pfi.batch = max_k;
        pfi.expect_backward = false;
        pfi.run_critic = true;
        pfi.run_value_hl = false;
        V71ForwardOutputs pfo{};
        pfo.value_4c_out = d_priv_v4_out;
        runner.forward(*priv, roll_ws.workspace(), pfi, pfo, stream);
        cp_async(
            h_priv_v4.data(),
            d_priv_v4_out,
            bk * 4U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 vrpo priv sync");

        const float q_sum = qk_start[0] + qk_start[1] + qk_start[2] + qk_start[3];
        const bool use_res = std::isfinite(q_sum) && (q_sum > 0.5F);
        std::array<float, 4> log_qk{};
        for (int r = 0; r < 4; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            log_qk[ur] = use_res ? std::log(std::max(qk_start[ur], 0.0F) + 1.0e-5F) : 0.0F;
        }
        const std::size_t desc_bytes = lc * kActionWidth;
        for (std::size_t k = 0U; k < bk; ++k) {
            for (int r = 0; r < 4; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                const float dz = h_priv_v4[k * 4U + ur];
                h_vrpo_base[k * 4U + ur] = (std::isfinite(dz) ? dz : 0.0F) + log_qk[ur];
            }
            h_vrpo_off[k] = static_cast<std::uint32_t>(k * lc);
            h_vrpo_lc[k] = static_cast<std::uint8_t>(re.lc);
            std::copy_n(re.raw_desc.data(), desc_bytes, h_vrpo_desc.data() + k * desc_bytes);
        }
        cp_async(
            d_vrpo_base_logits,
            h_vrpo_base.data(),
            bk * 4U * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(d_vrpo_desc, h_vrpo_desc.data(), bk * desc_bytes, cudaMemcpyHostToDevice, stream);
        cp_async(
            d_vrpo_off,
            h_vrpo_off.data(),
            bk * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(d_vrpo_lc, h_vrpo_lc.data(), bk, cudaMemcpyHostToDevice, stream);

        kernels::V71VrpoQHeadConfig qcfg{};
        qcfg.batch = max_k;
        qcfg.cand_cap = static_cast<int>(total_qa);
        qcfg.priv_dim = kPrivFeatDim;
        qcfg.act_dim = kActionWidth;
        qcfg.rank = vrpo_rank;
        qcfg.ppo_lambda = ppo_lambda;
        qcfg.ppo_lambda_lg = -1.0F;
        qcfg.use_sigma_sp_centered = false;

        kernels::V71VrpoQHeadViews qv{};
        qv.priv_f32 = d_priv_feat_f32;
        qv.desc_i8 = d_vrpo_desc;
        qv.offsets = d_vrpo_off;
        qv.legal_count = d_vrpo_lc;
        qv.w_priv = d_vrpo_ema;
        qv.w_act = d_vrpo_ema + vrpo_off_w_act;
        qv.u_priv = (vrpo_rank > 0) ? (d_vrpo_ema + vrpo_off_u_priv) : nullptr;
        qv.u_act = (vrpo_rank > 0) ? (d_vrpo_ema + vrpo_off_u_act) : nullptr;
        qv.bias = d_vrpo_ema + vrpo_off_bias;
        qv.base_logits_v4 = d_vrpo_base_logits;
        qv.q_pred_out = d_vrpo_q_pred;
        kernels::launch_v71_vrpo_q_head_fwd(qcfg, qv, stream);
        cp_async(
            h_vrpo_q.data(),
            d_vrpo_q_pred,
            total_qa * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 vrpo q d2h sync");
    }

    static void populate_root_summary(RootEvalOut& out) {
        const int lc = out.lc;
        out.cand_act.resize(static_cast<std::size_t>(lc));
        out.cand_kind.resize(static_cast<std::size_t>(lc));
        for (int k = 0; k < lc; ++k) {
            const auto uk = static_cast<std::size_t>(k);
            out.cand_act[uk] =
                static_cast<int>(static_cast<std::uint8_t>(out.raw_desc[uk * kActionWidth]));
            out.cand_kind[uk] = static_cast<std::uint8_t>(out.raw_desc[uk * kActionWidth + 1U]);
            if (out.cand_kind[uk] == kDescKindRon || out.cand_kind[uk] == kDescKindTsumo) {
                out.can_win = true;
            }
            if (out.cand_kind[uk] == kDescKindRiichi ||
                (out.cand_kind[uk] >= kDescKindCallFirst &&
                 out.cand_kind[uk] <= kDescKindCallLast)) {
                out.has_call_or_riichi = true;
            }
            const float z = out.raw_logits[uk];
            if (std::isfinite(z)) {
                if (z > out.top1_z) {
                    out.top2_z = out.top1_z;
                    out.top1_z = z;
                    out.top1 = k;
                } else if (z > out.top2_z) {
                    out.top2_z = z;
                }
            }
        }
    }

    V71OorasuDecisionMeta extract_root_oorasu_only(const mahcu::State& root, int hero) {
        root_batch.upload_state_broadcast_async(root, 1, stream);
        const std::uint32_t z32 = 0U;
        const std::uint16_t z16 = 0U;
        const auto hs8 = static_cast<std::uint8_t>(hero);
        cp_async(d_root_row0, &z32, sizeof(z32), cudaMemcpyHostToDevice, stream);
        cp_async(d_root_slot0, &z16, sizeof(z16), cudaMemcpyHostToDevice, stream);
        cp_async(d_root_seat0, &hs8, sizeof(hs8), cudaMemcpyHostToDevice, stream);
        cuda_check(
            cudaMemsetAsync(d_oorasu_any, 0, sizeof(std::uint32_t), stream),
            "r1 oorasu zero"
        );
        root_batch.extract_v71_oorasu_meta_async(
            d_root_row0,
            d_root_slot0,
            d_root_seat0,
            1,
            d_oorasu_meta,
            d_oorasu_any,
            stream
        );
        mahcu::MahcuOorasuMeta h_ometa{};
        cp_async(&h_ometa, d_oorasu_meta, sizeof(h_ometa), cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "r1 oorasu only sync");
        return convert_oorasu_meta(h_ometa);
    }

    RootEvalOut hydrate_precomputed_root(
        const mahcu::State& root,
        int hero,
        bool is_all_last,
        bool need_magnet,
        const V71PrecomputedRoot& pre
    ) {
        RootEvalOut out{};
        out.lc = pre.lc;
        out.has_beliefs = pre.has_beliefs;
        out.raw_logits = pre.raw_logits;
        out.raw_desc = pre.raw_desc;
        out.b1 = pre.b1;
        out.b2a = pre.b2a;
        out.b2b = pre.b2b;
        populate_root_summary(out);
        if (is_all_last) {
            out.ometa = extract_root_oorasu_only(root, hero);
        }
        if (need_magnet && out.lc > 0) {
            root_batch.upload_state_broadcast_async(root, 1, stream);
            cuda_check(
                cudaMemsetAsync(root_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
                "r1 mag root zero"
            );
            root_batch.encode_packet_v71_async(root_turn, stream);
            kernels::launch_v71_bc_gather_minibatch(
                {1, static_cast<int>(kTokFloats), static_cast<int>(kMaxCandPerDec)},
                root_gv,
                stream
            );
        }
        return out;
    }

    RootEvalOut eval_root_with_beliefs(const mahcu::State& root, int hero, bool is_all_last) {
        RootEvalOut out{};
        root_batch.upload_state_broadcast_async(root, 1, stream);
        cuda_check(
            cudaMemsetAsync(root_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
            "r1 root zero"
        );
        root_batch.encode_packet_v71_async(root_turn, stream);

        std::array<std::uint32_t, 3> h_rcur{};
        cp_async(
            h_rcur.data(),
            root_turn.d_dec_cursor,
            3U * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 root cur sync");
        const int lc = static_cast<int>(h_rcur[1]);
        if (h_rcur[0] == 0U || lc <= 0) {
            return out;
        }
        out.lc = lc;

        kernels::launch_v71_bc_gather_minibatch(
            {1, static_cast<int>(kTokFloats), static_cast<int>(kMaxCandPerDec)},
            root_gv,
            stream
        );
        V71ForwardInputs rfi{};
        rfi.tokens_f32 = root_gv.dst_tok_f32;
        rfi.desc_i8 = root_gv.dst_desc;
        rfi.offsets = root_gv.dst_off;
        rfi.legal_count = root_gv.dst_lc;
        rfi.batch = 1;
        rfi.total_cands = lc;
        rfi.cand_cap = lc;
        rfi.expect_backward = false;
        rfi.run_critic = false;
        rfi.run_value_hl = false;

        V71ForwardOutputs rfo{};
        rfo.logits_out = d_root_logits;
        out.has_beliefs = actor->config().enable_belief_heads;
        if (out.has_beliefs) {
            rfo.b1_logits_out = d_b1_logits;
            rfo.b2a_logits_out = d_b2a_logits;
            rfo.b2b_logits_out = d_b2b_logits;
        }
        runner.forward(*actor, root_ws, rfi, rfo, stream);

        out.raw_logits.assign(static_cast<std::size_t>(lc), 0.0F);
        out.raw_desc.assign(static_cast<std::size_t>(lc) * kActionWidth, 0);
        cp_async(
            out.raw_logits.data(),
            d_root_logits,
            out.raw_logits.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(
            out.raw_desc.data(),
            root_gv.dst_desc,
            out.raw_desc.size(),
            cudaMemcpyDeviceToHost,
            stream
        );
        if (out.has_beliefs) {
            cp_async(
                out.b1.data(),
                d_b1_logits,
                out.b1.size() * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_async(
                out.b2a.data(),
                d_b2a_logits,
                out.b2a.size() * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_async(
                out.b2b.data(),
                d_b2b_logits,
                out.b2b.size() * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
        }

        mahcu::MahcuOorasuMeta h_ometa{};
        if (is_all_last) {
            const std::uint32_t z32 = 0U;
            const std::uint16_t z16 = 0U;
            const auto hs8 = static_cast<std::uint8_t>(hero);
            cp_async(d_root_row0, &z32, sizeof(z32), cudaMemcpyHostToDevice, stream);
            cp_async(d_root_slot0, &z16, sizeof(z16), cudaMemcpyHostToDevice, stream);
            cp_async(d_root_seat0, &hs8, sizeof(hs8), cudaMemcpyHostToDevice, stream);
            cuda_check(
                cudaMemsetAsync(d_oorasu_any, 0, sizeof(std::uint32_t), stream),
                "r1 oorasu zero"
            );
            root_batch.extract_v71_oorasu_meta_async(
                d_root_row0,
                d_root_slot0,
                d_root_seat0,
                1,
                d_oorasu_meta,
                d_oorasu_any,
                stream
            );
            cp_async(&h_ometa, d_oorasu_meta, sizeof(h_ometa), cudaMemcpyDeviceToHost, stream);
        }
        cuda_check(cudaStreamSynchronize(stream), "r1 root d2h sync");
        out.ometa = convert_oorasu_meta(h_ometa);
        populate_root_summary(out);
        return out;
    }

    void upload_and_inject_sampled_worlds(const mahcu::State& root, int hero, int eff_k) {
        worlds_batch.upload_state_broadcast_async(root, eff_k, stream);
        cp_async(
            d_opp_hands,
            sampled.opp_hands_3x34.data(),
            sampled.opp_hands_3x34.size(),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(
            d_opp_aka,
            sampled.opp_aka_3x3.data(),
            sampled.opp_aka_3x3.size(),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(
            d_wall_bag,
            sampled.wall_bag_34.data(),
            sampled.wall_bag_34.size(),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(
            d_wall_aka,
            sampled.wall_aka_3.data(),
            sampled.wall_aka_3.size(),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(
            d_world_seeds,
            sampled.world_seeds.data(),
            sampled.world_seeds.size() * sizeof(std::uint64_t),
            cudaMemcpyHostToDevice,
            stream
        );
        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_opp_hands;
        iv.opp_aka_3x3 = d_opp_aka;
        iv.wall_bag_34 = d_wall_bag;
        iv.wall_aka_3 = d_wall_aka;
        iv.world_seeds = d_world_seeds;
        iv.hero_seat = hero;
        iv.num_worlds = eff_k;
        worlds_batch.inject_belief_worlds_async(iv, stream);
    }

    void sample_crn_grouped_worlds(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        std::uint64_t turn_seed,
        int cur_k,
        int n_groups
    ) {
        const int eff_k = std::clamp(cur_k, 1, max_k);
        const int g_n = std::clamp(n_groups, 1, eff_k);
        const int base_k = std::max(1, eff_k / g_n);
        V71BeliefSampleResult base{};
        sample_v71_belief_worlds_host(
            root,
            hero,
            re.has_beliefs ? re.b1.data() : nullptr,
            re.has_beliefs ? re.b2a.data() : nullptr,
            re.has_beliefs ? re.b2b.data() : nullptr,
            base_k,
            turn_seed,
            base
        );
        const auto ek = static_cast<std::size_t>(eff_k);
        sampled.num_worlds = eff_k;
        sampled.opp_hands_3x34.resize(ek * 3U * mahcu::kTileTypes);
        sampled.opp_aka_3x3.resize(ek * 3U * 3U);
        sampled.wall_bag_34.resize(ek * mahcu::kTileTypes);
        sampled.wall_aka_3.resize(ek * 3U);
        sampled.world_seeds.resize(ek);
        sampled.tenpai_worlds = base.tenpai_worlds;
        for (int k = 0; k < eff_k; ++k) {
            const auto ku = static_cast<std::size_t>(k);
            const auto bu = static_cast<std::size_t>(k % base_k);
            std::copy_n(
                base.opp_hands_3x34.data() + bu * 3U * mahcu::kTileTypes,
                3U * mahcu::kTileTypes,
                sampled.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes
            );
            std::copy_n(
                base.opp_aka_3x3.data() + bu * 3U * 3U,
                3U * 3U,
                sampled.opp_aka_3x3.data() + ku * 3U * 3U
            );
            std::copy_n(
                base.wall_bag_34.data() + bu * mahcu::kTileTypes,
                mahcu::kTileTypes,
                sampled.wall_bag_34.data() + ku * mahcu::kTileTypes
            );
            std::copy_n(base.wall_aka_3.data() + bu * 3U, 3U, sampled.wall_aka_3.data() + ku * 3U);
            sampled.world_seeds[ku] = base.world_seeds[bu];
        }
        upload_and_inject_sampled_worlds(root, hero, eff_k);
    }

    mahcu::DealInTable34 sample_inject_and_dealin(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        std::uint64_t turn_seed,
        int cur_k,
        V71Rung1SearchStats& stats
    ) {
        using Clock = std::chrono::steady_clock;
        const auto t_ws0 = Clock::now();
        const int eff_k = std::clamp(cur_k, 1, max_k);
        sample_v71_belief_worlds_host(
            root,
            hero,
            re.has_beliefs ? re.b1.data() : nullptr,
            re.has_beliefs ? re.b2a.data() : nullptr,
            re.has_beliefs ? re.b2b.data() : nullptr,
            eff_k,
            turn_seed,
            sampled
        );
        upload_and_inject_sampled_worlds(root, hero, eff_k);
        stats.world_sample_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - t_ws0).count();

        const auto t_di0 = Clock::now();
        worlds_batch.compute_analytical_dealin_table_async(hero, eff_k, d_dealin, stream);
        mahcu::DealInTable34 h_dealin{};
        cp_async(&h_dealin, d_dealin, sizeof(h_dealin), cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "r1 dealin sync");
        stats.dealin_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_di0).count();
        return h_dealin;
    }

    struct ObsOppInfo {
        int opp = -1;
        int rel = 0;
        bool is_riichi = false;
        int r_idx = -1;
        int obs_t37 = -1;
        bool obs_tsumo = false;
        int post_turns = 0;
    };

    [[nodiscard]] static std::vector<ObsOppInfo> collect_obs_opps(
        const mahcu::State& root,
        int hero,
        bool include_tedashi
    ) {
        std::vector<ObsOppInfo> out;
        out.reserve(3U);
        for (int rel = 0; rel < 3; ++rel) {
            const int opp = (hero + 1 + rel) & 3;
            const int dc =
                std::clamp<int>(root.players.discard_counts[opp], 0, mahcu::kMaxRiverTiles);
            if (dc <= 0) {
                continue;
            }
            if (root.players.riichi[opp] != 0) {
                if (root.players.n_kan[opp] > 0) {
                    continue;
                }
                ObsOppInfo info{};
                info.opp = opp;
                info.rel = rel;
                info.is_riichi = true;
                for (int r = 0; r < dc; ++r) {
                    const mahcu::u16 e = root.players.river[opp][r];
                    if (e != mahcu::kEmptyRiver && mahcu::river_is_riichi(e)) {
                        info.r_idx = r;
                        info.obs_t37 = mahcu::river_tile(e);
                        info.obs_tsumo = mahcu::river_is_tsumogiri(e);
                        break;
                    }
                }
                if (info.r_idx >= 0 && info.obs_t37 >= 0 &&
                    info.obs_t37 < mahcu::kTileTypesWithRed) {
                    info.post_turns = std::max(0, dc - info.r_idx);
                    out.push_back(info);
                }
            } else if (include_tedashi) {
                const mahcu::u16 last_e = root.players.river[opp][dc - 1];
                if (last_e == mahcu::kEmptyRiver || mahcu::river_is_tsumogiri(last_e)) {
                    continue;
                }
                const int t37 = mahcu::river_tile(last_e);
                if (t37 >= 0 && t37 < mahcu::kTileTypesWithRed) {
                    ObsOppInfo info{};
                    info.opp = opp;
                    info.rel = rel;
                    info.is_riichi = false;
                    info.r_idx = dc - 1;
                    info.obs_t37 = t37;
                    info.obs_tsumo = false;
                    info.post_turns = 0;
                    out.push_back(info);
                }
            }
        }
        return out;
    }

    void build_obs_pre_states(
        const mahcu::State& root,
        const V71BeliefSampleResult& worlds_src,
        const ObsOppInfo& info,
        std::size_t k_sz,
        const mahcu::RuleConfig& rules,
        std::vector<mahcu::State>& pre_states
    ) const {
        const int obs_face = mahcu::to_tile_type(info.obs_t37);
        const bool obs_red = mahcu::is_red_tile(info.obs_t37);
        pre_states.assign(k_sz, root);
        for (std::size_t k = 0U; k < k_sz; ++k) {
            mahcu::State& st = pre_states[k];
            st.current_player = static_cast<mahcu::i8>(info.opp);
            st.round.target = -1;
            st.round.last_player = -1;
            st.round.is_haitei = false;
            st.round.can_after_kan = false;
            if (info.is_riichi) {
                st.round.next_deck_ix = std::min<mahcu::i32>(
                    mahcu::kFirstDrawIndex,
                    std::max<mahcu::i32>(
                        st.round.next_deck_ix + 4 * info.post_turns,
                        static_cast<mahcu::i32>(st.round.last_deck_ix) + 4
                    )
                );
                st.players.riichi[info.opp] = 0;
                st.players.ippatsu[info.opp] = 0;
                st.round.score[info.opp] = static_cast<mahcu::i32>(st.round.score[info.opp] + 10);
                if (st.round.kyotaku > 0) {
                    --st.round.kyotaku;
                }
            }
            for (int r = info.r_idx; r < mahcu::kMaxRiverTiles; ++r) {
                st.players.river[info.opp][r] = mahcu::kEmptyRiver;
            }
            st.players.discard_counts[info.opp] = static_cast<mahcu::i8>(info.r_idx);

            std::fill_n(st.players.hand[info.opp], mahcu::kTileTypes, static_cast<mahcu::i8>(0));
            std::fill_n(
                st.players.hand_with_red[info.opp],
                mahcu::kTileTypesWithRed,
                static_cast<mahcu::i8>(0)
            );
            const std::size_t h_base =
                (k * 3U + static_cast<std::size_t>(info.rel)) * mahcu::kTileTypes;
            const std::size_t a_base = (k * 3U + static_cast<std::size_t>(info.rel)) * 3U;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                const auto cnt = static_cast<mahcu::i8>(
                    worlds_src.opp_hands_3x34[h_base + static_cast<std::size_t>(f)]
                );
                st.players.hand[info.opp][f] = cnt;
                st.players.hand_with_red[info.opp][f] = cnt;
            }
            static constexpr std::array<int, 3> kR5{4, 13, 22};
            for (int s_i = 0; s_i < 3; ++s_i) {
                if (worlds_src.opp_aka_3x3[a_base + static_cast<std::size_t>(s_i)] != 0U &&
                    st.players.hand_with_red[info.opp][kR5[static_cast<std::size_t>(s_i)]] > 0) {
                    --st.players.hand_with_red[info.opp][kR5[static_cast<std::size_t>(s_i)]];
                    st.players.hand_with_red[info.opp][mahcu::kTileTypes + s_i] = 1;
                }
            }
            if (st.players.hand[info.opp][obs_face] < 4) {
                ++st.players.hand[info.opp][obs_face];
                if (obs_red && st.players.hand_with_red[info.opp][info.obs_t37] == 0) {
                    ++st.players.hand_with_red[info.opp][info.obs_t37];
                } else {
                    ++st.players.hand_with_red[info.opp][obs_face];
                }
            }

            int draw_t37 = info.obs_t37;
            if (!info.obs_tsumo) {
                for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
                    if (t != info.obs_t37 && st.players.hand_with_red[info.opp][t] > 0) {
                        draw_t37 = t;
                        break;
                    }
                }
            }
            st.round.last_draw = static_cast<mahcu::i8>(draw_t37);
            const int live_left = std::max(
                info.is_riichi ? 4 : 1,
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1
            );
            mahcu::mask_after_draw(
                *tables_ptr,
                st,
                st.players.hand_with_red[info.opp],
                info.opp,
                draw_t37,
                rules,
                live_left,
                st.legal_action_mask
            );
            std::copy_n(
                st.legal_action_mask,
                mahcu::kMaxActions,
                st.players.legal_action_mask[info.opp]
            );
        }
    }

    // Scores sum_o log P_actor(a_o^obs | world_k) across all cur_k worlds in worlds_src.
    std::vector<double> eval_obs_loglik_batch(
        const mahcu::State& root,
        const V71BeliefSampleResult& worlds_src,
        int cur_k,
        const std::vector<ObsOppInfo>& obs_opps
    ) {
        const auto k_sz = static_cast<std::size_t>(cur_k);
        std::vector<double> logw(k_sz, 0.0);
        const mahcu::RuleConfig default_rules{};
        std::vector<mahcu::State> pre_states;
        std::vector<std::uint32_t> sir_rows;
        std::vector<int> sir_slots;

        for (const ObsOppInfo& info : obs_opps) {
            const int target_act =
                info.is_riichi ? (mahcu::kActionRiichiDiscardFirst + info.obs_t37) : info.obs_t37;
            build_obs_pre_states(root, worlds_src, info, k_sz, default_rules, pre_states);
            tiled_batch.upload_states_async(pre_states.data(), cur_k, stream);
            cuda_check(
                cudaMemsetAsync(roll_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
                "r1 obs zero"
            );
            tiled_batch.encode_packet_v71_async(roll_turn, stream);
            cp_async(
                h_bcur_pin.data(),
                roll_turn.d_dec_cursor,
                3U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_async(
                h_roll_slot.data(),
                roll_turn.slot,
                k_sz * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 obs cur+slot sync");
            const int nd = std::min(cur_k, static_cast<int>(h_bcur_pin[0]));
            if (nd <= 0) {
                continue;
            }
            sir_rows.clear();
            sir_slots.clear();
            sir_rows.reserve(static_cast<std::size_t>(nd));
            sir_slots.reserve(static_cast<std::size_t>(nd));
            for (int d = 0; d < nd; ++d) {
                const int sl = static_cast<int>(h_roll_slot[static_cast<std::size_t>(d)]);
                if (sl >= 0 && sl < cur_k) {
                    sir_rows.push_back(static_cast<std::uint32_t>(d));
                    sir_slots.push_back(sl);
                }
            }
            const std::uint32_t na = gather_roll_rows_sync(sir_rows);
            if (na == 0U) {
                continue;
            }
            roll_ws.bind_for(*actor);
            V71ForwardInputs sfi{};
            sfi.tokens_f32 = roll_gv.dst_tok_f32;
            sfi.desc_i8 = roll_gv.dst_desc;
            sfi.offsets = roll_gv.dst_off;
            sfi.legal_count = roll_gv.dst_lc;
            sfi.batch = static_cast<int>(sir_rows.size());
            sfi.total_cands = static_cast<int>(na);
            sfi.cand_cap = static_cast<int>(na);
            sfi.expect_backward = false;
            sfi.run_critic = false;
            sfi.run_value_hl = false;
            V71ForwardOutputs sfo{};
            sfo.logits_out = d_roll_logits;
            runner.forward(*actor, roll_ws.workspace(), sfi, sfo, stream);
            cp_async(
                h_roll_logits.data(),
                d_roll_logits,
                static_cast<std::size_t>(na) * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 obs fwd sync");

            std::vector<double> world_p(k_sz, 1.0e-4);
            const auto nr = static_cast<int>(sir_rows.size());
            for (int r = 0; r < nr; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                const int sl = sir_slots[ru];
                const auto off = static_cast<std::size_t>(h_roll_off[ru]);
                const int dlc = static_cast<int>(h_roll_lc[ru]);
                float mz = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < dlc; ++c) {
                    const float z = h_roll_logits[off + static_cast<std::size_t>(c)];
                    if (std::isfinite(z)) {
                        mz = std::max(mz, z);
                    }
                }
                if (!std::isfinite(mz)) {
                    continue;
                }
                double sum_e = 0.0;
                double tgt_e = 0.0;
                for (int c = 0; c < dlc; ++c) {
                    const float z = h_roll_logits[off + static_cast<std::size_t>(c)];
                    if (!std::isfinite(z)) {
                        continue;
                    }
                    const double e = std::exp(static_cast<double>(z - mz));
                    sum_e += e;
                    const int aid = static_cast<int>(static_cast<std::uint8_t>(
                        h_roll_desc[(off + static_cast<std::size_t>(c)) * kActionWidth]
                    ));
                    if (aid == target_act ||
                        (info.is_riichi && info.obs_tsumo &&
                         aid == mahcu::kActionRiichiTsumogiri)) {
                        tgt_e += e;
                    }
                }
                if (sum_e > 0.0) {
                    world_p[static_cast<std::size_t>(sl)] = std::max(tgt_e / sum_e, 1.0e-4);
                }
            }
            for (std::size_t k = 0U; k < k_sz; ++k) {
                logw[k] += std::log(world_p[k]);
            }
        }
        return logw;
    }

    // Hybrid Independent-MH + physical RingSwap Metropolis-Hastings belief refiner (arXiv:2311.14651)
    // with Obscuro B.3.2 defensive prior-anchor worlds. Refines `sampled` in place and re-injects.
    void refine_worlds_mcmc(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        std::uint64_t seed,
        int cur_k,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        if (cfg.mcmc_steps <= 0 || cur_k < 4 || tables_ptr == nullptr) {
            return;
        }
        const std::vector<ObsOppInfo> obs_opps = collect_obs_opps(root, hero, cfg.mcmc_tedashi);
        if (obs_opps.empty()) {
            return;
        }
        std::vector<int> tedashi_rels;
        std::uint8_t non_rii_mask = 0U;
        for (int rel = 0; rel < 3; ++rel) {
            const int opp = (hero + 1 + rel) & 3;
            if (root.players.riichi[opp] == 0) {
                non_rii_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(rel));
            }
        }
        for (const ObsOppInfo& o : obs_opps) {
            if (!o.is_riichi) {
                tedashi_rels.push_back(o.rel);
            }
        }

        const int anchor_k = std::clamp(
            static_cast<int>(
                std::floor(std::clamp(cfg.mcmc_anchor_frac, 0.0F, 0.9F) * static_cast<float>(cur_k))
            ),
            0,
            cur_k - 1
        );
        const int anchor_stride = (anchor_k > 0) ? std::max(1, cur_k / anchor_k) : 0;
        auto is_anchor_world = [&](int k) noexcept -> bool {
            return anchor_stride > 0 && (k % anchor_stride) == 0;
        };
        std::vector<double> cur_ll = eval_obs_loglik_batch(root, sampled, cur_k, obs_opps);
        V71BeliefSampleResult prop{};
        std::vector<float> log_pr(static_cast<std::size_t>(cur_k), 0.0F);
        bool any_accepted = false;

        for (int step = 0; step < cfg.mcmc_steps; ++step) {
            const std::uint64_t sseed =
                seed ^ (static_cast<std::uint64_t>(step + 1) * std::uint64_t{0x94D049BB133111EB});
            const bool do_ringswap = ((step & 1) == 1) && !tedashi_rels.empty();
            std::ranges::fill(log_pr, 0.0F);
            if (!do_ringswap) {
                // Exact Independent-MH prior re-proposal: q(w') = P_prior(w') cancels analytically!
                sample_v71_belief_worlds_host(
                    root,
                    hero,
                    re.has_beliefs ? re.b1.data() : nullptr,
                    re.has_beliefs ? re.b2a.data() : nullptr,
                    re.has_beliefs ? re.b2b.data() : nullptr,
                    cur_k,
                    sseed,
                    prop
                );
            } else {
                // Exact physical-slot RingSwap local move on non-Riichi tedashi opponent(s).
                prop = sampled;
                const int tgt_rel =
                    tedashi_rels[static_cast<std::size_t>(step / 2) % tedashi_rels.size()];
                for (int k = 0; k < cur_k; ++k) {
                    if (is_anchor_world(k)) {
                        continue;
                    }
                    const auto ku = static_cast<std::size_t>(k);
                    log_pr[ku] = propose_v71_ringswap_world(
                        sampled,
                        k,
                        tgt_rel,
                        non_rii_mask,
                        re.has_beliefs ? re.b1.data() : nullptr,
                        sseed ^ (static_cast<std::uint64_t>(k) * std::uint64_t{0xBF58476D1CE4E5B9}),
                        prop.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes,
                        prop.opp_aka_3x3.data() + ku * 3U * 3U,
                        prop.wall_bag_34.data() + ku * mahcu::kTileTypes,
                        prop.wall_aka_3.data() + ku * 3U
                    );
                }
            }
            const std::vector<double> prop_ll = eval_obs_loglik_batch(root, prop, cur_k, obs_opps);
            for (int k = 0; k < cur_k; ++k) {
                if (is_anchor_world(k)) {
                    continue;
                }
                const auto ku = static_cast<std::size_t>(k);
                ++stats.mcmc_proposals;
                const double log_a = (prop_ll[ku] - cur_ll[ku]) + static_cast<double>(log_pr[ku]);
                const double u = std::max(crn_unit_uniform(sseed, k, step, hero), 1.0e-12);
                if (log_a >= 0.0 || std::log(u) < log_a) {
                    std::copy_n(
                        prop.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes,
                        3U * mahcu::kTileTypes,
                        sampled.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes
                    );
                    std::copy_n(
                        prop.opp_aka_3x3.data() + ku * 3U * 3U,
                        3U * 3U,
                        sampled.opp_aka_3x3.data() + ku * 3U * 3U
                    );
                    std::copy_n(
                        prop.wall_bag_34.data() + ku * mahcu::kTileTypes,
                        mahcu::kTileTypes,
                        sampled.wall_bag_34.data() + ku * mahcu::kTileTypes
                    );
                    std::copy_n(
                        prop.wall_aka_3.data() + ku * 3U,
                        3U,
                        sampled.wall_aka_3.data() + ku * 3U
                    );
                    cur_ll[ku] = prop_ll[ku];
                    ++stats.mcmc_accepts;
                    any_accepted = true;
                }
            }
        }
        ++stats.mcmc_turns;
        if (any_accepted) {
            upload_and_inject_sampled_worlds(root, hero, cur_k);
        }
    }

    // Exact Bayesian Policy-Likelihood belief reweighting (Defensive IS) for Riichi (+ optional
    // non-Riichi latest tedashi) opponents.
    std::vector<float> compute_sir_riichi_weights(
        const mahcu::State& root,
        int hero,
        int cur_k,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        const auto k_sz = static_cast<std::size_t>(cur_k);
        std::vector<float> w_out(k_sz, 1.0F / static_cast<float>(cur_k));
        if ((!cfg.enable_sir_riichi && !cfg.enable_sir_tedashi) || cur_k <= 1 ||
            tables_ptr == nullptr) {
            return w_out;
        }
        const std::vector<ObsOppInfo> obs_opps =
            collect_obs_opps(root, hero, cfg.enable_sir_tedashi);
        if (obs_opps.empty()) {
            return w_out;
        }
        const std::vector<double> logw = eval_obs_loglik_batch(root, sampled, cur_k, obs_opps);
        double mean_lw = 0.0;
        for (double lw : logw) {
            mean_lw += lw;
        }
        mean_lw /= static_cast<double>(cur_k);
        const auto lo = static_cast<double>(std::max(cfg.sir_clip_lo, 1.0e-3F));
        const auto hi = static_cast<double>(std::max(cfg.sir_clip_hi, cfg.sir_clip_lo));
        double sum_w = 0.0;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            const double r = std::clamp(std::exp(logw[k] - mean_lw), lo, hi);
            w_out[k] = static_cast<float>(r);
            sum_w += r;
        }
        const float inv =
            (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : (1.0F / static_cast<float>(cur_k));
        const float mix = std::clamp(cfg.sir_prior_mix, 0.0F, 1.0F);
        const float unif = 1.0F / static_cast<float>(cur_k);
        for (float& w : w_out) {
            w = (1.0F - mix) * (w * inv) + mix * unif;
        }
        ++stats.sir_reweighted_turns;
        return w_out;
    }

    std::vector<float> eval_magnet_root_logp(int lc) {
        if (!magnet_model || lc <= 0) {
            return {};
        }
        roll_ws.bind_for(*magnet_model);
        V71ForwardInputs mfi{};
        mfi.tokens_f32 = root_gv.dst_tok_f32;
        mfi.desc_i8 = root_gv.dst_desc;
        mfi.offsets = root_gv.dst_off;
        mfi.legal_count = root_gv.dst_lc;
        mfi.batch = 1;
        mfi.total_cands = lc;
        mfi.cand_cap = lc;
        mfi.expect_backward = false;
        mfi.run_critic = false;
        mfi.run_value_hl = false;
        V71ForwardOutputs mfo{};
        mfo.logits_out = d_root_logits;
        runner.forward(*magnet_model, roll_ws.workspace(), mfi, mfo, stream);
        std::vector<float> h_mz(static_cast<std::size_t>(lc), 0.0F);
        cp_async(
            h_mz.data(),
            d_root_logits,
            h_mz.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 magnet d2h sync");
        return log_softmax_vec(h_mz);
    }

    void eval_staged_priv_leaves(
        const std::vector<int>& priv_lanes,
        const std::array<float, 4>& qk_start,
        float ppo_lambda,
        float public_leaf_blend,
        std::vector<float>& lane_util
    ) {
        if (priv_lanes.empty()) {
            return;
        }
        const auto np = static_cast<int>(priv_lanes.size());
        const float w_pub = std::clamp(public_leaf_blend, 0.0F, 1.0F);
        const float w_priv = 1.0F - w_pub;
        std::vector<float> u_priv(priv_lanes.size(), 0.0F);
        if (w_priv > 0.0F) {
            roll_ws.bind_for(*priv);
            V71ForwardInputs pfi{};
            pfi.tokens_f32 = d_priv_tok_f32;
            pfi.priv_feats_f32 = d_priv_feat_f32;
            pfi.batch = np;
            pfi.expect_backward = false;
            pfi.run_critic = true;
            pfi.run_value_hl = false;
            V71ForwardOutputs pfo{};
            pfo.value_4c_out = d_priv_v4_out;
            runner.forward(*priv, roll_ws.workspace(), pfi, pfo, stream);
            cp_async(
                h_priv_v4.data(),
                d_priv_v4_out,
                static_cast<std::size_t>(np) * 4U * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 priv sync");
            for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
                const std::array<float, 4> p4 =
                    residual_softmax4(h_priv_v4.data() + i * 4U, qk_start);
                u_priv[i] = p4_util_10d(p4, ppo_lambda);
            }
        }
        if (w_pub > 0.0F) {
            roll_ws.bind_for(*actor);
            V71ForwardInputs afi{};
            afi.tokens_f32 = d_priv_tok_f32;
            afi.priv_feats_f32 = nullptr;
            afi.batch = np;
            afi.expect_backward = false;
            afi.run_critic = true;
            afi.run_value_hl = false;
            V71ForwardOutputs afo{};
            afo.value_4c_out = d_priv_v4_out;
            runner.forward(*actor, roll_ws.workspace(), afi, afo, stream);
            cp_async(
                h_priv_v4.data(),
                d_priv_v4_out,
                static_cast<std::size_t>(np) * 4U * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 pub leaf sync");
            const std::array<float, 4> no_res{0.0F, 0.0F, 0.0F, 0.0F};
            for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
                const std::array<float, 4> p4 =
                    residual_softmax4(h_priv_v4.data() + i * 4U, no_res);
                const float up = p4_util_10d(p4, ppo_lambda);
                lane_util[static_cast<std::size_t>(priv_lanes[i])] =
                    w_priv * u_priv[i] + w_pub * up;
            }
        } else {
            for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
                lane_util[static_cast<std::size_t>(priv_lanes[i])] = u_priv[i];
            }
        }
    }

    static double crn_unit_uniform(std::uint64_t seed, int world_k, int ply, int seat) noexcept {
        std::uint64_t x = seed ^
            (static_cast<std::uint64_t>(world_k) * std::uint64_t{0x9E3779B97F4A7C15}) ^
            (static_cast<std::uint64_t>(ply * 4 + seat) * std::uint64_t{0xBF58476D1CE4E5B9});
        x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
        x ^= (x >> 31U);
        return static_cast<double>(x >> 11U) * (1.0 / 9007199254740992.0);
    }

    struct RolloutPickCtx {
        int total_b = 0;
        int eff_k = 0;
        int hero = 0;
        int ply = 0;
        std::uint64_t turn_seed = 0ULL;
        float opp_temp = 0.0F;
        int sepot_groups = 0;
        float sepot_bias = 1.25F;
        int hero_sepot_plan = 0;
    };

    [[nodiscard]] static float sepot_hero_logit_delta(
        std::uint8_t kind,
        int act_id,
        int plan,
        float b
    ) noexcept {
        if (plan <= 0 || b <= 0.0F || kind == kDescKindRon || kind == kDescKindTsumo) {
            return 0.0F;
        }
        const bool is_call = (kind >= kDescKindCallFirst && kind <= kDescKindCallLast);
        const bool is_riichi = (kind == kDescKindRiichi);
        if (plan == 1) {  // Committed Push / Speed Attack
            if (is_riichi) {
                return b;
            }
            if (is_call) {
                return 0.5F * b;
            }
            if (act_id == mahcu::kActionPass) {
                return -0.35F * b;
            }
        } else if (plan == 2) {  // Committed Fold / Tight Defense
            if (is_riichi) {
                return -1.5F * b;
            }
            if (is_call) {
                return -1.5F * b;
            }
            if (act_id == mahcu::kActionPass) {
                return 0.8F * b;
            }
        }
        return 0.0F;
    }

    [[nodiscard]] static float sepot_logit_delta(
        std::uint8_t kind,
        int act_id,
        int style,
        float b
    ) noexcept {
        if (style <= 0 || b <= 0.0F || kind == kDescKindRon || kind == kDescKindTsumo) {
            return 0.0F;
        }
        const bool is_call = (kind >= kDescKindCallFirst && kind <= kDescKindCallLast);
        const bool is_riichi = (kind == kDescKindRiichi);
        if (style == 1) {  // Speed / Aggressive Caller
            if (is_call) {
                return b;
            }
            if (act_id == mahcu::kActionPass) {
                return -0.5F * b;
            }
        } else if (style == 2) {  // Menzen / Stealth Dama Ambush
            if (is_call) {
                return -1.2F * b;
            }
            if (is_riichi) {
                return -b;
            }
        } else if (style == 3) {  // Hyper-Push / Relentless Riichi
            if (is_riichi) {
                return b;
            }
            if (is_call) {
                return 0.4F * b;
            }
        }
        return 0.0F;
    }

    void pick_actions_for_bucket(
        const std::vector<int>& slots,
        const std::vector<int>& src_rs,
        const RolloutPickCtx& ctx
    ) {
        const auto nr = static_cast<int>(slots.size());
        const bool stoch = (ctx.opp_temp > 1.0e-4F);
        std::size_t logit_off = 0U;
        for (int r = 0; r < nr; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const int sl = slots[ru];
            const auto sru = static_cast<std::size_t>(src_rs[ru]);
            const auto desc_off = static_cast<std::size_t>(h_roll_off[sru]);
            const int dlc = static_cast<int>(h_roll_lc[sru]);
            const std::size_t cur_lo = logit_off;
            logit_off += static_cast<std::size_t>(std::max(0, dlc));
            if (sl < 0 || sl >= ctx.total_b || dlc <= 0) {
                continue;
            }
            const int wk = (ctx.eff_k > 0) ? (sl % ctx.eff_k) : sl;
            const int seat =
                static_cast<int>(h_lane_meta[static_cast<std::size_t>(sl)].current_player) & 3;
            const int style = (ctx.sepot_groups > 1 && seat != ctx.hero && ctx.eff_k > 0)
                ? (std::clamp((wk * ctx.sepot_groups) / ctx.eff_k, 0, ctx.sepot_groups - 1) & 3)
                : 0;
            const int h_plan = (seat == ctx.hero) ? ctx.hero_sepot_plan : 0;
            auto eff_logit = [&](int k) noexcept -> float {
                const float z = h_roll_logits[cur_lo + static_cast<std::size_t>(k)];
                if (!std::isfinite(z) || (style == 0 && h_plan == 0)) {
                    return z;
                }
                const auto cr = (desc_off + static_cast<std::size_t>(k)) * kActionWidth;
                const int act_id = static_cast<int>(static_cast<std::uint8_t>(h_roll_desc[cr]));
                const auto kind = static_cast<std::uint8_t>(h_roll_desc[cr + 1U]);
                return z +
                    ((h_plan > 0) ? sepot_hero_logit_delta(kind, act_id, h_plan, ctx.sepot_bias)
                                  : sepot_logit_delta(kind, act_id, style, ctx.sepot_bias));
            };
            int bk = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < dlc; ++k) {
                const float z = eff_logit(k);
                if (std::isfinite(z) && z > bv) {
                    bv = z;
                    bk = k;
                }
            }
            if (stoch && dlc > 1 && std::isfinite(bv)) {
                double sum = 0.0;
                const double inv_t = 1.0 / static_cast<double>(ctx.opp_temp);
                for (int k = 0; k < dlc; ++k) {
                    const float z = eff_logit(k);
                    if (std::isfinite(z)) {
                        sum += std::exp(static_cast<double>(z - bv) * inv_t);
                    }
                }
                if (sum > 0.0) {
                    const double u = crn_unit_uniform(ctx.turn_seed, wk, ctx.ply, seat) * sum;
                    double acc = 0.0;
                    for (int k = 0; k < dlc; ++k) {
                        const float z = eff_logit(k);
                        if (!std::isfinite(z)) {
                            continue;
                        }
                        acc += std::exp(static_cast<double>(z - bv) * inv_t);
                        if (acc >= u) {
                            bk = k;
                            break;
                        }
                    }
                }
            }
            const auto cr = (desc_off + static_cast<std::size_t>(bk)) * kActionWidth;
            h_roll_actions[static_cast<std::size_t>(sl)] =
                static_cast<mahcu::i32>(static_cast<std::uint8_t>(h_roll_desc[cr]));
        }
    }

    void forward_bucket_and_pick(
        const V71PolicyParams& model,
        const std::vector<std::uint32_t>& rows,
        const std::vector<int>& slots,
        const std::vector<int>& src_rs,
        bool already_gathered,
        std::uint32_t gathered_na,
        const RolloutPickCtx& ctx
    ) {
        if (rows.empty()) {
            return;
        }
        std::uint32_t na = gathered_na;
        if (!already_gathered) {
            // Host already has exact per-row legal counts & descriptors from active_rows gather;
            // compute exact prefix-sum total_cands on host and launch gather+forward back-to-back
            // with ZERO intermediate cudaStreamSynchronize and ZERO redundant D2H desc copies!
            na = 0U;
            for (int sr : src_rs) {
                na += static_cast<std::uint32_t>(h_roll_lc[static_cast<std::size_t>(sr)]);
            }
            if (na == 0U) {
                return;
            }
            na = std::min<std::uint32_t>(na, static_cast<std::uint32_t>(roll_act_cap));
            cp_async(
                d_seq_idx,
                rows.data(),
                rows.size() * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                stream
            );
            cuda_check(
                cudaMemsetAsync(roll_gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
                "r1 bucket gather zero"
            );
            kernels::launch_v71_bc_gather_minibatch(
                {static_cast<int>(rows.size()), static_cast<int>(kTokFloats), roll_act_cap},
                roll_gv,
                stream
            );
        }
        if (na == 0U) {
            return;
        }
        roll_ws.bind_for(model);
        V71ForwardInputs bfi{};
        bfi.tokens_f32 = roll_gv.dst_tok_f32;
        bfi.desc_i8 = roll_gv.dst_desc;
        bfi.offsets = roll_gv.dst_off;
        bfi.legal_count = roll_gv.dst_lc;
        bfi.batch = static_cast<int>(rows.size());
        bfi.total_cands = static_cast<int>(na);
        bfi.cand_cap = static_cast<int>(na);
        bfi.expect_backward = false;
        bfi.run_critic = false;
        bfi.run_value_hl = false;
        V71ForwardOutputs bfo{};
        bfo.logits_out = d_roll_logits;
        runner.forward(model, roll_ws.workspace(), bfi, bfo, stream);
        cp_async(
            h_roll_logits.data(),
            d_roll_logits,
            static_cast<std::size_t>(na) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 roll step sync");
        pick_actions_for_bucket(slots, src_rs, ctx);
    }

    [[nodiscard]] int effective_opp_groups(const V71Rung1SearchConfig& cfg) const noexcept {
        const int n_models = 1 + static_cast<int>(opp_models.size());
        const int base = (cfg.mixed_opp_seats && !opp_models.empty()) ? (n_models + 1) : n_models;
        return cfg.enable_sepot_styles ? std::max(4, base) : base;
    }

    [[nodiscard]] int effective_hero_plans(const V71Rung1SearchConfig& cfg) const noexcept {
        if (!cfg.enable_abd_hero_matrix) {
            return 1;
        }
        return hero_cont_ptrs.empty() ? 3 : (1 + static_cast<int>(hero_cont_ptrs.size()));
    }

    void step_rollout_actor_rows(
        const std::vector<std::uint32_t>& actor_rows,
        const std::vector<int>& actor_slots,
        const std::vector<int>& actor_src_rs,
        bool actor_rows_gathered,
        std::uint32_t na_act,
        int total_b,
        int eff_k,
        int hero,
        int ply,
        std::uint64_t turn_seed,
        bool use_multi_opp,
        int hero_plan,
        const V71Rung1SearchConfig& cfg
    ) {
        std::fill_n(h_roll_actions.begin(), total_b, static_cast<mahcu::i32>(mahcu::kActionPass));
        const int n_groups = use_multi_opp ? effective_opp_groups(cfg) : 1;
        const bool hero_uses_ckpt = (hero_plan > 0 && !hero_cont_ptrs.empty());
        const V71PolicyParams* hero_mdl =
            hero_uses_ckpt ? hero_cont_ptrs[static_cast<std::size_t>(hero_plan - 1)] : actor;
        RolloutPickCtx ctx{};
        ctx.total_b = total_b;
        ctx.eff_k = eff_k;
        ctx.hero = hero;
        ctx.ply = ply;
        ctx.turn_seed = turn_seed;
        ctx.opp_temp = cfg.rollout_opp_temp;
        ctx.sepot_groups = (use_multi_opp && cfg.enable_sepot_styles) ? n_groups : 0;
        ctx.sepot_bias = cfg.sepot_bias;
        ctx.hero_sepot_plan = (!hero_uses_ckpt && hero_plan > 0) ? hero_plan : 0;

        if ((!use_multi_opp || opp_models.empty()) && !hero_uses_ckpt) {
            forward_bucket_and_pick(
                *actor,
                actor_rows,
                actor_slots,
                actor_src_rs,
                actor_rows_gathered,
                na_act,
                ctx
            );
        } else {
            const int n_opp_m = (use_multi_opp && !opp_models.empty())
                ? (1 + static_cast<int>(opp_models.size()))
                : 1;
            const int n_buckets = n_opp_m + (hero_uses_ckpt ? 1 : 0);
            const int hero_bucket = hero_uses_ckpt ? n_opp_m : 0;
            std::vector<std::vector<std::uint32_t>> m_rows(static_cast<std::size_t>(n_buckets));
            std::vector<std::vector<int>> m_slots(static_cast<std::size_t>(n_buckets));
            std::vector<std::vector<int>> m_src_rs(static_cast<std::size_t>(n_buckets));
            for (std::size_t i = 0U; i < actor_rows.size(); ++i) {
                const int sl = actor_slots[i];
                const int seat =
                    static_cast<int>(h_lane_meta[static_cast<std::size_t>(sl)].current_player) & 3;
                int midx = hero_bucket;
                if (seat != hero) {
                    if (n_opp_m > 1 && eff_k > 0) {
                        const int wk = sl % eff_k;
                        const int g = std::clamp((wk * n_groups) / eff_k, 0, n_groups - 1);
                        if (cfg.mixed_opp_seats && g == n_opp_m) {
                            const int rel = (seat - hero + 4) & 3;
                            midx = ((rel - 1) + wk) % n_opp_m;
                        } else {
                            midx = g % n_opp_m;
                        }
                    } else {
                        midx = 0;
                    }
                }
                const auto umi = static_cast<std::size_t>(midx);
                m_rows[umi].push_back(actor_rows[i]);
                m_slots[umi].push_back(sl);
                m_src_rs[umi].push_back(actor_src_rs[i]);
            }
            for (int mi = 0; mi < n_buckets; ++mi) {
                const auto umi = static_cast<std::size_t>(mi);
                if (m_rows[umi].empty()) {
                    continue;
                }
                const V71PolicyParams& mdl = (hero_uses_ckpt && mi == hero_bucket)
                    ? *hero_mdl
                    : ((mi == 0) ? *actor : *opp_models[umi - 1U]);
                forward_bucket_and_pick(
                    mdl,
                    m_rows[umi],
                    m_slots[umi],
                    m_src_rs[umi],
                    /*already_gathered=*/false,
                    0U,
                    ctx
                );
            }
        }
        cp_async(
            d_roll_actions,
            h_roll_actions.data(),
            static_cast<std::size_t>(total_b) * sizeof(mahcu::i32),
            cudaMemcpyHostToDevice,
            stream
        );
        tiled_batch.step_cohort_async(d_roll_actions, stream, /*fused_riichi=*/true);
    }

    std::uint32_t gather_roll_rows_sync(const std::vector<std::uint32_t>& rows) {
        const auto nr = static_cast<int>(rows.size());
        if (nr <= 0) {
            return 0U;
        }
        cp_async(
            d_seq_idx,
            rows.data(),
            rows.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        );
        cuda_check(
            cudaMemsetAsync(roll_gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
            "r1 gather zero"
        );
        kernels::launch_v71_bc_gather_minibatch(
            {nr, static_cast<int>(kTokFloats), roll_act_cap},
            roll_gv,
            stream
        );
        std::uint32_t na = 0U;
        cp_async(&na, roll_gv.dst_total_cands, sizeof(na), cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "r1 gather na sync");
        if (na == 0U) {
            return 0U;
        }
        const auto nr_u = static_cast<std::size_t>(nr);
        const auto na_u = static_cast<std::size_t>(na);
        cp_async(
            h_roll_off.data(),
            roll_gv.dst_off,
            nr_u * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(h_roll_lc.data(), roll_gv.dst_lc, nr_u, cudaMemcpyDeviceToHost, stream);
        cp_async(
            h_roll_desc.data(),
            roll_gv.dst_desc,
            na_u * kActionWidth,
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 gather desc sync");
        return na;
    }

    void stage_ready_priv_leaves(
        const std::vector<std::pair<int, int>>& ready_r_sl,
        std::vector<int>& priv_lanes
    ) {
        if (ready_r_sl.empty()) {
            return;
        }
        const auto nr = static_cast<int>(ready_r_sl.size());
        const auto dst_offset = static_cast<int>(priv_lanes.size());
        for (int i = 0; i < nr; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            h_ready_r[ui] = ready_r_sl[ui].first;
            h_ready_sl[ui] = ready_r_sl[ui].second;
            priv_lanes.push_back(ready_r_sl[ui].second);
        }
        mahcu::PrivBeliefV71Views pv{};
        pv.priv_f32 = d_roll_priv_f32;
        tiled_batch.extract_v71_priv_and_belief_async(pv, stream);
        cp_async(
            d_ready_r,
            h_ready_r.data(),
            static_cast<std::size_t>(nr) * sizeof(int),
            cudaMemcpyHostToDevice,
            stream
        );
        cp_async(
            d_ready_sl,
            h_ready_sl.data(),
            static_cast<std::size_t>(nr) * sizeof(int),
            cudaMemcpyHostToDevice,
            stream
        );
        kernels::V71StagePrivLeavesViews sv{};
        sv.src_r = d_ready_r;
        sv.src_sl = d_ready_sl;
        sv.src_tok = roll_gv.dst_tok_f32;
        sv.src_priv = d_roll_priv_f32;
        sv.dst_tok = d_priv_tok_f32;
        sv.dst_priv = d_priv_feat_f32;
        sv.n_ready = nr;
        sv.dst_offset = dst_offset;
        sv.tok_floats = static_cast<int>(kTokFloats);
        sv.priv_dim = static_cast<int>(kPrivFeatDim);
        kernels::launch_v71_stage_priv_leaves(sv, stream);
    }

    int score_settled_rollout_lanes(
        int total_b,
        int hero,
        int root_round,
        int root_honba,
        float ppo_lambda,
        std::vector<std::uint8_t>& lane_scored,
        std::vector<float>& lane_util
    ) const {
        int newly_scored = 0;
        for (int l = 0; l < total_b; ++l) {
            const auto ul = static_cast<std::size_t>(l);
            if (lane_scored[ul] != 0U) {
                continue;
            }
            const mahcu::LaneRolloutMeta& lm = h_lane_meta[ul];
            if (lm.done != 0U) {
                const V71KyokuState ks_end = kyoku_state_from_lane_meta(lm);
                const int rk = oorasu_rank_of_seat(ks_end.scores, ks_end.init_wind, hero);
                lane_util[ul] = rank_util_10d(rk, ppo_lambda);
                lane_scored[ul] = 1U;
                ++newly_scored;
            } else if (
                static_cast<int>(lm.round) != root_round || static_cast<int>(lm.honba) != root_honba
            ) {
                const std::array<float, 4> p4 =
                    oorasu.lookup_p4(kyoku_state_from_lane_meta(lm), hero);
                lane_util[ul] = p4_util_10d(p4, ppo_lambda);
                lane_scored[ul] = 1U;
                ++newly_scored;
            }
        }
        return newly_scored;
    }

    std::vector<float> run_1orbit_priv_rollout(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        const std::vector<int>& top_cands,
        int cur_k,
        int live_wall,
        std::uint64_t turn_seed,
        int hero_turns_override,
        int max_plies_override,
        bool use_multi_opp,
        int hero_plan,
        const V71Rung1SearchConfig& cfg
    ) {
        const auto m = static_cast<int>(top_cands.size());
        const int eff_k = std::clamp(cur_k, 1, max_k);
        const int total_b = m * eff_k;
        tiled_batch.tile_worlds_from_async(worlds_batch, eff_k, m, stream);

        for (int a = 0; a < m; ++a) {
            const auto ua = static_cast<std::size_t>(a);
            const auto act_id =
                static_cast<mahcu::i32>(re.cand_act[static_cast<std::size_t>(top_cands[ua])]);
            const std::size_t base = ua * static_cast<std::size_t>(eff_k);
            for (int k = 0; k < eff_k; ++k) {
                h_roll_actions[base + static_cast<std::size_t>(k)] = act_id;
            }
        }
        cp_async(
            d_roll_actions,
            h_roll_actions.data(),
            static_cast<std::size_t>(total_b) * sizeof(mahcu::i32),
            cudaMemcpyHostToDevice,
            stream
        );
        tiled_batch.step_cohort_async(d_roll_actions, stream, /*fused_riichi=*/true);

        const int root_round = static_cast<int>(root.round.round);
        const int root_honba = static_cast<int>(root.round.honba);
        const bool root_was_claim = (root.round.target >= 0);
        const bool exact_endgame =
            (cfg.exact_endgame_wall > 0 && live_wall <= cfg.exact_endgame_wall);
        const int base_turns =
            (hero_turns_override > 0) ? hero_turns_override : cfg.search_hero_turns;
        const int base_plies = (max_plies_override > 0) ? max_plies_override : cfg.max_orbit_plies;
        const int target_hero_turns = exact_endgame ? 16 : std::max(1, base_turns);
        const int eff_max_plies =
            exact_endgame ? std::max(base_plies, live_wall * 2 + 12) : base_plies;
        const std::array<float, 4> qk_start =
            (!cfg.grp_path.empty() || root_round >= static_cast<int>(root.round.round_limit))
            ? oorasu.lookup_p4(kyoku_start_state_from_mahcu(root), hero)
            : std::array<float, 4>{0.25F, 0.25F, 0.25F, 0.25F};

        std::vector<std::uint8_t> lane_scored(static_cast<std::size_t>(total_b), 0U);
        std::vector<std::uint8_t> hero_turns_seen(static_cast<std::size_t>(total_b), 0U);
        std::vector<float> lane_util(static_cast<std::size_t>(total_b), 0.0F);
        std::vector<int> priv_lanes;
        priv_lanes.reserve(static_cast<std::size_t>(total_b));
        std::vector<std::uint32_t> active_rows;
        std::vector<int> active_slots;
        std::vector<std::uint32_t> actor_rows;
        std::vector<int> actor_slots;
        std::vector<int> actor_src_rs;
        std::vector<std::pair<int, int>> ready_r_sl;
        active_rows.reserve(static_cast<std::size_t>(total_b));
        active_slots.reserve(static_cast<std::size_t>(total_b));
        actor_rows.reserve(static_cast<std::size_t>(total_b));
        actor_slots.reserve(static_cast<std::size_t>(total_b));
        actor_src_rs.reserve(static_cast<std::size_t>(total_b));
        ready_r_sl.reserve(static_cast<std::size_t>(total_b));
        int unscored = total_b;

        for (int ply = 1; ply <= eff_max_plies && unscored > 0; ++ply) {
            tiled_batch.extract_lane_rollout_meta_async(d_lane_meta, total_b, stream);
            cp_async(
                h_lane_meta.data(),
                d_lane_meta,
                static_cast<std::size_t>(total_b) * sizeof(mahcu::LaneRolloutMeta),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(
                cudaMemsetAsync(roll_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
                "r1 roll zero"
            );
            tiled_batch.encode_packet_v71_async(roll_turn, stream);
            cp_async(
                h_bcur_pin.data(),
                roll_turn.d_dec_cursor,
                3U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_async(
                h_roll_slot.data(),
                roll_turn.slot,
                static_cast<std::size_t>(total_b) * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 roll fused ply sync");
            unscored -= score_settled_rollout_lanes(
                total_b,
                hero,
                root_round,
                root_honba,
                cfg.ppo_lambda,
                lane_scored,
                lane_util
            );
            const int nd = std::min(total_b, static_cast<int>(h_bcur_pin[0]));
            if (unscored <= 0 || nd <= 0) {
                break;
            }

            active_rows.clear();
            active_slots.clear();
            for (int d = 0; d < nd; ++d) {
                const int sl = static_cast<int>(h_roll_slot[static_cast<std::size_t>(d)]);
                if (sl >= 0 && sl < total_b && lane_scored[static_cast<std::size_t>(sl)] == 0U) {
                    active_rows.push_back(static_cast<std::uint32_t>(d));
                    active_slots.push_back(sl);
                }
            }
            if (active_rows.empty()) {
                break;
            }

            const std::uint32_t na_act = gather_roll_rows_sync(active_rows);
            if (na_act == 0U) {
                break;
            }

            ready_r_sl.clear();
            actor_rows.clear();
            actor_slots.clear();
            actor_src_rs.clear();
            const auto nr = static_cast<int>(active_rows.size());
            for (int r = 0; r < nr; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                const int sl = active_slots[ru];
                const auto ul = static_cast<std::size_t>(sl);
                const auto off = static_cast<std::size_t>(h_roll_off[ru]);
                const int dlc = static_cast<int>(h_roll_lc[ru]);
                bool has_win = false;
                for (int k = 0; k < dlc; ++k) {
                    const auto kind = static_cast<std::uint8_t>(
                        h_roll_desc[(off + static_cast<std::size_t>(k)) * kActionWidth + 1U]
                    );
                    if (kind == kDescKindRon || kind == kDescKindTsumo) {
                        has_win = true;
                        break;
                    }
                }
                const bool is_hero = (static_cast<int>(h_lane_meta[ul].current_player) == hero);
                const bool hero_can_cut = is_hero && !has_win && (ply != 1 || !root_was_claim);
                if (hero_can_cut) {
                    ++hero_turns_seen[ul];
                    if (std::cmp_greater_equal(hero_turns_seen[ul], target_hero_turns) ||
                        (!exact_endgame && ply + 3 >= eff_max_plies)) {
                        ready_r_sl.emplace_back(r, sl);
                        lane_scored[ul] = 1U;
                        --unscored;
                        continue;
                    }
                }
                actor_rows.push_back(active_rows[ru]);
                actor_slots.push_back(sl);
                actor_src_rs.push_back(r);
            }

            stage_ready_priv_leaves(ready_r_sl, priv_lanes);
            if (unscored <= 0 || actor_rows.empty() || ply >= eff_max_plies) {
                break;
            }

            step_rollout_actor_rows(
                actor_rows,
                actor_slots,
                actor_src_rs,
                actor_rows.size() == active_rows.size(),
                na_act,
                total_b,
                eff_k,
                hero,
                ply,
                turn_seed,
                use_multi_opp,
                hero_plan,
                cfg
            );
        }

        if (unscored > 0) {
            for (int l = 0; l < total_b; ++l) {
                const auto ul = static_cast<std::size_t>(l);
                if (lane_scored[ul] == 0U) {
                    lane_util[ul] = p4_util_10d(
                        oorasu.lookup_p4(kyoku_state_from_lane_meta(h_lane_meta[ul]), hero),
                        cfg.ppo_lambda
                    );
                }
            }
        }
        eval_staged_priv_leaves(
            priv_lanes,
            qk_start,
            cfg.ppo_lambda,
            cfg.public_leaf_blend,
            lane_util
        );
        return lane_util;
    }

    struct PairedStats {
        std::vector<float> dq_mean;
        std::vector<float> dq_min;
        std::vector<float> dq_se;
        std::vector<float> z_god;
    };

    static PairedStats compute_paired_stats(
        const std::vector<float>& raw_logits,
        const std::vector<float>& magnet_logp,
        float magnet_alpha,
        const std::vector<int>& top_cands,
        const std::vector<float>& lane_util,
        int cur_k,
        const std::vector<float>& world_weights,
        int n_opp_groups,
        int group_stride,
        int crn_groups,
        float risk_beta,
        float tau_search
    ) {
        const auto m = static_cast<int>(top_cands.size());
        const auto k_sz = static_cast<std::size_t>(cur_k);
        std::vector<float> log_prior = log_softmax_vec(raw_logits);
        const float ma = std::clamp(magnet_alpha, 0.0F, 1.0F);
        if (ma > 0.0F) {
            if (magnet_logp.size() == log_prior.size()) {
                for (std::size_t i = 0U; i < log_prior.size(); ++i) {
                    log_prior[i] = (1.0F - ma) * log_prior[i] + ma * magnet_logp[i];
                }
            } else {
                const float log_u =
                    -std::log(static_cast<float>(std::max<std::size_t>(1U, log_prior.size())));
                for (float& lp : log_prior) {
                    lp = (1.0F - ma) * lp + ma * log_u;
                }
            }
        }
        const float tau = std::max(tau_search, 1.0e-3F);
        PairedStats out{};
        out.dq_mean.assign(static_cast<std::size_t>(m), 0.0F);
        out.dq_min.assign(static_cast<std::size_t>(m), 0.0F);
        out.dq_se.assign(static_cast<std::size_t>(m), 0.0F);
        out.z_god.assign(static_cast<std::size_t>(m), -std::numeric_limits<float>::infinity());

        const bool use_w = (world_weights.size() == k_sz);
        double sum_w2 = 0.0;
        if (use_w) {
            for (float w : world_weights) {
                sum_w2 += static_cast<double>(w) * static_cast<double>(w);
            }
        }
        const double ess = (use_w && sum_w2 > 0.0) ? (1.0 / sum_w2) : static_cast<double>(cur_k);
        const std::size_t stride_u =
            static_cast<std::size_t>(std::max(1, (group_stride > 0) ? group_stride : cur_k));

        out.z_god[0] = log_prior[static_cast<std::size_t>(top_cands[0])];
        for (int a = 1; a < m; ++a) {
            const auto ua = static_cast<std::size_t>(a);
            double mean_d = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const double w = use_w ? static_cast<double>(world_weights[k])
                                       : (1.0 / static_cast<double>(k_sz));
                mean_d += w *
                    (static_cast<double>(lane_util[ua * k_sz + k]) -
                     static_cast<double>(lane_util[k]));
            }
            double se = 0.0;
            if (crn_groups > 1 && std::cmp_greater_equal(stride_u, crn_groups)) {
                // Lean 4 Theorem 7: exact cluster-robust per-unique-world variance across
                // correlated opponent groups (never over-inflated by naive sqrt(G)).
                const std::size_t base_k =
                    std::max<std::size_t>(1U, stride_u / static_cast<std::size_t>(crn_groups));
                const std::size_t n_rounds =
                    std::max<std::size_t>(1U, (k_sz + stride_u - 1U) / stride_u);
                const std::size_t n_clusters = n_rounds * base_k;
                std::vector<double> c_wt(n_clusters, 0.0);
                std::vector<double> c_sum(n_clusters, 0.0);
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    const std::size_t r = k / stride_u;
                    const std::size_t b = (k % stride_u) % base_k;
                    const std::size_t cid = r * base_k + b;
                    const double w = use_w ? static_cast<double>(world_weights[k])
                                           : (1.0 / static_cast<double>(k_sz));
                    c_wt[cid] += w;
                    c_sum[cid] += w *
                        (static_cast<double>(lane_util[ua * k_sz + k]) -
                         static_cast<double>(lane_util[k]));
                }
                double c_w2 = 0.0;
                double c_var = 0.0;
                for (std::size_t cid = 0U; cid < n_clusters; ++cid) {
                    if (c_wt[cid] > 1.0e-12) {
                        c_w2 += c_wt[cid] * c_wt[cid];
                        const double dc = c_sum[cid] / c_wt[cid] - mean_d;
                        c_var += c_wt[cid] * dc * dc;
                    }
                }
                const double ess_c = (c_w2 > 0.0) ? (1.0 / c_w2) : 1.0;
                se = (ess_c > 1.0) ? std::sqrt(c_var / std::max(ess_c - 1.0, 1.0)) : 0.0;
            } else {
                double var_w = 0.0;
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    const double w = use_w ? static_cast<double>(world_weights[k])
                                           : (1.0 / static_cast<double>(k_sz));
                    const double d = static_cast<double>(lane_util[ua * k_sz + k]) -
                        static_cast<double>(lane_util[k]) - mean_d;
                    var_w += w * d * d;
                }
                se = (ess > 1.0) ? std::sqrt(var_w / std::max(ess - 1.0, 1.0)) : 0.0;
            }
            double eff_mean = mean_d;
            double min_g_dq = mean_d;
            if (n_opp_groups > 1 && cur_k >= n_opp_groups) {
                std::vector<double> g_sum(static_cast<std::size_t>(n_opp_groups), 0.0);
                std::vector<double> g_wt(static_cast<std::size_t>(n_opp_groups), 0.0);
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    const std::size_t lk = k % stride_u;
                    const int g = std::clamp(
                        static_cast<int>((lk * static_cast<std::size_t>(n_opp_groups)) / stride_u),
                        0,
                        n_opp_groups - 1
                    );
                    const double w = use_w ? static_cast<double>(world_weights[k])
                                           : (1.0 / static_cast<double>(k_sz));
                    g_sum[static_cast<std::size_t>(g)] += w *
                        (static_cast<double>(lane_util[ua * k_sz + k]) -
                         static_cast<double>(lane_util[k]));
                    g_wt[static_cast<std::size_t>(g)] += w;
                }
                double worst_shortfall = 0.0;
                min_g_dq = std::numeric_limits<double>::infinity();
                for (int g = 0; g < n_opp_groups; ++g) {
                    const auto ug = static_cast<std::size_t>(g);
                    if (g_wt[ug] > 1.0e-9) {
                        const double gd = g_sum[ug] / g_wt[ug];
                        min_g_dq = std::min(min_g_dq, gd);
                        worst_shortfall = std::max(worst_shortfall, mean_d - gd);
                    }
                }
                if (!std::isfinite(min_g_dq)) {
                    min_g_dq = mean_d;
                }
                if (risk_beta > 0.0F) {
                    eff_mean -= static_cast<double>(risk_beta) * worst_shortfall;
                }
            }
            out.dq_mean[ua] = static_cast<float>(eff_mean);
            out.dq_min[ua] = static_cast<float>(min_g_dq);
            out.dq_se[ua] = static_cast<float>(se);
            out.z_god[ua] =
                log_prior[static_cast<std::size_t>(top_cands[ua])] + out.dq_mean[ua] / tau;
        }
        return out;
    }

    std::vector<int> run_stage1_halving(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        const std::vector<float>& magnet_logp,
        const std::vector<int>& s1_cands,
        int init_k,
        int live_wall,
        std::uint64_t turn_seed,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        const bool s1_multi = cfg.stage1_multi_opp && (effective_opp_groups(cfg) > 1);
        const int s1_groups = s1_multi ? effective_opp_groups(cfg) : 1;
        const std::vector<float> s1_w = compute_sir_riichi_weights(root, hero, init_k, cfg, stats);
        const std::vector<float> s1_util = run_1orbit_priv_rollout(
            root,
            hero,
            re,
            s1_cands,
            init_k,
            live_wall,
            turn_seed,
            /*hero_turns_override=*/0,
            cfg.stage1_max_plies,
            s1_multi,
            /*hero_plan=*/0,
            cfg
        );
        const auto s1_ps = compute_paired_stats(
            re.raw_logits,
            magnet_logp,
            cfg.magnet_alpha,
            s1_cands,
            s1_util,
            init_k,
            s1_w,
            s1_groups,
            init_k,
            /*crn_groups=*/1,
            s1_multi ? cfg.risk_beta : 0.0F,
            cfg.tau_search
        );
        const float tau = std::max(cfg.tau_search, 1.0e-3F);
        std::vector<int> ch_idx;
        for (int a = 1; std::cmp_less(a, s1_cands.size()); ++a) {
            const auto ua = static_cast<std::size_t>(a);
            const float ucb_z = s1_ps.z_god[ua] + cfg.stage1_ucb_z * s1_ps.dq_se[ua] / tau;
            const float ucb_dq = s1_ps.dq_mean[ua] + cfg.stage1_ucb_z * s1_ps.dq_se[ua];
            if (ucb_z > s1_ps.z_god[0] && ucb_dq > cfg.sparta_margin_pt) {
                ch_idx.push_back(a);
            }
        }
        if (ch_idx.empty()) {
            return {};
        }
        std::ranges::sort(ch_idx, [&](int a, int b) {
            return s1_ps.z_god[static_cast<std::size_t>(a)] >
                s1_ps.z_god[static_cast<std::size_t>(b)];
        });
        std::vector<int> out;
        out.push_back(s1_cands[0]);
        const int keep_ch = std::min<int>(static_cast<int>(ch_idx.size()), std::max(1, max_m - 1));
        for (int i = 0; i < keep_ch; ++i) {
            out.push_back(s1_cands[static_cast<std::size_t>(ch_idx[static_cast<std::size_t>(i)])]);
        }
        return out;
    }

    static int select_god_equation_sparta(
        const std::vector<float>& raw_logits,
        const std::vector<float>& magnet_logp,
        const std::vector<int>& top_cands,
        const std::vector<float>& lane_util,
        int cur_k,
        const std::vector<float>& world_weights,
        int n_opp_groups,
        int group_stride,
        int crn_groups,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        const auto m = static_cast<int>(top_cands.size());
        const PairedStats ps = compute_paired_stats(
            raw_logits,
            magnet_logp,
            cfg.magnet_alpha,
            top_cands,
            lane_util,
            cur_k,
            world_weights,
            n_opp_groups,
            group_stride,
            crn_groups,
            cfg.risk_beta,
            cfg.tau_search
        );
        int best_a = 0;
        for (int a = 1; a < m; ++a) {
            if (ps.z_god[static_cast<std::size_t>(a)] >
                ps.z_god[static_cast<std::size_t>(best_a)]) {
                best_a = a;
            }
        }
        if (best_a != 0) {
            const auto ub = static_cast<std::size_t>(best_a);
            const float req = std::max(cfg.sparta_margin_pt, cfg.sparta_z * ps.dq_se[ub]);
            const bool minimax_ok = (cfg.minimax_opp_tol < 0.0F) || (n_opp_groups <= 1) ||
                (ps.dq_min[ub] >= -cfg.minimax_opp_tol);
            if (ps.dq_mean[ub] > req && minimax_ok) {
                ++stats.sparta_overrides;
                return top_cands[ub];
            }
            ++stats.sparta_vetoes;
        }
        return top_cands[0];
    }

    [[nodiscard]] static double olss_abs_slice_score(
        const std::vector<std::vector<float>>& plan_rounds,
        const std::vector<std::vector<float>>& round_w,
        int r_begin,
        int r_end,
        std::size_t cand_a,
        std::size_t k_sz,
        int n_opp_groups,
        float risk_beta
    ) {
        double sum_u = 0.0;
        double sum_w = 0.0;
        const auto ng_sz = static_cast<std::size_t>(std::max(1, n_opp_groups));
        std::vector<double> g_sum(ng_sz, 0.0);
        std::vector<double> g_wt(ng_sz, 0.0);
        for (int r = r_begin; r < r_end; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            const float* u_ptr = plan_rounds[ur].data() + cand_a * k_sz;
            const float* w_ptr = round_w[ur].data();
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const auto w = static_cast<double>(w_ptr[k]);
                const auto u = static_cast<double>(u_ptr[k]);
                sum_u += w * u;
                sum_w += w;
                if (n_opp_groups > 1 && risk_beta > 0.0F) {
                    const auto g = static_cast<std::size_t>(
                        std::clamp(static_cast<int>((k * ng_sz) / k_sz), 0, n_opp_groups - 1)
                    );
                    g_sum[g] += w * u;
                    g_wt[g] += w;
                }
            }
        }
        const double mean_u = (sum_w > 1.0e-12) ? (sum_u / sum_w) : 0.0;
        if (n_opp_groups <= 1 || risk_beta <= 0.0F) {
            return mean_u;
        }
        double worst_sf = 0.0;
        for (std::size_t g = 0U; g < ng_sz; ++g) {
            if (g_wt[g] > 1.0e-9) {
                worst_sf = std::max(worst_sf, mean_u - g_sum[g] / g_wt[g]);
            }
        }
        return mean_u - static_cast<double>(risk_beta) * worst_sf;
    }

    static void crossfit_abd_hero_matrix(
        const std::vector<std::vector<std::vector<float>>>& plan_utils,
        const std::vector<std::vector<float>>& round_w,
        int m,
        int max_k,
        int n_opp_groups,
        float risk_beta,
        std::vector<std::vector<float>>& out_round_utils
    ) {
        const auto n_plans = static_cast<int>(plan_utils.size());
        const auto n_done = static_cast<int>(round_w.size());
        const auto m_sz = static_cast<std::size_t>(m);
        const auto k_sz = static_cast<std::size_t>(max_k);
        out_round_utils.assign(static_cast<std::size_t>(n_done), std::vector<float>(m_sz * k_sz));
        if (n_plans <= 1 || n_done < 2) {
            out_round_utils = plan_utils[0];
            return;
        }
        // Lean 4 Theorem 6c (Cross-Fitted Out-of-Sample ABD Selection):
        // Half A picks best Hero continuation p_A*(a) to score Half B; Half B picks p_B*(a) for Half A.
        const int half = n_done / 2;
        std::vector<int> best_a(m_sz, 0);
        std::vector<int> best_b(m_sz, 0);
        for (std::size_t a = 0U; a < m_sz; ++a) {
            double sc_a = -std::numeric_limits<double>::infinity();
            double sc_b = -std::numeric_limits<double>::infinity();
            for (int p = 0; p < n_plans; ++p) {
                const auto up = static_cast<std::size_t>(p);
                const double va = olss_abs_slice_score(
                    plan_utils[up],
                    round_w,
                    0,
                    half,
                    a,
                    k_sz,
                    n_opp_groups,
                    risk_beta
                );
                const double vb = olss_abs_slice_score(
                    plan_utils[up],
                    round_w,
                    half,
                    n_done,
                    a,
                    k_sz,
                    n_opp_groups,
                    risk_beta
                );
                if (va > sc_a) {
                    sc_a = va;
                    best_a[a] = p;
                }
                if (vb > sc_b) {
                    sc_b = vb;
                    best_b[a] = p;
                }
            }
        }
        for (int r = 0; r < n_done; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            for (std::size_t a = 0U; a < m_sz; ++a) {
                const auto pick_p = static_cast<std::size_t>((r < half) ? best_b[a] : best_a[a]);
                std::copy_n(
                    plan_utils[pick_p][ur].data() + a * k_sz,
                    k_sz,
                    out_round_utils[ur].data() + a * k_sz
                );
            }
        }
    }

    int run_stage2_anytime(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        const std::vector<float>& magnet_logp,
        const std::vector<int>& top_cands,
        int live_wall,
        std::uint64_t base_seed,
        bool want_vrpo,
        bool r0_ponder_preloaded,
        std::chrono::steady_clock::time_point t_start,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        const auto m = static_cast<int>(top_cands.size());
        const auto m_sz = static_cast<std::size_t>(m);
        const auto k_sz = static_cast<std::size_t>(max_k);
        const auto lc_sz = static_cast<std::size_t>(re.lc);
        const int max_rounds = want_vrpo ? 1 : std::max(1, cfg.anytime_rounds);
        const int n_opp_groups = effective_opp_groups(cfg);
        const int eff_s2_turns =
            (cfg.stage2_hero_turns > 0) ? cfg.stage2_hero_turns : cfg.search_hero_turns;
        bool has_rii_cand = false;
        bool has_non_rii_cand = false;
        for (int ck : top_cands) {
            const bool is_r = (re.cand_kind[static_cast<std::size_t>(ck)] == kDescKindRiichi);
            has_rii_cand = has_rii_cand || is_r;
            has_non_rii_cand = has_non_rii_cand || !is_r;
        }
        const bool rii_settle = cfg.riichi_exact_settle && has_rii_cand && has_non_rii_cand;
        const int run_s2_turns =
            rii_settle ? std::max(cfg.stage2_hero_turns, 12) : cfg.stage2_hero_turns;
        const int run_s2_plies =
            rii_settle ? std::max(cfg.stage2_max_plies, 48) : cfg.stage2_max_plies;
        const int n_hero_plans = (!want_vrpo && eff_s2_turns >= 2 && max_rounds >= 2 && !rii_settle)
            ? effective_hero_plans(cfg)
            : 1;

        std::vector<std::vector<std::vector<float>>> plan_utils(
            static_cast<std::size_t>(n_hero_plans)
        );
        for (auto& pu : plan_utils) {
            pu.reserve(static_cast<std::size_t>(max_rounds));
        }
        std::vector<std::vector<float>> round_w;
        round_w.reserve(static_cast<std::size_t>(max_rounds));

        for (int r = 0; r < max_rounds; ++r) {
            const std::uint64_t r_seed =
                base_seed ^ (static_cast<std::uint64_t>(r) * std::uint64_t{0xBF58476D1CE4E5B9});
            if (r > 0) {
                if (cfg.crn_opp_groups && n_opp_groups > 1) {
                    sample_crn_grouped_worlds(root, hero, re, r_seed, max_k, n_opp_groups);
                } else {
                    static_cast<void>(
                        sample_inject_and_dealin(root, hero, re, r_seed, max_k, stats)
                    );
                }
            } else if (!r0_ponder_preloaded && cfg.crn_opp_groups && n_opp_groups > 1) {
                sample_crn_grouped_worlds(root, hero, re, r_seed, max_k, n_opp_groups);
            }
            std::vector<float> sw(k_sz, 1.0F / static_cast<float>(max_k));
            if (r == 0 && r0_ponder_preloaded) {
                // Worlds already converged via deep opponent-turn MCMC pondering.
            } else if (cfg.mcmc_steps > 0) {
                refine_worlds_mcmc(root, hero, re, r_seed, max_k, cfg, stats);
            } else {
                sw = compute_sir_riichi_weights(root, hero, max_k, cfg, stats);
            }
            for (int hp = 0; hp < n_hero_plans; ++hp) {
                std::vector<float> lu = run_1orbit_priv_rollout(
                    root,
                    hero,
                    re,
                    top_cands,
                    max_k,
                    live_wall,
                    r_seed,
                    run_s2_turns,
                    run_s2_plies,
                    /*use_multi_opp=*/n_opp_groups > 1,
                    hp,
                    cfg
                );
                if (want_vrpo && hp == 0) {
                    const float wq = std::clamp(cfg.vrpo_q_weight, 0.0F, 1.0F);
                    const float wr = 1.0F - wq;
                    for (int a = 0; a < m; ++a) {
                        const auto ua = static_cast<std::size_t>(a);
                        const auto orig_k = static_cast<std::size_t>(top_cands[ua]);
                        for (std::size_t k = 0U; k < k_sz; ++k) {
                            lu[ua * k_sz + k] =
                                wr * lu[ua * k_sz + k] + wq * h_vrpo_q[k * lc_sz + orig_k];
                        }
                    }
                }
                plan_utils[static_cast<std::size_t>(hp)].push_back(std::move(lu));
            }
            round_w.push_back(std::move(sw));
            if (cfg.budget_ms > 0.0F) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t_start
                )
                                      .count();
                if (ms >= static_cast<double>(cfg.budget_ms)) {
                    break;
                }
            }
        }

        std::vector<std::vector<float>> round_utils;
        if (n_hero_plans > 1) {
            crossfit_abd_hero_matrix(
                plan_utils,
                round_w,
                m,
                max_k,
                n_opp_groups,
                cfg.risk_beta,
                round_utils
            );
        } else {
            round_utils = std::move(plan_utils[0]);
        }

        const auto n_done = static_cast<int>(round_utils.size());
        const int eff_se_groups = (cfg.crn_opp_groups && n_opp_groups > 1) ? n_opp_groups : 1;
        const int picked = [&] -> int {
            if (n_done == 1) {
                return select_god_equation_sparta(
                    re.raw_logits,
                    magnet_logp,
                    top_cands,
                    round_utils[0],
                    max_k,
                    round_w[0],
                    n_opp_groups,
                    max_k,
                    eff_se_groups,
                    cfg,
                    stats
                );
            }
            const int total_k = n_done * max_k;
            const auto tk_sz = static_cast<std::size_t>(total_k);
            std::vector<float> pooled_u(m_sz * tk_sz, 0.0F);
            std::vector<float> pooled_w(tk_sz, 0.0F);
            const float inv_r = 1.0F / static_cast<float>(n_done);
            for (int r = 0; r < n_done; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                const std::size_t k_off = ur * k_sz;
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    pooled_w[k_off + k] = round_w[ur][k] * inv_r;
                }
                for (std::size_t a = 0U; a < m_sz; ++a) {
                    for (std::size_t k = 0U; k < k_sz; ++k) {
                        pooled_u[a * tk_sz + k_off + k] = round_utils[ur][a * k_sz + k];
                    }
                }
            }
            return select_god_equation_sparta(
                re.raw_logits,
                magnet_logp,
                top_cands,
                pooled_u,
                total_k,
                pooled_w,
                n_opp_groups,
                max_k,
                eff_se_groups,
                cfg,
                stats
            );
        }();
        if (n_done >= 2 && cfg.obscuro_purify && picked != top_cands[0]) {
            int picked_idx = 0;
            for (int a = 1; a < m; ++a) {
                if (top_cands[static_cast<std::size_t>(a)] == picked) {
                    picked_idx = a;
                    break;
                }
            }
            const int half = n_done / 2;
            double first_dq = 0.0;
            double second_dq = 0.0;
            for (int r = 0; r < n_done; ++r) {
                const auto ur = static_cast<std::size_t>(r);
                double rdq = 0.0;
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    rdq += static_cast<double>(round_w[ur][k]) *
                        (static_cast<double>(
                             round_utils[ur][static_cast<std::size_t>(picked_idx) * k_sz + k]
                         ) -
                         static_cast<double>(round_utils[ur][k]));
                }
                if (r < half) {
                    first_dq += rdq;
                } else {
                    second_dq += rdq;
                }
            }
            if (first_dq <= 0.0 || second_dq <= 0.0) {
                --stats.sparta_overrides;
                ++stats.sparta_vetoes;
                return top_cands[0];
            }
        }
        if (cfg.no_riichi_upgrade && picked != top_cands[0] &&
            re.cand_kind[static_cast<std::size_t>(top_cands[0])] != kDescKindRiichi &&
            re.cand_kind[static_cast<std::size_t>(picked)] == kDescKindRiichi) {
            --stats.sparta_overrides;
            ++stats.sparta_vetoes;
            return top_cands[0];
        }
        return picked;
    }

    static std::vector<int> build_rollout_shortlist(
        const RootEvalOut& re,
        const std::vector<float>& shortlist_logits,
        const std::vector<std::uint8_t>& cand_t37,
        const mahcu::DealInTable34& h_dealin,
        bool opp_likely_tenpai,
        bool include_safest_discard,
        int cap_m,
        float logit_gap = 0.0F
    ) {
        const auto lc_sz = static_cast<std::size_t>(re.lc);
        const int m_use = std::min(re.lc, std::max(2, cap_m));
        std::vector<int> order(lc_sz);
        std::ranges::iota(order, 0);
        std::ranges::sort(order, [&](int a, int b) {
            return shortlist_logits[static_cast<std::size_t>(a)] >
                shortlist_logits[static_cast<std::size_t>(b)];
        });
        std::vector<int> cands(order.begin(), order.begin() + m_use);
        if (cands.empty()) {
            return {re.top1};
        }
        auto it_top1 = std::ranges::find(cands, re.top1);
        if (it_top1 == cands.end()) {
            cands.back() = re.top1;
            it_top1 = cands.end() - 1;
        }
        std::iter_swap(cands.begin(), it_top1);
        int safest_k = -1;
        if (include_safest_discard && m_use >= 3 && opp_likely_tenpai) {
            float safest_p = 2.0F;
            for (int k = 0; k < re.lc; ++k) {
                const std::uint8_t t37 = cand_t37[static_cast<std::size_t>(k)];
                if (t37 < 37U) {
                    const float pdi =
                        h_dealin.deal_in_prob[mahcu::to_tile_type(static_cast<int>(t37))];
                    if (pdi < safest_p) {
                        safest_p = pdi;
                        safest_k = k;
                    }
                }
            }
            if (safest_k >= 0 && std::ranges::find(cands, safest_k) == cands.end()) {
                cands.back() = safest_k;
            }
        }
        if (logit_gap > 0.0F && cands.size() > 2U) {
            const float z0 = shortlist_logits[static_cast<std::size_t>(cands[0])];
            std::vector<int> pruned;
            pruned.reserve(cands.size());
            for (std::size_t i = 0U; i < cands.size(); ++i) {
                const int ck = cands[i];
                if (i < 2U || ck == safest_k ||
                    (z0 - shortlist_logits[static_cast<std::size_t>(ck)]) <= logit_gap) {
                    pruned.push_back(ck);
                }
            }
            cands = std::move(pruned);
        }
        return cands;
    }

    void add_vrpo_shortlist_boost(
        const RootEvalOut& re,
        float tau_search,
        std::vector<float>& shortlist_logits
    ) const {
        const auto k_sz = static_cast<std::size_t>(max_k);
        const auto lc_sz = static_cast<std::size_t>(re.lc);
        const float tau = std::max(tau_search, 1.0e-3F);
        double q0_sum = 0.0;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            q0_sum += static_cast<double>(h_vrpo_q[k * lc_sz + static_cast<std::size_t>(re.top1)]);
        }
        const double q0_mean = q0_sum / static_cast<double>(k_sz);
        for (std::size_t c = 0U; c < lc_sz; ++c) {
            double q_sum = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                q_sum += static_cast<double>(h_vrpo_q[k * lc_sz + c]);
            }
            const auto dq = static_cast<float>(q_sum / static_cast<double>(k_sz) - q0_mean);
            shortlist_logits[c] += dq / tau;
        }
    }

    int select_vrpo_only_action(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        const auto k_sz = static_cast<std::size_t>(max_k);
        const auto lc_sz = static_cast<std::size_t>(re.lc);
        if (lc_sz == 0U || re.top1 < 0 || std::cmp_greater_equal(re.top1, lc_sz)) {
            return re.top1;
        }
        const std::vector<float> sir_w = compute_sir_riichi_weights(root, hero, max_k, cfg, stats);
        std::vector<int> all_cands(lc_sz);
        std::ranges::iota(all_cands, 0);
        std::iter_swap(all_cands.begin(), all_cands.begin() + re.top1);
        std::vector<float> lane_util(lc_sz * k_sz, 0.0F);
        for (std::size_t a = 0U; a < lc_sz; ++a) {
            const auto orig_k = static_cast<std::size_t>(all_cands[a]);
            for (std::size_t k = 0U; k < k_sz; ++k) {
                lane_util[a * k_sz + k] = h_vrpo_q[k * lc_sz + orig_k];
            }
        }
        return select_god_equation_sparta(
            re.raw_logits,
            {},
            all_cands,
            lane_util,
            max_k,
            sir_w,
            1,
            max_k,
            1,
            cfg,
            stats
        );
    }

    bool try_load_pondered_worlds(
        std::uint32_t ponder_slot,
        const mahcu::State& root,
        int hero,
        std::uint64_t seed,
        V71Rung1SearchStats& stats
    ) {
        if (ponder_slot == V71Rung1SearchRunner::kUnsetPonderSlot) {
            return false;
        }
        const auto it = ponder_slots.find(ponder_slot);
        if (it == ponder_slots.end() || !it->second.valid ||
            it->second.worlds.num_worlds != max_k) {
            return false;
        }
        V71BeliefSampleResult adapted{};
        const int surv =
            adapt_v71_pondered_worlds(root, hero, it->second.key, it->second.worlds, seed, adapted);
        it->second.valid = false;
        if (surv < 0) {
            return false;
        }
        sampled = std::move(adapted);
        upload_and_inject_sampled_worlds(root, hero, max_k);
        ++stats.ponder_hits;
        return true;
    }

    int run_ponder_step(
        std::uint32_t slot,
        const mahcu::State& pub_state,
        int mcmc_steps,
        std::uint64_t seed,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        if (max_k < 4 || mcmc_steps <= 0 || tables_ptr == nullptr) {
            return 0;
        }
        const int hero = static_cast<int>(pub_state.current_player) & 3;
        mahcu::State probe = pub_state;
        bool any_legal = false;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (probe.legal_action_mask[a] != 0) {
                any_legal = true;
                break;
            }
        }
        if (!any_legal) {
            probe.legal_action_mask[mahcu::kActionPass] = 1;
            probe.players.legal_action_mask[hero][mahcu::kActionPass] = 1;
        }
        const RootEvalOut re = eval_root_with_beliefs(probe, hero, /*is_all_last=*/false);
        const V71PonderSlotKey cur_key = make_v71_ponder_key(pub_state, hero);
        PonderSlotState& ps = ponder_slots[slot];
        const bool same_state = ps.valid && ps.worlds.num_worlds == max_k &&
            ps.key.hero_seat == cur_key.hero_seat && ps.key.round == cur_key.round &&
            ps.key.honba == cur_key.honba && ps.key.live_wall == cur_key.live_wall &&
            ps.key.total_discards == cur_key.total_discards &&
            ps.key.total_melds == cur_key.total_melds && ps.key.dora_len == cur_key.dora_len &&
            ps.key.hero_hand37 == cur_key.hero_hand37;
        if (same_state) {
            sampled = ps.worlds;
        } else {
            sample_v71_belief_worlds_host(
                pub_state,
                hero,
                re.has_beliefs ? re.b1.data() : nullptr,
                re.has_beliefs ? re.b2a.data() : nullptr,
                re.has_beliefs ? re.b2b.data() : nullptr,
                max_k,
                seed,
                sampled
            );
            ps.sweeps = 0;
        }
        V71Rung1SearchConfig pcfg = cfg;
        pcfg.mcmc_steps = mcmc_steps;
        pcfg.mcmc_tedashi = true;
        pcfg.mcmc_anchor_frac = std::clamp(cfg.mcmc_anchor_frac, 0.0F, 0.5F);
        refine_worlds_mcmc(pub_state, hero, re, seed, max_k, pcfg, stats);
        ps.key = cur_key;
        ps.worlds = sampled;
        ps.sweeps += mcmc_steps;
        ps.valid = true;
        ++stats.ponder_steps;
        return ps.sweeps;
    }

    int select_with_root(
        const mahcu::State& root,
        int hero,
        bool is_all_last,
        const RootEvalOut& re,
        std::uint64_t turn_seed,
        mahcu::DealInTable34* dealin_out,
        std::uint32_t ponder_slot,
        std::chrono::steady_clock::time_point t_start,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) {
        using Clock = std::chrono::steady_clock;
        if (re.lc <= 0) {
            return mahcu::kActionPass;
        }
        auto finish_return = [&](int chosen_k) noexcept -> int {
            stats.total_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return re.cand_act[static_cast<std::size_t>(std::clamp(chosen_k, 0, re.lc - 1))];
        };
        if (re.lc <= 1) {
            ++stats.voi_early_exits;
            return finish_return(0);
        }
        if (is_all_last && re.can_win && re.ometa.valid != 0U && re.ometa.is_all_last != 0U) {
            std::vector<float> ol = re.raw_logits;
            const std::array<V71OorasuDecisionMeta, 1> m_arr{re.ometa};
            const std::array<std::uint32_t, 1> off_arr{0U};
            const std::array<std::uint8_t, 1> lc_arr{static_cast<std::uint8_t>(re.lc)};
            if (oorasu.apply_host_logits(
                    m_arr,
                    off_arr,
                    lc_arr,
                    re.cand_kind,
                    /*is_action_kind=*/true,
                    static_cast<std::size_t>(re.lc),
                    ol.data(),
                    stream
                ) > 0U) {
                ++stats.oorasu_win_turns;
                const auto best_it = std::ranges::max_element(ol);
                return finish_return(static_cast<int>(best_it - ol.begin()));
            }
        }

        bool any_opp_riichi = false;
        for (int p = 0; p < 4; ++p) {
            if (p != hero && root.players.riichi[p] != 0) {
                any_opp_riichi = true;
            }
        }
        float max_b2a_prob = 0.0F;
        if (re.has_beliefs) {
            for (float z : re.b2a) {
                if (std::isfinite(z)) {
                    const float p = (z >= 0.0F) ? (1.0F / (1.0F + std::exp(-z)))
                                                : (std::exp(z) / (1.0F + std::exp(z)));
                    max_b2a_prob = std::max(max_b2a_prob, p);
                }
            }
        }
        const int live_wall = std::clamp<int>(
            root.round.next_deck_ix - static_cast<int>(root.round.last_deck_ix) + 1,
            0,
            70
        );
        const bool is_late_endgame =
            (cfg.exact_endgame_wall > 0 && live_wall <= cfg.exact_endgame_wall);
        const bool opp_likely_tenpai = any_opp_riichi || (max_b2a_prob >= cfg.b2a_tactical_thresh);
        const bool tactical = is_all_last || is_late_endgame || opp_likely_tenpai || re.can_win ||
            re.has_call_or_riichi;
        const bool riichi_gate_ok =
            !cfg.riichi_only || any_opp_riichi || is_all_last || is_late_endgame;
        const bool want_vrpo =
            has_vrpo_q && (priv != nullptr) && (!cfg.tactical_only || tactical) && riichi_gate_ok;
        const bool want_rollout = cfg.enable_1orbit_rollout && cfg.max_candidates >= 2 &&
            (priv != nullptr) && (!cfg.tactical_only || tactical) && riichi_gate_ok;
        const bool want_oorasu_disc = is_all_last && cfg.enable_oorasu_sashikomi && !re.can_win;
        const float eff_voi_thresh = (cfg.voi_z_thresh <= 0.0F)
            ? 0.0F
            : (tactical ? std::max(cfg.voi_z_thresh, cfg.voi_tactical_z_thresh) : cfg.voi_z_thresh);
        if ((!want_rollout && !want_vrpo && !want_oorasu_disc) ||
            (eff_voi_thresh > 0.0F && (re.top1_z - re.top2_z) > eff_voi_thresh)) {
            ++stats.voi_early_exits;
            return finish_return(re.top1);
        }

        const bool use_sh = want_rollout && !want_vrpo && cfg.stage1_worlds > 0 &&
            cfg.stage1_worlds < max_k && re.lc >= 2;
        const int init_k = use_sh ? std::clamp(cfg.stage1_worlds, 2, max_k) : max_k;
        bool r0_ponder_preloaded = false;
        mahcu::DealInTable34 h_dealin{};
        if (!use_sh && try_load_pondered_worlds(ponder_slot, root, hero, turn_seed, stats)) {
            r0_ponder_preloaded = true;
            worlds_batch.compute_analytical_dealin_table_async(hero, max_k, d_dealin, stream);
            cp_async(&h_dealin, d_dealin, sizeof(h_dealin), cudaMemcpyDeviceToHost, stream);
            cuda_check(cudaStreamSynchronize(stream), "r1 ponder dealin sync");
        } else {
            h_dealin = sample_inject_and_dealin(root, hero, re, turn_seed, init_k, stats);
        }
        if (dealin_out != nullptr) {
            *dealin_out = h_dealin;
        }

        std::vector<std::uint8_t> cand_t37(static_cast<std::size_t>(re.lc), 255U);
        for (int k = 0; k < re.lc; ++k) {
            cand_t37[static_cast<std::size_t>(k)] =
                v71_action_to_discard_tile37(re.cand_act[static_cast<std::size_t>(k)], root);
        }
        std::vector<float> shortlist_logits = re.raw_logits;
        if (want_oorasu_disc && re.ometa.valid != 0U && re.ometa.is_all_last != 0U &&
            oorasu.apply_host_discard_sashikomi_logits(
                re.ometa,
                cand_t37,
                h_dealin,
                shortlist_logits
            )) {
            ++stats.oorasu_sashikomi_turns;
        }
        if (!want_rollout && !want_vrpo) {
            const auto best_it = std::ranges::max_element(shortlist_logits);
            return finish_return(static_cast<int>(best_it - shortlist_logits.begin()));
        }

        const auto t_ro0 = Clock::now();
        ++stats.rollout_turns;
        if (want_vrpo) {
            const std::array<float, 4> qk_start = (!cfg.grp_path.empty() || is_all_last)
                ? oorasu.lookup_p4(kyoku_start_state_from_mahcu(root), hero)
                : std::array<float, 4>{0.25F, 0.25F, 0.25F, 0.25F};
            eval_vrpo_q_all_worlds(re, qk_start, cfg.ppo_lambda);
            if (!want_rollout) {
                const int pick = select_vrpo_only_action(root, hero, re, cfg, stats);
                stats.rollout_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
                return finish_return(pick);
            }
            add_vrpo_shortlist_boost(re, cfg.tau_search, shortlist_logits);
        }

        auto build_cands = [&](int cap_m, float gap) {
            return build_rollout_shortlist(
                re,
                shortlist_logits,
                cand_t37,
                h_dealin,
                opp_likely_tenpai,
                cfg.include_safest_discard,
                cap_m,
                gap
            );
        };
        const std::vector<float> magnet_logp = (cfg.magnet_alpha > 0.0F && magnet_model)
            ? eval_magnet_root_logp(re.lc)
            : std::vector<float>{};

        std::vector<int> top_cands;
        if (use_sh) {
            top_cands = run_stage1_halving(
                root,
                hero,
                re,
                magnet_logp,
                build_cands(cfg.stage1_candidates, cfg.stage1_logit_gap),
                init_k,
                live_wall,
                turn_seed,
                cfg,
                stats
            );
            if (top_cands.empty()) {
                ++stats.sh_early_exits;
                stats.rollout_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
                return finish_return(re.top1);
            }
            if (try_load_pondered_worlds(
                    ponder_slot,
                    root,
                    hero,
                    turn_seed ^ 0x9E3779B97F4A7C15ULL,
                    stats
                )) {
                r0_ponder_preloaded = true;
            } else if (!cfg.crn_opp_groups || effective_opp_groups(cfg) <= 1) {
                static_cast<void>(sample_inject_and_dealin(
                    root,
                    hero,
                    re,
                    turn_seed ^ 0x9E3779B97F4A7C15ULL,
                    max_k,
                    stats
                ));
            }
        } else {
            top_cands = build_cands(max_m, 0.0F);
        }
        const int picked = run_stage2_anytime(
            root,
            hero,
            re,
            magnet_logp,
            top_cands,
            live_wall,
            turn_seed ^ 0x9E3779B97F4A7C15ULL,
            want_vrpo,
            r0_ponder_preloaded,
            t_start,
            cfg,
            stats
        );
        stats.rollout_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
        return finish_return(picked);
    }
};

V71Rung1SearchRunner::V71Rung1SearchRunner(
    const mahcu::Tables& tables,
    const V71PolicyParams& actor,
    const V71PolicyParams* priv_critic,
    V71Rung1SearchConfig cfg,
    cudaStream_t stream
)
    : cfg_(std::move(cfg)),
      impl_(std::make_unique<Impl>(tables, actor, priv_critic, cfg_, stream)) {}

V71Rung1SearchRunner::~V71Rung1SearchRunner() = default;

int V71Rung1SearchRunner::select_action(
    const mahcu::State& root,
    std::uint64_t turn_seed,
    mahcu::DealInTable34* dealin_out,
    std::uint32_t ponder_slot
) {
    const auto t_start = std::chrono::steady_clock::now();
    ++stats_.total_turns;
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool is_all_last = (root.round.round >= root.round.round_limit);
    const RootEvalOut re = impl_->eval_root_with_beliefs(root, hero, is_all_last);
    return impl_->select_with_root(
        root,
        hero,
        is_all_last,
        re,
        turn_seed,
        dealin_out,
        ponder_slot,
        t_start,
        cfg_,
        stats_
    );
}

int V71Rung1SearchRunner::select_action_precomputed(
    const mahcu::State& root,
    const V71PrecomputedRoot& pre,
    std::uint64_t turn_seed,
    mahcu::DealInTable34* dealin_out,
    std::uint32_t ponder_slot
) {
    const auto t_start = std::chrono::steady_clock::now();
    ++stats_.total_turns;
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool is_all_last = (root.round.round >= root.round.round_limit);
    const bool need_magnet = (cfg_.magnet_alpha > 0.0F && impl_->magnet_model != nullptr);
    const RootEvalOut re =
        impl_->hydrate_precomputed_root(root, hero, is_all_last, need_magnet, pre);
    return impl_->select_with_root(
        root,
        hero,
        is_all_last,
        re,
        turn_seed,
        dealin_out,
        ponder_slot,
        t_start,
        cfg_,
        stats_
    );
}

int V71Rung1SearchRunner::ponder_step(
    std::uint32_t slot,
    const mahcu::State& pub_state,
    int mcmc_steps,
    std::uint64_t seed
) {
    return impl_->run_ponder_step(slot, pub_state, mcmc_steps, seed, cfg_, stats_);
}

void V71Rung1SearchRunner::clear_ponder_slot(std::uint32_t slot) noexcept {
    impl_->ponder_slots.erase(slot);
}

}  // namespace hydra3::v71
