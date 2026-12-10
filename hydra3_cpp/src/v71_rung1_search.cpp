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
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"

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

    V71BeliefSampleResult sampled{};
    std::vector<mahcu::State> h_states;
    std::vector<std::uint16_t> h_roll_slot;
    std::vector<std::uint32_t> h_roll_off;
    std::vector<std::uint8_t> h_roll_lc;
    std::vector<std::int8_t> h_roll_desc;
    std::vector<float> h_roll_logits;
    std::vector<mahcu::i32> h_roll_actions;
    std::vector<float> h_priv_v4;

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
        : actor(&actor_in),
          priv(priv_in),
          stream(stream_in),
          max_k(std::max(1, cfg.num_worlds)),
          max_m(
              (cfg.enable_1orbit_rollout && priv_in != nullptr) ? std::max(1, cfg.max_candidates)
                                                                : 1
          ),
          max_b(std::max(1, max_k * max_m)),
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
          h_states(static_cast<std::size_t>(max_b)),
          h_roll_slot(static_cast<std::size_t>(max_b)),
          h_roll_off(static_cast<std::size_t>(max_b)),
          h_roll_lc(static_cast<std::size_t>(max_b)),
          h_roll_desc(static_cast<std::size_t>(roll_act_cap) * kActionWidth),
          h_roll_logits(static_cast<std::size_t>(roll_act_cap)),
          h_roll_actions(static_cast<std::size_t>(max_b), 0),
          h_priv_v4(static_cast<std::size_t>(max_b) * 4U, 0.0F) {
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
        return out;
    }

    mahcu::DealInTable34 sample_inject_and_dealin(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        std::uint64_t turn_seed,
        V71Rung1SearchStats& stats
    ) {
        using Clock = std::chrono::steady_clock;
        const auto t_ws0 = Clock::now();
        sample_v71_belief_worlds_host(
            root,
            hero,
            re.has_beliefs ? re.b1.data() : nullptr,
            re.has_beliefs ? re.b2a.data() : nullptr,
            re.has_beliefs ? re.b2b.data() : nullptr,
            max_k,
            turn_seed,
            sampled
        );
        worlds_batch.upload_state_broadcast_async(root, max_k, stream);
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
        iv.num_worlds = max_k;
        worlds_batch.inject_belief_worlds_async(iv, stream);
        stats.world_sample_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - t_ws0).count();

        const auto t_di0 = Clock::now();
        worlds_batch.compute_analytical_dealin_table_async(hero, max_k, d_dealin, stream);
        mahcu::DealInTable34 h_dealin{};
        cp_async(&h_dealin, d_dealin, sizeof(h_dealin), cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "r1 dealin sync");
        stats.dealin_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_di0).count();
        return h_dealin;
    }

    void eval_staged_priv_leaves(
        const std::vector<int>& priv_lanes,
        const std::array<float, 4>& qk_start,
        float ppo_lambda,
        std::vector<float>& lane_util
    ) {
        if (priv_lanes.empty()) {
            return;
        }
        const auto np = static_cast<int>(priv_lanes.size());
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
            const std::array<float, 4> p4 = residual_softmax4(h_priv_v4.data() + i * 4U, qk_start);
            lane_util[static_cast<std::size_t>(priv_lanes[i])] = p4_util_10d(p4, ppo_lambda);
        }
    }

    void step_rollout_actor_rows(const std::vector<int>& actor_slots, int total_b) {
        std::fill_n(h_roll_actions.begin(), total_b, static_cast<mahcu::i32>(mahcu::kActionPass));
        const auto nr = static_cast<int>(actor_slots.size());
        for (int r = 0; r < nr; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const int sl = actor_slots[ru];
            const auto off = static_cast<std::size_t>(h_roll_off[ru]);
            const int dlc = static_cast<int>(h_roll_lc[ru]);
            if (sl < 0 || sl >= total_b || dlc <= 0) {
                continue;
            }
            int bk = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < dlc; ++k) {
                const float z = h_roll_logits[off + static_cast<std::size_t>(k)];
                if (std::isfinite(z) && z > bv) {
                    bv = z;
                    bk = k;
                }
            }
            const auto cr = (off + static_cast<std::size_t>(bk)) * kActionWidth;
            h_roll_actions[static_cast<std::size_t>(sl)] =
                static_cast<mahcu::i32>(static_cast<std::uint8_t>(h_roll_desc[cr]));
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

    std::vector<float> run_1orbit_priv_rollout(
        const mahcu::State& root,
        int hero,
        const RootEvalOut& re,
        const std::vector<int>& top_cands,
        const V71Rung1SearchConfig& cfg
    ) {
        const auto m = static_cast<int>(top_cands.size());
        const int total_b = m * max_k;
        tiled_batch.tile_worlds_from_async(worlds_batch, max_k, m, stream);

        for (int a = 0; a < m; ++a) {
            const auto ua = static_cast<std::size_t>(a);
            const auto act_id =
                static_cast<mahcu::i32>(re.cand_act[static_cast<std::size_t>(top_cands[ua])]);
            const std::size_t base = ua * static_cast<std::size_t>(max_k);
            for (int k = 0; k < max_k; ++k) {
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
        const int target_hero_turns = std::max(1, cfg.search_hero_turns);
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
        std::vector<std::pair<int, int>> ready_r_sl;
        active_rows.reserve(static_cast<std::size_t>(total_b));
        active_slots.reserve(static_cast<std::size_t>(total_b));
        actor_rows.reserve(static_cast<std::size_t>(total_b));
        actor_slots.reserve(static_cast<std::size_t>(total_b));
        ready_r_sl.reserve(static_cast<std::size_t>(total_b));
        int unscored = total_b;

        for (int ply = 1; ply <= cfg.max_orbit_plies && unscored > 0; ++ply) {
            tiled_batch.download_states_on_stream(h_states.data(), stream);
            for (int l = 0; l < total_b; ++l) {
                const auto ul = static_cast<std::size_t>(l);
                if (lane_scored[ul] != 0U) {
                    continue;
                }
                const mahcu::State& st = h_states[ul];
                if (st.terminated || st.truncated) {
                    const V71KyokuState ks_end = kyoku_state_from_mahcu(st);
                    const int rk = oorasu_rank_of_seat(ks_end.scores, ks_end.init_wind, hero);
                    lane_util[ul] = rank_util_10d(rk, cfg.ppo_lambda);
                    lane_scored[ul] = 1U;
                    --unscored;
                } else if (
                    static_cast<int>(st.round.round) != root_round ||
                    static_cast<int>(st.round.honba) != root_honba
                ) {
                    const std::array<float, 4> p4 =
                        oorasu.lookup_p4(kyoku_state_from_mahcu(st), hero);
                    lane_util[ul] = p4_util_10d(p4, cfg.ppo_lambda);
                    lane_scored[ul] = 1U;
                    --unscored;
                }
            }
            if (unscored <= 0) {
                break;
            }

            cuda_check(
                cudaMemsetAsync(roll_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
                "r1 roll zero"
            );
            tiled_batch.encode_packet_v71_async(roll_turn, stream);
            std::array<std::uint32_t, 3> h_bcur{};
            cp_async(
                h_bcur.data(),
                roll_turn.d_dec_cursor,
                3U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 roll cur sync");
            const int nd = static_cast<int>(h_bcur[0]);
            if (nd <= 0) {
                break;
            }
            cp_async(
                h_roll_slot.data(),
                roll_turn.slot,
                static_cast<std::size_t>(nd) * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 roll slot sync");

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
                const bool is_hero = (static_cast<int>(h_states[ul].current_player) == hero);
                const bool hero_can_cut = is_hero && !has_win && !(ply == 1 && root_was_claim);
                if (hero_can_cut) {
                    ++hero_turns_seen[ul];
                    if (static_cast<int>(hero_turns_seen[ul]) >= target_hero_turns) {
                        ready_r_sl.emplace_back(r, sl);
                        lane_scored[ul] = 1U;
                        --unscored;
                        continue;
                    }
                }
                actor_rows.push_back(active_rows[ru]);
                actor_slots.push_back(sl);
            }

            if (!ready_r_sl.empty()) {
                mahcu::PrivBeliefV71Views pv{};
                pv.priv_f32 = d_roll_priv_f32;
                tiled_batch.extract_v71_priv_and_belief_async(pv, stream);
                for (const auto& [r, sl] : ready_r_sl) {
                    const std::size_t dst_i = priv_lanes.size();
                    priv_lanes.push_back(sl);
                    cp_async(
                        d_priv_tok_f32 + dst_i * kTokFloats,
                        roll_gv.dst_tok_f32 + static_cast<std::size_t>(r) * kTokFloats,
                        kTokFloats * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    );
                    cp_async(
                        d_priv_feat_f32 + dst_i * kPrivFeatDim,
                        d_roll_priv_f32 + static_cast<std::size_t>(sl) * kPrivFeatDim,
                        kPrivFeatDim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    );
                }
            }
            if (unscored <= 0 || actor_rows.empty() || ply >= cfg.max_orbit_plies) {
                break;
            }

            std::uint32_t na_fwd = na_act;
            if (actor_rows.size() != active_rows.size()) {
                na_fwd = gather_roll_rows_sync(actor_rows);
                if (na_fwd == 0U) {
                    break;
                }
            }
            roll_ws.bind_for(*actor);
            V71ForwardInputs bfi{};
            bfi.tokens_f32 = roll_gv.dst_tok_f32;
            bfi.desc_i8 = roll_gv.dst_desc;
            bfi.offsets = roll_gv.dst_off;
            bfi.legal_count = roll_gv.dst_lc;
            bfi.batch = static_cast<int>(actor_rows.size());
            bfi.total_cands = static_cast<int>(na_fwd);
            bfi.cand_cap = static_cast<int>(na_fwd);
            bfi.expect_backward = false;
            bfi.run_critic = false;
            bfi.run_value_hl = false;
            V71ForwardOutputs bfo{};
            bfo.logits_out = d_roll_logits;
            runner.forward(*actor, roll_ws.workspace(), bfi, bfo, stream);
            cp_async(
                h_roll_logits.data(),
                d_roll_logits,
                static_cast<std::size_t>(na_fwd) * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 roll step sync");
            step_rollout_actor_rows(actor_slots, total_b);
        }

        if (unscored > 0) {
            for (int l = 0; l < total_b; ++l) {
                const auto ul = static_cast<std::size_t>(l);
                if (lane_scored[ul] == 0U) {
                    lane_util[ul] = p4_util_10d(
                        oorasu.lookup_p4(kyoku_state_from_mahcu(h_states[ul]), hero),
                        cfg.ppo_lambda
                    );
                }
            }
        }
        eval_staged_priv_leaves(priv_lanes, qk_start, cfg.ppo_lambda, lane_util);
        return lane_util;
    }

    int select_god_equation_sparta(
        const std::vector<float>& raw_logits,
        const std::vector<int>& top_cands,
        const std::vector<float>& lane_util,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    ) const {
        const auto m = static_cast<int>(top_cands.size());
        const auto k_sz = static_cast<std::size_t>(max_k);
        const std::vector<float> log_pi = log_softmax_vec(raw_logits);
        const float tau = std::max(cfg.tau_search, 1.0e-3F);
        std::vector<float> dq_mean(static_cast<std::size_t>(m), 0.0F);
        std::vector<float> dq_se(static_cast<std::size_t>(m), 0.0F);
        std::vector<float> z_god(
            static_cast<std::size_t>(m),
            -std::numeric_limits<float>::infinity()
        );

        z_god[0] = log_pi[static_cast<std::size_t>(top_cands[0])];
        for (int a = 1; a < m; ++a) {
            const auto ua = static_cast<std::size_t>(a);
            double sum_d = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                sum_d += static_cast<double>(lane_util[ua * k_sz + k]) -
                    static_cast<double>(lane_util[k]);
            }
            const double mean_d = sum_d / static_cast<double>(k_sz);
            double ss = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const double d = static_cast<double>(lane_util[ua * k_sz + k]) -
                    static_cast<double>(lane_util[k]) - mean_d;
                ss += d * d;
            }
            const double se = (max_k > 1)
                ? std::sqrt(ss / (static_cast<double>(k_sz) * static_cast<double>(k_sz - 1U)))
                : 0.0;
            dq_mean[ua] = static_cast<float>(mean_d);
            dq_se[ua] = static_cast<float>(se);
            z_god[ua] = log_pi[static_cast<std::size_t>(top_cands[ua])] + dq_mean[ua] / tau;
        }

        int best_a = 0;
        for (int a = 1; a < m; ++a) {
            if (z_god[static_cast<std::size_t>(a)] > z_god[static_cast<std::size_t>(best_a)]) {
                best_a = a;
            }
        }
        if (best_a != 0) {
            const auto ub = static_cast<std::size_t>(best_a);
            const float req = std::max(cfg.sparta_margin_pt, cfg.sparta_z * dq_se[ub]);
            if (dq_mean[ub] > req) {
                ++stats.sparta_overrides;
                return top_cands[ub];
            }
            ++stats.sparta_vetoes;
        }
        return top_cands[0];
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
    mahcu::DealInTable34* dealin_out
) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    ++stats_.total_turns;

    Impl& s = *impl_;
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool is_all_last = (root.round.round >= root.round.round_limit);
    const RootEvalOut re = s.eval_root_with_beliefs(root, hero, is_all_last);
    if (re.lc <= 0) {
        return mahcu::kActionPass;
    }

    auto finish_return = [&](int chosen_k) noexcept -> int {
        stats_.total_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return re.cand_act[static_cast<std::size_t>(std::clamp(chosen_k, 0, re.lc - 1))];
    };

    if (re.lc <= 1) {
        ++stats_.voi_early_exits;
        return finish_return(0);
    }

    if (is_all_last && re.can_win && re.ometa.valid != 0U && re.ometa.is_all_last != 0U) {
        std::vector<float> ol = re.raw_logits;
        const std::array<V71OorasuDecisionMeta, 1> m_arr{re.ometa};
        const std::array<std::uint32_t, 1> off_arr{0U};
        const std::array<std::uint8_t, 1> lc_arr{static_cast<std::uint8_t>(re.lc)};
        if (s.oorasu.apply_host_logits(
                m_arr,
                off_arr,
                lc_arr,
                re.cand_kind,
                /*is_action_kind=*/true,
                static_cast<std::size_t>(re.lc),
                ol.data(),
                s.stream
            ) > 0U) {
            ++stats_.oorasu_win_turns;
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
    const bool opp_likely_tenpai = any_opp_riichi || (max_b2a_prob >= cfg_.b2a_tactical_thresh);

    const bool tactical = is_all_last || opp_likely_tenpai || re.can_win || re.has_call_or_riichi;
    const bool want_vrpo = s.has_vrpo_q && (s.priv != nullptr) && (!cfg_.tactical_only || tactical);
    const bool want_rollout = cfg_.enable_1orbit_rollout && cfg_.max_candidates >= 2 &&
        (s.priv != nullptr) && (!cfg_.tactical_only || tactical);
    const bool want_oorasu_disc = is_all_last && cfg_.enable_oorasu_sashikomi && !re.can_win;
    const float eff_voi_thresh = (cfg_.voi_z_thresh <= 0.0F)
        ? 0.0F
        : (tactical ? std::max(cfg_.voi_z_thresh, cfg_.voi_tactical_z_thresh) : cfg_.voi_z_thresh);
    if ((!want_rollout && !want_vrpo && !want_oorasu_disc) ||
        (eff_voi_thresh > 0.0F && (re.top1_z - re.top2_z) > eff_voi_thresh)) {
        ++stats_.voi_early_exits;
        return finish_return(re.top1);
    }

    const mahcu::DealInTable34 h_dealin =
        s.sample_inject_and_dealin(root, hero, re, turn_seed, stats_);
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
        s.oorasu
            .apply_host_discard_sashikomi_logits(re.ometa, cand_t37, h_dealin, shortlist_logits)) {
        ++stats_.oorasu_sashikomi_turns;
    }
    if (!want_rollout && !want_vrpo) {
        const auto best_it = std::ranges::max_element(shortlist_logits);
        return finish_return(static_cast<int>(best_it - shortlist_logits.begin()));
    }

    const auto t_ro0 = Clock::now();
    ++stats_.rollout_turns;
    const auto k_sz = static_cast<std::size_t>(s.max_k);
    const auto lc_sz = static_cast<std::size_t>(re.lc);
    if (want_vrpo) {
        const std::array<float, 4> qk_start = (!cfg_.grp_path.empty() || is_all_last)
            ? s.oorasu.lookup_p4(kyoku_start_state_from_mahcu(root), hero)
            : std::array<float, 4>{0.25F, 0.25F, 0.25F, 0.25F};
        s.eval_vrpo_q_all_worlds(re, qk_start, cfg_.ppo_lambda);
        if (!want_rollout) {
            std::vector<int> all_cands(lc_sz);
            std::ranges::iota(all_cands, 0);
            std::iter_swap(all_cands.begin(), all_cands.begin() + re.top1);
            std::vector<float> lane_util(lc_sz * k_sz, 0.0F);
            for (std::size_t a = 0U; a < lc_sz; ++a) {
                const auto orig_k = static_cast<std::size_t>(all_cands[a]);
                for (std::size_t k = 0U; k < k_sz; ++k) {
                    lane_util[a * k_sz + k] = s.h_vrpo_q[k * lc_sz + orig_k];
                }
            }
            stats_.rollout_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
            return finish_return(
                s.select_god_equation_sparta(re.raw_logits, all_cands, lane_util, cfg_, stats_)
            );
        }
        const float tau = std::max(cfg_.tau_search, 1.0e-3F);
        double q0_sum = 0.0;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            q0_sum +=
                static_cast<double>(s.h_vrpo_q[k * lc_sz + static_cast<std::size_t>(re.top1)]);
        }
        const double q0_mean = q0_sum / static_cast<double>(k_sz);
        for (std::size_t c = 0U; c < lc_sz; ++c) {
            double q_sum = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                q_sum += static_cast<double>(s.h_vrpo_q[k * lc_sz + c]);
            }
            const float dq = static_cast<float>(q_sum / static_cast<double>(k_sz) - q0_mean);
            shortlist_logits[c] += dq / tau;
        }
    }

    const int m = std::min(re.lc, s.max_m);
    std::vector<int> order(lc_sz);
    std::ranges::iota(order, 0);
    std::ranges::sort(order, [&](int a, int b) {
        return shortlist_logits[static_cast<std::size_t>(a)] >
            shortlist_logits[static_cast<std::size_t>(b)];
    });
    std::vector<int> top_cands(order.begin(), order.begin() + m);
    auto it_top1 = std::ranges::find(top_cands, re.top1);
    if (it_top1 == top_cands.end()) {
        top_cands.back() = re.top1;
        it_top1 = top_cands.end() - 1;
    }
    std::iter_swap(top_cands.begin(), it_top1);

    if (cfg_.include_safest_discard && m >= 3 && opp_likely_tenpai) {
        int safest_k = -1;
        float safest_p = 2.0F;
        for (int k = 0; k < re.lc; ++k) {
            const std::uint8_t t37 = cand_t37[static_cast<std::size_t>(k)];
            if (t37 < 37U) {
                const float pdi = h_dealin.deal_in_prob[mahcu::to_tile_type(static_cast<int>(t37))];
                if (pdi < safest_p) {
                    safest_p = pdi;
                    safest_k = k;
                }
            }
        }
        if (safest_k >= 0 && std::ranges::find(top_cands, safest_k) == top_cands.end()) {
            top_cands.back() = safest_k;
        }
    }

    std::vector<float> lane_util = s.run_1orbit_priv_rollout(root, hero, re, top_cands, cfg_);
    if (want_vrpo) {
        const float wq = std::clamp(cfg_.vrpo_q_weight, 0.0F, 1.0F);
        const float wr = 1.0F - wq;
        for (int a = 0; a < m; ++a) {
            const auto ua = static_cast<std::size_t>(a);
            const auto orig_k = static_cast<std::size_t>(top_cands[ua]);
            for (std::size_t k = 0U; k < k_sz; ++k) {
                lane_util[ua * k_sz + k] =
                    wr * lane_util[ua * k_sz + k] + wq * s.h_vrpo_q[k * lc_sz + orig_k];
            }
        }
    }
    stats_.rollout_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
    return finish_return(
        s.select_god_equation_sparta(re.raw_logits, top_cands, lane_util, cfg_, stats_)
    );
}

}  // namespace hydra3::v71
