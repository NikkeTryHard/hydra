#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_bc.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "v72_test_tmp.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "../src/v72_bc_state_bridge.hpp"
#include "hydra3/hydra3_bc.h"
#endif

#ifndef HYDRA3_TEST_ASSETS_DIR
#define HYDRA3_TEST_ASSETS_DIR "mahcu/assets"
#endif

namespace hydra3::v72::bc_test {

struct CeLossTestArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* forced = nullptr;
    const float* actor_weight = nullptr;
    float* d_logits_out = nullptr;
    float* stats_out7 = nullptr;
    int batch = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    float grad_scale = 1.0F;
};

struct MatchChosenTestArgs {
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    const std::uint8_t* term_ranks4_abs = nullptr;
    const std::uint8_t* actor_seat = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    std::uint8_t* chosen_idx_out = nullptr;
    std::uint8_t* rank4_rel_out = nullptr;
    float* hlgauss_mask_out = nullptr;
    std::uint32_t* mismatch_count = nullptr;
    int batch = 0;
};

struct ScatterQTestArgs {
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    const std::uint8_t* rank4_rel = nullptr;
    const float* kyoku_delta_pts = nullptr;
    float* q_rank4_soft_targets = nullptr;
    float* q_rank4_mask = nullptr;
    float* q_targets = nullptr;
    float* q_mask = nullptr;
    float* q_rank4_opp_soft_targets = nullptr;
    float* q_rank4_opp_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    V72PayoffVec payoff{};
    int batch = 0;
};

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream);
void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream);
void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream);
double last_ddp_max_abs_diff() noexcept;
bool last_ddp_ranks_bit_identical() noexcept;

}  // namespace hydra3::v72::bc_test

namespace {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using namespace hydra3::v72;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    Sz n = 0U;

    explicit DevBuf(Sz cnt) : n(cnt) {
        if (n > 0U) {
            ck(cudaMalloc(&p, n * sizeof(T)), "gtest_v72_bc cudaMalloc");
            ck(cudaMemset(p, 0, n * sizeof(T)), "gtest_v72_bc cudaMemset");
        }
    }

    explicit DevBuf(const std::vector<T>& h) : DevBuf(h.size()) {
        upload(h);
    }

    ~DevBuf() {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void zero() const {
        if (n > 0U) {
            ck(cudaMemset(p, 0, n * sizeof(T)), "gtest_v72_bc zero");
        }
    }

    void upload(const std::vector<T>& h) const {
        if (h.size() != n) {
            throw std::runtime_error("gtest_v72_bc upload size mismatch");
        }
        if (n > 0U) {
            ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "gtest_v72_bc H2D");
        }
    }

    std::vector<T> dl() const {
        std::vector<T> o(n);
        if (n > 0U) {
            ck(cudaMemcpy(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "gtest_v72_bc D2H");
        }
        return o;
    }
};

double eval_ref_smooth_loss(
    const std::vector<float>& logits,
    const std::vector<std::int8_t>& desc,
    const std::vector<U32>& offsets,
    const std::vector<std::uint8_t>& lc,
    const std::vector<std::uint8_t>& chosen,
    const std::vector<std::uint8_t>& forced,
    const std::vector<float>& aw,
    double label_smoothing,
    double grad_scale
) {
    const Sz B = lc.size();
    double tot_aw = 0.0;
    for (Sz b = 0U; b < B; ++b) {
        const int cnt = static_cast<int>(lc[b]);
        const int ch = static_cast<int>(chosen[b]);
        if (cnt > 1 && forced[b] == 0U && ch < cnt && aw[b] > 0.0F) {
            tot_aw += static_cast<double>(aw[b]);
        }
    }
    if (tot_aw <= 0.0) {
        return 0.0;
    }
    double loss = 0.0;
    for (Sz b = 0U; b < B; ++b) {
        const int cnt = static_cast<int>(lc[b]);
        const int ch = static_cast<int>(chosen[b]);
        if (!(cnt > 1 && forced[b] == 0U && ch < cnt && aw[b] > 0.0F)) {
            continue;
        }
        const U32 off = offsets[b];
        bool has_win = false;
        double mx = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            mx = std::max(mx, static_cast<double>(logits[idx]));
            const int kd = static_cast<int>(desc[idx * 16U + 1U]);
            if (kd == 9 || kd == 10) {
                has_win = true;
            }
        }
        double se = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            se += std::exp(static_cast<double>(logits[idx]) - mx);
        }
        const double lse = mx + std::log(se);
        const double eps = (label_smoothing > 0.0 && cnt > 2 && !has_win) ? label_smoothing : 0.0;
        const double eu = eps / static_cast<double>(cnt);
        double row_ce = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            const double qk = ((k == ch) ? (1.0 - eps) : 0.0) + eu;
            row_ce += qk * (lse - static_cast<double>(logits[idx]));
        }
        loss += (static_cast<double>(aw[b]) / tot_aw) * grad_scale * row_ce;
    }
    return loss;
}

TEST(V72Bc, BcCeLossBwdFiniteDiffAndWinMask) {
    // 8 lanes testing:
    //  0: normal discard lc=6 (smoothing eps=0.05 active)
    //  1: legal Ron (kind=9) present at non-chosen k=3 -> forces eps=0
    //  2: legal Tsumo (kind=10) present at chosen k=1 -> forces eps=0
    //  3: lc=2 -> forces eps=0
    //  4: lc=1 -> masked (exact 0.0F grad)
    //  5: forced=1 -> masked (exact 0.0F grad)
    //  6: chosen=255 (>= lc) -> masked (exact 0.0F grad)
    //  7: actor_weight=0.0F -> masked (exact 0.0F grad)
    const std::vector<std::uint8_t> h_lc{6U, 5U, 4U, 2U, 1U, 4U, 4U, 4U};
    const std::vector<std::uint8_t> h_ch{2U, 0U, 1U, 1U, 0U, 2U, 255U, 1U};
    const std::vector<std::uint8_t> h_forced{0U, 0U, 0U, 0U, 0U, 1U, 0U, 0U};
    const std::vector<float> h_aw{1.5F, 2.0F, 0.75F, 1.25F, 1.0F, 1.0F, 1.0F, 0.0F};
    const int B = static_cast<int>(h_lc.size());

    std::vector<U32> h_off(static_cast<Sz>(B), 0U);
    U32 total_cands = 0U;
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<Sz>(b)] = total_cands;
        total_cands += static_cast<U32>(h_lc[static_cast<Sz>(b)]);
    }

    std::vector<float> h_logits(total_cands, 0.0F);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(total_cands) * 16U, -1);
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            h_logits[idx] = 0.37F * static_cast<float>((b * 5 + k * 3) % 11 - 5);
            h_desc[static_cast<Sz>(idx) * 16U + 0U] = static_cast<std::int8_t>(10 + k);
            h_desc[static_cast<Sz>(idx) * 16U + 1U] = static_cast<std::int8_t>(1);
        }
    }
    // Lane 1 has Ron (kind=9) at non-chosen k=3; Lane 2 has Tsumo (kind=10) at chosen k=1.
    h_desc[(static_cast<Sz>(h_off[1]) + 3U) * 16U + 1U] = 9;
    h_desc[(static_cast<Sz>(h_off[2]) + 1U) * 16U + 1U] = 10;

    constexpr float kLs = 0.05F;
    constexpr float kGradScale = 0.5F;

    DevBuf<float> d_logits(h_logits);
    DevBuf<std::int8_t> d_desc(h_desc);
    DevBuf<U32> d_off(h_off);
    DevBuf<std::uint8_t> d_lc(h_lc);
    DevBuf<std::uint8_t> d_ch(h_ch);
    DevBuf<std::uint8_t> d_forced(h_forced);
    DevBuf<float> d_aw(h_aw);
    DevBuf<float> d_dlogits(total_cands);
    DevBuf<float> d_stats7(7U);

    // Pre-fill d_logits with sentinel to verify masked lanes are explicitly overwritten with 0.0F.
    const std::vector<float> sentinel(total_cands, 123.456F);
    d_dlogits.upload(sentinel);

    bc_test::CeLossTestArgs args{};
    args.logits = d_logits.p;
    args.desc_compact = d_desc.p;
    args.offsets = d_off.p;
    args.lc = d_lc.p;
    args.chosen_idx = d_ch.p;
    args.forced = d_forced.p;
    args.actor_weight = d_aw.p;
    args.d_logits_out = d_dlogits.p;
    args.stats_out7 = d_stats7.p;
    args.batch = B;
    args.cand_cap = static_cast<int>(total_cands);
    args.label_smoothing = kLs;
    args.grad_scale = kGradScale;
    bc_test::launch_ce_loss_bwd(args, nullptr);
    ck(cudaDeviceSynchronize(), "ce sync");

    const auto got_grad = d_dlogits.dl();
    const auto got_stats = d_stats7.dl();

    // Active weights sum = 1.5 + 2.0 + 0.75 + 1.25 = 5.5; active count = 4.
    EXPECT_NEAR(static_cast<double>(got_stats[4]), 5.5, 1.0e-5);
    EXPECT_NEAR(static_cast<double>(got_stats[5]), 4.0, 1.0e-5);
    const double ref_loss = eval_ref_smooth_loss(
        h_logits,
        h_desc,
        h_off,
        h_lc,
        h_ch,
        h_forced,
        h_aw,
        static_cast<double>(kLs),
        static_cast<double>(kGradScale)
    );
    const double gpu_smooth_loss =
        (static_cast<double>(got_stats[6]) / static_cast<double>(got_stats[4])) *
        static_cast<double>(kGradScale);
    EXPECT_NEAR(gpu_smooth_loss, ref_loss, 1.0e-5);

    // Verify exact 0.0F gradient on every masked lane (4, 5, 6, 7).
    for (int b = 4; b < B; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            EXPECT_EQ(got_grad[idx], 0.0F) << "masked lane b=" << b << " k=" << k;
        }
    }

    // Verify central finite-difference gradient < 1e-4 for every single candidate across all lanes.
    constexpr double kEpsFd = 1.0e-3;
    std::vector<float> z_pert = h_logits;
    for (U32 idx = 0U; idx < total_cands; ++idx) {
        z_pert[idx] = static_cast<float>(static_cast<double>(h_logits[idx]) + kEpsFd);
        const double lp = eval_ref_smooth_loss(
            z_pert,
            h_desc,
            h_off,
            h_lc,
            h_ch,
            h_forced,
            h_aw,
            static_cast<double>(kLs),
            static_cast<double>(kGradScale)
        );
        z_pert[idx] = static_cast<float>(static_cast<double>(h_logits[idx]) - kEpsFd);
        const double lm = eval_ref_smooth_loss(
            z_pert,
            h_desc,
            h_off,
            h_lc,
            h_ch,
            h_forced,
            h_aw,
            static_cast<double>(kLs),
            static_cast<double>(kGradScale)
        );
        z_pert[idx] = h_logits[idx];
        const double fd = (lp - lm) / (2.0 * kEpsFd);
        EXPECT_NEAR(static_cast<double>(got_grad[idx]), fd, 1.0e-4) << "cand idx=" << idx;
    }

    // Confirm win-masked lanes (1, 2) and lc==2 lane (3) match eps=0.0F identically,
    // while non-win lc=6 lane (0) genuinely differs from eps=0.0F.
    d_stats7.zero();
    DevBuf<float> d_dlogits_no_ls(total_cands);
    args.d_logits_out = d_dlogits_no_ls.p;
    args.label_smoothing = 0.0F;
    bc_test::launch_ce_loss_bwd(args, nullptr);
    ck(cudaDeviceSynchronize(), "ce no_ls sync");
    const auto grad_no_ls = d_dlogits_no_ls.dl();

    double lane0_diff = 0.0;
    for (int k = 0; k < static_cast<int>(h_lc[0]); ++k) {
        const U32 idx = h_off[0] + static_cast<U32>(k);
        lane0_diff = std::max(
            lane0_diff,
            std::fabs(static_cast<double>(got_grad[idx]) - static_cast<double>(grad_no_ls[idx]))
        );
    }
    EXPECT_GT(lane0_diff, 1.0e-3);

    for (int b = 1; b <= 3; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            EXPECT_NEAR(
                static_cast<double>(got_grad[idx]),
                static_cast<double>(grad_no_ls[idx]),
                1.0e-7
            ) << "win/lc<=2 lane b="
              << b << " k=" << k;
        }
    }

    // Also verify match_chosen + scatter_q_targets kernels on actor-relative rank rotation & payoff.
    const std::vector<std::uint8_t> h_aid{12U, 10U, 99U, 255U, 10U, 12U, 11U, 11U};
    const std::vector<std::uint8_t> h_seat{1U, 2U, 3U, 0U, 0U, 1U, 2U, 3U};
    const std::vector<std::uint8_t> h_ckeep{1U, 1U, 1U, 0U, 0U, 1U, 1U, 1U};
    std::vector<std::uint8_t> h_ranks_abs(static_cast<Sz>(B) * 4U, 0U);
    for (int b = 0; b < B; ++b) {
        h_ranks_abs[static_cast<Sz>(b) * 4U + 0U] = 3U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 1U] = 0U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 2U] = 2U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 3U] = 1U;
    }
    const std::vector<float> h_kpts{8000.0F, -3900.0F, 1000.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    DevBuf<std::uint8_t> d_aid(h_aid);
    DevBuf<std::uint8_t> d_seat(h_seat);
    DevBuf<std::uint8_t> d_ckeep(h_ckeep);
    DevBuf<std::uint8_t> d_ranks_abs(h_ranks_abs);
    DevBuf<std::uint8_t> d_ch_out(static_cast<Sz>(B));
    DevBuf<std::uint8_t> d_rk_rel(static_cast<Sz>(B) * 4U);
    DevBuf<float> d_hlg_m(static_cast<Sz>(B));
    DevBuf<U32> d_mm(1U);

    bc_test::launch_match_chosen(
        {d_desc.p,
         d_off.p,
         d_lc.p,
         d_aid.p,
         d_ranks_abs.p,
         d_seat.p,
         d_ckeep.p,
         d_ch_out.p,
         d_rk_rel.p,
         d_hlg_m.p,
         d_mm.p,
         B},
        nullptr
    );

    DevBuf<float> d_kpts(h_kpts);
    DevBuf<float> d_qrk4(static_cast<Sz>(total_cands) * 4U);
    DevBuf<float> d_qrk4_m(total_cands);
    DevBuf<float> d_qt(total_cands);
    DevBuf<float> d_qm(total_cands);
    DevBuf<float> d_qopp(static_cast<Sz>(total_cands) * 12U);
    DevBuf<float> d_qopp_m(total_cands);
    DevBuf<float> d_ct(static_cast<Sz>(total_cands) * 4U);
    DevBuf<float> d_ct_m(total_cands);

    const V72PayoffVec pl = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    bc_test::launch_scatter_q_targets(
        {d_off.p,
         d_lc.p,
         d_ch_out.p,
         d_ckeep.p,
         d_rk_rel.p,
         d_kpts.p,
         d_qrk4.p,
         d_qrk4_m.p,
         d_qt.p,
         d_qm.p,
         d_qopp.p,
         d_qopp_m.p,
         d_ct.p,
         d_ct_m.p,
         pl,
         B},
        nullptr
    );
    ck(cudaDeviceSynchronize(), "match+scatter sync");

    const auto got_ch = d_ch_out.dl();
    const auto got_rk = d_rk_rel.dl();
    const auto got_mm = d_mm.dl();
    const auto got_qt = d_qt.dl();
    const auto got_qm = d_qm.dl();
    const auto got_qrk4 = d_qrk4.dl();
    const auto got_ct = d_ct.dl();
    const auto got_ct_m = d_ct_m.dl();

    // Lane 0: aid=12 -> k=2; Lane 1: aid=10 -> k=0; Lane 2: aid=99 -> mismatch (255);
    // Lane 3: aid=255 (padded) -> 255 without mismatch increment -> mismatch_count == 1!
    EXPECT_EQ(got_ch[0], 2U);
    EXPECT_EQ(got_ch[1], 0U);
    EXPECT_EQ(got_ch[2], 255U);
    EXPECT_EQ(got_ch[3], 255U);
    EXPECT_EQ(got_mm[0], 1U);

    // Lane 0 actor_seat=1 -> rel ranks = abs[(1+r)&3] = {0, 2, 1, 3}; hero_rk=0 -> pl.u[0]=1.0F.
    EXPECT_EQ(got_rk[0], 0U);
    EXPECT_EQ(got_rk[1], 2U);
    EXPECT_EQ(got_rk[2], 1U);
    EXPECT_EQ(got_rk[3], 3U);
    // Lane 3 padded -> rel ranks = 255.
    EXPECT_EQ(got_rk[3U * 4U + 0U], 255U);

    const U32 c0 = h_off[0] + 2U;
    EXPECT_FLOAT_EQ(got_qm[c0], 1.0F);
    EXPECT_FLOAT_EQ(got_qt[c0], pl.u[0]);
    EXPECT_FLOAT_EQ(got_qrk4[static_cast<Sz>(c0) * 4U + 0U], 1.0F);
    EXPECT_FLOAT_EQ(got_qrk4[static_cast<Sz>(c0) * 4U + 1U], 0.0F);
    EXPECT_FLOAT_EQ(got_ct_m[c0], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 0U], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 1U], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 2U], 0.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 3U], 1.0F);
}

#ifdef HYDRA3_HAS_BC_RUST

constexpr const char* kRealisticMjaiGame = R"json({"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","5mr","5m","E","S"],["E","E","4m","6m","8m","4p","6p","8p","4s","6s","8s","N","C"],["1m","3m","7m","1p","3p","7p","1s","3s","7s","S","N","P","F"],["2m","4m","9m","2p","4p","9p","2s","4s","9s","W","N","P","F"]]}
{"type":"tsumo","actor":0,"pai":"W"}
{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}
{"type":"pon","actor":1,"target":0,"pai":"E","consumed":["E","E"]}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"S"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"W","tsumogiri":false}
{"type":"reach_accepted","actor":0}
{"type":"tsumo","actor":1,"pai":"P"}
{"type":"dahai","actor":1,"pai":"P","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"F"}
{"type":"dahai","actor":2,"pai":"S","tsumogiri":false}
{"type":"hora","actor":0,"target":2,"pai":"S","scores":[36000,25000,14000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";

double extract_json_number(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const Sz pos = line.find(pat);
    if (pos == std::string::npos) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const char* beg = line.c_str() + pos + pat.size();
    char* end = nullptr;
    const double val = std::strtod(beg, &end);
    if (end == beg) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return val;
}

TEST(V72Bc, RustMjaiToWireV7EndToEndParity) {
    mahcu::TableSet tables_owner{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tables_owner, err)) << err;

    const std::string mjai(kRealisticMjaiGame);
    H3BcReplayV72Result rep{};
    ASSERT_EQ(
        h3_bc_replay_v72_bytes(
            reinterpret_cast<const std::uint8_t*>(mjai.data()),
            mjai.size(),
            &rep
        ),
        0
    ) << h3_bc_last_error();

    struct ReplayGuard {
        H3BcReplayV72Result* r;

        ~ReplayGuard() {
            h3_bc_replay_v72_free(r);
        }
    } rguard{&rep};

    ASSERT_GT(rep.decisions_len, 0U);
    const int N = static_cast<int>(rep.decisions_len);
    const Sz nu = static_cast<Sz>(N);
    const U32 cap_cands = static_cast<U32>(N) * 64U;

    std::vector<mahcu::State> h_states(nu);
    std::vector<std::uint8_t> h_aid(nu);
    std::vector<std::uint8_t> h_seat(nu);
    std::vector<std::uint8_t> h_ranks_abs(nu * 4U);
    for (int i = 0; i < N; ++i) {
        const H3BcV72RawDecision& raw = rep.decisions[i];
        v72_bc_raw_to_mahcu_state(raw, h_states[static_cast<Sz>(i)], &tables_owner.view);
        h_aid[static_cast<Sz>(i)] = raw.chosen_action_id;
        h_seat[static_cast<Sz>(i)] = raw.pub.seat;
        for (int p = 0; p < 4; ++p) {
            h_ranks_abs[static_cast<Sz>(i) * 4U + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    }

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, N, 742026ULL, false);

    DevBuf<std::uint16_t> d_tok71(nu * static_cast<Sz>(mahcu::kTokenFloatsV71));
    DevBuf<std::int8_t> d_desc_dense(nu * 125U * 16U);
    DevBuf<std::int8_t> d_desc_comp(static_cast<Sz>(cap_cands) * 16U);
    DevBuf<U32> d_off(nu);
    DevBuf<std::uint8_t> d_lc(nu);
    DevBuf<U32> d_tc2(2U);
    DevBuf<std::uint16_t> d_tok72_pub(nu * static_cast<Sz>(kV72PublicWireFloats));
    DevBuf<std::uint16_t> d_tok72_priv(nu * static_cast<Sz>(kV72PrivWireFloats));
    DevBuf<std::uint16_t> d_tok_ext(nu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
    DevBuf<std::uint16_t> d_cand_feat(
        static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols)
    );
    DevBuf<U32> d_ev(nu * static_cast<Sz>(kV73MaxEvents));
    DevBuf<std::int32_t> d_ev_lens(nu);
    DevBuf<float> d_b1(nu * 148U);
    DevBuf<float> d_b1_rows(nu * 4U);
    DevBuf<float> d_b1_cols(nu * 37U);
    DevBuf<U64> d_b2_wait(nu * 3U);
    DevBuf<U64> d_b2_danger(nu * 3U);

    batch.upload_states_async(h_states.data(), N, nullptr);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_tok71.p;
    pv.desc_i8 = d_desc_dense.p;
    pv.tok_v72_pub_bf16 = d_tok72_pub.p;
    pv.events_u32 = d_ev.p;
    pv.event_lens = d_ev_lens.p;
    pv.tok_v72_priv_bf16 = d_tok72_priv.p;
    pv.b1_cd1_4x37 = d_b1.p;
    pv.b1_row_sums_4 = d_b1_rows.p;
    pv.b1_col_sums_37 = d_b1_cols.p;
    pv.b2_wait_u64 = d_b2_wait.p;
    pv.b2_danger_u64 = d_b2_danger.p;
    pv.tok_ext_bf16 = d_tok_ext.p;
    pv.cand_feat_bf16 = d_cand_feat.p;
    pv.max_events = kV73MaxEvents;
    pv.compact_desc_i8 = d_desc_comp.p;
    pv.compact_offsets = d_off.p;
    pv.compact_lc = d_lc.p;
    pv.d_tc2_out = d_tc2.p;
    pv.compact_cap_cands = cap_cands;
    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a(true);
        batch.encode_packet_v72_dense_async(pv, nullptr);
    }

    DevBuf<std::uint8_t> d_aid(h_aid);
    DevBuf<std::uint8_t> d_seat(h_seat);
    DevBuf<std::uint8_t> d_ranks_abs(h_ranks_abs);
    DevBuf<std::uint8_t> d_chosen_idx(nu);
    DevBuf<std::uint8_t> d_rank4_rel(nu * 4U);
    DevBuf<U32> d_mm(1U);

    bc_test::launch_match_chosen(
        {d_desc_comp.p,
         d_off.p,
         d_lc.p,
         d_aid.p,
         d_ranks_abs.p,
         d_seat.p,
         nullptr,
         d_chosen_idx.p,
         d_rank4_rel.p,
         nullptr,
         d_mm.p,
         N},
        nullptr
    );
    ck(cudaDeviceSynchronize(), "e2e parity sync");

    const auto got_tc2 = d_tc2.dl();
    const auto got_lc = d_lc.dl();
    const auto got_ch = d_chosen_idx.dl();
    const auto got_mm = d_mm.dl();
    const U32 tc = got_tc2[0];
    ASSERT_GT(tc, 0U);
    ASSERT_LE(tc, cap_cands);

    // Zero action mismatches across the full game!
    EXPECT_EQ(got_mm[0], 0U);
    for (int i = 0; i < N; ++i) {
        EXPECT_LT(got_ch[static_cast<Sz>(i)], got_lc[static_cast<Sz>(i)]) << "decision i=" << i;
    }

    // Zero NaNs/Infs across public wire, priv wire, v7.3 tok_ext, and compact cand_feat.
    auto check_bf16_finite = [](const std::vector<std::uint16_t>& buf, Sz count, const char* tag) {
        for (Sz i = 0U; i < count; ++i) {
            const U32 u32 = static_cast<U32>(buf[i]) << 16U;
            float f = 0.0F;
            std::memcpy(&f, &u32, sizeof(f));
            ASSERT_TRUE(std::isfinite(f)) << tag << " non-finite at idx=" << i;
        }
    };
    check_bf16_finite(d_tok72_pub.dl(), d_tok72_pub.n, "tok72_pub");
    check_bf16_finite(d_tok72_priv.dl(), d_tok72_priv.n, "tok72_priv");
    check_bf16_finite(d_tok_ext.dl(), d_tok_ext.n, "tok_ext");
    check_bf16_finite(d_cand_feat.dl(), static_cast<Sz>(tc) * 16U, "cand_feat");

    // Exact unseen-tile conservation sum(b1_cd1) == |U| for every decision.
    const auto h_b1 = d_b1.dl();
    const auto h_b1_rows = d_b1_rows.dl();
    const auto h_b1_cols = d_b1_cols.dl();
    for (int i = 0; i < N; ++i) {
        const Sz iu = static_cast<Sz>(i);
        const H3BcV72RawDecision& raw = rep.decisions[i];
        const int actor = static_cast<int>(raw.pub.seat) & 3;

        double b1_total = 0.0;
        for (int z = 0; z < 4; ++z) {
            double rsum = 0.0;
            for (int f = 0; f < 37; ++f) {
                const float v = h_b1[iu * 148U + static_cast<Sz>(z) * 37U + static_cast<Sz>(f)];
                ASSERT_TRUE(std::isfinite(v));
                ASSERT_GE(v, 0.0F);
                rsum += static_cast<double>(v);
            }
            EXPECT_NEAR(rsum, static_cast<double>(h_b1_rows[iu * 4U + static_cast<Sz>(z)]), 1.0e-5)
                << "i=" << i << " row=" << z;
            b1_total += rsum;
        }
        double csum_tot = 0.0;
        for (int f = 0; f < 37; ++f) {
            double csum = 0.0;
            for (int z = 0; z < 4; ++z) {
                csum += static_cast<double>(
                    h_b1[iu * 148U + static_cast<Sz>(z) * 37U + static_cast<Sz>(f)]
                );
            }
            EXPECT_NEAR(csum, static_cast<double>(h_b1_cols[iu * 37U + static_cast<Sz>(f)]), 1.0e-5)
                << "i=" << i << " col=" << f;
            csum_tot += csum;
        }
        EXPECT_NEAR(b1_total, csum_tot, 1.0e-5) << "i=" << i;

        int opp_tiles_sum = 0;
        for (int z = 0; z < 3; ++z) {
            const int opp = (actor + 1 + z) & 3;
            int hcnt = 0;
            for (int t = 0; t < 37; ++t) {
                hcnt += static_cast<int>(raw.all_hands_with_red[opp][t]);
            }
            EXPECT_NEAR(
                static_cast<double>(h_b1_rows[iu * 4U + static_cast<Sz>(z)]),
                static_cast<double>(hcnt),
                1.0e-5
            ) << "i="
              << i << " opp_z=" << z;
            opp_tiles_sum += hcnt;
        }
        const int expected_unseen = opp_tiles_sum + static_cast<int>(raw.pub.live_wall) +
            (14 - static_cast<int>(raw.pub.dora_len));
        EXPECT_NEAR(b1_total, static_cast<double>(expected_unseen), 1.0e-4)
            << "unseen conservation failed at decision i=" << i;
    }
}

TEST(V72Bc, BcV72DdpLockstepAndCkptRoundtrip) {
    namespace fs = std::filesystem;
    const std::string root_tmp = hydra3::v72::test_util::tmp_path("test_v72_bc_ddp");
    const std::string train_dir = root_tmp + "/train";
    const std::string val_dir = root_tmp + "/val";
    const std::string out_dir = root_tmp + "/out";

    std::error_code rm_ec;
    fs::remove_all(root_tmp, rm_ec);
    fs::create_directories(train_dir);
    fs::create_directories(val_dir);
    fs::create_directories(out_dir);

    for (int g = 0; g < 8; ++g) {
        std::ofstream ofs(train_dir + "/game_" + std::to_string(g) + ".jsonl");
        ofs << kRealisticMjaiGame;
    }
    for (int g = 0; g < 2; ++g) {
        std::ofstream ofs(val_dir + "/val_game_" + std::to_string(g) + ".jsonl");
        ofs << kRealisticMjaiGame;
    }

    V72ModelConfig tiny_actor = v72_actor_5m_config();
    tiny_actor.width = 64;
    tiny_actor.depth = 2;
    tiny_actor.heads = 1;
    tiny_actor.head_dim = 64;
    tiny_actor.swiglu_ff = 128;

    V72BcConfig cfg{};
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.dirs = {train_dir};
    cfg.val_dirs = {val_dir};
    cfg.tenhou_00a9_only = false;
    cfg.actor_cfg = tiny_actor;
    cfg.train_privq = true;
    cfg.qboost_4seat = true;
    cfg.critic_subsample_kyoku = false;
    cfg.gpus = 2;
    cfg.test_same_gpu = true;
    cfg.batch_size = 16;
    cfg.grad_accum = 1;
    cfg.chunk_decisions = 128;
    cfg.reservoir_decisions = 0;
    cfg.num_workers = 2;
    cfg.epochs = 2;
    cfg.max_steps = 2;
    cfg.val_max_decisions = 32;
    cfg.log_every = 1;
    cfg.val_every = 2;
    cfg.save_every = 2;
    cfg.seed = 742026ULL;
    cfg.actor_lr = 1.0e-3F;
    cfg.critic_lr = 1.0e-3F;
    cfg.warmup_frac = 0.0F;
    cfg.label_smoothing = 0.0F;

    const V72BcSummary sum = run_v72_bc_ddp(cfg);
    EXPECT_EQ(sum.steps_done, 2ULL);
    EXPECT_EQ(sum.decisions_seen, 64ULL);
    EXPECT_EQ(sum.action_mismatches, 0ULL);
    EXPECT_TRUE(std::isfinite(sum.last_train_ce));
    EXPECT_GT(sum.last_train_ce, 0.0);
    EXPECT_TRUE(std::isfinite(sum.last_train_q_ce));
    EXPECT_GT(sum.last_train_q_ce, 0.0);
    EXPECT_TRUE(std::isfinite(sum.best_val_ce));
    EXPECT_GT(sum.best_val_ce, 0.0);

    // Verify finite decreasing loss across steps 1 -> 2 in metrics.jsonl.
    {
        std::ifstream mfs(out_dir + "/metrics.jsonl");
        ASSERT_TRUE(mfs.good());
        std::vector<double> step_ces;
        for (std::string line; std::getline(mfs, line);) {
            if (!line.empty()) {
                step_ces.push_back(extract_json_number(line, "train_ce"));
            }
        }
        ASSERT_EQ(step_ces.size(), 2U);
        EXPECT_TRUE(std::isfinite(step_ces[0]));
        EXPECT_TRUE(std::isfinite(step_ces[1]));
        EXPECT_LT(step_ces[1], step_ces[0]) << "expected train_ce to decrease from step 1 ("
                                            << step_ces[0] << ") to step 2 (" << step_ces[1] << ")";
    }

    // Verify multi-rank DDP lockstep parity.
    EXPECT_LE(bc_test::last_ddp_max_abs_diff(), 1.0e-5)
        << "DDP rank weight divergence detected: max_abs_diff=" << bc_test::last_ddp_max_abs_diff();

    // Verify checkpoints exist and load cleanly via V72ModelParams::load_safetensors.
    ASSERT_TRUE(fs::exists(out_dir + "/actor.ema.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/actor.latest.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/actor.best.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.ema.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.latest.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.best.safetensors"));

    V72ModelConfig load_acfg = tiny_actor;
    load_acfg.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    V72ModelParams reloaded_actor;
    reloaded_actor.allocate_and_init(load_acfg, 999ULL, false, false);
    ASSERT_NO_THROW(reloaded_actor.load_safetensors(sum.final_actor_ckpt, false));

    V72ModelConfig load_qcfg = v72_make_priv_qcritic_for(load_acfg);
    load_qcfg.privq_factorization_a = true;
    load_qcfg.enable_dist_q_rank4 = true;
    V72ModelParams reloaded_privq;
    reloaded_privq.allocate_and_init(load_qcfg, 999ULL, false, true);
    ASSERT_NO_THROW(reloaded_privq.load_safetensors(sum.final_privq_ckpt, false));

    auto verify_finite_nonzero = [](const V72ModelParams& mdl, const char* tag) {
        std::vector<float> h(mdl.total_numel);
        ck(cudaMemcpy(h.data(), mdl.master_f32, h.size() * sizeof(float), cudaMemcpyDeviceToHost),
           tag);
        double sq = 0.0;
        for (Sz i = 0U; i < h.size(); ++i) {
            ASSERT_TRUE(std::isfinite(h[i])) << tag << " non-finite param at " << i;
            sq += static_cast<double>(h[i]) * static_cast<double>(h[i]);
        }
        EXPECT_GT(sq, 0.0) << tag << " loaded all-zero weights";
    };
    verify_finite_nonzero(reloaded_actor, "reloaded_actor");
    verify_finite_nonzero(reloaded_privq, "reloaded_privq");

    fs::remove_all(root_tmp, rm_ec);
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace
