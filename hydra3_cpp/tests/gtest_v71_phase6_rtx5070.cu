#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/mxfp8_sm120a.cuh"
#include "hydra3/v71/shared_fwd_ws.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
using Rng = std::mt19937_64;

constexpr double kInvSqrt2F64 = 0.70710678118654752440;

[[nodiscard]] std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(n);
}

void sync_gpu() {
    cuda_check(cudaDeviceSynchronize(), "v71_phase6_rtx5070 sync");
}

class CudaStreamGuard {
public:
    CudaStreamGuard() {
        cuda_check(
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
            "CudaStreamGuard create"
        );
    }

    ~CudaStreamGuard() {
        if (stream_ != nullptr) {
            (void)cudaStreamSynchronize(stream_);
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    CudaStreamGuard(CudaStreamGuard&&) = delete;
    CudaStreamGuard& operator=(CudaStreamGuard&&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept {
        return stream_;
    }

    void sync() const {
        cuda_check(cudaStreamSynchronize(stream_), "CudaStreamGuard sync");
    }

private:
    cudaStream_t stream_ = nullptr;
};

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "h2d"
        );
    }
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0U) {
        cuda_check(cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    }
    return out;
}

template <typename T>
struct DevVec {
    GpuArena buf;
    std::size_t n = 0U;

    explicit DevVec(std::size_t cnt) : buf(cnt * sizeof(T)), n(cnt) {
        buf.zero_async(nullptr);
        // Ensure default-stream zeroing completes before any non-blocking stream uses the buffer.
        cuda_check(cudaStreamSynchronize(nullptr), "DevVec zero sync");
    }

    explicit DevVec(const std::vector<T>& host) : buf(host.size() * sizeof(T)), n(host.size()) {
        h2d(buf.at<T>(0U), host);
        cuda_check(cudaStreamSynchronize(nullptr), "DevVec h2d sync");
    }

    operator T*() const noexcept {
        return buf.at<T>(0U);
    }
};

using Df = DevVec<float>;

Vf make_rand(Rng& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    Vf out(n);
    for (float& x : out) {
        x = dist(rng);
    }
    return out;
}

struct HostBatch {
    int batch = 0;
    int total_cands = 0;
    int cand_cap = 0;
    Vf tokens;
    std::vector<i8> desc_i8;
    std::vector<u32> offsets;
    std::vector<u8> lc;
    Vf priv_feats;
};

HostBatch make_actor_batch(int batch, int tw, int pad, Rng& rng, int lc_shift = 0) {
    HostBatch hb{};
    hb.batch = batch;
    hb.offsets.resize(sz(batch));
    hb.lc.resize(sz(batch));
    int tot = 0;
    for (int b = 0; b < batch; ++b) {
        hb.offsets[sz(b)] = static_cast<u32>(tot);
        hb.lc[sz(b)] = static_cast<u8>(3 + ((b + lc_shift) % 5));
        tot += static_cast<int>(hb.lc[sz(b)]);
    }
    hb.total_cands = tot;
    hb.cand_cap = tot + pad;
    hb.tokens = make_rand(rng, sz(batch * kTokenCount * tw), -0.35F, 0.35F);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < kTileFaces; ++t) {
            const std::size_t base = sz((b * kTokenCount + t) * tw);
            const int own = (b + t + lc_shift) % 5;
            hb.tokens[base] = static_cast<float>(own);
            hb.tokens[base + 1U] = (own > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
        }
    }
    hb.desc_i8.assign(sz(hb.cand_cap * kActionWidth), static_cast<i8>(-1));
    for (int r = 0; r < tot; ++r) {
        i8* d = hb.desc_i8.data() + sz(r * kActionWidth);
        const int idx = r + lc_shift * 3;
        d[0] = static_cast<i8>(idx % kNumActionsV71);
        d[1] = static_cast<i8>(idx % kActionKindCount);
        d[2] = static_cast<i8>((idx % 5 == 4) ? -1 : (idx % 4));
        d[3] = static_cast<i8>((idx % 7 == 0) ? -1 : ((idx * 7) % kTileFaces));
        d[4] = d[11] = static_cast<i8>(idx & 1);
        d[5] = static_cast<i8>((idx >> 1) & 1);
        d[6] = static_cast<i8>((idx % 3 == 0) ? 1 : 0);
        d[7] = static_cast<i8>((idx * 5 + 1) % kTileFaces);
        d[8] = static_cast<i8>((idx * 3 + 2) % kTileFaces);
        d[15] = static_cast<i8>((idx >> 2) & 1);
    }
    return hb;
}

HostBatch make_priv_batch(int batch, int tw, int priv_dim, Rng& rng) {
    HostBatch hb{};
    hb.batch = batch;
    hb.total_cands = 0;
    hb.cand_cap = 0;
    hb.tokens = make_rand(rng, sz(batch * kTokenCount * tw), -0.35F, 0.35F);
    hb.priv_feats = make_rand(rng, sz(batch * priv_dim), -0.5F, 0.5F);
    return hb;
}

struct GpuActorBatch {
    Df tok;
    DevVec<i8> desc;
    DevVec<u32> off;
    DevVec<u8> lc;
    V71ForwardInputs in{};

    explicit GpuActorBatch(const HostBatch& hb)
        : tok(hb.tokens), desc(hb.desc_i8), off(hb.offsets), lc(hb.lc) {
        in = {tok, desc, off, lc, nullptr, hb.batch, hb.total_cands, hb.cand_cap};
    }
};

struct GpuPrivBatch {
    Df tok;
    Df priv;
    V71ForwardInputs in{};

    explicit GpuPrivBatch(const HostBatch& hb) : tok(hb.tokens), priv(hb.priv_feats) {
        in = {tok, nullptr, nullptr, nullptr, priv, hb.batch, 0, 0};
    }
};

void init_params_with_active_paths(V71PolicyParams& params, u64 seed) {
    Rng rng(seed ^ 0x9E3779B97F4A7C15ULL);
    params.init_seeded(seed, nullptr);

    const auto& ids = params.ids();
    const auto& specs = params.specs();
    const auto randomize_id = [&](int id, float lo, float hi) {
        if (id >= 0) {
            h2d(params.f32_ptr(id), make_rand(rng, specs[sz(id)].numel, lo, hi));
        }
    };

    randomize_id(ids.attnres_q, -0.20F, 0.20F);
    for (const auto& blk : ids.blocks) {
        randomize_id(blk.ff0_b, -0.05F, 0.05F);
    }
    if (params.config().is_priv_critic) {
        randomize_id(ids.priv_proj_w, -0.04F, 0.04F);
        randomize_id(ids.priv_delta_w, -0.04F, 0.04F);
    }
    if (params.precision() == PrecisionMode::Bf16Sr) {
        params.sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
    }
    sync_gpu();
}

float max_abs_diff(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    const std::size_t n = std::min(a.size(), b.size());
    float mx = 0.0F;
    for (std::size_t i = 0U; i < n; ++i) {
        EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i])) << "index=" << i;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_abs_value(const Vf& v) {
    float mx = 0.0F;
    for (const float x : v) {
        EXPECT_TRUE(std::isfinite(x));
        mx = std::max(mx, std::fabs(x));
    }
    return mx;
}

std::pair<double, double> policy_kl_and_tv(
    const Vf& la,
    const Vf& lb,
    const std::vector<u32>& offsets,
    const std::vector<u8>& lc
) {
    double kl_sum = 0.0;
    double max_tv = 0.0;
    for (std::size_t b = 0U; b < lc.size(); ++b) {
        const std::size_t off = offsets[b];
        const std::size_t cnt = lc[b];
        double mxa = -1.0e300;
        double mxb = -1.0e300;
        for (std::size_t k = 0U; k < cnt; ++k) {
            mxa = std::max(mxa, static_cast<double>(la[off + k]));
            mxb = std::max(mxb, static_cast<double>(lb[off + k]));
        }
        double sea = 0.0;
        double seb = 0.0;
        for (std::size_t k = 0U; k < cnt; ++k) {
            sea += std::exp(static_cast<double>(la[off + k]) - mxa);
            seb += std::exp(static_cast<double>(lb[off + k]) - mxb);
        }
        const double lsea = mxa + std::log(sea);
        const double lseb = mxb + std::log(seb);
        double tv = 0.0;
        for (std::size_t k = 0U; k < cnt; ++k) {
            const double lpa = static_cast<double>(la[off + k]) - lsea;
            const double lpb = static_cast<double>(lb[off + k]) - lseb;
            const double pa = std::exp(lpa);
            tv += 0.5 * std::fabs(pa - std::exp(lpb));
            kl_sum += pa * (lpa - lpb);
        }
        max_tv = std::max(max_tv, tv);
    }
    return {kl_sum / static_cast<double>(lc.size()), max_tv};
}

// Exact OCP FP8 E4M3FN host decoder (1 sign, 4 exp bias 7, 3 mantissa; no Inf; 0x7F/0xFF = NaN).
[[nodiscard]] float fp8_e4m3_to_f32(u8 raw) noexcept {
    const bool neg = ((raw & 0x80U) != 0U);
    const unsigned int exp = (static_cast<unsigned int>(raw) >> 3U) & 0x0FU;
    const unsigned int man = static_cast<unsigned int>(raw) & 0x07U;
    if (exp == 0x0FU && man == 0x07U) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    double val = 0.0;
    if (exp == 0U) {
        val = std::ldexp(static_cast<double>(man), -9);
    } else {
        val = std::ldexp(8.0 + static_cast<double>(man), static_cast<int>(exp) - 10);
    }
    return static_cast<float>(neg ? -val : val);
}

[[nodiscard]] double gelu_erff_f64(double x) noexcept {
    return x * (0.5 * (1.0 + std::erf(x * kInvSqrt2F64)));
}

void verify_mxfp8_quant_output(
    int rows,
    int cols,
    const Vd& ref_f64,
    const Vu8& out_e4m3,
    const Vu8& out_ue8m0,
    const std::vector<bool>& zero_block_mask,
    const char* label
) {
    ASSERT_EQ(cols % kV71Mxfp8BlockSize, 0) << label;
    const int num_blks = cols / kV71Mxfp8BlockSize;
    const std::size_t total = sz(rows) * sz(cols);
    const std::size_t total_blks = sz(rows) * sz(num_blks);
    ASSERT_EQ(ref_f64.size(), total) << label;
    ASSERT_EQ(out_e4m3.size(), total) << label;
    ASSERT_EQ(out_ue8m0.size(), total_blks) << label;
    ASSERT_EQ(zero_block_mask.size(), total_blks) << label;

    u8 min_sf = 255U;
    u8 max_sf = 0U;
    int zero_blocks_checked = 0;
    Vd deq(total, 0.0);

    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < num_blks; ++blk) {
            const std::size_t blk_idx = sz(r) * sz(num_blks) + sz(blk);
            const u8 sf = out_ue8m0[blk_idx];
            EXPECT_GE(sf, kV71Mxfp8Ue8m0Min) << label << " row=" << r << " blk=" << blk;
            EXPECT_LE(sf, kV71Mxfp8Ue8m0Max) << label << " row=" << r << " blk=" << blk;
            min_sf = std::min(min_sf, sf);
            max_sf = std::max(max_sf, sf);

            const double scale = std::ldexp(1.0, static_cast<int>(sf) - 127);
            const std::size_t elem_base = sz(r) * sz(cols) + sz(blk * kV71Mxfp8BlockSize);
            if (zero_block_mask[blk_idx]) {
                ++zero_blocks_checked;
                EXPECT_EQ(sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " row=" << r << " blk=" << blk;
                for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                    EXPECT_EQ(out_e4m3[elem_base + sz(k)], static_cast<u8>(0x00U))
                        << label << " row=" << r << " blk=" << blk << " k=" << k;
                }
            }
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                const u8 raw = out_e4m3[elem_base + sz(k)];
                EXPECT_NE(static_cast<u8>(raw & 0x7FU), static_cast<u8>(0x7FU))
                    << label << " NaN e4m3 at row=" << r << " blk=" << blk << " k=" << k;
                deq[elem_base + sz(k)] = static_cast<double>(fp8_e4m3_to_f32(raw)) * scale;
            }
        }
    }

    EXPECT_GT(zero_blocks_checked, 0) << label;
    EXPECT_GT(max_sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " outlier should force ue8m0 > 127";
    EXPECT_LT(min_sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " tiny block should force ue8m0 < 127";

    double all_err_sq = 0.0;
    double all_ref_sq = 0.0;
    double all_deq_sq = 0.0;
    double all_dot = 0.0;

    for (int r = 0; r < rows; ++r) {
        double err_sq = 0.0;
        double ref_sq = 0.0;
        double deq_sq = 0.0;
        double dot = 0.0;
        const std::size_t row_base = sz(r) * sz(cols);
        for (int c = 0; c < cols; ++c) {
            const double rv = ref_f64[row_base + sz(c)];
            const double dv = deq[row_base + sz(c)];
            EXPECT_TRUE(std::isfinite(dv)) << label << " row=" << r << " col=" << c;
            const double diff = dv - rv;
            err_sq += diff * diff;
            ref_sq += rv * rv;
            deq_sq += dv * dv;
            dot += dv * rv;
        }
        all_err_sq += err_sq;
        all_ref_sq += ref_sq;
        all_deq_sq += deq_sq;
        all_dot += dot;

        if (ref_sq == 0.0) {
            EXPECT_DOUBLE_EQ(deq_sq, 0.0) << label << " all-zero row=" << r;
        } else {
            const double rel_l2 = std::sqrt(err_sq) / (std::sqrt(ref_sq) + 1.0e-30);
            const double cos_sim = dot / (std::sqrt(deq_sq) * std::sqrt(ref_sq) + 1.0e-30);
            EXPECT_LT(rel_l2, 0.05) << label << " row=" << r;
            EXPECT_GT(cos_sim, 0.998) << label << " row=" << r;
        }
    }

    const double total_rel_l2 = std::sqrt(all_err_sq) / (std::sqrt(all_ref_sq) + 1.0e-30);
    const double total_cos = all_dot / (std::sqrt(all_deq_sq) * std::sqrt(all_ref_sq) + 1.0e-30);
    EXPECT_LT(total_rel_l2, 0.05) << label << " overall";
    EXPECT_GT(total_cos, 0.998) << label << " overall";
}

}  // namespace

TEST(V71Phase6Rtx5070, VramBudgetUnder7p5GiBAndTwelveTiers) {
    ASSERT_EQ(kV71RolloutGraphTierCount, 12U);
    constexpr std::array<int, 12U> kExpectedBuckets =
        {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024};
    EXPECT_EQ(kV71RolloutGraphTiers, kExpectedBuckets);

    EXPECT_EQ(rollout_graph_tier_for_batch(-5), -1);
    EXPECT_EQ(rollout_graph_tier_for_batch(0), -1);
    EXPECT_EQ(rollout_graph_tier_for_batch(1), 0);
    EXPECT_EQ(rollout_graph_tier_for_batch(2), 1);
    EXPECT_EQ(rollout_graph_tier_for_batch(3), 2);
    EXPECT_EQ(rollout_graph_tier_for_batch(4), 2);
    EXPECT_EQ(rollout_graph_tier_for_batch(5), 3);
    EXPECT_EQ(rollout_graph_tier_for_batch(8), 3);
    EXPECT_EQ(rollout_graph_tier_for_batch(9), 4);
    EXPECT_EQ(rollout_graph_tier_for_batch(16), 4);
    EXPECT_EQ(rollout_graph_tier_for_batch(17), 5);
    EXPECT_EQ(rollout_graph_tier_for_batch(32), 5);
    EXPECT_EQ(rollout_graph_tier_for_batch(33), 6);
    EXPECT_EQ(rollout_graph_tier_for_batch(64), 6);
    EXPECT_EQ(rollout_graph_tier_for_batch(65), 7);
    EXPECT_EQ(rollout_graph_tier_for_batch(128), 7);
    EXPECT_EQ(rollout_graph_tier_for_batch(129), 8);
    EXPECT_EQ(rollout_graph_tier_for_batch(256), 8);
    EXPECT_EQ(rollout_graph_tier_for_batch(257), 9);
    EXPECT_EQ(rollout_graph_tier_for_batch(512), 9);
    EXPECT_EQ(rollout_graph_tier_for_batch(513), 10);
    EXPECT_EQ(rollout_graph_tier_for_batch(768), 10);
    EXPECT_EQ(rollout_graph_tier_for_batch(769), 11);
    EXPECT_EQ(rollout_graph_tier_for_batch(1024), 11);
    EXPECT_EQ(rollout_graph_tier_for_batch(1025), -1);

    for (int t = 0; t < static_cast<int>(kV71RolloutGraphTierCount); ++t) {
        const int b = rollout_graph_bucket_batch(t);
        EXPECT_EQ(b, kExpectedBuckets[sz(t)]);
        EXPECT_EQ(
            rollout_graph_bucket_cands(t),
            std::max(b * kV71GraphCandsPerDecision, kMaxLegalCandsV71)
        );
    }
    EXPECT_EQ(rollout_graph_bucket_batch(-1), 0);
    EXPECT_EQ(rollout_graph_bucket_batch(12), 0);
    EXPECT_EQ(rollout_graph_bucket_cands(-1), 0);
    EXPECT_EQ(rollout_graph_bucket_cands(12), 0);

    for (int batch = 1; batch <= 1024; ++batch) {
        const int tier = rollout_graph_tier_for_batch(batch);
        ASSERT_GE(tier, 0) << "batch=" << batch;
        ASSERT_LT(tier, static_cast<int>(kV71RolloutGraphTierCount)) << "batch=" << batch;
        EXPECT_LE(batch, rollout_graph_bucket_batch(tier)) << "batch=" << batch;
        if (tier > 0) {
            EXPECT_GT(batch, rollout_graph_bucket_batch(tier - 1)) << "batch=" << batch;
        }
    }

    const V71ModelConfig full_cfg = V71ModelConfig::v71_default_24m();
    EXPECT_EQ(full_cfg.width, 512);
    EXPECT_EQ(full_cfg.depth, 8);
    EXPECT_EQ(full_cfg.heads, 8);
    EXPECT_EQ(full_cfg.ff, 1408);

    const auto check_budget = [&](int roll_b, int train_mb, PrecisionMode prec, bool expect_fit) {
        const V71VramBudgetBreakdown est =
            estimate_v71_rtx5070_rl_vram(full_cfg, roll_b, train_mb, 4, prec);
        EXPECT_GT(est.param_sets_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.shared_fwd_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.rollout_staging_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.train_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.optim_state_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.cublas_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_EQ(
            est.total_bytes(),
            est.param_sets_bytes + est.shared_fwd_ws_bytes + est.rollout_staging_bytes +
                est.train_ws_bytes + est.optim_state_bytes + est.cublas_ws_bytes
        ) << precision_mode_name(prec);
        if (expect_fit) {
            EXPECT_LE(est.total_bytes(), kV71Rtx5070VramBudgetBytes) << precision_mode_name(prec);
            EXPECT_TRUE(est.within_rtx5070_budget()) << precision_mode_name(prec);
        } else {
            EXPECT_GT(est.total_bytes(), kV71Rtx5070VramBudgetBytes) << precision_mode_name(prec);
            EXPECT_FALSE(est.within_rtx5070_budget()) << precision_mode_name(prec);
        }
    };

    // Canonical RTX 5070 Stage-2 RL fits strictly <= 7.5 GiB (roll=1024, mb=64, ga=32;
    // or roll=512, mb=128, ga=16), while un-aliased (roll=1024, mb=256) honestly exceeds 7.5 GiB.
    check_budget(1024, 64, PrecisionMode::Bf16Sr, true);
    check_budget(1024, 64, PrecisionMode::Tf32, true);
    check_budget(512, 128, PrecisionMode::Bf16Sr, true);
    check_budget(512, 128, PrecisionMode::Tf32, true);
    check_budget(1024, 256, PrecisionMode::Bf16Sr, false);
}

TEST(V71Phase6Rtx5070, SharedForwardWorkspaceAliasingActorAndPrivCritic) {
    const V71ModelConfig actor_cfg = V71ModelConfig::v71_tiny_test(false);
    const V71ModelConfig priv_cfg = V71ModelConfig::v71_tiny_test(true);
    ASSERT_EQ(actor_cfg.width, priv_cfg.width);
    ASSERT_EQ(actor_cfg.depth, priv_cfg.depth);
    ASSERT_EQ(actor_cfg.heads, priv_cfg.heads);
    ASSERT_EQ(actor_cfg.ff, priv_cfg.ff);

    V71SharedForwardWorkspace shared_ws(
        actor_cfg,
        /*max_batch=*/8,
        /*max_cands=*/160,
        PrecisionMode::Fp32,
        /*support_priv_critic=*/true
    );
    EXPECT_EQ(shared_ws.max_batch(), 8);
    EXPECT_EQ(shared_ws.max_cands(), 160);
    EXPECT_EQ(shared_ws.precision(), PrecisionMode::Fp32);
    EXPECT_GT(shared_ws.workspace_bytes(), 0U);
    EXPECT_GT(shared_ws.staging_bytes(), 0U);
    EXPECT_EQ(shared_ws.total_bytes(), shared_ws.workspace_bytes() + shared_ws.staging_bytes());

    V71PolicyParams actor_params(actor_cfg, PrecisionMode::Fp32);
    V71PolicyParams priv_params(priv_cfg, PrecisionMode::Fp32);
    init_params_with_active_paths(actor_params, 6101ULL);
    init_params_with_active_paths(priv_params, 6102ULL);

    V71ForwardWorkspace actor_ref_ws(actor_cfg, 8, 160, PrecisionMode::Fp32);
    V71ForwardWorkspace priv_ref_ws(priv_cfg, 8, 0, PrecisionMode::Fp32);

    Rng rng(6103ULL);
    const HostBatch actor_hb = make_actor_batch(6, actor_cfg.token_width, 4, rng);
    const HostBatch priv_hb = make_priv_batch(7, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng);
    const GpuActorBatch actor_gb(actor_hb);
    const GpuPrivBatch priv_gb(priv_hb);

    V71PolicyRunner runner;

    Df ref_actor_log(sz(actor_hb.cand_cap));
    Df ref_actor_v4(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df ref_actor_vhl(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    runner.forward(
        actor_params,
        actor_ref_ws,
        actor_gb.in,
        {ref_actor_log, ref_actor_v4, ref_actor_vhl, nullptr},
        nullptr
    );

    Df ref_priv_v4(sz(priv_hb.batch * priv_cfg.critic_classes));
    Df ref_priv_vhl(sz(priv_hb.batch * priv_cfg.hl_gauss_bins));
    runner.forward(
        priv_params,
        priv_ref_ws,
        priv_gb.in,
        {nullptr, ref_priv_v4, ref_priv_vhl, nullptr},
        nullptr
    );
    sync_gpu();

    const Vf ref_actor_log_h = d2h<float>(ref_actor_log, ref_actor_log.n);
    const Vf ref_actor_v4_h = d2h<float>(ref_actor_v4, ref_actor_v4.n);
    const Vf ref_actor_vhl_h = d2h<float>(ref_actor_vhl, ref_actor_vhl.n);
    const Vf ref_priv_v4_h = d2h<float>(ref_priv_v4, ref_priv_v4.n);
    const Vf ref_priv_vhl_h = d2h<float>(ref_priv_vhl, ref_priv_vhl.n);
    EXPECT_GT(max_abs_value(ref_actor_log_h), 1.0e-5F);
    EXPECT_GT(max_abs_value(ref_actor_v4_h), 1.0e-5F);
    EXPECT_GT(max_abs_value(ref_priv_v4_h), 1.0e-5F);

    // 1. Actor on shared workspace.
    Df sh_actor_log1(sz(actor_hb.cand_cap));
    Df sh_actor_v4_1(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df sh_actor_vhl1(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    shared_ws.bind_for(actor_params);
    runner.forward(
        actor_params,
        shared_ws.workspace(),
        actor_gb.in,
        {sh_actor_log1, sh_actor_v4_1, sh_actor_vhl1, nullptr},
        nullptr
    );

    // 2. Priv critic aliasing the exact same shared workspace.
    Df sh_priv_v4(sz(priv_hb.batch * priv_cfg.critic_classes));
    Df sh_priv_vhl(sz(priv_hb.batch * priv_cfg.hl_gauss_bins));
    shared_ws.bind_for(priv_params);
    runner.forward(
        priv_params,
        shared_ws.workspace(),
        priv_gb.in,
        {nullptr, sh_priv_v4, sh_priv_vhl, nullptr},
        nullptr
    );

    // 3. Actor again after priv critic clobbered the aliased workspace.
    Df sh_actor_log2(sz(actor_hb.cand_cap));
    Df sh_actor_v4_2(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df sh_actor_vhl2(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    shared_ws.bind_for(actor_params);
    runner.forward(
        actor_params,
        shared_ws.workspace(),
        actor_gb.in,
        {sh_actor_log2, sh_actor_v4_2, sh_actor_vhl2, nullptr},
        nullptr
    );
    sync_gpu();

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_log1, sh_actor_log1.n), ref_actor_log_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_v4_1, sh_actor_v4_1.n), ref_actor_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_vhl1, sh_actor_vhl1.n), ref_actor_vhl_h), 0.0F);

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_priv_v4, sh_priv_v4.n), ref_priv_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_priv_vhl, sh_priv_vhl.n), ref_priv_vhl_h), 0.0F);

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_log2, sh_actor_log2.n), ref_actor_log_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_v4_2, sh_actor_v4_2.n), ref_actor_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_vhl2, sh_actor_vhl2.n), ref_actor_vhl_h), 0.0F);
}

TEST(V71Phase6Rtx5070, TwelveTierRolloutGraphMatchesEagerExactAndFallbacks) {
    CudaStreamGuard stream;
    const V71ModelConfig actor_cfg = V71ModelConfig::v71_tiny_test(false);
    const V71ModelConfig priv_cfg = V71ModelConfig::v71_tiny_test(true);

    for (const PrecisionMode prec : {PrecisionMode::Fp32, PrecisionMode::Bf16Sr}) {
        const std::string tag = precision_mode_name(prec);
        const u64 seed_base = (prec == PrecisionMode::Fp32) ? 6200ULL : 6300ULL;

        V71PolicyParams actor_params(actor_cfg, prec);
        V71PolicyParams priv_params(priv_cfg, prec);
        init_params_with_active_paths(actor_params, seed_base + 1ULL);
        init_params_with_active_paths(priv_params, seed_base + 2ULL);

        V71SharedForwardWorkspace shared_ws(
            actor_cfg,
            /*max_batch=*/8,
            /*max_cands=*/160,
            prec,
            /*support_priv_critic=*/true
        );
        V71ForwardWorkspace actor_ref_ws(actor_cfg, 8, 160, prec);
        V71ForwardWorkspace priv_ref_ws(priv_cfg, 8, 0, prec);
        V71PolicyRunner runner;
        V71RolloutGraphRunner graph_runner(/*enable_graphs=*/true);

        Rng rng_a(seed_base + 10ULL);
        Rng rng_b(seed_base + 20ULL);
        Rng rng_c(seed_base + 30ULL);
        const HostBatch actor_hb3a = make_actor_batch(3, actor_cfg.token_width, 4, rng_a, 0);
        const HostBatch actor_hb3b = make_actor_batch(3, actor_cfg.token_width, 4, rng_b, 2);
        const HostBatch actor_hb5 = make_actor_batch(5, actor_cfg.token_width, 4, rng_c, 1);
        const GpuActorBatch actor_gb3a(actor_hb3a);
        const GpuActorBatch actor_gb3b(actor_hb3b);
        const GpuActorBatch actor_gb5(actor_hb5);

        const HostBatch priv_hb3a =
            make_priv_batch(3, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_a);
        const HostBatch priv_hb3b =
            make_priv_batch(3, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_b);
        const HostBatch priv_hb5 =
            make_priv_batch(5, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_c);
        const GpuPrivBatch priv_gb3a(priv_hb3a);
        const GpuPrivBatch priv_gb3b(priv_hb3b);
        const GpuPrivBatch priv_gb5(priv_hb5);

        auto run_and_check_actor = [&](const HostBatch& hb,
                                       const GpuActorBatch& gb,
                                       cudaStream_t exec_stream,
                                       const char* step_name) -> Vf {
            Df ref_log(sz(hb.cand_cap));
            Df ref_v4(sz(hb.batch * actor_cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * actor_cfg.hl_gauss_bins));
            runner.forward(
                actor_params,
                actor_ref_ws,
                gb.in,
                {ref_log, ref_v4, ref_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            Df gr_log(sz(hb.cand_cap));
            Df gr_v4(sz(hb.batch * actor_cfg.critic_classes));
            Df gr_vhl(sz(hb.batch * actor_cfg.hl_gauss_bins));
            graph_runner.forward(
                runner,
                actor_params,
                shared_ws,
                gb.in,
                {gr_log, gr_v4, gr_vhl, nullptr},
                exec_stream
            );
            if (exec_stream != nullptr) {
                cuda_check(cudaStreamSynchronize(exec_stream), "actor graph stream sync");
            } else {
                sync_gpu();
            }

            const Vf ref_log_h = d2h<float>(ref_log, ref_log.n);
            const Vf gr_log_h = d2h<float>(gr_log, gr_log.n);
            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf gr_v4_h = d2h<float>(gr_v4, gr_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf gr_vhl_h = d2h<float>(gr_vhl, gr_vhl.n);

            const auto [kl, max_prob_tv] = policy_kl_and_tv(ref_log_h, gr_log_h, hb.offsets, hb.lc);
            // Padded Bf16Sr buckets (e.g. M=117 -> M=156) can select a different cuBLASLt BF16
            // tile (~1 ULP BF16 rounding, KL ~1e-8), while Fp32 remains strictly < 1e-5 TV.
            const double tv_tol = (prec == PrecisionMode::Bf16Sr) ? 5.0e-4 : 1.0e-5;
            EXPECT_LT(max_prob_tv, tv_tol) << tag << " " << step_name << " kl=" << kl;
            EXPECT_LT(kl, 1.0e-6) << tag << " " << step_name << " tv=" << max_prob_tv;
            EXPECT_LT(max_abs_diff(ref_v4_h, gr_v4_h), 1.0e-4F) << tag << " " << step_name;
            EXPECT_LT(max_abs_diff(ref_vhl_h, gr_vhl_h), 1.0e-4F) << tag << " " << step_name;
            return gr_v4_h;
        };

        auto run_and_check_priv = [&](const HostBatch& hb,
                                      const GpuPrivBatch& gb,
                                      cudaStream_t exec_stream,
                                      const char* step_name) -> Vf {
            Df ref_v4(sz(hb.batch * priv_cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * priv_cfg.hl_gauss_bins));
            runner.forward(
                priv_params,
                priv_ref_ws,
                gb.in,
                {nullptr, ref_v4, ref_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            Df gr_v4(sz(hb.batch * priv_cfg.critic_classes));
            Df gr_vhl(sz(hb.batch * priv_cfg.hl_gauss_bins));
            graph_runner.forward(
                runner,
                priv_params,
                shared_ws,
                gb.in,
                {nullptr, gr_v4, gr_vhl, nullptr},
                exec_stream
            );
            if (exec_stream != nullptr) {
                cuda_check(cudaStreamSynchronize(exec_stream), "priv graph stream sync");
            } else {
                sync_gpu();
            }

            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf gr_v4_h = d2h<float>(gr_v4, gr_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf gr_vhl_h = d2h<float>(gr_vhl, gr_vhl.n);

            EXPECT_LT(max_abs_diff(ref_v4_h, gr_v4_h), 1.0e-4F) << tag << " " << step_name;
            EXPECT_LT(max_abs_diff(ref_vhl_h, gr_vhl_h), 1.0e-4F) << tag << " " << step_name;
            return gr_v4_h;
        };

        // Actor batch 3a -> tier 2 (bucket 4): first capture + first replay.
        const Vf actor_v4_3a =
            run_and_check_actor(actor_hb3a, actor_gb3a, stream.get(), "actor_3a");
        EXPECT_EQ(graph_runner.stats().graph_captures, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 0ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;

        // Actor batch 3b (DIFFERENT buffers & data) -> hits tier 2 cache cleanly.
        const Vf actor_v4_3b =
            run_and_check_actor(actor_hb3b, actor_gb3b, stream.get(), "actor_3b");
        EXPECT_EQ(graph_runner.stats().graph_captures, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 2ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 0ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;
        EXPECT_GT(max_abs_diff(actor_v4_3a, actor_v4_3b), 1.0e-4F) << tag;

        // Actor batch 5 -> tier 3 (bucket 8): increments captures cleanly.
        (void)run_and_check_actor(actor_hb5, actor_gb5, stream.get(), "actor_5");
        EXPECT_EQ(graph_runner.stats().graph_captures, 2ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 3ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 2U) << tag;

        // Priv critic batch 3a -> tier 2 (bucket 4) on the exact same shared_ws & graph_runner.
        const Vf priv_v4_3a = run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a");
        EXPECT_EQ(graph_runner.stats().graph_captures, 3ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 4ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 3U) << tag;

        // Priv critic batch 3b (DIFFERENT buffers & data) -> replays cached tier 2 priv graph.
        const Vf priv_v4_3b = run_and_check_priv(priv_hb3b, priv_gb3b, stream.get(), "priv_3b");
        EXPECT_EQ(graph_runner.stats().graph_captures, 3ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 5ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 3U) << tag;
        EXPECT_GT(max_abs_diff(priv_v4_3a, priv_v4_3b), 1.0e-4F) << tag;

        // Priv critic batch 5 -> tier 3 (bucket 8).
        (void)run_and_check_priv(priv_hb5, priv_gb5, stream.get(), "priv_5");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 4U) << tag;

        // Null-stream fallback: must increment eager_fallbacks and match eager outputs.
        (void)run_and_check_actor(actor_hb3a, actor_gb3a, nullptr, "actor_null_stream_fallback");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 1ULL) << tag;

        (void)run_and_check_priv(priv_hb3a, priv_gb3a, nullptr, "priv_null_stream_fallback");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 2ULL) << tag;

        // invalidate_all() clears cache and allows clean re-capture.
        graph_runner.invalidate_all();
        EXPECT_EQ(graph_runner.cached_graph_count(), 0U) << tag;

        (void)run_and_check_actor(actor_hb3a, actor_gb3a, stream.get(), "actor_3a_recapture");
        EXPECT_EQ(graph_runner.stats().graph_captures, 5ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 7ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;

        (void)run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a_recapture");
        EXPECT_EQ(graph_runner.stats().graph_captures, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 8ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 2U) << tag;

        // invalidate_params(actor_params) evicts ONLY actor graphs, leaving priv cached.
        graph_runner.invalidate_params(actor_params);
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;
        (void)
            run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a_kept_after_actor_inv");
        EXPECT_EQ(graph_runner.stats().graph_captures, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 9ULL) << tag;

        // Non-aliased cand_cap > shared_ws.max_cands() with total_cands <= bucket still replays graph.
        {
            const int big_cap = shared_ws.max_cands() + 64;
            Df big_log(sz(big_cap));
            Df big_v4(sz(actor_hb3a.batch * actor_cfg.critic_classes));
            Df big_vhl(sz(actor_hb3a.batch * actor_cfg.hl_gauss_bins));
            V71ForwardInputs big_in = actor_gb3a.in;
            big_in.cand_cap = big_cap;
            graph_runner.forward(
                runner,
                actor_params,
                shared_ws,
                big_in,
                {big_log, big_v4, big_vhl, nullptr},
                stream.get()
            );
            stream.sync();
            EXPECT_EQ(graph_runner.stats().graph_captures, 7ULL) << tag;
            EXPECT_EQ(graph_runner.stats().graph_replays, 10ULL) << tag;
            EXPECT_EQ(graph_runner.stats().eager_fallbacks, 2ULL) << tag;
            const Vf big_v4_h = d2h<float>(big_v4, big_v4.n);
            EXPECT_LT(max_abs_diff(actor_v4_3a, big_v4_h), 1.0e-4F) << tag;
        }

        stream.sync();
    }
}

TEST(V71Phase6Rtx5070, Mxfp8QuantUe8m0StrictCeilRangeAndZeroBlocks) {
    Rng rng(6401ULL);

    // 1. launch_v71_quant_f32_to_ue8m0_1x32
    {
        constexpr int kRows = 4;
        constexpr int kCols = 256;
        constexpr int kBlks = kCols / kV71Mxfp8BlockSize;
        Vf src = make_rand(rng, sz(kRows * kCols), -2.0F, 2.0F);
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kCols + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                src[base + sz(k)] = vals[sz(k)];
            }
        };
        auto zero_block = [&](int r, int blk) {
            const std::size_t base = sz(r * kCols + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                src[base + sz(k)] = 0.0F;
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: normal + large outlier (~500) + tiny (1e-6) + all-zero blocks.
        fill_block(0, 1, -480.0F, 480.0F);
        src[sz(0 * kCols + 1 * kV71Mxfp8BlockSize + 0)] = 500.0F;
        src[sz(0 * kCols + 1 * kV71Mxfp8BlockSize + 1)] = -495.0F;
        fill_block(0, 2, -1.0e-6F, 1.0e-6F);
        zero_block(0, 3);
        zero_block(0, 6);

        // Row 1: entire non-zero signal at tiny 1e-6 scale + one all-zero block.
        for (int blk = 0; blk < kBlks; ++blk) {
            fill_block(1, blk, -2.0e-6F, 2.0e-6F);
        }
        zero_block(1, 4);

        // Row 2: completely all-zero row.
        for (int blk = 0; blk < kBlks; ++blk) {
            zero_block(2, blk);
        }

        // Row 3: large outlier + tiny + all-zero block.
        fill_block(3, 0, -250.0F, 250.0F);
        src[sz(3 * kCols + 5)] = 520.0F;
        fill_block(3, 5, -1.0e-6F, 1.0e-6F);
        zero_block(3, 7);

        Vd ref_f64(src.size());
        for (std::size_t i = 0U; i < src.size(); ++i) {
            ref_f64[i] = static_cast<double>(src[i]);
        }

        const Df d_src(src);
        // Pre-fill outputs with non-zero sentinel so zero blocks must be actively written.
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kCols), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));
        launch_v71_quant_f32_to_ue8m0_1x32({kRows, kCols}, {d_src, d_e4m3, d_ue8m0}, nullptr);
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kCols,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "quant_f32_to_ue8m0_1x32"
        );
    }

    // 2. launch_v71_rmsnorm_quant_ue8m0_1x32 (with emit_bf16 = true)
    {
        constexpr int kRows = 4;
        constexpr int kWidth = 512;
        constexpr int kBlks = kWidth / kV71Mxfp8BlockSize;
        constexpr float kEps = 1.0e-5F;

        Vf x = make_rand(rng, sz(kRows * kWidth), -2.0F, 2.0F);
        Vf gamma = make_rand(rng, sz(kWidth), 0.5F, 1.5F);
        // Amplify block 1 gamma so a 500.0F input outlier yields RMSNorm output > 448.0F (ue8m0 > 127).
        for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
            gamma[sz(1 * kV71Mxfp8BlockSize + k)] = 32.0F;
        }
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x[base + sz(k)] = vals[sz(k)];
            }
        };
        auto zero_block = [&](int r, int blk) {
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x[base + sz(k)] = 0.0F;
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: large outlier block (~500) + tiny block (1e-6) + all-zero blocks.
        fill_block(0, 1, -20.0F, 20.0F);
        x[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 0)] = 500.0F;
        x[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 1)] = -480.0F;
        fill_block(0, 2, -1.0e-6F, 1.0e-6F);
        zero_block(0, 3);
        zero_block(0, 11);

        // Row 1: normal + tiny (1e-6) + all-zero block.
        fill_block(1, 2, -1.0e-6F, 1.0e-6F);
        zero_block(1, 7);

        // Row 2: completely all-zero row.
        for (int blk = 0; blk < kBlks; ++blk) {
            zero_block(2, blk);
        }

        // Row 3: all tiny (1e-6) + one all-zero block.
        for (int blk = 0; blk < kBlks; ++blk) {
            fill_block(3, blk, -1.0e-6F, 1.0e-6F);
        }
        zero_block(3, 5);

        Vd ref_f64(x.size(), 0.0);
        for (int r = 0; r < kRows; ++r) {
            const std::size_t rbase = sz(r * kWidth);
            double sq_sum = 0.0;
            for (int c = 0; c < kWidth; ++c) {
                const double xv = static_cast<double>(x[rbase + sz(c)]);
                sq_sum += xv * xv;
            }
            const double rstd =
                1.0 / std::sqrt(sq_sum / static_cast<double>(kWidth) + static_cast<double>(kEps));
            for (int c = 0; c < kWidth; ++c) {
                ref_f64[rbase + sz(c)] = static_cast<double>(x[rbase + sz(c)]) * rstd *
                    static_cast<double>(gamma[sz(c)]);
            }
        }

        const Df d_x(x);
        const Df d_gamma(gamma);
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kWidth), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));
        DevVec<__nv_bfloat16> d_bf16(sz(kRows * kWidth));

        launch_v71_rmsnorm_quant_ue8m0_1x32(
            {kRows, kWidth, kEps, /*emit_bf16=*/true},
            {d_x, d_gamma, d_e4m3, d_ue8m0, d_bf16},
            nullptr
        );
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kWidth,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "rmsnorm_quant_ue8m0_1x32"
        );

        const std::vector<__nv_bfloat16> bf16_h = d2h<__nv_bfloat16>(d_bf16, d_bf16.n);
        for (int r = 0; r < kRows; ++r) {
            double err_sq = 0.0;
            double ref_sq = 0.0;
            double got_sq = 0.0;
            double dot = 0.0;
            const std::size_t rbase = sz(r * kWidth);
            for (int c = 0; c < kWidth; ++c) {
                const double rv = ref_f64[rbase + sz(c)];
                const double bv = static_cast<double>(__bfloat162float(bf16_h[rbase + sz(c)]));
                EXPECT_TRUE(std::isfinite(bv)) << "rmsnorm bf16 row=" << r << " col=" << c;
                const int blk = c / kV71Mxfp8BlockSize;
                if (zero_blks[sz(r * kBlks + blk)]) {
                    EXPECT_DOUBLE_EQ(bv, 0.0) << "rmsnorm bf16 zero block";
                }
                const double diff = bv - rv;
                err_sq += diff * diff;
                ref_sq += rv * rv;
                got_sq += bv * bv;
                dot += bv * rv;
            }
            if (ref_sq > 0.0) {
                EXPECT_LT(std::sqrt(err_sq) / (std::sqrt(ref_sq) + 1.0e-30), 1.0e-2)
                    << "rmsnorm bf16 row=" << r;
                EXPECT_GT(dot / (std::sqrt(got_sq) * std::sqrt(ref_sq) + 1.0e-30), 0.9999)
                    << "rmsnorm bf16 row=" << r;
            }
        }
    }

    // 3. launch_v71_gelu_erff_quant_ue8m0_1x32 (with non-null FP32 bias)
    {
        constexpr int kRows = 4;
        constexpr int kWidth = 1408;
        constexpr int kBlks = kWidth / kV71Mxfp8BlockSize;

        Vf bias = make_rand(rng, sz(kWidth), -0.30F, 0.30F);
        // Round non-zero FP32 biases to BF16-representable values so x_bf16 = -bias cancels to
        // exact +0.0F (avoiding IEEE -0.0F) on zero-output blocks while keeping non-zero bias active.
        for (float& bval : bias) {
            bval = __bfloat162float(__float2bfloat16(bval));
        }
        // Zero bias in block 2 (tiny 1e-6 test) and block 3 (exact 0 + 0 zero block).
        for (int blk : {2, 3}) {
            const std::size_t base = sz(blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                bias[base + sz(k)] = 0.0F;
            }
        }

        const Vf x_init = make_rand(rng, sz(kRows * kWidth), -2.0F, 2.0F);
        std::vector<__nv_bfloat16> x_bf16(x_init.size());
        for (std::size_t i = 0U; i < x_init.size(); ++i) {
            x_bf16[i] = __float2bfloat16(x_init[i]);
        }
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_bf16_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x_bf16[base + sz(k)] = __float2bfloat16(vals[sz(k)]);
            }
        };
        auto cancel_to_zero_block = [&](int r, int blk) {
            const std::size_t col_base = sz(blk * kV71Mxfp8BlockSize);
            const std::size_t row_base = sz(r * kWidth) + col_base;
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                const float bval = bias[col_base + sz(k)];
                x_bf16[row_base + sz(k)] = __float2bfloat16((bval == 0.0F) ? 0.0F : -bval);
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: normal + large positive outliers (~500) + tiny (1e-6) + zero blocks (0+0 and -b+b).
        fill_bf16_block(0, 1, 150.0F, 480.0F);
        x_bf16[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 0)] = __float2bfloat16(500.0F);
        fill_bf16_block(0, 2, -1.0e-6F, 1.0e-6F);
        cancel_to_zero_block(0, 3);
        cancel_to_zero_block(0, 7);

        // Row 1: normal + zero blocks.
        cancel_to_zero_block(1, 3);
        cancel_to_zero_block(1, 15);

        // Row 2: completely all-zero GELU output row.
        for (int blk = 0; blk < kBlks; ++blk) {
            cancel_to_zero_block(2, blk);
        }

        // Row 3: entire non-zero signal is tiny ~1e-6F in block 2; all other blocks zeroed.
        for (int blk = 0; blk < kBlks; ++blk) {
            if (blk == 2) {
                fill_bf16_block(3, blk, -2.0e-6F, 2.0e-6F);
            } else {
                cancel_to_zero_block(3, blk);
            }
        }

        Vd ref_f64(x_bf16.size(), 0.0);
        for (int r = 0; r < kRows; ++r) {
            const std::size_t rbase = sz(r * kWidth);
            for (int c = 0; c < kWidth; ++c) {
                const double xv = static_cast<double>(__bfloat162float(x_bf16[rbase + sz(c)])) +
                    static_cast<double>(bias[sz(c)]);
                ref_f64[rbase + sz(c)] = gelu_erff_f64(xv);
            }
        }

        const DevVec<__nv_bfloat16> d_x(x_bf16);
        const Df d_bias(bias);
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kWidth), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));

        launch_v71_gelu_erff_quant_ue8m0_1x32(
            {kRows, kWidth},
            {d_x, d_bias, d_e4m3, d_ue8m0},
            nullptr
        );
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kWidth,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "gelu_erff_quant_ue8m0_1x32"
        );
    }
}

TEST(V71Phase6Rtx5070, Mxfp8Sm120aEncoderForwardParityAndFallback) {
    V71PolicyRunner runner;

    // 1. Unaligned fallback (v71_tiny_test with W=64, F=192): must match eager bit-for-bit.
    {
        const V71ModelConfig tiny = V71ModelConfig::v71_tiny_test(false);
        ASSERT_NE(tiny.width % 128, 0);

        Rng rng(6501ULL);
        const HostBatch hb = make_actor_batch(4, tiny.token_width, 4, rng);
        const GpuActorBatch gb(hb);

        V71PolicyParams params(tiny, PrecisionMode::Fp32);
        init_params_with_active_paths(params, 6502ULL);

        V71Mxfp8WeightPack pack(tiny);
        pack.sync_from_params(params, nullptr);
        V71Mxfp8EncoderWorkspace mx_ws(tiny, hb.batch);
        V71ForwardWorkspace ref_ws(tiny, hb.batch, hb.cand_cap, PrecisionMode::Fp32);
        V71ForwardWorkspace mx_base_ws(tiny, hb.batch, hb.cand_cap, PrecisionMode::Fp32);

        Df ref_log(sz(hb.cand_cap));
        Df ref_v4(sz(hb.batch * tiny.critic_classes));
        Df ref_vhl(sz(hb.batch * tiny.hl_gauss_bins));
        runner.forward(params, ref_ws, gb.in, {ref_log, ref_v4, ref_vhl, nullptr}, nullptr);

        Df mx_log(sz(hb.cand_cap));
        Df mx_v4(sz(hb.batch * tiny.critic_classes));
        Df mx_vhl(sz(hb.batch * tiny.hl_gauss_bins));
        v71_forward_mxfp8_sm120a(
            runner,
            params,
            pack,
            mx_base_ws,
            mx_ws,
            gb.in,
            {mx_log, mx_v4, mx_vhl, nullptr},
            nullptr
        );
        sync_gpu();

        EXPECT_EQ(max_abs_diff(d2h<float>(ref_log, ref_log.n), d2h<float>(mx_log, mx_log.n)), 0.0F);
        EXPECT_EQ(max_abs_diff(d2h<float>(ref_v4, ref_v4.n), d2h<float>(mx_v4, mx_v4.n)), 0.0F);
        EXPECT_EQ(max_abs_diff(d2h<float>(ref_vhl, ref_vhl.n), d2h<float>(mx_vhl, mx_vhl.n)), 0.0F);
    }

    // 2. Aligned sm_120a forward parity on both compact (W=128, D=2, H=2, F=256) and full 24M.
    const auto check_aligned =
        [&](const V71ModelConfig& cfg, int batch, u64 seed, double max_kl, const char* label) {
            ASSERT_EQ(cfg.width % 128, 0) << label;
            ASSERT_EQ(cfg.ff % 128, 0) << label;

            Rng rng(seed);
            const HostBatch hb = make_actor_batch(batch, cfg.token_width, 4, rng);
            const GpuActorBatch gb(hb);

            V71PolicyParams params(cfg, PrecisionMode::Fp32);
            init_params_with_active_paths(params, seed + 1ULL);

            V71Mxfp8WeightPack pack(cfg);
            EXPECT_GT(pack.bytes(), 0U) << label;
            for (int l = 0; l < cfg.depth; ++l) {
                const auto& blk = pack.block(l);
                EXPECT_NE(blk.qgkv_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.qgkv_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.attn_out_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.attn_out_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff0_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff0_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff2_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff2_sf, nullptr) << label << " block=" << l;
            }
            pack.sync_from_params(params, nullptr);

            V71Mxfp8EncoderWorkspace mx_ws(cfg, hb.batch);
            EXPECT_GT(mx_ws.bytes(), 0U) << label;
            V71ForwardWorkspace ref_ws(cfg, hb.batch, hb.cand_cap, PrecisionMode::Fp32);
            V71ForwardWorkspace mx_base_ws(cfg, hb.batch, hb.cand_cap, PrecisionMode::Fp32);

            Df ref_log(sz(hb.cand_cap));
            Df ref_v4(sz(hb.batch * cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * cfg.hl_gauss_bins));
            runner.forward(params, ref_ws, gb.in, {ref_log, ref_v4, ref_vhl, nullptr}, nullptr);

            Df mx_log(sz(hb.cand_cap));
            Df mx_v4(sz(hb.batch * cfg.critic_classes));
            Df mx_vhl(sz(hb.batch * cfg.hl_gauss_bins));
            v71_forward_mxfp8_sm120a(
                runner,
                params,
                pack,
                mx_base_ws,
                mx_ws,
                gb.in,
                {mx_log, mx_v4, mx_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            const Vf ref_log_h = d2h<float>(ref_log, ref_log.n);
            const Vf mx_log_h = d2h<float>(mx_log, mx_log.n);
            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf mx_v4_h = d2h<float>(mx_v4, mx_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf mx_vhl_h = d2h<float>(mx_vhl, mx_vhl.n);

            // Verify all valid logits, value_4c, and value_hl are finite and non-degenerate.
            float logit_min = std::numeric_limits<float>::infinity();
            float logit_max = -std::numeric_limits<float>::infinity();
            float logit_abs_max = 0.0F;
            for (std::size_t b = 0U; b < hb.lc.size(); ++b) {
                const std::size_t off = hb.offsets[b];
                const std::size_t cnt = hb.lc[b];
                for (std::size_t k = 0U; k < cnt; ++k) {
                    const float v = mx_log_h[off + k];
                    EXPECT_TRUE(std::isfinite(v)) << label << " b=" << b << " k=" << k;
                    logit_min = std::min(logit_min, v);
                    logit_max = std::max(logit_max, v);
                    logit_abs_max = std::max(logit_abs_max, std::fabs(v));
                }
            }
            EXPECT_GT(logit_abs_max, 1.0e-5F) << label;
            EXPECT_GT(logit_max - logit_min, 1.0e-5F) << label;
            EXPECT_GT(max_abs_value(mx_v4_h), 1.0e-5F) << label;
            EXPECT_GT(max_abs_value(mx_vhl_h), 1.0e-5F) << label;

            if (v71_mxfp8_sm120a_supported()) {
                const auto [kl, tv] = policy_kl_and_tv(ref_log_h, mx_log_h, hb.offsets, hb.lc);
                EXPECT_GE(kl, -1.0e-12) << label;
                EXPECT_LT(kl, max_kl) << label << " tv=" << tv;
                EXPECT_LT(max_abs_diff(ref_v4_h, mx_v4_h), 0.15F) << label;
            } else {
                EXPECT_EQ(max_abs_diff(ref_log_h, mx_log_h), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(ref_v4_h, mx_v4_h), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(ref_vhl_h, mx_vhl_h), 0.0F) << label;
            }
        };

    V71ModelConfig aligned_small{};
    aligned_small.width = 128;
    aligned_small.depth = 2;
    aligned_small.heads = 2;
    aligned_small.ff = 256;
    aligned_small.belief_rank = 64;
    check_aligned(aligned_small, /*batch=*/4, 6601ULL, 2.0e-3, "aligned_w128_d2_f256");

    const V71ModelConfig full_cfg = V71ModelConfig::v71_default_24m();
    check_aligned(full_cfg, /*batch=*/2, 6701ULL, 5.0e-3, "v71_default_24m_w512_d8_f1408");
}
