#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71::test_phase6 {

using u8 = std::uint8_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
using Rng = std::mt19937_64;

[[nodiscard]] inline std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(n);
}

inline void sync_gpu() {
    hydra3::cuda_check(cudaDeviceSynchronize(), "v71_phase6_rtx5070 sync");
}

template <typename T>
inline void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        hydra3::cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "h2d"
        );
    }
}

template <typename T>
inline std::vector<T> d2h(const T* src, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0U) {
        hydra3::cuda_check(
            cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost),
            "d2h"
        );
    }
    return out;
}

template <typename T>
struct DevVec {
    hydra3::GpuArena buf;
    std::size_t n = 0U;

    explicit DevVec(std::size_t cnt) : buf(cnt * sizeof(T)), n(cnt) {
        buf.zero_async(nullptr);
        // Ensure default-stream zeroing completes before any non-blocking stream uses the buffer.
        hydra3::cuda_check(cudaStreamSynchronize(nullptr), "DevVec zero sync");
    }

    explicit DevVec(const std::vector<T>& host) : buf(host.size() * sizeof(T)), n(host.size()) {
        h2d(buf.at<T>(0U), host);
        hydra3::cuda_check(cudaStreamSynchronize(nullptr), "DevVec h2d sync");
    }

    operator T*() const noexcept {
        return buf.at<T>(0U);
    }
};

using Df = DevVec<float>;

inline Vf make_rand(Rng& rng, std::size_t n, float lo, float hi) {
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

inline HostBatch make_actor_batch(int batch, int tw, int pad, Rng& rng, int lc_shift = 0) {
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

inline void init_params_with_active_paths(V71PolicyParams& params, u64 seed) {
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

inline float max_abs_diff(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    const std::size_t n = std::min(a.size(), b.size());
    float mx = 0.0F;
    for (std::size_t i = 0U; i < n; ++i) {
        EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i])) << "index=" << i;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

inline float max_abs_value(const Vf& v) {
    float mx = 0.0F;
    for (const float x : v) {
        EXPECT_TRUE(std::isfinite(x));
        mx = std::max(mx, std::fabs(x));
    }
    return mx;
}

inline std::pair<double, double> policy_kl_and_tv(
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

}  // namespace hydra3::v71::test_phase6
