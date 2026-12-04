#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "hydra3/config.hpp"
#include "hydra3/io_safetensors.hpp"

namespace hydra3::test_parity {

extern int g_failures;

inline void check_cond(bool cond, const char* label) {
    if (!cond) {
        std::printf("FAIL: %s\n", label);
        ++g_failures;
    }
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return 1e9f;
    }
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx || std::isnan(d)) {
            mx = std::isnan(d) ? 1e9f : d;
        }
    }
    return mx;
}

// Compute max abs diff over legal ragged entries AND max per-row probability TV.
inline void compare_ragged_logits(
    const std::vector<float>& got_ragged,
    const std::vector<float>& ref_padded,
    const std::vector<std::uint32_t>& off,
    const std::vector<std::uint8_t>& lc,
    int batch,
    int max_k,
    float& out_max_abs,
    float& out_max_tv,
    bool& out_mask_ok
) {
    out_max_abs = 0.0f;
    out_max_tv = 0.0f;
    out_mask_ok = true;
    for (int b = 0; b < batch; ++b) {
        const int k_n = static_cast<int>(lc[static_cast<std::size_t>(b)]);
        const std::uint32_t base = off[static_cast<std::size_t>(b)];
        for (int k = k_n; k < max_k; ++k) {
            const float rv = ref_padded[static_cast<std::size_t>(b * max_k + k)];
            if (!std::isinf(rv) || rv > 0.0f) {
                out_mask_ok = false;
            }
        }
        float mx_g = -INFINITY;
        float mx_r = -INFINITY;
        for (int k = 0; k < k_n; ++k) {
            const float gv =
                got_ragged[static_cast<std::size_t>(base) + static_cast<std::size_t>(k)];
            const float rv = ref_padded[static_cast<std::size_t>(b * max_k + k)];
            if (!std::isfinite(gv) || !std::isfinite(rv)) {
                out_mask_ok = false;
            }
            out_max_abs = std::max(out_max_abs, std::fabs(gv - rv));
            mx_g = std::max(mx_g, gv);
            mx_r = std::max(mx_r, rv);
        }
        float sg = 0.0f;
        float sr = 0.0f;
        for (int k = 0; k < k_n; ++k) {
            sg += std::exp(
                got_ragged[static_cast<std::size_t>(base) + static_cast<std::size_t>(k)] - mx_g
            );
            sr += std::exp(ref_padded[static_cast<std::size_t>(b * max_k + k)] - mx_r);
        }
        float tv = 0.0f;
        for (int k = 0; k < k_n; ++k) {
            const float pg =
                std::exp(
                    got_ragged[static_cast<std::size_t>(base) + static_cast<std::size_t>(k)] - mx_g
                ) /
                sg;
            const float pr =
                std::exp(ref_padded[static_cast<std::size_t>(b * max_k + k)] - mx_r) / sr;
            tv += std::fabs(pg - pr);
        }
        out_max_tv = std::max(out_max_tv, 0.5f * tv);
    }
}

// Flatten padded [B, max_k, D] reference tensor onto ragged [N, D] positions.
inline std::vector<float> pack_padded_3d_to_ragged(
    const float* ref_3d,
    const std::vector<std::uint32_t>& off,
    const std::vector<std::uint8_t>& lc,
    int batch,
    int max_k,
    int width,
    int total_n
) {
    std::vector<float> out(static_cast<std::size_t>(total_n) * static_cast<std::size_t>(width));
    for (int b = 0; b < batch; ++b) {
        const int k_n = static_cast<int>(lc[static_cast<std::size_t>(b)]);
        const std::size_t dst_base = static_cast<std::size_t>(off[static_cast<std::size_t>(b)]) *
            static_cast<std::size_t>(width);
        const std::size_t src_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(max_k) *
            static_cast<std::size_t>(width);
        std::memcpy(
            out.data() + dst_base,
            ref_3d + src_base,
            static_cast<std::size_t>(k_n) * static_cast<std::size_t>(width) * sizeof(float)
        );
    }
    return out;
}

inline hydra3::ModelConfig config_from_fixture(const hydra3::SafeTensorsFile& st) {
    hydra3::ModelConfig cfg{};
    const auto& meta = st.metadata();
    auto it = meta.find("config");
    if (it != meta.end() && it->second.find("\"plain\"") != std::string::npos) {
        cfg.scorer = hydra3::ScorerKind::Plain;
    } else {
        cfg.scorer = hydra3::ScorerKind::Edit;
    }
    return cfg;
}

void run_forward_parity(const std::filesystem::path& fixture_path);
void run_eval_sanity(const std::filesystem::path& fixture_path, const std::string& tables_dir);
void run_collection_bench(
    const std::filesystem::path& fixture_path,
    const std::string& tables_dir,
    int games,
    bool enforce_gate
);
void run_train_parity(const std::filesystem::path& fixture_path);
void run_train_bench(
    const std::filesystem::path& fixture_path,
    const std::string& tables_dir,
    int games,
    bool enforce_gate
);
void run_v7_parity();

}  // namespace hydra3::test_parity
