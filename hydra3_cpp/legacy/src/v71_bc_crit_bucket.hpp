#pragma once

#include <algorithm>
#include <array>

namespace hydra3::v71::bc_detail {

inline constexpr int kMaxCritBucketH100 = 256;

[[nodiscard]] inline int select_crit_bucket_h100(
    int n_active,
    int batch,
    int compact_cap
) noexcept {
    if (batch <= 0 || batch > 65535 || compact_cap <= 0) {
        return 0;
    }
    const int need = std::max(1, n_active);
    constexpr std::array<int, 3U> kBuckets{64, 128, 256};
    for (const int b : kBuckets) {
        if (b >= need && b < batch && b <= compact_cap) {
            return b;
        }
    }
    return 0;
}

}  // namespace hydra3::v71::bc_detail
