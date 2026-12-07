#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/seed.hpp"

namespace hydra3::cli {

LeaguePool::LeaguePool(
    std::filesystem::path dir,
    const hydra3::PolicyParams* pinned_anchor,
    float anchor_prob
)
    : dir_(std::move(dir)),
      pinned_anchor_(pinned_anchor),
      anchor_prob_(std::clamp(anchor_prob, 0.0F, 1.0F)) {
    rescan();
}

LeaguePool::~LeaguePool() = default;

void LeaguePool::rescan() {
    snapshots_.clear();
    anchor_path_.clear();
    has_anchor_ = (pinned_anchor_ != nullptr);
    if (dir_.empty() || !std::filesystem::exists(dir_) || !std::filesystem::is_directory(dir_)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir_)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::filesystem::path& p = entry.path();
        if (p.extension() != ".safetensors") {
            continue;
        }
        if (p.filename() == "bc_anchor.safetensors") {
            anchor_path_ = p;
            has_anchor_ = true;
        } else {
            snapshots_.push_back(p);
        }
    }
    std::ranges::sort(snapshots_);
}

bool LeaguePool::empty() const noexcept {
    return !has_anchor_ && snapshots_.empty();
}

const hydra3::PolicyParams* LeaguePool::pick_opponent(
    std::uint64_t seed,
    std::string& chosen_name_out,
    std::uint64_t rotation_idx
) {
    if (empty()) {
        chosen_name_out.clear();
        return nullptr;
    }
    bool pick_anchor = false;
    std::filesystem::path target;
    if (has_anchor_ && !snapshots_.empty()) {
        if (anchor_prob_ >= 0.999F) {
            pick_anchor = true;
        } else if (anchor_prob_ > 0.001F) {
            const auto p = static_cast<double>(anchor_prob_);
            const auto prev = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(rotation_idx) * p + 1e-9)
            );
            const auto next = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(rotation_idx + 1ULL) * p + 1e-9)
            );
            pick_anchor = (next > prev);
        }
        if (!pick_anchor) {
            const std::uint64_t idx =
                hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
            target = snapshots_[static_cast<std::size_t>(idx)];
        }
    } else if (has_anchor_) {
        pick_anchor = true;
    } else {
        const std::uint64_t idx =
            hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
        target = snapshots_[static_cast<std::size_t>(idx)];
    }

    if (pick_anchor) {
        if (pinned_anchor_ != nullptr) {
            chosen_name_out = anchor_path_.empty() ? std::string("bc_anchor.safetensors")
                                                   : anchor_path_.filename().string();
            return pinned_anchor_;
        }
        target = anchor_path_;
    }

    chosen_name_out = target.filename().string();
    if (cached_params_ != nullptr && cached_path_ == target) {
        return cached_params_.get();
    }
    cached_params_ = hydra3::load_checkpoint_v2_new(target);
    cached_path_ = std::move(target);
    return cached_params_.get();
}

}  // namespace hydra3::cli
