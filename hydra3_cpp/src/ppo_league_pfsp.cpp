#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

namespace {

constexpr std::size_t kMaxCachedOpponents = 8U;
constexpr std::size_t kNoIdx = std::numeric_limits<std::size_t>::max();

[[nodiscard]] bool is_anchor_filename(const std::filesystem::path& path) {
    const std::string fname = path.filename().string();
    return fname == "bc_anchor.safetensors" || fname.starts_with("anchor");
}

[[nodiscard]] bool is_milestone_filename(const std::filesystem::path& path) {
    const std::string fname = path.filename().string();
    return fname.contains("milestone") || fname.starts_with("ms_");
}

[[nodiscard]] std::uint64_t parse_stem_gen(
    const std::filesystem::path& path,
    std::uint64_t fallback
) noexcept {
    const std::string stem = path.stem().string();
    std::uint64_t parsed = 0U;
    bool found_digit = false;
    for (const char ch : stem) {
        if (ch >= '0' && ch <= '9') {
            parsed = parsed * 10U + static_cast<std::uint64_t>(ch - '0');
            found_digit = true;
        } else if (found_digit) {
            break;
        }
    }
    return found_digit ? parsed : fallback;
}

[[nodiscard]] std::uint64_t infer_snapshot_gen(
    const std::filesystem::path& path,
    std::uint64_t fallback
) noexcept {
    try {
        const V71CheckpointMeta meta = read_v71_checkpoint_meta(path);
        if (meta.updates > 0U) {
            return meta.updates;
        }
    } catch (...) {
        return parse_stem_gen(path, fallback);
    }
    return parse_stem_gen(path, fallback);
}

[[nodiscard]] bool contains_idx(const std::vector<std::size_t>& chosen, std::size_t idx) noexcept {
    return std::ranges::find(chosen, idx) != chosen.end();
}

[[nodiscard]] std::size_t pick_weighted_index(
    const std::vector<std::size_t>& candidates,
    const std::vector<double>& weights,
    std::mt19937_64& rng
) {
    if (candidates.empty()) {
        return kNoIdx;
    }
    double total = 0.0;
    for (const double w : weights) {
        if (std::isfinite(w) && w > 0.0) {
            total += w;
        }
    }
    if (!(total > 0.0)) {
        std::uniform_int_distribution<std::size_t> uid(0U, candidates.size() - 1U);
        return candidates[uid(rng)];
    }
    std::uniform_real_distribution<double> udist(0.0, total);
    double r = udist(rng);
    for (std::size_t i = 0U; i < candidates.size(); ++i) {
        const double w = (std::isfinite(weights[i]) && weights[i] > 0.0) ? weights[i] : 0.0;
        if (r <= w) {
            return candidates[i];
        }
        r -= w;
    }
    return candidates.back();
}

[[nodiscard]] std::vector<std::size_t> collect_unused_by_tier(
    const std::vector<V71PfspEntry>& entries,
    const std::vector<std::size_t>& chosen,
    PfspTier tier
) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0U; i < entries.size(); ++i) {
        if (entries[i].tier == tier && !contains_idx(chosen, i)) {
            out.push_back(i);
        }
    }
    return out;
}

[[nodiscard]] std::vector<std::size_t> collect_all_unused(
    const std::vector<V71PfspEntry>& entries,
    const std::vector<std::size_t>& chosen
) {
    std::vector<std::size_t> out;
    out.reserve(entries.size());
    for (std::size_t i = 0U; i < entries.size(); ++i) {
        if (!contains_idx(chosen, i)) {
            out.push_back(i);
        }
    }
    return out;
}

[[nodiscard]] std::size_t pick_recent_weighted(
    const std::vector<V71PfspEntry>& entries,
    const std::vector<std::size_t>& candidates,
    std::mt19937_64& rng
) {
    if (candidates.empty()) {
        return kNoIdx;
    }
    std::vector<std::size_t> sorted = candidates;
    std::ranges::sort(sorted, [&](std::size_t a, std::size_t b) {
        if (entries[a].gen_added != entries[b].gen_added) {
            return entries[a].gen_added < entries[b].gen_added;
        }
        return a < b;
    });
    std::vector<double> weights(sorted.size(), 1.0);
    for (std::size_t rank = 0U; rank < sorted.size(); ++rank) {
        weights[rank] = 1.0 + 0.25 * static_cast<double>(rank);
    }
    return pick_weighted_index(sorted, weights, rng);
}

[[nodiscard]] std::vector<int> split_cohort_games(int total_games, int num_slots) {
    if (total_games <= 0 || num_slots <= 0) {
        return {};
    }
    const int n = std::min(num_slots, total_games);
    std::vector<int> counts(static_cast<std::size_t>(n), 0);
    if (total_games >= 4 * n) {
        const int blocks = total_games / 4;
        const int rem = total_games % 4;
        const int base_b = blocks / n;
        const int extra_b = blocks % n;
        for (int i = 0; i < n; ++i) {
            const int b = base_b + ((i < extra_b) ? 1 : 0);
            counts[static_cast<std::size_t>(i)] = b * 4 + ((i < rem) ? 1 : 0);
        }
    } else {
        const int base = total_games / n;
        const int extra = total_games % n;
        for (int i = 0; i < n; ++i) {
            counts[static_cast<std::size_t>(i)] = base + ((i < extra) ? 1 : 0);
        }
    }
    return counts;
}

void prune_tier_oldest(std::vector<V71PfspEntry>& entries, PfspTier tier, int max_keep) {
    if (max_keep <= 0) {
        return;
    }
    for (;;) {
        int count = 0;
        std::size_t oldest_idx = kNoIdx;
        for (std::size_t i = 0U; i < entries.size(); ++i) {
            if (entries[i].tier != tier) {
                continue;
            }
            ++count;
            if (oldest_idx == kNoIdx || entries[i].gen_added < entries[oldest_idx].gen_added) {
                oldest_idx = i;
            }
        }
        if (count <= max_keep || oldest_idx == kNoIdx) {
            break;
        }
        entries[oldest_idx].cached.reset();
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(oldest_idx));
    }
}

void trim_gpu_cache_except(
    std::vector<V71PfspEntry>& entries,
    const std::vector<std::size_t>& keep_indices
) noexcept {
    std::size_t loaded = 0U;
    for (const V71PfspEntry& e : entries) {
        if (e.cached != nullptr) {
            ++loaded;
        }
    }
    if (loaded <= kMaxCachedOpponents) {
        return;
    }
    for (std::size_t i = 0U; i < entries.size() && loaded > kMaxCachedOpponents; ++i) {
        if (entries[i].cached != nullptr && !contains_idx(keep_indices, i)) {
            entries[i].cached.reset();
            --loaded;
        }
    }
}

}  // namespace

V71PfspPool::V71PfspPool(
    std::filesystem::path league_dir,
    PrecisionMode precision,
    int max_recent,
    int max_milestone
)
    : league_dir_(std::move(league_dir)),
      precision_(precision),
      max_recent_(std::max(max_recent, 1)),
      max_milestone_(std::max(max_milestone, 1)) {
    scan_directory();
}

void V71PfspPool::register_anchor(
    const std::filesystem::path& path,
    const V71PolicyParams* already_loaded
) {
    anchor_ptr_ = already_loaded;
    const std::string name =
        path.empty() ? std::string("bc_anchor.safetensors") : path.filename().string();
    for (V71PfspEntry& e : entries_) {
        if (e.tier == PfspTier::Anchor || (!path.empty() && e.path == path) || e.name == name) {
            e.name = name;
            e.path = path;
            e.tier = PfspTier::Anchor;
            if (already_loaded != nullptr) {
                e.cached.reset();
            }
            return;
        }
    }
    V71PfspEntry entry{};
    entry.name = name;
    entry.path = path;
    entry.tier = PfspTier::Anchor;
    entry.gen_added = 0U;
    entries_.push_back(std::move(entry));
}

void V71PfspPool::register_snapshot(
    const std::filesystem::path& path,
    std::uint64_t gen,
    bool is_milestone
) {
    if (path.empty()) {
        return;
    }
    const std::string name = path.filename().string();
    const PfspTier tier = is_milestone ? PfspTier::Milestone : PfspTier::Recent;
    for (V71PfspEntry& e : entries_) {
        if (e.path == path || e.name == name) {
            if (e.tier != PfspTier::Anchor) {
                e.path = path;
                e.gen_added = std::max(e.gen_added, gen);
                if (is_milestone) {
                    e.tier = PfspTier::Milestone;
                }
                e.cached.reset();
            }
            return;
        }
    }
    V71PfspEntry entry{};
    entry.name = name;
    entry.path = path;
    entry.tier = tier;
    entry.gen_added = gen;
    entries_.push_back(std::move(entry));

    prune_tier_oldest(entries_, PfspTier::Recent, max_recent_);
    prune_tier_oldest(entries_, PfspTier::Milestone, max_milestone_);
}

void V71PfspPool::scan_directory() {
    std::error_code ec;
    if (league_dir_.empty() || !std::filesystem::is_directory(league_dir_, ec) || ec) {
        return;
    }
    std::vector<std::filesystem::path> files;
    for (const auto& de : std::filesystem::directory_iterator(league_dir_, ec)) {
        if (ec) {
            break;
        }
        std::error_code fec;
        if (!de.is_regular_file(fec) || fec) {
            continue;
        }
        const std::filesystem::path& p = de.path();
        if (p.extension() == ".safetensors") {
            files.push_back(p);
        }
    }
    std::ranges::sort(files);
    for (const std::filesystem::path& p : files) {
        const std::string fname = p.filename().string();
        bool exists = false;
        for (const V71PfspEntry& e : entries_) {
            if (e.path == p || e.name == fname) {
                exists = true;
                break;
            }
        }
        if (exists || !is_v71_checkpoint(p)) {
            continue;
        }
        if (is_anchor_filename(p)) {
            register_anchor(p, anchor_ptr_);
            continue;
        }
        const std::uint64_t gen =
            infer_snapshot_gen(p, static_cast<std::uint64_t>(entries_.size()));
        register_snapshot(p, gen, is_milestone_filename(p));
    }
}

double V71PfspPool::wilson_lcb_hardness(double games, double sum_rank) noexcept {
    if (!(games > 0.0) || !std::isfinite(games) || !std::isfinite(sum_rank)) {
        return 0.5;
    }
    const double mean_rank = sum_rank / games;
    const double p = std::clamp((mean_rank - 1.0) / 3.0, 0.0, 1.0);
    constexpr double kZ = 1.0;
    constexpr double kZ2 = kZ * kZ;
    const double denom = 1.0 + kZ2 / games;
    const double center = p + kZ2 / (2.0 * games);
    const double rad = kZ * std::sqrt(std::max(0.0, (p * (1.0 - p) + kZ2 / (4.0 * games)) / games));
    return std::clamp((center - rad) / denom, 0.0, 1.0);
}

const V71PolicyParams* V71PfspPool::ensure_loaded(V71PfspEntry& e, cudaStream_t stream) {
    if (e.tier == PfspTier::Anchor && anchor_ptr_ != nullptr) {
        return anchor_ptr_;
    }
    if (e.cached != nullptr) {
        return e.cached.get();
    }
    if (e.path.empty()) {
        if (anchor_ptr_ != nullptr) {
            return anchor_ptr_;
        }
        throw std::runtime_error("V71PfspPool entry has no checkpoint path: " + e.name);
    }
    e.cached = load_v71_checkpoint_new(e.path, precision_, nullptr, stream);
    return e.cached.get();
}

std::vector<V71LeagueSubCohort> V71PfspPool::sample_sub_cohorts(
    int total_league_games,
    int num_cohorts,
    std::uint64_t seed,
    cudaStream_t stream
) {
    if (total_league_games <= 0 || entries_.empty()) {
        return {};
    }
    const int m = std::clamp(num_cohorts, 1, kPfspMaxSubCohorts);
    const int target_slots = std::min({m, static_cast<int>(entries_.size()), total_league_games});
    std::mt19937_64 rng(derive_seed(seed, "v71/pfsp/cohorts", 0ULL));

    std::vector<std::size_t> chosen;
    chosen.reserve(static_cast<std::size_t>(target_slots));

    auto pick_uniform = [&](const std::vector<std::size_t>& cands) -> std::size_t {
        if (cands.empty()) {
            return kNoIdx;
        }
        std::uniform_int_distribution<std::size_t> uid(0U, cands.size() - 1U);
        return cands[uid(rng)];
    };

    for (int slot = 0; slot < target_slots; ++slot) {
        std::size_t picked = kNoIdx;
        if (slot == 0) {
            picked = pick_uniform(collect_unused_by_tier(entries_, chosen, PfspTier::Anchor));
        } else if (slot == 1) {
            picked = pick_recent_weighted(
                entries_,
                collect_unused_by_tier(entries_, chosen, PfspTier::Recent),
                rng
            );
            if (picked == kNoIdx) {
                picked =
                    pick_uniform(collect_unused_by_tier(entries_, chosen, PfspTier::Milestone));
            }
        } else if (slot == 2) {
            picked = pick_uniform(collect_unused_by_tier(entries_, chosen, PfspTier::Milestone));
            if (picked == kNoIdx) {
                picked = pick_recent_weighted(
                    entries_,
                    collect_unused_by_tier(entries_, chosen, PfspTier::Recent),
                    rng
                );
            }
        } else {
            const std::vector<std::size_t> pool = collect_all_unused(entries_, chosen);
            std::vector<double> w(pool.size(), 0.0);
            for (std::size_t i = 0U; i < pool.size(); ++i) {
                const V71PfspEntry& e = entries_[pool[i]];
                const double h = wilson_lcb_hardness(e.games_played, e.sum_focal_rank) + 0.05;
                w[i] = h * h;
            }
            picked = pick_weighted_index(pool, w, rng);
        }
        if (picked == kNoIdx) {
            picked = pick_uniform(collect_all_unused(entries_, chosen));
        }
        if (picked != kNoIdx) {
            chosen.push_back(picked);
        }
    }

    if (chosen.empty()) {
        return {};
    }
    trim_gpu_cache_except(entries_, chosen);

    const std::vector<int> game_counts =
        split_cohort_games(total_league_games, static_cast<int>(chosen.size()));
    std::vector<V71LeagueSubCohort> out;
    out.reserve(game_counts.size());
    for (std::size_t i = 0U; i < game_counts.size(); ++i) {
        V71PfspEntry& e = entries_[chosen[i]];
        V71LeagueSubCohort sub{};
        sub.opponent = ensure_loaded(e, stream);
        sub.opp_name = e.name;
        sub.games = game_counts[i];
        sub.focal_seat_offset = 0;
        out.push_back(std::move(sub));
    }
    return out;
}

void V71PfspPool::record_cohort_result(
    const std::string& opp_name,
    int games,
    double focal_mean_rank
) {
    if (games <= 0 || !std::isfinite(focal_mean_rank)) {
        return;
    }
    for (V71PfspEntry& e : entries_) {
        if (e.name == opp_name) {
            const auto dg = static_cast<double>(games);
            e.games_played += dg;
            e.sum_focal_rank += dg * focal_mean_rank;
            return;
        }
    }
}

}  // namespace hydra3::v71
