#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

namespace {

using sz = std::size_t;
using u64 = std::uint64_t;
using Path = std::filesystem::path;
using VecSz = std::vector<sz>;
using std::tie;
using std::tuple;
constexpr sz kMaxCachedOpponents = 8U;
constexpr sz kNoIdx = std::numeric_limits<sz>::max();

u64 parse_stem_gen(const Path& path, u64 fb) noexcept {
    const std::string stem = path.stem().string();
    u64 v = 0U;
    bool hit = false;
    for (const char ch : stem) {
        if (ch >= '0' && ch <= '9') {
            v = v * 10U + static_cast<u64>(ch - '0');
            hit = true;
        } else if (hit) {
            break;
        }
    }
    return hit ? v : fb;
}

u64 infer_snapshot_gen(const Path& path, u64 fb) noexcept {
    try {
        if (const V71CheckpointMeta m = read_v71_checkpoint_meta(path); m.updates > 0U) {
            return m.updates;
        }
    } catch (...) {
        return parse_stem_gen(path, fb);
    }
    return parse_stem_gen(path, fb);
}

bool has_idx(const VecSz& v, sz idx) noexcept {
    return std::ranges::find(v, idx) != v.end();
}

sz pick_weighted(const VecSz& cands, const std::vector<double>& w, std::mt19937_64& rng) {
    if (cands.empty()) {
        return kNoIdx;
    }
    double tot = 0.0;
    for (const double x : w) {
        tot += (std::isfinite(x) && x > 0.0) ? x : 0.0;
    }
    if (!(tot > 0.0)) {
        return cands[std::uniform_int_distribution<sz>(0U, cands.size() - 1U)(rng)];
    }
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (sz i = 0U; i < cands.size(); ++i) {
        const double x = (std::isfinite(w[i]) && w[i] > 0.0) ? w[i] : 0.0;
        if (r <= x) {
            return cands[i];
        }
        r -= x;
    }
    return cands.back();
}

VecSz unused_by_tier(const std::vector<V71PfspEntry>& es, const VecSz& ch, PfspTier t) {
    VecSz out;
    for (sz i = 0U; i < es.size(); ++i) {
        if (es[i].tier == t && !has_idx(ch, i)) {
            out.push_back(i);
        }
    }
    return out;
}

VecSz all_unused(const std::vector<V71PfspEntry>& es, const VecSz& ch) {
    VecSz out;
    out.reserve(es.size());
    for (sz i = 0U; i < es.size(); ++i) {
        if (!has_idx(ch, i)) {
            out.push_back(i);
        }
    }
    return out;
}

sz pick_recent(const std::vector<V71PfspEntry>& es, const VecSz& cands, std::mt19937_64& rng) {
    if (cands.empty()) {
        return kNoIdx;
    }
    VecSz s = cands;
    std::ranges::sort(s, [&](sz a, sz b) {
        return (es[a].gen_added != es[b].gen_added) ? (es[a].gen_added < es[b].gen_added) : (a < b);
    });
    std::vector<double> w(s.size(), 1.0);
    for (sz rk = 0U; rk < s.size(); ++rk) {
        w[rk] = 1.0 + 0.25 * static_cast<double>(rk);
    }
    return pick_weighted(s, w, rng);
}

// 4/16-aligned cohort splitting: prefers multiples of 16 when tot >= 16*n, else multiples of 4.
std::vector<int> split_cohort_games(int tot, int slots) {
    if (tot <= 0 || slots <= 0) {
        return {};
    }
    const int n = std::min(slots, tot);
    const int blk = (tot >= 16 * n) ? 16 : ((tot >= 4 * n) ? 4 : 1);
    const int nb = tot / blk;
    const int base = nb / n;
    const int ex = nb % n;
    std::vector<int> c(static_cast<sz>(n), 0);
    for (int i = 0; i < n; ++i) {
        c[static_cast<sz>(i)] = (base + ((i < ex) ? 1 : 0)) * blk;
    }
    int rem = tot % blk;
    const int r4 = rem / 4;
    for (int i = 0; i < r4; ++i) {
        c[static_cast<sz>((ex + i) % n)] += 4;
    }
    rem %= 4;
    for (int i = 0; i < rem; ++i) {
        c[static_cast<sz>((ex + r4 + i) % n)] += 1;
    }
    return c;
}

void prune_tier_oldest(std::vector<V71PfspEntry>& es, PfspTier t, int max_keep) {
    if (max_keep <= 0) {
        return;
    }
    for (;;) {
        int cnt = 0;
        sz old_i = kNoIdx;
        for (sz i = 0U; i < es.size(); ++i) {
            if (es[i].tier != t) {
                continue;
            }
            ++cnt;
            if (old_i == kNoIdx || es[i].gen_added < es[old_i].gen_added) {
                old_i = i;
            }
        }
        if (cnt <= max_keep || old_i == kNoIdx) {
            break;
        }
        es[old_i].cached.reset();
        es.erase(es.begin() + static_cast<std::ptrdiff_t>(old_i));
    }
}

void trim_cache(std::vector<V71PfspEntry>& es, const VecSz& keep) noexcept {
    sz n = 0U;
    for (const V71PfspEntry& e : es) {
        n += (e.cached != nullptr) ? 1U : 0U;
    }
    for (sz i = 0U; i < es.size() && n > kMaxCachedOpponents; ++i) {
        if (es[i].cached != nullptr && !has_idx(keep, i)) {
            es[i].cached.reset();
            --n;
        }
    }
}

std::string esc_json(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4U);
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

bool rd_json_str(std::string_view s, std::string_view qk, std::string& out) {
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    const sz q0 = (col == std::string_view::npos) ? col : s.find('"', col + 1U);
    if (q0 == std::string_view::npos) {
        return false;
    }
    out.clear();
    for (sz i = q0 + 1U; i < s.size(); ++i) {
        if (s[i] == '"') {
            return true;
        }
        if (s[i] == '\\' && i + 1U < s.size()) {
            ++i;
        }
        out.push_back(s[i]);
    }
    return false;
}

bool rd_json_dbl(std::string_view s, std::string_view qk, double& out) noexcept {
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    const sz st = (col == std::string_view::npos) ? col : s.find_first_not_of(" \t\n\r", col + 1U);
    if (st == std::string_view::npos) {
        return false;
    }
    double v = 0.0;
    const auto [p, ec] = std::from_chars(s.data() + st, s.data() + s.size(), v);
    if (ec != std::errc{} || p == s.data() + st || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

bool rd_json_u64(std::string_view s, std::string_view qk, u64& out) noexcept {
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    const sz st = (col == std::string_view::npos) ? col : s.find_first_not_of(" \t\n\r", col + 1U);
    if (st == std::string_view::npos) {
        return false;
    }
    u64 v = 0U;
    const auto [p, ec] = std::from_chars(s.data() + st, s.data() + s.size(), v);
    if (ec != std::errc{} || p == s.data() + st) {
        return false;
    }
    out = v;
    return true;
}

bool rd_json_tier(std::string_view s, PfspTier& out) noexcept {
    constexpr std::string_view qk = "\"tier\"";
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    const sz st = (col == std::string_view::npos) ? col : s.find_first_not_of(" \t\n\r", col + 1U);
    if (st == std::string_view::npos) {
        return false;
    }
    if (s[st] == '"') {
        const sz en = s.find('"', st + 1U);
        if (en == std::string_view::npos) {
            return false;
        }
        const std::string_view v = s.substr(st + 1U, en - st - 1U);
        constexpr std::array<std::pair<std::string_view, PfspTier>, 10> kNames{{
            {"anchor", PfspTier::Anchor},
            {"Anchor", PfspTier::Anchor},
            {"recent", PfspTier::Recent},
            {"Recent", PfspTier::Recent},
            {"milestone", PfspTier::Milestone},
            {"Milestone", PfspTier::Milestone},
            {"hard_pfsp", PfspTier::HardPfsp},
            {"HardPfsp", PfspTier::HardPfsp},
            {"exploiter", PfspTier::Exploiter},
            {"Exploiter", PfspTier::Exploiter},
        }};
        for (const auto& [nm, tr] : kNames) {
            if (v == nm) {
                out = tr;
                return true;
            }
        }
        return false;
    }
    u64 ti = 0U;
    const auto [p, ec] = std::from_chars(s.data() + st, s.data() + s.size(), ti);
    if (ec != std::errc{} || p == s.data() + st || ti > static_cast<u64>(PfspTier::Exploiter)) {
        return false;
    }
    out = static_cast<PfspTier>(ti);
    return true;
}

void apply_stats_entry(std::vector<V71PfspEntry>& es, std::string_view obj) {
    std::string name;
    if (!rd_json_str(obj, "\"name\"", name)) {
        return;
    }
    for (V71PfspEntry& e : es) {
        if (e.name != name) {
            continue;
        }
        PfspTier tier = e.tier;
        if (rd_json_tier(obj, tier) && e.tier != PfspTier::Anchor) {
            const bool has_anchor = std::ranges::any_of(es, [](const V71PfspEntry& x) {
                return x.tier == PfspTier::Anchor;
            });
            if (tier != PfspTier::Anchor || !has_anchor) {
                e.tier = tier;
            }
        }
        u64 gen = 0U;
        if (rd_json_u64(obj, "\"gen_added\"", gen)) {
            e.gen_added = gen;
        }
        double v = 0.0;
        if (rd_json_dbl(obj, "\"games_played\"", v) && v >= 0.0) {
            e.games_played = v;
        }
        if (rd_json_dbl(obj, "\"sum_focal_rank\"", v) && v >= 0.0) {
            e.sum_focal_rank = v;
        }
        (void)rd_json_dbl(obj, "\"ema_focal_rank\"", e.ema_focal_rank);
        return;
    }
}

}  // namespace

V71PfspPool::V71PfspPool(
    Path league_dir,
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

void V71PfspPool::register_anchor(const Path& path, const V71PolicyParams* already_loaded) {
    anchor_ptr_ = already_loaded;
    const std::string name =
        path.empty() ? std::string("bc_anchor.safetensors") : path.filename().string();
    for (V71PfspEntry& e : entries_) {
        if (e.tier == PfspTier::Anchor || (!path.empty() && e.path == path) || e.name == name) {
            tie(e.name, e.path, e.tier) = tuple{name, path, PfspTier::Anchor};
            if (already_loaded != nullptr) {
                e.cached.reset();
            }
            return;
        }
    }
    V71PfspEntry e{};
    tie(e.name, e.path, e.tier, e.gen_added) = tuple{name, path, PfspTier::Anchor, u64{0U}};
    entries_.push_back(std::move(e));
}

void V71PfspPool::register_snapshot(const Path& path, u64 gen, bool is_milestone) {
    if (path.empty()) {
        return;
    }
    const std::string name = path.filename().string();
    const PfspTier tier = is_milestone ? PfspTier::Milestone : PfspTier::Recent;
    for (V71PfspEntry& e : entries_) {
        if (e.path == path || e.name == name) {
            if (e.tier != PfspTier::Anchor && e.tier != PfspTier::Exploiter) {
                tie(e.path, e.gen_added) = tuple{path, std::max(e.gen_added, gen)};
                e.tier = is_milestone ? PfspTier::Milestone : e.tier;
                e.cached.reset();
            }
            return;
        }
    }
    V71PfspEntry e{};
    tie(e.name, e.path, e.tier, e.gen_added) = tuple{name, path, tier, gen};
    entries_.push_back(std::move(e));
    prune_tier_oldest(entries_, PfspTier::Recent, max_recent_);
    prune_tier_oldest(entries_, PfspTier::Milestone, max_milestone_);
}

void V71PfspPool::register_exploiter(const Path& path, u64 gen) {
    if (path.empty()) {
        return;
    }
    const std::string name = path.filename().string();
    for (V71PfspEntry& e : entries_) {
        if (e.path == path || e.name == name) {
            if (e.tier != PfspTier::Anchor) {
                tie(e.path, e.tier, e.gen_added) =
                    tuple{path, PfspTier::Exploiter, std::max(e.gen_added, gen)};
                e.cached.reset();
            }
            return;
        }
    }
    V71PfspEntry e{};
    tie(e.name, e.path, e.tier, e.gen_added) = tuple{name, path, PfspTier::Exploiter, gen};
    entries_.push_back(std::move(e));
    prune_tier_oldest(entries_, PfspTier::Exploiter, std::max(max_milestone_, 16));
}

void V71PfspPool::scan_directory() {
    std::error_code ec;
    if (league_dir_.empty() || !std::filesystem::is_directory(league_dir_, ec) || ec) {
        return;
    }
    std::vector<Path> files;
    for (const auto& de : std::filesystem::directory_iterator(league_dir_, ec)) {
        if (ec) {
            break;
        }
        std::error_code fec;
        if (!de.is_regular_file(fec) || fec) {
            continue;
        }
        const Path& p = de.path();
        const std::string fn = p.filename().string();
        const bool comp = fn.ends_with(".ema.safetensors") || fn.ends_with(".priv.safetensors") ||
            fn.ends_with(".priv_ema.safetensors") || fn.ends_with(".vrpo_q.safetensors");
        if (p.extension() == ".safetensors" && !comp) {
            files.push_back(p);
        }
    }
    std::ranges::sort(files);
    for (const Path& p : files) {
        const std::string fn = p.filename().string();
        const bool exists = std::ranges::any_of(entries_, [&](const V71PfspEntry& e) {
            return e.path == p || e.name == fn;
        });
        if (exists || !is_v71_checkpoint(p)) {
            continue;
        }
        if (fn == "bc_anchor.safetensors" || fn.starts_with("anchor")) {
            register_anchor(p, anchor_ptr_);
            continue;
        }
        const u64 gen = infer_snapshot_gen(p, static_cast<u64>(entries_.size()));
        PfspTier tier = PfspTier::Recent;
        if (fn.starts_with("exp_") || fn.contains("exploiter")) {
            tier = PfspTier::Exploiter;
        } else if (fn.starts_with("ms_") || fn.contains("milestone")) {
            tier = PfspTier::Milestone;
        }
        // Defer tier-cap pruning until load_stats_json() restores persisted Milestone/Exploiter
        // tiers so older gen_NNNNN milestone snapshots are not evicted as Recent on resume.
        V71PfspEntry e{};
        tie(e.name, e.path, e.tier, e.gen_added) = tuple{fn, p, tier, gen};
        entries_.push_back(std::move(e));
    }
}

void V71PfspPool::save_stats_json(const Path& path) const {
    if (path.empty()) {
        return;
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    auto fin = [](double v, double fb) noexcept {
        return std::isfinite(v) ? v : fb;
    };
    std::string out = R"({"version":1,"entries":[)";
    constexpr std::string_view kE =
        R"({{"name":"{}","tier":{},"gen_added":{},"games_played":{:.6f},"sum_focal_rank":{:.6f},"ema_focal_rank":{:.6f}}})";
    for (sz i = 0U; i < entries_.size(); ++i) {
        const V71PfspEntry& e = entries_[i];
        if (i > 0U) {
            out.push_back(',');
        }
        const auto ti = static_cast<unsigned int>(e.tier);
        const double gp = fin(e.games_played, 0.0);
        const double sr = fin(e.sum_focal_rank, 0.0);
        out +=
            std::format(kE, esc_json(e.name), ti, e.gen_added, gp, sr, fin(e.ema_focal_rank, 2.5));
    }
    out += "]}\n";
    const Path tmp = path.string() + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !(ofs << out) || !ofs.flush().good()) {
            throw std::runtime_error("failed to write PFSP stats temp file: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

void V71PfspPool::load_stats_json(const Path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) {
        return;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string body = oss.str();
    const std::string_view sv(body);
    const sz ek = sv.find("\"entries\"");
    const sz arr = (ek == std::string_view::npos) ? ek : sv.find('[', ek);
    if (arr == std::string_view::npos) {
        return;
    }
    bool in_str = false;
    bool esc = false;
    int depth = 0;
    sz obj_st = std::string_view::npos;
    for (sz i = arr + 1U; i < sv.size(); ++i) {
        const char c = sv[i];
        if (in_str) {
            in_str = esc || (c != '"');
            esc = !esc && (c == '\\');
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (c == ']' && depth == 0) {
            break;
        }
        if (c == '{') {
            if (depth++ == 0) {
                obj_st = i;
            }
        } else if (c == '}' && --depth == 0 && obj_st != std::string_view::npos) {
            const std::string_view obj = sv.substr(obj_st + 1U, i - obj_st - 1U);
            obj_st = std::string_view::npos;
            apply_stats_entry(entries_, obj);
        }
    }
    prune_tier_oldest(entries_, PfspTier::Recent, max_recent_);
    prune_tier_oldest(entries_, PfspTier::Milestone, max_milestone_);
    prune_tier_oldest(entries_, PfspTier::Exploiter, std::max(max_milestone_, 16));
}

void V71PfspPool::set_opponent_weights(std::vector<std::pair<std::string, double>> weights) {
    custom_weights_.clear();
    for (auto& [k, w] : weights) {
        if (!k.empty() && std::isfinite(w) && w > 0.0) {
            custom_weights_.emplace_back(std::move(k), w);
        }
    }
}

void V71PfspPool::load_opponent_weights_json(const Path& path) {
    if (path.empty()) {
        return;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("failed to read opponent weights JSON: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string body = oss.str();
    std::string_view sv(body);
    if (const sz wk = sv.find("\"weights\""); wk != std::string_view::npos) {
        const sz lb = sv.find('{', wk);
        if (lb != std::string_view::npos) {
            int depth = 0;
            for (sz i = lb; i < sv.size(); ++i) {
                depth += (sv[i] == '{') ? 1 : ((sv[i] == '}') ? -1 : 0);
                if (depth == 0) {
                    sv = sv.substr(lb + 1U, i - lb - 1U);
                    break;
                }
            }
        }
    }
    std::vector<std::pair<std::string, double>> parsed;
    sz pos = 0U;
    while (pos < sv.size()) {
        const sz q0 = sv.find('"', pos);
        if (q0 == std::string_view::npos) {
            break;
        }
        std::string key;
        sz i = q0 + 1U;
        for (; i < sv.size() && sv[i] != '"'; ++i) {
            if (sv[i] == '\\' && i + 1U < sv.size()) {
                ++i;
            }
            key.push_back(sv[i]);
        }
        if (i >= sv.size()) {
            break;
        }
        const sz col = sv.find(':', i + 1U);
        if (col == std::string_view::npos) {
            break;
        }
        const sz st = sv.find_first_not_of(" \t\n\r", col + 1U);
        if (st == std::string_view::npos) {
            break;
        }
        double val = 0.0;
        const auto [ep, ec] = std::from_chars(sv.data() + st, sv.data() + sv.size(), val);
        if (ec == std::errc{} && ep != sv.data() + st && std::isfinite(val) && val > 0.0) {
            parsed.emplace_back(std::move(key), val);
            pos = static_cast<sz>(ep - sv.data());
        } else {
            pos = st + 1U;
        }
    }
    set_opponent_weights(std::move(parsed));
}

double V71PfspPool::wilson_lcb_hardness(double games, double sum_rank) noexcept {
    if (!(games > 0.0) || !std::isfinite(games) || !std::isfinite(sum_rank)) {
        return 0.5;
    }
    const double p = std::clamp((sum_rank / games - 1.0) / 3.0, 0.0, 1.0);
    const double denom = 1.0 + 1.0 / games;
    const double rad = std::sqrt(std::max(0.0, (p * (1.0 - p) + 0.25 / games) / games));
    return std::clamp(((p + 0.5 / games) - rad) / denom, 0.0, 1.0);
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
    u64 seed,
    cudaStream_t stream
) {
    if (total_league_games <= 0 || entries_.empty()) {
        return {};
    }
    const int m = std::clamp(num_cohorts, 1, kPfspMaxSubCohorts);
    const int n_sl = std::min({m, static_cast<int>(entries_.size()), total_league_games});
    std::mt19937_64 rng(derive_seed(seed, "v71/pfsp/cohorts", 0ULL));
    VecSz ch;
    ch.reserve(static_cast<sz>(n_sl));

    if (!custom_weights_.empty()) {
        std::vector<std::pair<sz, double>> matched;
        for (sz i = 0U; i < entries_.size(); ++i) {
            for (const auto& [nm, w] : custom_weights_) {
                if (entries_[i].name == nm && std::isfinite(w) && w > 0.0) {
                    matched.emplace_back(i, w);
                    break;
                }
            }
        }
        if (!matched.empty()) {
            std::ranges::sort(matched, [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
            });
            const sz take = std::min<sz>(static_cast<sz>(n_sl), matched.size());
            std::vector<double> wts(take, 0.0);
            double wsum = 0.0;
            for (sz i = 0U; i < take; ++i) {
                ch.push_back(matched[i].first);
                wts[i] = matched[i].second;
                wsum += wts[i];
            }
            trim_cache(entries_, ch);
            const int blk = (total_league_games >= 4 * static_cast<int>(take)) ? 4 : 1;
            const int nb = total_league_games / blk;
            std::vector<int> gcnt(take, 0);
            int used_b = 0;
            for (sz i = 0U; i < take; ++i) {
                const int b = (wsum > 0.0)
                    ? static_cast<int>(std::floor(static_cast<double>(nb) * (wts[i] / wsum)))
                    : (nb / static_cast<int>(take));
                gcnt[i] = b * blk;
                used_b += b;
            }
            int rem_b = nb - used_b;
            for (sz i = 0U; rem_b > 0; ++i, --rem_b) {
                gcnt[i % take] += blk;
            }
            const int rem_g = total_league_games - nb * blk;
            if (rem_g > 0) {
                gcnt[0] += rem_g;
            }
            std::vector<V71LeagueSubCohort> out;
            out.reserve(take);
            for (sz i = 0U; i < take; ++i) {
                if (gcnt[i] > 0) {
                    V71PfspEntry& e = entries_[ch[i]];
                    out.push_back(V71LeagueSubCohort{ensure_loaded(e, stream), e.name, gcnt[i], 0});
                }
            }
            if (!out.empty()) {
                return out;
            }
            ch.clear();
        }
    }

    auto pick_u = [&](const VecSz& c) -> sz {
        return c.empty() ? kNoIdx : c[std::uniform_int_distribution<sz>(0U, c.size() - 1U)(rng)];
    };
    auto pick_h = [&](const VecSz& c) -> sz {
        if (c.empty()) {
            return kNoIdx;
        }
        std::vector<double> w(c.size(), 0.0);
        for (sz i = 0U; i < c.size(); ++i) {
            const V71PfspEntry& e = entries_[c[i]];
            const double sr = (e.games_played > 0.0) ? (e.games_played * e.ema_focal_rank) : 0.0;
            const double h = wilson_lcb_hardness(e.games_played, sr) + 0.05;
            w[i] = h * h;
        }
        return pick_weighted(c, w, rng);
    };
    auto all_unused_eff = [&] -> VecSz {
        VecSz out = all_unused(entries_, ch);
        if (!no_anchor_slot_) {
            return out;
        }
        VecSz non_anc;
        for (const sz idx : out) {
            if (entries_[idx].tier != PfspTier::Anchor) {
                non_anc.push_back(idx);
            }
        }
        return non_anc.empty() ? out : non_anc;
    };
    for (int sl = 0; sl < n_sl; ++sl) {
        sz pk = kNoIdx;
        if (sl == 0 && !no_anchor_slot_) {
            pk = pick_u(unused_by_tier(entries_, ch, PfspTier::Anchor));
        } else if (
            const VecSz ex = unused_by_tier(entries_, ch, PfspTier::Exploiter);
            n_sl >= 2 && sl == n_sl - 1 && !ex.empty()
        ) {
            pk = pick_h(ex);
        } else if (sl == 1 || (sl == 0 && no_anchor_slot_)) {
            pk = pick_recent(entries_, unused_by_tier(entries_, ch, PfspTier::Recent), rng);
            pk = (pk != kNoIdx) ? pk : pick_u(unused_by_tier(entries_, ch, PfspTier::Milestone));
        } else if (sl == 2) {
            pk = pick_u(unused_by_tier(entries_, ch, PfspTier::Milestone));
            pk = (pk != kNoIdx)
                ? pk
                : pick_recent(entries_, unused_by_tier(entries_, ch, PfspTier::Recent), rng);
        } else {
            pk = pick_h(all_unused_eff());
        }
        pk = (pk != kNoIdx) ? pk : pick_u(all_unused_eff());
        if (pk != kNoIdx) {
            ch.push_back(pk);
        }
    }
    if (ch.empty()) {
        return {};
    }
    trim_cache(entries_, ch);
    const std::vector<int> gcnt =
        split_cohort_games(total_league_games, static_cast<int>(ch.size()));
    std::vector<V71LeagueSubCohort> out;
    out.reserve(gcnt.size());
    for (sz i = 0U; i < gcnt.size(); ++i) {
        V71PfspEntry& e = entries_[ch[i]];
        out.push_back(V71LeagueSubCohort{ensure_loaded(e, stream), e.name, gcnt[i], 0});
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
            e.ema_focal_rank = (e.games_played <= 0.0)
                ? focal_mean_rank
                : (0.75 * e.ema_focal_rank + 0.25 * focal_mean_rank);
            e.games_played += dg;
            e.sum_focal_rank += dg * focal_mean_rank;
            return;
        }
    }
}

}  // namespace hydra3::v71
