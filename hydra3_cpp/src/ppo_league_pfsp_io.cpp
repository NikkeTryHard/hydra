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
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "host_util.hpp"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

namespace {

using sz = std::size_t;
using u64 = std::uint64_t;
using Path = std::filesystem::path;
constexpr sz kNoIdx = std::numeric_limits<sz>::max();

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
            const char e = s[++i];
            switch (e) {
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                default:
                    out.push_back(e);
                    break;
            }
            continue;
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
        R"({{"name":{},"tier":{},"gen_added":{},"games_played":{:.6f},"sum_focal_rank":{:.6f},"ema_focal_rank":{:.6f}}})";
    for (sz i = 0U; i < entries_.size(); ++i) {
        const V71PfspEntry& e = entries_[i];
        if (i > 0U) {
            out.push_back(',');
        }
        const auto ti = static_cast<unsigned int>(e.tier);
        const double gp = fin(e.games_played, 0.0);
        const double sr = fin(e.sum_focal_rank, 0.0);
        out += std::format(
            kE,
            host_util::json_escape(e.name),
            ti,
            e.gen_added,
            gp,
            sr,
            fin(e.ema_focal_rank, 2.5)
        );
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

}  // namespace hydra3::v71
