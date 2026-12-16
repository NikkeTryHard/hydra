#include "cli_mjai_encode.hpp"

#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "cli_common.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/mjai_rung1_bridge.hpp"

namespace hydra3::cli::mjai_detail {

ServeOptions parse_serve_options(const std::vector<std::string>& args) {
    ServeOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--cand" || a == "--model") {
            opt.ckpt_path = std::string(require_arg(args, i, "--cand"));
        } else if (a == "--assets") {
            opt.assets_dir = std::string(require_arg(args, i, "--assets"));
        } else if (a == "--precision") {
            const std::string_view p = require_arg(args, i, "--precision");
            if (p != "fp32" && p != "tf32" && p != "bf16_sr" && p != "bf16" && p != "fp8") {
                throw std::invalid_argument("invalid --precision: " + std::string(p));
            }
            opt.use_fp32 = (p == "fp32" || p == "tf32");
            opt.use_fp8 = (p == "fp8");
            if (p == "tf32") {
                opt.v71_prec = v71::PrecisionMode::Tf32;
            } else if (p == "bf16_sr" || p == "bf16") {
                opt.v71_prec = v71::PrecisionMode::Bf16Sr;
            } else {
                opt.v71_prec = v71::PrecisionMode::Fp32;
            }
        } else if (a == "--max-batch") {
            opt.max_batch = parse_pos_int(require_arg(args, i, "--max-batch"), "--max-batch");
        } else if (a == "--greedy") {
            opt.temperature = 0.0F;
        } else if (a == "--no-greedy") {
            opt.temperature = (opt.temperature > 0.0F) ? opt.temperature : 1.0F;
        } else if (a == "--temperature") {
            opt.temperature = parse_nonneg_float(require_arg(args, i, "--temperature"), "--temp");
        } else if (a == "--seed") {
            opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--oorasu-pmcpa") {
            opt.oorasu.enabled = true;
        } else if (a == "--oorasu-tau") {
            opt.oorasu.tau_al = parse_nonneg_float(require_arg(args, i, "--oorasu-tau"), "--tau");
        } else if (a == "--oorasu-lambda") {
            opt.oorasu.ppo_lambda =
                parse_nonneg_float(require_arg(args, i, "--oorasu-lambda"), "--oorasu-lambda");
        } else if (a == "--oorasu-grp") {
            opt.oorasu.grp_path = std::string(require_arg(args, i, "--oorasu-grp"));
        } else if (v71::parse_mjai_rung1_flag(args, i, opt.rung1, opt.priv_ckpt)) {
        } else if (!a.starts_with("--") && opt.ckpt_path.empty()) {
            opt.ckpt_path = std::string(a);
        } else {
            throw std::invalid_argument("unknown mjai-serve flag: " + std::string(a));
        }
    }
    if (opt.ckpt_path.empty()) {
        throw std::invalid_argument("mjai-serve requires --cand <ckpt.safetensors>");
    }
    if (opt.rung1.enabled) {
        opt.rung1.precision = opt.v71_prec;
        if (opt.rung1.grp_path.empty() && !opt.oorasu.grp_path.empty()) {
            opt.rung1.grp_path = opt.oorasu.grp_path;
        }
        if (opt.oorasu.ppo_lambda > 0.0F) {
            opt.rung1.ppo_lambda = opt.oorasu.ppo_lambda;
        }
    }
    return opt;
}

#ifdef HYDRA3_HAS_BC_RUST

namespace {

struct JsonCursor {
    std::string_view sv;
    std::size_t pos = 0U;

    void ws() noexcept {
        while (pos < sv.size() && std::isspace(static_cast<unsigned char>(sv[pos])) != 0) {
            ++pos;
        }
    }

    void expect(char ch) {
        ws();
        if (pos >= sv.size() || sv[pos] != ch) {
            throw std::runtime_error(std::string("JSON expected '") + ch + "'");
        }
        ++pos;
    }

    std::string str() {
        static constexpr std::string_view kEsc = "\"\\/bfnrt";
        static constexpr std::string_view kOut = "\"\\/\b\f\n\r\t";
        expect('"');
        std::string out;
        while (pos < sv.size()) {
            const char ch = sv[pos++];
            if (ch == '"') {
                return out;
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos < sv.size() && sv[pos] == 'u' && pos + 5U <= sv.size()) {
                pos += 5U;
                out.push_back('?');
                continue;
            }
            const std::size_t k = (pos < sv.size()) ? kEsc.find(sv[pos++]) : std::string_view::npos;
            if (k == std::string_view::npos) {
                throw std::runtime_error("JSON unsupported escape");
            }
            out.push_back(kOut[k]);
        }
        throw std::runtime_error("JSON unterminated string");
    }

    std::uint64_t u64(std::uint64_t max_val) {
        ws();
        const std::size_t s = pos;
        while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos])) != 0) {
            ++pos;
        }
        std::uint64_t v = 0ULL;
        const auto r = std::from_chars(sv.data() + s, sv.data() + pos, v);
        if (pos == s || r.ec != std::errc{} || r.ptr != sv.data() + pos || v > max_val) {
            throw std::runtime_error("JSON integer out of range");
        }
        return v;
    }

    template <typename Fn>
    void list(char open, char close, const Fn& fn) {
        expect(open);
        for (ws(); pos < sv.size() && sv[pos] != close; ws()) {
            fn();
            if (ws(); pos < sv.size() && sv[pos] == ',') {
                ++pos;
            } else {
                break;
            }
        }
        expect(close);
    }

    std::string_view skip_val() {
        ws();
        if (pos >= sv.size()) {
            throw std::runtime_error("JSON unexpected EOF");
        }
        const std::size_t s = pos;
        if (sv[pos] == '"') {
            (void)str();
            return sv.substr(s, pos - s);
        }
        if (sv[pos] == '{' || sv[pos] == '[') {
            int depth = 0;
            while (pos < sv.size()) {
                const char ch = sv[pos];
                if (ch == '"') {
                    (void)str();
                    continue;
                }
                ++pos;
                if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    --depth;
                    if (depth == 0) {
                        return sv.substr(s, pos - s);
                    }
                }
            }
            throw std::runtime_error("JSON unterminated container");
        }
        while (pos < sv.size() && !std::string_view(",}] \t\r\n").contains(sv[pos])) {
            ++pos;
        }
        if (pos == s) {
            throw std::runtime_error("JSON empty value");
        }
        return sv.substr(s, pos - s);
    }
};

StateReq parse_state(JsonCursor& c) {
    StateReq st{};
    c.list('{', '}', [&] {
        const std::string sk = c.str();
        c.expect(':');
        c.ws();
        if (sk == "game_index" || sk == "slot" || sk == "index") {
            st.slot = static_cast<std::uint32_t>(c.u64(kMaxSlot));
        } else if (sk == "player_id") {
            st.player_id = static_cast<std::uint8_t>(c.u64(3ULL));
        } else if (sk == "events" || sk == "events_delta") {
            st.ev =
                (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else {
            (void)c.skip_val();
        }
    });
    return st;
}

}  // namespace

void write_mjai_line(std::string_view s) {
    std::cout << s << '\n';
    std::cout.flush();
}

bool mjai_h100_fast_enabled() noexcept {
    if (!hydra3::query_device_profile().is_h100) {
        return false;
    }
    const char* const env = std::getenv("HYDRA3_H100_MJAI_FAST");
    return (env == nullptr || env[0] != '0');
}

MjaiRequest parse_mjai_request_line(std::string_view line) {
    JsonCursor c{line, 0U};
    MjaiRequest req{};
    c.list('{', '}', [&] {
        const std::string k = c.str();
        c.expect(':');
        if (k == "op") {
            req.op = c.str();
        } else if (k == "index" || k == "slot" || k == "game_index") {
            req.slot = static_cast<std::uint32_t>(c.u64(kMaxSlot));
        } else if (k == "player_id") {
            req.pid = static_cast<std::uint8_t>(c.u64(3ULL));
        } else if (k == "events" || k == "events_delta") {
            c.ws();
            req.ev =
                (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else if (k == "mcmc_steps") {
            req.mcmc_steps = static_cast<int>(c.u64(64ULL));
        } else if (k == "player_ids") {
            c.list('[', ']', [&] {
                req.pids.push_back(static_cast<std::uint8_t>(c.u64(3ULL)));
            });
        } else if (k == "states") {
            c.list('[', ']', [&] {
                req.states.push_back(parse_state(c));
            });
        } else {
            (void)c.skip_val();
        }
    });
    return req;
}

std::size_t pick_action(const float* lg, std::size_t n, const ServeOptions& o, std::uint64_t& rng) {
    float mx = -std::numeric_limits<float>::infinity();
    std::size_t best = 0U;
    for (std::size_t i = 0U; i < n; ++i) {
        if (!std::isfinite(lg[i])) {
            throw std::runtime_error("mjai-serve non-finite policy logit");
        }
        if (lg[i] > mx) {
            mx = lg[i];
            best = i;
        }
    }
    if (o.temperature <= 0.0F || n == 1U) {
        return best;
    }
    const double inv_t = 1.0 / static_cast<double>(o.temperature);
    if (n > kMaxCandBuf) {
        throw std::runtime_error("mjai-serve candidate count exceeds buffer");
    }
    double sum = 0.0;
    std::array<double, kMaxCandBuf> p{};
    for (std::size_t i = 0U; i < n; ++i) {
        p[i] = std::exp((static_cast<double>(lg[i]) - static_cast<double>(mx)) * inv_t);
        sum += p[i];
    }
    rng += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = ((rng ^ (rng >> 30U)) * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    const double u = static_cast<double>((z ^ (z >> 31U)) >> 11U) * (sum / 9007199254740992.0);
    for (std::size_t i = 0U; i < n; ++i) {
        sum -= p[i];
        if (sum <= u) {
            return i;
        }
    }
    return n - 1U;
}

MjaiShardEncoderPool::MjaiShardEncoderPool(const char* assets) {
    for (std::size_t w = 0U; w < kEncShards; ++w) {
        sessions[w].reset(h3_mjai_session_new_v71(assets));
        if (!sessions[w]) {
            throw std::runtime_error("h3_mjai_session_new_v71 (shard) returned null");
        }
    }
    try {
        for (std::size_t w = 1U; w < kEncShards; ++w) {
            workers[w - 1U] = std::jthread([this, w] {
                std::uint64_t seen = 0ULL;
                while (true) {
                    gen.wait(seen, std::memory_order_acquire);
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    seen = gen.load(std::memory_order_acquire);
                    run_shard(w);
                    if (done.fetch_add(1U, std::memory_order_release) + 1U == (kEncShards - 1U)) {
                        done.notify_one();
                    }
                }
            });
        }
    } catch (...) {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1ULL, std::memory_order_release);
        gen.notify_all();
        for (std::jthread& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        throw;
    }
}

MjaiShardEncoderPool::~MjaiShardEncoderPool() {
    stop.store(true, std::memory_order_release);
    gen.fetch_add(1ULL, std::memory_order_release);
    gen.notify_all();
    for (std::jthread& worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void MjaiShardEncoderPool::run_shard(std::size_t w) noexcept {
    errs[w].clear();
    H3MjaiSession* const sess = sessions[w].get();
    for (const std::size_t i : buckets[w]) {
        const StateReq& st = cur_stv[i];
        std::uint8_t lc = 0U;
        auto* tb = cur_t16 + i * cur_tok_elems;
        auto* ds = cur_ds_scratch + i * cur_max_cand * kActStride;
        auto* ai = cur_ai + i * cur_max_cand;
        const int rc = h3_mjai_session_encode(
            sess,
            st.slot,
            st.ev.data(),
            st.ev.size(),
            tb,
            ds,
            cur_max_cand,
            &lc,
            ai
        );
        if (rc != 0 || lc == 0U || static_cast<std::size_t>(lc) > cur_max_cand) {
            errs[w] = (rc != 0) ? std::string(h3_bc_last_error()) : "invalid legal_count";
            return;
        }
        cur_lg[i] = lc;
    }
}

void MjaiShardEncoderPool::encode_parallel(
    std::span<const StateReq> stv,
    std::uint16_t* t16_base,
    std::int8_t* ds_scratch,
    std::uint8_t* lg_base,
    std::uint8_t* ai_base,
    std::size_t tok_elems,
    std::size_t max_cand
) {
    for (auto& b : buckets) {
        b.clear();
    }
    for (std::size_t i = 0U; i < stv.size(); ++i) {
        buckets[static_cast<std::size_t>(stv[i].slot) % kEncShards].push_back(i);
    }
    cur_stv = stv;
    cur_t16 = t16_base;
    cur_ds_scratch = ds_scratch;
    cur_lg = lg_base;
    cur_ai = ai_base;
    cur_tok_elems = tok_elems;
    cur_max_cand = max_cand;
    done.store(0U, std::memory_order_relaxed);
    gen.fetch_add(1ULL, std::memory_order_release);
    gen.notify_all();
    run_shard(0U);
    while (true) {
        const std::size_t d = done.load(std::memory_order_acquire);
        if (d >= (kEncShards - 1U)) {
            break;
        }
        done.wait(d, std::memory_order_acquire);
    }
    for (std::size_t w = 0U; w < kEncShards; ++w) {
        if (!errs[w].empty()) {
            throw std::runtime_error(errs[w]);
        }
    }
}

std::size_t encode_mjai_chunk(const MjaiEncodeChunkArgs& a) {
    const std::size_t n = a.stv.size();
    std::size_t rows = 0U;
    if (a.enc_pool != nullptr && n >= 4U) {
        a.enc_pool->encode_parallel(
            a.stv,
            a.t16_base,
            a.ds_scratch,
            a.lg_base,
            a.ai_base,
            a.tok_elems,
            a.max_cand
        );
        for (std::size_t i = 0U; i < n; ++i) {
            const auto lc = static_cast<std::size_t>(a.lg_base[i]);
            a.of_base[i] = static_cast<std::uint32_t>(rows);
            std::memcpy(
                a.ds_base + rows * kActStride,
                a.ds_scratch + i * a.max_cand * kActStride,
                lc * kActStride
            );
            rows += lc;
        }
        return rows;
    }
    for (std::size_t i = 0U; i < n; ++i) {
        const StateReq& st = a.stv[i];
        std::uint8_t lc = 0U;
        auto* tb = a.t16_base + i * a.tok_elems;
        auto* ds = a.ds_base + rows * kActStride;
        auto* ai = a.ai_base + i * a.max_cand;
        const std::string& e = st.ev;
        H3MjaiSession* const sess =
            (a.enc_pool != nullptr) ? a.enc_pool->shard_session(st.slot) : a.single_session;
        const int rc =
            h3_mjai_session_encode(sess, st.slot, e.data(), e.size(), tb, ds, a.max_cand, &lc, ai);
        if (rc != 0 || lc == 0U || static_cast<std::size_t>(lc) > a.max_cand) {
            throw std::runtime_error(rc != 0 ? h3_bc_last_error() : "invalid legal_count");
        }
        a.of_base[i] = static_cast<std::uint32_t>(rows);
        a.lg_base[i] = lc;
        rows += static_cast<std::size_t>(lc);
        if (a.need_f32) {
            float* tf = a.t32_base + i * a.tok_elems;
            for (std::size_t k = 0U; k < a.tok_elems; ++k) {
                tf[k] = std::bit_cast<float>(static_cast<std::uint32_t>(tb[k]) << 16U);
            }
        }
    }
    return rows;
}

void fill_oorasu_meta_batch(
    std::span<const StateReq> stv,
    const std::uint8_t* lg_base,
    MjaiShardEncoderPool* enc_pool,
    H3MjaiSession* single_session,
    std::vector<v71::V71OorasuDecisionMeta>& out
) {
    const std::size_t n = stv.size();
    for (std::size_t i = 0U; i < n; ++i) {
        H3MjaiOorasuMeta raw{};
        v71::V71OorasuDecisionMeta m{};
        H3MjaiSession* const sess =
            (enc_pool != nullptr) ? enc_pool->shard_session(stv[i].slot) : single_session;
        if (lg_base[i] >= 2U && h3_mjai_session_oorasu_meta(sess, stv[i].slot, &raw) == 0) {
            m.valid = raw.valid;
            m.is_all_last = raw.is_all_last;
            m.seat = raw.seat;
            m.dealer = raw.dealer;
            m.round_num = raw.round_num;
            m.kyotaku = raw.kyotaku;
            m.honba = raw.honba;
            m.live_wall = raw.live_wall;
            m.riichi_accepted = raw.riichi_accepted;
            m.can_ron = raw.can_ron;
            m.can_tsumo = raw.can_tsumo;
            m.ron_target_seat = raw.ron_target_seat;
            for (std::size_t p = 0U; p < 4U; ++p) {
                m.init_wind4[p] = raw.init_wind4[p];
                m.scores4[p] = raw.scores4[p];
            }
            m.ron_pts = raw.ron_pts;
            m.ron_pts_ura1 = raw.ron_pts_ura1;
            m.tsumo_basic_pts = raw.tsumo_basic_pts;
            m.tsumo_basic_ura1 = raw.tsumo_basic_ura1;
            m.win_han = raw.win_han;
            m.win_fu = raw.win_fu;
            m.win_yakuman = raw.win_yakuman;
        }
        out[i] = m;
    }
}

std::uint8_t try_rung1_override_action(const MjaiRung1OverrideArgs& a) {
    if (a.searcher == nullptr || a.lg_base[a.idx] < 2U) {
        return a.fallback_aid;
    }
    H3MjaiPublicState pub{};
    if (h3_mjai_session_public_state(a.sess, a.slot, &pub) != 0 || pub.valid == 0U) {
        return a.fallback_aid;
    }
    const mahcu::State mst = v71::mahcu_state_from_mjai_public(pub, *a.tables);
    const auto dlc = static_cast<std::size_t>(a.lg_base[a.idx]);
    const auto off = static_cast<std::size_t>(a.of_base[a.idx]);
    v71::V71PrecomputedRoot pre{};
    pre.lc = static_cast<int>(dlc);
    pre.has_beliefs = a.has_beliefs;
    pre.raw_logits.assign(a.lo_base + off, a.lo_base + off + dlc);
    pre.raw_desc.assign(a.ds_base + off * kActStride, a.ds_base + (off + dlc) * kActStride);
    if (pre.has_beliefs) {
        std::memcpy(pre.b1.data(), a.b1_base + a.idx * 34U * 4U, pre.b1.size() * sizeof(float));
        std::memcpy(pre.b2a.data(), a.b2a_base + a.idx * 3U, pre.b2a.size() * sizeof(float));
        std::memcpy(pre.b2b.data(), a.b2b_base + a.idx * 3U * 34U, pre.b2b.size() * sizeof(float));
    }
    const std::uint64_t tseed = a.seed ^ ((++(*a.turn_seq)) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(a.slot) << 32U);
    const int chosen = a.searcher->select_action_precomputed(mst, pre, tseed, nullptr, a.slot);
    for (std::size_t k = 0U; k < dlc; ++k) {
        if (std::cmp_equal(a.ai_base[a.idx * a.max_cand + k], chosen)) {
            return static_cast<std::uint8_t>(chosen);
        }
    }
    return a.fallback_aid;
}

#endif

}  // namespace hydra3::cli::mjai_detail
