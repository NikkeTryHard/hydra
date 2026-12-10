#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "cli_common.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/mjai_rung1_bridge.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/tables_io.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

namespace {

constexpr auto kTokElemsV7 =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);
constexpr auto kTokElemsV71 =
    static_cast<std::size_t>(v71::kTokenCount) * static_cast<std::size_t>(v71::kTokenWidth);
constexpr std::size_t kActStride = static_cast<std::size_t>(kActionWidth);
constexpr std::size_t kMaxCandV7 = static_cast<std::size_t>(kMaxActions);
constexpr std::size_t kMaxCandV71 = static_cast<std::size_t>(v71::kNumActionsV71);
constexpr std::size_t kMaxCandBuf = (kMaxCandV71 > kMaxCandV7) ? kMaxCandV71 : kMaxCandV7;
constexpr std::uint8_t kUnsetSeat = 255U;
constexpr std::uint32_t kUnsetSlot = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t kMaxSlot = static_cast<std::uint64_t>(kUnsetSlot) - 1ULL;

struct ServeOptions {
    std::string ckpt_path;
    std::string assets_dir = "mahcu/assets";
    v71::PrecisionMode v71_prec = v71::PrecisionMode::Fp32;
    bool use_fp32 = true;
    bool use_fp8 = false;
    int max_batch = 64;
    float temperature = 0.0F;
    std::uint64_t seed = 1ULL;
    v71::V71OorasuOptions oorasu{};
    v71::V71Rung1SearchConfig rung1{};
    std::string priv_ckpt;
};

struct StateReq {
    std::uint32_t slot = kUnsetSlot;
    std::uint8_t player_id = kUnsetSeat;
    std::string ev;
};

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

#ifdef HYDRA3_HAS_BC_RUST

struct SessionDel {
    void operator()(H3MjaiSession* s) const noexcept {
        h3_mjai_session_free(s);
    }
};

template <typename D, typename S>
void h2d(D* d, const S* s, std::size_t n, cudaStream_t stream = nullptr) {
    if (n > 0U) {
        cuda_check(
            cudaMemcpyAsync(d, s, n * sizeof(D), cudaMemcpyHostToDevice, stream),
            "mjai H2D"
        );
    }
}

[[nodiscard]] bool mjai_h100_fast_enabled() noexcept {
    if (!hydra3::query_device_profile().is_h100) {
        return false;
    }
    const char* const env = std::getenv("HYDRA3_H100_MJAI_FAST");
    return (env == nullptr || env[0] != '0');
}

constexpr std::size_t kEncShards = 8U;

// Persistent 8-shard MJAI CPU encoder pool for Hopper react_batch serving (zero per-batch thread
// spawn, shard = slot % kEncShards guarantees per-slot ordering and zero data races).
struct MjaiShardEncoderPool {
    std::array<std::unique_ptr<H3MjaiSession, SessionDel>, kEncShards> sessions;
    std::array<std::vector<std::size_t>, kEncShards> buckets;
    std::array<std::string, kEncShards> errs;
    std::array<std::jthread, kEncShards - 1U> workers;
    std::atomic<std::uint64_t> gen{0ULL};
    std::atomic<std::size_t> done{0U};
    std::atomic<bool> stop{false};

    // Active batch dispatch view (valid while workers execute current generation).
    std::span<const StateReq> cur_stv;
    std::uint16_t* cur_t16 = nullptr;
    std::int8_t* cur_ds_scratch = nullptr;
    std::uint8_t* cur_lg = nullptr;
    std::uint8_t* cur_ai = nullptr;
    std::size_t cur_tok_elems = 0U;
    std::size_t cur_max_cand = 0U;

    explicit MjaiShardEncoderPool(const char* assets) {
        for (std::size_t w = 0U; w < kEncShards; ++w) {
            sessions[w].reset(h3_mjai_session_new_v71(assets));
            if (!sessions[w]) {
                throw std::runtime_error("h3_mjai_session_new_v71 (shard) returned null");
            }
        }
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
    }

    ~MjaiShardEncoderPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1ULL, std::memory_order_release);
        gen.notify_all();
    }

    MjaiShardEncoderPool(const MjaiShardEncoderPool&) = delete;
    MjaiShardEncoderPool& operator=(const MjaiShardEncoderPool&) = delete;
    MjaiShardEncoderPool(MjaiShardEncoderPool&&) = delete;
    MjaiShardEncoderPool& operator=(MjaiShardEncoderPool&&) = delete;

    [[nodiscard]] H3MjaiSession* shard_session(std::uint32_t slot) const noexcept {
        return sessions[static_cast<std::size_t>(slot) % kEncShards].get();
    }

    void run_shard(std::size_t w) noexcept {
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

    void encode_parallel(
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
};

void write_line(std::string_view s) {
    std::cout << s << '\n';
    std::cout.flush();
}

struct MjaiServer {
    ServeOptions opt;
    bool is_v71 = false;
    bool h100_fast = false;
    std::size_t tok_elems = kTokElemsV7;
    std::size_t max_cand = kMaxCandV7;
    std::unique_ptr<H3MjaiSession, SessionDel> session;
    std::unique_ptr<MjaiShardEncoderPool> enc_pool;
    std::unique_ptr<PolicyParams> params;
    std::unique_ptr<PolicyForwardWorkspace> ws;
    std::unique_ptr<PolicyRunner> runner;
    std::unique_ptr<v71::V71PolicyParams> v71_params;
    std::unique_ptr<v71::V71ForwardWorkspace> v71_ws;
    std::unique_ptr<v71::V71SharedForwardWorkspace> v71_sh_ws;
    std::unique_ptr<v71::V71RolloutGraphRunner> v71_gr_run;
    std::unique_ptr<v71::V71PolicyRunner> v71_runner;
    std::unique_ptr<v71::V71OorasuPmcpaRunner> oorasu_runner;
    mahcu::TableSet rung1_tables{};
    std::unique_ptr<v71::V71PolicyParams> v71_priv_params;
    std::unique_ptr<v71::V71Rung1SearchRunner> rung1_searcher;
    cudaStream_t serve_stream = nullptr;
    GpuArena arena;
    float* d_tf = nullptr;
    __nv_bfloat16* d_tb = nullptr;
    std::int8_t* d_ds = nullptr;
    std::uint32_t* d_of = nullptr;
    std::uint8_t* d_lg = nullptr;
    float* d_lo = nullptr;
    float* d_b1 = nullptr;
    float* d_b2a = nullptr;
    float* d_b2b = nullptr;
    std::vector<std::uint16_t> h_t16;
    std::vector<float> h_t32;
    std::vector<std::int8_t> h_ds;
    std::vector<std::int8_t> h_ds_scratch;
    std::vector<std::uint32_t> h_of;
    std::vector<std::uint8_t> h_lg;
    std::vector<float> h_lo;
    std::vector<float> h_b1;
    std::vector<float> h_b2a;
    std::vector<float> h_b2b;
    std::uint64_t rung1_turn_seq = 0ULL;
    std::unique_ptr<PinnedBuffer<std::uint16_t>> h_t16_pin;
    std::unique_ptr<PinnedBuffer<std::int8_t>> h_ds_pin;
    std::unique_ptr<PinnedBuffer<std::uint32_t>> h_of_pin;
    std::unique_ptr<PinnedBuffer<std::uint8_t>> h_lg_pin;
    std::unique_ptr<PinnedBuffer<float>> h_lo_pin;
    std::vector<std::uint8_t> h_ai;
    std::vector<v71::V71OorasuDecisionMeta> h_oorasu;
    std::vector<std::uint8_t> slots;
    std::uint64_t rng = 1ULL;

    explicit MjaiServer(ServeOptions o);

    ~MjaiServer() {
        if (serve_stream != nullptr) {
            (void)cudaStreamSynchronize(serve_stream);
            v71_gr_run.reset();
            (void)cudaStreamDestroy(serve_stream);
            serve_stream = nullptr;
        }
    }

    MjaiServer(const MjaiServer&) = delete;
    MjaiServer& operator=(const MjaiServer&) = delete;
    MjaiServer(MjaiServer&&) = delete;
    MjaiServer& operator=(MjaiServer&&) = delete;

    [[nodiscard]] H3MjaiSession* slot_session(std::uint32_t slot) const noexcept {
        return enc_pool ? enc_pool->shard_session(slot) : session.get();
    }

    void reset_slot(std::uint32_t slot, std::uint8_t pid) {
        if (h3_mjai_session_reset_game(slot_session(slot), slot, pid) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        if (rung1_searcher) {
            rung1_searcher->clear_ponder_slot(slot);
        }
        if (slot >= slots.size()) {
            slots.resize(static_cast<std::size_t>(slot) + 1U, kUnsetSeat);
        }
        slots[slot] = pid;
    }

    void apply_oorasu_rerank(
        std::span<const StateReq> stv,
        const std::uint32_t* of_base,
        const std::uint8_t* lg_base,
        float* lo_base
    );
    std::uint8_t maybe_rung1_override(
        std::size_t i,
        std::uint32_t slot,
        std::uint8_t fallback_aid,
        const float* lo_base,
        const std::int8_t* ds_base,
        const std::uint32_t* of_base,
        const std::uint8_t* lg_base
    );
    void react_chunk(std::span<const StateReq> stv, bool first_chunk, std::string& out);
    bool handle_line(std::string_view line);
};

MjaiServer::MjaiServer(ServeOptions o)
    : opt(std::move(o)),
      is_v71(v71::is_v71_checkpoint(opt.ckpt_path)),
      h100_fast(is_v71 && !opt.rung1.enabled && mjai_h100_fast_enabled()),
      tok_elems(is_v71 ? kTokElemsV71 : kTokElemsV7),
      max_cand(is_v71 ? kMaxCandV71 : kMaxCandV7),
      h_t16(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * tok_elems)),
      h_t32((!h100_fast && (is_v71 || opt.use_fp32)) ? h_t16.size() : 0U),
      h_ds(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * max_cand * kActStride)),
      h_of(h100_fast ? 0U : static_cast<std::size_t>(opt.max_batch)),
      h_lg(h100_fast ? 0U : static_cast<std::size_t>(opt.max_batch)),
      h_lo(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * max_cand)),
      h_ai(static_cast<std::size_t>(opt.max_batch) * max_cand),
      rng(opt.seed) {
    const auto mb_u = static_cast<std::size_t>(opt.max_batch);
    if (is_v71) {
        if (opt.use_fp8) {
            throw std::invalid_argument("v7.1 mjai-serve requires fp32, tf32, or bf16_sr");
        }
        const char* assets = opt.assets_dir.empty() ? nullptr : opt.assets_dir.c_str();
        if (h100_fast) {
            enc_pool = std::make_unique<MjaiShardEncoderPool>(assets);
            h_ds_scratch.resize(mb_u * max_cand * kActStride);
        } else {
            session.reset(h3_mjai_session_new_v71(assets));
        }
        v71_params = v71::load_v71_checkpoint_new(opt.ckpt_path, opt.v71_prec, nullptr, nullptr);
        v71_runner = std::make_unique<v71::V71PolicyRunner>(32U * 1024U * 1024U, false);
        if (opt.rung1.enabled) {
            std::string tbl_err;
            if (!mahcu::load_tables(opt.assets_dir, rung1_tables, tbl_err)) {
                throw std::runtime_error("mjai-serve rung1 tables load failed: " + tbl_err);
            }
            if (!opt.priv_ckpt.empty()) {
                v71_priv_params =
                    v71::load_v71_checkpoint_new(opt.priv_ckpt, opt.v71_prec, nullptr, nullptr);
            }
            rung1_searcher = std::make_unique<v71::V71Rung1SearchRunner>(
                rung1_tables.view,
                *v71_params,
                v71_priv_params.get(),
                opt.rung1,
                nullptr
            );
            if (v71_params->config().enable_belief_heads) {
                h_b1.resize(mb_u * 34U * 4U);
                h_b2a.resize(mb_u * 3U);
                h_b2b.resize(mb_u * 3U * 34U);
            }
        } else if (opt.oorasu.enabled) {
            oorasu_runner = std::make_unique<v71::V71OorasuPmcpaRunner>(opt.oorasu, opt.max_batch);
            h_oorasu.resize(mb_u);
        }
        if (h100_fast) {
            cuda_check(
                cudaStreamCreateWithFlags(&serve_stream, cudaStreamNonBlocking),
                "mjai h100 stream"
            );
            v71_sh_ws = std::make_unique<v71::V71SharedForwardWorkspace>(
                v71_params->config(),
                opt.max_batch,
                opt.max_batch * v71::kNumActionsV71,
                opt.v71_prec,
                /*support_priv_critic=*/false
            );
            v71_gr_run = std::make_unique<v71::V71RolloutGraphRunner>(/*enable_graphs=*/true);
            h_t16_pin = std::make_unique<PinnedBuffer<std::uint16_t>>(mb_u * tok_elems);
            h_ds_pin = std::make_unique<PinnedBuffer<std::int8_t>>(mb_u * max_cand * kActStride);
            h_of_pin = std::make_unique<PinnedBuffer<std::uint32_t>>(mb_u);
            h_lg_pin = std::make_unique<PinnedBuffer<std::uint8_t>>(mb_u);
            h_lo_pin = std::make_unique<PinnedBuffer<float>>(mb_u * max_cand);
        } else {
            v71_ws = std::make_unique<v71::V71ForwardWorkspace>(
                v71_params->config(),
                opt.max_batch,
                opt.max_batch * v71::kNumActionsV71,
                opt.v71_prec,
                /*prefer_bf16_vbank_inference_in=*/(opt.v71_prec == v71::PrecisionMode::Bf16Sr)
            );
        }
    } else {
        session.reset(h3_mjai_session_new());
        params = load_checkpoint_v2_new(opt.ckpt_path, nullptr, nullptr);
        ws = std::make_unique<PolicyForwardWorkspace>(
            params->config(),
            opt.max_batch,
            opt.max_batch * kMaxActions,
            opt.use_fp32
        );
        runner = std::make_unique<PolicyRunner>(32U * 1024U * 1024U, false, opt.use_fp8);
        if (opt.use_fp32) {
            params->sync_fp32_derived(nullptr);
        }
    }
    if (!session && !enc_pool) {
        throw std::runtime_error("h3_mjai_session_new returned null");
    }
    ArenaPlanner p;
    if (h100_fast) {
        const std::size_t ob = p.reserve<__nv_bfloat16>(mb_u * tok_elems, 256U);
        arena.allocate(p.total_bytes(256U));
        d_tb = arena.at<__nv_bfloat16>(ob);
    } else {
        const std::size_t ot = p.reserve<float>(h_t16.size(), 256U);
        const std::size_t od = p.reserve<std::int8_t>(h_ds.size(), 256U);
        const std::size_t oo = p.reserve<std::uint32_t>(h_of.size(), 64U);
        const std::size_t ol = p.reserve<std::uint8_t>(h_lg.size(), 64U);
        const std::size_t og = p.reserve<float>(h_lo.size(), 256U);
        const std::size_t ob1 = !h_b1.empty() ? p.reserve<float>(h_b1.size(), 64U) : 0U;
        const std::size_t ob2a = !h_b2a.empty() ? p.reserve<float>(h_b2a.size(), 64U) : 0U;
        const std::size_t ob2b = !h_b2b.empty() ? p.reserve<float>(h_b2b.size(), 64U) : 0U;
        arena.allocate(p.total_bytes(256U));
        d_tf = arena.at<float>(ot);
        d_tb = arena.at<__nv_bfloat16>(ot);
        d_ds = arena.at<std::int8_t>(od);
        d_of = arena.at<std::uint32_t>(oo);
        d_lg = arena.at<std::uint8_t>(ol);
        d_lo = arena.at<float>(og);
        if (!h_b1.empty()) {
            d_b1 = arena.at<float>(ob1);
            d_b2a = arena.at<float>(ob2a);
            d_b2b = arena.at<float>(ob2b);
        }
    }
}

void MjaiServer::apply_oorasu_rerank(
    std::span<const StateReq> stv,
    const std::uint32_t* of_base,
    const std::uint8_t* lg_base,
    float* lo_base
) {
    if (!oorasu_runner || !oorasu_runner->enabled()) {
        return;
    }
    const std::size_t n = stv.size();
    for (std::size_t i = 0U; i < n; ++i) {
        H3MjaiOorasuMeta raw{};
        v71::V71OorasuDecisionMeta m{};
        if (lg_base[i] >= 2U &&
            h3_mjai_session_oorasu_meta(slot_session(stv[i].slot), stv[i].slot, &raw) == 0) {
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
        h_oorasu[i] = m;
    }
    (void)oorasu_runner->apply_host_logits(
        std::span<const v71::V71OorasuDecisionMeta>(h_oorasu.data(), n),
        std::span<const std::uint32_t>(of_base, n),
        std::span<const std::uint8_t>(lg_base, n),
        std::span<const std::uint8_t>(h_ai.data(), n * max_cand),
        /*is_action_kind=*/false,
        max_cand,
        lo_base,
        h100_fast ? serve_stream : nullptr
    );
}

std::uint8_t MjaiServer::maybe_rung1_override(
    std::size_t i,
    std::uint32_t slot,
    std::uint8_t fallback_aid,
    const float* lo_base,
    const std::int8_t* ds_base,
    const std::uint32_t* of_base,
    const std::uint8_t* lg_base
) {
    if (!rung1_searcher || lg_base[i] < 2U) {
        return fallback_aid;
    }
    H3MjaiPublicState pub{};
    if (h3_mjai_session_public_state(slot_session(slot), slot, &pub) != 0 || pub.valid == 0U) {
        return fallback_aid;
    }
    const mahcu::State mst = v71::mahcu_state_from_mjai_public(pub, rung1_tables.view);
    const auto dlc = static_cast<std::size_t>(lg_base[i]);
    const auto off = static_cast<std::size_t>(of_base[i]);
    v71::V71PrecomputedRoot pre{};
    pre.lc = static_cast<int>(dlc);
    pre.has_beliefs = (d_b1 != nullptr);
    pre.raw_logits.assign(lo_base + off, lo_base + off + dlc);
    pre.raw_desc.assign(ds_base + off * kActStride, ds_base + (off + dlc) * kActStride);
    if (pre.has_beliefs) {
        std::memcpy(pre.b1.data(), h_b1.data() + i * 34U * 4U, pre.b1.size() * sizeof(float));
        std::memcpy(pre.b2a.data(), h_b2a.data() + i * 3U, pre.b2a.size() * sizeof(float));
        std::memcpy(pre.b2b.data(), h_b2b.data() + i * 3U * 34U, pre.b2b.size() * sizeof(float));
    }
    const std::uint64_t tseed = opt.seed ^ ((++rung1_turn_seq) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(slot) << 32U);
    const int chosen = rung1_searcher->select_action_precomputed(mst, pre, tseed, nullptr, slot);
    for (std::size_t k = 0U; k < dlc; ++k) {
        if (std::cmp_equal(h_ai[i * max_cand + k], chosen)) {
            return static_cast<std::uint8_t>(chosen);
        }
    }
    return fallback_aid;
}

void MjaiServer::react_chunk(std::span<const StateReq> stv, bool first_chunk, std::string& out) {
    const std::size_t n = stv.size();
    const bool need_f32 = (!h100_fast && (is_v71 || opt.use_fp32));
    std::uint16_t* const t16_base = h100_fast ? h_t16_pin->data() : h_t16.data();
    std::int8_t* const ds_base = h100_fast ? h_ds_pin->data() : h_ds.data();
    std::uint32_t* const of_base = h100_fast ? h_of_pin->data() : h_of.data();
    std::uint8_t* const lg_base = h100_fast ? h_lg_pin->data() : h_lg.data();
    float* const lo_base = h100_fast ? h_lo_pin->data() : h_lo.data();

    for (std::size_t i = 0U; i < n; ++i) {
        const StateReq& st = stv[i];
        if (st.slot == kUnsetSlot || st.player_id >= 4U) {
            throw std::runtime_error("react_batch state missing slot or player_id");
        }
        if (st.slot >= slots.size() || slots[st.slot] != st.player_id) {
            reset_slot(st.slot, st.player_id);
        }
    }

    std::size_t rows = 0U;
    if (enc_pool && n >= 4U) {
        enc_pool->encode_parallel(
            stv,
            t16_base,
            h_ds_scratch.data(),
            lg_base,
            h_ai.data(),
            tok_elems,
            max_cand
        );
        for (std::size_t i = 0U; i < n; ++i) {
            const auto lc = static_cast<std::size_t>(lg_base[i]);
            of_base[i] = static_cast<std::uint32_t>(rows);
            std::memcpy(
                ds_base + rows * kActStride,
                h_ds_scratch.data() + i * max_cand * kActStride,
                lc * kActStride
            );
            rows += lc;
        }
    } else {
        for (std::size_t i = 0U; i < n; ++i) {
            const StateReq& st = stv[i];
            std::uint8_t lc = 0U;
            auto* tb = t16_base + i * tok_elems;
            auto* ds = ds_base + rows * kActStride;
            auto* ai = h_ai.data() + i * max_cand;
            const std::string& e = st.ev;
            const int rc = h3_mjai_session_encode(
                slot_session(st.slot),
                st.slot,
                e.data(),
                e.size(),
                tb,
                ds,
                max_cand,
                &lc,
                ai
            );
            if (rc != 0 || lc == 0U || static_cast<std::size_t>(lc) > max_cand) {
                throw std::runtime_error(rc != 0 ? h3_bc_last_error() : "invalid legal_count");
            }
            of_base[i] = static_cast<std::uint32_t>(rows);
            lg_base[i] = lc;
            rows += static_cast<std::size_t>(lc);
            if (need_f32) {
                float* tf = h_t32.data() + i * tok_elems;
                for (std::size_t k = 0U; k < tok_elems; ++k) {
                    tf[k] = std::bit_cast<float>(static_cast<std::uint32_t>(tb[k]) << 16U);
                }
            }
        }
    }
    const int bi = static_cast<int>(n);
    const int ri = static_cast<int>(rows);
    if (h100_fast) {
        h2d(d_tb, t16_base, n * tok_elems, serve_stream);
        h2d(v71_sh_ws->stage_desc_i8(), ds_base, rows * kActStride, serve_stream);
        h2d(v71_sh_ws->stage_offsets(), of_base, n, serve_stream);
        h2d(v71_sh_ws->stage_legal_count(), lg_base, n, serve_stream);
        v71::kernels::launch_v71_cast_bf16_to_f32(
            d_tb,
            v71_sh_ws->stage_tokens_f32(),
            n * tok_elems,
            serve_stream
        );
        v71::V71ForwardInputs fin{};
        fin.tokens_f32 = v71_sh_ws->stage_tokens_f32();
        fin.desc_i8 = v71_sh_ws->stage_desc_i8();
        fin.offsets = v71_sh_ws->stage_offsets();
        fin.legal_count = v71_sh_ws->stage_legal_count();
        fin.batch = bi;
        fin.total_cands = ri;
        fin.cand_cap = ri;
        fin.expect_backward = false;
        v71::V71ForwardOutputs fout{};
        fout.logits_out = v71_sh_ws->stage_logits_out();
        v71_gr_run->forward(*v71_runner, *v71_params, *v71_sh_ws, fin, fout, serve_stream);
        cuda_check(
            cudaMemcpyAsync(
                lo_base,
                v71_sh_ws->stage_logits_out(),
                rows * sizeof(float),
                cudaMemcpyDeviceToHost,
                serve_stream
            ),
            "mjai H100 D2H"
        );
        cuda_check(cudaStreamSynchronize(serve_stream), "mjai H100 sync");
    } else {
        cudaStream_t s = nullptr;
        h2d(d_ds, ds_base, rows * kActStride, s);
        h2d(d_of, of_base, n, s);
        h2d(d_lg, lg_base, n, s);
        if (is_v71) {
            h2d(d_tf, h_t32.data(), n * tok_elems, s);
            v71::V71ForwardInputs fin{};
            fin.tokens_f32 = d_tf;
            fin.desc_i8 = d_ds;
            fin.offsets = d_of;
            fin.legal_count = d_lg;
            fin.batch = bi;
            fin.total_cands = ri;
            fin.cand_cap = ri;
            fin.expect_backward = false;
            fin.run_critic = false;
            v71::V71ForwardOutputs fout{};
            fout.logits_out = d_lo;
            fout.b1_logits_out = d_b1;
            fout.b2a_logits_out = d_b2a;
            fout.b2b_logits_out = d_b2b;
            v71_runner->forward(*v71_params, *v71_ws, fin, fout, s);
        } else if (opt.use_fp32) {
            h2d(d_tf, h_t32.data(), n * tok_elems, s);
            runner->forward_ragged_fp32(
                *params,
                *ws,
                d_tf,
                d_ds,
                d_of,
                d_lg,
                bi,
                ri,
                d_lo,
                nullptr,
                s
            );
        } else {
            h2d(d_tb, t16_base, n * tok_elems, s);
            runner->forward_ragged_bf16(
                *params,
                *ws,
                d_tb,
                d_ds,
                d_of,
                d_lg,
                bi,
                ri,
                d_lo,
                nullptr,
                s
            );
        }
        cuda_check(cudaMemcpy(lo_base, d_lo, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        if (d_b1 != nullptr) {
            cuda_check(
                cudaMemcpy(h_b1.data(), d_b1, n * 34U * 4U * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H b1"
            );
            cuda_check(
                cudaMemcpy(h_b2a.data(), d_b2a, n * 3U * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H b2a"
            );
            cuda_check(
                cudaMemcpy(
                    h_b2b.data(),
                    d_b2b,
                    n * 3U * 34U * sizeof(float),
                    cudaMemcpyDeviceToHost
                ),
                "D2H b2b"
            );
        }
    }
    apply_oorasu_rerank(stv, of_base, lg_base, lo_base);
    std::array<char, 256U> buf{};
    for (std::size_t i = 0U; i < n; ++i) {
        const auto pick = pick_action(lo_base + of_base[i], lg_base[i], opt, rng);
        const std::uint8_t aid = maybe_rung1_override(
            i,
            stv[i].slot,
            h_ai[i * max_cand + pick],
            lo_base,
            ds_base,
            of_base,
            lg_base
        );
        std::size_t len = 0U;
        if (h3_mjai_session_format_action(
                slot_session(stv[i].slot),
                stv[i].slot,
                aid,
                buf.data(),
                256U,
                &len
            ) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        out +=
            ((!first_chunk || i > 0U) ? "," : "") + json_escape(std::string_view(buf.data(), len));
    }
}

bool MjaiServer::handle_line(std::string_view line) {
    JsonCursor c{line, 0U};
    std::string op;
    std::uint32_t slot = kUnsetSlot;
    std::uint8_t pid = kUnsetSeat;
    std::string ev;
    int mcmc_steps = 8;
    std::vector<std::uint8_t> pids;
    std::vector<StateReq> states;
    c.list('{', '}', [&] {
        const std::string k = c.str();
        c.expect(':');
        if (k == "op") {
            op = c.str();
        } else if (k == "index" || k == "slot" || k == "game_index") {
            slot = static_cast<std::uint32_t>(c.u64(kMaxSlot));
        } else if (k == "player_id") {
            pid = static_cast<std::uint8_t>(c.u64(3ULL));
        } else if (k == "events" || k == "events_delta") {
            c.ws();
            ev = (c.pos < c.sv.size() && c.sv[c.pos] == '"') ? c.str() : std::string(c.skip_val());
        } else if (k == "mcmc_steps") {
            mcmc_steps = static_cast<int>(c.u64(64ULL));
        } else if (k == "player_ids") {
            c.list('[', ']', [&] {
                pids.push_back(static_cast<std::uint8_t>(c.u64(3ULL)));
            });
        } else if (k == "states") {
            c.list('[', ']', [&] {
                states.push_back(parse_state(c));
            });
        } else {
            (void)c.skip_val();
        }
    });
    if (op == "quit") {
        return false;
    }
    if (op == "feed" || op == "ponder") {
        if (slot == kUnsetSlot) {
            throw std::runtime_error(op + " requires slot/index");
        }
        if (pid < 4U && (slot >= slots.size() || slots[slot] != pid)) {
            reset_slot(slot, pid);
        }
        if (!ev.empty() &&
            h3_mjai_session_feed(slot_session(slot), slot, ev.data(), ev.size()) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        int sweeps = 0;
        if (op == "ponder" && rung1_searcher) {
            H3MjaiPublicState pub{};
            if (h3_mjai_session_public_state(slot_session(slot), slot, &pub) == 0 &&
                pub.valid != 0U) {
                const mahcu::State mst = v71::mahcu_state_from_mjai_public(pub, rung1_tables.view);
                const std::uint64_t pseed = opt.seed ^
                    ((++rung1_turn_seq) * 0xBF58476D1CE4E5B9ULL) ^
                    (static_cast<std::uint64_t>(slot) << 32U);
                sweeps = rung1_searcher->ponder_step(slot, mst, mcmc_steps, pseed);
            }
        }
        write_line(R"({"ok":true,"sweeps":)" + std::to_string(sweeps) + "}");
        return true;
    }
    if (op == "react_batch") {
        std::string reply = R"({"reactions":[)";
        const auto mb = static_cast<std::size_t>(opt.max_batch);
        for (std::size_t off = 0U; off < states.size(); off += mb) {
            const auto span = std::span(states).subspan(off, std::min(mb, states.size() - off));
            react_chunk(span, off == 0U, reply);
        }
        write_line(reply + "]}");
        return true;
    }
    if (op == "set_player_ids") {
        slots.assign(pids.size(), kUnsetSeat);
        for (std::size_t i = 0U; i < pids.size(); ++i) {
            reset_slot(static_cast<std::uint32_t>(i), pids[i]);
        }
    } else if (op == "start_game" || op == "end_game") {
        if (slot == kUnsetSlot) {
            throw std::runtime_error(op + " requires slot/index");
        }
        if (pid == kUnsetSeat && static_cast<std::size_t>(slot) < slots.size()) {
            pid = slots[static_cast<std::size_t>(slot)];
        }
        if (pid < 4U) {
            reset_slot(slot, pid);
        }
    } else if (op != "end_kyoku") {
        throw std::runtime_error("unknown mjai-serve op: " + op);
    }
    write_line("{\"ok\":true}");
    return true;
}

#endif

}  // namespace

int cmd_mjai_serve(const std::vector<std::string>& args) {
#ifndef HYDRA3_HAS_BC_RUST
    (void)parse_serve_options(args);
    throw std::runtime_error("hydra3 mjai-serve requires HYDRA3_HAS_BC_RUST");
#else
    MjaiServer srv(parse_serve_options(args));
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            if (!srv.handle_line(line)) {
                return 0;
            }
        } catch (const std::exception& ex) {
            write_line("{\"error\":" + json_escape(ex.what()) + "}");
            return 1;
        }
    }
    return 0;
#endif
}

}  // namespace hydra3::cli
