#include <cuda_runtime.h>

#include <bit>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <numbers>
#include <numeric>
#include <print>
#include <random>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"
#include "hydra3/v71/vrpo_trainer.hpp"
#include "v71_ppo_graph_h100.hpp"

namespace hydra3::v71 {

namespace ddp_detail {
void launch_v71_adamw_momentum_snr_accum(
    const float* m,
    const float* v,
    std::size_t numel,
    double* out_sum2,
    cudaStream_t stream
);
}  // namespace ddp_detail

namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}  // namespace detail

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Path = std::filesystem::path;
using VF = std::vector<float>;
using PP = V71PolicyParams;
using OS = V71OptimState;
using CM = V71CheckpointMeta;
using CR = V71PpoCompanionRefs;
using std::tie;
using std::tuple;
constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;
constexpr sz kTokB = kPackedTokenBytesV71;
constexpr sz kPrivD = static_cast<sz>(kPrivFeatDim);
constexpr sz kTokE = static_cast<sz>(kTokenCount) * static_cast<sz>(kTokenWidth);

void cp(void* d, const void* s, sz n, cudaMemcpyKind k, cudaStream_t st) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, s, n, k, st), "v71 critic memcpy");
    }
}

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    sz cap = 0U;

    PinnedBuf() = default;

    ~PinnedBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }

    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&&) = delete;
    PinnedBuf& operator=(PinnedBuf&&) = delete;

    void ensure(sz n) {
        if (n <= cap) {
            return;
        }
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0U;
        }
        cuda_check(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault), "critic pinned alloc");
        cap = n;
    }
};

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = true;

    explicit StreamSyncGuard(cudaStream_t s) noexcept : stream(s) {}

    ~StreamSyncGuard() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

template <class... Ts>
void rp(ArenaPlanner& p, GpuArena& a, sz n, bool ok, Ts*&... qs) {
    if (n > 0U) {
        ((qs = ok ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

Path comp_path(const Path& base, std::string_view suf) {
    return base.parent_path() / (base.stem().string() + std::string(suf));
}

struct CriticGpuStage {
    GpuArena arena;
    int cap_pb = 0;
    int cap_hlb = 0;
    int cap_ga = 0;
    u32* seq_idx = nullptr;
    u32* sample_keys = nullptr;
    u8* ptok = nullptr;
    // 0=tok, 1=priv, 2=ret, 3=qp4, 4=sd, 5=wt, 6=dv4, 7=dhl, 8=met, 9=hll, 10=met_stage
    std::array<float*, 11> f{};
    PinnedBuf<float> h_met_pin;
    PinnedBuf<u32> h_nf_pin;
    PinnedBuf<u32> h_keys_pin;

    void ensure(int pb, int hl_bins, int ga, bool need_keys, cudaStream_t s) {
        const int hlb = std::max(1, hl_bins);
        const int gaa = std::max(1, ga);
        const bool need_alloc = (pb > cap_pb) || (hlb > cap_hlb) || (gaa > cap_ga) ||
            (need_keys && sample_keys == nullptr);
        if (need_alloc) {
            cap_pb = std::max(cap_pb, pb);
            cap_hlb = std::max(cap_hlb, hlb);
            cap_ga = std::max(cap_ga, gaa);
            const auto pbu = static_cast<sz>(cap_pb);
            const auto hbu = static_cast<sz>(cap_hlb);
            const auto gau = static_cast<sz>(cap_ga);
            for (bool ok : {false, true}) {
                ArenaPlanner ap;
                rp(ap, arena, pbu, ok, seq_idx, f[4], f[5]);
                rp(ap, arena, gau * pbu, ok, sample_keys);
                rp(ap, arena, pbu * kTokB, ok, ptok);
                rp(ap, arena, pbu * kTokE, ok, f[0]);
                rp(ap, arena, pbu * kPrivD, ok, f[1]);
                rp(ap, arena, pbu * 4U, ok, f[2], f[3], f[6]);
                rp(ap, arena, pbu * hbu, ok, f[7]);
                rp(ap, arena, static_cast<sz>(kRlLossMetricCount), ok, f[8]);
                rp(ap, arena, 1U, ok, f[9]);
                rp(ap, arena, gau * 3U, ok, f[10]);
                if (!ok) {
                    arena.allocate(ap.total_bytes(256U));
                    arena.zero_async(s);
                }
            }
            std::vector<u32> idx(pbu);
            std::ranges::iota(idx, 0U);
            const StreamSyncGuard idx_sync(s);
            cp(seq_idx, idx.data(), pbu * 4U, kH2D, s);
        }
        h_met_pin.ensure(static_cast<sz>(gaa) * 3U + 1U);
        h_nf_pin.ensure(1U);
        if (need_keys) {
            h_keys_pin.ensure(static_cast<sz>(gaa) * static_cast<sz>(pb));
        }
    }
};

struct GpuCriticSlice {
    GpuArena arena;
    u32 cap = 0U;
    u32 count = 0U;
    u8* ptok = nullptr;
    float* priv = nullptr;
    float* ret4 = nullptr;
    float* qp4 = nullptr;
    float* sd = nullptr;
    float* wt = nullptr;

    void ensure(u32 n, cudaStream_t s) {
        if (n <= cap) {
            return;
        }
        const auto nu = static_cast<sz>(n);
        for (bool ok : {false, true}) {
            ArenaPlanner ap;
            rp(ap, arena, nu * kTokB, ok, ptok);
            rp(ap, arena, nu * kPrivD, ok, priv);
            rp(ap, arena, nu * 4U, ok, ret4, qp4);
            rp(ap, arena, nu, ok, sd, wt);
            if (!ok) {
                arena.allocate(ap.total_bytes(256U));
                arena.zero_async(s);
            }
        }
        cap = n;
    }
};

void fill_gpu_sample_keys(
    const std::deque<sz>& order,
    const std::vector<GpuCriticSlice>& pool,
    sz tot,
    int pb,
    std::mt19937_64& rng,
    u32* dst_keys
) {
    const auto cur_k = static_cast<u32>(order.size() - 1U);
    const sz cn = static_cast<sz>(pool[order.back()].count);
    const sz on = (order.size() > 1U && tot > cn) ? (tot - cn) : 0U;
    const int nc = (on > 0U) ? ((pb + 1) / 2) : pb;
    std::uniform_int_distribution<sz> dc(0U, cn - 1U);
    for (int i = 0; i < nc; ++i) {
        dst_keys[i] = (cur_k << 29U) | static_cast<u32>(dc(rng));
    }
    if (nc < pb && on > 0U) {
        std::uniform_int_distribution<sz> od(0U, on - 1U);
        for (int i = nc; i < pb; ++i) {
            sz r = od(rng);
            for (sz k = 0U; k + 1U < order.size(); ++k) {
                const sz c = static_cast<sz>(pool[order[k]].count);
                if (r < c) {
                    dst_keys[i] = (static_cast<u32>(k) << 29U) | static_cast<u32>(r);
                    break;
                }
                r -= c;
            }
        }
    }
}

struct CriticBatch {
    std::vector<u8> ptok;
    std::array<VF, 5> v;  // 0=priv, 1=ret, 2=qp, 3=sd, 4=wt

    explicit CriticBatch(sz n)
        : ptok(n * kTokB), v{VF(n * kPrivD), VF(n * 4U), VF(n * 4U), VF(n), VF(n)} {}

    void put(int di_i, const V71CriticGenSlice& src, sz si) noexcept {
        const auto di = static_cast<sz>(di_i);
        std::memcpy(ptok.data() + di * kTokB, src.packed_tok.data() + si * kTokB, kTokB);
        std::memcpy(v[0].data() + di * kPrivD, src.priv_f32.data() + si * kPrivD, kPrivD * 4U);
        std::memcpy(v[1].data() + di * 4U, src.ret_v4.data() + si * 4U, 16U);
        std::memcpy(v[2].data() + di * 4U, src.kyoku_start_p4.data() + si * 4U, 16U);
        tie(v[3][di], v[4][di]) = tuple{src.score_delta[si], src.weight[si]};
    }

    void sample(const std::deque<V71CriticGenSlice>& sl, sz tot, int pb, std::mt19937_64& rng) {
        const V71CriticGenSlice& cur = sl.back();
        const sz cn = static_cast<sz>(cur.count);
        const sz on = (sl.size() > 1U && tot > cn) ? (tot - cn) : 0U;
        const int nc = (on > 0U) ? ((pb + 1) / 2) : pb;
        std::uniform_int_distribution<sz> dc(0U, cn - 1U);
        for (int i = 0; i < nc; ++i) {
            put(i, cur, dc(rng));
        }
        if (nc < pb && on > 0U) {
            std::uniform_int_distribution<sz> od(0U, on - 1U);
            for (int i = nc; i < pb; ++i) {
                sz r = od(rng);
                for (sz k = 0U; k + 1U < sl.size(); ++k) {
                    const sz c = static_cast<sz>(sl[k].count);
                    if (r < c) {
                        put(i, sl[k], r);
                        break;
                    }
                    r -= c;
                }
            }
        }
    }
};

V71OptimConfig critic_opt_cfg(const V71PpoOptions& o, u64 dg, u64 tg, u64 gs, int ga, bool& det) {
    V71OptimConfig oc{};
    tie(oc.kind, oc.beta1, oc.beta2, oc.weight_decay, oc.max_grad_norm) =
        tuple{OptimizerKind::CautiousAdamW, o.beta1, o.critic_beta2, o.critic_wd, o.max_grad_norm};
    tie(oc.grad_accum, oc.lr_scorer, oc.sr_seed) =
        tuple{ga, 0.0F, derive_seed(gs, "v71/critic/sr", dg)};
    const auto cwg = static_cast<u64>(std::max(0, o.critic_warmup_gens));
    det = (dg < cwg);
    if (det) {
        tie(oc.lr_enc, oc.lr_critic) = tuple{0.0F, 3.0e-4F};
    } else if (cwg > 0U && dg == cwg) {
        tie(oc.lr_enc, oc.lr_critic) = tuple{1.5e-4F * 0.30F, 1.5e-4F};
    } else {
        const u64 ds = (cwg > 0U) ? (cwg + 1U) : 0U;
        const u64 dt = (tg > ds) ? (tg - ds) : 1U;
        const auto d0 = static_cast<double>(dg - ds);
        const double pr = (dt <= 1U) ? 0.0 : std::min(1.0, d0 / static_cast<double>(dt - 1U));
        const auto cw = static_cast<float>(0.5 * (1.0 + std::cos(std::numbers::pi * pr)));
        const float clr = o.critic_min_lr + (o.critic_lr - o.critic_min_lr) * cw;
        tie(oc.lr_enc, oc.lr_critic) = tuple{clr * 0.5F, clr};
    }
    return oc;
}

std::string_view json_scope(std::string_view s, std::string_view qk, char op, char cl) noexcept {
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    if (const sz st = (col == std::string_view::npos) ? col : s.find(op, col + 1U);
        st != std::string_view::npos) {
        int d = 0;
        for (sz i = st; i < s.size(); ++i) {
            d += (s[i] == op) ? 1 : ((s[i] == cl) ? -1 : 0);
            if (d == 0) {
                return s.substr(st + 1U, i - st - 1U);
            }
        }
    }
    return {};
}

template <typename T>
void json_num(std::string_view s, std::string_view qk, T& out) noexcept {
    const sz k = s.find(qk);
    const sz col = (k == std::string_view::npos) ? k : s.find(':', k + qk.size());
    if (const sz st =
            (col == std::string_view::npos) ? col : s.find_first_not_of(" \t\n\r", col + 1U);
        st != std::string_view::npos) {
        T v{};
        const auto [p, ec] = std::from_chars(s.data() + st, s.data() + s.size(), v);
        const bool fin = std::is_floating_point_v<T> ? std::isfinite(static_cast<double>(v)) : true;
        out = (ec == std::errc{} && p != s.data() + st && fin) ? v : out;
    }
}

void write_rl_json(const Path& p, const V71CrnEmaState* crn, const V71AdaptiveEntropyState* ent) {
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    auto fn = [](auto v, decltype(v) fb = {}) noexcept {
        return std::isfinite(v) ? v : fb;
    };
    auto fch = [&](const V71CrnEmaChannel* cp0) {
        const V71CrnEmaChannel c = (cp0 != nullptr) ? *cp0 : V71CrnEmaChannel{};
        constexpr std::string_view kF =
            R"({{"c_ema":{:.12g},"v1_ema":{:.12g},"v12_ema":{:.12g},"mu_ema":{:.12g},"updates":{}}})";
        return std::format(kF, fn(c.c_ema), fn(c.v1_ema), fn(c.v12_ema), fn(c.mu_ema), c.updates);
    };
    const std::array<float, 4> a =
        (ent != nullptr) ? ent->alpha : std::array<float, 4>{0.0008F, 0.0012F, 0.0015F, 0.0010F};
    constexpr std::string_view kJ =
        R"({{"version":1,"crn_sp":{},"crn_lg":{},"ent_alpha":[{:.9g},{:.9g},{:.9g},{:.9g}]}})";
    const std::string sp_s = fch(crn != nullptr ? &crn->sp : nullptr);
    const std::string lg_s = fch(crn != nullptr ? &crn->lg : nullptr);
    const float a0 = fn(a[0], 8e-4F);
    const float a1 = fn(a[1], 12e-4F);
    const float a2 = fn(a[2], 15e-4F);
    const std::string body = std::format(kJ, sp_s, lg_s, a0, a1, a2, fn(a[3], 1e-3F));
    const Path tmp = p.string() + ".tmp";
    if (std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        !ofs.is_open() || !(ofs << body << '\n') || !ofs.flush().good()) {
        throw std::runtime_error("failed to write " + tmp.string());
    }
    std::filesystem::rename(tmp, p);
}

void read_rl_json(const Path& p, V71CrnEmaState* crn, V71AdaptiveEntropyState* ent) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string body = oss.str();
    auto rd_ch = [&](std::string_view qk, V71CrnEmaChannel& ch) {
        if (const std::string_view sub = json_scope(body, qk, '{', '}'); !sub.empty()) {
            json_num(sub, "\"c_ema\"", ch.c_ema);
            json_num(sub, "\"v1_ema\"", ch.v1_ema);
            json_num(sub, "\"v12_ema\"", ch.v12_ema);
            json_num(sub, "\"mu_ema\"", ch.mu_ema);
            json_num(sub, "\"updates\"", ch.updates);
        }
    };
    if (crn != nullptr) {
        rd_ch("\"crn_sp\"", crn->sp);
        rd_ch("\"crn_lg\"", crn->lg);
    }
    if (ent != nullptr) {
        std::string_view arr = json_scope(body, "\"ent_alpha\"", '[', ']');
        for (sz c = 0U; c < 4U; ++c) {
            const sz st = arr.find_first_not_of(" \t\n\r,");
            if (st == std::string_view::npos) {
                break;
            }
            arr.remove_prefix(st);
            double v = 0.0;
            const auto [ep, ec] = std::from_chars(arr.data(), arr.data() + arr.size(), v);
            if (ec != std::errc{} || ep == arr.data()) {
                break;
            }
            ent->alpha[c] = (std::isfinite(v) && v > 0.0) ? static_cast<float>(v) : ent->alpha[c];
            arr.remove_prefix(static_cast<sz>(ep - arr.data()));
        }
    }
}

struct CriticStepGraphKey {
    int stage = -1;  // -1 = full step, -2 = split prefix [0..ga-2], 0..6 = split stage k
    int pb = 0;
    int ga = 0;
    int hlb = 0;
    int prec = 0;
    bool det = false;
    bool uhl = false;
    bool ddp_no_scale = false;
    u32 w_hl21_bits = 0U;
    u32 lambda_sp_bits = 0U;
    sz num_slices = 0U;
    std::array<const void*, static_cast<sz>(kernels::kMaxGpuCriticSlices) * 6U> slice_ptrs{};
    std::array<const void*, 8U> ptrs{};

    [[nodiscard]] bool operator==(const CriticStepGraphKey&) const noexcept = default;
};

[[nodiscard]] CriticStepGraphKey make_critic_step_graph_key(
    int stage,
    int pb,
    int ga,
    int hlb,
    const PP& priv_params,
    const OS& priv_opt,
    const V71TrainWorkspace& shared_tws,
    const CriticGpuStage& g,
    const kernels::V71CriticFifoSliceTable& slice_tbl,
    sz num_slices,
    const V71RlPhaseValues& ph,
    bool det,
    bool uhl,
    bool is_ddp,
    cudaStream_t stream
) noexcept {
    CriticStepGraphKey gkey{};
    gkey.stage = stage;
    gkey.pb = pb;
    gkey.ga = ga;
    gkey.hlb = hlb;
    gkey.prec = static_cast<int>(priv_params.precision());
    gkey.det = det;
    gkey.uhl = uhl;
    gkey.ddp_no_scale = is_ddp;
    gkey.w_hl21_bits = std::bit_cast<u32>(ph.w_hl21);
    gkey.lambda_sp_bits = std::bit_cast<u32>(ph.lambda_sp);
    gkey.num_slices = num_slices;
    for (sz k = 0U; k < num_slices; ++k) {
        gkey.slice_ptrs[k * 6U + 0U] = slice_tbl.packed_tok[k];
        gkey.slice_ptrs[k * 6U + 1U] = slice_tbl.priv_f32[k];
        gkey.slice_ptrs[k * 6U + 2U] = slice_tbl.ret_v4[k];
        gkey.slice_ptrs[k * 6U + 3U] = slice_tbl.kyoku_start_p4[k];
        gkey.slice_ptrs[k * 6U + 4U] = slice_tbl.score_delta[k];
        gkey.slice_ptrs[k * 6U + 5U] = slice_tbl.weight[k];
    }
    gkey.ptrs = {
        priv_params.f32_base(),
        priv_params.bf16_base(),
        priv_opt.grad_base(),
        &shared_tws,
        g.sample_keys,
        g.f[0],
        g.f[10],
        stream,
    };
    return gkey;
}

struct CriticStepExecCtx {
    int pb = 0;
    int ga = 0;
    int hlb = 0;
    bool use_gpu = false;
    bool det = false;
    bool uhl = false;
    bool is_ddp = false;
    bool use_h100_graph = false;
    bool has_split_hook = false;
    bool use_split_bwd = false;
    bool last_dw_ov = false;
    sz tot = 0U;
    sz nel = 0U;
    sz met_floats = 0U;
    float w_hl21 = 0.0F;
    const std::deque<V71CriticGenSlice>* slices = nullptr;
    CriticBatch* hb = nullptr;
    std::mt19937_64* rng = nullptr;
    CriticGpuStage* g = nullptr;
    const kernels::V71CriticFifoSliceTable* slice_tbl = nullptr;
    kernels::V71MbGatherViews gbv{};
    kernels::V71RlLossConfig lc{};
    kernels::V71RlLossViews lv{};
    const PP* priv_params = nullptr;
    OS* priv_opt = nullptr;
    V71PolicyTrainer* trainer = nullptr;
    V71TrainWorkspace* shared_tws = nullptr;
    const V71CriticDdpHook* ddp_hook = nullptr;
    cudaStream_t stream = nullptr;
    CriticStepGraphKey base_gkey{};
    ppo_detail::H100MicroGraphCache<CriticStepGraphKey, 32U>* step_graphs = nullptr;
};

[[nodiscard]] bool can_critic_last_dw_overwrite(
    const PP& priv_params,
    const V71TrainWorkspace& shared_tws,
    int ga,
    bool is_h100,
    bool det
) noexcept {
    const V71ModelConfig& pcfg = priv_params.config();
    return (ga == 1) && is_h100 && !det && (priv_params.precision() == PrecisionMode::Bf16Sr) &&
        (shared_tws.h100_enc_strip_active == 0) && ((pcfg.width % 8) == 0) &&
        ((pcfg.ff % 8) == 0) && (pcfg.head_dim() == 64) && (shared_tws.v_bank_bf16 != nullptr) &&
        (shared_tws.dy_sub_bank_bf16 != nullptr) && !shared_tws.blocks.empty() &&
        (shared_tws.blocks[0].ln_attn_bf16 != nullptr) &&
        (shared_tws.enc_pre_final_bf16 != nullptr) && (shared_tws.dx_tmp0_bf16 != nullptr) &&
        (shared_tws.blocks[0].x_attn_in_bf16 != nullptr) &&
        (shared_tws.blocks[0].x_ff_in_bf16 != nullptr) &&
        (shared_tws.blocks[0].qgkv_bf16 != nullptr);
}

void run_critic_mb_fwd_loss(
    const CriticStepExecCtx& c,
    int a,
    V71ForwardInputs& fi,
    V71BackwardGrads& bg
) {
    CriticGpuStage& g = *c.g;
    const auto pbu = static_cast<sz>(c.pb);
    if (a == 0) {
        cuda_check(cudaMemsetAsync(g.f[10], 0, c.met_floats * 4U, c.stream), "critic zero met");
    }
    const auto au = static_cast<sz>(a) * 3U;
    if (c.use_gpu) {
        const kernels::V71CriticFifoGatherViews gv{
            g.sample_keys + static_cast<sz>(a) * pbu,
            g.f[0],
            g.f[1],
            g.f[2],
            g.f[3],
            g.f[4],
            g.f[5]
        };
        kernels::launch_v71_critic_fifo_gather(*c.slice_tbl, gv, c.pb, c.stream);
    } else {
        c.hb->sample(*c.slices, c.tot, c.pb, *c.rng);
        cp(g.ptok, c.hb->ptok.data(), pbu * kTokB, kH2D, c.stream);
        const std::array<sz, 5> nb{pbu * kPrivD * 4U, pbu * 16U, pbu * 16U, pbu * 4U, pbu * 4U};
        for (sz k = 0U; k < 5U; ++k) {
            cp(g.f[k + 1U], c.hb->v[k].data(), nb[k], kH2D, c.stream);
        }
        kernels::launch_v71_gather_unpack_mb({c.pb, 0}, c.gbv, c.stream);
    }
    fi = V71ForwardInputs{g.f[0], nullptr, nullptr, nullptr, g.f[1], c.pb, 0, 0};
    fi.run_critic = true;
    fi.run_value_hl = c.uhl;
    fi.run_belief_b12 = false;
    fi.run_belief_b3 = false;
    c.trainer->forward(*c.priv_params, *c.shared_tws, fi, c.stream);
    kernels::launch_v71_rl_dapo_cispo_kl_loss(c.lc, c.lv, c.stream);
    cp(g.f[10] + au, g.f[8] + kRlMetValLoss, 4U, kD2D, c.stream);
    cp(g.f[10] + au + 1U, g.f[8] + kRlMetCriticWeight, 4U, kD2D, c.stream);
    if (c.uhl) {
        cuda_check(cudaMemsetAsync(g.f[9], 0, 4U, c.stream), "critic zero hl");
        const kernels::HlGaussV71Config hc{c.pb, c.hlb, -1.0F, 1.0F, 0.075F, c.w_hl21};
        using HV = kernels::HlGaussV71Views;
        const HV hv{c.shared_tws->value_hl, g.f[4], g.f[5], g.f[7], g.f[9], nullptr};
        kernels::launch_v71_hl_gauss_loss_bwd(hc, hv, c.stream);
        cp(g.f[10] + au + 2U, g.f[9], 4U, kD2D, c.stream);
    }
    bg = V71BackwardGrads{};
    tie(bg.d_value_4c, bg.d_value_hl, bg.detach_critic_enc, bg.zero_grad_first) =
        tuple{g.f[6], c.uhl ? g.f[7] : nullptr, c.det, a == 0};
}

void run_critic_step_bwd_and_ar(const CriticStepExecCtx& c) {
    auto stage_gkey = [&](int stage) noexcept {
        CriticStepGraphKey k = c.base_gkey;
        k.stage = stage;
        return k;
    };
    if (c.use_split_bwd) {
        if (c.ga > 1) {
            auto run_prefix = [&] {
                for (int a = 0; a + 1 < c.ga; ++a) {
                    V71ForwardInputs fi{};
                    V71BackwardGrads bg{};
                    run_critic_mb_fwd_loss(c, a, fi, bg);
                    c.trainer
                        ->backward(*c.priv_params, *c.shared_tws, *c.priv_opt, fi, bg, c.stream);
                }
            };
            if (c.use_h100_graph) {
                c.step_graphs->run(stage_gkey(-2), c.stream, run_prefix);
            } else {
                run_prefix();
            }
        }
        const int last_a = c.ga - 1;
        auto run_s0 = [&] {
            V71ForwardInputs fi{};
            V71BackwardGrads bg{};
            run_critic_mb_fwd_loss(c, last_a, fi, bg);
            (void)c.trainer
                ->backward_heads(*c.priv_params, *c.shared_tws, *c.priv_opt, fi, bg, c.stream);
        };
        if (c.use_h100_graph) {
            c.step_graphs->run(stage_gkey(0), c.stream, run_s0);
        } else {
            run_s0();
        }
        cuda_check(cudaEventRecord(c.ddp_hook->ev_stage[0], c.stream), "critic split rec s0");
        V71ForwardInputs fi_last{c.g->f[0], nullptr, nullptr, nullptr, c.g->f[1], c.pb, 0, 0};
        fi_last.run_critic = true;
        fi_last.run_value_hl = c.uhl;
        const V71DdpStagePlan& plan = *c.ddp_hook->stage_plan;
        for (int k = 1; k < plan.num_stages; ++k) {
            const V71EncBwdRange rng_k = plan.enc_ranges[static_cast<sz>(k - 1)];
            auto run_sk = [&] {
                c.shared_tws->h100_dw_overwrite_active = c.last_dw_ov;
                c.trainer->backward_encoder_range(
                    *c.priv_params,
                    *c.shared_tws,
                    *c.priv_opt,
                    fi_last,
                    rng_k,
                    c.stream
                );
            };
            if (c.use_h100_graph) {
                c.step_graphs->run(stage_gkey(k), c.stream, run_sk);
            } else {
                run_sk();
            }
            cuda_check(cudaEventRecord(c.ddp_hook->ev_stage[k], c.stream), "critic split rec sk");
        }
        c.shared_tws->h100_dw_overwrite_active = false;
        c.ddp_hook->enqueue_split_allreduce(c.ddp_hook->ctx, false);
        cuda_check(
            cudaStreamWaitEvent(c.stream, c.ddp_hook->ev_ar_done, 0U),
            "critic split wait ar_done"
        );
        return;
    }
    auto run_accum_step = [&] {
        for (int a = 0; a < c.ga; ++a) {
            V71ForwardInputs fi{};
            V71BackwardGrads bg{};
            run_critic_mb_fwd_loss(c, a, fi, bg);
            c.trainer->backward(*c.priv_params, *c.shared_tws, *c.priv_opt, fi, bg, c.stream);
        }
        if (!c.is_ddp && c.ga > 1) {
            const float inv = 1.0F / static_cast<float>(c.ga);
            detail::v71_bc_scale_f32_inplace(c.priv_opt->grad_base(), c.nel, inv, c.stream);
        }
    };
    if (c.use_h100_graph) {
        c.step_graphs->run(c.base_gkey, c.stream, run_accum_step);
    } else {
        run_accum_step();
    }
    if (c.has_split_hook && c.det) {
        c.ddp_hook->enqueue_split_allreduce(c.ddp_hook->ctx, true);
    } else if (c.is_ddp && c.ddp_hook->allreduce_grads != nullptr) {
        c.ddp_hook->allreduce_grads(c.ddp_hook->ctx, c.priv_opt->grad_base(), c.nel, c.stream);
    }
}

}  // namespace

struct V71CriticReplayFifo::GpuReplayState {
    CriticGpuStage stage;
    std::vector<GpuCriticSlice> pool;
    std::deque<sz> order;
    GpuArena push_arena;
    u32 push_cap = 0U;
    u32* d_push_idx = nullptr;
    float* d_push_cw = nullptr;
    PinnedBuf<u32> h_push_idx;
    PinnedBuf<float> h_push_cw;
    // Declared last so CUDA graph execs are destroyed before stage/pool arenas.
    ppo_detail::H100MicroGraphCache<CriticStepGraphKey, 32U> step_graphs;

    void ensure_push_scratch(u32 n, cudaStream_t s) {
        if (n > push_cap) {
            const auto nu = static_cast<sz>(n);
            for (bool ok : {false, true}) {
                ArenaPlanner ap;
                rp(ap, push_arena, nu, ok, d_push_idx);
                rp(ap, push_arena, nu, ok, d_push_cw);
                if (!ok) {
                    push_arena.allocate(ap.total_bytes(256U));
                    push_arena.zero_async(s);
                }
            }
            push_cap = n;
        }
        h_push_idx.ensure(static_cast<sz>(n));
        h_push_cw.ensure(static_cast<sz>(n));
    }
};

V71CriticReplayFifo::V71CriticReplayFifo(int max_gens, V71CriticFifoMode mode)
    : max_gens_(std::max(1, max_gens)),
      gpu_resident_(
          (mode == V71CriticFifoMode::Gpu ||
           (mode == V71CriticFifoMode::Auto && query_device_profile().is_h100)) &&
          (max_gens_ <= kernels::kMaxGpuCriticSlices)
      ),
      gpu_state_(std::make_unique<GpuReplayState>()) {}

V71CriticReplayFifo::~V71CriticReplayFifo() noexcept = default;
V71CriticReplayFifo::V71CriticReplayFifo(V71CriticReplayFifo&&) noexcept = default;
V71CriticReplayFifo& V71CriticReplayFifo::operator=(V71CriticReplayFifo&&) noexcept = default;

sz V71CriticReplayFifo::num_slices() const noexcept {
    if (gpu_resident_ && gpu_state_) {
        return gpu_state_->order.size();
    }
    return slices_.size();
}

bool V71CriticReplayFifo::is_gpu_resident() const noexcept {
    return gpu_resident_;
}

void V71CriticReplayFifo::push_from_archive(
    const V71SemiMdpArchive& arch,
    u32 num_decs,
    const u8* h_lc,
    const float* h_cw,
    cudaStream_t stream
) {
    cudaStream_t s = stream;
    const u32 nd = std::min(num_decs, arch.cap_dec);
    if (nd == 0U || h_lc == nullptr || h_cw == nullptr || arch.packed_tokens == nullptr ||
        arch.ret_v4 == nullptr) {
        return;
    }
    auto act = [&](u32 d) noexcept {
        return h_lc[d] > 1U && h_cw[d] > 0.0F && std::isfinite(h_cw[d]);
    };
    u32 n_act = 0U;
    for (u32 d = 0U; d < nd; ++d) {
        n_act += act(d) ? 1U : 0U;
    }
    if (n_act == 0U) {
        return;
    }
    if (gpu_resident_ && gpu_state_) {
        auto& gs = *gpu_state_;
        gs.ensure_push_scratch(n_act, s);
        u32 oi = 0U;
        for (u32 d = 0U; d < nd; ++d) {
            if (act(d)) {
                gs.h_push_idx.ptr[oi] = d;
                gs.h_push_cw.ptr[oi] = h_cw[d];
                ++oi;
            }
        }
        sz slot = 0U;
        if (gs.order.size() < static_cast<sz>(max_gens_)) {
            slot = gs.pool.size();
            gs.pool.emplace_back();
        } else {
            slot = gs.order.front();
            gs.order.pop_front();
        }
        GpuCriticSlice& dst = gs.pool[slot];
        dst.ensure(n_act, s);
        dst.count = n_act;
        StreamSyncGuard push_sync(s);
        cp(gs.d_push_idx, gs.h_push_idx.ptr, static_cast<sz>(n_act) * 4U, kH2D, s);
        cp(gs.d_push_cw, gs.h_push_cw.ptr, static_cast<sz>(n_act) * 4U, kH2D, s);
        const kernels::V71CriticFifoPackViews pv{
            gs.d_push_idx,
            gs.d_push_cw,
            arch.packed_tokens,
            arch.priv_f32,
            arch.ret_v4,
            arch.kyoku_start_p4,
            arch.kyoku_score_delta,
            dst.ptok,
            dst.priv,
            dst.ret4,
            dst.qp4,
            dst.sd,
            dst.wt
        };
        kernels::launch_v71_critic_fifo_pack(pv, static_cast<int>(n_act), s);
        cuda_check(cudaStreamSynchronize(s), "v71 critic gpu push sync");
        push_sync.disarm();
        gs.order.push_back(slot);
        return;
    }
    const auto na = static_cast<sz>(n_act);
    V71CriticGenSlice sl{};
    sl.count = n_act;
    sl.packed_tok.resize(na * kTokB);
    sl.priv_f32.assign(na * kPrivD, 0.0F);
    sl.ret_v4.resize(na * 4U);
    sl.kyoku_start_p4.assign(na * 4U, 0.25F);
    sl.score_delta.assign(na, 0.0F);
    sl.weight.resize(na);
    const u32 ch = std::min<u32>(nd, 16384U);
    const auto cs = static_cast<sz>(ch);
    const bool hp = (arch.priv_f32 != nullptr);
    const bool hq = (arch.kyoku_start_p4 != nullptr);
    const bool hs = (arch.kyoku_score_delta != nullptr);
    std::vector<u8> tt(cs * kTokB);
    VF tp(hp ? (cs * kPrivD) : 0U);
    VF tr(cs * 4U);
    VF tq(hq ? (cs * 4U) : 0U);
    VF ts(hs ? cs : 0U);
    StreamSyncGuard d2h_sync(s);
    sz oi = 0U;
    for (u32 base = 0U; base < nd; base += ch) {
        const u32 len = std::min(ch, nd - base);
        const auto bs = static_cast<sz>(base);
        const auto ls = static_cast<sz>(len);
        cp(tt.data(), arch.packed_tokens + bs * kTokB, ls * kTokB, kD2H, s);
        cp(tp.data(),
           hp ? (arch.priv_f32 + bs * kPrivD) : nullptr,
           hp ? ls * kPrivD * 4U : 0U,
           kD2H,
           s);
        cp(tr.data(), arch.ret_v4 + bs * 4U, ls * 16U, kD2H, s);
        cp(tq.data(), hq ? (arch.kyoku_start_p4 + bs * 4U) : nullptr, hq ? ls * 16U : 0U, kD2H, s);
        cp(ts.data(), hs ? (arch.kyoku_score_delta + bs) : nullptr, hs ? ls * 4U : 0U, kD2H, s);
        cuda_check(cudaStreamSynchronize(s), "v71 critic push sync");
        for (u32 i = 0U; i < len; ++i) {
            if (const u32 d = base + i; act(d)) {
                const auto is = static_cast<sz>(i);
                std::memcpy(sl.packed_tok.data() + oi * kTokB, tt.data() + is * kTokB, kTokB);
                if (hp) {
                    std::memcpy(
                        sl.priv_f32.data() + oi * kPrivD,
                        tp.data() + is * kPrivD,
                        kPrivD * 4U
                    );
                }
                std::memcpy(sl.ret_v4.data() + oi * 4U, tr.data() + is * 4U, 16U);
                if (hq) {
                    const float* q = tq.data() + is * 4U;
                    if (const float qs = q[0] + q[1] + q[2] + q[3];
                        std::isfinite(qs) && qs > 0.5F) {
                        std::copy_n(q, 4U, sl.kyoku_start_p4.data() + oi * 4U);
                    }
                }
                if (hs) {
                    const float r = std::isfinite(ts[is]) ? ts[is] : 0.0F;
                    sl.score_delta[oi] =
                        std::clamp((std::fabs(r) > 10.F) ? (r / 24000.F) : r, -1.F, 1.F);
                }
                sl.weight[oi++] = h_cw[d];
            }
        }
    }
    d2h_sync.disarm();
    slices_.push_back(std::move(sl));
    while (slices_.size() > static_cast<sz>(max_gens_)) {
        slices_.pop_front();
    }
}

sz V71CriticReplayFifo::total_samples() const noexcept {
    sz tot = 0U;
    if (gpu_resident_ && gpu_state_) {
        for (const sz idx : gpu_state_->order) {
            tot += static_cast<sz>(gpu_state_->pool[idx].count);
        }
        return tot;
    }
    for (const V71CriticGenSlice& sl : slices_) {
        tot += static_cast<sz>(sl.count);
    }
    return tot;
}

V71CriticTrainDiag V71CriticReplayFifo::train_generation(
    const V71PpoOptions& opt,
    const V71RlPhaseValues& ph,
    u64 done_gen,
    u64 total_gens,
    u64 gen_seed,
    PP& priv_params,
    PP& priv_ema,
    OS& priv_opt,
    V71PolicyTrainer& trainer,
    V71TrainWorkspace& shared_tws,
    cudaStream_t stream,
    const V71CriticDdpHook* ddp_hook
) {
    V71CriticTrainDiag diag{};
    const sz tot = total_samples();
    const bool use_gpu = gpu_resident_ && gpu_state_ && !gpu_state_->order.empty();
    if (tot == 0U || (!use_gpu && slices_.empty()) || shared_tws.max_batch <= 0 ||
        opt.critic_steps_per_gen <= 0) {
        return diag;
    }
    const bool is_ddp = (ddp_hook != nullptr) && (ddp_hook->world_size > 1);
    const int world = is_ddp ? ddp_hook->world_size : 1;
    const sz tot_eff =
        (is_ddp && ddp_hook->global_total_samples > 0U) ? ddp_hook->global_total_samples : tot;
    const int pref = (shared_tws.max_batch >= 512 && opt.minibatch >= 512) ? 512 : 256;
    const int cap = std::min({std::max(1, opt.minibatch), shared_tws.max_batch, pref});
    int pb = static_cast<int>(std::min<sz>(static_cast<sz>(cap), tot));
    if (is_ddp && ddp_hook->forced_pb > 0) {
        pb = std::min(pb, ddp_hook->forced_pb);
    }
    const auto pbu = static_cast<sz>(pb);
    const int ga = (is_ddp && ddp_hook->forced_ga > 0)
        ? ddp_hook->forced_ga
        : ((tot_eff < 4096U) ? 1 : std::max(1, 4096 / (world * pb)));
    const int tst = std::max(
        1,
        static_cast<int>(
            (tot_eff + pbu * static_cast<sz>(world) - 1U) / (pbu * static_cast<sz>(world))
        )
    );
    int steps =
        (tot_eff < 4096U) ? std::min(opt.critic_steps_per_gen, tst) : opt.critic_steps_per_gen;
    if (is_ddp && ddp_hook->forced_steps >= 0) {
        steps = ddp_hook->forced_steps;
    }
    bool det = false;
    V71OptimConfig oc = critic_opt_cfg(opt, done_gen, total_gens, gen_seed, ga, det);
    if (is_ddp) {
        oc.grad_scale = 1.0F / static_cast<float>(world * ga);
    }
    const int hlb = priv_params.config().hl_gauss_bins;
    const bool uhl = (ph.w_hl21 > 0.0F && shared_tws.value_hl != nullptr && hlb > 0);
    const double hl_sc = uhl ? (static_cast<double>(pb) / double{ph.w_hl21}) : 0.0;
    if (!gpu_state_) {
        gpu_state_ = std::make_unique<GpuReplayState>();
    }
    CriticGpuStage& g = gpu_state_->stage;
    g.ensure(pb, hlb, ga, use_gpu, stream);
    std::unique_ptr<CriticBatch> hb = use_gpu ? nullptr : std::make_unique<CriticBatch>(pbu);
    kernels::V71CriticFifoSliceTable slice_tbl{};
    if (use_gpu) {
        for (sz k = 0U; k < gpu_state_->order.size(); ++k) {
            const GpuCriticSlice& sl = gpu_state_->pool[gpu_state_->order[k]];
            slice_tbl.packed_tok[k] = sl.ptok;
            slice_tbl.priv_f32[k] = sl.priv;
            slice_tbl.ret_v4[k] = sl.ret4;
            slice_tbl.kyoku_start_p4[k] = sl.qp4;
            slice_tbl.score_delta[k] = sl.sd;
            slice_tbl.weight[k] = sl.wt;
        }
    }
    const u64 sample_salt =
        is_ddp ? (done_gen ^ (static_cast<u64>(ddp_hook->rank) << 32U)) : done_gen;
    std::mt19937_64 rng(derive_seed(gen_seed, "v71/critic/replay", sample_salt));
    StreamSyncGuard gen_sync(stream);
    std::array<double, 3> sums{};
    kernels::V71MbGatherViews gbv{};
    tie(gbv.row_idx, gbv.src_packed_tok, gbv.dst_tok_f32) = tuple{g.seq_idx, g.ptok, g.f[0]};
    kernels::V71RlLossConfig lc{};
    tie(lc.batch, lc.cand_cap, lc.value_coef, lc.critic_only, lc.residual_critic, lc.ppo_lambda) =
        tuple{pb, 0, 1.0F, true, true, ph.lambda_sp};
    kernels::V71RlLossViews lv{};
    tie(lv.value_4c, lv.ret_v4, lv.critic_weight, lv.d_value_4c, lv.d_metrics, lv.kyoku_start_p4) =
        tuple{shared_tws.value_4c, g.f[2], g.f[5], g.f[6], g.f[8], g.f[3]};
    const sz met_floats = static_cast<sz>(ga) * 3U;
    const sz nel = priv_params.total_numel();
    const bool is_h100 = query_device_profile().is_h100;
    const bool use_h100_graph = use_gpu && is_h100 && ppo_detail::h100_ppo_graphs_enabled(stream);
    const bool has_split_hook = is_ddp && (ddp_hook->enqueue_split_allreduce != nullptr) &&
        (ddp_hook->stage_plan != nullptr) && (ddp_hook->stage_plan->num_stages > 1);
    const bool use_split_bwd = has_split_hook && !det && (ddp_hook->ev_stage != nullptr) &&
        (ddp_hook->ev_ar_done != nullptr);
    const CriticStepGraphKey base_gkey = use_h100_graph ? make_critic_step_graph_key(
                                                              -1,
                                                              pb,
                                                              ga,
                                                              hlb,
                                                              priv_params,
                                                              priv_opt,
                                                              shared_tws,
                                                              g,
                                                              slice_tbl,
                                                              gpu_state_->order.size(),
                                                              ph,
                                                              det,
                                                              uhl,
                                                              is_ddp,
                                                              stream
                                                          )
                                                        : CriticStepGraphKey{};
    const CriticStepExecCtx step_ctx{
        pb,
        ga,
        hlb,
        use_gpu,
        det,
        uhl,
        is_ddp,
        use_h100_graph,
        has_split_hook,
        use_split_bwd,
        can_critic_last_dw_overwrite(priv_params, shared_tws, ga, is_h100, det),
        tot,
        nel,
        met_floats,
        ph.w_hl21,
        &slices_,
        hb.get(),
        &rng,
        &g,
        &slice_tbl,
        gbv,
        lc,
        lv,
        &priv_params,
        &priv_opt,
        &trainer,
        &shared_tws,
        ddp_hook,
        stream,
        base_gkey,
        &gpu_state_->step_graphs,
    };
    for (int st = 0; st < steps; ++st) {
        if (use_gpu) {
            for (int a = 0; a < ga; ++a) {
                fill_gpu_sample_keys(
                    gpu_state_->order,
                    gpu_state_->pool,
                    tot,
                    pb,
                    rng,
                    g.h_keys_pin.ptr + static_cast<sz>(a) * pbu
                );
            }
            cp(g.sample_keys, g.h_keys_pin.ptr, static_cast<sz>(ga) * pbu * 4U, kH2D, stream);
        }
        run_critic_step_bwd_and_ar(step_ctx);
        const u32 prev = priv_opt.step();
        trainer.optimizer_step(priv_params, priv_opt, oc, nullptr, stream);
        StreamSyncGuard step_sync(stream);
        cp(g.h_met_pin.ptr, g.f[10], met_floats * 4U, kD2H, stream);
        cp(g.h_met_pin.ptr + met_floats, priv_opt.grad_norm_sq(), 4U, kD2H, stream);
        cp(g.h_nf_pin.ptr, priv_opt.nonfinite_flag(), 4U, kD2H, stream);
        cuda_check(cudaStreamSynchronize(stream), "v71 critic step sync");
        step_sync.disarm();
        const float gnsq = g.h_met_pin.ptr[met_floats];
        const u32 nf = g.h_nf_pin.ptr[0];
        bool is_nf = (nf != 0U || !std::isfinite(gnsq));
        if (is_ddp && ddp_hook->any_nonfinite != nullptr) {
            is_nf = ddp_hook->any_nonfinite(ddp_hook->ctx, is_nf);
        }
        if (is_nf) {
            priv_opt.set_step(prev);
            priv_opt.zero_grad(stream);
            ++diag.nonfinite_skips;
            continue;
        }
        ++diag.steps_completed;
        diag.last_grad_norm = std::sqrt(std::max(0.0, double{gnsq}));
        for (int a = 0; a < ga; ++a) {
            const auto au = static_cast<sz>(a) * 3U;
            tie(sums[0], sums[1], sums[2]) = tuple{
                sums[0] + double{g.h_met_pin.ptr[au]},
                sums[1] + double{g.h_met_pin.ptr[au + 1U]},
                sums[2] + double{g.h_met_pin.ptr[au + 2U]} * hl_sc
            };
        }
        auto* ef = priv_ema.f32_base();
        const float* pf = priv_params.f32_base();
        kernels::launch_v71_ema_update(ef, pf, nel, ph.critic_ema_decay, stream);
        if (priv_ema.precision() == PrecisionMode::Bf16Sr) {
            priv_ema.sync_bf16_from_f32(false, 0ULL, priv_opt.step(), stream);
        }
    }
    cuda_check(cudaStreamSynchronize(stream), "v71 critic gen sync");
    gen_sync.disarm();
    diag.mean_ce_loss = (sums[1] > 0.0) ? (sums[0] / sums[1]) : 0.0;
    diag.mean_hl_loss = (uhl && sums[1] > 0.0) ? (sums[2] / sums[1]) : 0.0;
    return diag;
}

void save_v71_ppo_companions(
    const Path& main_ckpt_path,
    const CR& refs,
    const CM& base_meta,
    cudaStream_t stream
) {
    if (!main_ckpt_path.empty()) {
        auto sv = [&](std::string_view suf, const PP* pp, const OS* op) {
            if (pp != nullptr) {
                CM m = base_meta;
                tie(m.config, m.has_optimizer, m.opt_step) =
                    tuple{pp->config(), op != nullptr, (op != nullptr) ? op->step() : 0U};
                save_v71_checkpoint(comp_path(main_ckpt_path, suf), *pp, op, m, stream);
            }
        };
        sv(".ema.safetensors", refs.actor_ema, nullptr);
        sv(".priv.safetensors", refs.priv_critic, refs.priv_opt);
        sv(".priv_ema.safetensors", refs.priv_ema, nullptr);
        if (refs.vrpo != nullptr) {
            refs.vrpo->save_safetensors(
                comp_path(main_ckpt_path, ".vrpo_q.safetensors"),
                base_meta.updates,
                stream
            );
        }
        if (refs.crn_ema != nullptr || refs.ent_state != nullptr) {
            write_rl_json(
                comp_path(main_ckpt_path, ".rl_state.json"),
                refs.crn_ema,
                refs.ent_state
            );
        }
    }
}

bool load_v71_ppo_companions(
    const Path& init_ckpt_path,
    const CR& refs,
    bool reset_opt,
    cudaStream_t stream,
    std::uint64_t expected_updates
) {
    if (init_ckpt_path.empty()) {
        return false;
    }
    auto ld = [&](std::string_view suf, PP* pp, OS* op) {
        const Path p = comp_path(init_ckpt_path, suf);
        std::error_code ec;
        if (pp == nullptr || !std::filesystem::is_regular_file(p, ec) || ec) {
            return false;
        }
        CM cm{};
        load_v71_checkpoint(p, *pp, op, &cm, stream);
        if (expected_updates > 0U && cm.updates != expected_updates) {
            std::println(
                stderr,
                "[v71 ppo warn] companion {} updates={} != main updates={}",
                p.filename().string(),
                cm.updates,
                expected_updates
            );
        }
        return true;
    };
    const bool ok0 = ld(".ema.safetensors", refs.actor_ema, nullptr);
    const bool ok1 = ld(".priv.safetensors", refs.priv_critic, reset_opt ? nullptr : refs.priv_opt);
    const bool ok2 = ld(".priv_ema.safetensors", refs.priv_ema, nullptr);
    if (ok1 && !ok2 && refs.priv_ema != nullptr && refs.priv_critic != nullptr) {
        const auto* pr = refs.priv_critic;
        auto* pe = refs.priv_ema;
        cp(pe->f32_base(),
           pr->f32_base(),
           pr->total_numel() * 4U,
           cudaMemcpyDeviceToDevice,
           stream);
        if (pe->precision() == PrecisionMode::Bf16Sr) {
            pe->sync_bf16_from_f32(false, 0ULL, 0U, stream);
        }
        cuda_check(cudaStreamSynchronize(stream), "v71 priv_ema fallback sync");
    }
    bool ok_vrpo = false;
    if (refs.vrpo != nullptr) {
        ok_vrpo = refs.vrpo->load_safetensors(
            comp_path(init_ckpt_path, ".vrpo_q.safetensors"),
            reset_opt,
            stream
        );
    }
    if (reset_opt && refs.crn_ema != nullptr) {
        *refs.crn_ema = V71CrnEmaState{};
    }
    const Path stp = comp_path(init_ckpt_path, ".rl_state.json");
    std::error_code ec;
    const bool ok3 = !reset_opt && (refs.crn_ema != nullptr || refs.ent_state != nullptr) &&
        std::filesystem::is_regular_file(stp, ec) && !ec;
    if (ok3) {
        read_rl_json(stp, refs.crn_ema, refs.ent_state);
    }
    return ok0 || ok1 || ok2 || ok3 || ok_vrpo;
}

double compute_v71_adamw_momentum_snr(const PP& params, const OS& opt, cudaStream_t stream) {
    sz en = params.total_numel();
    const int fi = params.ids().final_norm;
    if (fi >= 0 && static_cast<sz>(fi) < params.specs().size()) {
        const auto& fn = params.specs()[static_cast<sz>(fi)];
        en = fn.offset_elems + fn.numel;
    }
    if (en == 0U || opt.m_base() == nullptr || opt.v_base() == nullptr) {
        return 0.0;
    }
    GpuArena d_sum(2U * sizeof(double));
    d_sum.zero_async(stream);
    ddp_detail::launch_v71_adamw_momentum_snr_accum(
        opt.m_base(),
        opt.v_base(),
        en,
        d_sum.at<double>(0U),
        stream
    );
    std::array<double, 2> sm{};
    StreamSyncGuard snr_sync(stream);
    cp(sm.data(), d_sum.at<double>(0U), sizeof(sm), kD2H, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 adamw snr sync");
    snr_sync.disarm();
    return std::sqrt(sm[0]) / std::sqrt(sm[1] + 1.0e-12);
}

}  // namespace hydra3::v71
