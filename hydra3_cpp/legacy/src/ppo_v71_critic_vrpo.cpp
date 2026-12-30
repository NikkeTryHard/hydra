#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>

#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"
#include "hydra3/v71/vrpo_trainer.hpp"
#include "ppo_v71_critic_internal.hpp"
#include "v71_host_common.hpp"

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

namespace critic_detail {
namespace {

using sz = std::size_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using std::tie;
using std::tuple;

constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;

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

}  // namespace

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

CriticStepGraphKey make_critic_step_graph_key(
    int stage,
    int pb,
    int ga,
    int hlb,
    const V71PolicyParams& priv_params,
    const V71OptimState& priv_opt,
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

bool can_critic_last_dw_overwrite(
    const V71PolicyParams& priv_params,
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

}  // namespace critic_detail

namespace {

using sz = std::size_t;
using Path = std::filesystem::path;
using PP = V71PolicyParams;
using OS = V71OptimState;
using CM = V71CheckpointMeta;
using CR = V71PpoCompanionRefs;
using std::tie;
using std::tuple;

Path comp_path(const Path& base, std::string_view suf) {
    return base.parent_path() / (base.stem().string() + std::string(suf));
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

}  // namespace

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
        critic_detail::cp(
            pe->f32_base(),
            pr->f32_base(),
            pr->total_numel() * 4U,
            cudaMemcpyDeviceToDevice,
            stream
        );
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
    critic_detail::cp(sm.data(), d_sum.at<double>(0U), sizeof(sm), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 adamw snr sync");
    snr_sync.disarm();
    return std::sqrt(sm[0]) / std::sqrt(sm[1] + 1.0e-12);
}

}  // namespace hydra3::v71
