#include <numeric>
#include <tuple>

#include "cli_common.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"

namespace hydra3::v71 {
namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}  // namespace detail

extern "C" {
void h3_v71_critic_diag(const float* ov, const void* up, int n, float lam, double* f);
}

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using FI = V71ForwardInputs;
using BC = kernels::BeliefV71Config;
using AV = kernels::AttnG1FwdViews;
using GM = V71GrpMarkovTable;
using P4 = std::array<float, 4>;
using VF = std::vector<float>;
using std::tie;
using std::tuple;
constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr sz kMetS = static_cast<sz>(kRlLossMetricCount) + 3U;
constexpr sz kCrnK = static_cast<sz>(kCrnKeyCount);  // 128 = 16 rounds * 8 honba

template <class... Ts>
void rp(ArenaPlanner& p, GpuArena& a, sz n, bool ok, Ts*&... qs) {
    if (n > 0U) {
        ((qs = ok ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

P4 rk_oh(u8 rk) noexcept {
    P4 o{};
    o[(rk >= 1U && rk <= 4U) ? static_cast<sz>(rk - 1U) : sz{3U}] = 1.0F;
    return o;
}

P4 sm4_res(const float* qk, const float* dz) noexcept {
    P4 z{};
    for (sz c = 0U; c < 4U; ++c) {
        z[c] = std::log(std::max(qk[c], 0.0F) + 1e-5F) + (std::isfinite(dz[c]) ? dz[c] : 0.0F);
    }
    const float mx = std::ranges::max(z);
    const P4 p{std::exp(z[0] - mx), std::exp(z[1] - mx), std::exp(z[2] - mx), std::exp(z[3] - mx)};
    const float sm = p[0] + p[1] + p[2] + p[3];
    const float v = (sm > 1e-30F) ? (1.0F / sm) : 0.25F;
    return {p[0] * v, p[1] * v, p[2] * v, p[3] * v};
}

struct Ctx {
    const V71PpoOptions* opt = nullptr;
    const mahcu::Tables* tables = nullptr;
    cudaStream_t s = nullptr;
    double* f = nullptr;
    u64* u = nullptr;
    int sp_g = 0, lg_g = 0, ccap = 0;
    bool bel = false, ep0 = false;
    std::array<V71PolicyParams*, 5> m{};  // 0=act, 1=anc, 2=ema, 3=priv, 4=priv_ema
    std::array<V71OptimState*, 2> op{};  // 0=actor_opt, 1=priv_opt
    GM* grp = nullptr;
    V71PfspPool* pool = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71CrnEmaState* crn_ema = nullptr;
    V71AdaptiveEntropyState* ent_state = nullptr;
    V71CriticReplayFifo* critic_fifo = nullptr;
    V71SemiMdpArchive arch;
    std::unique_ptr<mahcu::CudaBatch> sp_b;
    std::unique_ptr<V71RolloutCollector> sp_col;
    std::unique_ptr<V71LeagueRolloutCollector> lg_col;
    V71PolicyTrainer trainer;
    std::unique_ptr<V71TrainWorkspace> tws;
    GpuArena arena;
    kernels::V71MbGatherViews gv{};
    kernels::V71RlLossViews lv{};
    kernels::BeliefV71LossViews bv{};
    float* d_g1 = nullptr;
    u32 *perm = nullptr, *meta = nullptr;
    std::vector<u8> h_u8, kh;
    std::vector<std::int16_t> nky;
    std::vector<std::array<P4, 4>> kmarg;
    VF h_f, h_met, h_qp4;

    void cp(void* d, const void* src, sz n, cudaMemcpyKind k) const {
        if (n > 0U) {
            cuda_check(cudaMemcpyAsync(d, src, n, k, s), "ppo v71 memcpy");
        }
    }
};

bool fill_grp(Ctx& c, sz nd, u64 g, const std::uint16_t* sl_a, const u8* rk4, const int* sc4) {
    const sz tg = static_cast<sz>(c.sp_g) + static_cast<sz>(c.lg_g);
    const u8* sa = c.h_u8.data();
    auto gk = [&](sz d) {
        return sz{sl_a[d]} * kCrnK + std::min<sz>(sa[nd + d], 15U) * 8U +
            std::min<sz>(sa[nd * 4U + d], 7U);
    };
    c.kh.assign(tg * kCrnK, 0U);
    std::vector<u32> ur;
    for (sz d = 0U; d < nd; ++d) {
        if (const sz k = gk(d); k < tg * kCrnK && c.kh[k] == 0U) {
            c.kh[k] = 1U;
            ur.push_back(static_cast<u32>(d));
        }
    }
    std::vector<V71KyokuState> ks(tg * kCrnK);
    std::vector<V71KyokuTransition> tr;
    const auto ch = static_cast<sz>(c.opt->minibatch);
    VF h_tok(ch * 2496U);
    c.gv.row_idx = c.perm;
    for (sz pos = 0U; pos < ur.size(); pos += ch) {
        const sz n = std::min(ch, ur.size() - pos);
        c.cp(c.perm, ur.data() + pos, n * 4U, kH2D);
        kernels::launch_v71_gather_unpack_mb({static_cast<int>(n), c.ccap}, c.gv, c.s);
        c.cp(h_tok.data(), c.gv.dst_tok_f32, n * 2496U * 4U, kD2H);
        cuda_check(cudaStreamSynchronize(c.s), "ppo v71 grp unpack");
        for (sz i = 0U; i < n; ++i) {
            const sz r = ur[pos + i];
            const sz sl = sl_a[r];
            const float* tk = h_tok.data() + i * 2496U;
            const auto hb = static_cast<u8>(std::clamp<long>(std::lround(tk[2444] * 8.F), 0L, 15L));
            const auto ky = static_cast<u8>(std::clamp<long>(std::lround(tk[2445] * 4.F), 0L, 15L));
            V71KyokuState st{};
            st.grand_kyoku = std::min<u8>(sa[nd + r], 15U);
            st.honba = hb;
            st.kyotaku = ky;
            std::array<u8, 4> fr{};
            for (sz q = 0U; q < 4U; ++q) {
                const sz pseat = (sz{sa[r]} + q) & 3U;
                const float* sr = tk + (34U + q) * 64U;
                const auto dv = static_cast<int>(std::lround(sr[13U] * 8192.F));
                st.scores[pseat] = 25000 + dv;
                u8 iw = static_cast<u8>(pseat);
                for (u8 w = 0U; w < 4U; ++w) {
                    if (sr[8U + w] > 0.5F) {
                        iw = w;
                        break;
                    }
                }
                st.init_wind[pseat] = iw;
                fr[q] = static_cast<u8>(std::clamp<int>(rk4[sl * 4U + q], 1, 4) - 1);
            }
            ks[gk(r)] = st;
            if (std::cmp_less(sl, c.sp_g)) {
                tr.push_back({st, fr});
            }
        }
    }
    const bool hg = c.grp->has_offline_model() || (c.grp->online_sample_count() > 0U);
    c.nky.assign(tg * kCrnK, std::int16_t{-1});
    c.kmarg.resize(hg ? (tg * kCrnK) : 0U);
    std::vector<V71KyokuState> gseq;
    std::vector<sz> gkeys;
    gseq.reserve(32U);
    gkeys.reserve(32U);
    for (sz sl = 0U; sl < tg; ++sl) {
        int nxt = -1;
        for (int ky = kCrnKeyCount - 1; ky >= 0; --ky) {
            const sz k = sl * kCrnK + static_cast<sz>(ky);
            c.nky[k] = static_cast<std::int16_t>(nxt);
            if (c.kh[k] != 0U) {
                nxt = ky;
            }
        }
        if (hg) {
            gseq.clear();
            gkeys.clear();
            for (int ky = 0; ky < kCrnKeyCount; ++ky) {
                const sz k = sl * kCrnK + static_cast<sz>(ky);
                if (c.kh[k] != 0U) {
                    gseq.push_back(ks[k]);
                    gkeys.push_back(k);
                }
            }
            if (!gseq.empty()) {
                const auto seq_marg = c.grp->predict_blended_marginals_seq(gseq);
                const sz sn = std::min(gkeys.size(), seq_marg.size());
                for (sz t = 0U; t < sn; ++t) {
                    c.kmarg[gkeys[t]] = seq_marg[t];
                }
            }
        }
    }
    if (!tr.empty()) {
        c.grp->record_transitions(tr);
        const int rf = c.opt->grp_refresh_every;
        if (!c.grp->has_offline_model() || (rf > 0 && ((g + 1U) % static_cast<u64>(rf) == 0U))) {
            c.grp->refresh_online_table();
        }
    }
    c.h_qp4.assign(nd * 4U, 0.25F);
    VF h_kt4(hg ? (nd * 4U) : 0U, 0.0F);
    VF h_sd(nd, 0.0F);
    for (sz d = 0U; d < nd; ++d) {
        if (const sz sl = sl_a[d]; sl < tg) {
            const sz st = sa[d] & 3U;
            const sz k = gk(d);
            const int ny = c.nky[k];
            const sz nk = (ny >= 0) ? (sl * kCrnK + static_cast<sz>(ny)) : 0U;
            if (hg) {
                const P4 qn = (ny >= 0) ? c.kmarg[nk][st] : rk_oh(rk4[sl * 4U + st]);
                std::copy_n(c.kmarg[k][st].begin(), 4U, c.h_qp4.data() + d * 4U);
                std::copy_n(qn.begin(), 4U, h_kt4.data() + d * 4U);
            }
            const int sc1 = (ny >= 0) ? ks[nk].scores[st] : sc4[sl * 4U + st];
            h_sd[d] = std::clamp(static_cast<float>(sc1 - ks[k].scores[st]) / 24000.F, -1.F, 1.F);
        }
    }
    c.cp(c.arch.kyoku_start_p4, c.h_qp4.data(), c.arch.kyoku_start_p4 ? nd * 16U : 0U, kH2D);
    c.cp(c.arch.kyoku_term_p4, h_kt4.data(), (hg && c.arch.kyoku_term_p4) ? nd * 16U : 0U, kH2D);
    c.cp(c.arch.kyoku_score_delta, h_sd.data(), c.arch.kyoku_score_delta ? nd * 4U : 0U, kH2D);
    return hg;
}

void fill_opp_crn_z(Ctx& c, bool hg, const u8* rk4, float lam) {
    auto& a = c.arch;
    if (c.lg_g <= 0 || !hg || !a.crn_kyoku_z || !a.crn_opp_seen || !a.crn_opp_v4_logits) {
        return;
    }
    const auto spu = static_cast<sz>(c.sp_g);
    const sz off = spu * 4U * kCrnK;
    const sz cnt = static_cast<sz>(c.lg_g) * 4U * kCrnK;
    VF hz(cnt);
    std::vector<u8> hs(cnt);
    VF hl(cnt * 4U);
    c.cp(hz.data(), a.crn_kyoku_z + off, cnt * 4U, kD2H);
    c.cp(hs.data(), a.crn_opp_seen + off, cnt, kD2H);
    c.cp(hl.data(), a.crn_opp_v4_logits + off * 4U, cnt * 16U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 opp crn d2h");
    const float blend = std::clamp(c.opt->grp_blend, 0.0F, 1.0F);
    const float inv_b = 1.0F - blend;
    for (sz li = 0U; li < cnt; ++li) {
        const sz sl = spu + li / (4U * kCrnK);
        const sz st = (li / kCrnK) & 3U;
        const sz k = sl * kCrnK + (li % kCrnK);
        if (hs[li] != 0U && !std::isfinite(hz[li]) && c.kh[k] != 0U) {
            const int ny = c.nky[k];
            const sz nk = (ny >= 0) ? (sl * kCrnK + static_cast<sz>(ny)) : 0U;
            const P4 g_oh = rk_oh(rk4[sl * 4U + st]);
            P4 qn = g_oh;
            if (ny >= 0 && blend > 0.0F) {
                for (sz r = 0U; r < 4U; ++r) {
                    qn[r] = inv_b * g_oh[r] + blend * c.kmarg[nk][st][r];
                }
            }
            const P4 po = sm4_res(c.kmarg[k][st].data(), hl.data() + li * 4U);
            hz[li] = GM::centered_utility(qn, lam) - GM::centered_utility(po, lam);
        }
    }
    c.cp(a.crn_kyoku_z + off, hz.data(), cnt * 4U, kH2D);
}

void probe_g1(Ctx& c, int lb) {
    const int bp = std::min(lb, 64);
    if (bp <= 0) {
        return;
    }
    const auto& p = *c.m[0];
    const auto& cf = p.config();
    const auto nh = static_cast<sz>(cf.heads);
    const sz tot = static_cast<sz>(cf.depth) * nh;
    const DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_w3 = (p.precision() == PrecisionMode::Bf16Sr) && dev_prof.is_g4 &&
        ((cf.width % 8) == 0) && ((cf.ff % 8) == 0) && (c.tws->v_bank_bf16 != nullptr) &&
        !c.tws->blocks.empty() && (c.tws->blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w4_base = g4_w3 && (cf.head_dim() == 64);
    VF hg(tot * 4U);
    cuda_check(cudaMemsetAsync(c.d_g1, 0, tot * 16U, c.s), "ppo v71 zero g1");
    for (int l = 0; l < cf.depth; ++l) {
        const auto lu = static_cast<sz>(l);
        const auto& bk = c.tws->blocks[lu];
        const auto& b_ids = p.ids().blocks[lu];
        float* dg = c.d_g1 + lu * nh * 4U;
        __nv_bfloat16* out_bf16 =
            (c.tws->dx_tmp0_bf16 != nullptr) ? c.tws->dx_tmp0_bf16 : bk.attn_gated_bf16;
        if (dev_prof.is_h100 && g4_w4_base && bk.qgkv_bf16 != nullptr && out_bf16 != nullptr) {
            const kernels::AttnG1FusedQkConfig
                fq_cfg{bp, kTokenCount, cf.heads, cf.head_dim(), 0.125F, cf.rms_eps, true};
            const kernels::AttnG1FusedQkFwdViews fq_v{
                bk.qgkv_bf16,
                p.f32_ptr(b_ids.q_norm),
                p.f32_ptr(b_ids.k_norm),
                out_bf16,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                dg
            };
            if (kernels::try_launch_v71_attn_g1_fused_qk_fwd_h100(fq_cfg, fq_v, c.s)) {
                continue;
            }
        }
        if (g4_w4_base && bk.qgkv_bf16 != nullptr && bk.q_norm_bf16 != nullptr &&
            bk.k_norm_bf16 != nullptr && out_bf16 != nullptr) {
            kernels::AttnG1TcG4FwdViews av{};
            av.out_gated_bf16 = out_bf16;
            av.g1_head_stats = dg;
            av.q_norm_bf16 = bk.q_norm_bf16;
            av.k_norm_bf16 = bk.k_norm_bf16;
            av.qgkv_bf16 = bk.qgkv_bf16;
            kernels::launch_v71_attn_g1_fwd_tc_g4({bp, 39, cf.heads, cf.head_dim(), true}, av, c.s);
        } else {
            const AV av{bk.q_norm, bk.k_norm, bk.qgkv, c.tws->dx_tmp0, nullptr, nullptr, dg};
            kernels::launch_v71_attn_g1_fwd({bp, 39, cf.heads, cf.head_dim(), true}, av, c.s);
        }
    }
    c.cp(hg.data(), c.d_g1, tot * 16U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 g1 sync");
    const auto en = static_cast<double>(bp * 39 * cf.head_dim());
    const auto lim = static_cast<float>(0.99 * en);
    double mstd = 1.0e9;
    for (sz i = 0U; i < tot; ++i) {
        const float* q = hg.data() + i * 4U;
        const double mn = double{q[0]} / en;
        const double sd = std::sqrt(std::max(0.0, double{q[1]} / en - mn * mn));
        mstd = std::min(mstd, sd);
        c.u[3] += (sd < 0.01 || q[2] > lim || q[3] > lim) ? 1U : 0U;
    }
    c.f[50] = (mstd < 1.0e8) ? mstd : 0.0;
}

void finish_step(Ctx& c, u64 gs, float blr, int acc, int ep, bool co) {
    const auto& o = *c.opt;
    V71PolicyParams& p = *c.m[0];
    V71OptimState& op = *c.op[0];
    const auto nxt = static_cast<float>(static_cast<u64>(op.step()) + 1U);
    const float ws =
        (o.warmup_steps > 0) ? std::min(1.F, nxt / static_cast<float>(o.warmup_steps)) : 1.F;
    const float lr = blr * ws;
    c.f[37] = double{lr};
    const float lr_enc = co ? 0.0F : (lr * o.enc_lr_scale);
    const float lr_scr = co ? 0.0F : lr;
    const float lr_crt = (c.m[3] != nullptr) ? 0.0F : (lr * o.critic_lr_scale);
    V71OptimConfig oc{};
    tie(oc.kind, oc.lr_enc, oc.lr_scorer, oc.lr_critic, oc.beta1, oc.beta2) =
        tuple{o.optimizer, lr_enc, lr_scr, lr_crt, o.beta1, o.beta2};
    tie(oc.weight_decay, oc.max_grad_norm, oc.grad_accum, oc.sr_seed) =
        tuple{o.weight_decay, o.max_grad_norm, o.grad_accum, derive_seed(gs, "v71/sr", 0U)};
    if (acc > 1) {
        const float sc = 1.0F / static_cast<float>(acc);
        detail::v71_bc_scale_f32_inplace(op.grad_base(), p.total_numel(), sc, c.s);
    }
    const u32 prev = op.step();
    c.trainer.optimizer_step(p, op, oc, c.m[1], c.s);
    float gnsq = 0.0F;
    u32 nf = 0U;
    c.cp(&gnsq, op.grad_norm_sq(), 4U, kD2H);
    c.cp(&nf, op.nonfinite_flag(), 4U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 opt sync");
    if (!c.ep0 && c.u[2] == 0U && ep == 0 && acc > 0) {
        std::array<double, 2> kr{};
        for (int a = 0; a < acc; ++a) {
            const float* hm = c.h_met.data() + static_cast<sz>(a) * kMetS;
            kr[0] += double{hm[kRlMetEp0InitKl]};
            kr[1] += double{hm[kRlMetActorRows]};
        }
        tie(c.f[38], c.ep0) = tuple{(kr[1] > 0.0) ? (kr[0] / kr[1]) : c.f[38], true};
    }
    if (nf != 0U || !std::isfinite(gnsq)) {
        op.set_step(prev);
        op.zero_grad(c.s);
        ++c.u[7];
        return;
    }
    const double gn = std::sqrt(std::max(0.0, double{gnsq}));
    tie(c.f[41], c.f[42], c.f[43]) = tuple{gn, c.f[42] + gn, std::max(c.f[43], gn)};
    const u64 clp = (o.max_grad_norm > 0.0F && gn > double{o.max_grad_norm}) ? 1U : 0U;
    tie(c.u[0], c.u[1], c.u[2]) =
        tuple{c.u[0] + clp, c.u[1] + (c.bel ? static_cast<u64>(acc) : 0U), c.u[2] + 1U};
    const sz nk = c.bel ? kMetS : static_cast<sz>(kRlLossMetricCount);
    for (int a = 0; a < acc; ++a) {
        const float* hm = c.h_met.data() + static_cast<sz>(a) * kMetS;
        for (sz k = 0U; k < nk; ++k) {
            c.f[k] += double{hm[k]};
        }
        const float r0 = hm[kRlMetRatioMin];
        c.f[39] = (r0 > 0.0F && r0 < 1.0e8F) ? std::min(c.f[39], double{r0}) : c.f[39];
        c.f[40] = std::max(c.f[40], double{hm[kRlMetRatioMax]});
    }
}

void run_epochs(Ctx& c, u32 nd32, u64 gs, float blr, const V71RlPhaseValues& ph, bool co, bool hg) {
    const auto& o = *c.opt;
    const auto& cfg = c.m[0]->config();
    c.bel = !co && (c.bv.d_losses_out != nullptr) && (ph.w_b1 + ph.w_b2a + ph.w_b2b > 0.F);
    c.ep0 = false;
    const P4 ea = (c.ent_state != nullptr)
        ? c.ent_state->alpha
        : P4{o.ent_disc_coef, o.ent_call_coef, o.ent_riichi_coef, o.ent_kan_coef};
    const bool use_act_v = (c.m[3] == nullptr) && (o.value_coef > 0.0F);
    kernels::V71RlLossConfig lc{};  // A2-C8: chord_coef=0, chord_off_policy=false on PPO pass.
    tie(lc.cand_cap, lc.clip_lo, lc.clip_hi, lc.use_cispo, lc.kl_bc_coef, lc.kl_ema_coef) =
        tuple{c.ccap, o.clip_lo, o.clip_hi, o.use_cispo, ph.kl_bc, ph.kl_ema};
    tie(lc.ent_disc_coef, lc.ent_call_coef, lc.ent_riichi_coef, lc.ent_kan_coef) =
        tuple{ea[0], ea[1], ea[2], ea[3]};
    tie(lc.value_coef, lc.critic_only, lc.dual_clip, lc.residual_critic, lc.ppo_lambda) = tuple{
        use_act_v ? o.value_coef : 0.0F,
        co,
        o.dual_clip,
        hg && (c.arch.kyoku_start_p4 != nullptr),
        ph.lambda_sp
    };
    kernels::V71RlLossViews lv = c.lv;
    lv.kyoku_start_p4 = lc.residual_critic ? c.gv.dst_kyoku_start_p4 : nullptr;
    if (!use_act_v) {
        lv.d_value_4c = nullptr;
    }
    if (co) {
        lv.d_logits = nullptr;
    }
    tie(c.f[39], c.f[40]) = tuple{1.0e9, 0.0};
    const auto nd = static_cast<sz>(nd32);
    const u8* lc_a = c.h_u8.data() + nd * 3U;
    std::vector<u32> hp(nd);
    cuda_check(cudaMemsetAsync(c.meta, 0, 8U, c.s), "ppo v71 zero meta");
    int last_b = 0;
    const int min_tail = std::max(1, o.grad_accum / 2);
    auto& g = c.gv;
    for (int ep = 0; ep < o.epochs; ++ep) {
        std::ranges::iota(hp, 0U);
        cli::fast_shuffle_u32(hp.data(), nd, derive_seed(gs, "v71/perm", static_cast<u64>(ep)));
        c.cp(c.perm, hp.data(), nd * 4U, kH2D);
        int acc = 0;
        int ep_st = 0;
        const auto mbu = static_cast<u32>(o.minibatch);
        for (u32 pos = 0U; pos < nd32; pos += mbu) {
            const auto b = static_cast<int>(std::min(mbu, nd32 - pos));
            last_b = b;
            sz suma = 0U;
            for (int i = 0; i < b; ++i) {
                suma += lc_a[hp[pos + static_cast<u32>(i)]];
            }
            c.u[16] = std::max(c.u[16], static_cast<u64>(suma));
            const auto tc = static_cast<int>(std::min<sz>(suma, static_cast<sz>(c.ccap)));
            g.row_idx = c.perm + pos;
            kernels::launch_v71_gather_unpack_mb({b, c.ccap}, g, c.s);
            const FI fi{g.dst_tok_f32, g.dst_desc, g.dst_off, g.dst_lc, nullptr, b, tc, c.ccap};
            c.trainer.forward(*c.m[0], *c.tws, fi, c.s);
            lc.batch = b;
            kernels::launch_v71_rl_dapo_cispo_kl_loss(lc, lv, c.s);
            float* hm = c.h_met.data() + static_cast<sz>(acc) * kMetS;
            c.cp(hm, lv.d_metrics, static_cast<sz>(kRlLossMetricCount) * 4U, kD2H);
            V71BackwardGrads bg{};
            tie(bg.d_logits, bg.d_value_4c, bg.zero_grad_first, bg.detach_critic_enc) = tuple{
                co ? nullptr : lv.d_logits,
                use_act_v ? lv.d_value_4c : nullptr,
                acc == 0,
                co
            };
            if (c.bel) {
                cuda_check(cudaMemsetAsync(c.bv.d_losses_out, 0, 12U, c.s), "ppo v71 zero bl");
                const BC bc{b, cfg.belief_rank, ph.w_b1, ph.w_b2a, ph.w_b2b, 0.F, 0.F, 21, 4};
                kernels::launch_v71_belief_loss_bwd(bc, c.bv, c.s);
                c.cp(hm + kRlLossMetricCount, c.bv.d_losses_out, 12U, kD2H);
                tie(bg.d_b1_logits, bg.d_b2a_logits, bg.d_b2b_logits) =
                    tie(c.bv.db1_logits, c.bv.db2a_logits, c.bv.db2b_logits);
            }
            c.trainer.backward(*c.m[0], *c.tws, *c.op[0], fi, bg, c.s);
            const bool end = (pos + static_cast<u32>(b)) >= nd32;
            if (++acc >= o.grad_accum || end) {
                if (end && o.drop_small_tail && ep_st > 0 && acc < min_tail) {
                    c.op[0]->zero_grad(c.s);
                } else {
                    finish_step(c, gs, blr, acc, ep, co);
                    ++ep_st;
                }
                acc = 0;
            }
        }
    }
    if (!co && c.u[2] > 0U && c.m[2] != nullptr) {  // A2-C4: actor EMA once per generation.
        const sz n = c.m[0]->total_numel();
        kernels::launch_v71_ema_update(c.m[2]->f32_base(), c.m[0]->f32_base(), n, o.ema_decay, c.s);
        if (c.m[2]->precision() == PrecisionMode::Bf16Sr) {
            c.m[2]->sync_bf16_from_f32(false, 0ULL, c.op[0]->step(), c.s);
        }
    }
    u32 ov = 0U;
    c.cp(&ov, c.meta + 1, 4U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 ov sync");
    tie(c.u[8], c.u[9]) = tuple{c.u[8] + ov, c.op[0]->step()};
    tie(c.f[39], c.f[40]) = tuple{(c.f[39] < 1e8) ? c.f[39] : 1.0, (c.f[40] > 0.0) ? c.f[40] : 1.0};
    probe_g1(c, last_b);
}

}  // namespace

extern "C" void* h3_v71_ppo_new(const void* op, const void* tb, void* s, int sp, int lg, void** p) {
    auto c = std::make_unique<Ctx>();
    const auto& o = *static_cast<const V71PpoOptions*>(op);
    tie(c->opt, c->tables, c->s, c->sp_g, c->lg_g) =
        tuple{&o, static_cast<const mahcu::Tables*>(tb), static_cast<cudaStream_t>(s), sp, lg};
    for (sz i = 0U; i < 5U; ++i) {
        c->m[i] = static_cast<V71PolicyParams*>(p[i]);
    }
    c->op = {static_cast<V71OptimState*>(p[5]), static_cast<V71OptimState*>(p[6])};
    c->grp = static_cast<GM*>(p[7]);
    c->pool = static_cast<V71PfspPool*>(p[8]);
    c->runner = static_cast<V71PolicyRunner*>(p[9]);
    c->crn_ema = static_cast<V71CrnEmaState*>(p[10]);
    c->ent_state = static_cast<V71AdaptiveEntropyState*>(p[11]);
    c->critic_fifo = static_cast<V71CriticReplayFifo*>(p[12]);
    const auto cd = static_cast<u32>(std::max(4096, sp * 1024 + lg * 256));
    c->arch = V71SemiMdpArchive(cd, cd * 14U, std::max(1, sp + lg));
    if (sp > 0) {
        mahcu::EngineConfig ec{};
        tie(ec.fused_riichi, ec.crn_round_wall_key) = tuple{true, o.crn_group > 1};
        c->sp_b = std::make_unique<mahcu::CudaBatch>(*c->tables, ec, sp, o.seed);
    }
    const auto& ac = c->m[0]->config();
    const V71ModelConfig* pc = (c->m[3] != nullptr) ? &c->m[3]->config() : nullptr;
    const int sp_col_games = std::max({1, std::min(sp + lg, 512), sp});
    c->sp_col = std::make_unique<V71RolloutCollector>(ac, sp_col_games, o.precision, pc);
    c->lg_col = std::make_unique<V71LeagueRolloutCollector>(ac, std::max(1, lg), o.precision, pc);
    c->lg_col->set_crn_group(o.crn_group);
    const int mb = o.minibatch;
    c->ccap = std::max(compute_safe_cand_cap(std::min(mb, 256)), mb * 20);
    c->tws = std::make_unique<V71TrainWorkspace>(ac, mb, c->ccap, o.precision);
    const auto bu = static_cast<sz>(mb);
    const auto cu = static_cast<sz>(c->ccap);
    const bool bel = ac.enable_belief_heads && (o.w_b1_rl + o.w_b2a_rl + o.w_b2b_rl > 0.0F);
    const sz bb = bel ? bu : 0U;
    auto& g = c->gv;
    auto& lv = c->lv;
    auto& bv = c->bv;
    for (bool ok : {false, true}) {
        ArenaPlanner ap;
        rp(ap, c->arena, bu * 2496U, ok, g.dst_tok_f32);
        rp(ap, c->arena, cu * 16U, ok, g.dst_desc);
        rp(ap, c->arena, bu, ok, g.dst_off, g.dst_lc, g.dst_ch, g.dst_win, g.dst_cat);
        rp(ap, c->arena, bu, ok, g.dst_old_logp, g.dst_adv, g.dst_aw, g.dst_cw);
        rp(ap, c->arena, bu * 4U, ok, g.dst_ret_v4, g.dst_kyoku_start_p4, lv.d_value_4c);
        rp(ap, c->arena, cu, ok, lv.d_logits);
        rp(ap, c->arena, (o.kl_bc_coef > 0.0F) ? cu : 0U, ok, g.dst_anchor_lp);
        rp(ap, c->arena, (o.kl_ema_coef > 0.0F) ? cu : 0U, ok, g.dst_ema_lp);
        rp(ap, c->arena, bb * 34U, ok, g.dst_b1);
        rp(ap, c->arena, bb * 3U, ok, g.dst_b2a, g.dst_b2b, bv.db2a_logits);
        rp(ap, c->arena, bb * 136U, ok, bv.db1_logits);
        rp(ap, c->arena, bb * 102U, ok, bv.db2b_logits);
        rp(ap, c->arena, bel ? 3U : 0U, ok, bv.d_losses_out);
        rp(ap, c->arena, static_cast<sz>(kRlLossMetricCount), ok, lv.d_metrics);
        const sz g1n = std::max<sz>(static_cast<sz>(ac.depth) * static_cast<sz>(ac.heads) * 4U, 4U);
        rp(ap, c->arena, g1n, ok, c->d_g1);
        rp(ap, c->arena, static_cast<sz>(cd), ok, c->perm);
        rp(ap, c->arena, 4U, ok, c->meta);
        if (!ok) {
            c->arena.allocate(ap.total_bytes(256U));
        }
    }
    const auto& a = c->arch;
    const auto& w = *c->tws;
    tie(g.src_packed_tok, g.src_desc, g.src_off, g.src_lc, g.src_ch) =
        tie(a.packed_tokens, a.desc_i8, a.offsets, a.legal_count, a.chosen_idx);
    tie(g.src_win, g.src_cat, g.src_old_logp, g.src_adv) =
        tie(a.is_win_choice, a.ent_category, a.old_logp, a.adv);
    tie(g.src_aw, g.src_cw, g.src_ret_v4, g.dst_total_cands, g.dst_overflow_cnt) =
        tuple{a.actor_weight, a.critic_weight, a.ret_v4, c->meta, c->meta + 1};
    tie(g.src_anchor_lp, g.src_ema_lp, g.src_kyoku_start_p4) =
        tie(a.anchor_cand_logp, a.ema_cand_logp, a.kyoku_start_p4);
    tie(g.src_b1, g.src_b2a, g.src_b2b) = tie(a.b1_owner_u8, a.b2a_tenpai_u8, a.b2b_waits_u64);
    tie(bv.b1_logits, bv.b1_target, bv.b2a_logits) = tie(w.b1_logits, g.dst_b1, w.b2a_logits);
    tie(bv.b2a_target, bv.b2b_logits, bv.b2b_wait_mask) = tie(g.dst_b2a, w.b2b_logits, g.dst_b2b);
    tie(lv.logits, lv.offsets, lv.legal_count, lv.chosen_idx) =
        tie(w.logits, g.dst_off, g.dst_lc, g.dst_ch);
    tie(lv.is_win_choice, lv.ent_category, lv.old_logp, lv.adv, lv.actor_weight) =
        tie(g.dst_win, g.dst_cat, g.dst_old_logp, g.dst_adv, g.dst_aw);
    tie(lv.anchor_cand_logp, lv.ema_cand_logp, lv.value_4c, lv.ret_v4, lv.critic_weight) =
        tie(g.dst_anchor_lp, g.dst_ema_lp, w.value_4c, g.dst_ret_v4, g.dst_cw);
    c->h_u8.resize(static_cast<sz>(cd) * 5U);
    c->h_f.resize(static_cast<sz>(cd) * 9U);
    c->h_met.resize(static_cast<sz>(std::max(1, o.grad_accum)) * kMetS);
    return c.release();
}

extern "C" void h3_v71_ppo_del(void* ctx) noexcept {
    delete static_cast<Ctx*>(ctx);
}

extern "C" void h3_v71_ppo_run(void* p, int gi, const u64* gr, double* f, u64* u) {
    auto& c = *static_cast<Ctx*>(p);
    tie(c.f, c.u) = tuple{f, u};
    std::fill_n(f, 64U, 0.0);
    std::fill_n(u, 17U, 0U);
    const auto& o = *c.opt;
    auto& a = c.arch;
    const auto& act = *c.m[0];
    auto& run = *c.runner;
    const auto ph = compute_v71_rl_phase(o, gr[0], gi, gr[1]);
    const auto cwg = static_cast<u64>(std::max(0, o.critic_warmup_gens));
    const bool co = (gr[0] < cwg);
    if (cwg > 0U && gr[0] == cwg) {
        c.op[0]->reset_moments(c.s);
    }
    const float blr = cli::cosine_decay_scalar(o.lr, o.min_lr, gr[0], gr[1]);
    tie(f[35], f[36], f[37]) = tuple{double{ph.lambda_sp}, double{ph.lambda_lg}, double{blr}};
    tie(u[4], u[5], u[12]) = tuple{static_cast<u64>(c.sp_g), static_cast<u64>(c.lg_g), u64{co}};
    const u64 gs = derive_seed(o.seed, "v71/ppo/gen", gr[0]);
    const float tmp = o.temperature;
    const auto* pr_roll = (c.m[4] != nullptr) ? c.m[4] : c.m[3];  // A2-C7: out-of-sample priv_ema
    a.reset_cursors(c.s);
    if (c.sp_g > 0) {
        std::vector<u64> lsd(static_cast<sz>(c.sp_g));
        cli::fill_generation_seeds(lsd, gs, "v71/sp", o.crn_group);
        const u64 s0 = derive_seed(gs, "v71/sp/act", 0U);
        u[8] += c.sp_col->collect_self_play(*c.sp_b, act, run, a, lsd.data(), s0, tmp, pr_roll, c.s)
                    .cand_overflows;
    }
    if (c.lg_g > 0) {
        const u64 s0 = derive_seed(gs, "v71/pfsp", 0U);
        const u64 s1 = derive_seed(gs, "v71/lg/act", 0U);
        const auto ch = c.pool->sample_sub_cohorts(c.lg_g, o.league_sub_cohorts, s0, c.s);
        const auto& tb = *c.tables;
        auto r = c.lg_col->collect_pfsp_cohorts(tb, act, run, a, ch, s1, tmp, c.sp_g, pr_roll, c.s);
        u[8] += r.cand_overflows;
        for (sz k = 0U; k < ch.size() && k < kPfspMaxSubCohorts; ++k) {
            if (r.sub_games[k] > 0) {
                const auto rk = r.sub_focal_mean_rank[k];
                c.pool->record_cohort_result(ch[k].opp_name, r.sub_games[k], rk);
            }
        }
    }
    std::array<u32, 4> cur{};
    c.cp(cur.data(), a.d_cursors, 16U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 cur sync");
    const u32 n_dec = std::min(cur[0], a.cap_dec);
    tie(u[6], u[10], u[15]) = tuple{n_dec, c.pool->size(), cur[3]};
    if (n_dec == 0U) {
        tie(f[39], f[40]) = tuple{1.0, 1.0};
        u[9] = c.op[0]->step();
        return;
    }
    if (!co) {
        if (ph.kl_bc > 0.0F) {
            c.sp_col->compute_ref_cand_logp(*c.m[1], run, a, n_dec, a.anchor_cand_logp, c.s);
        }
        if (ph.kl_ema > 0.0F) {
            c.sp_col->compute_ref_cand_logp(*c.m[2], run, a, n_dec, a.ema_cand_logp, c.s);
        }
    }
    const auto nd = static_cast<sz>(n_dec);
    const int ng = c.sp_g + c.lg_g;
    std::vector<std::uint16_t> h_sl(nd);
    std::vector<u8> h_rk4(static_cast<sz>(ng) * 4U);
    std::vector<int> h_sc4(static_cast<sz>(ng) * 4U);
    c.cp(h_sl.data(), a.slot, nd * 2U, kD2H);
    std::fill_n(c.h_u8.data() + nd * 4U, nd, u8{0U});
    const std::array<const u8*, 5> u8s{a.seat, a.round_id, a.step_flags, a.legal_count, a.honba_id};
    for (sz k = 0U; k < 5U; ++k) {
        c.cp(c.h_u8.data() + nd * k, u8s[k], (u8s[k] != nullptr) ? nd : 0U, kD2H);
    }
    c.cp(c.h_f.data(), a.old_value4, nd * 16U, kD2H);
    c.cp(h_rk4.data(), a.d_ranks4, static_cast<sz>(ng) * 4U, kD2H);
    c.cp(h_sc4.data(), a.d_scores4, static_cast<sz>(ng) * 16U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 meta d2h");
    const bool hg = fill_grp(c, nd, gr[0], h_sl.data(), h_rk4.data(), h_sc4.data());
    u[11] = c.grp->online_sample_count();
    const auto ni = static_cast<int>(n_dec);
    const float gb = hg ? o.grp_blend : 0.0F;
    kernels::V71RlAdvConfig ac{ng, ni, o.crn_group, o.gamma, o.gae_lambda, ph.lambda_sp, gb};
    ac.ppo_lambda_lg = ph.lambda_lg;
    if (c.crn_ema != nullptr) {
        const auto& ce = *c.crn_ema;
        tie(ac.crn_use_ema_beta, ac.crn_beta_sp, ac.crn_beta_lg) =
            tuple{true, ce.sp.beta_weights(), ce.lg.beta_weights()};
        ac.crn_mu_sp = static_cast<float>(ce.sp.mu_ema);
        ac.crn_mu_lg = static_cast<float>(ce.lg.mu_ema);
    }
    kernels::V71RlAdvViews av{};
    tie(av.traj_head, av.prev_dec, av.legal_count, av.round_id, av.step_flags, av.slot, av.seat) =
        tie(a.traj_head, a.prev_dec, a.legal_count, a.round_id, a.step_flags, a.slot, a.seat);
    tie(av.old_value4, av.kyoku_term_p4, av.ranks4, av.adv_out, av.ret_v4_out) =
        tuple{a.old_value4, hg ? a.kyoku_term_p4 : nullptr, a.d_ranks4, a.adv, a.ret_v4};
    tie(av.actor_weight_out, av.critic_weight_out, av.sigma_sp_buf, av.honba_id) =
        tie(a.actor_weight, a.critic_weight, a.d_sigma_sp, a.honba_id);
    tie(av.kyoku_start_p4, av.old_value4_logits, av.crn_kyoku_z, av.crn_stats_out) =
        tuple{hg ? a.kyoku_start_p4 : nullptr, a.old_value4_logits, a.crn_kyoku_z, a.d_crn_stats};
    kernels::launch_v71_semi_mdp_gae_grp(ac, av, c.s);
    fill_opp_crn_z(c, hg, h_rk4.data(), ph.lambda_lg);
    kernels::launch_v71_kyoku_crn_loo_shrink(ac, av, c.s);
    kernels::launch_v71_dr_grpo_norm(ac, av, c.s);
    const bool r_ov = hg && (a.old_value4_logits != nullptr);
    VF h_ovl(r_ov ? (nd * 4U) : 0U);
    std::array<float, 16> h_crn{};
    const bool u_crn = (c.crn_ema != nullptr) && (a.d_crn_stats != nullptr);
    c.cp(h_ovl.data(), a.old_value4_logits, r_ov ? nd * 16U : 0U, kD2H);
    c.cp(c.h_f.data() + nd * 4U, a.ret_v4, nd * 16U, kD2H);
    c.cp(c.h_f.data() + nd * 8U, a.critic_weight, nd * 4U, kD2H);
    c.cp(h_crn.data(), a.d_crn_stats, u_crn ? sizeof(h_crn) : 0U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 adv sync");
    if (u_crn) {
        c.crn_ema->sp.update_from_stats(h_crn.data());
        c.crn_ema->lg.update_from_stats(h_crn.data() + 8U);
        f[53] = double{c.crn_ema->sp.beta_weights()[1]};
        f[54] = double{c.crn_ema->lg.beta_weights()[1]};
    }
    if (r_ov) {
        for (sz d = 0U; d < nd; ++d) {
            const P4 p4 = sm4_res(c.h_qp4.data() + d * 4U, h_ovl.data() + d * 4U);
            std::copy_n(p4.begin(), 4U, c.h_f.data() + d * 4U);
        }
    }
    h3_v71_critic_diag(c.h_f.data(), c.h_u8.data(), ni, ph.lambda_sp, f);
    if (co && c.m[3] != nullptr) {
        tie(f[39], f[40]) = tuple{1.0, 1.0};
        u[9] = c.op[0]->step();
    } else {
        run_epochs(c, n_dec, gs, blr, ph, co, hg);
    }
    if (o.adaptive_entropy && !co && c.ent_state != nullptr) {
        const std::array<double, 4> cnt{f[12], f[14], f[16], f[29]};
        std::array<double, 4> mn{f[11], f[13], f[15], f[28]};
        for (sz k = 0U; k < 4U; ++k) {
            mn[k] = (cnt[k] > 0.0) ? (mn[k] / cnt[k]) : 0.0;
        }
        c.ent_state->update_after_gen(gr[0], mn, cnt);
    }
    if (c.m[3] != nullptr && c.m[4] != nullptr && c.op[1] != nullptr && c.critic_fifo != nullptr) {
        auto& cf = *c.critic_fifo;
        cf.push_from_archive(a, n_dec, c.h_u8.data() + nd * 3U, c.h_f.data() + nd * 8U, c.s);
        auto& p3 = *c.m[3];
        auto& p4 = *c.m[4];
        auto& o1 = *c.op[1];
        const auto cd =
            cf.train_generation(o, ph, gr[0], gr[1], gs, p3, p4, o1, c.trainer, *c.tws, c.s);
        tie(u[13], u[14]) = tuple{static_cast<u64>(cd.steps_completed), cd.nonfinite_skips};
        tie(f[51], f[52]) = tuple{cd.mean_ce_loss, cd.mean_hl_loss};
    }
}

}  // namespace hydra3::v71
