#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl.hpp"
#include "mahcu/cuda_batch.hpp"

namespace hydra3::v71 {
namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}  // namespace detail

extern "C" {
void h3_v71_critic_diag(const float* ov, const void* up, int n, float lam, double* f);
bool h3_v71_grp_fin(void* g, const void* o, const void* const* p, float* k);
}

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using FI = V71ForwardInputs;
using BC = kernels::BeliefV71Config;
using AV = kernels::AttnG1FwdViews;
using std::tie;
using std::tuple;
constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr sz kMetS = static_cast<sz>(kRlLossMetricCount) + 3U;

void cp(void* d, const void* s, sz n, cudaMemcpyKind k, cudaStream_t st) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, s, n, k, st), "ppo v71 memcpy");
    }
}

template <class... Ts>
void rp(ArenaPlanner& p, GpuArena& a, sz n, bool ok, Ts*&... qs) {
    if (n > 0U) {
        ((qs = ok ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

struct Ctx {
    const V71PpoOptions* opt = nullptr;
    const mahcu::Tables* tables = nullptr;
    cudaStream_t s = nullptr;
    int sp_g = 0, lg_g = 0, ccap = 0, pmb = 0;
    std::array<V71PolicyParams*, 4> m{};
    std::array<V71OptimState*, 2> op{};
    V71GrpMarkovTable* grp = nullptr;
    V71PfspPool* pool = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71SemiMdpArchive arch;
    std::unique_ptr<mahcu::CudaBatch> sp_b;
    std::unique_ptr<V71RolloutCollector> sp_col;
    std::unique_ptr<V71LeagueRolloutCollector> lg_col;
    V71PolicyTrainer trainer;
    std::unique_ptr<V71TrainWorkspace> tws, ptws;
    GpuArena arena;
    kernels::V71MbGatherViews gv{};
    kernels::V71RlLossViews lv{};
    kernels::BeliefV71LossViews bv{};
    float *d_pv4 = nullptr, *d_g1 = nullptr;
    u32 *perm = nullptr, *meta = nullptr;
    std::vector<u8> h_u8;
    std::vector<float> h_f, h_met;
};

bool fill_grp(Ctx& c, sz nd, u64 g, const u16* sl_a, const u8* rk4) {
    const sz tg = static_cast<sz>(c.sp_g) + static_cast<sz>(c.lg_g);
    if (nd == 0U || tg == 0U || (c.opt->grp_blend <= 0.0F && c.opt->grp_refresh_every <= 0)) {
        return false;
    }
    const u8* seat_a = c.h_u8.data();
    const u8* rid_a = seat_a + nd;
    std::vector<u8> kh(tg * 16U, 0U);
    std::vector<u32> ur;
    for (sz d = 0U; d < nd; ++d) {
        const auto sl = static_cast<sz>(sl_a[d]);
        if (const sz key = sl * 16U + std::min<sz>(rid_a[d], 15U); sl < tg && kh[key] == 0U) {
            kh[key] = 1U;
            ur.push_back(static_cast<u32>(d));
        }
    }
    std::vector<V71KyokuState> ks(tg * 16U);
    std::vector<V71KyokuTransition> tr;
    const auto ch = static_cast<sz>(c.opt->minibatch);
    std::vector<float> h_tok(ch * 2496U);
    auto c15 = [](float x) noexcept {
        return static_cast<u8>(std::clamp<long>(std::lround(x), 0L, 15L));
    };
    for (sz pos = 0U; pos < ur.size(); pos += ch) {
        const sz n = std::min(ch, ur.size() - pos);
        cp(c.perm, ur.data() + pos, n * 4U, kH2D, c.s);
        c.gv.row_idx = c.perm;
        kernels::launch_v71_gather_unpack_mb({static_cast<int>(n), c.ccap}, c.gv, c.s);
        cp(h_tok.data(), c.gv.dst_tok_f32, n * 2496U * 4U, kD2H, c.s);
        cuda_check(cudaStreamSynchronize(c.s), "ppo v71 grp unpack");
        for (sz i = 0U; i < n; ++i) {
            const auto row = static_cast<sz>(ur[pos + i]);
            const auto sl = static_cast<sz>(sl_a[row]);
            const sz ri = std::min<sz>(rid_a[row], 15U);
            const float* tk = h_tok.data() + i * 2496U;
            V71KyokuState s{static_cast<u8>(ri), c15(tk[2444] * 8.0F), c15(tk[2445] * 4.0F), {}};
            for (int rl = 0; rl < 4; ++rl) {
                const auto v = static_cast<double>(tk[static_cast<sz>(34 + rl) * 64U + 13U]);
                s.scores[static_cast<sz>((seat_a[row] + rl) & 3)] =
                    25000 + static_cast<std::int32_t>(std::lround(v * 8192.0));
            }
            ks[sl * 16U + ri] = s;
            if (std::cmp_less(sl, c.sp_g)) {
                std::array<u8, 4> fr{};
                for (sz q = 0U; q < 4U; ++q) {
                    const u8 rk = rk4[sl * 4U + q];
                    fr[q] = (rk >= 1U && rk <= 4U) ? static_cast<u8>(rk - 1U) : u8{0U};
                }
                tr.push_back({s, fr});
            }
        }
    }
    const std::array<u64, 3> dm{nd, tg, g};
    const std::array<const void*, 6> pt{ks.data(), &tr, kh.data(), sl_a, seat_a, dm.data()};
    float* kp = c.h_f.data() + nd * 9U;
    const bool ok = h3_v71_grp_fin(c.grp, c.opt, pt.data(), kp);
    cp(c.arch.kyoku_term_p4, kp, ok ? (nd * 16U) : 0U, kH2D, c.s);
    return ok;
}

bool try_opt_step(Ctx& c, bool ip, V71OptimConfig cfg, int acc, double& gn) {
    V71PolicyParams& p = *c.m[ip ? 3U : 0U];
    V71OptimState& op = *c.op[ip ? 1U : 0U];
    cfg.kind = ip ? OptimizerKind::CautiousAdamW : cfg.kind;
    if (acc > 1) {
        const float sc = 1.0F / static_cast<float>(acc);
        detail::v71_bc_scale_f32_inplace(op.grad_base(), p.total_numel(), sc, c.s);
    }
    const u32 prev = op.step();
    c.trainer.optimizer_step(p, op, cfg, ip ? nullptr : c.m[1], c.s);
    float gnsq = 0.0F;
    u32 nf = 0U;
    cp(&gnsq, op.grad_norm_sq(), 4U, kD2H, c.s);
    cp(&nf, op.nonfinite_flag(), 4U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 opt sync");
    if (nf != 0U || !std::isfinite(gnsq)) {
        op.set_step(prev);
        op.zero_grad(c.s);
        return false;
    }
    gn = std::sqrt(std::max(0.0, double{gnsq}));
    return true;
}

void train_priv_mb(Ctx& c, int b, bool first) {
    kernels::V71RlLossConfig lc{};
    tie(lc.value_coef, lc.critic_only) = tuple{c.opt->value_coef, true};
    for (int s0 = 0; c.m[3] != nullptr && s0 < b; s0 += c.pmb) {
        const int pb = std::min(c.pmb, b - s0);
        const auto u = static_cast<sz>(s0);
        const float* tk = c.gv.dst_tok_f32 + u * 2496U;
        const float* pr = c.gv.dst_priv + u * 160U;
        const FI fi{tk, nullptr, nullptr, nullptr, pr, pb, 0, 0};
        c.trainer.forward(*c.m[3], *c.ptws, fi, c.s);
        lc.batch = pb;
        kernels::V71RlLossViews lv{};
        tie(lv.value_4c, lv.ret_v4, lv.critic_weight, lv.d_value_4c) =
            tuple{c.ptws->value_4c, c.gv.dst_ret_v4 + u * 4U, c.gv.dst_cw + u, c.d_pv4};
        kernels::launch_v71_rl_dapo_cispo_kl_loss(lc, lv, c.s);
        V71BackwardGrads bg{};
        tie(bg.d_value_4c, bg.zero_grad_first) = tuple{c.d_pv4, first && s0 == 0};
        c.trainer.backward(*c.m[3], *c.ptws, *c.op[1], fi, bg, c.s);
    }
}

void probe_g1(Ctx& c, int lb, double* f, u64* u) {
    const int bp = std::min(lb, 64);
    if (bp <= 0) {
        return;
    }
    const auto& cfg = c.m[0]->config();
    const auto nh = static_cast<sz>(cfg.heads);
    const sz tot = static_cast<sz>(cfg.depth) * nh;
    std::vector<float> hg(tot * 4U);
    cuda_check(cudaMemsetAsync(c.d_g1, 0, tot * 16U, c.s), "ppo v71 zero g1");
    for (int l = 0; l < cfg.depth; ++l) {
        const auto& bk = c.tws->blocks[static_cast<sz>(l)];
        float* dg = c.d_g1 + static_cast<sz>(l) * nh * 4U;
        const AV av{bk.q_norm, bk.k_norm, bk.qgkv, c.tws->dx_tmp0, nullptr, nullptr, dg};
        kernels::launch_v71_attn_g1_fwd({bp, 39, cfg.heads, cfg.head_dim(), true}, av, c.s);
    }
    cp(hg.data(), c.d_g1, tot * 16U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 g1 sync");
    const auto en = static_cast<double>(bp * 39 * cfg.head_dim());
    const auto lim = static_cast<float>(0.99 * en);
    double mstd = 1.0e9;
    for (sz i = 0U; i < tot; ++i) {
        const float* q = hg.data() + i * 4U;
        const double mn = double{q[0]} / en;
        const double sd = std::sqrt(std::max(0.0, double{q[1]} / en - mn * mn));
        mstd = std::min(mstd, sd);
        u[3] += (sd < 0.01 || q[2] > lim || q[3] > lim) ? 1U : 0U;
    }
    f[45] = (mstd < 1.0e8) ? mstd : 0.0;
}

void finish_step(Ctx& c, const V71OptimConfig& oc, int acc, int ep, bool bel, double* f, u64* u) {
    double gn = 0.0;
    const bool ok = try_opt_step(c, false, oc, acc, gn);
    if (u[2] == 0U && ep == 0 && acc > 0 && c.h_met[kRlMetActorRows] > 0.0F) {
        f[33] = double{c.h_met[kRlMetEp0InitKl]} / double{c.h_met[kRlMetActorRows]};
    }
    if (!ok) {
        ++u[7];
    } else {
        const auto& o = *c.opt;
        tie(f[36], f[37], f[38]) = tuple{gn, f[37] + gn, std::max(f[38], gn)};
        u[0] += (o.max_grad_norm > 0.0F && gn > double{o.max_grad_norm}) ? 1U : 0U;
        ++u[2];
        const sz nk = bel ? kMetS : static_cast<sz>(kRlLossMetricCount);
        for (int a = 0; a < acc; ++a) {
            const float* hm = c.h_met.data() + static_cast<sz>(a) * kMetS;
            for (sz k = 0U; k < nk; ++k) {
                f[k] += double{hm[k]};
            }
            const float r0 = hm[kRlMetRatioMin];
            f[34] = (r0 > 0.0F && r0 < 1.0e8F) ? std::min(f[34], double{r0}) : f[34];
            f[35] = std::max(f[35], double{hm[kRlMetRatioMax]});
            u[1] += bel ? 1U : 0U;
        }
        const sz n = c.m[0]->total_numel();
        kernels::launch_v71_ema_update(c.m[2]->f32_base(), c.m[0]->f32_base(), n, o.ema_decay, c.s);
        if (c.m[2]->precision() == PrecisionMode::Bf16Sr) {
            c.m[2]->sync_bf16_from_f32(false, 0ULL, c.op[0]->step(), c.s);
        }
    }
    if (c.m[3] != nullptr) {
        (void)try_opt_step(c, true, oc, acc, gn);
    }
}

void run_epochs(Ctx& c, u32 n_dec, u64 gs, float lr, bool co, double* f, u64* u) {
    const auto& o = *c.opt;
    const auto& cfg = c.m[0]->config();
    const bool bel = !co && (c.bv.d_losses_out != nullptr);
    V71OptimConfig oc{};
    tie(oc.kind, oc.lr_enc, oc.lr_scorer, oc.lr_critic, oc.beta1, oc.beta2) =
        tuple{o.optimizer, lr * o.enc_lr_scale, lr, lr * o.critic_lr_scale, o.beta1, o.beta2};
    tie(oc.weight_decay, oc.max_grad_norm, oc.grad_accum, oc.sr_seed) =
        tuple{o.weight_decay, o.max_grad_norm, o.grad_accum, derive_seed(gs, "v71/sr", 0U)};
    kernels::V71RlLossConfig lc{};
    tie(lc.cand_cap, lc.clip_lo, lc.clip_hi, lc.use_cispo, lc.kl_bc_coef, lc.kl_ema_coef) =
        tuple{c.ccap, o.clip_lo, o.clip_hi, o.use_cispo, o.kl_bc_coef, o.kl_ema_coef};
    tie(lc.ent_disc_coef, lc.ent_call_coef, lc.ent_riichi_coef) =
        tuple{o.ent_disc_coef, o.ent_call_coef, o.ent_riichi_coef};
    tie(lc.value_coef, lc.chord_coef, lc.critic_only) = tuple{o.value_coef, o.chord_coef, co};
    tie(f[34], f[35]) = tuple{1.0e9, 0.0};
    const auto nd = static_cast<sz>(n_dec);
    const u8* lc_a = c.h_u8.data() + nd * 3U;
    std::vector<u32> hp(nd);
    cuda_check(cudaMemsetAsync(c.meta, 0, 8U, c.s), "ppo v71 zero meta");
    int last_b = 0;
    for (int ep = 0; ep < o.epochs; ++ep) {
        std::ranges::iota(hp, 0U);
        cli::fast_shuffle_u32(hp.data(), nd, derive_seed(gs, "v71/perm", static_cast<u64>(ep)));
        cp(c.perm, hp.data(), nd * 4U, kH2D, c.s);
        int acc = 0;
        const auto mbu = static_cast<u32>(o.minibatch);
        for (u32 pos = 0U; pos < n_dec; pos += mbu) {
            const auto b = static_cast<int>(std::min(mbu, n_dec - pos));
            last_b = b;
            sz suma = 0U;
            for (int i = 0; i < b; ++i) {
                suma += static_cast<sz>(lc_a[hp[pos + static_cast<u32>(i)]]);
            }
            const auto tc = static_cast<int>(std::min<sz>(suma, static_cast<sz>(c.ccap)));
            c.gv.row_idx = c.perm + pos;
            kernels::launch_v71_gather_unpack_mb({b, c.ccap}, c.gv, c.s);
            const auto& g = c.gv;
            const FI fi{g.dst_tok_f32, g.dst_desc, g.dst_off, g.dst_lc, nullptr, b, tc, c.ccap};
            c.trainer.forward(*c.m[0], *c.tws, fi, c.s);
            lc.batch = b;
            kernels::launch_v71_rl_dapo_cispo_kl_loss(lc, c.lv, c.s);
            float* hm = c.h_met.data() + static_cast<sz>(acc) * kMetS;
            cp(hm, c.lv.d_metrics, static_cast<sz>(kRlLossMetricCount) * 4U, kD2H, c.s);
            if (bel) {
                cuda_check(cudaMemsetAsync(c.bv.d_losses_out, 0, 12U, c.s), "ppo v71 zero bl");
                const BC bc{b, cfg.belief_rank, o.w_b1_rl, o.w_b2a_rl, o.w_b2b_rl, 0.F, 0.F, 21, 4};
                kernels::launch_v71_belief_loss_bwd(bc, c.bv, c.s);
                cp(hm + kRlLossMetricCount, c.bv.d_losses_out, 12U, kD2H, c.s);
            }
            V71BackwardGrads bg{};
            tie(bg.d_logits, bg.d_value_4c, bg.zero_grad_first) =
                tuple{c.lv.d_logits, c.lv.d_value_4c, acc == 0};
            bg.d_b1_logits = bel ? c.bv.db1_logits : nullptr;
            bg.d_b2a_logits = bel ? c.bv.db2a_logits : nullptr;
            bg.d_b2b_logits = bel ? c.bv.db2b_logits : nullptr;
            c.trainer.backward(*c.m[0], *c.tws, *c.op[0], fi, bg, c.s);
            train_priv_mb(c, b, acc == 0);
            if (++acc >= o.grad_accum || (pos + static_cast<u32>(b)) >= n_dec) {
                finish_step(c, oc, acc, ep, bel, f, u);
                acc = 0;
            }
        }
    }
    u32 ov = 0U;
    cp(&ov, c.meta + 1, 4U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 ov sync");
    tie(u[8], u[9]) = tuple{u[8] + ov, c.op[0]->step()};
    tie(f[34], f[35]) = tuple{(f[34] < 1.0e8) ? f[34] : 1.0, (f[35] > 0.0) ? f[35] : 1.0};
    probe_g1(c, last_b, f, u);
}

}  // namespace

extern "C" void* h3_v71_ppo_new(const void* op, const void* tb, void* s, int sp, int lg, void** p) {
    auto c = std::make_unique<Ctx>();
    const auto& o = *static_cast<const V71PpoOptions*>(op);
    tie(c->opt, c->tables, c->s, c->sp_g, c->lg_g) =
        tuple{&o, static_cast<const mahcu::Tables*>(tb), static_cast<cudaStream_t>(s), sp, lg};
    for (sz i = 0U; i < 4U; ++i) {
        c->m[i] = static_cast<V71PolicyParams*>(p[i]);
    }
    tie(c->op[0], c->op[1]) =
        tuple{static_cast<V71OptimState*>(p[4]), static_cast<V71OptimState*>(p[5])};
    c->grp = static_cast<V71GrpMarkovTable*>(p[6]);
    c->pool = static_cast<V71PfspPool*>(p[7]);
    c->runner = static_cast<V71PolicyRunner*>(p[8]);
    const auto cd = static_cast<u32>(std::max(4096, sp * 512 + lg * 160));
    c->arch = V71SemiMdpArchive(cd, cd * 12U, std::max(1, sp + lg));
    if (sp > 0) {
        mahcu::EngineConfig ec{};
        tie(ec.fused_riichi, ec.crn_round_wall_key) = tuple{true, o.crn_group > 1};
        c->sp_b = std::make_unique<mahcu::CudaBatch>(*c->tables, ec, sp, o.seed);
    }
    const auto& ac = c->m[0]->config();
    const V71ModelConfig* pc = (c->m[3] != nullptr) ? &c->m[3]->config() : nullptr;
    c->sp_col = std::make_unique<V71RolloutCollector>(ac, std::max(1, sp), o.precision, pc);
    c->lg_col = std::make_unique<V71LeagueRolloutCollector>(ac, std::max(1, lg), o.precision, pc);
    const int mb = o.minibatch;
    c->ccap = std::max(compute_safe_cand_cap(std::min(mb, 256)), mb * 16);
    c->tws = std::make_unique<V71TrainWorkspace>(ac, mb, c->ccap, o.precision);
    if (c->m[3] != nullptr) {
        c->pmb = std::min(mb, 256);
        c->ptws = std::make_unique<V71TrainWorkspace>(c->m[3]->config(), c->pmb, 0, o.precision);
    }
    const auto bu = static_cast<sz>(mb);
    const auto cu = static_cast<sz>(c->ccap);
    const bool bel = ac.enable_belief_heads && (o.w_b1_rl + o.w_b2a_rl + o.w_b2b_rl > 0.0F);
    const sz bb = bel ? bu : 0U;
    auto& g = c->gv;
    auto& lv = c->lv;
    auto& bv = c->bv;
    for (int pass = 0; pass < 2; ++pass) {
        ArenaPlanner ap;
        const bool ok = (pass == 1);
        rp(ap, c->arena, bu * 2496U, ok, g.dst_tok_f32);
        rp(ap, c->arena, cu * 16U, ok, g.dst_desc);
        rp(ap, c->arena, bu, ok, g.dst_off, g.dst_lc, g.dst_ch, g.dst_win, g.dst_cat);
        rp(ap, c->arena, bu, ok, g.dst_old_logp, g.dst_adv, g.dst_aw, g.dst_cw);
        rp(ap, c->arena, bu * 4U, ok, g.dst_ret_v4, lv.d_value_4c, c->d_pv4);
        rp(ap, c->arena, cu, ok, lv.d_logits);
        rp(ap, c->arena, (o.kl_bc_coef > 0.0F) ? cu : 0U, ok, g.dst_anchor_lp);
        rp(ap, c->arena, (o.kl_ema_coef > 0.0F) ? cu : 0U, ok, g.dst_ema_lp);
        rp(ap, c->arena, (c->m[3] != nullptr) ? bu * 160U : 0U, ok, g.dst_priv);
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
    tie(g.src_anchor_lp, g.src_ema_lp, g.src_priv) =
        tie(a.anchor_cand_logp, a.ema_cand_logp, a.priv_f32);
    tie(g.src_b1, g.src_b2a, g.src_b2b) = tie(a.b1_owner_u8, a.b2a_tenpai_u8, a.b2b_waits_u64);
    tie(bv.b1_logits, bv.b1_target, bv.b2a_logits) = tie(w.b1_logits, g.dst_b1, w.b2a_logits);
    tie(bv.b2a_target, bv.b2b_logits, bv.b2b_wait_mask) = tie(g.dst_b2a, w.b2b_logits, g.dst_b2b);
    tie(lv.logits, lv.offsets, lv.legal_count, lv.chosen_idx) =
        tie(w.logits, g.dst_off, g.dst_lc, g.dst_ch);
    tie(lv.is_win_choice, lv.ent_category, lv.old_logp, lv.adv, lv.actor_weight) =
        tie(g.dst_win, g.dst_cat, g.dst_old_logp, g.dst_adv, g.dst_aw);
    tie(lv.anchor_cand_logp, lv.ema_cand_logp, lv.value_4c, lv.ret_v4, lv.critic_weight) =
        tie(g.dst_anchor_lp, g.dst_ema_lp, w.value_4c, g.dst_ret_v4, g.dst_cw);
    c->h_u8.resize(static_cast<sz>(cd) * 4U);
    c->h_f.resize(static_cast<sz>(cd) * 13U);
    c->h_met.resize(static_cast<sz>(std::max(1, o.grad_accum)) * kMetS);
    return c.release();
}

extern "C" void h3_v71_ppo_del(void* ctx) noexcept {
    delete static_cast<Ctx*>(ctx);
}

extern "C" void h3_v71_ppo_run(void* p, int gi, const u64* gr, double* f, u64* u) {
    auto& c = *static_cast<Ctx*>(p);
    std::fill_n(f, 46U, 0.0);
    std::fill_n(u, 13U, 0U);
    const auto& o = *c.opt;
    auto& a = c.arch;
    auto& act = *c.m[0];
    auto& run = *c.runner;
    const float lam = (gi * 3 < o.generations)
        ? o.ppo_lambda_p1
        : ((gi * 3 < 2 * o.generations) ? o.ppo_lambda_p2 : o.ppo_lambda_p3);
    const bool co = std::cmp_less(gr[0], std::max(0, o.critic_warmup_gens));
    if (o.critic_warmup_gens > 0 && std::cmp_equal(gr[0], o.critic_warmup_gens)) {
        c.op[0]->reset_moments(c.s);
    }
    const float lr = cli::cosine_decay_scalar(o.lr, o.min_lr, gr[0], gr[1]);
    tie(f[31], f[32]) = tuple{double{lam}, double{lr}};
    tie(u[4], u[5], u[12]) =
        tuple{static_cast<u64>(c.sp_g), static_cast<u64>(c.lg_g), co ? u64{1U} : u64{0U}};
    const u64 gs = derive_seed(o.seed, "v71/ppo/gen", gr[0]);
    const float tmp = o.temperature;
    auto* pr = c.m[3];
    a.reset_cursors(c.s);
    if (c.sp_g > 0) {
        std::vector<u64> lseeds(static_cast<sz>(c.sp_g));
        cli::fill_generation_seeds(lseeds, gs, "v71/sp", o.crn_group);
        const auto s0 = derive_seed(gs, "v71/sp/act", 0U);
        const auto* ls = lseeds.data();
        const auto ss = c.sp_col->collect_self_play(*c.sp_b, act, run, a, ls, s0, tmp, pr, c.s);
        u[8] += ss.cand_overflows;
    }
    if (c.lg_g > 0) {
        const auto s0 = derive_seed(gs, "v71/pfsp", 0U);
        const auto s1 = derive_seed(gs, "v71/lg/act", 0U);
        const auto ch = c.pool->sample_sub_cohorts(c.lg_g, o.league_sub_cohorts, s0, c.s);
        const auto& tb = *c.tables;
        auto r = c.lg_col->collect_pfsp_cohorts(tb, act, run, a, ch, s1, tmp, c.sp_g, pr, c.s);
        u[8] += r.cand_overflows;
        for (sz k = 0U; k < ch.size() && k < kPfspMaxSubCohorts; ++k) {
            if (r.sub_games[k] > 0) {
                const double mr = r.sub_focal_mean_rank[k];
                c.pool->record_cohort_result(ch[k].opp_name, r.sub_games[k], mr);
            }
        }
    }
    std::array<u32, 4> cur{};
    cp(cur.data(), a.d_cursors, 16U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 cur sync");
    const u32 n_dec = std::min(cur[0], a.cap_dec);
    tie(u[6], u[10]) = tuple{n_dec, c.pool->size()};
    if (n_dec == 0U) {
        tie(f[34], f[35]) = tuple{1.0, 1.0};
        return;
    }
    if (o.kl_bc_coef > 0.0F) {
        c.sp_col->compute_ref_cand_logp(*c.m[1], run, a, n_dec, a.anchor_cand_logp, c.s);
    }
    if (o.kl_ema_coef > 0.0F) {
        c.sp_col->compute_ref_cand_logp(*c.m[2], run, a, n_dec, a.ema_cand_logp, c.s);
    }
    const auto nd = static_cast<sz>(n_dec);
    const int ng = c.sp_g + c.lg_g;
    std::vector<u16> h_slot(nd);
    std::vector<u8> h_rk4(static_cast<sz>(ng) * 4U);
    cp(h_slot.data(), a.slot, nd * 2U, kD2H, c.s);
    cp(c.h_u8.data(), a.seat, nd, kD2H, c.s);
    cp(c.h_u8.data() + nd, a.round_id, nd, kD2H, c.s);
    cp(c.h_u8.data() + nd * 2U, a.step_flags, nd, kD2H, c.s);
    cp(c.h_u8.data() + nd * 3U, a.legal_count, nd, kD2H, c.s);
    cp(c.h_f.data(), a.old_value4, nd * 16U, kD2H, c.s);
    cp(h_rk4.data(), a.d_ranks4, static_cast<sz>(ng) * 4U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 meta d2h");
    const bool kgrp = fill_grp(c, nd, gr[0], h_slot.data(), h_rk4.data());
    u[11] = c.grp->online_sample_count();
    const auto ni = static_cast<int>(n_dec);
    const float gb = kgrp ? o.grp_blend : 0.0F;
    const kernels::V71RlAdvConfig ac{ng, ni, o.crn_group, o.gamma, o.gae_lambda, lam, gb, 1.0e-4F};
    kernels::V71RlAdvViews av{};
    tie(av.traj_head, av.prev_dec, av.legal_count, av.round_id, av.step_flags) =
        tie(a.traj_head, a.prev_dec, a.legal_count, a.round_id, a.step_flags);
    tie(av.slot, av.seat, av.old_value4, av.kyoku_term_p4, av.ranks4) =
        tuple{a.slot, a.seat, a.old_value4, kgrp ? a.kyoku_term_p4 : nullptr, a.d_ranks4};
    tie(av.adv_out, av.ret_v4_out, av.actor_weight_out) = tie(a.adv, a.ret_v4, a.actor_weight);
    tie(av.critic_weight_out, av.sigma_sp_buf) = tie(a.critic_weight, a.d_sigma_sp);
    kernels::launch_v71_semi_mdp_gae_grp(ac, av, c.s);
    kernels::launch_v71_kyoku_crn_loo_shrink(ac, av, c.s);
    kernels::launch_v71_dr_grpo_norm(ac, av, c.s);
    cp(c.h_f.data() + nd * 4U, a.ret_v4, nd * 16U, kD2H, c.s);
    cp(c.h_f.data() + nd * 8U, a.critic_weight, nd * 4U, kD2H, c.s);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 adv sync");
    h3_v71_critic_diag(c.h_f.data(), c.h_u8.data(), ni, lam, f);
    run_epochs(c, n_dec, gs, lr, co, f, u);
}

}  // namespace hydra3::v71
