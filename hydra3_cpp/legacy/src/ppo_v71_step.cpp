#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"
#include "v71_ppo_graph_h100.hpp"
#include "v71_ppo_internal.hpp"

namespace hydra3::v71 {
namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}  // namespace detail

namespace ppo_detail {

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using FI = V71ForwardInputs;
using BC = kernels::BeliefV71Config;
using P4 = std::array<float, 4>;
using VF = std::vector<float>;
using std::tie;
using std::tuple;

constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;
constexpr sz kMetS = static_cast<sz>(kRlLossMetricCount) + 3U;

template <typename T>
struct PinnedStepBuf {
    T* ptr = nullptr;
    sz cap = 0U;

    PinnedStepBuf() = default;

    ~PinnedStepBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }

    PinnedStepBuf(const PinnedStepBuf&) = delete;
    PinnedStepBuf& operator=(const PinnedStepBuf&) = delete;
    PinnedStepBuf(PinnedStepBuf&&) = delete;
    PinnedStepBuf& operator=(PinnedStepBuf&&) = delete;

    void alloc(sz n) {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0U;
        }
        if (n > 0U) {
            cuda_check(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault), "ppo pin alloc");
            cap = n;
        }
    }
};

template <class... Ts>
void reserve_or_bind(ArenaPlanner& p, GpuArena& a, sz n, bool bind, Ts*&... qs) {
    if (n > 0U) {
        ((qs = bind ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

[[nodiscard]] int select_ppo_cand_bucket(int b, int tc, int ccap) noexcept {
    const auto b64 = static_cast<std::int64_t>(b);
    const auto cap64 = static_cast<std::int64_t>(ccap);
    const std::array<int, 3U> kBuckets{
        static_cast<int>(std::min<std::int64_t>(b64 * 10, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 12, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 16, cap64)),
    };
    for (const int c : kBuckets) {
        if (c >= tc && c > 0) {
            return c;
        }
    }
    return ccap;
}

struct PpoActorGraphKey {
    int bucket_cap = 0;
    int batch = 0;
    int acc = 0;
    int belief_rank = 0;
    int prec = 0;
    bool bel = false;
    bool use_act_v = false;
    bool co = false;
    bool residual_critic = false;
    bool use_cispo = false;
    std::array<u32, 14U> fbits{};
    std::array<const void*, 10U> ptrs{};

    [[nodiscard]] bool operator==(const PpoActorGraphKey&) const noexcept = default;
};

}  // namespace

struct V71PpoStepRunner::Impl {
    const V71PpoOptions* opt = nullptr;
    const mahcu::Tables* tables = nullptr;
    cudaStream_t s = nullptr;
    V71PpoStepRefs refs{};
    int sp_g = 0;
    int lg_g = 0;
    int ccap = 0;
    bool bel = false;
    bool ep0 = false;

    V71SemiMdpArchive arch;
    std::unique_ptr<mahcu::CudaBatch> sp_b;
    std::unique_ptr<V71RolloutCollector> sp_col;
    std::unique_ptr<V71LeagueRolloutCollector> lg_col;
    V71PolicyTrainer trainer{query_device_profile().cublas_ws_bytes, false};
    std::unique_ptr<V71TrainWorkspace> tws;
    GpuArena arena;
    kernels::V71MbGatherViews gv{};
    kernels::V71RlLossViews lv{};
    kernels::BeliefV71LossViews bv{};
    float* d_g1 = nullptr;
    float* d_met_stage = nullptr;
    u32* perm = nullptr;
    u32* d_mb_idx = nullptr;
    u32* meta = nullptr;
    bool is_h100 = false;
    bool scorer_zeroed = false;

    V71PpoGrpScratch grp_scratch{};
    std::vector<u8> h_u8;
    VF h_f;
    PinnedStepBuf<float> h_met_pin;
    PinnedStepBuf<u32> h_u32_pin;
    // Declared last so CUDA graph execs are destroyed before arena/tws/trainer.
    H100MicroGraphCache<PpoActorGraphKey, 32U> actor_graphs;

    void cp(void* d, const void* src, sz n, cudaMemcpyKind k) const {
        if (n > 0U) {
            cuda_check(cudaMemcpyAsync(d, src, n, k, s), "ppo v71 memcpy");
        }
    }

    void finish_step(u64 gs, float blr, int acc, int ep, bool co, V71PpoGenMetrics& out);
    void run_epochs(
        u32 nd32,
        u64 gs,
        float blr,
        const V71RlPhaseValues& ph,
        bool co,
        bool hg,
        V71PpoGenMetrics& out
    );
};

void V71PpoStepRunner::Impl::finish_step(
    u64 gs,
    float blr,
    int acc,
    int ep,
    bool co,
    V71PpoGenMetrics& out
) {
    const V71PpoOptions& o = *opt;
    V71PolicyParams& p = *refs.actor;
    V71OptimState& op = *refs.actor_opt;
    const auto nxt = static_cast<float>(static_cast<u64>(op.step()) + 1U);
    const float ws =
        (o.warmup_steps > 0) ? std::min(1.0F, nxt / static_cast<float>(o.warmup_steps)) : 1.0F;
    const float lr = blr * ws;
    out.eff_lr = double{lr};
    const float lr_enc = co ? 0.0F : (lr * o.enc_lr_scale);
    const float lr_scr = co ? 0.0F : lr;
    const float lr_crt = (refs.priv_critic != nullptr) ? 0.0F : (lr * o.critic_lr_scale);
    V71OptimConfig oc{};
    tie(oc.kind, oc.lr_enc, oc.lr_scorer, oc.lr_critic, oc.beta1, oc.beta2) =
        tuple{o.optimizer, lr_enc, lr_scr, lr_crt, o.beta1, o.beta2};
    tie(oc.weight_decay, oc.max_grad_norm, oc.grad_accum, oc.sr_seed) =
        tuple{o.weight_decay, o.max_grad_norm, o.grad_accum, derive_seed(gs, "v71/sr", 0U)};
    if (acc > 1) {
        const float sc = 1.0F / static_cast<float>(acc);
        detail::v71_bc_scale_f32_inplace(op.grad_base(), p.total_numel(), sc, s);
    }
    const u32 prev = op.step();
    trainer.optimizer_step(p, op, oc, refs.anchor, s);
    const sz met_n = static_cast<sz>(acc) * kMetS;
    cp(h_met_pin.ptr, d_met_stage, met_n * 4U, kD2H);
    cp(h_met_pin.ptr + met_n, op.grad_norm_sq(), 4U, kD2H);
    cp(h_u32_pin.ptr, op.nonfinite_flag(), 4U, kD2H);
    cuda_check(cudaStreamSynchronize(s), "ppo v71 opt sync");
    const float gnsq = h_met_pin.ptr[met_n];
    const u32 nf = h_u32_pin.ptr[0];
    if (!ep0 && out.updates == 0U && ep == 0 && acc > 0) {
        double kl_sum = 0.0;
        double row_sum = 0.0;
        for (int a = 0; a < acc; ++a) {
            const float* hm = h_met_pin.ptr + static_cast<sz>(a) * kMetS;
            kl_sum += double{hm[kRlMetEp0InitKl]};
            row_sum += double{hm[kRlMetActorRows]};
        }
        if (row_sum > 0.0) {
            out.ep0_init_kl = kl_sum / row_sum;
        }
        ep0 = true;
    }
    if (nf != 0U || !std::isfinite(gnsq)) {
        op.set_step(prev);
        op.zero_grad(s);
        ++out.nonfinite_skips;
        return;
    }
    const double gn = std::sqrt(std::max(0.0, double{gnsq}));
    out.grad_norm_last = gn;
    out.grad_norm_sum += gn;
    out.grad_norm_max = std::max(out.grad_norm_max, gn);
    out.grad_clipped_steps += (o.max_grad_norm > 0.0F && gn > double{o.max_grad_norm}) ? 1U : 0U;
    out.belief_mbs += bel ? static_cast<u64>(acc) : 0U;
    ++out.updates;
    for (int a = 0; a < acc; ++a) {
        const float* hm = h_met_pin.ptr + static_cast<sz>(a) * kMetS;
        for (sz k = 0U; k < static_cast<sz>(kRlLossMetricCount); ++k) {
            out.rl_loss[k] += double{hm[k]};
        }
        if (bel) {
            out.b1_loss_sum += double{hm[kRlLossMetricCount]};
            out.b2a_loss_sum += double{hm[kRlLossMetricCount + 1]};
            out.b2b_loss_sum += double{hm[kRlLossMetricCount + 2]};
        }
        const float r0 = hm[kRlMetRatioMin];
        if (r0 > 0.0F && r0 < 1.0e8F) {
            out.ratio_min = std::min(out.ratio_min, double{r0});
        }
        out.ratio_max = std::max(out.ratio_max, double{hm[kRlMetRatioMax]});
    }
}

void V71PpoStepRunner::Impl::run_epochs(
    u32 nd32,
    u64 gs,
    float blr,
    const V71RlPhaseValues& ph,
    bool co,
    bool hg,
    V71PpoGenMetrics& out
) {
    const V71PpoOptions& o = *opt;
    const V71ModelConfig& cfg = refs.actor->config();
    bel = !co && (bv.d_losses_out != nullptr) && (ph.w_b1 + ph.w_b2a + ph.w_b2b > 0.0F);
    ep0 = false;
    const P4 ea = (refs.ent_state != nullptr)
        ? refs.ent_state->alpha
        : P4{o.ent_disc_coef, o.ent_call_coef, o.ent_riichi_coef, o.ent_kan_coef};
    const bool use_act_v = (refs.priv_critic == nullptr) && (o.value_coef > 0.0F);
    kernels::V71RlLossConfig lc{};  // A2-C8: chord_coef=0, chord_off_policy=false on PPO pass.
    tie(lc.cand_cap, lc.clip_lo, lc.clip_hi, lc.use_cispo, lc.kl_bc_coef, lc.kl_ema_coef) =
        tuple{ccap, o.clip_lo, o.clip_hi, o.use_cispo, ph.kl_bc, ph.kl_ema};
    tie(lc.ent_disc_coef, lc.ent_call_coef, lc.ent_riichi_coef, lc.ent_kan_coef) =
        tuple{ea[0], ea[1], ea[2], ea[3]};
    tie(lc.value_coef, lc.critic_only, lc.dual_clip, lc.residual_critic, lc.ppo_lambda) = tuple{
        use_act_v ? o.value_coef : 0.0F,
        co,
        o.dual_clip,
        hg && (arch.kyoku_start_p4 != nullptr),
        ph.lambda_sp
    };
    kernels::V71RlLossViews cur_lv = lv;
    cur_lv.kyoku_start_p4 = lc.residual_critic ? gv.dst_kyoku_start_p4 : nullptr;
    if (!use_act_v) {
        cur_lv.d_value_4c = nullptr;
    }
    if (co) {
        cur_lv.d_logits = nullptr;
    }
    out.ratio_min = 1.0e9;
    out.ratio_max = 0.0;
    const auto nd = static_cast<sz>(nd32);
    const u8* lc_a = h_u8.data() + nd * 3U;
    std::vector<u32> hp(nd);
    cuda_check(cudaMemsetAsync(meta, 0, 8U, s), "ppo v71 zero meta");
    if (is_h100 && !scorer_zeroed && tws) {
        const auto w = static_cast<sz>(cfg.width);
        const auto mc = static_cast<sz>(std::max(tws->max_cands, 0));
        const std::array<std::pair<void*, sz>, 4U> sbufs{{
            {tws->edit_in, mc * 6U * w * sizeof(float)},
            {tws->desc_in, mc * 4U * w * sizeof(float)},
            {tws->edit_in_bf16, mc * 6U * w * sizeof(__nv_bfloat16)},
            {tws->desc_in_bf16, mc * 4U * w * sizeof(__nv_bfloat16)},
        }};
        for (const auto& [ptr, bytes] : sbufs) {
            if (ptr != nullptr && bytes > 0U) {
                cuda_check(cudaMemsetAsync(ptr, 0, bytes, s), "ppo v71 zero scorer");
            }
        }
        scorer_zeroed = true;
    }
    int last_b = 0;
    const int min_tail = std::max(1, o.grad_accum / 2);
    for (int ep = 0; ep < o.epochs; ++ep) {
        std::ranges::iota(hp, 0U);
        cli::fast_shuffle_u32(hp.data(), nd, derive_seed(gs, "v71/perm", static_cast<u64>(ep)));
        cp(perm, hp.data(), nd * 4U, kH2D);
        int acc = 0;
        int ep_st = 0;
        const auto mbu = static_cast<u32>(o.minibatch);
        for (u32 pos = 0U; pos < nd32; pos += mbu) {
            if (acc == 0 && o.drop_small_tail && ep_st > 0) {
                const u32 rem_mbs = (nd32 - pos + mbu - 1U) / mbu;
                if (std::cmp_less(rem_mbs, min_tail)) {
                    break;
                }
            }
            const auto b = static_cast<int>(std::min(mbu, nd32 - pos));
            last_b = b;
            sz suma = 0U;
            for (int i = 0; i < b; ++i) {
                suma += lc_a[hp[pos + static_cast<u32>(i)]];
            }
            out.cand_cap_max_cands = std::max(out.cand_cap_max_cands, static_cast<u64>(suma));
            const auto tc = static_cast<int>(std::min<sz>(suma, static_cast<sz>(ccap)));
            auto exec_micro = [&](int fi_tc, int fi_cap) {
                kernels::launch_v71_gather_unpack_mb({b, ccap}, gv, s);
                FI fi{
                    gv.dst_tok_f32,
                    gv.dst_desc,
                    gv.dst_off,
                    gv.dst_lc,
                    nullptr,
                    b,
                    fi_tc,
                    fi_cap
                };
                fi.run_critic = use_act_v;
                fi.run_value_hl = false;
                fi.run_belief_b12 = bel;
                fi.run_belief_b3 = false;
                trainer.forward(*refs.actor, *tws, fi, s);
                kernels::V71RlLossConfig lc_mb = lc;
                lc_mb.batch = b;
                lc_mb.cand_cap = fi_cap;
                kernels::launch_v71_rl_dapo_cispo_kl_loss(lc_mb, cur_lv, s);
                float* dm = d_met_stage + static_cast<sz>(acc) * kMetS;
                cp(dm, cur_lv.d_metrics, static_cast<sz>(kRlLossMetricCount) * 4U, kD2D);
                V71BackwardGrads bg{};
                tie(bg.d_logits, bg.d_value_4c, bg.zero_grad_first, bg.detach_critic_enc) = tuple{
                    co ? nullptr : cur_lv.d_logits,
                    use_act_v ? cur_lv.d_value_4c : nullptr,
                    acc == 0,
                    co
                };
                if (bel) {
                    cuda_check(cudaMemsetAsync(bv.d_losses_out, 0, 12U, s), "ppo v71 zero bl");
                    const BC bc{b, cfg.belief_rank, ph.w_b1, ph.w_b2a, ph.w_b2b, 0.0F, 0.0F, 21, 4};
                    kernels::launch_v71_belief_loss_bwd(bc, bv, s);
                    cp(dm + kRlLossMetricCount, bv.d_losses_out, 12U, kD2D);
                    tie(bg.d_b1_logits, bg.d_b2a_logits, bg.d_b2b_logits) =
                        tie(bv.db1_logits, bv.db2a_logits, bv.db2b_logits);
                }
                trainer.backward(*refs.actor, *tws, *refs.actor_opt, fi, bg, s);
            };
            const bool use_graph =
                is_h100 && (b == o.minibatch) && (tc > 0) && h100_ppo_graphs_enabled(s);
            if (use_graph) {
                const int bcap = select_ppo_cand_bucket(b, tc, ccap);
                cp(d_mb_idx, perm + pos, static_cast<sz>(b) * 4U, kD2D);
                gv.row_idx = d_mb_idx;
                const PpoActorGraphKey key{
                    bcap,
                    b,
                    acc,
                    cfg.belief_rank,
                    static_cast<int>(refs.actor->precision()),
                    bel,
                    use_act_v,
                    co,
                    lc.residual_critic,
                    lc.use_cispo,
                    {std::bit_cast<u32>(lc.clip_lo),
                     std::bit_cast<u32>(lc.clip_hi),
                     std::bit_cast<u32>(lc.kl_bc_coef),
                     std::bit_cast<u32>(lc.kl_ema_coef),
                     std::bit_cast<u32>(lc.ent_disc_coef),
                     std::bit_cast<u32>(lc.ent_call_coef),
                     std::bit_cast<u32>(lc.ent_riichi_coef),
                     std::bit_cast<u32>(lc.ent_kan_coef),
                     std::bit_cast<u32>(lc.value_coef),
                     std::bit_cast<u32>(lc.dual_clip),
                     std::bit_cast<u32>(lc.ppo_lambda),
                     std::bit_cast<u32>(ph.w_b1),
                     std::bit_cast<u32>(ph.w_b2a),
                     std::bit_cast<u32>(ph.w_b2b)},
                    {refs.actor->f32_base(),
                     refs.actor->bf16_base(),
                     refs.actor_opt->grad_base(),
                     tws.get(),
                     d_mb_idx,
                     d_met_stage,
                     cur_lv.d_logits,
                     cur_lv.d_value_4c,
                     cur_lv.kyoku_start_p4,
                     s},
                };
                actor_graphs.run(key, s, [&] {
                    exec_micro(bcap, bcap);
                });
            } else {
                gv.row_idx = perm + pos;
                exec_micro(tc, ccap);
            }
            const bool end = (pos + static_cast<u32>(b)) >= nd32;
            if (++acc >= o.grad_accum || end) {
                if (end && o.drop_small_tail && ep_st > 0 && acc < min_tail) {
                    refs.actor_opt->zero_grad(s);
                } else {
                    finish_step(gs, blr, acc, ep, co, out);
                    ++ep_st;
                }
                acc = 0;
            }
        }
    }
    if (!co && out.updates > 0U && refs.actor_ema != nullptr) {  // A2-C4: actor EMA per gen.
        const sz n = refs.actor->total_numel();
        kernels::launch_v71_ema_update(
            refs.actor_ema->f32_base(),
            refs.actor->f32_base(),
            n,
            o.ema_decay,
            s
        );
        if (refs.actor_ema->precision() == PrecisionMode::Bf16Sr) {
            refs.actor_ema->sync_bf16_from_f32(false, 0ULL, refs.actor_opt->step(), s);
        }
    }
    cp(h_u32_pin.ptr, meta + 1, 4U, kD2H);
    cuda_check(cudaStreamSynchronize(s), "ppo v71 ov sync");
    out.cand_cap_overflow_dec += h_u32_pin.ptr[0];
    out.opt_step = refs.actor_opt->step();
    out.ratio_min = (out.ratio_min < 1.0e8) ? out.ratio_min : 1.0;
    out.ratio_max = (out.ratio_max > 0.0) ? out.ratio_max : 1.0;
    probe_v71_g1_heads(*refs.actor, *tws, d_g1, last_b, s, out);
}

V71PpoStepRunner::V71PpoStepRunner(
    const V71PpoOptions& opt,
    const mahcu::Tables& tables,
    cudaStream_t stream,
    int sp_games,
    int lg_games,
    const V71PpoStepRefs& refs
)
    : impl_(std::make_unique<Impl>()) {
    Impl& c = *impl_;
    c.opt = &opt;
    c.tables = &tables;
    c.s = stream;
    c.refs = refs;
    c.sp_g = sp_games;
    c.lg_g = lg_games;
    c.is_h100 = query_device_profile().is_h100;

    const auto cd = static_cast<u32>(std::max(4096, sp_games * 1024 + lg_games * 256));
    c.arch = V71SemiMdpArchive(cd, cd * 14U, std::max(1, sp_games + lg_games), opt.enable_vrpo);
    if (sp_games > 0) {
        mahcu::EngineConfig ec{};
        tie(ec.fused_riichi, ec.crn_round_wall_key) = tuple{true, opt.crn_group > 1};
        c.sp_b = std::make_unique<mahcu::CudaBatch>(*c.tables, ec, sp_games, opt.seed);
    }
    const V71ModelConfig& ac = c.refs.actor->config();
    const V71ModelConfig* pc =
        (c.refs.priv_critic != nullptr) ? &c.refs.priv_critic->config() : nullptr;
    const int h100_ref_min = query_device_profile().is_h100 ? 512 : 1;
    const int sp_col_games =
        std::max({1, h100_ref_min, std::min(sp_games + lg_games, 512), sp_games});
    c.sp_col = std::make_unique<V71RolloutCollector>(ac, sp_col_games, opt.precision, pc);
    c.lg_col =
        std::make_unique<V71LeagueRolloutCollector>(ac, std::max(1, lg_games), opt.precision, pc);
    c.lg_col->set_crn_group(opt.crn_group);

    const int mb = opt.minibatch;
    c.ccap = std::max(compute_safe_cand_cap(std::min(mb, 256)), mb * 20);
    c.tws = std::make_unique<V71TrainWorkspace>(ac, mb, c.ccap, opt.precision);
    const auto bu = static_cast<sz>(mb);
    const auto cu = static_cast<sz>(c.ccap);
    const bool bel = ac.enable_belief_heads && (opt.w_b1_rl + opt.w_b2a_rl + opt.w_b2b_rl > 0.0F);
    const sz bb = bel ? bu : 0U;
    auto& g = c.gv;
    auto& lv = c.lv;
    auto& bv = c.bv;
    for (const bool bind : {false, true}) {
        ArenaPlanner ap;
        reserve_or_bind(ap, c.arena, bu * 2496U, bind, g.dst_tok_f32);
        reserve_or_bind(ap, c.arena, cu * 16U, bind, g.dst_desc);
        reserve_or_bind(ap, c.arena, bu, bind, g.dst_off, g.dst_lc, g.dst_ch, g.dst_win, g.dst_cat);
        reserve_or_bind(ap, c.arena, bu, bind, g.dst_old_logp, g.dst_adv, g.dst_aw, g.dst_cw);
        reserve_or_bind(
            ap,
            c.arena,
            bu * 4U,
            bind,
            g.dst_ret_v4,
            g.dst_kyoku_start_p4,
            lv.d_value_4c
        );
        reserve_or_bind(ap, c.arena, cu, bind, lv.d_logits);
        reserve_or_bind(ap, c.arena, (opt.kl_bc_coef > 0.0F) ? cu : 0U, bind, g.dst_anchor_lp);
        reserve_or_bind(ap, c.arena, (opt.kl_ema_coef > 0.0F) ? cu : 0U, bind, g.dst_ema_lp);
        reserve_or_bind(ap, c.arena, bb * 34U, bind, g.dst_b1);
        reserve_or_bind(ap, c.arena, bb * 3U, bind, g.dst_b2a, g.dst_b2b, bv.db2a_logits);
        reserve_or_bind(ap, c.arena, bb * 136U, bind, bv.db1_logits);
        reserve_or_bind(ap, c.arena, bb * 102U, bind, bv.db2b_logits);
        reserve_or_bind(ap, c.arena, bel ? 3U : 0U, bind, bv.d_losses_out);
        reserve_or_bind(ap, c.arena, static_cast<sz>(kRlLossMetricCount), bind, lv.d_metrics);
        const sz g1n = std::max<sz>(static_cast<sz>(ac.depth) * static_cast<sz>(ac.heads) * 4U, 4U);
        const sz met_stage_n = static_cast<sz>(std::max(1, opt.grad_accum)) * kMetS;
        reserve_or_bind(ap, c.arena, g1n, bind, c.d_g1);
        reserve_or_bind(ap, c.arena, met_stage_n, bind, c.d_met_stage);
        reserve_or_bind(ap, c.arena, static_cast<sz>(cd), bind, c.perm);
        reserve_or_bind(ap, c.arena, bu, bind, c.d_mb_idx);
        reserve_or_bind(ap, c.arena, 4U, bind, c.meta);
        if (!bind) {
            c.arena.allocate(ap.total_bytes(256U));
        }
    }
    const auto& a = c.arch;
    const auto& w = *c.tws;
    tie(g.src_packed_tok, g.src_desc, g.src_off, g.src_lc, g.src_ch) =
        tie(a.packed_tokens, a.desc_i8, a.offsets, a.legal_count, a.chosen_idx);
    tie(g.src_win, g.src_cat, g.src_old_logp, g.src_adv) =
        tie(a.is_win_choice, a.ent_category, a.old_logp, a.adv);
    tie(g.src_aw, g.src_cw, g.src_ret_v4, g.dst_total_cands, g.dst_overflow_cnt) =
        tuple{a.actor_weight, a.critic_weight, a.ret_v4, c.meta, c.meta + 1};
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
    c.h_u8.resize(static_cast<sz>(cd) * 5U);
    c.h_f.resize(static_cast<sz>(cd) * 9U);
    c.h_met_pin.alloc(static_cast<sz>(std::max(1, opt.grad_accum)) * kMetS + 1U);
    c.h_u32_pin.alloc(8U);
}

V71PpoStepRunner::~V71PpoStepRunner() noexcept = default;
V71PpoStepRunner::V71PpoStepRunner(V71PpoStepRunner&&) noexcept = default;
V71PpoStepRunner& V71PpoStepRunner::operator=(V71PpoStepRunner&&) noexcept = default;

void V71PpoStepRunner::run_generation(
    int local_gen_idx,
    std::uint64_t done_gen,
    std::uint64_t total_gens,
    V71PpoGenMetrics& out
) {
    Impl& c = *impl_;
    out = V71PpoGenMetrics{};
    const V71PpoOptions& o = *c.opt;
    V71SemiMdpArchive& a = c.arch;
    const V71PolicyParams& act = *c.refs.actor;
    V71PolicyRunner& run = *c.refs.runner;
    const V71RlPhaseValues ph = compute_v71_rl_phase(o, done_gen, local_gen_idx, total_gens);
    const auto cwg = static_cast<u64>(std::max(0, o.critic_warmup_gens));
    const bool co = (done_gen < cwg);
    if (cwg > 0U && done_gen == cwg) {
        c.refs.actor_opt->reset_moments(c.s);
    }
    const float blr = cli::cosine_decay_scalar(o.lr, o.min_lr, done_gen, total_gens);
    out.lambda_sp = double{ph.lambda_sp};
    out.lambda_lg = double{ph.lambda_lg};
    out.eff_lr = double{blr};
    out.sp_games = static_cast<u64>(c.sp_g);
    out.lg_games = static_cast<u64>(c.lg_g);
    out.critic_only = co;

    const u64 gs = derive_seed(o.seed, "v71/ppo/gen", done_gen);
    const float tmp = o.temperature;
    const auto* pr_roll =
        (c.refs.priv_ema != nullptr) ? c.refs.priv_ema : c.refs.priv_critic;  // A2-C7
    a.reset_cursors(c.s);
    if (c.sp_g > 0) {
        std::vector<u64> lsd(static_cast<sz>(c.sp_g));
        cli::fill_generation_seeds(lsd, gs, "v71/sp", o.crn_group);
        const u64 s0 = derive_seed(gs, "v71/sp/act", 0U);
        out.cand_cap_overflow_dec +=
            c.sp_col->collect_self_play(*c.sp_b, act, run, a, lsd.data(), s0, tmp, pr_roll, c.s)
                .cand_overflows;
    }
    if (c.lg_g > 0) {
        const u64 s0 = derive_seed(gs, "v71/pfsp", 0U);
        const u64 s1 = derive_seed(gs, "v71/lg/act", 0U);
        const auto ch = c.refs.pool->sample_sub_cohorts(c.lg_g, o.league_sub_cohorts, s0, c.s);
        const auto& tb = *c.tables;
        auto r = c.lg_col->collect_pfsp_cohorts(tb, act, run, a, ch, s1, tmp, c.sp_g, pr_roll, c.s);
        out.cand_cap_overflow_dec += r.cand_overflows;
        for (sz k = 0U; k < ch.size() && k < kPfspMaxSubCohorts; ++k) {
            if (r.sub_games[k] > 0) {
                c.refs.pool->record_cohort_result(
                    ch[k].opp_name,
                    r.sub_games[k],
                    r.sub_focal_mean_rank[k]
                );
            }
        }
    }
    c.cp(c.h_u32_pin.ptr, a.d_cursors, 16U, kD2H);
    cuda_check(cudaStreamSynchronize(c.s), "ppo v71 cur sync");
    const u32 n_dec = std::min(c.h_u32_pin.ptr[0], a.cap_dec);
    out.decisions = n_dec;
    out.pfsp_pool_size = c.refs.pool->size();
    out.archive_overflow = c.h_u32_pin.ptr[3];
    if (n_dec == 0U) {
        out.ratio_min = 1.0;
        out.ratio_max = 1.0;
        out.opt_step = c.refs.actor_opt->step();
        return;
    }
    const auto nd = static_cast<sz>(n_dec);
    if (!co && (ph.kl_bc > 0.0F || ph.kl_ema > 0.0F)) {
        u8* const h_lc = c.h_u8.data() + nd * 3U;
        c.cp(h_lc, a.legal_count, nd, kD2H);
        cuda_check(cudaStreamSynchronize(c.s), "ppo v71 ref lc sync");
        if (ph.kl_bc > 0.0F && ph.kl_ema > 0.0F) {
            c.sp_col->compute_ref_cand_logp_pair(
                *c.refs.anchor,
                a.anchor_cand_logp,
                *c.refs.actor_ema,
                a.ema_cand_logp,
                run,
                a,
                n_dec,
                c.s,
                h_lc
            );
        } else if (ph.kl_bc > 0.0F) {
            c.sp_col->compute_ref_cand_logp(
                *c.refs.anchor,
                run,
                a,
                n_dec,
                a.anchor_cand_logp,
                c.s,
                h_lc
            );
        } else if (ph.kl_ema > 0.0F) {
            c.sp_col->compute_ref_cand_logp(
                *c.refs.actor_ema,
                run,
                a,
                n_dec,
                a.ema_cand_logp,
                c.s,
                h_lc
            );
        }
    }
    const V71PpoGrpContext grp_ctx{
        c.opt,
        c.refs.grp,
        &c.arch,
        &c.gv,
        c.perm,
        &c.grp_scratch,
        c.s,
        c.sp_g,
        c.lg_g,
        c.ccap
    };
    const bool hg =
        run_ppo_adv_and_critic_diag(grp_ctx, nd, done_gen, ph, c.refs.crn_ema, c.h_u8, c.h_f, out);
    V71VrpoGenDiag vrpo_diag{};
    if (o.enable_vrpo && c.refs.vrpo != nullptr) {
        const float bw = compute_vrpo_blend_weight(o, done_gen, co);
        c.refs.vrpo->compute_adv_and_blend(a, n_dec, c.sp_g + c.lg_g, o, ph, bw, vrpo_diag, c.s);
    }
    if (co && c.refs.priv_critic != nullptr) {
        out.ratio_min = 1.0;
        out.ratio_max = 1.0;
        out.opt_step = c.refs.actor_opt->step();
    } else {
        c.run_epochs(n_dec, gs, blr, ph, co, hg, out);
    }
    if (o.adaptive_entropy && !co && c.refs.ent_state != nullptr) {
        const auto& rl = out.rl_loss;
        const std::array<double, 4> cnt{
            rl[kRlMetEntDiscCnt],
            rl[kRlMetEntCallCnt],
            rl[kRlMetEntRiiCnt],
            rl[kRlMetEntKanCnt],
        };
        std::array<double, 4> mn{
            rl[kRlMetEntDiscSum],
            rl[kRlMetEntCallSum],
            rl[kRlMetEntRiiSum],
            rl[kRlMetEntKanSum],
        };
        for (sz k = 0U; k < 4U; ++k) {
            mn[k] = (cnt[k] > 0.0) ? (mn[k] / cnt[k]) : 0.0;
        }
        c.refs.ent_state->update_after_gen(done_gen, mn, cnt);
    }
    if (c.refs.priv_critic != nullptr && c.refs.priv_ema != nullptr && c.refs.priv_opt != nullptr &&
        c.refs.critic_fifo != nullptr) {
        auto& cf = *c.refs.critic_fifo;
        cf.push_from_archive(a, n_dec, c.h_u8.data() + nd * 3U, c.h_f.data() + nd * 8U, c.s);
        const V71CriticTrainDiag cd = cf.train_generation(
            o,
            ph,
            done_gen,
            total_gens,
            gs,
            *c.refs.priv_critic,
            *c.refs.priv_ema,
            *c.refs.priv_opt,
            c.trainer,
            *c.tws,
            c.s
        );
        out.critic_steps = static_cast<u64>(cd.steps_completed);
        out.critic_skips = static_cast<u64>(cd.nonfinite_skips);
        out.critic_ce_loss = cd.mean_ce_loss;
        out.critic_hl_loss = cd.mean_hl_loss;
    }
    if (o.enable_vrpo && c.refs.vrpo != nullptr) {
        c.refs.vrpo->train_gen(a, n_dec, o, ph, gs, nullptr, vrpo_diag, c.s);
        out.vrpo_enabled = true;
        out.vrpo_q_loss = vrpo_diag.q_loss;
        out.vrpo_q_grad_norm = vrpo_diag.q_grad_norm;
        out.vrpo_blend = vrpo_diag.blend_weight;
        out.vrpo_adv_std = vrpo_diag.adv_std;
        out.vrpo_q_adv_mean = vrpo_diag.q_adv_mean;
        out.vrpo_q_steps = vrpo_diag.q_steps;
    }
}

}  // namespace ppo_detail
}  // namespace hydra3::v71
