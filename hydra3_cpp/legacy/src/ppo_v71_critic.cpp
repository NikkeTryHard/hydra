#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl_state.hpp"
#include "ppo_v71_critic_internal.hpp"
#include "v71_host_common.hpp"
#include "v71_ppo_graph_h100.hpp"

namespace hydra3::v71 {

namespace critic_detail {

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using VF = std::vector<float>;
using std::tie;
using std::tuple;

constexpr auto kH2D = cudaMemcpyHostToDevice;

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

}  // namespace

void CriticGpuStage::ensure(int pb, int hl_bins, int ga, bool need_keys, cudaStream_t s) {
    const int hlb = std::max(1, hl_bins);
    const int gaa = std::max(1, ga);
    const bool need_alloc =
        (pb > cap_pb) || (hlb > cap_hlb) || (gaa > cap_ga) || (need_keys && sample_keys == nullptr);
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

void GpuCriticSlice::ensure(u32 n, cudaStream_t s) {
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

CriticBatch::CriticBatch(sz n)
    : ptok(n * kTokB), v{VF(n * kPrivD), VF(n * 4U), VF(n * 4U), VF(n), VF(n)} {}

void CriticBatch::put(int di_i, const V71CriticGenSlice& src, sz si) noexcept {
    const auto di = static_cast<sz>(di_i);
    std::memcpy(ptok.data() + di * kTokB, src.packed_tok.data() + si * kTokB, kTokB);
    std::memcpy(v[0].data() + di * kPrivD, src.priv_f32.data() + si * kPrivD, kPrivD * 4U);
    std::memcpy(v[1].data() + di * 4U, src.ret_v4.data() + si * 4U, 16U);
    std::memcpy(v[2].data() + di * 4U, src.kyoku_start_p4.data() + si * 4U, 16U);
    tie(v[3][di], v[4][di]) = tuple{src.score_delta[si], src.weight[si]};
}

void CriticBatch::sample(
    const std::deque<V71CriticGenSlice>& sl,
    sz tot,
    int pb,
    std::mt19937_64& rng
) {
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

}  // namespace critic_detail

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using VF = std::vector<float>;
using PP = V71PolicyParams;
using OS = V71OptimState;
using std::tie;
using std::tuple;

constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;

}  // namespace

struct V71CriticReplayFifo::GpuReplayState {
    critic_detail::CriticGpuStage stage;
    std::vector<critic_detail::GpuCriticSlice> pool;
    std::deque<sz> order;
    GpuArena push_arena;
    u32 push_cap = 0U;
    u32* d_push_idx = nullptr;
    float* d_push_cw = nullptr;
    critic_detail::PinnedBuf<u32> h_push_idx;
    critic_detail::PinnedBuf<float> h_push_cw;
    // Declared last so CUDA graph execs are destroyed before stage/pool arenas.
    ppo_detail::H100MicroGraphCache<critic_detail::CriticStepGraphKey, 32U> step_graphs;

    void ensure_push_scratch(u32 n, cudaStream_t s) {
        if (n > push_cap) {
            const auto nu = static_cast<sz>(n);
            for (bool ok : {false, true}) {
                ArenaPlanner ap;
                critic_detail::rp(ap, push_arena, nu, ok, d_push_idx);
                critic_detail::rp(ap, push_arena, nu, ok, d_push_cw);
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
        critic_detail::GpuCriticSlice& dst = gs.pool[slot];
        dst.ensure(n_act, s);
        dst.count = n_act;
        StreamSyncGuard push_sync(s);
        critic_detail::cp(gs.d_push_idx, gs.h_push_idx.ptr, static_cast<sz>(n_act) * 4U, kH2D, s);
        critic_detail::cp(gs.d_push_cw, gs.h_push_cw.ptr, static_cast<sz>(n_act) * 4U, kH2D, s);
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
    sl.packed_tok.resize(na * critic_detail::kTokB);
    sl.priv_f32.assign(na * critic_detail::kPrivD, 0.0F);
    sl.ret_v4.resize(na * 4U);
    sl.kyoku_start_p4.assign(na * 4U, 0.25F);
    sl.score_delta.assign(na, 0.0F);
    sl.weight.resize(na);
    const u32 ch = std::min<u32>(nd, 16384U);
    const auto cs = static_cast<sz>(ch);
    const bool hp = (arch.priv_f32 != nullptr);
    const bool hq = (arch.kyoku_start_p4 != nullptr);
    const bool hs = (arch.kyoku_score_delta != nullptr);
    std::vector<u8> tt(cs * critic_detail::kTokB);
    VF tp(hp ? (cs * critic_detail::kPrivD) : 0U);
    VF tr(cs * 4U);
    VF tq(hq ? (cs * 4U) : 0U);
    VF ts(hs ? cs : 0U);
    StreamSyncGuard d2h_sync(s);
    sz oi = 0U;
    for (u32 base = 0U; base < nd; base += ch) {
        const u32 len = std::min(ch, nd - base);
        const auto bs = static_cast<sz>(base);
        const auto ls = static_cast<sz>(len);
        critic_detail::cp(
            tt.data(),
            arch.packed_tokens + bs * critic_detail::kTokB,
            ls * critic_detail::kTokB,
            kD2H,
            s
        );
        critic_detail::cp(
            tp.data(),
            hp ? (arch.priv_f32 + bs * critic_detail::kPrivD) : nullptr,
            hp ? ls * critic_detail::kPrivD * 4U : 0U,
            kD2H,
            s
        );
        critic_detail::cp(tr.data(), arch.ret_v4 + bs * 4U, ls * 16U, kD2H, s);
        critic_detail::cp(
            tq.data(),
            hq ? (arch.kyoku_start_p4 + bs * 4U) : nullptr,
            hq ? ls * 16U : 0U,
            kD2H,
            s
        );
        critic_detail::cp(
            ts.data(),
            hs ? (arch.kyoku_score_delta + bs) : nullptr,
            hs ? ls * 4U : 0U,
            kD2H,
            s
        );
        cuda_check(cudaStreamSynchronize(s), "v71 critic push sync");
        for (u32 i = 0U; i < len; ++i) {
            if (const u32 d = base + i; act(d)) {
                const auto is = static_cast<sz>(i);
                std::memcpy(
                    sl.packed_tok.data() + oi * critic_detail::kTokB,
                    tt.data() + is * critic_detail::kTokB,
                    critic_detail::kTokB
                );
                if (hp) {
                    std::memcpy(
                        sl.priv_f32.data() + oi * critic_detail::kPrivD,
                        tp.data() + is * critic_detail::kPrivD,
                        critic_detail::kPrivD * 4U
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
    V71OptimConfig oc = critic_detail::critic_opt_cfg(opt, done_gen, total_gens, gen_seed, ga, det);
    if (is_ddp) {
        oc.grad_scale = 1.0F / static_cast<float>(world * ga);
    }
    const int hlb = priv_params.config().hl_gauss_bins;
    const bool uhl = (ph.w_hl21 > 0.0F && shared_tws.value_hl != nullptr && hlb > 0);
    const double hl_sc = uhl ? (static_cast<double>(pb) / double{ph.w_hl21}) : 0.0;
    if (!gpu_state_) {
        gpu_state_ = std::make_unique<GpuReplayState>();
    }
    critic_detail::CriticGpuStage& g = gpu_state_->stage;
    g.ensure(pb, hlb, ga, use_gpu, stream);
    std::unique_ptr<critic_detail::CriticBatch> hb =
        use_gpu ? nullptr : std::make_unique<critic_detail::CriticBatch>(pbu);
    kernels::V71CriticFifoSliceTable slice_tbl{};
    if (use_gpu) {
        for (sz k = 0U; k < gpu_state_->order.size(); ++k) {
            const critic_detail::GpuCriticSlice& sl = gpu_state_->pool[gpu_state_->order[k]];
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
    const critic_detail::CriticStepGraphKey base_gkey = use_h100_graph
        ? critic_detail::make_critic_step_graph_key(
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
        : critic_detail::CriticStepGraphKey{};
    const critic_detail::CriticStepExecCtx step_ctx{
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
        critic_detail::can_critic_last_dw_overwrite(priv_params, shared_tws, ga, is_h100, det),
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
                critic_detail::fill_gpu_sample_keys(
                    gpu_state_->order,
                    gpu_state_->pool,
                    tot,
                    pb,
                    rng,
                    g.h_keys_pin.ptr + static_cast<sz>(a) * pbu
                );
            }
            critic_detail::cp(
                g.sample_keys,
                g.h_keys_pin.ptr,
                static_cast<sz>(ga) * pbu * 4U,
                kH2D,
                stream
            );
        }
        critic_detail::run_critic_step_bwd_and_ar(step_ctx);
        const u32 prev = priv_opt.step();
        trainer.optimizer_step(priv_params, priv_opt, oc, nullptr, stream);
        StreamSyncGuard step_sync(stream);
        critic_detail::cp(g.h_met_pin.ptr, g.f[10], met_floats * 4U, kD2H, stream);
        critic_detail::cp(g.h_met_pin.ptr + met_floats, priv_opt.grad_norm_sq(), 4U, kD2H, stream);
        critic_detail::cp(g.h_nf_pin.ptr, priv_opt.nonfinite_flag(), 4U, kD2H, stream);
        cuda_check(cudaStreamSynchronize(stream), "v71 critic step sync");
        step_sync.disarm();
        const float gnsq = g.h_met_pin.ptr[met_floats];
        const u32 nf = g.h_nf_pin.ptr[0];
        bool is_nf = (nf != 0U || !std::isfinite(gnsq));
        // In DDP, any_nonfinite reduces across ranks and, on a rare asymmetric single-rank skip
        // (any_nf && !all_nf), immediately broadcasts clean pre-step weights and Adam moments m/v
        // before returning true so step st + 1 stays bit-locked across all ranks.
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

}  // namespace hydra3::v71
