#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "detail/token_pack.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/nvfp4_opp.cuh"
#include "hydra3/league.hpp"

namespace hydra3 {

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i32 = std::int32_t;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlock = 4;
constexpr unsigned int kThr = static_cast<unsigned int>(kWarpsPerBlock * 32);
constexpr std::size_t kActW = static_cast<std::size_t>(kActionWidth);
constexpr std::size_t kTokenElems =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);
constexpr u32 kMaxBuckets = 32U;

struct LeagueDeviceState {
    u64 rng_seed = 0ULL;
    float ppo_lambda = 0.0f;
    u32 opp_greedy = 0U;
    u32 turns = 0U;
    u32 bk_count = 0U;
    u32 b[kMaxBuckets]{};
    u32 a[kMaxBuckets]{};
};

struct LeagueHostBuf {
    LeagueDeviceState dev{};
    u32 stats[5]{};  // dec_before, act_before, dec_after, act_after, turns_after
};

struct CondHandles {
    cudaGraphConditionalHandle h[4]{};  // 0:while, 1:cand, 2:ref, 3:step
};

struct LeagueSideBufs {
    const float* lg = nullptr;
    float* val = nullptr;
    const i8* desc = nullptr;
    const i32* ids = nullptr;
    u32* off = nullptr;
    u8* lc = nullptr;
    const u16* slot = nullptr;
    i32* ext = nullptr;
    u8* ch = nullptr;
    float* olp = nullptr;
    float* oval = nullptr;
    const u32* cnt = nullptr;
};

struct LeagueGraphKey {
    std::array<const void*, 8> ptrs{};
    int games = 0;
    u16 slot_offset = 0U;
    bool has_arch = false;
    bool fp8 = false;
    bool opp_fp8 = false;
    bool operator==(const LeagueGraphKey&) const = default;
};

struct GraphDrop {
    cudaGraph_t g = nullptr;
    GraphDrop() = default;

    ~GraphDrop() noexcept {
        if (g != nullptr) {
            (void)cudaGraphDestroy(g);
        }
    }

    GraphDrop(const GraphDrop&) = delete;
    GraphDrop& operator=(const GraphDrop&) = delete;
};

void cp(void* dst, const void* src, std::size_t n, cudaMemcpyKind k, cudaStream_t s) {
    cuda_check(cudaMemcpyAsync(dst, src, n, k, s), "league memcpy");
}

void d2h_u32(u32* h, const u32* d, cudaStream_t s) {
    cp(h, d, sizeof(u32), cudaMemcpyDeviceToHost, s);
}

void fill_league_buckets(LeagueDeviceState& ds, int games, int ws_games, int ws_acts) noexcept {
    ds.bk_count = 0U;
    const int max_b = std::min(ws_games, ((std::max(games, 16) + 15) / 16) * 16);
    auto push = [&](int bv, int av) {
        const auto bu = static_cast<u32>(std::min(bv, ws_games));
        const auto au = static_cast<u32>(std::min(std::max(av, 128), ws_acts));
        if (ds.bk_count < kMaxBuckets &&
            (ds.bk_count == 0U || ds.b[ds.bk_count - 1U] != bu || ds.a[ds.bk_count - 1U] != au)) {
            ds.b[ds.bk_count] = bu;
            ds.a[ds.bk_count++] = au;
        }
    };
    const bool wide = query_device_profile().use_wide_bucket_steps;
    for (int cur = 16; cur < max_b && ds.bk_count + 2U < kMaxBuckets;) {
        push(cur, std::max(((cur * 14 + 127) / 128) * 128, 256));
        const int step = (cur < 128) ? 16 : ((cur < 256) ? 32 : ((cur < 512) ? 64 : 128));
        cur += (wide && cur >= 1024) ? ((cur < 2048) ? 256 : 512) : step;
    }
    push(max_b, std::max(((max_b * 14 + 127) / 128) * 128, 256));
    push(max_b, ws_acts);
}

bool same_model_config(const ModelConfig& a, const ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.scorer == b.scorer && a.critic_classes == b.critic_classes &&
        a.gated_attn == b.gated_attn && a.attn_res == b.attn_res;
}

__device__ __forceinline__ u32 pick_bk(u32 n_s, u32 a_s, const LeagueDeviceState* __restrict__ ds) {
    if (n_s == 0U) {
        return ds->bk_count;
    }
    for (u32 k = 0U; k < ds->bk_count; ++k) {
        if (n_s <= ds->b[k] && a_s <= ds->a[k]) {
            return k;
        }
    }
    return (ds->bk_count > 0U) ? (ds->bk_count - 1U) : 0U;
}

__global__ void league_dispatch_cond_kernel(
    const u32* __restrict__ d_dec,
    const u32* __restrict__ d_c,
    const u32* __restrict__ d_r,
    const LeagueDeviceState* __restrict__ ds,
    CondHandles ch
) {
    const u32 turn = ds->turns;
    const u32 skip = ds->bk_count;
    const bool go = (*d_dec != 0U && turn < 4096U);
    cudaGraphSetConditional(ch.h[0], (go && turn + 1U < 4096U) ? 1U : 0U);
    cudaGraphSetConditional(ch.h[1], go ? pick_bk(d_c[0], d_c[1], ds) : skip);
    cudaGraphSetConditional(ch.h[2], go ? pick_bk(d_r[0], d_r[1], ds) : skip);
    cudaGraphSetConditional(ch.h[3], go ? 1U : 0U);
}

__global__ void increment_u32_league_kernel(u32* __restrict__ counter) {
    *counter += 1U;
}

__device__ __forceinline__ float uniform_open01(u64 seed, u32 step, u32 lane_id) {
    u64 x = seed ^ (static_cast<u64>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<u64>(lane_id) * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return (static_cast<float>(static_cast<u32>(x >> 40U)) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool league_warp_pick(
    const LeagueSideBufs& b,
    const LeagueDeviceState* __restrict__ ds,
    int b_buck,
    bool is_ref,
    int& out_i,
    int& out_ch,
    float& out_lp
) {
    const int i =
        static_cast<int>(blockIdx.x) * kWarpsPerBlock + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (i >= static_cast<int>(b.cnt[0]) || i >= b_buck) {
        return false;
    }
    const u32 off = b.off[i];
    const int lc = static_cast<int>(b.lc[i]);
    if (lc <= 0) {
        return false;
    }
    const u16 slot = b.slot[b.ids[i]];
    const float* lg = b.lg + off;
    float z0 = -INFINITY;
    float mx = -INFINITY;
    int arg = lc;
    for (int k = lane; k < lc; k += 32) {
        const float z = lg[k];
        if (k == lane) {
            z0 = z;
        }
        if (z > mx || (z == mx && k < arg)) {
            mx = z;
            arg = k;
        }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const float om = __shfl_xor_sync(kFullMask, mx, s);
        const int oa = __shfl_xor_sync(kFullMask, arg, s);
        if (om > mx || (om == mx && oa < arg)) {
            mx = om;
            arg = oa;
        }
    }
    const float e0 = (lane < lc) ? expf(z0 - mx) : 0.0f;
    float sum = e0;
    for (int k = lane + 32; k < lc; k += 32) {
        sum += expf(lg[k] - mx);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(kFullMask, sum, s);
    }
    int chosen = arg;
    if (!(is_ref && ds->opp_greedy != 0U) && lc > 1) {
        const u32 step = ds->turns * 2U + (is_ref ? 1U : 0U);
        float tgt =
            (lane == 0) ? (uniform_open01(ds->rng_seed, step, static_cast<u32>(slot)) * sum) : 0.0f;
        tgt = __shfl_sync(kFullMask, tgt, 0);
        float pfx = 0.0f;
        chosen = lc - 1;
        for (int base = 0; base < lc; base += 32) {
            const int k = base + lane;
            float cdf = (k < lc) ? ((base == 0) ? e0 : expf(lg[k] - mx)) : 0.0f;
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const float prev = __shfl_up_sync(kFullMask, cdf, s);
                if (lane >= s) {
                    cdf += prev;
                }
            }
            const unsigned int hit = __ballot_sync(kFullMask, (k < lc) && (pfx + cdf >= tgt));
            if (hit != 0U) {
                chosen = base + (__ffs(static_cast<int>(hit)) - 1);
                break;
            }
            pfx += __shfl_sync(kFullMask, cdf, 31);
        }
    }
    const float zc = (chosen < 32) ? __shfl_sync(kFullMask, z0, chosen & 31) : lg[chosen];
    if (lane != 0) {
        return false;
    }
    b.ext[slot] = static_cast<i32>(
        b.desc[(static_cast<std::size_t>(off) + static_cast<std::size_t>(chosen)) * kActW]
    );
    out_i = i;
    out_ch = chosen;
    out_lp = zc - (mx + logf(sum));
    return true;
}

__global__ void __launch_bounds__(kThr) league_sample_and_append_kernel(
    LeagueSideBufs b,
    const LeagueDeviceState* __restrict__ ds,
    int b_buck,
    int critic_classes
) {
    int i = 0;
    int ch = 0;
    float olp = 0.0f;
    if (!league_warp_pick(b, ds, b_buck, false, i, ch, olp)) {
        return;
    }
    if (b.ch != nullptr) {
        b.ch[i] = static_cast<u8>(ch);
    }
    if (b.olp != nullptr) {
        b.olp[i] = olp;
    }
    if (b.oval != nullptr && b.val != nullptr) {
        if (critic_classes == 4) {
            const float* v = b.val + static_cast<std::size_t>(i) * 4U;
            const float mv = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            const float e0 = expf(v[0] - mv);
            const float e1 = expf(v[1] - mv);
            const float e2 = expf(v[2] - mv);
            const float e3 = expf(v[3] - mv);
            b.oval[i] =
                (6.0f * e0 + 3.0f * e1 - ds->ppo_lambda * e3) / (6.0f * (e0 + e1 + e2 + e3));
        } else {
            b.oval[i] = b.val[i];
        }
    }
}

__global__ void reserve_league_span_kernel(
    const u32* __restrict__ d_c,
    u32* __restrict__ d_ep_dec,
    u32* __restrict__ d_ep_act,
    u32* __restrict__ d_bases
) {
    d_bases[0] = (d_c[0] > 0U) ? atomicAdd(d_ep_dec, d_c[0]) : *d_ep_dec;
    d_bases[1] = (d_c[1] > 0U) ? atomicAdd(d_ep_act, d_c[1]) : *d_ep_act;
}

template <typename T>
__device__ __forceinline__ void copy_opt(T* dst, const T* src, u32 di, int si) {
    if (dst != nullptr && src != nullptr) {
        dst[di] = src[si];
    }
}

__global__ void league_append_cand_to_archive_kernel(
    const mahcu::CompactArchiveViews turn_src,
    LeagueSideBufs b,
    const kernels::EpisodeAppendViews dst,
    const u32* __restrict__ d_bases,
    int b_buck
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= static_cast<int>(b.cnt[0]) || i >= b_buck) {
        return;
    }
    const u32 dst_dec = d_bases[0] + static_cast<u32>(i);
    if (dst_dec >= dst.cap_dec) {
        return;
    }
    const int src_dec = b.ids[i];
    const auto d_sz = static_cast<std::size_t>(dst_dec);
    const u16* src_tok = turn_src.tokens + static_cast<std::size_t>(src_dec) * kTokenElems;
    if (dst.tokens_packed != nullptr) {
        const auto off_p = d_sz * kernels::detail::kPackedTokenBytes;
        kernels::detail::pack_token_block_bf16_to_816b(src_tok, dst.tokens_packed + off_p);
    } else {
        constexpr std::size_t kTokenU4 = (kTokenElems * sizeof(u16)) / sizeof(uint4);
        const auto* st = reinterpret_cast<const uint4*>(src_tok);
        auto* dt = reinterpret_cast<uint4*>(dst.tokens + d_sz * kTokenElems);
        for (std::size_t k = threadIdx.x; k < kTokenU4; k += blockDim.x) {
            dt[k] = st[k];
        }
    }
    const int lc = static_cast<int>(b.lc[i]);
    const u32 c_off = b.off[i];
    const u32 dst_off = d_bases[1] + c_off;
    const auto* sd = reinterpret_cast<const uint4*>(b.desc);
    auto* dd = reinterpret_cast<uint4*>(dst.desc_i8);
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        const u32 out_row = dst_off + static_cast<u32>(k);
        if (out_row < dst.cap_act) {
            dd[out_row] = sd[c_off + static_cast<u32>(k)];
        }
    }
    if (threadIdx.x == 0U) {
        const u16 out_slot = static_cast<u16>(turn_src.slot[src_dec] + dst.slot_offset);
        const u8 seat = turn_src.seat[src_dec];
        dst.offsets[dst_dec] = dst_off;
        dst.legal_count[dst_dec] = b.lc[i];
        dst.slot[dst_dec] = out_slot;
        dst.seat[dst_dec] = seat;
        copy_opt(dst.round_id, turn_src.round_id, dst_dec, src_dec);
        copy_opt(dst.step_flags, turn_src.step_flags, dst_dec, src_dec);
        copy_opt(dst.max_readout, turn_src.max_readout, dst_dec, src_dec);
        copy_opt(dst.chosen_idx, b.ch, dst_dec, i);
        copy_opt(dst.old_logp, b.olp, dst_dec, i);
        copy_opt(dst.old_value, b.oval, dst_dec, i);
        if (dst.prev_dec != nullptr && dst.d_traj_head != nullptr) {
            const u32 tid = static_cast<u32>(out_slot) * 4U + static_cast<u32>(seat);
            dst.prev_dec[dst_dec] = dst.d_traj_head[tid];
            dst.d_traj_head[tid] = static_cast<i32>(dst_dec);
        }
    }
}

__global__ void __launch_bounds__(kThr) league_sample_scatter_kernel(
    LeagueSideBufs b,
    const LeagueDeviceState* __restrict__ ds,
    int b_buck
) {
    int i = 0;
    int ch = 0;
    float unused = 0.0f;
    (void)league_warp_pick(b, ds, b_buck, true, i, ch, unused);
}

struct LeagueCondState {
    std::unique_ptr<PolicyParams> opp_slot;
    std::unique_ptr<kernels::Nvfp4OppCache> opp_nvfp4;
    GpuArena state_arena;
    LeagueDeviceState* d_state = nullptr;
    LeagueHostBuf* h_xfer = nullptr;
    mahcu::u8* h_ranks = nullptr;
    cudaGraphExec_t loop_exec = nullptr;
    LeagueGraphKey key{};

    explicit LeagueCondState(int ws_games) : state_arena(sizeof(LeagueDeviceState)) {
        state_arena.zero_async(nullptr);
        d_state = state_arena.at<LeagueDeviceState>(0U);
        void* p_xf = nullptr;
        void* p_rk = nullptr;
        const auto rk_n = static_cast<std::size_t>(ws_games) * 4U;
        cuda_check(cudaHostAlloc(&p_xf, sizeof(LeagueHostBuf), cudaHostAllocDefault), "lg xf");
        cuda_check(cudaHostAlloc(&p_rk, rk_n, cudaHostAllocDefault), "lg rk");
        h_xfer = static_cast<LeagueHostBuf*>(p_xf);
        h_ranks = static_cast<mahcu::u8*>(p_rk);
        *h_xfer = LeagueHostBuf{};
        cuda_check(cudaStreamSynchronize(nullptr), "league cond state init sync");
    }

    ~LeagueCondState() noexcept {
        destroy_loop_graph();
        if (h_ranks != nullptr) {
            (void)cudaFreeHost(h_ranks);
        }
        if (h_xfer != nullptr) {
            (void)cudaFreeHost(h_xfer);
        }
    }

    LeagueCondState(const LeagueCondState&) = delete;
    LeagueCondState& operator=(const LeagueCondState&) = delete;

    void destroy_loop_graph() noexcept {
        if (loop_exec != nullptr) {
            (void)cudaGraphExecDestroy(loop_exec);
            loop_exec = nullptr;
        }
        key = LeagueGraphKey{};
    }
};

LeagueCondState* cond_registry_op(const LeagueRolloutCollector* self, int ws_games, int op) {
    static std::mutex mu;
    static std::unordered_map<const LeagueRolloutCollector*, std::unique_ptr<LeagueCondState>> map;
    std::lock_guard<std::mutex> lock(mu);
    if (op == 0) {
        auto& ptr = map[self];
        if (ptr == nullptr) {
            ptr = std::make_unique<LeagueCondState>(ws_games);
        }
        return ptr.get();
    }
    if (op == 1) {
        if (auto it = map.find(self); it != map.end() && it->second != nullptr) {
            it->second->destroy_loop_graph();
        }
    } else {
        map.erase(self);
    }
    return nullptr;
}

cudaGraphNode_t add_cond(
    cudaGraph_t g,
    cudaGraphConditionalHandle h,
    cudaGraphConditionalNodeType ty,
    u32 sz,
    const cudaGraphNode_t* deps,
    std::size_t nd,
    cudaGraph_t** out
) {
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = h;
    p.conditional.type = ty;
    p.conditional.size = sz;
    cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
    cuda_check(cudaGraphAddNode(&node, g, deps, nullptr, nd, &p), "league add cond node");
#else
    cuda_check(cudaGraphAddNode(&node, g, deps, nd, &p), "league add cond node");
#endif
    *out = p.conditional.phGraph_out;
    return node;
}

template <typename Fn>
void cap_to(cudaStream_t s, cudaGraph_t g, Fn&& fn) {
    const auto mode = cudaStreamCaptureModeThreadLocal;
    cuda_check(cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0U, mode), "league cap begin");
    try {
        fn();
    } catch (...) {
        cudaGraph_t ab = nullptr;
        (void)cudaStreamEndCapture(s, &ab);
        throw;
    }
    cudaGraph_t out = nullptr;
    cuda_check(cudaStreamEndCapture(s, &out), "league cap end");
}

}  // namespace

LeagueRolloutCollector::LeagueRolloutCollector(
    const ModelConfig& cfg,
    int max_games,
    int max_turn_acts_per_game
)
    : cfg_(cfg),
      max_games_(max_games),
      ws_games_(std::max(max_games, 16)),
      ws_acts_(std::max(max_games * max_turn_acts_per_game, 128)),
      ws_cand_(cfg, ws_games_, ws_acts_, false) {
    if (max_games_ <= 0 || max_turn_acts_per_game <= 0) {
        throw std::invalid_argument("LeagueRolloutCollector requires positive capacity");
    }
    const auto wg = static_cast<std::size_t>(ws_games_);
    const auto wa = static_cast<std::size_t>(ws_acts_);
    ArenaPlanner p;
    u32* cur = nullptr;
    auto& t = turn_arch_;
    auto bind = [&](bool commit) {
        auto slot = [&](auto*& ptr, std::size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            const std::size_t off = p.reserve<T>(n);
            if (commit) {
                ptr = arena_.at<T>(off);
            }
        };
        slot(t.tokens, wg * kTokenElems);
        slot(t.desc_i8, wa * kActW);
        slot(t.offsets, wg);
        slot(t.legal_count, wg);
        slot(t.slot, wg);
        slot(t.seat, wg);
        slot(t.round_id, wg);
        slot(t.step_flags, wg);
        slot(t.max_readout, wg);
        slot(t.turn_dec_map, wg);
        slot(cur, 8U);
        slot(cand_ids_, wg);
        slot(cand_off_, wg);
        slot(cand_lc_, wg);
        slot(ref_ids_, wg);
        slot(ref_off_, wg);
        slot(ref_lc_, wg);
        slot(sub_tok_, wg * kTokenElems);
        slot(sub_desc_, wa * kActW);
        slot(sub_log_, wa);
        slot(sub_val_, wg * 4U);
        slot(cand_chosen_, wg);
        slot(cand_old_logp_, wg);
        slot(cand_old_value_, wg);
    };
    bind(false);
    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);
    p = ArenaPlanner{};
    bind(true);
    t.d_dec_cursor = cur + 0;
    t.d_act_cursor = cur + 1;
    t.d_turn_active = nullptr;
    d_cand_counts_ = cur + 2;
    d_ref_counts_ = cur + 4;
    d_span_bases_ = cur + 6;
    cuda_check(cudaStreamSynchronize(nullptr), "league ws_cand init sync");
}

LeagueRolloutCollector::~LeagueRolloutCollector() {
    destroy_fwd_graphs();
    (void)cond_registry_op(this, 0, 2);
    if (h_counts_ != nullptr) {
        (void)cudaFreeHost(h_counts_);
        h_counts_ = nullptr;
    }
}

void LeagueRolloutCollector::destroy_fwd_graphs() noexcept {
    for (const auto& entry : fwd_graphs_) {
        if (entry.exec != nullptr) {
            (void)cudaGraphExecDestroy(entry.exec);
        }
    }
    fwd_graphs_.clear();
    (void)cond_registry_op(this, 0, 1);
    cap_cand_ = nullptr;
    cap_opp_ = nullptr;
    cap_ws_ref_ = nullptr;
}

void LeagueRolloutCollector::run_fwd_graphed(
    const PolicyParams& p,
    PolicyForwardWorkspace& w,
    PolicyRunner& r,
    const u32* o,
    const u8* l,
    int bb,
    int ab,
    float* v,
    bool /*is_ref*/,
    cudaStream_t s
) {
    r.prepare_bf16(p.config(), bb, ab, s);
    const auto* tok = reinterpret_cast<const __nv_bfloat16*>(sub_tok_);
    r.forward_ragged_bf16(p, w, tok, sub_desc_, o, l, bb, ab, sub_log_, v, s);
}

LeagueRolloutStats LeagueRolloutCollector::collect_cohort(
    mahcu::CudaBatch& batch,
    const PolicyParams& candidate,
    const PolicyParams& opponent,
    PolicyRunner& runner,
    u64 rng_seed,
    const kernels::EpisodeAppendViews* archive,
    i32* d_scores4_dst,
    u8* d_ranks4_dst,
    float ppo_lambda,
    bool opp_greedy,
    bool opp_use_fp8
) {
    const int games = batch.games();
    if (games <= 0 || games > max_games_ || (games % 4) != 0) {
        throw std::invalid_argument("LeagueRolloutCollector invalid games count");
    }
    if (!has_ws_ref_ || !same_model_config(ws_ref_cfg_, opponent.config())) {
        ws_ref_ =
            std::make_unique<PolicyForwardWorkspace>(opponent.config(), ws_games_, ws_acts_, false);
        cuda_check(cudaStreamSynchronize(nullptr), "league ws_ref init sync");
        ws_ref_cfg_ = opponent.config();
        has_ws_ref_ = true;
    }

    LeagueCondState& st = *cond_registry_op(this, ws_games_, 0);
    if (st.opp_slot == nullptr || !same_model_config(st.opp_slot->config(), opponent.config())) {
        st.destroy_loop_graph();
        st.opp_nvfp4.reset();
        st.opp_slot = std::make_unique<PolicyParams>(opponent.config());
        cuda_check(cudaStreamSynchronize(nullptr), "league opp_slot init sync");
    }

    mahcu::DeviceViews views = batch.device_views();
    auto* stream = static_cast<cudaStream_t>(views.stream);
    auto& ta = turn_arch_;
    ta.cap_dec = static_cast<u32>(games);
    ta.cap_act = static_cast<u32>(ws_acts_);
    const bool has_arch = (archive != nullptr);
    const void* atok = has_arch ? archive->token_base() : nullptr;
    const void* acur = has_arch ? static_cast<const void*>(archive->d_dec_cursor) : nullptr;
    const u16 so = has_arch ? archive->slot_offset : u16{0};
    auto& op = *st.opp_slot;
    const void* cb = candidate.bf16_base();
    const void* ob = op.bf16_base();
    const LeagueGraphKey req_key{
        {&batch, &runner, cb, ob, ws_ref_.get(), views.ext_actions, atok, acur},
        games,
        so,
        has_arch,
        runner.use_fp8(),
        opp_use_fp8
    };

    if (st.loop_exec == nullptr || !(st.key == req_key)) {
        st.destroy_loop_graph();
        auto& dev_h = st.h_xfer->dev;
        fill_league_buckets(dev_h, games, ws_games_, ws_acts_);
        for (u32 k = 0U; k < dev_h.bk_count; ++k) {
            const int bb = static_cast<int>(dev_h.b[k]);
            const int ab = static_cast<int>(dev_h.a[k]);
            runner.prepare_bf16(candidate.config(), bb, ab, stream);
            runner.prepare_bf16(op.config(), bb, ab, stream);
        }
        if (!opp_use_fp8) {
            kernels::prepare_league_opp_nvfp4(
                runner,
                op,
                dev_h.b,
                dev_h.bk_count,
                st.opp_nvfp4,
                stream
            );
        }

        GraphDrop root{};
        cuda_check(cudaGraphCreate(&root.g, 0), "league create root");
        CondHandles ch{};
        for (int idx = 0; idx < 4; ++idx) {
            const u32 dv = (idx == 0) ? 1U : 0U;
            const u32 fl = (idx == 0) ? static_cast<u32>(cudaGraphCondAssignDefault) : 0U;
            cuda_check(cudaGraphConditionalHandleCreate(&ch.h[idx], root.g, dv, fl), "lg cond h");
        }

        cudaGraph_t* wg_out = nullptr;
        (void)add_cond(root.g, ch.h[0], cudaGraphCondTypeWhile, 1U, nullptr, 0U, &wg_out);
        cudaGraph_t loop_g = wg_out[0];
        auto* ds = st.d_state;
        auto *dc = ta.d_dec_cursor, *ac = ta.d_act_cursor;
        auto* tlc = ta.legal_count;
        auto *cc = d_cand_counts_, *rc = d_ref_counts_;
        auto* ex = views.ext_actions;

        std::vector<cudaGraphNode_t> pre_tail;
        cap_to(stream, loop_g, [&]() {
            kernels::launch_reset_turn_stage(dc, ac, nullptr, tlc, games, stream);
            batch.encode_packet_compact_async(ta, stream);
            kernels::launch_eval_partition_turn_bypass_forced(
                ta.slot,
                ta.seat,
                tlc,
                ta.offsets,
                ta.desc_i8,
                dc,
                cand_ids_,
                cand_off_,
                cand_lc_,
                cc,
                ref_ids_,
                ref_off_,
                ref_lc_,
                rc,
                ex,
                2U,
                games,
                stream
            );
            league_dispatch_cond_kernel<<<1U, 1U, 0, stream>>>(dc, cc, rc, ds, ch);
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            const cudaGraphNode_t* deps = nullptr;
            std::size_t nd = 0U;
            cuda_check(
#if CUDART_VERSION >= 13000
                cudaStreamGetCaptureInfo(stream, &cst, nullptr, nullptr, &deps, nullptr, &nd),
#else
                cudaStreamGetCaptureInfo_v2(stream, &cst, nullptr, nullptr, &deps, &nd),
#endif
                "lg info"
            );
            pre_tail.assign(deps, deps + nd);
        });

        cudaGraph_t *cg = nullptr, *rg = nullptr, *sg = nullptr;
        const auto sw = cudaGraphCondTypeSwitch;
        const auto c_nd =
            add_cond(loop_g, ch.h[1], sw, dev_h.bk_count, pre_tail.data(), pre_tail.size(), &cg);
        const auto r_nd = add_cond(loop_g, ch.h[2], sw, dev_h.bk_count, &c_nd, 1U, &rg);
        (void)add_cond(loop_g, ch.h[3], cudaGraphCondTypeIf, 1U, &r_nd, 1U, &sg);

        const auto* tok = reinterpret_cast<const __nv_bfloat16*>(sub_tok_);
        auto *sd = sub_desc_, *td = ta.desc_i8;
        auto* sl = sub_log_;
        auto *tt = ta.tokens, *st_tok = sub_tok_;
        auto* to = ta.offsets;
        auto* const gather = &kernels::launch_eval_gather_subset_device;
        auto* const opp4 = st.opp_nvfp4.get();
        auto& rw = *ws_ref_;
        auto& cw = ws_cand_;
        const auto& c_pol = candidate;
        auto& r = runner;
        auto s = stream;
        auto g_fwd = [&](const LeagueSideBufs& b, int bb, int ab, bool is_opp) {
            gather(tt, td, to, b.ids, b.off, b.lc, b.cnt, st_tok, sd, bb, ab, s);
            if (is_opp && !opp_use_fp8) {
                kernels::forward_league_opp_nvfp4(
                    r,
                    op,
                    rw,
                    opp4,
                    tok,
                    sd,
                    b.off,
                    b.lc,
                    bb,
                    ab,
                    sl,
                    b.val,
                    s
                );
            } else {
                r.forward_ragged_bf16(
                    is_opp ? op : c_pol,
                    is_opp ? rw : cw,
                    tok,
                    sd,
                    b.off,
                    b.lc,
                    bb,
                    ab,
                    sl,
                    b.val,
                    s
                );
            }
        };
        auto mk_buf = [&](const i32* ids, u32* off, u8* lc, const u32* cnt, bool wa) {
            float *sv = wa ? sub_val_ : nullptr, *lp = wa ? cand_old_logp_ : nullptr;
            float* ov = wa ? cand_old_value_ : nullptr;
            u8* ch_p = wa ? cand_chosen_ : nullptr;
            return LeagueSideBufs{sl, sv, sd, ids, off, lc, ta.slot, ex, ch_p, lp, ov, cnt};
        };
        const LeagueSideBufs c_b = mk_buf(cand_ids_, cand_off_, cand_lc_, cc, has_arch);
        const LeagueSideBufs r_b = mk_buf(ref_ids_, ref_off_, ref_lc_, rc, false);
        const int c_cls = candidate.config().critic_classes;

        for (u32 k = 0U; k < dev_h.bk_count; ++k) {
            const int bb = static_cast<int>(dev_h.b[k]);
            const int ab = static_cast<int>(dev_h.a[k]);
            const auto sb = static_cast<unsigned int>((bb + kWarpsPerBlock - 1) / kWarpsPerBlock);
            const auto bu = static_cast<unsigned int>(bb);
            cap_to(s, cg[k], [&]() {
                g_fwd(c_b, bb, ab, false);
                league_sample_and_append_kernel<<<sb, kThr, 0, s>>>(c_b, ds, bb, c_cls);
                if (has_arch) {
                    const auto& ap = *archive;
                    auto *bp = d_span_bases_, *dc_a = ap.d_dec_cursor, *ac_a = ap.d_act_cursor;
                    reserve_league_span_kernel<<<1U, 1U, 0, s>>>(cc, dc_a, ac_a, bp);
                    league_append_cand_to_archive_kernel<<<bu, 256U, 0, s>>>(ta, c_b, ap, bp, bb);
                }
            });
            cap_to(s, rg[k], [&]() {
                g_fwd(r_b, bb, ab, true);
                league_sample_scatter_kernel<<<sb, kThr, 0, s>>>(r_b, ds, bb);
            });
        }
        cap_to(stream, sg[0], [&]() {
            batch.step_cohort_async(ex, stream);
            increment_u32_league_kernel<<<1U, 1U, 0, stream>>>(&ds->turns);
        });

        cuda_check(cudaGraphInstantiate(&st.loop_exec, root.g, 0), "league inst loop");
        st.key = req_key;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t opp_b = opponent.padded_numel() * sizeof(float);
    cp(st.opp_slot->fp32_base(), opponent.fp32_base(), opp_b, cudaMemcpyDeviceToDevice, stream);
    st.opp_slot->sync_bf16_and_derived(stream);
    if (!opp_use_fp8) {
        kernels::sync_league_opp_nvfp4_weights(*st.opp_slot, st.opp_nvfp4.get(), stream);
    }
    const std::size_t ext_b = static_cast<std::size_t>(games) * sizeof(mahcu::i32);
    cuda_check(cudaMemsetAsync(views.ext_actions, 0, ext_b, stream), "league zero ext");

    auto& xf = *st.h_xfer;
    xf.dev.rng_seed = rng_seed;
    xf.dev.ppo_lambda = ppo_lambda;
    xf.dev.opp_greedy = opp_greedy ? 1U : 0U;
    xf.dev.turns = 0U;
    std::memset(xf.stats, 0, sizeof(xf.stats));
    cp(st.d_state, &xf.dev, sizeof(LeagueDeviceState), cudaMemcpyHostToDevice, stream);
    if (has_arch) {
        d2h_u32(&xf.stats[0], archive->d_dec_cursor, stream);
        d2h_u32(&xf.stats[1], archive->d_act_cursor, stream);
    }

    cuda_check(cudaGraphLaunch(st.loop_exec, stream), "league launch loop");
    d2h_u32(&xf.stats[4], &st.d_state->turns, stream);
    if (has_arch) {
        d2h_u32(&xf.stats[2], archive->d_dec_cursor, stream);
        d2h_u32(&xf.stats[3], archive->d_act_cursor, stream);
    }

    const std::size_t rank_b = static_cast<std::size_t>(games) * 4U;
    if (d_scores4_dst != nullptr && d_ranks4_dst != nullptr) {
        batch.extract_outcomes_async(d_scores4_dst, d_ranks4_dst, stream);
        cp(st.h_ranks, d_ranks4_dst, rank_b, cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "league sync outcomes");
    } else {
        cuda_check(cudaStreamSynchronize(stream), "league sync end");
        std::vector<mahcu::i32> h_sc(rank_b);
        batch.download_outcomes(h_sc.data(), st.h_ranks);
    }
    const auto t1 = std::chrono::steady_clock::now();

    LeagueRolloutStats stats{};
    stats.turns_executed = static_cast<int>(xf.stats[4]);
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.candidate_decisions = (xf.stats[2] >= xf.stats[0]) ? (xf.stats[2] - xf.stats[0]) : 0U;
    stats.candidate_candidates = (xf.stats[3] >= xf.stats[1]) ? (xf.stats[3] - xf.stats[1]) : 0U;
    int sum_rank = 0;
    for (int g = 0; g < games; ++g) {
        const auto idx = static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(g & 3);
        const int rk = static_cast<int>(st.h_ranks[idx]);
        if (rk >= 1 && rk <= 4) {
            stats.placements_first_to_fourth[static_cast<std::size_t>(rk - 1)] += 1;
            sum_rank += rk;
        }
    }
    const auto& pl = stats.placements_first_to_fourth;
    const auto n1 = static_cast<double>(pl[0]);
    const auto n2 = static_cast<double>(pl[1]);
    const auto n4 = static_cast<double>(pl[3]);
    const auto tot = n1 + n2 + static_cast<double>(pl[2]) + n4;
    if (tot > 0.0) {
        stats.candidate_mean_rank = static_cast<double>(sum_rank) / tot;
        stats.delta_pt_10d = (90.0 * n1 + 45.0 * n2 - 180.0 * n4) / tot;
    }
    if (pl[3] > 0) {
        stats.has_d_star = true;
        stats.d_star_phoenix = (6.0 * n1 + 3.0 * n2) / n4 - 2.0;
    }
    return stats;
}

}  // namespace hydra3
