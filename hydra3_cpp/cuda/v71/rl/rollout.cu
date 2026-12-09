#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "detail/token_pack_v71.cuh"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"

namespace hydra3::v71 {
namespace {

namespace pk = hydra3::kernels::detail;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;
using i32 = std::int32_t;
using sz = std::size_t;
using Ws = V71ForwardWorkspace;
using WsPtr = std::unique_ptr<Ws>;
using MbCfg = kernels::V71MbGatherConfig;
using MbV = kernels::V71MbGatherViews;
using FIn = V71ForwardInputs;
constexpr int kThr = 128;
constexpr sz kTokE = pk::kUnpackedTokenElemsV71;
static_assert(kEntCatDiscard == 0U && kEntCatCall == 1U && kEntCatRiichi == 2U && kEntCatKan == 3U);

__device__ __forceinline__ u8 decode_honba_bf16(u16 bits) {
    const int h = __float2int_rn(__bfloat162float(__ushort_as_bfloat16(bits)) * 8.0F);
    return static_cast<u8>(min(max(h, 0), 15));
}

__device__ __forceinline__ void atomic_or_u8(u8* base, u32 idx, u8 mask) {
    if (base == nullptr || mask == 0U) {
        return;
    }
    const auto addr = reinterpret_cast<std::uintptr_t>(base + idx);
    auto* word = reinterpret_cast<u32*>(addr & ~std::uintptr_t{3U});
    const u32 shift = static_cast<u32>(addr & 3U) * 8U;
    atomicOr(word, static_cast<u32>(mask) << shift);
}

void d2h(void* h, const void* d, sz n, cudaStream_t st) {
    cuda_check(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, st), "v71_rollout d2h");
    cuda_check(cudaStreamSynchronize(st), "v71_rollout sync");
}

void zm(void* d, int v, sz n, cudaStream_t st) {
    cuda_check(cudaMemsetAsync(d, v, n, st), "v71_rollout memset");
}

template <class... Ts>
void rp(ArenaPlanner& p, GpuArena& a, sz n, bool c, Ts*&... qs) {
    ((qs = c ? a.at<Ts>(p.reserve<Ts>(n, 256U)) : (void(p.reserve<Ts>(n, 256U)), qs)), ...);
}

__device__ __forceinline__ float philox_u01(u64 seed, u32 c0, u32 c1) {
    u32 c2 = 0U, c3 = 0U, k0 = static_cast<u32>(seed), k1 = static_cast<u32>(seed >> 32U);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const u32 h0 = __umulhi(0xD2511F53U, c0), l0 = 0xD2511F53U * c0;
        c0 = __umulhi(0xCD9E8D57U, c2) ^ c1 ^ k0;
        c1 = 0xCD9E8D57U * c2;
        c2 = h0 ^ c3 ^ k1;
        c3 = l0;
        k0 += 0x9E3779B9U;
        k1 += 0xBB67AE85U;
    }
    return (static_cast<float>(c0 >> 8U) + 0.5F) * (1.0F / 16777216.0F);
}

template <int kOp, class T>
__device__ __forceinline__ T wred(T v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const T o = __shfl_xor_sync(0xFFFFFFFFU, v, s);
        v = (kOp == 0) ? (v + o) : ((o > v) ? o : v);
    }
    return v;
}

template <class T>
__device__ __forceinline__ T wscan(T v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const T p = __shfl_up_sync(0xFFFFFFFFU, v, s);
        v += (lane >= s) ? p : T{};
    }
    return v;
}

template <class T>
__device__ __forceinline__ void c1(T* d, const T* s, int i, u32 sd, T fb) {
    if (d != nullptr && threadIdx.x == 0U) {
        d[i] = (s != nullptr) ? s[sd] : fb;
    }
}

template <class T>
__device__ __forceinline__ void ccp(T* d, const T* s, u64 doff, u64 soff, int n) {
    if (d != nullptr && s != nullptr) {
        for (int k = static_cast<int>(threadIdx.x); k < n; k += kThr) {
            d[doff + static_cast<u64>(k)] = s[soff + static_cast<u64>(k)];
        }
    }
}

__global__ void __launch_bounds__(32, 1) v71_mb_off_k(MbCfg c, MbV v) {
    const int lane = static_cast<int>(threadIdx.x);
    const u64 cap = static_cast<u64>(max(c.cand_cap, 0));
    u32 run = 0U, ov = 0U, end = 0U;
    for (int base = 0; base < c.batch; base += 32) {
        const int i = base + lane;
        const bool ok = (i < c.batch);
        const u32 sd = ok ? (v.row_idx ? v.row_idx[i] : static_cast<u32>(i)) : 0U;
        const u32 lcu = (ok && v.src_lc) ? v.src_lc[sd] : 0U, sc = wscan(lcu, lane);
        const u32 off = run + sc - lcu;
        run += __shfl_sync(0xFFFFFFFFU, sc, 31);
        const bool fit = ok && (lcu == 0U || static_cast<u64>(off) + lcu <= cap);
        if (ok && v.dst_off) {
            v.dst_off[i] = (fit && lcu > 0U) ? off : 0U;
        }
        if (ok && v.dst_lc) {
            v.dst_lc[i] = static_cast<u8>(fit ? lcu : 0U);
        }
        ov += static_cast<u32>(__popc(__ballot_sync(0xFFFFFFFFU, ok && !fit)));
        end = max(end, wred<1>((fit && lcu > 0U) ? (off + lcu) : 0U));
    }
    if (lane == 0 && v.dst_total_cands) {
        *v.dst_total_cands = end;
    }
    if (lane == 0 && v.dst_overflow_cnt && ov > 0U) {
        atomicAdd(v.dst_overflow_cnt, ov);
    }
}

struct SpIn {
    mahcu::CompactArchiveViews t{};
    mahcu::PrivBeliefV71Views pb{};
    const float *lg = nullptr, *v4 = nullptr;
    int td = 0;
    u32 cap_d = 0U, cap_a = 0U, turn = 0U;
    u64 seed = 0ULL;
    float it = 1.0F;
};

struct SpOut {
    mahcu::CompactArchiveViews a{};
    mahcu::PrivBeliefV71Views pb{};

    struct {
        i32 *ext = nullptr, *prev = nullptr, *head = nullptr;
        u32* cur = nullptr;
        float *lp = nullptr, *av4 = nullptr, *av4_logits = nullptr, *cand_lp = nullptr;
    } o{};

    struct {
        u8 *ptok = nullptr, *ch = nullptr, *win = nullptr, *cat = nullptr, *honba = nullptr;
    } g{};
};

__global__ void __launch_bounds__(128, 4) v71_gp_k(const float* s, const u16* sl, float* d, int n) {
    if (const int i = static_cast<int>(blockIdx.x); i < n) {
        ccp(d, s, static_cast<u64>(i) * 160ULL, static_cast<u64>(sl[i]) * 160ULL, kPrivFeatDim);
    }
}

// 1 CTA/decision: samples, reserves archive via atomicCAS, packs tokens, or writes ref log_softmax.
__global__ void __launch_bounds__(kThr, 4) v71_sp_sample_k(SpIn in, SpOut out) {
    __shared__ u32 s_da[2];
    __shared__ float s_lse;
    const int d = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lc = (d < in.td) ? static_cast<int>(in.t.legal_count[d]) : 0;
    if (lc <= 0 || (out.o.ext == nullptr && tid >= 32)) {
        return;
    }
    const u32 off = in.t.offsets[d];
    const u16 sl = out.o.ext ? in.t.slot[d] : u16{0};
    if (tid < 32) {
        float mx = -INFINITY, se = 0.0F;
        u32 fl = 0U;
        for (int k = tid; k < lc; k += 32) {
            const u32 r = off + static_cast<u32>(k);
            mx = fmaxf(mx, in.lg[r] * in.it);
            const int kd = out.o.ext ? in.t.desc_i8[static_cast<sz>(r) * 16U + 1U] : 0;
            fl |= (kd == 9 || kd == 10)
                ? 1U
                : ((kd == 3) ? 2U : ((kd == 7 || kd == 8) ? 8U : ((kd >= 4 && kd <= 6) ? 4U : 0U)));
        }
        mx = wred<1>(mx);
        for (int k = tid; k < lc; k += 32) {
            se += expf(in.lg[off + static_cast<u32>(k)] * in.it - mx);
        }
        se = fmaxf(wred<0>(se), 1.0e-30F);
        const float lse = mx + logf(se);
        if (out.o.ext == nullptr) {
            const u32 ao = out.a.offsets[d];
            const bool fit = static_cast<u64>(ao) + static_cast<u64>(lc) <= in.cap_a;
            for (int k = tid; fit && k < lc; k += 32) {
                out.o.lp[ao + static_cast<u32>(k)] = in.lg[off + static_cast<u32>(k)] - lse;
            }
            return;
        }
        const float tgt = philox_u01(in.seed ^ in.turn, in.turn, sl) * se;
        float pfx = 0.0F;
        int ch = lc - 1;
        for (int b = 0; b < lc; b += 32) {
            const int k = b + tid;
            const float p = (k < lc) ? expf(in.lg[off + static_cast<u32>(k)] * in.it - mx) : 0.0F;
            const float cdf = wscan(p, tid);
            if (const u32 hit = __ballot_sync(0xFFFFFFFFU, k < lc && pfx + cdf >= tgt); hit != 0U) {
                ch = b + __ffs(static_cast<int>(hit)) - 1;
                break;
            }
            pfx += __shfl_sync(0xFFFFFFFFU, cdf, 31);
        }
        fl = __reduce_or_sync(0xFFFFFFFFU, fl);
        if (tid == 0) {
            s_lse = lse;
            const u32 cr = off + static_cast<u32>(ch), lcu = static_cast<u32>(lc);
            out.o.ext[sl] = static_cast<u8>(in.t.desc_i8[static_cast<sz>(cr) * 16U]);
            if (in.t.desc_i8[static_cast<sz>(cr) * 16U + 1U] == 9 && out.o.head != nullptr &&
                out.a.step_flags != nullptr && out.a.round_id != nullptr) {
                const int src_rel = static_cast<int>(in.t.desc_i8[static_cast<sz>(cr) * 16U + 2U]);
                if (src_rel >= 1 && src_rel <= 3) {
                    const u32 ls =
                        (static_cast<u32>(in.t.seat[d]) + static_cast<u32>(src_rel)) & 3U;
                    const i32 ld = out.o.head[static_cast<u32>(sl) * 4U + ls];
                    if (ld >= 0 && static_cast<u32>(ld) < in.cap_d &&
                        out.a.round_id[ld] == in.t.round_id[d]) {
                        atomic_or_u8(out.a.step_flags, static_cast<u32>(ld), kStepFlagDealtIn);
                    }
                }
            }
            auto* cur64 = reinterpret_cast<ull*>(out.o.cur);
            s_da[0] = 0xFFFFFFFFU;
            for (ull old = atomicAdd(cur64, 0ULL), got = 0ULL;; old = got) {
                const u32 od = static_cast<u32>(old), oa = static_cast<u32>(old >> 32U);
                if (od >= in.cap_d || static_cast<u64>(oa) + lcu > in.cap_a) {
                    atomicAdd(&out.o.cur[3], 1U);
                    break;
                }
                const ull nxt = static_cast<ull>(od + 1U) | (static_cast<ull>(oa + lcu) << 32U);
                if ((got = atomicCAS(cur64, old, nxt)) == old) {
                    s_da[0] = od;
                    s_da[1] = oa;
                    break;
                }
            }
            if (const u32 dst = s_da[0]; dst != 0xFFFFFFFFU) {
                const u8 st = in.t.seat[d];
                out.a.offsets[dst] = s_da[1];
                out.a.legal_count[dst] = static_cast<u8>(lc);
                out.g.ch[dst] = static_cast<u8>(ch);
                out.a.slot[dst] = sl;
                out.a.seat[dst] = st;
                out.a.round_id[dst] = in.t.round_id[d];
                if (out.g.honba != nullptr) {
                    out.g.honba[dst] =
                        decode_honba_bf16(in.t.tokens[static_cast<sz>(d) * kTokE + 2444U]);
                }
                atomic_or_u8(out.a.step_flags, dst, in.t.step_flags[d]);
                out.g.win[dst] = static_cast<u8>((fl & 1U) ? 1U : 0U);
                out.g.cat[dst] = (fl & 2U)
                    ? kEntCatRiichi
                    : ((fl & 8U) ? kEntCatKan : ((fl & 4U) ? kEntCatCall : kEntCatDiscard));
                out.o.lp[dst] = in.lg[cr] * in.it - lse;
                const u32 key = static_cast<u32>(sl) * 4U + static_cast<u32>(st);
                out.o.prev[dst] = out.o.head[key];
                out.o.head[key] = static_cast<i32>(dst);
            }
        }
    }
    __syncthreads();
    const u32 dst = s_da[0], dact = s_da[1];
    if (dst == 0xFFFFFFFFU) {
        return;
    }
    const u64 du = dst, su = sl, ds = static_cast<u64>(d);
    pk::pack_token_block_v71_bf16(in.t.tokens + ds * kTokE, out.g.ptok + du * 2080U);
    ccp(out.a.desc_i8, in.t.desc_i8, dact * 16ULL, off * 16ULL, lc * 16);
    if (out.o.cand_lp != nullptr) {
        for (int k = tid; k < lc; k += kThr) {
            out.o.cand_lp[dact + static_cast<u32>(k)] =
                in.lg[off + static_cast<u32>(k)] * in.it - s_lse;
        }
    }
    ccp(out.pb.priv_f32, in.pb.priv_f32, du * 160ULL, su * 160ULL, 160);
    ccp(out.pb.b1_owner_u8, in.pb.b1_owner_u8, du * 34ULL, su * 34ULL, 34);
    ccp(out.pb.b2a_tenpai_u8, in.pb.b2a_tenpai_u8, du * 3ULL, su * 3ULL, 3);
    ccp(out.pb.b2b_waits_u64, in.pb.b2b_waits_u64, du * 3ULL, su * 3ULL, 3);
    if (tid < 4) {
        const auto l = static_cast<sz>(tid);
        const float z = in.v4[ds * 4U + l], vm = fmaxf(z, __shfl_xor_sync(0xFU, z, 1));
        const float e = expf(z - fmaxf(vm, __shfl_xor_sync(0xFU, vm, 2)));
        const float sv = e + __shfl_xor_sync(0xFU, e, 1);
        out.o.av4[du * 4U + l] = e / fmaxf(sv + __shfl_xor_sync(0xFU, sv, 2), 1.0e-30F);
        if (out.o.av4_logits != nullptr) {
            out.o.av4_logits[du * 4U + l] = z;
        }
    }
}

}  // namespace

namespace kernels {

__global__ void __launch_bounds__(kThr, 4) v71_token_pack_64_kernel(const u16* s, u8* d, int n) {
    if (static_cast<int>(blockIdx.x) < n) {
        pk::pack_token_block_v71_bf16(s + blockIdx.x * kTokE, d + blockIdx.x * sz{2080});
    }
}

__global__ void __launch_bounds__(kThr, 4) v71_token_unpack_64_kernel(const u8* s, u16* d, int n) {
    if (static_cast<int>(blockIdx.x) < n) {
        pk::unpack_token_block_v71_bf16(s + blockIdx.x * sz{2080}, d + blockIdx.x * kTokE);
    }
}

__global__ void __launch_bounds__(kThr, 4) v71_gather_unpack_mb_kernel(MbCfg cfg, MbV v) {
    __shared__ alignas(16) u16 s_bf16[kTokE];
    const int b = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const u32 sd = v.row_idx ? v.row_idx[b] : static_cast<u32>(b);
    if (v.src_packed_tok && v.dst_tok_f32) {
        pk::unpack_token_block_v71_bf16(v.src_packed_tok + static_cast<sz>(sd) * 2080U, s_bf16);
        __syncthreads();
        float* dt = v.dst_tok_f32 + static_cast<sz>(b) * kTokE;
        for (int k = tid; k < static_cast<int>(kTokE); k += kThr) {
            dt[k] = __bfloat162float(__ushort_as_bfloat16(s_bf16[k]));
        }
    }
    const u32 lc = v.dst_lc ? v.dst_lc[b] : 0U, doff = v.dst_off ? v.dst_off[b] : 0U;
    const bool ok =
        lc > 0U && static_cast<u64>(doff) + lc <= static_cast<u32>(max(cfg.cand_cap, 0));
    if (!ok && lc > 0U && tid == 0) {
        v.dst_lc[b] = 0U;
    }
    if (ok && v.src_off) {
        const u64 soff = v.src_off[sd];
        ccp(v.dst_desc, v.src_desc, doff * 16ULL, soff * 16ULL, static_cast<int>(lc) * 16);
        ccp(v.dst_anchor_lp, v.src_anchor_lp, doff, soff, static_cast<int>(lc));
        ccp(v.dst_ema_lp, v.src_ema_lp, doff, soff, static_cast<int>(lc));
    }
    const u64 bu = static_cast<u64>(b), su = sd;
    ccp(v.dst_priv, v.src_priv, bu * 160ULL, su * 160ULL, 160);
    ccp(v.dst_b1, v.src_b1, bu * 34ULL, su * 34ULL, 34);
    ccp(v.dst_ret_v4, v.src_ret_v4, bu * 4ULL, su * 4ULL, 4);
    ccp(v.dst_kyoku_start_p4, v.src_kyoku_start_p4, bu * 4ULL, su * 4ULL, 4);
    ccp(v.dst_b2a, v.src_b2a, bu * 3ULL, su * 3ULL, 3);
    ccp(v.dst_b2b, v.src_b2b, bu * 3ULL, su * 3ULL, 3);
    c1(v.dst_ch, v.src_ch, b, sd, u8{0});
    c1(v.dst_win, v.src_win, b, sd, u8{0});
    c1(v.dst_cat, v.src_cat, b, sd, u8{0});
    c1(v.dst_old_logp, v.src_old_logp, b, sd, 0.0F);
    c1(v.dst_adv, v.src_adv, b, sd, 0.0F);
    c1(v.dst_aw, v.src_aw, b, sd, 1.0F);
    c1(v.dst_cw, v.src_cw, b, sd, 1.0F);
    c1(v.dst_score_delta, v.src_score_delta, b, sd, 0.0F);
}

void launch_v71_gather_unpack_mb(const MbCfg& c, const MbV& v, cudaStream_t s) {
    if (c.batch > 0 && v.row_idx != nullptr) {
        v71_mb_off_k<<<1U, 32U, 0U, s>>>(c, v);
        v71_gather_unpack_mb_kernel<<<static_cast<unsigned int>(c.batch), kThr, 0U, s>>>(c, v);
        cuda_check(cudaGetLastError(), "launch_v71_gather_unpack_mb");
    } else if (v.dst_total_cands != nullptr) {
        zm(v.dst_total_cands, 0, sizeof(u32), s);
    }
}

__global__ void __launch_bounds__(256, 4) v71_extract_kyoku_summary_kernel(
    const u8* __restrict__ src_packed_tok,
    const u32* __restrict__ row_idx,
    V71KyokuTokenSummary* __restrict__ dst,
    int count
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= count) {
        return;
    }
    const sz r = static_cast<sz>(row_idx[i]);
    const auto* tail = reinterpret_cast<const u16*>(
        src_packed_tok + r * pk::kPackedTokenBytesV71 + pk::kPackedV71TailRawOffset
    );
    V71KyokuTokenSummary out{};
    out.honba_raw = __bfloat162float(__ushort_as_bfloat16(tail[4U * 64U + 12U]));
    out.kyotaku_raw = __bfloat162float(__ushort_as_bfloat16(tail[4U * 64U + 13U]));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const u16* sr = tail + static_cast<sz>(q) * 64U;
        out.score_raw[q] = __bfloat162float(__ushort_as_bfloat16(sr[13U]));
        u8 iw = 4U;
#pragma unroll
        for (u8 w = 0U; w < 4U; ++w) {
            if (iw == 4U && __bfloat162float(__ushort_as_bfloat16(sr[8U + w])) > 0.5F) {
                iw = w;
            }
        }
        out.init_wind_code[q] = iw;
    }
    dst[i] = out;
}

void launch_v71_extract_kyoku_summary(
    const std::uint8_t* d_src_packed_tok,
    const std::uint32_t* d_row_idx,
    V71KyokuTokenSummary* d_dst_summary,
    int count,
    cudaStream_t stream
) {
    if (count <= 0) {
        return;
    }
    if (d_src_packed_tok == nullptr || d_row_idx == nullptr || d_dst_summary == nullptr) {
        throw std::invalid_argument("launch_v71_extract_kyoku_summary null pointer");
    }
    const u32 grid = static_cast<u32>((count + 255) / 256);
    v71_extract_kyoku_summary_kernel<<<grid, 256U, 0U, stream>>>(
        d_src_packed_tok,
        d_row_idx,
        d_dst_summary,
        count
    );
    cuda_check(cudaGetLastError(), "v71_extract_kyoku_summary_kernel");
}

}  // namespace kernels

V71SemiMdpArchive::V71SemiMdpArchive(
    u32 cap_dec_in,
    u32 cap_act_in,
    int max_games_in,
    bool alloc_vrpo_cand_logp
)
    : cap_dec(cap_dec_in), cap_act(cap_act_in), max_games(max_games_in) {
    if (cap_dec == 0U || cap_act == 0U || max_games <= 0) {
        throw std::invalid_argument("V71SemiMdpArchive capacities must be positive");
    }
    const sz cd = cap_dec, ca = cap_act, mg = static_cast<sz>(max_games);
    const sz crn = mg * 4U * static_cast<sz>(kCrnKeyCount);
    ArenaPlanner p;
    for (bool c : {false, true}) {
        rp(p, arena, cd * kPackedTokenBytesV71, c, packed_tokens);
        rp(p, arena, ca * kActionWidth, c, desc_i8);
        rp(p, arena, cd, c, offsets, slot, prev_dec, old_logp, adv, actor_weight, critic_weight);
        rp(p, arena, cd, c, kyoku_score_delta, legal_count, chosen_idx, seat, round_id, honba_id);
        rp(p, arena, cd, c, step_flags, is_win_choice, ent_category);
        rp(p, arena, cd * 4U, c, old_value4, old_value4_logits, kyoku_start_p4, kyoku_term_p4);
        rp(p, arena, cd * 4U, c, ret_v4);
        rp(p, arena, ca, c, anchor_cand_logp, ema_cand_logp);
        if (alloc_vrpo_cand_logp) {
            rp(p, arena, ca, c, actor_cand_logp);
        }
        rp(p, arena, cd * kPrivFeatDim, c, priv_f32);
        rp(p, arena, cd * kTileFaces, c, b1_owner_u8);
        rp(p, arena, cd * 3U, c, b2a_tenpai_u8, b2b_waits_u64);
        rp(p, arena, mg * 4U, c, traj_head, d_scores4, d_ranks4);
        rp(p, arena, crn, c, crn_kyoku_z, crn_opp_seen);
        rp(p, arena, crn * 4U, c, crn_opp_v4_logits);
        rp(p, arena, 16U, c, d_crn_stats);
        rp(p, arena, 4U, c, d_cursors, d_sigma_sp);
        if (!c) {
            arena.allocate(p.total_bytes(256U));
            p = ArenaPlanner{};
        }
    }
    arena.zero_async(nullptr);
    reset_cursors(nullptr);
    cuda_check(cudaStreamSynchronize(nullptr), "V71SemiMdpArchive init sync");
}

void V71SemiMdpArchive::reset_cursors(cudaStream_t s) {
    if (d_cursors != nullptr) {
        const sz crn = static_cast<sz>(max_games) * 4U * static_cast<sz>(kCrnKeyCount);
        zm(d_cursors, 0, 16U, s);
        zm(traj_head, 0xFF, static_cast<sz>(max_games) * 16U, s);
        zm(step_flags, 0, static_cast<sz>(cap_dec), s);
        zm(d_sigma_sp, 0, 8U, s);
        zm(crn_opp_seen, 0, crn, s);
        zm(d_crn_stats, 0, 16U * sizeof(float), s);
        zm(crn_kyoku_z, 0xFF, crn * sizeof(float), s);
    }
}

struct V71RolloutCollector::Impl {
    int mg = 0, cap = 0;
    WsPtr aws, pws, rws;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws;
    V71RolloutGraphRunner gr_run{true};
    bool use_h100_graphs = false;
    GpuArena sc;
    mahcu::CompactArchiveViews cv{};
    mahcu::PrivBeliefV71Views pv{};
    float *tok_f32 = nullptr, *lg = nullptr, *v4 = nullptr, *priv_g = nullptr;
    i32* ext = nullptr;
    u32* h_pin = nullptr;

    static int h100_round_batch(int b) noexcept {
        constexpr std::array<int, 18> kT = {
            1,
            2,
            4,
            8,
            16,
            24,
            32,
            48,
            64,
            96,
            128,
            168,
            192,
            256,
            384,
            512,
            768,
            1024,
        };
        for (const int t : kT) {
            if (b <= t) {
                return t;
            }
        }
        return b;
    }

    Impl(V71ModelConfig ac, int max_g, PrecisionMode pr, const V71ModelConfig* pc)
        : mg(max_g),
          cap(compute_safe_cand_cap(max_g)),
          use_h100_graphs(query_device_profile().is_h100) {
        if (mg <= 0) {
            throw std::invalid_argument("V71RolloutCollector max_games must be positive");
        }
        cuda_check(cudaHostAlloc(&h_pin, 16U * sizeof(u32), cudaHostAllocDefault), "rollout pin");
        try {
            if (use_h100_graphs) {
                V71ModelConfig scfg = ac;
                if (pc != nullptr) {
                    scfg.priv_feat_dim = pc->priv_feat_dim;
                }
                const int sh_b = std::max(mg, h100_round_batch(mg));
                const int sh_c = std::max(cap, compute_safe_cand_cap(sh_b));
                sh_ws = std::make_unique<V71SharedForwardWorkspace>(
                    scfg,
                    sh_b,
                    sh_c,
                    pr,
                    pc != nullptr
                );
            } else {
                aws = std::make_unique<Ws>(ac, mg, cap, pr);
                pws = pc ? std::make_unique<Ws>(*pc, mg, 0, pr) : nullptr;
            }
            const bool alias_stage = use_h100_graphs && (sh_ws != nullptr);
            const sz n = static_cast<sz>(mg), cs = static_cast<sz>(cap);
            auto& t = cv;
            ArenaPlanner p;
            for (bool c : {false, true}) {
                rp(p, sc, n * kTokE, c, t.tokens);
                if (!alias_stage) {
                    rp(p, sc, n * kTokE, c, tok_f32);
                    rp(p, sc, cs * kActionWidth, c, t.desc_i8);
                    rp(p, sc, n, c, t.offsets, t.legal_count);
                    rp(p, sc, cs, c, lg);
                    rp(p, sc, n * 4U, c, v4);
                }
                rp(p, sc, n, c, t.slot, ext, t.seat, t.round_id, t.step_flags);
                rp(p, sc, n * kPrivFeatDim, c, pv.priv_f32);
                if (!alias_stage || sh_ws->stage_priv_f32() == nullptr) {
                    rp(p, sc, n * kPrivFeatDim, c, priv_g);
                }
                rp(p, sc, 4U, c, t.d_dec_cursor);
                rp(p, sc, n * kTileFaces, c, pv.b1_owner_u8);
                rp(p, sc, n * 3U, c, pv.b2a_tenpai_u8, pv.b2b_waits_u64);
                if (!c) {
                    sc.allocate(p.total_bytes(256U));
                    p = ArenaPlanner{};
                }
            }
            if (alias_stage) {
                tok_f32 = sh_ws->stage_tokens_f32();
                t.desc_i8 = sh_ws->stage_desc_i8();
                t.offsets = sh_ws->stage_offsets();
                t.legal_count = sh_ws->stage_legal_count();
                lg = sh_ws->stage_logits_out();
                v4 = sh_ws->stage_value_4c_out();
                if (sh_ws->stage_priv_f32() != nullptr) {
                    priv_g = sh_ws->stage_priv_f32();
                }
            }
            t.d_act_cursor = t.d_dec_cursor + 1;
            t.d_turn_active = t.d_dec_cursor + 2;
            t.cap_dec = static_cast<u32>(mg);
            t.cap_act = static_cast<u32>(cap);
            sc.zero_async(nullptr);
            cuda_check(cudaStreamSynchronize(nullptr), "V71RolloutCollector init sync");
        } catch (...) {
            (void)cudaFreeHost(h_pin);
            h_pin = nullptr;
            throw;
        }
    }

    ~Impl() noexcept {
        if (h_pin != nullptr) {
            (void)cudaFreeHost(h_pin);
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    static bool fits(const WsPtr& s, const V71PolicyParams& pr, int nb, int nc) {
        const auto& y = pr.config();
        return s && s->precision == pr.precision() && s->max_batch >= nb && s->max_cands >= nc &&
            s->cfg.width == y.width && s->cfg.depth == y.depth && s->cfg.heads == y.heads &&
            s->cfg.ff == y.ff && s->cfg.token_width == y.token_width &&
            s->cfg.is_priv_critic == y.is_priv_critic;
    }

    Ws& ws(WsPtr& s, const V71PolicyParams& pr, int nb, int nc) {
        if (!fits(s, pr, nb, nc)) {
            const int alloc_b = std::max(mg, nb);
            const int alloc_c = (nc > 0) ? std::max(cap, nc) : 0;
            s = std::make_unique<Ws>(pr.config(), alloc_b, alloc_c, pr.precision());
        }
        return *s;
    }

    bool can_graph(const V71PolicyParams& pr, int nb, int nc) const noexcept {
        if (!use_h100_graphs || !sh_ws) {
            return false;
        }
        const auto& a = sh_ws->config();
        const auto& y = pr.config();
        return sh_ws->precision() == pr.precision() && sh_ws->max_batch() >= nb &&
            sh_ws->max_cands() >= nc && a.width == y.width && a.depth == y.depth &&
            a.heads == y.heads && a.ff == y.ff && a.token_width == y.token_width &&
            a.pma_seeds == y.pma_seeds && a.critic_classes == y.critic_classes &&
            a.hl_gauss_bins == y.hl_gauss_bins &&
            (!y.is_priv_critic ||
             (sh_ws->stage_priv_f32() != nullptr && a.priv_feat_dim == y.priv_feat_dim));
    }

    void run_fwd(
        V71PolicyRunner& run,
        const V71PolicyParams& pr,
        WsPtr& fallback_slot,
        const FIn& fi,
        const V71ForwardOutputs& fo,
        cudaStream_t s
    ) {
        if (can_graph(pr, fi.batch, fi.cand_cap)) {
            gr_run.forward(run, pr, *sh_ws, fi, fo, s);
            return;
        }
        auto& w = ws(fallback_slot, pr, fi.batch, fi.cand_cap);
        run.forward(pr, w, fi, fo, s);
    }
};

V71RolloutCollector::V71RolloutCollector(
    V71ModelConfig ac,
    int mg,
    PrecisionMode pr,
    const V71ModelConfig* pc
)
    : impl_(std::make_unique<Impl>(ac, mg, pr, pc)) {}

V71RolloutCollector::~V71RolloutCollector() = default;

V71RolloutStats V71RolloutCollector::collect_self_play(
    mahcu::CudaBatch& bat,
    const V71PolicyParams& actor,
    V71PolicyRunner& run,
    V71SemiMdpArchive& a,
    const u64* seeds,
    u64 seed,
    float temp,
    const V71PolicyParams* pc,
    cudaStream_t s
) {
    const auto t0 = std::chrono::steady_clock::now();
    const int games = bat.games();
    auto& m = *impl_;
    if (games <= 0 || games > m.mg || games > a.max_games || !seeds || !(temp > 0.0F) ||
        !std::isfinite(temp)) {
        throw std::invalid_argument("collect_self_play invalid arguments");
    }
    if (!m.use_h100_graphs) {
        (void)m.ws(m.aws, actor, games, m.cap);
        if (pc != nullptr) {
            (void)m.ws(m.pws, *pc, games, 0);
        }
    }
    bat.reset_with_host_seeds(seeds);
    u32* const cur0 = m.h_pin;
    u32* const cur1 = m.h_pin + 4;
    d2h(cur0, a.d_cursors, 16U, s);
    u32 last_a = static_cast<u32>(games);
    const SpOut so{
        {nullptr, a.desc_i8, a.offsets, a.legal_count, a.slot, a.seat, a.round_id, a.step_flags},
        {a.priv_f32, a.b1_owner_u8, a.b2a_tenpai_u8, a.b2b_waits_u64},
        {m.ext,
         a.prev_dec,
         a.traj_head,
         a.d_cursors,
         a.old_logp,
         a.old_value4,
         a.old_value4_logits,
         a.actor_cand_logp},
        {a.packed_tokens, a.chosen_idx, a.is_win_choice, a.ent_category, a.honba_id}
    };
    const float it = 1.0F / temp;
    for (u32 turn = 0U; turn < 2048U; ++turn) {
        zm(m.cv.d_dec_cursor, 0, 12U, s);
        bat.encode_packet_v71_async(m.cv, s);
        bat.extract_v71_priv_and_belief_async(m.pv, s);
        d2h(cur1, m.cv.d_dec_cursor, 8U, s);
        const u32 td = cur1[0], ta = cur1[1];
        if ((last_a = td) == 0U) {
            break;
        }
        if (td > static_cast<u32>(games) || ta > static_cast<u32>(m.cap)) {
            throw std::runtime_error("collect_self_play turn exceeded candidate cap");
        }
        const auto* bf = reinterpret_cast<const __nv_bfloat16*>(m.cv.tokens);
        kernels::launch_v71_cast_bf16_to_f32(bf, m.tok_f32, static_cast<sz>(td) * kTokE, s);
        const int tdi = static_cast<int>(td), tai = static_cast<int>(ta);
        FIn fi{m.tok_f32, m.cv.desc_i8, m.cv.offsets, m.cv.legal_count, nullptr, tdi, tai, tai};
        m.run_fwd(run, actor, m.aws, fi, {m.lg, pc ? nullptr : m.v4, nullptr, nullptr}, s);
        if (pc != nullptr) {
            v71_gp_k<<<td, kThr, 0U, s>>>(m.pv.priv_f32, m.cv.slot, m.priv_g, tdi);
            FIn pi{m.tok_f32, nullptr, nullptr, nullptr, m.priv_g, tdi, 0, 0};
            m.run_fwd(run, *pc, m.pws, pi, {nullptr, m.v4, nullptr, nullptr}, s);
        }
        zm(m.ext, 0xFF, static_cast<sz>(games) * sizeof(i32), s);
        SpIn si{m.cv, m.pv, m.lg, m.v4, tdi, a.cap_dec, a.cap_act, turn, seed, it};
        v71_sp_sample_k<<<td, kThr, 0U, s>>>(si, so);
        cuda_check(cudaGetLastError(), "v71_sp_sample_k");
        bat.step_cohort_async(m.ext, s, true);
    }
    bat.extract_outcomes_async(a.d_scores4, a.d_ranks4, s);
    d2h(cur1, a.d_cursors, 16U, s);
    const int done = (last_a == 0U) ? games : std::max(0, games - static_cast<int>(last_a));
    using Ms = std::chrono::duration<double, std::milli>;
    const double ms = Ms(std::chrono::steady_clock::now() - t0).count();
    return {cur1[0] - cur0[0], cur1[1] - cur0[1], cur1[3] - cur0[3], done, ms};
}

void V71RolloutCollector::compute_ref_cand_logp(
    const V71PolicyParams& ref,
    V71PolicyRunner& run,
    const V71SemiMdpArchive& a,
    u32 nd,
    float* out_lp,
    cudaStream_t s,
    const u8* h_lc
) {
    if (nd == 0U) {
        return;
    }
    if (out_lp == nullptr || nd > a.cap_dec) {
        throw std::invalid_argument("compute_ref_cand_logp invalid arguments");
    }
    auto& m = *impl_;
    const int cmax = std::min(m.mg, 512), ccap = compute_safe_cand_cap(cmax);
    for (u32 st = 0U; st < nd; st += static_cast<u32>(cmax)) {
        const auto cb = static_cast<int>(std::min<u32>(static_cast<u32>(cmax), nd - st));
        const u8* pt = a.packed_tokens + static_cast<sz>(st) * kPackedTokenBytesV71;
        MbV gv{nullptr, pt, a.desc_i8, a.offsets + st, a.legal_count + st};
        gv.dst_tok_f32 = m.tok_f32;
        gv.dst_desc = m.cv.desc_i8;
        gv.dst_off = m.cv.offsets;
        gv.dst_lc = m.cv.legal_count;
        gv.dst_total_cands = m.cv.d_dec_cursor;
        const MbCfg mc{cb, ccap};
        v71_mb_off_k<<<1U, 32U, 0U, s>>>(mc, gv);
        kernels::v71_gather_unpack_mb_kernel<<<static_cast<u32>(cb), kThr, 0U, s>>>(mc, gv);
        u32 cc = 0U;
        if (h_lc != nullptr) {
            u32 run_c = 0U;
            const auto cap64 = static_cast<u64>(ccap);
            for (int i = 0; i < cb; ++i) {
                const u32 lcu = h_lc[st + static_cast<u32>(i)];
                const u32 off = run_c;
                run_c += lcu;
                if (lcu > 0U && static_cast<u64>(off) + lcu <= cap64) {
                    cc = std::max(cc, off + lcu);
                }
            }
        } else {
            d2h(m.h_pin, m.cv.d_dec_cursor, 4U, s);
            cc = m.h_pin[0];
        }
        if (cc > 0U) {
            const int cci = static_cast<int>(cc);
            FIn fi{m.tok_f32, m.cv.desc_i8, m.cv.offsets, m.cv.legal_count, nullptr, cb, cci, cci};
            if (m.can_graph(ref, cb, cci)) {
                m.gr_run.forward(run, ref, *m.sh_ws, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            } else {
                auto& ws =
                    Impl::fits(m.aws, ref, cmax, ccap) ? *m.aws : m.ws(m.rws, ref, cmax, ccap);
                run.forward(ref, ws, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            }
            SpIn ri{m.cv, {}, m.lg, nullptr, cb, 0U, a.cap_act, 0U, 0ULL, 1.0F};
            SpOut ro{{nullptr, nullptr, a.offsets + st}, {}, {}, {}};
            ro.o.lp = out_lp;
            v71_sp_sample_k<<<static_cast<u32>(cb), kThr, 0U, s>>>(ri, ro);
            cuda_check(cudaGetLastError(), "v71_sp_sample_k ref");
        }
    }
}

void V71RolloutCollector::compute_ref_cand_logp_pair(
    const V71PolicyParams& ref0,
    float* out_lp0,
    const V71PolicyParams& ref1,
    float* out_lp1,
    V71PolicyRunner& run,
    const V71SemiMdpArchive& a,
    u32 nd,
    cudaStream_t s,
    const u8* h_lc
) {
    if (nd == 0U) {
        return;
    }
    if (out_lp0 == nullptr || out_lp1 == nullptr || nd > a.cap_dec) {
        throw std::invalid_argument("compute_ref_cand_logp_pair invalid arguments");
    }
    auto& m = *impl_;
    const int cmax = std::min(m.mg, 512), ccap = compute_safe_cand_cap(cmax);
    for (u32 st = 0U; st < nd; st += static_cast<u32>(cmax)) {
        const auto cb = static_cast<int>(std::min<u32>(static_cast<u32>(cmax), nd - st));
        const u8* pt = a.packed_tokens + static_cast<sz>(st) * kPackedTokenBytesV71;
        MbV gv{nullptr, pt, a.desc_i8, a.offsets + st, a.legal_count + st};
        gv.dst_tok_f32 = m.tok_f32;
        gv.dst_desc = m.cv.desc_i8;
        gv.dst_off = m.cv.offsets;
        gv.dst_lc = m.cv.legal_count;
        gv.dst_total_cands = m.cv.d_dec_cursor;
        const MbCfg mc{cb, ccap};
        v71_mb_off_k<<<1U, 32U, 0U, s>>>(mc, gv);
        kernels::v71_gather_unpack_mb_kernel<<<static_cast<u32>(cb), kThr, 0U, s>>>(mc, gv);
        u32 cc = 0U;
        if (h_lc != nullptr) {
            u32 run_c = 0U;
            const auto cap64 = static_cast<u64>(ccap);
            for (int i = 0; i < cb; ++i) {
                const u32 lcu = h_lc[st + static_cast<u32>(i)];
                const u32 off = run_c;
                run_c += lcu;
                if (lcu > 0U && static_cast<u64>(off) + lcu <= cap64) {
                    cc = std::max(cc, off + lcu);
                }
            }
        } else {
            d2h(m.h_pin, m.cv.d_dec_cursor, 4U, s);
            cc = m.h_pin[0];
        }
        if (cc > 0U) {
            const int cci = static_cast<int>(cc);
            FIn fi{m.tok_f32, m.cv.desc_i8, m.cv.offsets, m.cv.legal_count, nullptr, cb, cci, cci};
            SpIn ri{m.cv, {}, m.lg, nullptr, cb, 0U, a.cap_act, 0U, 0ULL, 1.0F};
            SpOut ro{{nullptr, nullptr, a.offsets + st}, {}, {}, {}};

            if (m.can_graph(ref0, cb, cci)) {
                m.gr_run.forward(run, ref0, *m.sh_ws, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            } else {
                auto& ws0 =
                    Impl::fits(m.aws, ref0, cmax, ccap) ? *m.aws : m.ws(m.rws, ref0, cmax, ccap);
                run.forward(ref0, ws0, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            }
            ro.o.lp = out_lp0;
            v71_sp_sample_k<<<static_cast<u32>(cb), kThr, 0U, s>>>(ri, ro);

            if (m.can_graph(ref1, cb, cci)) {
                m.gr_run.forward(run, ref1, *m.sh_ws, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            } else {
                auto& ws1 =
                    Impl::fits(m.aws, ref1, cmax, ccap) ? *m.aws : m.ws(m.rws, ref1, cmax, ccap);
                run.forward(ref1, ws1, fi, {m.lg, nullptr, nullptr, nullptr}, s);
            }
            ro.o.lp = out_lp1;
            v71_sp_sample_k<<<static_cast<u32>(cb), kThr, 0U, s>>>(ri, ro);
            cuda_check(cudaGetLastError(), "v71_sp_sample_k ref pair");
        }
    }
}

}  // namespace hydra3::v71
