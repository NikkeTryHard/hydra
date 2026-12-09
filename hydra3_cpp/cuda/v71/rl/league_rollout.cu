#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "detail/token_pack_v71.cuh"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"

namespace hydra3::v71 {

namespace kernels {

struct PfspSubBuf {
    std::uint32_t *src = nullptr, *off = nullptr;
    std::uint8_t* lc = nullptr;
    std::int8_t* desc = nullptr;
    float *tok = nullptr, *lg = nullptr;
};

struct PfspScatterCfg {
    int max_rows = 0;
};

struct PfspScatterViews {
    mahcu::CompactArchiveViews t{};
    const float* src_priv = nullptr;
    const std::uint8_t* row_is_f = nullptr;
    const std::uint32_t *row_si = nullptr, *row_so = nullptr;
    float* f_priv = nullptr;
    float* o_priv = nullptr;
    PfspSubBuf f{}, o{};
    const std::uint32_t* row_oci = nullptr;
    float* o_crit_tok = nullptr;
};

// Exported zero-spill PFSP scatter kernel: splits active turn rows into contiguous focal and
// opponent FP32 token + compacted descriptor sub-batches (plus focal/opponent priv features).
__global__ void __launch_bounds__(128, 4) v71_league_pfsp_scatter_kernel(
    PfspScatterCfg cfg,
    PfspScatterViews v
) {
    constexpr int kThr = 128;
    constexpr std::size_t kTokE = hydra3::kernels::detail::kUnpackedTokenElemsV71;
    const std::uint32_t d = blockIdx.x, td = *v.t.d_dec_cursor;
    if (d >= td || d >= static_cast<std::uint32_t>(cfg.max_rows)) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const bool focal = (v.row_is_f[d] != 0U);
    const std::uint32_t si = v.row_si[d], so = v.row_so[d], soff = v.t.offsets[d];
    const std::uint32_t oci = (!focal && v.row_oci != nullptr) ? v.row_oci[d] : 0xFFFFFFFFU;
    const int lc = static_cast<int>(v.t.legal_count[d]);
    const std::uint16_t* st = v.t.tokens + static_cast<std::size_t>(d) * kTokE;
    float* dt = (focal ? v.f.tok : v.o.tok) + static_cast<std::size_t>(si) * kTokE;
    float* oct = (oci != 0xFFFFFFFFU && v.o_crit_tok != nullptr)
        ? (v.o_crit_tok + static_cast<std::size_t>(oci) * kTokE)
        : nullptr;
    for (int k = tid; k < static_cast<int>(kTokE); k += kThr) {
        const float val = __bfloat162float(__ushort_as_bfloat16(st[k]));
        dt[k] = val;
        if (oct != nullptr) {
            oct[k] = val;
        }
    }
    std::int8_t* dd = (focal ? v.f.desc : v.o.desc) + static_cast<std::size_t>(so) * kActionWidth;
    const std::int8_t* sd = v.t.desc_i8 + static_cast<std::size_t>(soff) * kActionWidth;
    for (int k = tid; k < lc * kActionWidth; k += kThr) {
        dd[k] = sd[k];
    }
    if (v.src_priv != nullptr) {
        float* dp = nullptr;
        if (focal && v.f_priv != nullptr) {
            dp = v.f_priv + static_cast<std::size_t>(si) * kPrivFeatDim;
        } else if (!focal && oci != 0xFFFFFFFFU && v.o_priv != nullptr) {
            dp = v.o_priv + static_cast<std::size_t>(oci) * kPrivFeatDim;
        }
        if (dp != nullptr) {
            const float* sp = v.src_priv + static_cast<std::size_t>(v.t.slot[d]) * kPrivFeatDim;
            for (int k = tid; k < kPrivFeatDim; k += kThr) {
                dp[k] = sp[k];
            }
        }
    }
}

}  // namespace kernels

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
using FIn = V71ForwardInputs;
using Sub = kernels::PfspSubBuf;
using ScV = kernels::PfspScatterViews;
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

__device__ __forceinline__ void mark_ron_loser_dev(
    const std::int8_t* desc_row,
    u8 actor_seat,
    u8 cur_round,
    u16 gsl,
    u32 cap_d,
    const i32* traj_head,
    const u8* round_id,
    u8* step_flags
) {
    if (desc_row[1] == 9 && traj_head != nullptr && step_flags != nullptr && round_id != nullptr) {
        const int src_rel = static_cast<int>(desc_row[2]);
        if (src_rel >= 1 && src_rel <= 3) {
            const u32 ls = (static_cast<u32>(actor_seat) + static_cast<u32>(src_rel)) & 3U;
            const i32 ld = traj_head[static_cast<u32>(gsl) * 4U + ls];
            if (ld >= 0 && static_cast<u32>(ld) < cap_d && round_id[ld] == cur_round) {
                atomic_or_u8(step_flags, static_cast<u32>(ld), kStepFlagDealtIn);
            }
        }
    }
}

void d2h(void* h, const void* d, sz n, cudaStream_t st) {
    cuda_check(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, st), "v71_league d2h");
    cuda_check(cudaStreamSynchronize(st), "v71_league sync");
}

void zm(void* d, int v, sz n, cudaStream_t st) {
    cuda_check(cudaMemsetAsync(d, v, n, st), "v71_league memset");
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
__device__ __forceinline__ void ccp(T* d, const T* s, u64 doff, u64 soff, int n) {
    if (d != nullptr && s != nullptr) {
        for (int k = static_cast<int>(threadIdx.x); k < n; k += kThr) {
            d[doff + static_cast<u64>(k)] = s[soff + static_cast<u64>(k)];
        }
    }
}

struct PartCfg {
    int max_rows = 0, seat_off = 0, slot_off = 0;
};

struct PartViews {
    mahcu::CompactArchiveViews t{};
    u32* sub_cnt = nullptr;
    u8* row_is_f = nullptr;
    u32 *row_si = nullptr, *row_so = nullptr;
    Sub f{}, o{};
    const u8* opp_seen = nullptr;
    u32* row_oci = nullptr;
    u32* opp_ci = nullptr;
};

__global__ void __launch_bounds__(kThr, 4) v71_pfsp_part_k(PartCfg c, PartViews v) {
    const u32 d = blockIdx.x * static_cast<u32>(kThr) + threadIdx.x, td = *v.t.d_dec_cursor;
    if (d >= td || d >= static_cast<u32>(c.max_rows)) {
        return;
    }
    const u16 sl = v.t.slot[d];
    const u8 st = v.t.seat[d], lc = v.t.legal_count[d];
    const bool focal = (static_cast<int>(st) == ((static_cast<int>(sl) + c.seat_off) & 3));
    const u32 si = atomicAdd(&v.sub_cnt[focal ? 0 : 2], 1U);
    const u32 so = atomicAdd(&v.sub_cnt[focal ? 1 : 3], static_cast<u32>(lc));
    v.row_is_f[d] = focal ? 1U : 0U;
    v.row_si[d] = si;
    v.row_so[d] = so;
    const Sub& dst = focal ? v.f : v.o;
    dst.src[si] = d;
    dst.off[si] = so;
    dst.lc[si] = lc;
    u32 oci = 0xFFFFFFFFU;
    if (!focal && v.opp_seen != nullptr) {
        const u16 gsl = static_cast<u16>(c.slot_off + static_cast<int>(sl));
        const u8 hb0 = decode_honba_bf16(v.t.tokens[static_cast<sz>(d) * kTokE + 2444U]);
        const u32 rid = min(static_cast<u32>(v.t.round_id[d]), u32{kCrnKeyRounds - 1});
        const u32 hb = min(static_cast<u32>(hb0), u32{kCrnKeyHonba - 1});
        const sz cidx =
            (static_cast<sz>(gsl) * 4U + (static_cast<u32>(st) & 3U)) * sz{kCrnKeyCount} +
            rid * u32{kCrnKeyHonba} + hb;
        if (v.opp_seen[cidx] == 0U) {
            oci = atomicAdd(&v.sub_cnt[4], 1U);
        }
    }
    if (v.row_oci != nullptr) {
        v.row_oci[d] = oci;
    }
    if (!focal && v.opp_ci != nullptr) {
        v.opp_ci[si] = oci;
    }
}

struct UnifiedPartCfg {
    int max_rows = 0;
    int slot_off = 0;
    int num_opps = 0;
};

struct UnifiedPartViews {
    mahcu::CompactArchiveViews t{};
    u32* sub_cnt = nullptr;
    const u8* game_fseat = nullptr;
    const u8* game_ogrp = nullptr;
    u8* row_is_f = nullptr;
    u8* row_grp = nullptr;
    u32 *row_si = nullptr, *row_so = nullptr;
    Sub f{}, o{};
    const u8* opp_seen = nullptr;
    u32* row_oci = nullptr;
    u32* opp_ci = nullptr;
};

// Single-CTA unified PFSP partition kernel: packs all active sub-cohorts into 1 focal
// batch plus contiguous per-unique-opponent batches (with 0-based candidate offsets per group)
// so v71_league_pfsp_scatter_kernel and V71RolloutGraphRunner run across all 92 games at once.
__global__ void __launch_bounds__(kThr, 4) v71_pfsp_unified_part_k(
    UnifiedPartCfg c,
    UnifiedPartViews v
) {
    constexpr int kMaxGrp = kPfspMaxSubCohorts + 1;
    __shared__ u32 s_cnt[kMaxGrp];
    __shared__ u32 s_acnt[kMaxGrp];
    __shared__ u32 s_base_r[kPfspMaxSubCohorts];
    __shared__ u32 s_base_a[kPfspMaxSubCohorts];
    __shared__ u32 s_oc;

    const u32 tid = threadIdx.x;
    if (tid < static_cast<u32>(kMaxGrp)) {
        s_cnt[tid] = 0U;
        s_acnt[tid] = 0U;
    }
    if (tid == 0U) {
        s_oc = 0U;
    }
    __syncthreads();

    const u32 td = min(*v.t.d_dec_cursor, static_cast<u32>(c.max_rows));
    for (u32 d = tid; d < td; d += static_cast<u32>(kThr)) {
        const u16 sl = v.t.slot[d];
        const u8 st = v.t.seat[d], lc = v.t.legal_count[d];
        const bool focal = (st == v.game_fseat[sl]);
        const u32 grp = focal ? 0U : (1U + static_cast<u32>(v.game_ogrp[sl]));
        v.row_is_f[d] = focal ? 1U : 0U;
        v.row_grp[d] = static_cast<u8>(grp);
        v.row_si[d] = atomicAdd(&s_cnt[grp], 1U);
        v.row_so[d] = atomicAdd(&s_acnt[grp], static_cast<u32>(lc));
        u32 oci = 0xFFFFFFFFU;
        if (!focal && v.opp_seen != nullptr) {
            const u16 gsl = static_cast<u16>(c.slot_off + static_cast<int>(sl));
            const u8 hb0 = decode_honba_bf16(v.t.tokens[static_cast<sz>(d) * kTokE + 2444U]);
            const u32 rid = min(static_cast<u32>(v.t.round_id[d]), u32{kCrnKeyRounds - 1});
            const u32 hb = min(static_cast<u32>(hb0), u32{kCrnKeyHonba - 1});
            const sz cidx =
                (static_cast<sz>(gsl) * 4U + (static_cast<u32>(st) & 3U)) * sz{kCrnKeyCount} +
                rid * u32{kCrnKeyHonba} + hb;
            if (v.opp_seen[cidx] == 0U) {
                oci = atomicAdd(&s_oc, 1U);
            }
        }
        if (v.row_oci != nullptr) {
            v.row_oci[d] = oci;
        }
    }
    __syncthreads();

    if (tid == 0U) {
        u32 br = 0U, ba = 0U;
        for (int u = 0; u < c.num_opps; ++u) {
            s_base_r[u] = br;
            s_base_a[u] = ba;
            const u32 cnt_u = s_cnt[1 + u];
            const u32 acnt_u = s_acnt[1 + u];
            v.sub_cnt[5 + 2 * u] = cnt_u;
            v.sub_cnt[5 + 2 * u + 1] = acnt_u;
            br += cnt_u;
            ba += acnt_u;
        }
        v.sub_cnt[0] = s_cnt[0];
        v.sub_cnt[1] = s_acnt[0];
        v.sub_cnt[2] = br;
        v.sub_cnt[3] = ba;
        v.sub_cnt[4] = s_oc;
    }
    __syncthreads();

    for (u32 d = tid; d < td; d += static_cast<u32>(kThr)) {
        const u32 grp = static_cast<u32>(v.row_grp[d]);
        const u32 li = v.row_si[d];
        const u32 la = v.row_so[d];
        const u8 lc = v.t.legal_count[d];
        if (grp == 0U) {
            v.f.src[li] = d;
            v.f.off[li] = la;
            v.f.lc[li] = lc;
        } else {
            const u32 u = grp - 1U;
            const u32 gi = s_base_r[u] + li;
            const u32 ga = s_base_a[u] + la;
            v.row_si[d] = gi;
            v.row_so[d] = ga;
            v.o.src[gi] = d;
            v.o.off[gi] = la;
            v.o.lc[gi] = lc;
            if (v.opp_ci != nullptr) {
                v.opp_ci[gi] = (v.row_oci != nullptr) ? v.row_oci[d] : 0xFFFFFFFFU;
            }
        }
    }
}

struct SampIn {
    mahcu::CompactArchiveViews t{};
    mahcu::PrivBeliefV71Views pb{};
    Sub sb{};
    const float* v4 = nullptr;
    int sub_n = 0, slot_off = 0;
    u32 cap_d = 0U, cap_a = 0U, turn = 0U;
    u64 seed = 0ULL;
    float it = 1.0F;
    const u32* opp_ci = nullptr;
    const u64* sub_aseeds = nullptr;
    const u8* game_sub = nullptr;
};

struct SampOut {
    mahcu::CompactArchiveViews a{};
    mahcu::PrivBeliefV71Views pb{};

    struct {
        i32 *ext = nullptr, *prev = nullptr, *head = nullptr;
        u32* cur = nullptr;
        float *lp = nullptr, *av4 = nullptr, *av4_logits = nullptr, *opp_v4 = nullptr;
        float* cand_lp = nullptr;
    } o{};

    struct {
        u8 *ptok = nullptr, *ch = nullptr, *win = nullptr, *cat = nullptr;
        u8 *honba = nullptr, *opp_seen = nullptr;
    } g{};
};

// Samples focal (cur != nullptr: archives ONLY focal rows with kStepFlagIsLeague) or opponent
// (cur == nullptr: writes ONLY ext[sl] at identical temperature, zero archive writes).
__global__ void __launch_bounds__(kThr, 4) v71_pfsp_sample_k(SampIn in, SampOut out) {
    __shared__ u32 s_da[2];
    __shared__ float s_lse;
    const int si = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lc = (si < in.sub_n) ? static_cast<int>(in.sb.lc[si]) : 0;
    if (lc <= 0 || (out.o.cur == nullptr && tid >= 32)) {
        return;
    }
    const u32 d = in.sb.src[si], off = in.sb.off[si];
    const u16 sl = in.t.slot[d], gsl = static_cast<u16>(in.slot_off + static_cast<int>(sl));
    if (tid < 32) {
        float mx = -INFINITY, se = 0.0F;
        u32 fl = 0U;
        for (int k = tid; k < lc; k += 32) {
            const u32 r = off + static_cast<u32>(k);
            mx = fmaxf(mx, in.sb.lg[r] * in.it);
            const int kd = out.o.cur ? in.sb.desc[static_cast<sz>(r) * 16U + 1U] : 0;
            fl |= (kd == 9 || kd == 10)
                ? 1U
                : ((kd == 3) ? 2U : ((kd == 7 || kd == 8) ? 8U : ((kd >= 4 && kd <= 6) ? 4U : 0U)));
        }
        mx = wred<1>(mx);
        for (int k = tid; k < lc; k += 32) {
            se += expf(in.sb.lg[off + static_cast<u32>(k)] * in.it - mx);
        }
        se = fmaxf(wred<0>(se), 1.0e-30F);
        const u64 row_seed = (in.sub_aseeds != nullptr && in.game_sub != nullptr)
            ? in.sub_aseeds[in.game_sub[sl]]
            : in.seed;
        const float tgt = philox_u01(row_seed ^ in.turn, in.turn, gsl) * se;
        float pfx = 0.0F;
        int ch = lc - 1;
        for (int b = 0; b < lc; b += 32) {
            const int k = b + tid;
            const float p = (k < lc) ? expf(in.sb.lg[off + static_cast<u32>(k)] * in.it - mx) : 0;
            const float cdf = wscan(p, tid);
            if (const u32 hit = __ballot_sync(0xFFFFFFFFU, k < lc && pfx + cdf >= tgt); hit != 0U) {
                ch = b + __ffs(static_cast<int>(hit)) - 1;
                break;
            }
            pfx += __shfl_sync(0xFFFFFFFFU, cdf, 31);
        }
        const u32 cr = off + static_cast<u32>(ch);
        const std::int8_t* cr_desc = in.sb.desc + static_cast<sz>(cr) * 16U;
        if (out.o.cur == nullptr) {
            if (tid == 0) {
                out.o.ext[sl] = static_cast<u8>(cr_desc[0]);
                mark_ron_loser_dev(
                    cr_desc,
                    in.t.seat[d],
                    in.t.round_id[d],
                    gsl,
                    in.cap_d,
                    out.o.head,
                    out.a.round_id,
                    out.a.step_flags
                );
                const u32 oci = (in.opp_ci != nullptr) ? in.opp_ci[si] : static_cast<u32>(si);
                if (oci != 0xFFFFFFFFU && in.v4 != nullptr && out.o.opp_v4 != nullptr &&
                    out.g.opp_seen != nullptr) {
                    const u8 hb0 =
                        decode_honba_bf16(in.t.tokens[static_cast<sz>(d) * kTokE + 2444U]);
                    const u32 st = static_cast<u32>(in.t.seat[d]) & 3U;
                    const u32 rid = min(static_cast<u32>(in.t.round_id[d]), u32{kCrnKeyRounds - 1});
                    const u32 hb = min(static_cast<u32>(hb0), u32{kCrnKeyHonba - 1});
                    const sz cidx = (static_cast<sz>(gsl) * 4U + st) * sz{kCrnKeyCount} +
                        rid * u32{kCrnKeyHonba} + hb;
                    if (out.g.opp_seen[cidx] == 0U) {
                        for (sz l = 0U; l < 4U; ++l) {
                            out.o.opp_v4[cidx * 4U + l] = in.v4[static_cast<sz>(oci) * 4U + l];
                        }
                        out.g.opp_seen[cidx] = 1U;
                    }
                }
            }
            return;
        }
        fl = __reduce_or_sync(0xFFFFFFFFU, fl);
        if (tid == 0) {
            const float lse = mx + logf(se);
            s_lse = lse;
            out.o.ext[sl] = static_cast<u8>(cr_desc[0]);
            mark_ron_loser_dev(
                cr_desc,
                in.t.seat[d],
                in.t.round_id[d],
                gsl,
                in.cap_d,
                out.o.head,
                out.a.round_id,
                out.a.step_flags
            );
            auto* cur64 = reinterpret_cast<ull*>(out.o.cur);
            const u32 lcu = static_cast<u32>(lc);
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
                out.a.slot[dst] = gsl;
                out.a.seat[dst] = st;
                out.a.round_id[dst] = in.t.round_id[d];
                if (out.g.honba != nullptr) {
                    out.g.honba[dst] =
                        decode_honba_bf16(in.t.tokens[static_cast<sz>(d) * kTokE + 2444U]);
                }
                atomic_or_u8(
                    out.a.step_flags,
                    dst,
                    static_cast<u8>(in.t.step_flags[d] | kStepFlagIsLeague)
                );
                out.g.win[dst] = static_cast<u8>((fl & 1U) ? 1U : 0U);
                out.g.cat[dst] = (fl & 2U)
                    ? kEntCatRiichi
                    : ((fl & 8U) ? kEntCatKan : ((fl & 4U) ? kEntCatCall : kEntCatDiscard));
                out.o.lp[dst] = in.sb.lg[cr] * in.it - lse;
                const u32 key = static_cast<u32>(gsl) * 4U + static_cast<u32>(st);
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
    const u64 du = dst, su = sl, ds = d, ss = static_cast<u64>(si);
    pk::pack_token_block_v71_bf16(in.t.tokens + ds * kTokE, out.g.ptok + du * 2080U);
    ccp(out.a.desc_i8, in.sb.desc, dact * 16ULL, off * 16ULL, lc * 16);
    if (out.o.cand_lp != nullptr) {
        for (int k = tid; k < lc; k += kThr) {
            out.o.cand_lp[dact + static_cast<u32>(k)] =
                in.sb.lg[off + static_cast<u32>(k)] * in.it - s_lse;
        }
    }
    ccp(out.pb.priv_f32, in.pb.priv_f32, du * 160ULL, su * 160ULL, 160);
    ccp(out.pb.b1_owner_u8, in.pb.b1_owner_u8, du * 34ULL, su * 34ULL, 34);
    ccp(out.pb.b2a_tenpai_u8, in.pb.b2a_tenpai_u8, du * 3ULL, su * 3ULL, 3);
    ccp(out.pb.b2b_waits_u64, in.pb.b2b_waits_u64, du * 3ULL, su * 3ULL, 3);
    if (tid < 4) {
        const auto l = static_cast<sz>(tid);
        const float z = in.v4[ss * 4U + l], vm = fmaxf(z, __shfl_xor_sync(0xFU, z, 1));
        const float e = expf(z - fmaxf(vm, __shfl_xor_sync(0xFU, vm, 2)));
        const float sv = e + __shfl_xor_sync(0xFU, e, 1);
        out.o.av4[du * 4U + l] = e / fmaxf(sv + __shfl_xor_sync(0xFU, sv, 2), 1.0e-30F);
        if (out.o.av4_logits != nullptr) {
            out.o.av4_logits[du * 4U + l] = z;
        }
    }
}

struct BatchSlot {
    const u32* shanten = nullptr;
    int games = 0;
    bool crn_wall = false;
    std::unique_ptr<mahcu::CudaBatch> bat;
};

}  // namespace

struct V71LeagueRolloutCollector::Impl {
    int mg = 0, cap = 0, crn_group = 4;
    WsPtr cws, ows, pws;
    GpuArena sc;
    mahcu::CompactArchiveViews cv{};
    mahcu::PrivBeliefV71Views pv{};
    Sub foc{}, opp{};
    u32 *row_si = nullptr, *row_so = nullptr, *row_oci = nullptr, *opp_ci = nullptr;
    u8 *row_is_f = nullptr, *row_grp = nullptr;
    u8 *game_fseat = nullptr, *game_ogrp = nullptr, *game_sub = nullptr;
    u64* sub_aseeds = nullptr;
    float *f_priv = nullptr, *o_priv = nullptr, *f_v4 = nullptr, *o_v4 = nullptr;
    float* o_crit_tok = nullptr;
    i32* ext = nullptr;
    std::vector<BatchSlot> batches;
    std::vector<u64> h_seeds;
    std::vector<u8> h_ranks;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws;
    V71RolloutGraphRunner gr_run{true};
    bool use_h100_graphs = false;
    int unified_mode = -1;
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
            throw std::invalid_argument("V71LeagueRolloutCollector max_games must be positive");
        }
        cuda_check(cudaHostAlloc(&h_pin, 32U * sizeof(u32), cudaHostAllocDefault), "lg pin");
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
                cws = std::make_unique<Ws>(ac, mg, cap, pr);
                pws = pc ? std::make_unique<Ws>(*pc, mg, 0, pr) : nullptr;
            }
            const bool alias_foc = use_h100_graphs && (sh_ws != nullptr);
            const sz n = static_cast<sz>(mg), cs = static_cast<sz>(cap);
            auto& t = cv;
            ArenaPlanner p;
            for (bool c : {false, true}) {
                rp(p, sc, n * kTokE, c, t.tokens, opp.tok, o_crit_tok);
                rp(p, sc, cs * kActionWidth, c, t.desc_i8, opp.desc);
                rp(p, sc, n, c, t.slot, t.offsets, ext, row_si, row_so, row_oci, opp_ci, foc.src);
                rp(p, sc, n, c, opp.src, opp.off, t.legal_count, t.seat, t.round_id);
                rp(p, sc, n, c, t.step_flags, row_is_f, row_grp, opp.lc);
                rp(p, sc, n, c, game_fseat, game_ogrp, game_sub);
                rp(p, sc, static_cast<sz>(kPfspMaxSubCohorts), c, sub_aseeds);
                rp(p, sc, n * kPrivFeatDim, c, pv.priv_f32, o_priv);
                if (!alias_foc) {
                    rp(p, sc, n * kTokE, c, foc.tok);
                    rp(p, sc, cs * kActionWidth, c, foc.desc);
                    rp(p, sc, n, c, foc.off, foc.lc);
                    rp(p, sc, cs, c, foc.lg);
                    rp(p, sc, n * 4U, c, f_v4);
                }
                if (!alias_foc || sh_ws->stage_priv_f32() == nullptr) {
                    rp(p, sc, n * kPrivFeatDim, c, f_priv);
                }
                rp(p, sc, 24U, c, t.d_dec_cursor);
                rp(p, sc, cs, c, opp.lg);
                rp(p, sc, n * 4U, c, o_v4);
                rp(p, sc, n * kTileFaces, c, pv.b1_owner_u8);
                rp(p, sc, n * 3U, c, pv.b2a_tenpai_u8, pv.b2b_waits_u64);
                if (!c) {
                    sc.allocate(p.total_bytes(256U));
                    p = ArenaPlanner{};
                }
            }
            if (alias_foc) {
                foc.tok = sh_ws->stage_tokens_f32();
                foc.desc = sh_ws->stage_desc_i8();
                foc.off = sh_ws->stage_offsets();
                foc.lc = sh_ws->stage_legal_count();
                foc.lg = sh_ws->stage_logits_out();
                f_v4 = sh_ws->stage_value_4c_out();
                if (sh_ws->stage_priv_f32() != nullptr) {
                    f_priv = sh_ws->stage_priv_f32();
                }
            }
            t.d_act_cursor = t.d_dec_cursor + 1;
            t.d_turn_active = t.d_dec_cursor + 2;
            t.cap_dec = static_cast<u32>(mg);
            t.cap_act = static_cast<u32>(cap);
            sc.zero_async(nullptr);
            cuda_check(cudaStreamSynchronize(nullptr), "V71LeagueRolloutCollector init sync");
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

    mahcu::CudaBatch& batch_for(const mahcu::Tables& tb, int games) {
        const bool crn_wall = (crn_group > 1);
        for (auto& e : batches) {
            if (e.shanten == tb.shanten && e.games == games && e.crn_wall == crn_wall) {
                return *e.bat;
            }
        }
        if (batches.size() >= static_cast<sz>(kPfspMaxSubCohorts)) {
            batches.erase(batches.begin());
        }
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        ecfg.crn_round_wall_key = crn_wall;
        auto b = std::make_unique<mahcu::CudaBatch>(tb, ecfg, games, 1ULL, false);
        batches.push_back({tb.shanten, games, crn_wall, std::move(b)});
        return *batches.back().bat;
    }
};

V71LeagueRolloutCollector::V71LeagueRolloutCollector(
    V71ModelConfig ac,
    int mg,
    PrecisionMode pr,
    const V71ModelConfig* pc
)
    : impl_(std::make_unique<Impl>(ac, mg, pr, pc)) {}

V71LeagueRolloutCollector::~V71LeagueRolloutCollector() = default;

void V71LeagueRolloutCollector::set_crn_group(int crn_group) noexcept {
    impl_->crn_group = std::max(1, crn_group);
}

void V71LeagueRolloutCollector::set_unified_cohorts(int mode) noexcept {
    impl_->unified_mode = mode;
}

V71LeagueRolloutStats V71LeagueRolloutCollector::collect_pfsp_cohorts(
    const mahcu::Tables& tables,
    const V71PolicyParams& cand,
    V71PolicyRunner& run,
    V71SemiMdpArchive& a,
    const std::vector<V71LeagueSubCohort>& cohorts,
    u64 sample_seed,
    float temp,
    int game_slot_offset,
    const V71PolicyParams* pc,
    cudaStream_t s
) {
    using kernels::v71_league_pfsp_scatter_kernel;
    const auto t0 = std::chrono::steady_clock::now();
    auto& m = *impl_;
    if (cohorts.size() > static_cast<sz>(kPfspMaxSubCohorts) || !(temp > 0.0F) ||
        !std::isfinite(temp) || game_slot_offset < 0) {
        throw std::invalid_argument("collect_pfsp_cohorts invalid arguments");
    }
    int sum_g = 0;
    for (const auto& c : cohorts) {
        if (c.games < 0 || c.games > m.mg) {
            throw std::invalid_argument("collect_pfsp_cohorts cohort games out of range");
        }
        if (c.games > 0 && c.opponent != nullptr) {
            sum_g += c.games;
        }
    }
    if (game_slot_offset + sum_g > a.max_games) {
        throw std::invalid_argument("collect_pfsp_cohorts exceeds archive.max_games");
    }
    V71LeagueRolloutStats stats{};
    u32* const cur0 = m.h_pin;
    u32* const cur1 = m.h_pin + 4;
    u32* const sc = m.h_pin + 8;
    d2h(cur0, a.d_cursors, 16U, s);
    if (!m.use_h100_graphs) {
        (void)m.ws(m.cws, cand, m.mg, m.cap);
        if (pc != nullptr) {
            (void)m.ws(m.pws, *pc, m.mg, 0);
        }
    }
    float* vl = a.old_value4_logits;
    const SampOut f_out{
        {nullptr, a.desc_i8, a.offsets, a.legal_count, a.slot, a.seat, a.round_id, a.step_flags},
        {a.priv_f32, a.b1_owner_u8, a.b2a_tenpai_u8, a.b2b_waits_u64},
        {m.ext,
         a.prev_dec,
         a.traj_head,
         a.d_cursors,
         a.old_logp,
         a.old_value4,
         vl,
         nullptr,
         a.actor_cand_logp},
        {a.packed_tokens, a.chosen_idx, a.is_win_choice, a.ent_category, a.honba_id, nullptr}
    };
    const SampOut o_out{
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, a.round_id, a.step_flags},
        {},
        {m.ext,
         nullptr,
         a.traj_head,
         nullptr,
         nullptr,
         nullptr,
         nullptr,
         a.crn_opp_v4_logits,
         nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr, a.crn_opp_seen}
    };
    const bool cap_opp_v4 = (a.crn_opp_v4_logits != nullptr) && (a.crn_opp_seen != nullptr);
    u32* sub_cnt = m.cv.d_dec_cursor + 4;
    const PartViews pv{
        m.cv,
        sub_cnt,
        m.row_is_f,
        m.row_si,
        m.row_so,
        m.foc,
        m.opp,
        cap_opp_v4 ? a.crn_opp_seen : nullptr,
        cap_opp_v4 ? m.row_oci : nullptr,
        cap_opp_v4 ? m.opp_ci : nullptr
    };
    float* fp = (pc != nullptr) ? m.f_priv : nullptr;
    float* op = (cap_opp_v4 && pc != nullptr) ? m.o_priv : nullptr;
    const ScV sv{
        m.cv,
        m.pv.priv_f32,
        m.row_is_f,
        m.row_si,
        m.row_so,
        fp,
        op,
        m.foc,
        m.opp,
        cap_opp_v4 ? m.row_oci : nullptr,
        cap_opp_v4 ? m.o_crit_tok : nullptr
    };
    const float it = 1.0F / temp;
    const u32 cd = a.cap_dec, ca = a.cap_act;
    int active_subs = 0;
    for (const auto& c : cohorts) {
        if (c.games > 0 && c.opponent != nullptr) {
            ++active_subs;
        }
    }
    const bool want_unified = (m.unified_mode > 0) || (m.unified_mode < 0 && m.use_h100_graphs);
    const bool use_unified = want_unified && (active_subs > 1) && (sum_g <= m.mg);
    if (use_unified) {
        std::vector<const V71PolicyParams*> uniq_opps;
        std::vector<u8> h_fseat(static_cast<sz>(sum_g));
        std::vector<u8> h_ogrp(static_cast<sz>(sum_g));
        std::vector<u8> h_gsub(static_cast<sz>(sum_g));
        std::array<u64, kPfspMaxSubCohorts> h_aseeds{};
        m.h_seeds.resize(static_cast<sz>(sum_g));
        const int cg_div = std::max(1, m.crn_group);
        int g_pos = 0;
        for (sz sub = 0U; sub < cohorts.size(); ++sub) {
            const auto& c = cohorts[sub];
            if (c.games <= 0 || c.opponent == nullptr) {
                continue;
            }
            int u_idx = -1;
            for (int u = 0; u < static_cast<int>(uniq_opps.size()); ++u) {
                if (uniq_opps[static_cast<sz>(u)] == c.opponent) {
                    u_idx = u;
                    break;
                }
            }
            if (u_idx < 0) {
                u_idx = static_cast<int>(uniq_opps.size());
                uniq_opps.push_back(c.opponent);
            }
            const int seat_off = ((c.focal_seat_offset % 4) + 4) & 3;
            h_aseeds[sub] = derive_seed(sample_seed, "v71/pfsp/act", static_cast<u64>(sub));
            for (int g = 0; g < c.games; ++g) {
                const u64 blk = static_cast<u64>(g / cg_div);
                const u64 idx = static_cast<u64>(sub) * u64{1000003U} + blk;
                const auto gu = static_cast<sz>(g_pos++);
                m.h_seeds[gu] = derive_seed(sample_seed, "v71/pfsp/crn", idx);
                h_fseat[gu] = static_cast<u8>((g + seat_off) & 3);
                h_ogrp[gu] = static_cast<u8>(u_idx);
                h_gsub[gu] = static_cast<u8>(sub);
            }
        }
        const int num_u = static_cast<int>(uniq_opps.size());
        cuda_check(
            cudaMemcpyAsync(
                m.game_fseat,
                h_fseat.data(),
                static_cast<sz>(sum_g),
                cudaMemcpyHostToDevice,
                s
            ),
            "v71_league h2d fseat"
        );
        cuda_check(
            cudaMemcpyAsync(
                m.game_ogrp,
                h_ogrp.data(),
                static_cast<sz>(sum_g),
                cudaMemcpyHostToDevice,
                s
            ),
            "v71_league h2d ogrp"
        );
        cuda_check(
            cudaMemcpyAsync(
                m.game_sub,
                h_gsub.data(),
                static_cast<sz>(sum_g),
                cudaMemcpyHostToDevice,
                s
            ),
            "v71_league h2d gsub"
        );
        cuda_check(
            cudaMemcpyAsync(
                m.sub_aseeds,
                h_aseeds.data(),
                sizeof(h_aseeds),
                cudaMemcpyHostToDevice,
                s
            ),
            "v71_league h2d aseeds"
        );
        auto& bat = m.batch_for(tables, sum_g);
        bat.reset_with_host_seeds(m.h_seeds.data());
        const UnifiedPartCfg upcfg{sum_g, game_slot_offset, num_u};
        const UnifiedPartViews upv{
            m.cv,
            sub_cnt,
            m.game_fseat,
            m.game_ogrp,
            m.row_is_f,
            m.row_grp,
            m.row_si,
            m.row_so,
            m.foc,
            m.opp,
            cap_opp_v4 ? a.crn_opp_seen : nullptr,
            cap_opp_v4 ? m.row_oci : nullptr,
            cap_opp_v4 ? m.opp_ci : nullptr
        };
        const kernels::PfspScatterCfg scfg{sum_g};
        const u32 cg = static_cast<u32>(sum_g);
        const sz cnt_bytes = static_cast<sz>(5 + 2 * num_u) * sizeof(u32);
        for (u32 turn = 0U; turn < 2048U; ++turn) {
            zm(m.cv.d_dec_cursor, 0, 16U + cnt_bytes, s);
            bat.encode_packet_v71_async(m.cv, s);
            bat.extract_v71_priv_and_belief_async(m.pv, s);
            v71_pfsp_unified_part_k<<<1U, kThr, 0U, s>>>(upcfg, upv);
            v71_league_pfsp_scatter_kernel<<<cg, kThr, 0U, s>>>(scfg, sv);
            d2h(sc, sub_cnt, cnt_bytes, s);
            const u32 fd = sc[0], fa = sc[1], od = sc[2], oa = sc[3], oc = sc[4];
            if (fd + od == 0U) {
                break;
            }
            if (fd + od > cg || fa > static_cast<u32>(m.cap) || oa > static_cast<u32>(m.cap)) {
                throw std::runtime_error(
                    "collect_pfsp_cohorts unified turn exceeded candidate cap"
                );
            }
            zm(m.ext, 0xFF, static_cast<sz>(sum_g) * sizeof(i32), s);
            if (fd > 0U) {
                const int fdi = static_cast<int>(fd), fai = static_cast<int>(fa);
                FIn fi{m.foc.tok, m.foc.desc, m.foc.off, m.foc.lc, nullptr, fdi, fai, fai};
                m.run_fwd(
                    run,
                    cand,
                    m.cws,
                    fi,
                    {m.foc.lg, pc ? nullptr : m.f_v4, nullptr, nullptr},
                    s
                );
                if (pc != nullptr) {
                    FIn pi{m.foc.tok, nullptr, nullptr, nullptr, m.f_priv, fdi, 0, 0};
                    m.run_fwd(run, *pc, m.pws, pi, {nullptr, m.f_v4, nullptr, nullptr}, s);
                }
                SampIn fsi{
                    m.cv,
                    m.pv,
                    m.foc,
                    m.f_v4,
                    fdi,
                    game_slot_offset,
                    cd,
                    ca,
                    turn,
                    0ULL,
                    it,
                    nullptr,
                    m.sub_aseeds,
                    m.game_sub
                };
                v71_pfsp_sample_k<<<fd, kThr, 0U, s>>>(fsi, f_out);
            }
            if (od > 0U) {
                float* ov4 = nullptr;
                if (cap_opp_v4 && oc > 0U) {
                    const int oci_n = static_cast<int>(oc);
                    ov4 = m.o_v4;
                    if (pc != nullptr) {
                        FIn opi{m.o_crit_tok, nullptr, nullptr, nullptr, m.o_priv, oci_n, 0, 0};
                        m.run_fwd(run, *pc, m.pws, opi, {nullptr, m.o_v4, nullptr, nullptr}, s);
                    } else {
                        FIn opi{m.o_crit_tok, nullptr, nullptr, nullptr, nullptr, oci_n, 0, 0};
                        m.run_fwd(run, cand, m.cws, opi, {nullptr, m.o_v4, nullptr, nullptr}, s);
                    }
                }
                u32 br = 0U, ba = 0U;
                for (int u = 0; u < num_u; ++u) {
                    const u32 od_u = sc[5 + 2 * u];
                    const u32 oa_u = sc[5 + 2 * u + 1];
                    if (od_u > 0U) {
                        const auto odi = static_cast<int>(od_u);
                        const auto oai = static_cast<int>(oa_u);
                        const Sub sb_u{
                            m.opp.src + br,
                            m.opp.off + br,
                            m.opp.lc + br,
                            m.opp.desc + static_cast<sz>(ba) * kActionWidth,
                            m.opp.tok + static_cast<sz>(br) * kTokE,
                            m.opp.lg + ba
                        };
                        const V71PolicyParams& opp_p = *uniq_opps[static_cast<sz>(u)];
                        FIn oi{sb_u.tok, sb_u.desc, sb_u.off, sb_u.lc, nullptr, odi, oai, oai};
                        if (m.can_graph(opp_p, odi, oai)) {
                            m.gr_run.forward(
                                run,
                                opp_p,
                                *m.sh_ws,
                                oi,
                                {sb_u.lg, nullptr, nullptr, nullptr},
                                s
                            );
                        } else {
                            auto& ows = Impl::fits(m.cws, opp_p, odi, oai)
                                ? *m.cws
                                : m.ws(m.ows, opp_p, odi, oai);
                            run.forward(opp_p, ows, oi, {sb_u.lg, nullptr, nullptr, nullptr}, s);
                        }
                        SampIn osi{
                            m.cv,
                            {},
                            sb_u,
                            ov4,
                            odi,
                            game_slot_offset,
                            cd,
                            0U,
                            turn,
                            0ULL,
                            it,
                            m.opp_ci + br,
                            m.sub_aseeds,
                            m.game_sub
                        };
                        v71_pfsp_sample_k<<<od_u, kThr, 0U, s>>>(osi, o_out);
                    }
                    br += od_u;
                    ba += oa_u;
                }
            }
            cuda_check(cudaGetLastError(), "v71_pfsp_sample_k unified");
            bat.step_cohort_async(m.ext, s, true);
        }
        const sz so4 = static_cast<sz>(game_slot_offset) * 4U;
        const sz n4 = static_cast<sz>(sum_g) * 4U;
        bat.extract_outcomes_async(a.d_scores4 + so4, a.d_ranks4 + so4, s);
        m.h_ranks.resize(n4);
        d2h(m.h_ranks.data(), a.d_ranks4 + so4, n4, s);
        int g_off = 0;
        for (sz sub = 0U; sub < cohorts.size(); ++sub) {
            const auto& c = cohorts[sub];
            if (c.games <= 0 || c.opponent == nullptr) {
                continue;
            }
            const int seat_off = ((c.focal_seat_offset % 4) + 4) & 3;
            double rsum = 0.0;
            for (int g = 0; g < c.games; ++g) {
                const int fs = (g + seat_off) & 3;
                rsum += static_cast<double>(
                    m.h_ranks[static_cast<sz>(g_off + g) * 4U + static_cast<sz>(fs)]
                );
            }
            stats.sub_focal_mean_rank[sub] = rsum / static_cast<double>(c.games);
            stats.sub_games[sub] = c.games;
            stats.total_games += c.games;
            g_off += c.games;
        }
        d2h(cur1, a.d_cursors, 16U, s);
        stats.focal_decisions = cur1[0] - cur0[0];
        stats.focal_candidates = cur1[1] - cur0[1];
        stats.cand_overflows = cur1[3] - cur0[3];
        using Ms = std::chrono::duration<double, std::milli>;
        stats.elapsed_ms = Ms(std::chrono::steady_clock::now() - t0).count();
        return stats;
    }
    int soff = game_slot_offset;
    for (sz sub = 0U; sub < cohorts.size(); ++sub) {
        const auto& c = cohorts[sub];
        if (c.games <= 0 || c.opponent == nullptr) {
            continue;
        }
        auto& bat = m.batch_for(tables, c.games);
        m.h_seeds.resize(static_cast<sz>(c.games));
        const int cg_div = std::max(1, m.crn_group);
        for (int g = 0; g < c.games; ++g) {
            const u64 blk = static_cast<u64>(g / cg_div);
            const u64 idx = static_cast<u64>(sub) * u64{1000003U} + blk;
            m.h_seeds[static_cast<sz>(g)] = derive_seed(sample_seed, "v71/pfsp/crn", idx);
        }
        bat.reset_with_host_seeds(m.h_seeds.data());
        const int seat_off = ((c.focal_seat_offset % 4) + 4) & 3;
        const u64 aseed = derive_seed(sample_seed, "v71/pfsp/act", static_cast<u64>(sub));
        const u32 cg = static_cast<u32>(c.games), pgrid = (cg + u32{kThr - 1}) / u32{kThr};
        const PartCfg pcfg{c.games, seat_off, soff};
        const kernels::PfspScatterCfg scfg{c.games};
        for (u32 turn = 0U; turn < 2048U; ++turn) {
            zm(m.cv.d_dec_cursor, 0, 36U, s);
            bat.encode_packet_v71_async(m.cv, s);
            bat.extract_v71_priv_and_belief_async(m.pv, s);
            v71_pfsp_part_k<<<pgrid, kThr, 0U, s>>>(pcfg, pv);
            v71_league_pfsp_scatter_kernel<<<cg, kThr, 0U, s>>>(scfg, sv);
            d2h(sc, sub_cnt, 20U, s);
            const u32 fd = sc[0], fa = sc[1], od = sc[2], oa = sc[3], oc = sc[4];
            if (fd + od == 0U) {
                break;
            }
            if (fd + od > cg || fa > static_cast<u32>(m.cap) || oa > static_cast<u32>(m.cap)) {
                throw std::runtime_error("collect_pfsp_cohorts turn exceeded candidate cap");
            }
            zm(m.ext, 0xFF, static_cast<sz>(c.games) * sizeof(i32), s);
            if (fd > 0U) {
                const int fdi = static_cast<int>(fd), fai = static_cast<int>(fa);
                FIn fi{m.foc.tok, m.foc.desc, m.foc.off, m.foc.lc, nullptr, fdi, fai, fai};
                m.run_fwd(
                    run,
                    cand,
                    m.cws,
                    fi,
                    {m.foc.lg, pc ? nullptr : m.f_v4, nullptr, nullptr},
                    s
                );
                if (pc != nullptr) {
                    FIn pi{m.foc.tok, nullptr, nullptr, nullptr, m.f_priv, fdi, 0, 0};
                    m.run_fwd(run, *pc, m.pws, pi, {nullptr, m.f_v4, nullptr, nullptr}, s);
                }
                SampIn fsi{m.cv, m.pv, m.foc, m.f_v4, fdi, soff, cd, ca, turn, aseed, it, nullptr};
                v71_pfsp_sample_k<<<fd, kThr, 0U, s>>>(fsi, f_out);
            }
            if (od > 0U) {
                const int odi = static_cast<int>(od), oai = static_cast<int>(oa);
                FIn oi{m.opp.tok, m.opp.desc, m.opp.off, m.opp.lc, nullptr, odi, oai, oai};
                if (m.can_graph(*c.opponent, odi, oai)) {
                    m.gr_run.forward(
                        run,
                        *c.opponent,
                        *m.sh_ws,
                        oi,
                        {m.opp.lg, nullptr, nullptr, nullptr},
                        s
                    );
                } else {
                    auto& ows = Impl::fits(m.cws, *c.opponent, odi, oai)
                        ? *m.cws
                        : m.ws(m.ows, *c.opponent, odi, oai);
                    run.forward(*c.opponent, ows, oi, {m.opp.lg, nullptr, nullptr, nullptr}, s);
                }
                float* ov4 = nullptr;
                if (cap_opp_v4 && oc > 0U) {
                    const int oci_n = static_cast<int>(oc);
                    ov4 = m.o_v4;
                    if (pc != nullptr) {
                        FIn opi{m.o_crit_tok, nullptr, nullptr, nullptr, m.o_priv, oci_n, 0, 0};
                        m.run_fwd(run, *pc, m.pws, opi, {nullptr, m.o_v4, nullptr, nullptr}, s);
                    } else {
                        FIn opi{m.o_crit_tok, nullptr, nullptr, nullptr, nullptr, oci_n, 0, 0};
                        m.run_fwd(run, cand, m.cws, opi, {nullptr, m.o_v4, nullptr, nullptr}, s);
                    }
                }
                SampIn osi{m.cv, {}, m.opp, ov4, odi, soff, cd, 0U, turn, aseed, it, m.opp_ci};
                v71_pfsp_sample_k<<<od, kThr, 0U, s>>>(osi, o_out);
            }
            cuda_check(cudaGetLastError(), "v71_pfsp_sample_k");
            bat.step_cohort_async(m.ext, s, true);
        }
        const sz so4 = static_cast<sz>(soff) * 4U, n4 = static_cast<sz>(c.games) * 4U;
        bat.extract_outcomes_async(a.d_scores4 + so4, a.d_ranks4 + so4, s);
        m.h_ranks.resize(n4);
        d2h(m.h_ranks.data(), a.d_ranks4 + so4, n4, s);
        double rsum = 0.0;
        for (int g = 0; g < c.games; ++g) {
            const int fs = (g + seat_off) & 3;
            rsum += static_cast<double>(m.h_ranks[static_cast<sz>(g) * 4U + static_cast<sz>(fs)]);
        }
        stats.sub_focal_mean_rank[sub] = rsum / static_cast<double>(c.games);
        stats.sub_games[sub] = c.games;
        stats.total_games += c.games;
        soff += c.games;
    }
    d2h(cur1, a.d_cursors, 16U, s);
    stats.focal_decisions = cur1[0] - cur0[0];
    stats.focal_candidates = cur1[1] - cur0[1];
    stats.cand_overflows = cur1[3] - cur0[3];
    using Ms = std::chrono::duration<double, std::milli>;
    stats.elapsed_ms = Ms(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

}  // namespace hydra3::v71
